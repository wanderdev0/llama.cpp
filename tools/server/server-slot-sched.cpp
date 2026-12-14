#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <system_error>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache
//

server_prompt_cache::~server_prompt_cache() {
    for (auto & d : disk_states) {
        if (d.pending && d.pending->done.valid()) {
            d.pending->cancel = true;
            d.pending->done.wait();
        }
    }
    for (const auto & d : disk_states) {
        std::error_code ec;
        std::filesystem::remove(d.path, ec);
    }
}

bool server_prompt_cache::enable_disk(const std::string & dir, int32_t limit_mib) {
    namespace fs = std::filesystem;

    if (!pcd_available()) {
        SRV_ERR("%s", "prompt cache disk tier: this build has no OpenSSL, disabled\n");
        return false;
    }
    std::error_code ec;
    fs::create_directories(dir, ec);
    fs::permissions(dir, fs::perms::owner_all, fs::perm_options::replace, ec);
    if (ec || !fs::is_directory(dir)) {
        SRV_ERR("prompt cache disk tier: cannot use directory '%s', disabled\n", dir.c_str());
        return false;
    }
    // files from an earlier process: their key is gone, so they are noise; remove them
    size_t n_old = 0;
    for (const auto & e : fs::directory_iterator(dir, ec)) {
        const auto name = e.path().filename().string();
        if (name.rfind("pcd-", 0) == 0 && name.size() > 4 && name.substr(name.size() - 4) == ".bin") {
            fs::remove(e.path(), ec);
            n_old++;
        }
    }
    if (!pcd_new_key(disk_key)) {
        SRV_ERR("%s", "prompt cache disk tier: no random key, disabled\n");
        return false;
    }
    disk_dir   = dir;
    disk_limit = limit_mib > 0 ? 1024ull*1024ull*limit_mib : 0;
    SRV_INF("prompt cache disk tier: '%s', limit %d MiB, removed %zu old file(s)\n", dir.c_str(), limit_mib, n_old);
    return true;
}

size_t server_prompt_cache::disk_size() const {
    size_t res = 0;
    for (const auto & d : disk_states) {
        res += d.size;
    }
    return res;
}

void server_prompt_cache::disk_remove(std::list<server_prompt_disk_state>::iterator it) {
    if (it->pending && it->pending->done.valid()) {
        // the writer stops at its next piece and removes its partial file
        it->pending->cancel = true;
        it->pending->done.wait();
    }
    std::error_code ec;
    std::filesystem::remove(it->path, ec);
    disk_states.erase(it);
}

template <typename Buf>
static bool pcd_write_buf(pcd_writer & w, const Buf & buf, const std::atomic<bool> & cancel) {
    const uint64_t n = buf.size();
    if (!w.write(&n, sizeof(n))) {
        return false;
    }
    // in pieces, so a cancel (a hit on this entry, or its removal) waits for one piece at most
    constexpr size_t piece = 64u << 20;
    for (size_t off = 0; off < n; off += piece) {
        if (cancel.load(std::memory_order_relaxed) || !w.write(buf.data() + off, std::min<size_t>(piece, n - off))) {
            return false;
        }
    }
    return true;
}

// runs on the writer thread: reads only `job`, which nothing else changes until the write is done
static bool pcd_write_entry(const std::string & path, const pcd_key & key, server_prompt_disk_write & job) {
    const int64_t t_start = ggml_time_us();

    pcd_writer w;
    bool ok = w.open(path, key) && pcd_write_buf(w, job.data.main, job.cancel) && pcd_write_buf(w, job.data.drft, job.cancel);

    const uint32_t count = (uint32_t) job.checkpoints.size();
    ok = ok && w.write(&count, sizeof(count));
    for (const auto & ckpt : job.checkpoints) {
        if (!ok) {
            break;
        }
        const auto & c = *ckpt;
        ok = w.write(&c.n_tokens, sizeof(c.n_tokens)) && w.write(&c.pos_min, sizeof(c.pos_min)) &&
             w.write(&c.pos_max, sizeof(c.pos_max)) &&
             pcd_write_buf(w, c.data_tgt, job.cancel) && pcd_write_buf(w, c.data_dft, job.cancel) &&
             pcd_write_buf(w, c.data_spec, job.cancel);
    }
    // an unfinished writer removes its file when it goes out of scope
    ok = ok && w.finish();

    job.t_ms = (ggml_time_us() - t_start) / 1000.0;
    return ok;
}

bool server_prompt_cache::disk_start(server_prompt_disk_state & d) {
    try {
        // the job outlives the thread: disk_remove, load_disk and the destructor wait for it
        d.pending->done = std::async(std::launch::async, [path = d.path, key = disk_key, j = d.pending.get()]() {
            return pcd_write_entry(path, key, *j);
        });
        return true;
    } catch (const std::system_error &) {
        return false;
    }
}

void server_prompt_cache::disk_reap(bool wait) {
    for (auto it = disk_states.begin(); it != disk_states.end();) {
        auto & job = it->pending;
        if (job && !job->done.valid()) {
            // queued, not started: start it now only when asked to wait (disk_start_queued starts the rest)
            if (!wait) {
                ++it;
                continue;
            }
            if (!disk_start(*it)) {
                SRV_ERR("prompt cache disk tier: cannot start the write of '%s', dropping the entry\n", it->path.c_str());
                SRV_WRN(" - removing oldest entry (size = %.3f MiB)\n", it->size / (1024.0 * 1024.0));
                job.reset();
                auto cur = it++;
                disk_remove(cur);
                continue;
            }
        }
        if (!job || (!wait && job->done.wait_for(std::chrono::seconds(0)) != std::future_status::ready)) {
            ++it;
            continue;
        }
        if (job->done.get()) {
            SRV_WRN(" - moved oldest entry to disk (size = %.3f MiB, %d tokens, %zu checkpoints) in %.2f ms, in the background\n",
                    it->size / (1024.0 * 1024.0), it->prompt.n_tokens(), it->n_checkpoints, job->t_ms);
            job.reset(); // frees the RAM copy
            ++it;
        } else {
            SRV_ERR("prompt cache disk tier: failed to write '%s', dropping the entry\n", it->path.c_str());
            SRV_WRN(" - removing oldest entry (size = %.3f MiB)\n", it->size / (1024.0 * 1024.0));
            job.reset();
            auto cur = it++;
            disk_remove(cur);
        }
    }
}

template <typename Buf>
static bool pcd_read_buf(pcd_reader & r, Buf & buf, size_t n_max) {
    uint64_t n = 0;
    if (!r.read(&n, sizeof(n)) || n > n_max) {
        return false;
    }
    buf.resize(n);
    return n == 0 || r.read(buf.data(), n);
}

void server_prompt_cache::disk_start_queued() {
    for (auto it = disk_states.begin(); it != disk_states.end();) {
        if (it->pending && !it->pending->done.valid() && !disk_start(*it)) {
            SRV_ERR("prompt cache disk tier: cannot start the write of '%s', dropping the entry\n", it->path.c_str());
            SRV_WRN(" - removing oldest entry (size = %.3f MiB)\n", it->size / (1024.0 * 1024.0));
            it->pending.reset();
            auto cur = it++;
            disk_remove(cur);
            continue;
        }
        ++it;
    }
}

void server_prompt_cache::evict_front() {
    if (states.empty()) {
        return;
    }
    auto & st = states.front();

    if (!disk_dir.empty() && (disk_limit == 0 || st.size() <= disk_limit)) {
        // one write at a time, so RAM holds at most one entry beyond the cache limit
        const int64_t t_wait = ggml_time_us();
        const bool busy = std::any_of(disk_states.begin(), disk_states.end(), [](const auto & e) { return e.pending != nullptr; });
        disk_reap(true);
        if (busy) {
            SRV_TRC(" - waited %.2f ms for the previous disk write\n", (ggml_time_us() - t_wait) / 1000.0);
        }

        server_prompt_disk_state d;
        d.path          = disk_dir + "/" + pcd_random_name();
        d.size          = st.size();
        d.n_checkpoints = st.prompt.checkpoints.size();

        auto job = std::make_shared<server_prompt_disk_write>();
        job->data        = std::move(st.data);
        job->checkpoints = std::move(st.prompt.checkpoints);

        // queued, not started: a request that evicts usually restores another entry next, and a
        // write running beside that read slowed both (gemma4:31b, 2026-12-14: read+decrypt of a
        // 5.2 GiB entry 1.1 s alone, 1.9-2.9 s beside a write). update() starts it after the load.
        if (d.path.size() > disk_dir.size() + 1) {
            d.prompt.tokens = std::move(st.prompt.tokens);
            d.prompt.lora   = std::move(st.prompt.lora);
            d.pending       = std::move(job);
            disk_states.push_back(std::move(d));
            states.pop_front();

            while (disk_limit > 0 && disk_size() > disk_limit && !disk_states.empty()) {
                SRV_WRN(" - disk tier limit reached, removing oldest disk entry (size = %.3f MiB)\n",
                        disk_states.front().size / (1024.0 * 1024.0));
                disk_remove(disk_states.begin());
            }
            return;
        }
        SRV_ERR("%s", "prompt cache disk tier: no random file name, dropping the entry\n");
        SRV_WRN(" - removing oldest entry (size = %.3f MiB)\n", d.size / (1024.0 * 1024.0));
        states.pop_front();
        return;
    }

    // the callers already logged the eviction when the disk tier is off
    if (!disk_dir.empty()) {
        SRV_WRN(" - removing oldest entry (size = %.3f MiB)\n", st.size() / (1024.0 * 1024.0));
    }
    states.pop_front();
}

bool server_prompt_cache::load_disk(server_prompt & prompt, std::list<server_prompt_disk_state>::iterator it, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    const int64_t t_start = ggml_time_us();

    if (it->pending) {
        // still being written: the state is in RAM, so restore from there and drop the write
        auto job = it->pending;
        if (job->done.valid()) {
            job->cancel = true;
            job->done.wait();
        }

        bool ok = llama_state_seq_set_data_ext(ctx_tgt, job->data.main.data(), job->data.main.size(), id_slot, 0) == job->data.main.size();
        if (ok && !job->data.drft.empty()) {
            GGML_ASSERT(ctx_dft);
            ok = llama_state_seq_set_data_ext(ctx_dft, job->data.drft.data(), job->data.drft.size(), id_slot, 0) == job->data.drft.size();
        }
        if (!ok) {
            SRV_ERR("%s", "prompt cache disk tier: failed to restore an entry still being written, dropping it\n");
            disk_remove(it);
            return false;
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");
        SRV_TRC("slot %d: prompt cache restore of an entry still being written to disk: %.3f MiB, from RAM\n",
                id_slot, it->size / (1024.0 * 1024.0));

        prompt.tokens      = std::move(it->prompt.tokens);
        prompt.lora        = std::move(it->prompt.lora);
        prompt.checkpoints = std::move(job->checkpoints);

        disk_remove(it);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
        return true;
    }

    server_prompt_data data;
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // nothing is applied until the whole file is read and its tag checks out
    pcd_reader r;
    const size_t n_max = it->size;
    bool ok = r.open(it->path, disk_key) && pcd_read_buf(r, data.main, n_max) && pcd_read_buf(r, data.drft, n_max);

    uint32_t count = 0;
    ok = ok && r.read(&count, sizeof(count)) && count == it->n_checkpoints;
    for (uint32_t i = 0; ok && i < count; ++i) {
        auto c = std::make_shared<common_prompt_checkpoint>();
        c->id_task = -1;
        ok = r.read(&c->n_tokens, sizeof(c->n_tokens)) && r.read(&c->pos_min, sizeof(c->pos_min)) &&
             r.read(&c->pos_max, sizeof(c->pos_max)) &&
             pcd_read_buf(r, c->data_tgt, n_max) && pcd_read_buf(r, c->data_dft, n_max) && pcd_read_buf(r, c->data_spec, n_max);
        checkpoints.push_back(std::move(c));
    }
    ok = ok && r.finish();

    const int64_t t_read = ggml_time_us();

    if (ok) {
        ok = llama_state_seq_set_data_ext(ctx_tgt, data.main.data(), data.main.size(), id_slot, 0) == data.main.size();
        if (ok && !data.drft.empty()) {
            GGML_ASSERT(ctx_dft);
            ok = llama_state_seq_set_data_ext(ctx_dft, data.drft.data(), data.drft.size(), id_slot, 0) == data.drft.size();
        }
    }

    if (!ok) {
        SRV_ERR("prompt cache disk tier: failed to load '%s', dropping the entry\n", it->path.c_str());
        disk_remove(it);
        return false;
    }

    SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");
    SRV_TRC("slot %d: prompt cache disk restore: %.3f MiB, read+decrypt %.2f ms, set state %.2f ms\n",
            id_slot, it->size / (1024.0 * 1024.0), (t_read - t_start) / 1000.0, (ggml_time_us() - t_read) / 1000.0);

    prompt.tokens      = std::move(it->prompt.tokens);
    prompt.lora        = std::move(it->prompt.lora);
    prompt.checkpoints = std::move(checkpoints);

    disk_remove(it);

    SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    return true;
}

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt->size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    for (auto it = disk_states.begin(); it != disk_states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete prompt on disk with length %d\n", len);

            auto cur = it++;
            disk_remove(cur);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            if (disk_dir.empty()) {
                SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                        states.front().size() / (1024.0 * 1024.0));
            }

            evict_front();
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ prompt.checkpoints,
            /*.lora        =*/ prompt.lora,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp,
        std::list<server_prompt_disk_state>::const_iterator * it_disk) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // The entry that reuses the most of the new prompt wins; between equals, the one that keeps
    // more of itself (smaller, cheaper to restore). Leaving the slot's own prompt takes a strict
    // gain in reused tokens, and nothing more: it is saved to the cache before any load, so it
    // is not lost. Requiring a better f_keep than the slot's prompt too meant a short utility call
    // left in the slot (53 tokens, 40 shared, f_keep 0.755) beat four cached turns of the same
    // conversation (11,969 tokens shared, f_keep <= 0.697), and qwen3.8 re-prefilled 12,807 tokens:
    // 12.8 s instead of ~3 s (2026-12-09).
    const auto better = [&](int lcp_cur, float f_keep_cur, bool beside_base) {
        return lcp_cur > lcp || (!beside_base && lcp_cur == lcp && f_keep_cur > f_keep_best);
    };

    // find the cached prompt that reuses the most of the new one
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (better(lcp_cur, f_keep_cur, it_best == states.cend())) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    // the disk tier, by the same rule; a disk entry wins only if it reuses strictly more than RAM
    if (it_disk) {
        *it_disk = disk_states.cend();

        for (auto it = disk_states.cbegin(); it != disk_states.cend(); ++it) {
            if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
                continue;
            }

            const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

            const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
            const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

            if (f_keep_cur < 0.25f) {
                continue;
            }

            if (better(lcp_cur, f_keep_cur, true)) {
                f_keep_best = f_keep_cur;
                f_sim_best  = f_sim_cur;
                lcp         = lcp_cur;

                *it_disk = it;
                it_best  = states.cend();
            }
        }

        if (*it_disk != disk_states.cend()) {
            // same wording as a RAM hit, so log readers count it as a restore
            SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f (on disk)\n", f_keep_best, f_sim_best);
            return it_best;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    std::list<server_prompt_disk_state>::const_iterator it_disk;

    const bool ram = find_better(prompt, tokens_new, lora_new, lcp, disk_dir.empty() ? nullptr : &it_disk) != states.cend();

    return ram || (!disk_dir.empty() && it_disk != disk_states.cend());
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    int lcp_best = 0;

    std::list<server_prompt_disk_state>::const_iterator it_disk;

    const auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best, disk_dir.empty() ? nullptr : &it_disk);

    if (!disk_dir.empty() && it_disk != disk_states.cend()) {
        return load_disk(prompt, disk_states.erase(it_disk, it_disk), ctx_tgt, ctx_dft, id_slot);
    }

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (!data.empty()) {
                GGML_ASSERT(ctx_dft);

                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        states.erase(it_best);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    disk_reap(false);

    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            if (disk_dir.empty()) {
                SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));
            }

            evict_front();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            if (disk_dir.empty()) {
                SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                        limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));
            }

            evict_front();
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    if (!disk_dir.empty()) {
        SRV_TRC(" - cache disk tier: %zu prompts, %.3f MiB (limit: %.3f MiB)\n",
                disk_states.size(), disk_size() / (1024.0 * 1024.0), disk_limit / (1024.0 * 1024.0));
    }

    // after the load of this request, if any: see evict_front
    disk_start_queued();

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora);

    return { ret->id, update_cache };
}
