#pragma once

#include "server-common.h"
#include "server-task.h"
#include "server-prompt-disk.h"

#include <atomic>
#include <future>
#include <list>
#include <memory>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

// a disk write running in the background (slop fork): it owns the state until the file is done,
// so a hit before then restores from RAM
struct server_prompt_disk_write {
    server_prompt_data data;
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;
    std::atomic<bool> cancel { false };
    double            t_ms = 0.0; // set by the writer before it returns
    std::future<bool> done;
};

// a cached prompt moved to disk (slop fork): the tokens stay in RAM for matching, the state and
// its checkpoints are in an encrypted file
struct server_prompt_disk_state {
    server_prompt prompt; // checkpoints empty, they are in the file (or in `pending`)
    std::string   path;
    size_t        size          = 0; // as server_prompt_cache_state::size() was
    size_t        n_checkpoints = 0;

    // not null while the file is being written
    std::shared_ptr<server_prompt_disk_write> pending;
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    ~server_prompt_cache();

    std::list<server_prompt_cache_state> states;

    // disk tier (slop fork): entries the RAM limit would drop are written here instead
    std::string disk_dir;            // empty = disabled
    size_t      disk_limit = 0;      // in bytes, 0 = no limit
    pcd_key     disk_key   = {};
    std::list<server_prompt_disk_state> disk_states;

    // creates dir (0700), removes files left by an earlier process; false = disk tier stays off
    bool enable_disk(const std::string & dir, int32_t limit_mib);

    size_t disk_size() const;

    // removes the oldest RAM entry; when the disk tier is on, queues its write (update() starts it)
    void evict_front();

    // collects finished disk writes; wait = start the queued ones and block until every write is done
    void disk_reap(bool wait);

    // starts the background writes that evict_front queued
    void disk_start_queued();
    bool disk_start(server_prompt_disk_state & d);

    void disk_remove(std::list<server_prompt_disk_state>::iterator it);

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    // it_disk: when not null and a disk entry is better than every RAM entry, it is set to that
    // entry and states.cend() is returned
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp,
            std::list<server_prompt_disk_state>::const_iterator * it_disk = nullptr) const;

    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const;

    // restore the result of find_better into the slot `id_slot`
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    // reads a disk entry back into the slot and removes the file
    bool load_disk(server_prompt & prompt, std::list<server_prompt_disk_state>::iterator it, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    void update();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;
};
