#include "server-prompt-disk.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef LLAMA_SERVER_CACHE_DISK
#include <openssl/evp.h>
#include <openssl/rand.h>
#endif

static constexpr char     PCD_MAGIC[4] = { 'P', 'C', 'D', '1' };
static constexpr size_t   PCD_NONCE    = 12;
static constexpr size_t   PCD_TAG      = 16;
static constexpr size_t   PCD_CHUNK    = 16u << 20; // bytes encrypted or decrypted per step

static bool write_all(int fd, const uint8_t * src, size_t n) {
    while (n > 0) {
        const ssize_t w = ::write(fd, src, n);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        src += w;
        n   -= (size_t) w;
    }
    return true;
}

static bool read_all(int fd, uint8_t * dst, size_t n) {
    while (n > 0) {
        const ssize_t r = ::read(fd, dst, n);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (r == 0) {
            return false;
        }
        dst += r;
        n   -= (size_t) r;
    }
    return true;
}

#ifdef LLAMA_SERVER_CACHE_DISK

bool pcd_available() { return true; }

bool pcd_new_key(pcd_key & key) {
    return RAND_bytes(key.data(), (int) key.size()) == 1;
}

std::string pcd_random_name() {
    uint8_t b[16];
    if (RAND_bytes(b, sizeof(b)) != 1) {
        return "";
    }
    char out[2*sizeof(b) + 1];
    for (size_t i = 0; i < sizeof(b); ++i) {
        snprintf(out + 2*i, 3, "%02x", b[i]);
    }
    return std::string("pcd-") + out + ".bin";
}

struct pcd_writer::impl {
    int fd = -1;
    std::string path;
    EVP_CIPHER_CTX * ctx = nullptr;
    std::vector<uint8_t> buf;
    bool ok = true;

    ~impl() {
        if (ctx) {
            EVP_CIPHER_CTX_free(ctx);
        }
        if (fd >= 0) {
            ::close(fd);
        }
    }
};

pcd_writer::pcd_writer() : p(std::make_unique<impl>()) {}
pcd_writer::~pcd_writer() {
    if (p->fd >= 0) { // never finished: do not leave a partial file behind
        ::close(p->fd);
        p->fd = -1;
        ::unlink(p->path.c_str());
    }
}

bool pcd_writer::open(const std::string & path, const pcd_key & key) {
    p->path = path;
    p->fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (p->fd < 0) {
        return false;
    }
    uint8_t nonce[PCD_NONCE];
    p->ctx = EVP_CIPHER_CTX_new();
    if (!p->ctx || RAND_bytes(nonce, sizeof(nonce)) != 1 ||
        EVP_EncryptInit_ex(p->ctx, EVP_aes_256_gcm(), nullptr, key.data(), nonce) != 1) {
        return false;
    }
    p->buf.resize(PCD_CHUNK + 32);
    return write_all(p->fd, (const uint8_t *) PCD_MAGIC, sizeof(PCD_MAGIC)) && write_all(p->fd, nonce, sizeof(nonce));
}

bool pcd_writer::write(const void * src, size_t n) {
    const uint8_t * s = (const uint8_t *) src;
    while (p->ok && n > 0) {
        const size_t step = n < PCD_CHUNK ? n : PCD_CHUNK;
        int out = 0;
        p->ok = EVP_EncryptUpdate(p->ctx, p->buf.data(), &out, s, (int) step) == 1 &&
                write_all(p->fd, p->buf.data(), (size_t) out);
        s += step;
        n -= step;
        n_bytes += step;
    }
    return p->ok;
}

bool pcd_writer::finish() {
    int out = 0;
    uint8_t tag[PCD_TAG];
    p->ok = p->ok && EVP_EncryptFinal_ex(p->ctx, p->buf.data(), &out) == 1 &&
            write_all(p->fd, p->buf.data(), (size_t) out) &&
            EVP_CIPHER_CTX_ctrl(p->ctx, EVP_CTRL_GCM_GET_TAG, PCD_TAG, tag) == 1 &&
            write_all(p->fd, tag, sizeof(tag));
    const int fd = p->fd;
    p->fd = -1;
    if (::close(fd) != 0) {
        p->ok = false;
    }
    if (!p->ok) {
        ::unlink(p->path.c_str());
    }
    return p->ok;
}

struct pcd_reader::impl {
    int fd = -1;
    EVP_CIPHER_CTX * ctx = nullptr;
    std::vector<uint8_t> buf;
    size_t remaining = 0; // ciphertext bytes left, the tag excluded
    uint8_t tag[PCD_TAG];
    bool ok = true;

    ~impl() {
        if (ctx) {
            EVP_CIPHER_CTX_free(ctx);
        }
        if (fd >= 0) {
            ::close(fd);
        }
    }
};

pcd_reader::pcd_reader() : p(std::make_unique<impl>()) {}
pcd_reader::~pcd_reader() = default;

bool pcd_reader::open(const std::string & path, const pcd_key & key) {
    p->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (p->fd < 0) {
        return false;
    }
    struct stat st;
    if (fstat(p->fd, &st) != 0 || (size_t) st.st_size < sizeof(PCD_MAGIC) + PCD_NONCE + PCD_TAG) {
        return false;
    }
    char magic[sizeof(PCD_MAGIC)];
    uint8_t nonce[PCD_NONCE];
    if (!read_all(p->fd, (uint8_t *) magic, sizeof(magic)) || memcmp(magic, PCD_MAGIC, sizeof(magic)) != 0 ||
        !read_all(p->fd, nonce, sizeof(nonce))) {
        return false;
    }
    // the tag is the last 16 bytes; read it now so the stream below is ciphertext only
    if (pread(p->fd, p->tag, PCD_TAG, st.st_size - PCD_TAG) != (ssize_t) PCD_TAG) {
        return false;
    }
    p->remaining = (size_t) st.st_size - sizeof(PCD_MAGIC) - PCD_NONCE - PCD_TAG;
    p->ctx = EVP_CIPHER_CTX_new();
    p->buf.resize(PCD_CHUNK);
    return p->ctx && EVP_DecryptInit_ex(p->ctx, EVP_aes_256_gcm(), nullptr, key.data(), nonce) == 1;
}

bool pcd_reader::read(void * dst, size_t n) {
    uint8_t * d = (uint8_t *) dst;
    if (n > p->remaining) {
        p->ok = false;
    }
    while (p->ok && n > 0) {
        const size_t step = n < PCD_CHUNK ? n : PCD_CHUNK;
        int out = 0;
        // GCM is a stream mode: out == step, so the plaintext can go straight to dst
        p->ok = read_all(p->fd, p->buf.data(), step) &&
                EVP_DecryptUpdate(p->ctx, d, &out, p->buf.data(), (int) step) == 1 && (size_t) out == step;
        d += step;
        n -= step;
        p->remaining -= step;
    }
    return p->ok;
}

bool pcd_reader::finish() {
    int out = 0;
    uint8_t tmp[32];
    return p->ok && p->remaining == 0 &&
           EVP_CIPHER_CTX_ctrl(p->ctx, EVP_CTRL_GCM_SET_TAG, PCD_TAG, p->tag) == 1 &&
           EVP_DecryptFinal_ex(p->ctx, tmp, &out) == 1;
}

#else // no OpenSSL: the disk tier is unavailable

bool pcd_available() { return false; }
bool pcd_new_key(pcd_key &) { return false; }
std::string pcd_random_name() { return ""; }

struct pcd_writer::impl {};
pcd_writer::pcd_writer() : p(std::make_unique<impl>()) {}
pcd_writer::~pcd_writer() = default;
bool pcd_writer::open(const std::string &, const pcd_key &) { return false; }
bool pcd_writer::write(const void *, size_t) { return false; }
bool pcd_writer::finish() { return false; }

struct pcd_reader::impl {};
pcd_reader::pcd_reader() : p(std::make_unique<impl>()) {}
pcd_reader::~pcd_reader() = default;
bool pcd_reader::open(const std::string &, const pcd_key &) { return false; }
bool pcd_reader::read(void *, size_t) { return false; }
bool pcd_reader::finish() { return false; }

#endif
