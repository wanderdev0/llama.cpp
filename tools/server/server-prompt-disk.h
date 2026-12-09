#pragma once

// encrypted files for the prompt cache's disk tier (slop fork)
//
// a file is "PCD1", a 12-byte nonce, the AES-256-GCM ciphertext and the 16-byte tag. the key is
// made when the cache starts and is never written anywhere, so every file is unreadable once the
// process is gone - deleting files on an SSD does not reliably erase them, this makes it not matter

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

using pcd_key = std::array<uint8_t, 32>;

// false when the build has no OpenSSL, the disk tier is then unavailable
bool pcd_available();

bool pcd_new_key(pcd_key & key);

// a random file name: hex, no relation to the prompt
std::string pcd_random_name();

struct pcd_writer {
    pcd_writer();
    ~pcd_writer();

    // creates the file, 0600, fails if it exists
    bool open(const std::string & path, const pcd_key & key);
    bool write(const void * src, size_t n);
    // writes the tag and closes; false if anything failed, the file is then removed
    bool finish();

    size_t n_written() const { return n_bytes; }

private:
    struct impl;
    std::unique_ptr<impl> p;
    size_t n_bytes = 0;
};

struct pcd_reader {
    pcd_reader();
    ~pcd_reader();

    bool open(const std::string & path, const pcd_key & key);
    // decrypts the next n bytes into dst. the data is NOT authenticated until finish() returns true
    bool read(void * dst, size_t n);
    // checks that the whole file was read and the tag matches
    bool finish();

private:
    struct impl;
    std::unique_ptr<impl> p;
};
