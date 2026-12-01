// Header-only XXH3 (64-bit) wrapper.
//
// XXH_INLINE_ALL embeds the xxHash implementation from <xxhash.h>, so the
// engine keeps its "header-only, no extra link target" property.
#pragma once

#define XXH_INLINE_ALL
#include <xxhash.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ling::hash {

inline uint64_t xxh3(const void* data, size_t len, uint64_t seed = 0) {
    return (uint64_t) XXH3_64bits_withSeed(data, len, (XXH64_hash_t) seed);
}

// Incremental XXH3 for checkpoint ids.  The object owns an XXH3 state.
class Xxh3 {
public:
    explicit Xxh3(uint64_t seed = 0) {
        state_ = XXH3_createState();
        reset(seed);
    }
    ~Xxh3() {
        if (state_) XXH3_freeState(state_);
    }
    Xxh3(const Xxh3&) = delete;
    Xxh3& operator=(const Xxh3&) = delete;

    void reset(uint64_t seed = 0) {
        seed_ = seed;
        if (state_) XXH3_64bits_reset_withSeed(state_, (XXH64_hash_t) seed);
    }

    void update(const void* data, size_t len) {
        if (state_ && len) XXH3_64bits_update(state_, data, len);
    }

    uint64_t digest() const {
        return state_ ? (uint64_t) XXH3_64bits_digest(state_) : 0;
    }

private:
    XXH3_state_t* state_ = nullptr;
    uint64_t seed_ = 0;
};

}  // namespace ling::hash
