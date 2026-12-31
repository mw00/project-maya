// Spec: docs/maya-core/spec/modules.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIP__)
#    define Q4_CLOCK_HD __host__ __device__ inline
#else
#    define Q4_CLOCK_HD inline
#endif

namespace q4::kv_clock {

// One cache per slot and attention layer. All indices are absolute four-token
// pool numbers. A zero-filled allocation is empty. No writeback on eviction:
// the mapped pages are authoritative even when a selection exceeds capacity.
struct control {
    int hand, pinned, count, used, free_count;
    uint32_t epoch;
};
struct entry {
    int key; // pool + 1
    uint32_t pin;
    bool referenced, ready, fill_channels;
};
struct group {
    int index, refs;
};

struct layout {
    int pools, capacity, groups, channels_count;
    uint64_t k_bytes, frame_bytes, channel_bytes, payload, bytes;

#if !defined(__METAL_VERSION__)
    static layout make(int ctx, int resident_cells, int nkv, int hd, int k_bits, int v_bits,
                       bool k_q4, bool v_q4) {
        if (ctx <= 0 || resident_cells <= 0 || nkv <= 0 || nkv > 1024 || hd != 256) return {};
        const bool packed = k_bits || v_bits;
        if (packed && (k_q4 || v_q4 || k_bits < 2 || k_bits > 8 || v_bits < 2 || v_bits > 8)) return {};
        layout l{};
        l.pools = (ctx - 1) / 4 + 1;
        const int requested = resident_cells <= 4096 ? 1024 : (resident_cells - 1) / 4 + 1;
        l.capacity = requested < l.pools ? requested : l.pools;
        l.groups = packed ? (l.pools + 31) / 32 : 0;
        l.channels_count = l.groups < l.capacity ? l.groups : l.capacity;
        const uint64_t slices = uint64_t(nkv) * (hd / 128);
        // Standard: [4][head][row]. Packed: [head][slice][min[4],step[4],codes[4]]
        // with the original bit-plane order. Channel factors shared across 32 pools.
        const auto plane = [=](int bits, bool q4) -> uint64_t {
            return bits ? slices * (16 + 64 * bits) : slices * 16 * (q4 ? 18 : 34);
        };
        l.k_bytes = plane(k_bits, k_q4);
        l.frame_bytes = l.k_bytes + plane(v_bits, v_q4);
        l.channel_bytes = packed ? 256 * slices : 0;
        const uint64_t metadata = sizeof(control) + sizeof(entry) * l.capacity + sizeof(group) * l.groups +
                                  sizeof(int) * (uint64_t(l.pools) + l.capacity + l.channels_count);
        l.payload = (metadata + 255) & ~uint64_t(255);
        l.bytes = (l.payload + l.frame_bytes * l.capacity + 2 * l.channel_bytes * l.channels_count + 255)
                  & ~uint64_t(255);
        return l;
    }
#endif
};

#if !defined(__METAL_VERSION__)
// Serialize reset/invalidation, planning, gather, publication, and attention
// on one stream. The planner is single-threaded. Reset after slot reuse, copy,
// restore or rewind, before the next begin(). Invalidate any rewritten group
// before pinning. Only request complete pools from sealed groups for KVarN.
class cache {
    layout l;
    uint8_t * base;
    control * state;
    entry * frames;
    group * tiles;
    int * directory; // frame + 1
    int * work;
    int * released;

    Q4_CLOCK_HD void drop(int f) {
        const int p = pool(f);
        if (p < 0) return;
        directory[p] = 0;
        if (l.groups) {
            group & g = tiles[p / 32];
            if (--g.refs == 0) released[state->free_count++] = g.index;
        }
        frames[f] = {};
    }

public:
    Q4_CLOCK_HD cache(layout spec, uint8_t * storage) : l(spec), base(storage) {
        state = reinterpret_cast<control *>(base);
        frames = reinterpret_cast<entry *>(state + 1);
        tiles = reinterpret_cast<group *>(frames + l.capacity);
        directory = reinterpret_cast<int *>(tiles + l.groups);
        work = directory + l.pools;
        released = work + l.capacity;
    }

    Q4_CLOCK_HD void reset() {
        *state = {};
        for (int i = 0; i < l.capacity; ++i) frames[i] = {};
        for (int i = 0; i < l.groups; ++i) tiles[i] = {};
        for (int i = 0; i < l.pools; ++i) directory[i] = 0;
    }

    Q4_CLOCK_HD void invalidate_tile(int tile) {
        if (tile < 0 || tile > (l.pools - 1) / 32) return;
        for (int i = tile * 32; i < l.pools && i < (tile + 1) * 32; ++i)
            if (directory[i]) drop(directory[i] - 1);
    }

    Q4_CLOCK_HD void begin() {
        state->pinned = state->count = 0;
        if (++state->epoch == 0) {
            for (int i = 0; i < l.capacity; ++i) frames[i].pin = 0;
            state->epoch = 1;
        }
    }

    Q4_CLOCK_HD int lookup(int p) const {
        if (p < 0 || p >= l.pools) return -1;
        const int f = directory[p] - 1;
        return f >= 0 && frames[f].ready ? f : -1;
    }

    // First pass retains every hit, even those near the end of a segment.
    Q4_CLOCK_HD void pin(int p) {
        const int f = lookup(p);
        if (f < 0) return;
        entry & e = frames[f];
        if (e.pin != state->epoch) ++state->pinned;
        e.pin = state->epoch;
        e.referenced = true;
    }

    // Second pass reserves unique misses. Overflow falls back to mapped KV.
    Q4_CLOCK_HD void request(int p) {
        if (p < 0 || p >= l.pools || !state->epoch || directory[p] || state->pinned == l.capacity) return;
        for (;;) {
            const int f = state->hand;
            if (++state->hand == l.capacity) state->hand = 0;
            entry & e = frames[f];
            if (e.pin == state->epoch) continue;
            if (e.referenced) {
                e.referenced = false;
                continue;
            }
            drop(f);
            e = {p + 1, state->epoch, true, false, false};
            if (l.groups) {
                group & g = tiles[p / 32];
                if (g.refs++ == 0) {
                    g.index = state->free_count ? released[--state->free_count] : state->used++;
                    e.fill_channels = true;
                }
            }
            directory[p] = f + 1;
            work[state->count++] = f;
            ++state->pinned;
            return;
        }
    }

    Q4_CLOCK_HD int pending_count() const { return state->count; }
    Q4_CLOCK_HD int pending(int i) const { return work[i]; }
    Q4_CLOCK_HD int pool(int f) const { return frames[f].key - 1; }
    Q4_CLOCK_HD bool fill_channels(int f) const { return frames[f].fill_channels; }
    Q4_CLOCK_HD uint8_t * rows(int f, bool value) const {
        return base + l.payload + f * l.frame_bytes + (value ? l.k_bytes : 0);
    }
    Q4_CLOCK_HD uint8_t * channels(int f, bool value) const {
        if (!l.groups) return nullptr;
        return base + l.payload + l.capacity * l.frame_bytes +
               (2 * tiles[pool(f) / 32].index + int(value)) * l.channel_bytes;
    }
    // One writer per pending frame. Every gather (including shared channel
    // factors) must finish before any consumer can observe the new directory.
    Q4_CLOCK_HD void publish(int f) { frames[f].ready = true; }
};

#endif

} // namespace q4::kv_clock

#undef Q4_CLOCK_HD
