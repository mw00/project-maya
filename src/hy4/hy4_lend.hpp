// src/hy4/hy4_lend.hpp - HY4_LEND's bookkeeping, the part with no GPU in it: a lent expert slot's address, whether a
// start lends (and why not), whether a prompt's carve keeps the staging slots, and where the lent records lie in a
// GPU's prompt arena.  (No CUDA runtime call: tests/hy4_lend_test.cpp builds it with a plain C++17 compiler.)
//
// Between prompts a GPU's prompt arena (scratch()'s one allocation) is idle but for the token window's few buffers.
// With HY4_LEND=1 those are carved packed at the arena's start (the decode carve) and the rest holds more of the
// GPU's layers' routed experts, a blob a record - record r at top - (r + 1) rec_b, the hottest at the highest
// addresses.  A lent expert takes slot n_res + k of its layer (k: its entry in the layer's lend table), so the token
// path sees it as one in VRAM.  A prompt carve needs [0, need): the records wholly at or above need are kept.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define HY4_LEND_HD __host__ __device__ __forceinline__
#else
#define HY4_LEND_HD inline
#endif

namespace hy4 {

// An expert slot's weight address.  Slots below n1 (= the layer's n_res) are base + s * stride; slots >= n1 are lent
// and resolve through the lend table: lend[s - n1].  lend == nullptr (lending off): always base + s * stride.
HY4_LEND_HD unsigned long long slot_addr(const uint8_t* base, size_t stride, int s, const unsigned long long* lend,
                                         int n1) {
    return lend != nullptr && s >= n1 ? lend[s - n1]
                                      : (unsigned long long) (uintptr_t) base + (unsigned long long) ((size_t) s * stride);
}

// What this start has, for the on/off decision.
struct LendGate {
    bool asked = false;            // HY4_LEND set and non-zero
    bool mtp = false;              // the MTP block is loaded
    bool lend_mtp = false;         // HY4_LEND_MTP set and non-zero
    bool dfly = false;             // the DFly2 drafter is loaded
    bool lend_dfly = false;        // HY4_LEND_DFLY set and non-zero (safe: dfly_draft runs within D_W)
    int tp = 1;                    // tensor-parallel members (>1: tensor parallel)
    bool helper_split = false;     // HY4_SPLIT_HELPER (Lead+Helper / HY4_HS_HOST)
    int parallel = 1;              // --parallel N (>1: multiple conversations)
    bool gpu_fetch = false;        // HY4_FETCH's GPU fetch owns the slots
    bool kv_grow = false;          // HY4_KV_GROW is on (it renumbers slots: refused)
    int chunk = 0;                 // Tc, the prompt chunk in tokens
    int window = 0;                // W, the token window in rows
    bool experts_outside = false;  // some routed expert of a layer-running GPU is not in VRAM (CPU lane / staging)
};

// nullptr: lending on.  Otherwise the reason it is off, as the INFO line's parenthesis; the first that holds.
// Upstream's HY4_HOT hot set is not a reason: lending works beside it (a lent expert counts as one in VRAM).
inline const char* lend_off_reason(const LendGate& g) {
    if (!g.asked) return "HY4_LEND unset";
    if (g.mtp && !g.lend_mtp) return "the MTP block is loaded; HY4_LEND_MTP=1 lends beside it";
    if (g.dfly && !g.lend_dfly) return "the DFly2 drafter is loaded";
    if (g.tp > 1) return "tensor parallel";
    if (g.helper_split) return "helper split";
    if (g.parallel > 1) return "--parallel N";
    if (g.gpu_fetch) return "the GPU fetch";
    if (g.kv_grow) return "HY4_KV_GROW (it renumbers the expert slots)";
    if (g.chunk <= g.window) return "no prompt chunks (--chunk at the token window)";
    if (!g.experts_outside) return "every expert in VRAM";
    return nullptr;
}

// Does a prompt carve of T rows (T = min(n, chunk)) take the staging slots?  Yes when T >= chunk (a full chunk
// streams), or T > nostage (HY4_LEND_NOSTAGE), or HY4_PSTREAM will stream this chunk (pstream_on && T >=
// pstream_min_T) - PSTREAM writes into the staging slots, which must not overlap a kept record.
inline bool lend_carve_stage(long long T, long long chunk, long long nostage, bool pstream_on, long long pstream_min_T) {
    return T >= chunk || T > nostage || (pstream_on && T >= pstream_min_T);
}

// Record r (0 = hottest) of a GPU whose lent room ends at offset `top`, records of rec_b bytes each: offset
// top - (r + 1) * rec_b.  Records occupy [floor, top); n_records = (top - floor) / rec_b.
HY4_LEND_HD size_t lend_rec_off(size_t top, size_t rec_b, int r) { return top - (size_t) (r + 1) * rec_b; }
inline int lend_n_records(size_t floor, size_t top, size_t rec_b) {
    if (top <= floor || rec_b == 0) return 0;
    const size_t n = (top - floor) / rec_b;
    return n > (size_t) 0x7fffffff ? 0x7fffffff : (int) n;
}
// A prompt carve that needs [0, need) keeps exactly the records lying wholly at or above need: the count of r in
// [0, n_rec) with lend_rec_off(top, rec_b, r) >= need (these are r = 0 .. kept - 1).
inline int lend_kept(size_t need, size_t top, size_t rec_b, int n_rec) {
    if (n_rec <= 0 || need > top) return 0;
    if (rec_b == 0) return n_rec;   // (every record at top)
    const size_t k = (top - need) / rec_b;   // (r kept while (r + 1) rec_b <= top - need)
    return k < (size_t) n_rec ? (int) k : n_rec;
}

}  // namespace hy4
