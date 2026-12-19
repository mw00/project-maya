// Project Maya - qwen4moe
//
// gpu/q4a_common.h - the argument pieces every kernel family that touches a sequence uses (docs/qwen4moe/GPU_DESIGN.md,
// section 4.14), so that the step planner (q4_dev_step.h, G1), the backend (G12) and the kernels agree on one layout:
//   q4a_seq    the live sizes of a step (the device copy of the record of 3.8);
//   q4a_state  one layer's part of the per-sequence state block (3.7);
//   q4a_kv     one attention layer's view of the KV pages (3.6);
// and the address arithmetic on them, for host and device (Q4A_HD). Plain structs of pointers and integers, passed by
// value inside the families' argument structs. The offsets come from q4_plan_state / q4_plan_kv (q4_dev_step.h).

#pragma once

#include "q4_dev_step.h"  // q4_step

#include <cstddef>
#include <cstdint>

// Q4A_HD: callable from host and device code (__host__ __device__ under nvcc and clang HIP; inline elsewhere: the
// host, SYCL, which compiles the same function for the device, and the CPU emulation).
#if defined(__CUDACC__) || defined(__HIP__)
#    define Q4A_HD __host__ __device__ inline
#else
#    define Q4A_HD inline
#endif

struct q4a_seq {             // the live sizes of a step, read on the device (a graph replays them, 6.3)
    const q4_step * step;    // device copy of the record (3.8): T, n0, slot, n_pools, pool0, offsets
    const uint8_t * rec;     // the record's base; the off_* fields are byte offsets from it
    int32_t         T_cap;   // what the grid is sized for: 1 in a decode graph, else n_ubatch
};

struct q4a_state {           // one layer's part of the per-sequence block (3.7)
    uint8_t * base       = nullptr;  // slot s (a sequence or a restore point) at base + s*slot_bytes
    uint64_t  slot_bytes = 0;
    uint64_t  off        = 0;        // this layer's part in a slot: GDN conv window then state, PLE history,
    uint8_t * win        = nullptr;  // optional verify-window snapshots [T-1][slot_bytes] (nullptr outside window)
    uint8_t * snap_prev  = nullptr;  // optional single restore-point snapshot at token T-2 (after T-1 tokens)
};                                   // QSA unfinished pool, last_h (offsets from q4_plan_state)

struct q4a_kv {              // one attention layer's view of the KV pages (3.6)
    uint8_t *       pages;       // page p at pages + p*page_bytes; a page holds page_cells cells of every
    uint64_t        page_bytes;  // attention layer on this device
    int32_t         page_cells;  // lcm(256, kp)
    const int32_t * page_tab;    // [n_seq_max][max_pages]: the page of each block of page_cells cells, per slot
    int32_t         max_pages;
    uint64_t        k_off, v_off;  // this layer's K and V in a page: [page_cells][nkv] rows of hd values of kv_type
    uint64_t        kp_off;        // this layer's pooled keys in a page: [page_cells / kp] rows of idim values of
                                   // kv_type (QSA layers; the unfinished pool's raw keys, in the state, likewise)
    uint32_t        kv_type;       // T_F16, T_Q8_0 or T_F32
    int32_t         nkv, hd;
    const int32_t * cell_pos;      // [n_seq_max][n_ctx][3]: t, y, x of every cell (dense mask, pool RoPE rows)
    int32_t         n_ctx;
};

// The KV types, numbered as the GGUF type ids (q4::T_F32, q4::T_F16, q4::T_Q8_0; q4_dev_step.cpp checks the match).
enum : uint32_t {
    q4a_kv_f32  = 0,
    q4a_kv_f16  = 1,
    q4a_kv_q8_0 = 8,
};

// ---------------------------------------------------------------------------------------------------------------
// the record

template <class E> Q4A_HD const E * q4a_rec_at(const q4a_seq & q, uint32_t off) {
    return reinterpret_cast<const E *>(q.rec + off);
}

Q4A_HD const int32_t * q4a_tok(const q4a_seq & q) {  // [T]
    return q4a_rec_at<int32_t>(q, q.step->off_tok);
}

Q4A_HD const int32_t * q4a_pin(const q4a_seq & q) {  // [T][4]: t, y, x, z
    return q4a_rec_at<int32_t>(q, q.step->off_pin);
}

Q4A_HD const float * q4a_rope_rows(const q4a_seq & q) {  // [T][n_rot]: (cos, sin) pairs
    return q4a_rec_at<float>(q, q.step->off_rope);
}

Q4A_HD const float * q4a_rope_pool_rows(const q4a_seq & q) {  // [n_pools - pool0][n_rot]
    return q4a_rec_at<float>(q, q.step->off_rope_pool);
}

Q4A_HD const float * q4a_embd(const q4a_seq & q) {  // [T][E]
    return q4a_rec_at<float>(q, q.step->off_embd);
}

Q4A_HD const float * q4a_ple_rows(const q4a_seq & q) {  // [T][E]
    return q4a_rec_at<float>(q, q.step->off_ple);
}

Q4A_HD const int32_t * q4a_out(const q4a_seq & q) {  // [n_out]
    return q4a_rec_at<int32_t>(q, q.step->off_out);
}

Q4A_HD const float * q4a_mtp_h(const q4a_seq & q) {  // [D]
    return q4a_rec_at<float>(q, q.step->off_mtp_h);
}

// ---------------------------------------------------------------------------------------------------------------
// the state block

Q4A_HD uint8_t * q4a_state_at(const q4a_state & st, int32_t slot) {
    return st.base + (uint64_t) slot * st.slot_bytes + st.off;
}

Q4A_HD uint8_t * q4a_state_win_at(const q4a_state & st, int32_t snap) {
    return st.win + (uint64_t) snap * st.slot_bytes + st.off;
}

Q4A_HD uint8_t * q4a_state_snap_prev(const q4a_state & st) {
    return st.snap_prev + st.off;
}

// ---------------------------------------------------------------------------------------------------------------
// the KV pages

// bytes of one K or V row of hd values (q4::row_bytes for the three KV types)
Q4A_HD uint64_t q4a_kv_row_bytes(uint32_t kv_type, int32_t hd) {
    return kv_type == q4a_kv_f16    ? (uint64_t) hd * 2u
           : kv_type == q4a_kv_q8_0 ? (uint64_t) (hd / 32) * 34u
                                    : (uint64_t) hd * 4u;
}

// the page of cell c of the sequence in slot s (-1: none)
Q4A_HD int32_t q4a_page(const q4a_kv & kv, int32_t s, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600 && __CUDA_ARCH__ < 700
    const int32_t * pt = reinterpret_cast<const int32_t *>((uintptr_t) kv.page_tab & ~1ull);
    return pt[(int64_t) s * kv.max_pages + c / kv.page_cells];
#else
    return kv.page_tab[(int64_t) s * kv.max_pages + c / kv.page_cells];
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600 && __CUDA_ARCH__ < 700
// base pointer of KV page p for Pascal hybrid KV (tagged page_tab bit 0, 16-byte header placed right before page_tab
// so struct q4a_kv and sm_70..120 SASS remain byte-identical)
Q4A_HD uint8_t * q4a_page_base(const q4a_kv & kv, int32_t p) {
    if (((uintptr_t) kv.page_tab & 1ull) != 0ull) {
        const uint64_t * hdr = reinterpret_cast<const uint64_t *>((uintptr_t) kv.page_tab & ~1ull) - 2;
        if (p >= (int32_t) hdr[1]) {
            return reinterpret_cast<uint8_t *>(hdr[0]) + (uint64_t) (p - (int32_t) hdr[1]) * kv.page_bytes;
        }
    }
    return kv.pages + (uint64_t) p * kv.page_bytes;
}
#endif

// cell c's K row of kv head h: pages + page*page_bytes + k_off + ((c % page_cells)*nkv + h)*row_bytes(kv_type, hd)
Q4A_HD uint8_t * q4a_k_row(const q4a_kv & kv, int32_t s, int32_t c, int32_t h) {
    const int32_t p = q4a_page(kv, s, c);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600 && __CUDA_ARCH__ < 700
    return q4a_page_base(kv, p) + kv.k_off +
           ((uint64_t) (c % kv.page_cells) * (uint64_t) kv.nkv + (uint64_t) h) * q4a_kv_row_bytes(kv.kv_type, kv.hd);
#else
    return kv.pages + (uint64_t) p * kv.page_bytes + kv.k_off +
           ((uint64_t) (c % kv.page_cells) * (uint64_t) kv.nkv + (uint64_t) h) * q4a_kv_row_bytes(kv.kv_type, kv.hd);
#endif
}

// cell c's V row of kv head h (the same arithmetic at v_off)
Q4A_HD uint8_t * q4a_v_row(const q4a_kv & kv, int32_t s, int32_t c, int32_t h) {
    const int32_t p = q4a_page(kv, s, c);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600 && __CUDA_ARCH__ < 700
    return q4a_page_base(kv, p) + kv.v_off +
           ((uint64_t) (c % kv.page_cells) * (uint64_t) kv.nkv + (uint64_t) h) * q4a_kv_row_bytes(kv.kv_type, kv.hd);
#else
    return kv.pages + (uint64_t) p * kv.page_bytes + kv.v_off +
           ((uint64_t) (c % kv.page_cells) * (uint64_t) kv.nkv + (uint64_t) h) * q4a_kv_row_bytes(kv.kv_type, kv.hd);
#endif
}

// pool k's pooled key (a row of idim values of kv_type, as llama.cpp's indexer cache holds it: design 3.6): in the
// page of its first cell k*kp, entry (k*kp % page_cells) / kp
Q4A_HD uint8_t * q4a_pool_key(const q4a_kv & kv, int32_t s, int32_t k, int32_t kp, int32_t idim) {
    const int32_t c0 = k * kp;
    const int32_t p  = q4a_page(kv, s, c0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600 && __CUDA_ARCH__ < 700
    return q4a_page_base(kv, p) + kv.kp_off +
           (uint64_t) ((c0 % kv.page_cells) / kp) * q4a_kv_row_bytes(kv.kv_type, idim);
#else
    return kv.pages + (uint64_t) p * kv.page_bytes + kv.kp_off +
           (uint64_t) ((c0 % kv.page_cells) / kp) * q4a_kv_row_bytes(kv.kv_type, idim);
#endif
}

// raw key j (0 <= j < kp) of the unfinished pool of a QSA layer in slot s of the state block (3.7): [kp] rows of
// idim values of kv_type, rounded when written
Q4A_HD uint8_t * q4a_pool_raw_key(const q4a_state & st, int32_t s, int32_t j, uint32_t kv_type, int32_t idim) {
    return q4a_state_at(st, s) + (uint64_t) j * q4a_kv_row_bytes(kv_type, idim);
}

// cell c's position (t, y, x) in slot s
Q4A_HD const int32_t * q4a_cell_pos(const q4a_kv & kv, int32_t s, int32_t c) {
    return kv.cell_pos + ((int64_t) s * kv.n_ctx + c) * 3;
}
