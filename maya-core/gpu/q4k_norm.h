// Project Maya - Maya-Core
//
// q4k_norm.h - RMSNorm and its variants, and the IMRoPE rotation on the device (docs/maya-core/GPU_DESIGN.md 4.4, 4.5;
// row G5 of section 8). The arguments are gpu/q4a_norm.h's.
//
//   q4k_norm_row(it, live, x, n, eps, w, post, z, rope, n_rot, store, tile)
//       one row by the calling 16-group: ss = canonical dot(x, x) (5.3; the bits of q4_dot16), mean = ss / n,
//       scale = 1 / sqrt(mean + eps), then per value, each a separate rounding in this order: x*scale, *w, *post,
//       *sigmoid(z) (q4x_sigmoid), and the NeoX rotation of pairs (i, i + n_rot/2) with the (cos, sin) pairs of
//       `rope` (x0*c - x1*s, x0*s + x1*c, no FMA: q4_ref.cpp rope_apply). store(e, v) receives value e. Every lane
//       of the sub-group calls it (rule R5); a 16-group without a row passes live = false and stores nothing.
//       With a tile (q4k_norm_tile_floats(n) floats of group-local memory per 16-group) the sum's loads are
//       coalesced through it (q4k_sumsq16_staged) and every thread of the work-group calls it with the same n; with
//       tile = nullptr it needs no barrier (q4k_sumsq16). Lane l stores the values l, l + 16, ... (and both values of
//       its pairs) after it has read every value of the row, so y may be x. Other kernels that fuse a norm (the GDN
//       L2 norm, attention's q / k norm + RoPE + KV write) call it with their own addressing and store.
//   q4k_norm<NT = 256>(it, lds, q4a_norm)   one 16-group per row, grid (ceil(rows / (NT/16))), q4a_norm_lds_bytes
//   q4k_rope<NT = 256>(it, lds, q4a_rope)   the rotation alone: a thread per pair (and per value past n_rot),
//                                           grid (ceil((n_rot/2 + n - n_rot) / NT), min(rows, 65535))
//
// Numerics: canonical (5.3, 5.4): the same bits at every sub-group width and on every backend, and the same bits as
// the CPU twins of tests/maya-core/gpu/q4c_norm.h (class B). The reference (q4_ref.cpp rms_norm_row) sums the squares in
// double and calls the platform's exp: U(4) against its dumps (4.4). The rotation is the reference's bit for bit.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - build_norm / ggml_rms_norm (graph.cpp:2026-2034,
// ops.cpp:4263-4270), the GDN L2 norm (models.h:14) and gated norm (qwen4exp.cpp:714-724), IMRoPE rotate_pairs
// (ops.cpp:6423). The code here is written for this engine.

#pragma once

#include "q4_gpu.h"
#include "q4a_norm.h"

#if !defined(__METAL_VERSION__)
#    include "../q4_gguf.h"  // q4::error (the host checks)

#    include <string>
#endif

// stores value e of a row into an FP32 row
struct q4k_store_f32 {
    float * y;

    Q4_DEV void operator()(int e, float v) const { y[e] = v; }
};

// The inputs of value e of a normed row, loaded apart from the arithmetic so that a batch of loads is in flight
// together (q4k_norm_row): x[e], w[e] (1 without a weight) and z[e] (0 without a gate); `ok` false loads nothing.
struct q4k_norm_in {
    float x, w, z;
};

Q4_DEV q4k_norm_in q4k_norm_load(const float * x, const float * w, const float * z, int e, bool ok) {
    q4k_norm_in v;
    v.x = ok ? x[e] : 0.0f;
    v.w = ok && w != nullptr ? w[e] : 1.0f;
    v.z = ok && z != nullptr ? z[e] : 0.0f;
    return v;
}

// value e of a normed row before the rotation: x*scale, then *w, *post, *sigmoid(z), each a rounding of its own
Q4_DEV float q4k_norm_apply(const q4k_norm_in & v, float scale, bool has_w, float post, bool has_z) {
    float t = v.x * scale;
    if (has_w) {
        t = t * v.w;
    }
    if (post != 1.0f) {
        t = t * post;
    }
    if (has_z) {
        t = t * q4x_sigmoid(v.z);
    }
    return t;
}

// The canonical dot product of x[0..n) with itself (5.3; the bits of q4_dot16(it, x, x, n)): lane l's fma chain over
// its segments of LR = q4_seg_len(n) values, each segment's LR values loaded before its chain (a chain that loads as
// it goes waits a memory latency per value), then q4_sum16. Every lane of the 16-group calls it (rule R5).
template <int LR>
Q4_DEV float q4k_sumsq_lane(const float * x, int n, int l) {
    float acc = 0.0f;
    for (int s = l; s * LR < n; s += 16) {
        const int e0 = s * LR;
        if (e0 + LR <= n) {
            float v[LR];
            Q4_UNROLL
            for (int j = 0; j < LR; ++j) {
                v[j] = x[e0 + j];
            }
            Q4_UNROLL
            for (int j = 0; j < LR; ++j) {
                acc = q4x_fma(v[j], v[j], acc);
            }
        } else {
            for (int e = e0; e < n; ++e) {
                acc = q4x_fma(x[e], x[e], acc);
            }
        }
    }
    return acc;
}

Q4_DEV float q4k_sumsq16(const q4_item & it, const float * x, int n) {
    const int l   = q4_lane16(it);
    float     acc = 0.0f;
    switch (q4_seg_len(n)) {
        case 32: acc = q4k_sumsq_lane<32>(x, n, l); break;
        case 16: acc = q4k_sumsq_lane<16>(x, n, l); break;
        case 8: acc = q4k_sumsq_lane<8>(x, n, l); break;
        case 4: acc = q4k_sumsq_lane<4>(x, n, l); break;
        case 2: acc = q4k_sumsq_lane<2>(x, n, l); break;
        default: acc = q4k_sumsq_lane<1>(x, n, l); break;
    }
    return q4_sum16(it, acc);
}

// The same sum with coalesced loads, staged through group-local memory: in round k the 16-group loads the values of
// its segments 16k .. 16k + 15 (16 * LR consecutive values, lane l the values l, l + 16, ...) into its tile (16 rows
// of LR + 1 floats: the padding keeps the reads free of bank conflicts), and lane l runs its chain over row l. The
// direct form loads 16 * LR-strided values per instruction, a cache line per lane on long rows (4 rows of 2048 on a
// V100: 8 us direct, 5 us staged, kernel time less an empty kernel's). Calls q4_sync: every thread of the work-group
// calls it with the same n (a 16-group without a row passes live = false). `tile` is this 16-group's 16 * (LR + 1)
// floats.
template <int LR>
Q4_DEV float q4k_sumsq_staged_lane(const q4_item & it, const float * x, int n, bool live, float * tile) {
    const int l   = q4_lane16(it);
    float     acc = 0.0f;
    for (int b = 0; b < n; b += 16 * LR) {
        float v[LR];  // every load of the round in flight before the first store to the tile (which may alias x)
        Q4_UNROLL
        for (int m = 0; m < LR; ++m) {
            const int e = b + l + 16 * m;
            v[m]        = live && e < n ? x[e] : 0.0f;
        }
        Q4_UNROLL
        for (int m = 0; m < LR; ++m) {
            const int idx                          = l + 16 * m;
            tile[(idx / LR) * (LR + 1) + idx % LR] = v[m];
        }
        q4_sync(it);
        const int e0 = b + l * LR;
        Q4_UNROLL
        for (int j = 0; j < LR; ++j) {
            if (e0 + j < n) {
                const float v = tile[l * (LR + 1) + j];
                acc           = q4x_fma(v, v, acc);
            }
        }
        q4_sync(it);
    }
    return acc;
}

Q4_DEV float q4k_sumsq16_staged(const q4_item & it, const float * x, int n, bool live, float * tile) {
    float acc = 0.0f;
    switch (q4_seg_len(n)) {
        case 32: acc = q4k_sumsq_staged_lane<32>(it, x, n, live, tile); break;
        case 16: acc = q4k_sumsq_staged_lane<16>(it, x, n, live, tile); break;
        case 8: acc = q4k_sumsq_staged_lane<8>(it, x, n, live, tile); break;
        case 4: acc = q4k_sumsq_staged_lane<4>(it, x, n, live, tile); break;
        case 2: acc = q4k_sumsq_staged_lane<2>(it, x, n, live, tile); break;
        default: acc = q4k_sumsq_staged_lane<1>(it, x, n, live, tile); break;
    }
    return q4_sum16(it, acc);
}

// floats of the tile of one 16-group (q4k_sumsq16_staged) for rows of n values
Q4_HD int q4k_norm_tile_floats(int n) {
    return 16 * (q4_seg_len(n) + 1);
}

template <class Store>
Q4_DEV void q4k_norm_row(const q4_item & it, bool live, const float * x, int n, float eps, const float * w, float post,
                         const float * z, const float * rope, int n_rot, const Store & store, float * tile) {
    // every lane of the 16-group (rule R5); staged: every thread of the work-group, with the same n
    const float ss = tile != nullptr ? q4k_sumsq16_staged(it, x, n, live, tile) : q4k_sumsq16(it, x, live ? n : 0);
    if (!live) {
        return;
    }
    const float mean  = ss / (float) n;
    const float scale = 1.0f / q4_sqrtf(mean + eps);
    const int   l     = q4_lane16(it);
    const int   n_half  = rope != nullptr ? n_rot / 2 : 0;
    const bool  has_w = w != nullptr;
    const bool  has_z = z != nullptr;
    // Batches of B values per lane in three phases (every load, then the arithmetic, then every store): the output
    // may alias the inputs, so a compiler keeps each load after the stores before it, and one value at a time would
    // wait a memory latency each (4 rows of 2048 on a V100: 27 us one value at a time, 6 us in batches of 8).
    constexpr int B = 8;
    for (int i0 = l; i0 < n_half; i0 += 16 * B) {
        q4k_norm_in a0[B], a1[B];
        float       c[B], s[B];
        Q4_UNROLL
        for (int j = 0; j < B; ++j) {
            const int  i  = i0 + 16 * j;
            const bool ok = i < n_half;
            a0[j]         = q4k_norm_load(x, w, z, i, ok);
            a1[j]         = q4k_norm_load(x, w, z, i + n_half, ok);
            c[j]          = ok ? rope[2 * i] : 0.0f;
            s[j]          = ok ? rope[2 * i + 1] : 0.0f;
        }
        float y0[B], y1[B];
        Q4_UNROLL
        for (int j = 0; j < B; ++j) {
            const float x0 = q4k_norm_apply(a0[j], scale, has_w, post, has_z);
            const float x1 = q4k_norm_apply(a1[j], scale, has_w, post, has_z);
            y0[j]          = x0 * c[j] - x1 * s[j];
            y1[j]          = x0 * s[j] + x1 * c[j];
        }
        Q4_UNROLL
        for (int j = 0; j < B; ++j) {
            const int i = i0 + 16 * j;
            if (i < n_half) {
                store(i, y0[j]);
                store(i + n_half, y1[j]);
            }
        }
    }
    for (int e0 = 2 * n_half + l; e0 < n; e0 += 16 * B) {
        q4k_norm_in in[B];
        Q4_UNROLL
        for (int j = 0; j < B; ++j) {
            const int e = e0 + 16 * j;
            in[j]       = q4k_norm_load(x, w, z, e, e < n);
        }
        float v[B];
        Q4_UNROLL
        for (int j = 0; j < B; ++j) {
            v[j] = q4k_norm_apply(in[j], scale, has_w, post, has_z);
        }
        Q4_UNROLL
        for (int j = 0; j < B; ++j) {
            const int e = e0 + 16 * j;
            if (e < n) {
                store(e, v[j]);
            }
        }
    }
}

template <int NT>
Q4_DEV void q4k_norm(const q4_item & it, unsigned char * lds, const q4a_norm & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_norm: NT is a multiple of 64, at most Q4_NT_MAX");
    const int     tf   = q4k_norm_tile_floats(a.n);
    float *       tile = q4_lds_take<float>(lds, (size_t) (NT / 16) * tf) + q4_group16(it) * tf;
    const int     r    = it.bx() * (NT / 16) + q4_group16(it);
    const bool    live = r < a.rows;
    const int64_t rr   = live ? r : 0;
    const float * w    = a.w != nullptr ? a.w + (int64_t) (r % a.w_groups) * a.n : nullptr;
    const float * z    = a.z != nullptr ? a.z + rr * a.ldz : nullptr;
    const float * rope = a.rope != nullptr ? a.rope + (int64_t) (r / a.rope_rows_per) * a.rope_ld : nullptr;
    q4k_norm_row(it, live, a.x + rr * a.ldx, a.n, a.eps, w, a.post, z, rope, a.n_rot,
                 q4k_store_f32{ a.y + rr * a.ldy }, tile);
}

template <int NT>
Q4_DEV void q4k_rope(const q4_item & it, unsigned char * lds, const q4a_rope & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_rope: NT is a multiple of 64, at most Q4_NT_MAX");
    (void) lds;
    const int n_half = a.n_rot / 2;
    const int j    = it.bx() * NT + it.tid();
    if (j >= n_half + (a.n - a.n_rot)) {
        return;
    }
    for (int r = it.by(); r < a.rows; r += it.nby()) {
        const float * x = a.x + (int64_t) r * a.ldx;
        float *       y = a.y + (int64_t) r * a.ldy;
        if (j < n_half) {
            const float * row = a.rope + (int64_t) (r / a.rope_rows_per) * a.rope_ld;
            const float   c   = row[2 * j];
            const float   s   = row[2 * j + 1];
            const float   x0  = x[j];
            const float   x1  = x[j + n_half];
            const float   y0  = x0 * c - x1 * s;
            const float   y1  = x0 * s + x1 * c;
            y[j]              = y0;
            y[j + n_half]       = y1;
        } else {
            const int e = a.n_rot + (j - n_half);
            y[e]        = x[e];
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// host side of the launchers (gpu/q4g_norm.cu, sycl/q4s_norm.cpp)

constexpr int q4k_norm_nt = 256;  // the work-group size of every norm and rope launch (rule R4)

#if !defined(__METAL_VERSION__)  // the host side: the Metal compiler reads only the kernels above

// the grids: q4k_norm one 16-group per row; q4k_rope a thread per pair and per copied value, rows along y
inline unsigned q4a_norm_groups(const q4a_norm & a) {
    return (unsigned) (((int64_t) a.rows + q4k_norm_nt / 16 - 1) / (q4k_norm_nt / 16));
}

// group-local bytes of a q4k_norm launch: a tile per 16-group (33 KiB at most, for rows of 512 values or more)
inline size_t q4a_norm_lds_bytes(const q4a_norm & a) {
    return (size_t) (q4k_norm_nt / 16) * (size_t) q4k_norm_tile_floats(a.n) * sizeof(float);
}

inline unsigned q4a_rope_groups_x(const q4a_rope & a) {
    const int64_t m = a.n_rot / 2 + (a.n - a.n_rot);
    return (unsigned) ((m + q4k_norm_nt - 1) / q4k_norm_nt);
}

inline unsigned q4a_rope_groups_y(const q4a_rope & a) {
    return (unsigned) (a.rows < 65535 ? a.rows : 65535);
}

// the checks of a launch, before anything is queued: throws q4::error naming what is wrong
inline void q4a_check_norm(const q4a_norm & a) {
    std::string why;
    if (a.rows < 0) {
        why = "rows < 0";
    } else if (a.rows == 0) {
        return;
    } else if (a.n <= 0) {
        why = "n must be positive";
    } else if (a.x == nullptr || a.y == nullptr) {
        why = "missing x or y";
    } else if (a.ldx < a.n || a.ldy < a.n) {
        why = "ldx and ldy must be at least n";
    } else if ((const void *) a.x == (const void *) a.y && a.ldx != a.ldy) {
        why = "in place (y == x) needs ldy == ldx";
    } else if (a.w != nullptr && a.w_groups < 1) {
        why = "w_groups must be at least 1";
    } else if (a.z != nullptr && a.ldz < a.n) {
        why = "ldz must be at least n";
    } else if (a.rope != nullptr && (a.n_rot < 0 || a.n_rot % 2 != 0 || a.n_rot > a.n)) {
        why = "n_rot must be even, 0 .. n";
    } else if (a.rope != nullptr && (a.rope_rows_per < 1 || a.rope_ld < a.n_rot)) {
        why = "rope_rows_per must be at least 1 and rope_ld at least n_rot";
    }
    if (!why.empty()) {
        throw q4::error("norm: " + why + " (rows " + std::to_string(a.rows) + ", n " + std::to_string(a.n) + ")");
    }
}

inline void q4a_check_rope(const q4a_rope & a) {
    std::string why;
    if (a.rows < 0) {
        why = "rows < 0";
    } else if (a.rows == 0) {
        return;
    } else if (a.n <= 0) {
        why = "n must be positive";
    } else if (a.x == nullptr || a.y == nullptr || a.rope == nullptr) {
        why = "missing x, y or rope";
    } else if (a.ldx < a.n || a.ldy < a.n) {
        why = "ldx and ldy must be at least n";
    } else if ((const void *) a.x == (const void *) a.y && a.ldx != a.ldy) {
        why = "in place (y == x) needs ldy == ldx";
    } else if (a.n_rot < 0 || a.n_rot % 2 != 0 || a.n_rot > a.n) {
        why = "n_rot must be even, 0 .. n";
    } else if (a.rope_rows_per < 1 || a.rope_ld < a.n_rot) {
        why = "rope_rows_per must be at least 1 and rope_ld at least n_rot";
    }
    if (!why.empty()) {
        throw q4::error("rope: " + why + " (rows " + std::to_string(a.rows) + ", n " + std::to_string(a.n) + ")");
    }
}

// the launchers (gpu/q4g_norm.cu for CUDA, HIP and the emulation; sycl/q4s_norm.cpp for SYCL): queued on the stream,
// a bad argument throws q4::error before anything is queued
#if defined(Q4_GPU_SYCL)
void q4s_norm(sycl::queue & q, const q4a_norm & a);
void q4s_rope(sycl::queue & q, const q4a_rope & a);
void q4s_norm_check(sycl::queue & q);  // at context creation (rule R4): every instance runs NT items here
#else
void q4g_norm(q4g_stream_t s, const q4a_norm & a);
void q4g_rope(q4g_stream_t s, const q4a_rope & a);
void q4g_norm_check();  // at context creation (rule R4): every instance runs NT threads on the current device
#endif
#endif  // !__METAL_VERSION__
