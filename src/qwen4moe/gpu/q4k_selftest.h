// Project Maya - qwen4moe
//
// q4k_selftest.h - the self-test body of the portability layer (package G0 of docs/qwen4moe/GPU_DESIGN.md). One body,
// instantiated for every work-group size the rules allow (64, 128, 256, 512), that calls every helper of q4_gpu.h:
//   - tools/qwen4/gpu_compile_check.sh compiles it as device code for every CUDA, AMD and Intel target, through the
//     entry points of q4g_selftest.cu (CUDA, HIP) and src/qwen4moe/sycl/q4s_selftest.cpp (SYCL), so a change to
//     q4_gpu.h that breaks a template, a shuffle or a launch on some target fails the gate;
//   - the G0 tests run it on a GPU and on the CPU emulation and compare: every output except info[0] (the sub-group
//     width) has the same bits at every sub-group width (the transcendental slot tf[3] only within one math library).
#pragma once

#include "q4_gpu.h"

// The outputs, for n_groups work-groups of NT threads (thread t of group g):
//   tf[(g * NT + t) * Q4K_ST_TF + k]  k = 0: q4_sum16, 1: q4_max16, 2: shuffles, group-local memory and exact
//                                     conversions, 3: the math wrappers and activation functions
//   ti[(g * NT + t) * Q4K_ST_TI + k]  k = 0: Q4K_ST_FLAGS when every lane and sub-group identity holds, 1: int8 dots
//   gf[g * Q4K_ST_GF + k]             k = 0: q4_block_sum16, 1: q4_block_max
//   gi[g * Q4K_ST_GI + k]             integer atomics, zeroed before the launch: k = 0 ends at NT, k = 1 at 2 * NT
//   info[0]                           Q4_WARP (written by thread 0 of group 0)
#define Q4K_ST_TF    4
#define Q4K_ST_TI    2
#define Q4K_ST_GF    2
#define Q4K_ST_GI    2
#define Q4K_ST_FLAGS 127

// The group-local memory the body carves (q4_lds_take rounds each piece up to 16 bytes)
Q4_HD size_t q4k_selftest_lds_bytes(int nt) {
    const size_t red = ((size_t) Q4_RED_FLOATS(nt) * sizeof(float) + 15) & ~(size_t) 15;
    return 2 * red + (((size_t) nt * sizeof(float) + 15) & ~(size_t) 15);
}

// A host-callable helper with an unrolled loop (Q4_UNROLL must expand to nothing in the host passes, where g++ and
// MSVC reject unknown pragmas under -Werror and /WX): the segments of 16 lanes that cover k, k / 2, k / 4 and k / 8
// elements in the canonical dot-product order.
Q4_HD int q4k_selftest_segments(int k) {
    int n = 0;
    Q4_UNROLL
    for (int i = 0; i < 4; ++i) {
        const int ki = k >> i;
        const int w  = 16 * q4_seg_len(ki);
        n += (ki + w - 1) / w;
    }
    return n;
}

template <int NT>
Q4_DEV void q4k_selftest(const q4_item & it, const float * x, float * tf, int * ti, float * gf, int * gi, int * info,
                         unsigned char * lds) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_selftest: 64 to Q4_NT_MAX threads, a multiple of 64");
    float * red_s = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    float * red_m = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    float * stage = q4_lds_take<float>(lds, NT);

    const int    t  = it.tid();
    const int    g  = it.bx();
    const size_t i  = (size_t) g * NT + (size_t) t;
    const float  v  = x[i];
    float *      o  = tf + i * Q4K_ST_TF;
    int *        oi = ti + i * Q4K_ST_TI;

    // the canonical reductions over groups of 16 lanes: the same bits at every sub-group width
    const float m16 = q4_max16(it, v);
    o[0]            = q4_sum16(it, v);
    o[1]            = m16;

    // shuffles within the group of 16 (the neighbour, and the group's first lane), then group-local memory across
    // q4_sync (the value of thread NT - 1 - t)
    const int   lane   = q4_lane(it);
    const float nb     = q4_shfl_xor(it, v, 1);
    const float first  = q4_shfl(it, v, lane & ~15);
    const int   inb    = q4_shfl_xor(it, t, 2);
    const int   ifirst = q4_shfl(it, t, lane & ~15);
    stage[t]           = v;
    q4_sync(it);
    const float rev = stage[NT - 1 - t];
    q4_sync(it);

    // exact conversions (FP16 and BF16 round trips) next to the exchanged values
    const uint16_t h = q4_f32_to_f16(v);
    const uint16_t b = q4_f32_to_bf16(v);
    o[2]             = ((q4_f16_to_f32(h) + q4_bf16_to_f32(b)) + (nb + first)) + rev;

    // the math wrappers and activation functions (library accuracy: other backends agree within a few ulp)
    const float a = q4_fabsf(v);
    o[3] = ((q4_sigmoid(v) + q4_silu(v)) + (q4_softplus(v) + q4_sqrtf(a))) +
           ((q4_logf(a + 1.0f) + q4_log1pf(a)) + (q4_expf(-a) + q4_fma(v, v, -a))) +
           (q4_rintf(v * 4.0f) + q4_as_f32(q4_as_u32(v)));

    // order-free reductions over the whole sub-group, and the lane identities
    const q4_mask_t bal  = q4_ballot(it, v > 0.0f);
    const int       npos = q4_warp_sum_i32(it, v > 0.0f ? 1 : 0);
    const float     wmax = q4_warp_max(it, v);
    int             fl   = 0;
    fl |= q4_warp_id(it) * Q4_WARP + lane == t ? 1 : 0;
    fl |= q4_group16(it) * 16 + q4_lane16(it) == t ? 2 : 0;
    fl |= q4_popc(bal) == npos ? 4 : 0;
    fl |= wmax >= m16 ? 8 : 0;
    fl |= inb == (t ^ 2) ? 16 : 0;
    fl |= ifirst == (t & ~15) ? 32 : 0;
    fl |= q4_min(t, NT - 1 - t) + q4_max(t, NT - 1 - t) == NT - 1 ? 64 : 0;
    oi[0] = fl;

    // int8 dot products (exact on every path), and a constant loop unrolled by a factor
    const int pa = (int) (q4_as_u32(v) ^ 0x5a5a5a5au);
    const int pb = (int) ((unsigned) (t * 37 + 11) * 0x01000193u);
    int       d  = q4_dp4a(pa, pb, t);
    Q4_UNROLL_N(2)
    for (int k = 0; k < 4; ++k) {
        d = q4_dp4a(pa >> k, pb, d);
    }
    oi[1] = d + q4k_selftest_segments(NT + t);

    // the canonical work-group sum, the work-group max, and integer atomics
    const float bs = q4_block_sum16<NT>(it, v, red_s);
    const float bm = q4_block_max<NT>(it, v, red_m);
    q4_atomic_add(gi + (size_t) g * Q4K_ST_GI, 1);
    q4_atomic_add(reinterpret_cast<unsigned *>(gi) + (size_t) g * Q4K_ST_GI + 1, 2u);
    if (t == 0) {
        gf[(size_t) g * Q4K_ST_GF]     = bs;
        gf[(size_t) g * Q4K_ST_GF + 1] = bm;
        if (g == 0) {
            info[0] = Q4_WARP;
        }
    }
}
