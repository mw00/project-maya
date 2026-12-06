// Project Maya - qwen4moe
//
// gpu/q4k_route.h - the exact router of a decode or verify step (T <= 8) and its expert tables, on the device
// (q4_dev_ops::route; the arguments are q4a_route, gpu/q4a_moe.h):
//
//   q4k_route<NT = 256>(it, lds, q4a_route)   one work-group: per input the reference's softmax of the router
//                                             logits, the top k0, the weights; then the slot lists and the tables
//   q4k_route_merge<NT = 256>(it, lds, q4a_route_merge)   grid (S): one helper device's expert output rows into
//                                             the step's buffer
//
// The router gives the GPU backend's host routing (q4_dev_forward.cpp moe) bit for bit, so a step's tokens do not
// depend on where it was routed:
//   - softmax at scale 1 (q4_ref.cpp softmax_inplace): the maximum; e_i = expf(x_i - max) with glibc's expf, which
//     the host's std::exp(float) is - the algorithm of sysdeps/ieee754/flt-32/e_expf.c (glibc 2.28 on: a 32-entry
//     table of 2^(i/32) and a cubic in double precision) as its x86-64 FMA build computes it, every a * b + c of the
//     source fused; tests/qwen4moe/test_route.cpp holds it to the host's expf on every float <= 0; the sum of the
//     e_i in double, in index order, one thread; inv = (float) (1 / sum); p_i = e_i * inv;
//   - the top k0 in the total order: probability descending, index ascending (the host sorts with that order too);
//   - the weights: the chosen p in slot order, their sum in double, clamped to at least 6.103515625e-5 as a float,
//     each p divided by it.
// Every operation is an IEEE one with round to nearest (the build has no contraction: --fmad=false,
// -ffp-contract=off; the fused steps are explicit). Group-limited routing (n_expert_groups > 1) is not here: the
// forward routes such a model on the host.
//
// Then the slots (s = t k0 + j) grouped by expert: the experts in increasing order, an expert's slots in slot order
// (the host's counting order), into cols; and for each table (a device holding experts, loc[e]), its experts' gate,
// up and down matrices as q4a_mm_gm entries pointing into that device's copy of cols and its y buffers, with their
// counts in gn. Specification of expf: glibc (LGPL 2.1+; the algorithm is Szabolcs Nagy's of ARM's
// optimized-routines, MIT), written here from its description: a table of 2^(i/N) (the correctly rounded doubles,
// test_route.cpp makes them), x N / ln 2 rounded to an integer k by adding 1.5 2^52, r the rest, s = 2^(k/N), and
// s (C0 r^3 + C1 r^2 + C2 r + 1) rounded to float.
#pragma once

#include "q4_gpu.h"
#include "q4a_moe.h"

constexpr int q4k_route_nt = 256;

#if !defined(Q4_GPU_SYCL)
// bits of 2^(i/32) less i << 47 (the exponent the index adds back), i = 0 .. 31
__device__ const uint64_t q4k_expf_tab[32] = {
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
    0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
    0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
    0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
    0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
    0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL,
};

// double-precision IEEE steps, round to nearest (the emulation runs on the host build's -ffp-contract=off)
Q4_DEV double q4k_dfma(double a, double b, double c) {
#    if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
    return __fma_rn(a, b, c);
#    else
    return std::fma(a, b, c);
#    endif
}
Q4_DEV double q4k_dmul(double a, double b) {
#    if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
    return __dmul_rn(a, b);
#    else
    return a * b;
#    endif
}
Q4_DEV double q4k_dadd(double a, double b) {
#    if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
    return __dadd_rn(a, b);
#    else
    return a + b;
#    endif
}
Q4_DEV double q4k_ddiv(double a, double b) {
#    if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
    return __ddiv_rn(a, b);
#    else
    return a / b;
#    endif
}
Q4_DEV uint64_t q4k_d2u(double d) {
#    if defined(Q4_GPU_CUDA)
    return (uint64_t) __double_as_longlong(d);
#    elif defined(Q4_GPU_HIP)
    return __builtin_bit_cast(uint64_t, d);
#    else
    uint64_t u;
    std::memcpy(&u, &d, 8);
    return u;
#    endif
}
Q4_DEV double q4k_u2d(uint64_t u) {
#    if defined(Q4_GPU_CUDA)
    return __longlong_as_double((long long) u);
#    elif defined(Q4_GPU_HIP)
    return __builtin_bit_cast(double, u);
#    else
    double d;
    std::memcpy(&d, &u, 8);
    return d;
#    endif
}

// glibc's expf for x <= 0 (and -inf): the host's std::exp(float) bit for bit (the header's note)
Q4_DEV float q4k_glibc_expf(float x) {
    if (q4_as_u32(x) == 0xff800000u) {  // -inf
        return 0.0f;
    }
    if (x != x) {
        return x + x;
    }
    if (x < -0x1.9fe368p6f) {  // below log(2^-150): 0 (glibc's underflow path)
        return 0.0f;
    }
    const double   xd      = (double) x;
    const double   inv_ln2 = 0x1.71547652b82fep+0 * 32.0;
    const double   shift   = 0x1.8p+52;
    double         kd      = q4k_dfma(inv_ln2, xd, shift);
    const uint64_t ki      = q4k_d2u(kd);
    kd                     = q4k_dadd(kd, -shift);
    const double r         = q4k_dfma(inv_ln2, xd, -kd);
    const double s         = q4k_u2d(q4k_expf_tab[ki % 32u] + (ki << 47));
    const double c0 = 0x1.c6af84b912394p-5 / 32768.0, c1 = 0x1.ebfce50fac4f3p-3 / 1024.0,
                 c2 = 0x1.62e42ff0c52d6p-1 / 32.0;
    const double z  = q4k_dfma(c0, r, c1);
    const double r2 = q4k_dmul(r, r);
    double       y  = q4k_dfma(c2, r, 1.0);
    y               = q4k_dfma(z, r2, y);
    y               = q4k_dmul(y, s);
    return (float) y;
}

// where expert e's matrix of an expert tensor lies
Q4_DEV const uint8_t * q4k_route_data(const q4a_route_x & x, int e) {
    return x.table != nullptr ? x.table[e] : x.data + (uint64_t) e * x.stride;
}

// group memory of q4k_route: each token's e_i [8][256], its 1 / sum, the slots' experts and probabilities [64] each
inline size_t q4k_route_lds_bytes(int ne) {
    (void) ne;
    return sizeof(float) * (8u * 256u + 16u) + (sizeof(int) + sizeof(float)) * 64u;
}

// One work-group of 256 threads: token t by the 16-lane group t (T <= 8, ne <= 256: lane l holds experts l, l + 16,
// ...); the maximum and the top k0 through the group's shuffles (every lane of the work-group runs them, rule R5), the
// sums in double by the group's lane 0 in the host's order; then the slot lists and the tables by thread s for slot s.
template <int NT> Q4_DEV void q4k_route(const q4_item & it, unsigned char * lds, const q4a_route & a) {
    float *   pe   = reinterpret_cast<float *>(lds);  // [8][256]: e_i of token t
    float *   sinv = pe + 8 * 256;                     // [16]
    int *     ssel = reinterpret_cast<int *>(sinv + 16);  // [T k0]
    float *   spw  = reinterpret_cast<float *>(ssel + 64);  // [T k0]: the chosen probabilities
    const int tid  = it.tid();
    const int S    = a.T * a.k0;
    const int g = q4_group16(it), l = q4_lane16(it);
    const bool live = g < a.T;
    {
        const float * x = a.logits + (int64_t) (live ? g : 0) * a.ld;
        float         v[16];
        float         lm = q4_neg_inf();
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            const int i = l + 16 * j;
            v[j]        = i < a.ne ? x[i] : q4_neg_inf();
            lm          = fmaxf(lm, v[j]);
        }
        for (int m = 1; m < 16; m <<= 1) {
            lm = fmaxf(lm, q4_shfl_xor(it, lm, m));
        }
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            const int i = l + 16 * j;
            v[j]        = i < a.ne ? q4k_glibc_expf(v[j] - lm) : 0.0f;
            if (live && i < a.ne) {
                pe[g * 256 + i] = v[j];
            }
        }
        q4_sync(it);
        if (live && l == 0) {  // the sum in double, in index order (the host's loop)
            double sum = 0.0;
            for (int i = 0; i < a.ne; ++i) {
                sum = q4k_dadd(sum, (double) pe[g * 256 + i]);
            }
            sinv[g] = (float) q4k_ddiv(1.0, sum);
        }
        q4_sync(it);
        const float inv = sinv[live ? g : 0];
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            v[j] = v[j] * inv;
        }
        uint32_t taken = 0;  // the lane's experts already chosen
        for (int k = 0; k < a.k0; ++k) {  // k0 rounds of the best in the total order
            float bp = q4_neg_inf();
            int   bi = 0x7fffffff;
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                const int i = l + 16 * j;
                if (i < a.ne && ((taken >> j) & 1u) == 0 && (v[j] > bp || (v[j] == bp && i < bi))) {
                    bp = v[j];
                    bi = i;
                }
            }
            for (int m = 1; m < 16; m <<= 1) {
                const float op = q4_shfl_xor(it, bp, m);
                const int   oi = q4_shfl_xor(it, bi, m);
                if (op > bp || (op == bp && oi < bi)) {
                    bp = op;
                    bi = oi;
                }
            }
            if ((bi & 15) == l) {
                taken |= 1u << (bi >> 4);
            }
            if (live && l == 0) {
                ssel[g * a.k0 + k] = bi;
                spw[g * a.k0 + k]  = bp;
            }
        }
        if (live && l == 0) {  // the weights: the sum in double in slot order, clamped as a float, each p divided by it
            double sum = 0.0;
            for (int k = 0; k < a.k0; ++k) {
                sum = q4k_dadd(sum, (double) spw[g * a.k0 + k]);
            }
            const float c = fmaxf((float) sum, 6.103515625e-5f);
            for (int k = 0; k < a.k0; ++k) {
                const int s = g * a.k0 + k;
                a.sel[s]    = ssel[s];
                a.wts[s]    = spw[s] / c;
            }
        }
        q4_sync(it);
    }
    // the slot lists and the tables: thread s for slot s (S <= 64)
    int first = 0, before = 0, rank_all = 0;
    int e     = -1;
    if (tid < S) {
        e     = ssel[tid];
        int n = 0, below = 0, earlier = 0;
        for (int s = 0; s < S; ++s) {
            const int f = ssel[s];
            below += f < e ? 1 : 0;
            n += f == e ? 1 : 0;
            earlier += (f == e && s < tid) ? 1 : 0;
        }
        a.cols[below + earlier] = tid;
        if (a.counts != nullptr) {
            atomicAdd(a.counts + e, 1u);
        }
        first    = earlier == 0 ? 1 : 0;  // this slot stands for its expert
        before   = below;
        rank_all = n;  // (the expert's slot count)
    }
    if (tid < S && first) {
        const int tb = a.loc != nullptr ? (int) a.loc[e] : 0;
        if (tb >= 0 && tb < a.n_tabs) {
            const q4a_route_t & tab = a.tabs[tb];
            int r = 0;  // the expert's place among its table's experts (increasing)
            for (int s = 0; s < S; ++s) {
                const int f = ssel[s];
                if (f < e && (a.loc != nullptr ? (int) a.loc[f] : 0) == tb) {
                    bool seen = false;  // count each smaller expert once (at its first slot)
                    for (int q = 0; q < s; ++q) {
                        seen = seen || ssel[q] == f;
                    }
                    r += seen ? 0 : 1;
                }
            }
            const int32_t * c  = tab.cols + before;
            q4a_mm_gm       g;
            g.data = q4k_route_data(tab.gate, e);
            g.suh  = tab.gate.suh + (uint64_t) e * (uint64_t) tab.gate.n_in;
            g.svh  = tab.gate.svh + (uint64_t) e * (uint64_t) tab.gate.n_out;
            g.cols = c;
            g.y    = tab.y_gu;
            g.T    = rank_all;
            g.pad_ = 0;
            tab.gm[2 * r] = g;
            g.data = q4k_route_data(tab.up, e);
            g.suh  = tab.up.suh + (uint64_t) e * (uint64_t) tab.up.n_in;
            g.svh  = tab.up.svh + (uint64_t) e * (uint64_t) tab.up.n_out;
            g.y    = tab.y_gu + tab.nff;
            tab.gm[2 * r + 1] = g;
            g.data = q4k_route_data(tab.down, e);
            g.suh  = tab.down.suh + (uint64_t) e * (uint64_t) tab.down.n_in;
            g.svh  = tab.down.svh + (uint64_t) e * (uint64_t) tab.down.n_out;
            g.y    = tab.y_dn;
            tab.gm[2 * a.Z + r] = g;
        }
    }
    if (tid < a.n_tabs) {  // each table's counts: its distinct experts
        int n = 0;
        for (int s = 0; s < S; ++s) {
            const int f  = ssel[s];
            const int tb = a.loc != nullptr ? (int) a.loc[f] : 0;
            bool      seen = false;
            for (int q = 0; q < s; ++q) {
                seen = seen || ssel[q] == f;
            }
            n += (!seen && tb == tid) ? 1 : 0;
        }
        a.tabs[tid].gn[0] = 2 * n;
        a.tabs[tid].gn[1] = n;
    }
}

template <int NT> Q4_DEV void q4k_route_merge(const q4_item & it, unsigned char * lds, const q4a_route_merge & a) {
    (void) lds;
    const int s = it.bx();
    if (s >= a.S || (int) a.loc[a.sel[s]] != a.which) {
        return;
    }
    for (int i = it.tid(); i < a.n; i += NT) {
        a.dst[(int64_t) s * a.n + i] = a.src[(int64_t) s * a.n + i];
    }
}
#endif
