// Portions of this file are derived from HyperLing v0.2.0
// (https://github.com/neyisyavuz-afk/hyperling, commit 01c396c), MIT-licensed.
// Copyright (c) 2026 the HyperLing contributors.
// SPDX-License-Identifier: MIT
// See NOTICE.md for the full copyright and permission notice.
// src/ling/ling_mla_pf.hpp - the fused (flash) MLA prefill attention's option and its arithmetic on the host.
// Host code only: tests/ling_unit_test.cpp runs the emulation against a double reference.
//
//   LING_MLA_PF=2 (or LING_MLA_PF=flash)   Model::mla_prefill's unabsorbed tiled path computes each expanded K/V tile
//                                          with one fused kernel (ling::k::mla_pf_flash) instead of the per (head,
//                                          256-query, 1024-key) cuBLAS score GEMMs + softmax kernel + P.V GEMM: the
//                                          scores S and probabilities P stay in registers / shared memory instead of
//                                          going through global memory (FP32 S and FP16 P, ~384 B per query-key pair
//                                          and layer).  Unset / anything else: the cuBLAS path as before.
//   LING_MLA_PF=3 (or LING_MLA_PF=flash3)  the same per tile with the second fused kernel (ling::k::mla_pf3, namespace
//                                          v3 below): mma.sync m16n8k16 with S/P in registers (no shared-memory round
//                                          trip), 128 query rows per block (8 warps), 64 keys per step, K/V steps
//                                          double-buffered with cp.async (loading overlaps the compute), the causal
//                                          mask only in the diagonal steps.  Falls back to =2, then to cuBLAS, where
//                                          the device / binary cannot run it (sm_80+).
//
// The arithmetic is the cuBLAS path's: FP16 query / key / value operands, FP32 accumulation of the scores (scaled in
// FP32), exp in FP32 against the running row maximum, P rounded to FP16 for the P.V product, FP32 accumulation of O,
// FP32 row sums of the unrounded p.  Only the order of the sums differs: the running maximum and the rescale of O step
// every kKS = 32 keys instead of every 1024, and the two score GEMMs (nope, rope) are one 192-wide dot product.  So the
// context differs from the cuBLAS path by rounding only (as FlashAttention from unfused attention).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ling::mla_pf {

constexpr int kBQ = 64;    // query rows per block (4 warps x 16)
constexpr int kKS = 32;    // keys per inner step (the online softmax's granularity)
constexpr int kQN = 128;   // nope part of the query / key head
constexpr int kR = 64;     // rope part
constexpr int kQK = kQN + kR;
constexpr int kVH = 128;   // value head

// 3: second fused kernel; 2: fused kernel; 1: cuBLAS path (default)
inline int parse_mode(const char* e) {
    if (e == nullptr) return 1;
    if (std::strcmp(e, "2") == 0 || std::strcmp(e, "flash") == 0) return 2;
    if (std::strcmp(e, "3") == 0 || std::strcmp(e, "flash3") == 0) return 3;
    return 1;
}

// The kernel is built for these head sizes only; others keep the cuBLAS path
inline bool shapes_ok(int qk_nope, int n_rot, int v_head) {
    return qk_nope == kQN && n_rot == kR && v_head == kVH;
}

// One expanded K/V tile's update of the online-softmax state, in the kernel's order: for each query row t of the
// chunk (absolute position pos0 + t) and each step of ks keys of the tile (keys k0 + j, j < BK, causal: k0 + j <=
// pos0 + t): scores s = scale * (q . k) (float), step maximum, m_new = max(m, step max), p = exp(s - m_new),
// O = O * alpha + round16(p) . v, l = l * alpha + sum(p).  ks = BK is the cuBLAS path's order (one step per tile).
//   q [H][T][kQK], k [H][BK][kQK], v [H][BK][kVH] (values already FP16-exact); m, l [H][T]; o [H][T][kVH].
template <class Round16>
inline void emulate_tile(const float* q, const float* k, const float* v, int H, int T, int k0, int BK, int pos0,
                         float scale, int ks, float* m, float* l, float* o, Round16 r16) {
    float sc[1024];
    for (int h = 0; h < H; ++h)
        for (int t = 0; t < T; ++t) {
            const int valid = std::min(BK, std::max(0, pos0 + t - k0 + 1));
            const float* qr = q + ((size_t) h * T + t) * kQK;
            float* orow = o + ((size_t) h * T + t) * kVH;
            float& mr = m[(size_t) h * T + t];
            float& lr = l[(size_t) h * T + t];
            for (int j0 = 0; j0 < valid; j0 += ks) {
                const int n = std::min(ks, valid - j0);
                float mx = -INFINITY;
                for (int j = 0; j < n; ++j) {
                    const float* kr = k + ((size_t) h * BK + j0 + j) * kQK;
                    float a = 0.0f;
                    for (int c = 0; c < kQK; ++c) a += qr[c] * kr[c];
                    sc[j] = a * scale;
                    mx = std::max(mx, sc[j]);
                }
                const float m_new = std::max(mr, mx);
                const float alpha = mr == -INFINITY ? 0.0f : std::exp(mr - m_new);
                float sum = 0.0f;
                for (int d = 0; d < kVH; ++d) orow[d] *= alpha;
                for (int j = 0; j < n; ++j) {
                    const float p = std::exp(sc[j] - m_new);
                    sum += p;
                    const float p16 = r16(p);
                    const float* vr = v + ((size_t) h * BK + j0 + j) * kVH;
                    for (int d = 0; d < kVH; ++d) orow[d] += p16 * vr[d];
                }
                lr = lr * alpha + sum;
                mr = m_new;
            }
        }
}

// ---- The second fused kernel's plan (LING_MLA_PF=3): shared by the kernel (device) and the unit test (host) ----
#if defined(__CUDACC__) || defined(__HIPCC__)
#define LING_PF_HD __host__ __device__ __forceinline__
#else
#define LING_PF_HD inline
#endif
namespace v3 {

constexpr int kWarps = 8;            // warps per block, 16 query rows each
constexpr int kBQ = 16 * kWarps;     // 128 query rows per block: the tile's K/V is read from L2 T/128 times per head
constexpr int kKS = 64;              // keys per step (the online softmax's granularity)
constexpr int kThreads = 32 * kWarps;
constexpr int kKLd = kQK + 8;        // shared-memory row of K (192 nope+rope) and Q: 400 B, 25 x 16 B (ldmatrix rows
constexpr int kVLd = kVH + 8;        //   of 8 consecutive keys hit 8 different 16-byte bank groups); V: 272 B
constexpr int kKBytes = kKS * kKLd * 2;
constexpr int kStageBytes = kKBytes + kKS * kVLd * 2;   // one step's K and V
constexpr int kQBytes = kBQ * kKLd * 2;                 // the block's Q, staged once into the second stage's place
// stage 0 at 0, stage 1 at kStageBytes; Q is staged at kStageBytes (over stage 1 and past it) while stage 0 loads
constexpr int kSmem = kStageBytes + (kQBytes > kStageBytes ? kQBytes : kStageBytes);
static_assert(kStageBytes % 128 == 0 && kKBytes % 16 == 0 && (kKLd * 2) % 16 == 0 && (kVLd * 2) % 16 == 0,
              "cp.async / ldmatrix rows 16-byte aligned");
static_assert(((kKLd * 2 / 16) & 7) == 1 && ((kVLd * 2 / 16) & 7) == 1, "conflict-free ldmatrix rows");
static_assert(1024 % kKS == 0 && kKS % 16 == 0, "steps cut the 1024-key tiles evenly");
static_assert(kSmem <= 99 * 1024, "dynamic shared memory of one block (sm_86: 99 KB)");

// Block x of nqb in launch order -> its query block: the deepest rows (most keys in a diagonal tile) start first,
// the cheap blocks fill the last wave (longest-first order; a permutation of 0..nqb-1)
LING_PF_HD int qblock_of(int bx, int nqb) { return nqb - 1 - bx; }

// The tile's keys (0..BK) some row of the block at row qb sees: rows t < T at pos0 + t see keys k0 + j <= pos0 + t
LING_PF_HD int block_k_end(int qb, int T, int k0, int BK, int pos0) {
    const int q_last = (T < qb + kBQ ? T : qb + kBQ) - 1;
    const int e = pos0 + q_last - k0 + 1;
    return e < 0 ? 0 : (e > BK ? BK : e);
}
LING_PF_HD int n_steps(int k_end) { return (k_end + kKS - 1) / kKS; }

// A warp's step: its nr rows (r0.., at pos0 + r0..) against keys kb..kb+kKS-1 of the tile at k0 of BK keys
enum StepKind { kSkip = 0, kFull = 1, kMasked = 2 };
LING_PF_HD int step_kind(int r0, int nr, int kb, int k0, int BK, int pos0) {
    if (nr <= 0) return kSkip;
    if (k0 + kb > pos0 + r0 + nr - 1) return kSkip;                     // no row sees the step's first key
    if (kb + kKS <= BK && k0 + kb + kKS - 1 <= pos0 + r0) return kFull;  // every row sees every key: no mask
    return kMasked;                                                     // diagonal / partial step
}
// The mask of a masked step (and the truth the classification is tested against)
LING_PF_HD bool visible(int t, int j, int k0, int BK, int pos0) { return j < BK && k0 + j <= pos0 + t; }

// The launch: blocks of (128 query rows, head); waves on n_sm SMs of one block each (the kernel's shared memory
// allows one block per SM)
struct Grid {
    int nqb = 0, blocks = 0, waves = 0;
    double fill = 0.0;   // blocks / (waves x n_sm)
};
inline Grid grid(int T, int H, int n_sm) {
    Grid g;
    g.nqb = (T + kBQ - 1) / kBQ;
    g.blocks = g.nqb * H;
    if (n_sm <= 0 || g.blocks <= 0) return g;
    g.waves = (g.blocks + n_sm - 1) / n_sm;
    g.fill = (double) g.blocks / ((double) g.waves * n_sm);
    return g;
}

// FLOPs of a chunk of T rows at pos0 against all its keys (causal), per layer: (192 + 128) multiply-adds per head
// and query-key pair - the number the bench divides by the time
inline double chunk_flops(int T, int pos0, int H) {
    const double pairs = (double) T * pos0 + (double) T * (T + 1) / 2.0;
    return pairs * H * 2.0 * (kQK + kVH);
}

}  // namespace v3
#undef LING_PF_HD

}  // namespace ling::mla_pf
