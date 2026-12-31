// src/platform/sycl_glm_prompt_attn_xmx.cpp - Intel GPUs: the batched prompt path's attention over the selected cells
// (the engine's mla_attn_kernel, src/kernels/cuda/glm_batch.cu) on the card's matrix units.  The route's first form
// of it (src/platform/sycl_glm_prompt_attn.cpp) repeats the engine's sums in the engine's order and is that kernel's
// context to the bit, on the card's plain units.  This one is the same attention with its query and its weights
// rounded to halves and its products on the matrix units (FP16 operands, F32 sums), as the engine's own tensor-core
// kernels of this attention are (glm_batch.cu: "the context is within ~1e-3 of the F32 kernel's").  On an Arc Pro
// B60 it takes 48 ms for 512 tokens x 2048 cells where the plain form takes 298.
// A work-group is 32 heads of one token (1024 work-items, 64 sub-groups of 16) and walks the token's cells in steps
// of 32:
//   1. 1024 work-items decode the 32 cells into the work-group's memory as halves: a row's eight columns each, four
//      words loaded at once and written as one store (INT8: a code times its block's scale, rounded once, as lat8_q4
//      does);
//   2. sixteen sub-groups make the scores transposed, S^T[16 cells][16 heads] = L16 . Q^T16 over the 512, four to a
//      tile and a quarter of the 512 each, and 1024 work-items add a tile's four quarters and write them scaled.  A
//      phase with four sub-groups at work is bound by one thread's latency; sixteen at work cost a fifth more an
//      iteration.  Both operands are tiles in their own layout: a tile read out of a row of 512 a cell cost the
//      compiler a way through the thread's own memory every iteration (its listing) and a fifth of the kernel's time.
//      The queries are halves in transposed tiles of 512 B, which the work-group writes first into the first half of
//      its own 32 rows of ctx (they take no room beside the context) and overwrites at the end;
//   3. 32 work-items take a head's softmax each: the step's greatest score against the running one, the weights as
//      halves, a tile at a time, the sum;
//   4. when a head's greatest score rose, every work-item scales the context it holds;
//   5. every sub-group adds P[16 heads][32] . L[32][its 16 columns] into the context, an element read from the
//      product at once.
// The context is each work-item's sixteen floats - its sub-group's column tile of the sixteen heads - carried across
// the steps as the engine's kernel carries its own.  The work-group's memory is 54 KB: two work-groups fit a core.
// A 16 x 16 product's elements fall to the work-items as the rows of their column (work-item w: row e, column w):
// the device is asked that once a process (LayoutProbe), and with another answer the kernel is not taken.
// tests/sycl_prompt_attn_parity.cpp holds this kernel to the engine's arithmetic in double on the host (the context
// within a relative L2 of 2e-3, the worst head within 2e-2, the corner cases to the bit);
// MAYA_GLM_INTEL_ATTN_XMX=check runs it and the F32 form both over a prompt and prints the same two figures.
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>

namespace maya::sycl_compat::glm {
namespace {

constexpr int kSg = 16, kTile = 16, kKV = 512, kStep = 32, kHeads = 32, kThreads = 1024;

namespace matrix = sycl::ext::oneapi::experimental::matrix;
using Fa = matrix::joint_matrix<sycl::sub_group, sycl::half, matrix::use::a, kTile, kTile, matrix::layout::row_major>;
using FbRow =
    matrix::joint_matrix<sycl::sub_group, sycl::half, matrix::use::b, kTile, kTile, matrix::layout::row_major>;
using Fc = matrix::joint_matrix<sycl::sub_group, float, matrix::use::accumulator, kTile, kTile,
                                matrix::layout::dynamic>;

// The work-group's memory, in halves: the step's 32 rows (L) and weights (P) as 16 x 16 tiles, and as floats after
// them the step's scores (S, transposed: a cell a row, a head a column), a head's rescale (R) and the sixteen tiles
// of partial scores (T).
constexpr int oL = 0, oP = oL + kStep * kKV, oS = oP + kHeads * kStep;
constexpr int oR = oS + 2 * kHeads * kStep, oT = oR + 2 * kHeads;
constexpr int kSlmHalves = oT + 2 * 16 * kTile * kTile;

struct Attn {
    const float* q_abs;
    const uint16_t* lat;
    const int* cells;
    const int* nsel;
    float* ctx;
    int64_t stride_t;     // a token's slice of q_abs and of ctx: n_head * kKV
    int groups_a_token;   // n_head / kHeads
    int n_sel_max;
    float scale;
    bool lat_q8;

    // The scores of the k-tiles [K0, K0 + 8) of one of the four tiles (the cells of a half of the step, the heads of a
    // head group): a sub-group's quarter of the sum, its tile of partial scores written where the reduction reads it.
    template <int K0>
    void chunk(sycl::sub_group sg, const sycl::local_accessor<sycl::half, 1>& slm, const sycl::half* qt, float* T,
               int ct, int part) const {
        Fc sc;
        matrix::joint_matrix_fill(sg, sc, 0.0f);
        Fa a;
        FbRow b;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            matrix::joint_matrix_load(sg, a,
                                      slm.get_pointer() + oL + (ct * (kKV / kTile) + K0 + u) * kTile * kTile, kTile);
            matrix::joint_matrix_load(sg, b, sycl::address_space_cast<sycl::access::address_space::global_space,
                                      sycl::access::decorated::no, const sycl::half>(qt + 2 * (K0 + u) * kTile * kTile),
                                      kTile);
            matrix::joint_matrix_mad(sg, sc, a, b, sc);
        }
        auto v = sycl::ext::oneapi::detail::get_wi_data(sg, sc);
#pragma unroll
        for (int e = 0; e < kTile; ++e)
            T[part * kTile * kTile + e * kTile + (int)sg.get_local_linear_id()] = (float)v[e];
    }

    void operator()(sycl::nd_item<1> it, const sycl::local_accessor<sycl::half, 1>& slm) const {
        const int tid = (int)it.get_local_linear_id();
        const int64_t g = it.get_group_linear_id(), t = g / groups_a_token;
        const int h0 = (int)(g - t * groups_a_token) * kHeads;
        const int sgid = tid / kSg, hg = sgid / (kKV / kTile), cols = sgid % (kKV / kTile);
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        sycl::half* const mem = slm.get_pointer().get();
        float acc[kTile];
#pragma unroll
        for (int i = 0; i < kTile; ++i) acc[i] = 0.0f;
        float *const S = reinterpret_cast<float*>(mem + oS), *const R = S + kHeads * kStep;
        float* const T = reinterpret_cast<float*>(mem + oT);
        const int col0 = cols * kTile;
        // The work-group's queries as halves, in the first half of its own rows of ctx: nobody else reads or writes
        // them, and this work-group overwrites them at the end.
        uint16_t* const q = reinterpret_cast<uint16_t*>(ctx + t * stride_t) + (int64_t)h0 * 2 * kKV;
        const float* const src = q_abs + t * stride_t + (int64_t)h0 * kKV;
        for (int i = tid; i < kHeads * kKV; i += kThreads) {
            const int r = i / kKV, d = i % kKV;
            q[((int64_t)(d / kTile) * (kHeads / kTile) + r / kTile) * kTile * kTile + (d % kTile) * kTile + r % kTile] =
                sycl::bit_cast<uint16_t, sycl::half>(sycl::half(src[i]));
        }
        const int ns = nsel[t];
        const int* cs = cells + t * n_sel_max;
        float m = -INFINITY, l = 0.0f;  // a head's greatest score and the sum of its weights: the first 32 work-items
        it.barrier();

        for (int s0 = 0; s0 < ns; s0 += kStep) {
            {
                const int r = tid / (kKV / kTile), k = tid % (kKV / kTile);
                const int cell = s0 + r < ns ? cs[s0 + r] : -1;
                uint32_t* const dst = reinterpret_cast<uint32_t*>(
                    mem + oL + ((r / kTile) * (kKV / kTile) + k) * kTile * kTile + (r % kTile) * kTile);
                if (cell < 0) {
                    for (int j = 0; j < kTile / 2; ++j) dst[j] = 0u;
                } else if (lat_q8) {
                    const auto pack = [](float a, float b) {
                        return (uint32_t)sycl::bit_cast<uint16_t, sycl::half>(sycl::half(a)) |
                               (uint32_t)sycl::bit_cast<uint16_t, sycl::half>(sycl::half(b)) << 16;
                    };
                    const uint8_t* rec = reinterpret_cast<const uint8_t*>(lat) + (int64_t)(kKV + kKV / 16) * cell;
                    // a record's block of 32 columns holds two tiles and one scale
                    const uint32_t* w = reinterpret_cast<const uint32_t*>(rec + kTile * k);
                    const float d = *(reinterpret_cast<const sycl::half*>(rec + kKV) + k / 2);
                    const uint32_t x[4] = {w[0], w[1], w[2], w[3]};
                    for (int j = 0; j < 4; ++j) {
                        dst[2 * j] = pack((float)(int8_t)(x[j] & 0xffu) * d,
                                          (float)(int8_t)((x[j] >> 8) & 0xffu) * d);
                        dst[2 * j + 1] = pack((float)(int8_t)((x[j] >> 16) & 0xffu) * d,
                                              (float)(int8_t)(x[j] >> 24) * d);
                    }
                } else {
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(lat + (size_t)cell * kKV + kTile * k);
                    for (int j = 0; j < kTile / 2; ++j) dst[j] = src[j];
                }
            }
            it.barrier();

            if (sgid < 16) {
                const int tile = sgid % 4, j = sgid / 4;
                const sycl::half* const qt =
                    reinterpret_cast<const sycl::half*>(q) + (int64_t)(tile / 2) * kTile * kTile;
                const int part = tile + 4 * j;
                if (j == 0)
                    chunk<0>(sg, slm, qt, T, tile % 2, part);
                else if (j == 1)
                    chunk<8>(sg, slm, qt, T, tile % 2, part);
                else if (j == 2)
                    chunk<16>(sg, slm, qt, T, tile % 2, part);
                else
                    chunk<24>(sg, slm, qt, T, tile % 2, part);
            }
            it.barrier();
            for (int idx = tid; idx < 4 * kTile * kTile; idx += kThreads) {
                const int t = idx / (kTile * kTile), r = idx % (kTile * kTile);
                const float s = T[t * kTile * kTile + r] + T[(t + 4) * kTile * kTile + r] +
                                T[(t + 8) * kTile * kTile + r] + T[(t + 12) * kTile * kTile + r];
                const int c = (t % 2) * kTile + r / kTile;
                S[c * kHeads + (t / 2) * kTile + r % kTile] = s0 + c < ns && cs[s0 + c] >= 0 ? s * scale : -INFINITY;
            }
            it.barrier();

            if (tid < kHeads) {
                float* s = S + tid;
                const float mold = m;
                for (int c = 0; c < kStep; ++c) m = sycl::fmax(m, s[c * kHeads]);
                const float r = mold == -INFINITY ? 0.0f : sycl::exp(mold - m);
                float es = 0.0f;
                sycl::half* p = mem + oP + (tid / kTile) * (kStep / kTile) * kTile * kTile + (tid % kTile) * kTile;
                for (int c = 0; c < kStep; ++c) {
                    const float e = s[c * kHeads] == -INFINITY ? 0.0f : sycl::exp(s[c * kHeads] - m);
                    es += e;
                    p[(c / kTile) * kTile * kTile + c % kTile] = sycl::half(e);
                }
                l = l * r + es;
                R[tid] = r;
            }
            it.barrier();

            bool again = false;
            for (int h = 0; h < kHeads; ++h) again = again || R[h] != 1.0f;
            if (again) {
#pragma unroll
                for (int i = 0; i < kTile; ++i) acc[i] *= R[hg * kTile + i];
                it.barrier();
            }

            {
                Fc c;
                matrix::joint_matrix_fill(sg, c, 0.0f);
                Fa a;
                FbRow b;
#pragma unroll
                for (int k = 0; k < kStep / kTile; ++k) {
                    matrix::joint_matrix_load(
                        sg, a, slm.get_pointer() + oP + (hg * (kStep / kTile) + k) * kTile * kTile, kTile);
                    matrix::joint_matrix_load(
                        sg, b, slm.get_pointer() + oL + (k * (kKV / kTile) + cols) * kTile * kTile, kTile);
                    matrix::joint_matrix_mad(sg, c, a, b, c);
                }
                auto v = sycl::ext::oneapi::detail::get_wi_data(sg, c);
#pragma unroll
                for (int i = 0; i < kTile; ++i) acc[i] += (float)v[i];
            }
            it.barrier();
        }

        if (tid < kHeads) R[tid] = l;
        it.barrier();
#pragma unroll
        for (int i = 0; i < kTile; ++i) {
            const float w = R[hg * kTile + i];
            ctx[t * stride_t + (int64_t)(h0 + hg * kTile + i) * kKV + col0 + lane] = w > 0.0f ? acc[i] / w : 0.0f;
        }
    }
};

// Which (row, column) of a 16 x 16 FP16 product each work-item's 16 elements are: A the identity and B[k][n] = 16 k + n
// give 16 m + n at (m, n), so the work-item w that holds the rows of its column reads 16 e + w.  One work-group of
// 256 work-items, of which the first sub-group works.
struct LayoutProbe {
    float* out;

    void operator()(sycl::nd_item<1> it, const sycl::local_accessor<sycl::half, 1>& slm) const {
        if (it.get_global_linear_id() >= kSg) return;
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        sycl::half* tile = slm.get_pointer().get();
        for (int i = lane; i < kTile * kTile; i += kSg) tile[i] = sycl::half((float)(i / kTile == i % kTile));
        for (int i = lane; i < kTile * kTile; i += kSg) tile[kTile * kTile + i] = sycl::half((float)i);
        sycl::group_barrier(sg);
        Fa a;
        FbRow b;
        Fc c, zero;
        matrix::joint_matrix_load(sg, a, slm.get_pointer(), kTile);
        matrix::joint_matrix_load(sg, b, slm.get_pointer() + kTile * kTile, kTile);
        matrix::joint_matrix_fill(sg, zero, 0.0f);
        matrix::joint_matrix_mad(sg, c, a, b, zero);
        auto vals = sycl::ext::oneapi::detail::get_wi_data(sg, c);
        for (int i = 0; i < kTile; ++i) out[kTile * lane + i] = vals[i];
    }
};

// The layout Attn is written for, asked of the device once a process: 0 not yet, 1 had, -1 another.
std::atomic<int> g_layout{0};

void ask_layout(sycl::queue& q) {
    g_layout.store(-1);
    float* out = sycl::malloc_device<float>(kTile * kSg, q);
    if (out) {
        try {
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<sycl::half, 1> slm(2 * kTile * kTile, h);
                h.parallel_for(sycl::nd_range<1>(sycl::range<1>(256), sycl::range<1>(256)),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                    LayoutProbe{out}(it, slm);
                });
            });
            q.wait_and_throw();
            float host[kTile * kSg];
            q.memcpy(host, out, sizeof host).wait();
            g_layout.store(1);
            for (int i = 0; i < kTile * kSg; ++i)  // out[16 * work-item + element]
                if (host[i] != (float)(kTile * (i % kTile) + i / kTile)) g_layout.store(-1);
            if (g_layout.load() < 0)
                std::fprintf(stderr, "maya (Intel): the matrix units' product does not fall to the work-items as the "
                                     "attention's kernel is written (the rows of a column) - the F32 form runs\n");
        } catch (const std::exception& x) {
            std::fprintf(stderr, "maya (Intel): the matrix units' product is not had of the device (%s) - the F32 form "
                                 "runs\n",
                         x.what());
            g_layout.store(-1);
        }
        sycl::free(out, q);
    } else {
        std::fprintf(stderr, "maya (Intel): no room to ask the matrix units for their product's layout - the F32 form "
                             "runs\n");
    }
}

}  // namespace

// The prompt attention for T tokens on the matrix units (MAYA_GLM_INTEL_ATTN_XMX: sycl_glm_prompt_attn.cpp's door).
// false: not taken - T or n_head outside the kernel's shape, or the card's product falls to the work-items another
// way - and the caller runs the F32 form.
bool prompt_attn_xmx(const float* q_abs, const uint16_t* lat, const int* cells, const int* n_sel, int n_sel_max,
                     int n_head, float scale, int T, float* ctx, cudaStream_t s, bool lat_q8) {
    if (T <= 0 || n_head % kHeads != 0 || n_sel_max <= 0) return false;
    sycl::queue& q = queue_of(s);
    if (g_layout.load(std::memory_order_acquire) == 0) ask_layout(q);
    if (g_layout.load(std::memory_order_acquire) < 0) return false;
    Prof& P = prof();
    const double t0 = P.mode ? Prof::now() : 0.0;
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::half, 1> slm(kSlmHalves, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) T * (n_head / kHeads) * kThreads),
                                           sycl::range<1>(kThreads)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                    Attn{q_abs, lat, cells, n_sel, ctx, (int64_t) n_head * kKV, n_head / kHeads,
                         n_sel_max, scale, lat_q8}(it, slm);
                });
        });
    } catch (const sycl::exception& x) {
        std::fprintf(stderr, "maya (Intel): the attention's kernel on the matrix units is not launched (%s) - the F32 "
                             "form runs\n",
                     x.what());
        return false;
    }
    const double t1 = P.mode ? Prof::now() : 0.0;
    if (P.mode >= 2) q.wait();
    if (P.mode) P.add("prompt attention (Intel): matrix units", t1 - t0, P.mode >= 2 ? Prof::now() - t1 : 0.0);
    return true;
}

}  // namespace maya::sycl_compat::glm
