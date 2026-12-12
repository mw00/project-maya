// sycl/native/prompt_attn.cpp - the prompt's attention over the token's selected cells on the card's matrix units:
// the twin of glm_batch.cu's mla_attn_kernel (src/kernels/cuda/glm_batch.dp.cpp), which stays the reference.
//
// What it computes is the twin kernel's: for a token and a head the scores of the token's selected cells (the dot of
// the head's query with the cell's 512-wide latent row, times the scale), the softmax over the cells in steps of 32
// with the running maximum, and the context as the weights' sum of the rows.  A cell that is negative or past the
// token's count scores -infinity, and a token without a cell gets zeros.  The sums are not the twin's bits: the query
// and the weights are rounded to halves and the products go through the matrix units (FP16 operands, F32 sums), as
// maya's own tensor-core kernels of this attention do (glm_batch.cu: "the context is within ~1e-3 of the F32
// kernel's");
// tests/prompt_attn_parity.cpp holds this kernel to a plain F32 kernel of the twin's arithmetic.
//
// On one B60 the kernel takes 48 ms for 512 tokens x 2048 cells; the twin's plain F32 kernel takes 298 for the same
// input.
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
// the steps as the twin carries its own (acc0, acc1).  The work-group's memory is 54 KB, so two work-groups fit a
// core and one's barriers fall under the other's work: 48 against 64 ms, 512 tokens x 2048 cells on one B60.
// A 16 x 16 product's elements fall to the work-items as the rows of their column (work-item w: row e, column w):
// the device is asked once a process (LayoutProbe), and with another answer the kernel is not launched.

#include <sycl/sycl.hpp>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>

#include "maya/sycl_queue.hpp"

namespace maya_sycl_attn {

constexpr int kSg = 16, kTile = 16, kKV = 512, kStep = 32, kHeads = 32, kThreads = 1024;

namespace matrix = sycl::ext::oneapi::experimental::matrix;
using Fa = matrix::joint_matrix<sycl::sub_group, sycl::half, matrix::use::a, kTile, kTile, matrix::layout::row_major>;
using FbRow =
    matrix::joint_matrix<sycl::sub_group, sycl::half, matrix::use::b, kTile, kTile, matrix::layout::row_major>;
using Fc = matrix::joint_matrix<sycl::sub_group, float, matrix::use::accumulator, kTile, kTile,
                            matrix::layout::dynamic>;

constexpr int kColTiles = kKV / kTile;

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
        const int sgid = tid / kSg, hg = sgid / kColTiles, cols = sgid % kColTiles;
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
// give 16 m + n at (m, n), so the work-item w that holds the rows of its column reads 16 e + w.  Launched as the port
// launches its own probe (native/mmq.cpp): one work-group of 256 work-items, of which the first sub-group works.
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
static std::atomic<int> g_layout{0};

static void ask_layout(sycl::queue& q) {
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
                std::fprintf(stderr,
                             "prompt attention: the matrix units' product does not fall to the work-items as the"
                             " kernel is written (the rows of a column); the F32 kernel is used\n");
        } catch (const std::exception& x) {
            std::fprintf(stderr,
                         "prompt attention: the matrix units' product is not had of the device (%s); the F32 kernel"
                         " is used\n",
                         x.what());
            g_layout.store(-1);
        }
        sycl::free(out, q);
    } else {
        std::fprintf(stderr, "prompt attention: no room for the layout probe; the F32 kernel is used\n");
    }
}

}  // namespace maya_sycl_attn

namespace maya::gpuport {

// mla_attn's sums on the matrix units (sycl/native/prompt_attn.cpp).  prompt_attn_xmx is the engine's door:
// MAYA_SYCL_ATTN_XMX=0 keeps the F32 kernel.  Both answer false when the kernel is not taken - T or n_head outside its
// shape, or the card's product falls to the work-items otherwise - and the caller's kernel is launched.
bool prompt_attn_xmx_forced(const float* q_abs, const uint16_t* lat, const int* cells, const int* nsel, int n_sel_max,
                            int64_t T, int n_head, float scale, float* ctx, bool lat_q8,
                            const void* stream) {
    using namespace maya_sycl_attn;
    if (T <= 0 || n_head % kHeads != 0) return false;
    sycl::queue& q = *q_of(stream);
    if (g_layout.load(std::memory_order_acquire) == 0) ask_layout(q);
    if (g_layout.load(std::memory_order_acquire) < 0) return false;
    try {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::half, 1> slm(kSlmHalves, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)(T * (n_head / kHeads)) * kThreads),
                                           sycl::range<1>(kThreads)),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                    Attn{q_abs, lat, cells, nsel, ctx, (int64_t)n_head * kKV, n_head / kHeads,
                         n_sel_max, scale, lat_q8}(it, slm);
                });
        });
        return true;
    } catch (const sycl::exception& x) {
        std::fprintf(stderr,
                     "prompt attention: the matrix units' kernel is not launched (%s); the F32 kernel is used\n",
                     x.what());
        return false;
    }
}

bool prompt_attn_xmx(const float* q_abs, const uint16_t* lat, const int* cells, const int* nsel,
                     int n_sel_max, int64_t T, int n_head, float scale, float* ctx, bool lat_q8,
                     const void* stream) {
    static const int asked = [] {
        const char* e = std::getenv("MAYA_SYCL_ATTN_XMX");
        return e == nullptr ? 0 : std::atoi(e);
    }();
    const bool took =
        asked != 0 && prompt_attn_xmx_forced(q_abs, lat, cells, nsel, n_sel_max, T, n_head, scale, ctx, lat_q8, stream);
    static bool said = false;   // the twin has just said "on the F32 cores": the engine's log is to say what runs
    if (took && !said) {
        said = true;
        std::fprintf(stderr, "glm_batch: prompt attention: the port's kernel on the matrix units runs "
                             "(native/prompt_attn.cpp), not the F32 one\n");
    }
    return took;
}

}  // namespace maya::gpuport
