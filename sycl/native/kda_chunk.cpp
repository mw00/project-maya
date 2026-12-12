// sycl/native/kda_chunk.cpp - the KDA recurrence a chunk of tokens at a time: the recurrence of glm_batch's
// kda_rec_split (src/kernels/cuda/glm_batch.dp.cpp), run after the twin's own preparation kernel and in place of its
// kda_rec_split_kernel, which stays the reference.
//
// What it computes is the twin kernel's, token for token.  A token decays the state by the key dim, reads
// A = k . (S D) a value column, delta = b (v - A) with no denominator, sets S[i][j] = (S D)[i][j] + k[i] delta[j] and
// O[j] = q . S_new.  Written for a chunk of C tokens, with S0 the state at its start and P[t] the decays' product up
// to t:
//   A_t = k_t . (S0 diag(P[t])) + sum_{s<t} M[t][s] delta_s,   M[t][s] = sum_i k_t[i] k_s[i] prod_{r=s+1..t} d_r[i]
//   delta_t = b_t (v_t - A_t)
//   O_t = S0 . (P[t] q_t) + sum_{s<=t} N[t][s] delta_s,          N[t][s] = sum_i q_t[i] k_s[i] prod_{r=s+1..t} d_r[i]
//   S_C = diag(P[C-1]) S0 + sum_s (prod_{r=s+1..C-1} d_r) k_s delta_s^T
// The sums are not the twin's bits, only near them: 1.1e-07 at the worst on 2048 tokens.
// tests/kda_chunk_parity.cpp holds this kernel to the recurrence in double on the host.
//
// On one B60 the kernel takes 4.9 ms for 2048 tokens x 64 heads of 128 at the chunk of 8 the engine takes, 5.8 at a
// chunk of 16; the twin's whole call (preparation, recurrence, output gate) takes 16.5 for the same input.  What the twin's time is made of is its three barriers a token with
// nothing else on the core to run between them; what this kernel's is made of is the volume a thread draws from the
// work-group's memory: a load there is a wait of the order of 100 ns, and the compiler overlaps only loads that are
// adjacent in the program order.  So:
// A work-group is one head, 512 threads (32 sub-groups).  A sub-group holds 4 value columns; its 16 lanes are the 4
// columns by 4 parts of the key dims (halves by quarters), so a thread holds 32 state values, S[i0..i0+31][j], in
// registers.  The four parts of a column exchange sums by two permutes each (a lane's partners are at xor 4 and xor 8).
// A chunk is:
//   1. a key dim a thread of the first 128: the chunk's keys, queries and decays, and a value column's values, all
//      asked for at once; then the tiles, from registers: K, Q, D; each key and query with the decays' product from the
//      chunk's start, a key dim's tokens together (XT, YT); each key with the product from after it to the chunk's end,
//      the same way (ZT); the last product (PC); b a token (BS); the values, a column's tokens together (VV)
//   2. the triangles M and N by u[t][s][i] = u[t-1][s][i] d_t[i]: a sub-group the token s and all the key dims, 8 a
//      lane, its sum over the sub-group (3 loads a pair and key dim, against 3 + t - s for the product itself)
//   3. the state's part of every token's two reads: a batch of 32 / C key dims' whole chunk loaded at once, then every
//      token's two sums over those dims; the four parts of the column summed by two permutes each
//   4. the triangles solved forwards over the chunk's tokens, the deltas in registers (every part of a column holds
//      the same), the triangle's loads of a token adjacent; the raw output over the value
//   5. the state: decayed by the chunk's product, the chunk's deltas by each key's product from after it, a batch of 8
//      state values' products loaded at once
// Three barriers a chunk.  At a chunk of 8 the work-group's memory is 30.5 KB, two work-groups a core, and twice the
// threads cover each other's waits; at 16 it is 58.6 KB, one a core, and a sixth slower.

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>

#include "maya/sycl_kda_chunk.hpp"
#include "maya/sycl_queue.hpp"

namespace maya_sycl_kda {

constexpr int kHD = 128, kThreads = 512, kPart = kHD * kHD / kThreads;
constexpr int kChunk = 8;   // the engine's, the faster on one B60 (the header)

template <int C>
struct Chunked {
    static_assert(C == 8 || C == 16, "the chunk sizes the kernel is written for");
    static constexpr int kTile = C * kHD, kRD = 32 / C, kUB = 8, kDims = kHD / 16;
    // the work-group's memory in the order step 1 writes it (the header): K, Q, D, XT, YT, ZT, PC, BS, M, N, VV
    enum Off {
        oK = 0,
        oQ = kTile,
        oD = 2 * kTile,
        oXT = 3 * kTile,
        oYT = 4 * kTile,
        oZT = 5 * kTile,
        oPC = 6 * kTile,
        oBS = oPC + kHD,
        oM = oBS + C,
        oN = oM + C * C,
        oVV = oN + C * C,
        kFloats = oVV + C * kHD
    };

    const float* qn;
    const float* kn;
    float* v;
    const float* dec;
    const float* beta_raw;
    float* state;
    int n_head;
    int T;

    void operator()(sycl::nd_item<1> it, sycl::local_accessor<float, 1> slm) const {
        const int tid = (int)it.get_local_linear_id(), h = (int)it.get_group_linear_id();
        const sycl::sub_group sg = it.get_sub_group();
        const int sgid = tid >> 4, lane = tid & 15, j = ((sgid << 2) | (lane & 3)), p = lane >> 2;
        const int i0 = (p >> 1) * (kHD / 2) + (p & 1) * kPart;
        float* const mem = slm.get_pointer().get();
        const size_t DI = (size_t)n_head * kHD, hbase = (size_t)h * kHD;
        float* const Sh = state + (size_t)h * kHD * kHD;
        float reg[kPart];
#pragma unroll
        for (int ii = 0; ii < kPart; ++ii) reg[ii] = Sh[(size_t)(i0 + ii) * kHD + j];

        for (int t0 = 0; t0 < T; t0 += C) {
            const int n = std::min(C, T - t0);
            sycl::group_barrier(it.get_group());    // the chunk before's readers of the memory are done
            // 1. a key dim a thread of the first 128 (a token past the end is nothing: decay 1, key, query and value 0);
            //    the eight that make b ask for theirs here too, so that their wait is this one's
            float braw = 0.0f;
            if (tid < C && tid < n) braw = beta_raw[(size_t)(t0 + tid) * n_head + h];
            if (tid < kHD) {
                const int i = tid;
                float k[C], qq[C], d[C], val[C];
#pragma unroll
                for (int t = 0; t < C; ++t) {
                    k[t] = 0.0f;
                    qq[t] = 0.0f;
                    d[t] = 1.0f;
                    val[t] = 0.0f;
                    if (t < n) {
                        const size_t base = (size_t)(t0 + t) * DI + hbase + i;
                        k[t] = kn[base];
                        qq[t] = qn[base];
                        d[t] = dec[base];
                        val[t] = v[base];
                    }
                }
                float prod = 1.0f, w = 1.0f;
#pragma unroll
                for (int t = 0; t < C; ++t) {
                    prod *= d[t];
                    mem[oK + t * kHD + i] = k[t];
                    mem[oQ + t * kHD + i] = qq[t];
                    mem[oD + t * kHD + i] = d[t];
                    mem[oXT + i * C + t] = k[t] * prod;
                    mem[oYT + i * C + t] = qq[t] * prod;
                    mem[oVV + i * C + t] = val[t];
                }
                mem[oPC + i] = prod;
#pragma unroll
                for (int t = C - 1; t >= 0; --t) {
                    mem[oZT + i * C + t] = k[t] * w;
                    w *= d[t];
                }
            }
            if (tid < C) mem[oBS + tid] = tid < n ? 1.0f / (1.0f + sycl::native::exp(-braw)) : 0.0f;
            sycl::group_barrier(it.get_group());
            // 2. the triangles: a sub-group the token s = sgid and all the key dims, kDims a lane; u is k_s with the
            //    decays from after s up to t
            if (sgid < C) {
                const int s = sgid, ib = lane * kDims;
                float u[kDims];
#pragma unroll
                for (int d = 0; d < kDims; ++d) u[d] = mem[oK + s * kHD + ib + d];
#pragma unroll
                for (int t = 0; t < C; ++t) {
                    float kd[kDims], qd[kDims], dd[kDims], m = 0.0f, nv = 0.0f;
#pragma unroll
                    for (int d = 0; d < kDims; ++d) {
                        kd[d] = mem[oK + t * kHD + ib + d];
                        qd[d] = mem[oQ + t * kHD + ib + d];
                        dd[d] = mem[oD + t * kHD + ib + d];
                    }
#pragma unroll
                    for (int d = 0; d < kDims; ++d) {
                        u[d] = t > s ? u[d] * dd[d] : u[d];
                        m += kd[d] * u[d];
                        nv += qd[d] * u[d];
                    }
                    m = reduce_over_group(sg, m, std::plus<>());
                    nv = reduce_over_group(sg, nv, std::plus<>());
                    if (lane == 0 && t >= s) {
                        mem[oM + t * C + s] = m;
                        mem[oN + t * C + s] = nv;
                    }
                }
            }
            sycl::group_barrier(it.get_group());
            // 3. the state's part of every token's two reads: the thread's 32 state values by the chunk's keys and
            //    queries with the decays' product, a batch of kRD key dims' whole chunk at once (2 x C x kRD values,
            //    one wait); then every token's two sums over those dims; the four parts of the column summed by two
            //    permutes each
            float a[C], o[C];
#pragma unroll
            for (int t = 0; t < C; ++t) {
                a[t] = 0.0f;
                o[t] = 0.0f;
            }
#pragma unroll
            for (int ii = 0; ii < kPart; ii += kRD) {
                sycl::vec<float, 4> xt[kRD][C / 4], yt[kRD][C / 4];
#pragma unroll
                for (int d = 0; d < kRD; ++d)
#pragma unroll
                    for (int k = 0; k < C / 4; ++k) {
                        xt[d][k] = *(const sycl::vec<float, 4>*)(mem + oXT + (i0 + ii + d) * C + 4 * k);
                        yt[d][k] = *(const sycl::vec<float, 4>*)(mem + oYT + (i0 + ii + d) * C + 4 * k);
                    }
#pragma unroll
                for (int t = 0; t < C; ++t) {
                    float sa = 0.0f, so = 0.0f;
#pragma unroll
                    for (int d = 0; d < kRD; ++d) {
                        sa += reg[ii + d] * xt[d][t / 4][t % 4];
                        so += reg[ii + d] * yt[d][t / 4][t % 4];
                    }
                    a[t] += sa;
                    o[t] += so;
                }
            }
#pragma unroll
            for (int t = 0; t < C; ++t) {
                a[t] += sycl::permute_group_by_xor(sg, a[t], 4);
                o[t] += sycl::permute_group_by_xor(sg, o[t], 4);
            }
#pragma unroll
            for (int t = 0; t < C; ++t) {
                a[t] += sycl::permute_group_by_xor(sg, a[t], 8);
                o[t] += sycl::permute_group_by_xor(sg, o[t], 8);
            }
            // 4. the triangles solved forwards: every part of the column holds the same deltas, in registers; a token
            //    past the end reads 0 and has b 0, so its delta is 0 and its output is not written
            float dlt[C];
#pragma unroll
            for (int t = 0; t < C; ++t) dlt[t] = 0.0f;
#pragma unroll
            for (int t = 0; t < C; ++t) {
                const float b = mem[oBS + t];
                float acc = b * (mem[oVV + j * C + t] - a[t]);
#pragma unroll
                for (int s = 0; s < C; ++s) acc -= s < t ? b * mem[oM + t * C + s] * dlt[s] : 0.0f;
                dlt[t] = acc;
                float out = o[t];
#pragma unroll
                for (int s = 0; s < C; ++s) out += s <= t ? mem[oN + t * C + s] * dlt[s] : 0.0f;
                if (t < n && p == 0) v[(size_t)(t0 + t) * DI + hbase + j] = out;
            }
            // 5. the state: decayed by the chunk's product, the chunk's deltas by each key's product from after it,
            //    a batch of kUB state values' products loaded at once
#pragma unroll
            for (int ib = 0; ib < kPart; ib += kUB) {
                sycl::vec<float, 4> z[kUB][C / 4];
                float pc[kUB];
#pragma unroll
                for (int d = 0; d < kUB; ++d) {
                    pc[d] = mem[oPC + i0 + ib + d];
#pragma unroll
                    for (int k = 0; k < C / 4; ++k)
                        z[d][k] = *(const sycl::vec<float, 4>*)(mem + oZT + (i0 + ib + d) * C + 4 * k);
                }
#pragma unroll
                for (int d = 0; d < kUB; ++d) {
                    float sv = reg[ib + d] * pc[d];
#pragma unroll
                    for (int k = 0; k < C / 4; ++k)
                        sv += z[d][k][0] * dlt[4 * k] + z[d][k][1] * dlt[4 * k + 1] + z[d][k][2] * dlt[4 * k + 2] +
                              z[d][k][3] * dlt[4 * k + 3];
                    reg[ib + d] = sv;
                }
            }
        }
#pragma unroll
        for (int ii = 0; ii < kPart; ++ii) Sh[(size_t)(i0 + ii) * kHD + j] = reg[ii];
    }
};

template <int C>
bool launch(const float* qn, const float* kn, float* v, const float* dec, const float* beta_raw, float* state,
            int n_head, int T, sycl::queue& q) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(Chunked<C>::kFloats, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t)n_head * kThreads), sycl::range<1>(kThreads)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                           Chunked<C>{qn, kn, v, dec, beta_raw, state, n_head, T}(it, slm);
                       });
    });
    return true;
}

}  // namespace maya_sycl_kda

namespace maya::gpuport {

// kda_rec_split_kernel's recurrence a chunk of tokens at a time (sycl/native/kda_chunk.cpp).  kda_rec_chunked is the
// engine's door: MAYA_SYCL_KDA_CHUNK=0 keeps the twin's kernel.  kda_rec_chunked_forced answers false when the kernel
// is not taken - no tokens, no heads, a chunk size the kernel is not written for, or the launch throws - and the
// caller's kernel is launched.
bool kda_rec_chunked_forced(const float* qn, const float* kn, float* v, const float* dec, const float* beta_raw,
                            float* state, int n_head, int T, const void* stream, int chunk) {
    using namespace maya_sycl_kda;
    if (T <= 0 || n_head <= 0) return false;
    sycl::queue& q = *q_of(stream);
    try {
        if (chunk == 16) return launch<16>(qn, kn, v, dec, beta_raw, state, n_head, T, q);
        if (chunk == 8) return launch<8>(qn, kn, v, dec, beta_raw, state, n_head, T, q);
    } catch (const sycl::exception& x) {
        std::fprintf(stderr, "KDA recurrence: the port's chunked kernel is not launched (%s); the twin's kernel is\n",
                     x.what());
    }
    return false;
}

bool kda_rec_chunked(const float* qn, const float* kn, float* v, const float* dec, const float* beta_raw,
                     float* state, int n_head, int T, const void* stream) {
    static const int asked = [] {
        const char* e = std::getenv("MAYA_SYCL_KDA_CHUNK");
        return e == nullptr ? 0 : std::atoi(e);
    }();
    const bool took =
        asked != 0 && kda_rec_chunked_forced(qn, kn, v, dec, beta_raw, state, n_head, T, stream, maya_sycl_kda::kChunk);
    static bool said = false;   // said once a process: the engine's log is to say what runs
    if (took && !said) {
        said = true;
        std::fprintf(stderr, "glm_batch: KDA recurrence: the port's chunked kernel runs (native/kda_chunk.cpp), not "
                             "the twin's\n");
    }
    return took;
}

}  // namespace maya::gpuport
