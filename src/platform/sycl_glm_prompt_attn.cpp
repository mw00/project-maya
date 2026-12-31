// src/platform/sycl_glm_prompt_attn.cpp - Intel GPUs: the batched prompt path's attention over the selected cells
// (the engine's mla_attn_kernel, src/kernels/cuda/glm_batch.cu) in a shape for an Arc card, with the SAME sums.
//
// The engine's kernel is a block of 256 threads for a token and 16 heads: 32 latent rows copied into the block's
// shared memory, the scores by warps with shuffles, an online softmax, the context by all threads - five barriers a
// step of 32 cells.  On an Arc B580 that is 1.1e12 multiply-adds a second (2.6 s of a 2K chunk's 10.9 s).  Here the
// same arithmetic runs as three plain launches a tile of tokens, no shared memory, no barriers, no shuffles:
//   scores   an item = (token, cell, 4 heads): the 512-term dot products, each latent word decoded once for the 4
//            heads.  The engine's order: lane L of 32 sums its 16 terms k = L + 32 j in a chain, the 32 lanes are added
//            as the shuffle tree does (L with L + 16, then + 8, + 4, + 2, + 1) - here 4 lanes a word, the words in
//            the tree's order (0 4 2 6 1 5 3 7), the last two levels inside the word;
//   weights  an item = (token, head): the online softmax in the engine's 32-cell steps (running maximum, exp, the
//            step's sum by the same tree, the rescale factor), the scores replaced by their weights;
//   context  an item = (token, 8 heads, 4 columns): acc = acc * rescale, then + weight * latent cell after cell.
// Every float operation is the engine's, in its order (the build compiles without contraction), so the context is
// bit for bit the engine kernel's: MAYA_GLM_INTEL_ATTN=check runs both and counts the values that differ (0 measured
// on every launch of the test prompts); =0: the engine's kernel.  The scores wait in a scratch buffer (tiles of
// tokens sized to MAYA_GLM_INTEL_ATTN_MB, 64 by default); where it does not allocate the engine's kernel runs.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "glm_lat8.cuh"
#include "maya/kernels/glm_batch.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace maya::sycl_compat::glm {
namespace {

constexpr int KV = 512, CH = 32, SG = 4, CG = 8;   // latent width, cells a step, heads an item: scores / context

// four latent values (columns [4 c4, 4 c4 + 4)) of a cell as F32 - the engine's read: lat8_h4 / the FP16 row, lat_f
struct L4 {
    float v[4];
};
__forceinline__ L4 lat4(const uint16_t* lat, bool q8, int cell, int c4) {
    L4 r;
    if (cell < 0) {
        r.v[0] = r.v[1] = r.v[2] = r.v[3] = 0.0f;   // (the engine's zero row: bits 0)
        return r;
    }
    const uint2 w = q8 ? maya::kernels::glmb::lat8_h4(maya::kernels::glmb::lat8_rec(lat, KV, cell), KV, c4)
                       : ((const uint2*) (lat + (size_t) KV * cell))[c4];
    r.v[0] = __half2float(__ushort_as_half((unsigned short) (w.x & 0xffffu)));
    r.v[1] = __half2float(__ushort_as_half((unsigned short) (w.x >> 16)));
    r.v[2] = __half2float(__ushort_as_half((unsigned short) (w.y & 0xffffu)));
    r.v[3] = __half2float(__ushort_as_half((unsigned short) (w.y >> 16)));
    return r;
}

struct Scratch {
    float* p = nullptr;
    size_t bytes = 0;
    cudaStream_t last = nullptr;
};
// A scratch a card: the scores live in the current card's memory, and a card's stream reaches no other card's - on a
// layer split each part takes its own
Scratch& scratch() {
    static Scratch tab[8];
    int d = 0;
    cudaGetDevice(&d);
    return tab[d >= 0 && d < 8 ? d : 0];
}

int mode() {   // 1 on (default), 0 the engine's kernel, 2 check
    static const int m = [] {
        const char* e = std::getenv("MAYA_GLM_INTEL_ATTN");
        if (e == nullptr) return 1;
        if (std::strcmp(e, "check") == 0) return 2;
        return std::atoi(e) != 0 ? 1 : 0;
    }();
    return m;
}

int xmx_mode() {   // MAYA_GLM_INTEL_ATTN_XMX: 0 off (default), 1 the matrix units (sycl_glm_prompt_attn_xmx.cpp), 2 check
    static const int m = [] {
        const char* e = std::getenv("MAYA_GLM_INTEL_ATTN_XMX");
        if (e == nullptr) return 0;
        if (std::strcmp(e, "check") == 0) return 2;
        return std::atoi(e) != 0 ? 1 : 0;
    }();
    return m;
}

template <class R, class F>
void launch(sycl::queue& q, const char* name, R range, F f) {
    Prof& P = prof();
    if (!P.mode) {
        q.parallel_for(range, f);
        return;
    }
    const double t0 = Prof::now();
    const sycl::event e = q.parallel_for(range, f);
    const double t1 = Prof::now();
    if (P.mode >= 2) sycl::event(e).wait();
    P.add(name, t1 - t0, Prof::now() - t1);
}

}  // namespace

namespace {
// the three launches for tokens [t0, t0 + tt); S: tt x n_head x nmax scores / weights, SC: tt x n_head x (nmax / CH)
// rescale factors, INV: tt x n_head
void attn_tile(sycl::queue& q, const float* q_abs, const uint16_t* lat, const int* cells_all, const int* n_sel_arr,
               int n_sel_max, int n_head, float scale, float* ctx, bool q8, int t0, int tt, int nmax, float* S,
               float* SC, float* INV) {
    const size_t H = (size_t) n_head, NM = (size_t) nmax, NC = (size_t) (nmax / CH);
    launch(q, "prompt attention (Intel): scores", sycl::range<3>((size_t) tt, H / SG, NM), [=](sycl::id<3> id) {
        const int t = t0 + (int) id[0], h0 = (int) id[1] * SG, s = (int) id[2];
        if (s >= n_sel_arr[t]) return;
        const int cell = cells_all[(size_t) t * n_sel_max + s];
        float* out = S + (id[0] * H + (size_t) h0) * NM + (size_t) s;
        if (cell < 0) {
            for (int g = 0; g < SG; ++g) out[(size_t) g * NM] = -INFINITY;
            return;
        }
        const float* qa = q_abs + ((size_t) t * H + (size_t) h0) * KV;
        float st[3][SG][4];   // (the tree's waiting word sums: one a level)
        for (int wi = 0; wi < 8; ++wi) {
            const int w = ((wi & 1) << 2) | (wi & 2) | ((wi >> 2) & 1);   // 0 4 2 6 1 5 3 7
            float a[SG][4];
            for (int g = 0; g < SG; ++g) a[g][0] = a[g][1] = a[g][2] = a[g][3] = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const int c4 = w + 8 * j;
                const L4 l = lat4(lat, q8, cell, c4);
                for (int g = 0; g < SG; ++g) {
                    const float* qg = qa + (size_t) g * KV + 4 * c4;
                    for (int i = 0; i < 4; ++i) a[g][i] = a[g][i] + qg[i] * l.v[i];
                }
            }
            // the shuffle tree, a word at a time: a waiting sum of the same level is the lower lanes' (it came first)
            for (int lev = 0;; ++lev) {
                if (((wi >> lev) & 1) == 0) {
                    for (int g = 0; g < SG; ++g)
                        for (int i = 0; i < 4; ++i) st[lev][g][i] = a[g][i];
                    break;
                }
                for (int g = 0; g < SG; ++g)
                    for (int i = 0; i < 4; ++i) a[g][i] = st[lev][g][i] + a[g][i];
                if (lev == 2) {
                    for (int g = 0; g < SG; ++g) {
                        const float u0 = a[g][0] + a[g][2], u1 = a[g][1] + a[g][3];
                        out[(size_t) g * NM] = (u0 + u1) * scale;
                    }
                    break;
                }
            }
        }
    });
    launch(q, "prompt attention (Intel): weights", sycl::range<2>((size_t) tt, H), [=](sycl::id<2> id) {
        const int t = t0 + (int) id[0];
        const int ns = n_sel_arr[t];
        float* sv = S + (id[0] * H + id[1]) * NM;
        float* sc_out = SC + (id[0] * H + id[1]) * NC;
        float m = -INFINITY, L = 0.0f;
        for (int s0 = 0, c = 0; s0 < ns; s0 += CH, ++c) {
            float v[CH], u[CH];
            for (int i = 0; i < CH; ++i) u[i] = v[i] = s0 + i < ns ? sv[s0 + i] : -INFINITY;
            for (int o = CH / 2; o > 0; o >>= 1)
                for (int i = 0; i < o; ++i) u[i] = fmaxf(u[i], u[i + o]);
            const float m_new = fmaxf(m, u[0]);
            for (int i = 0; i < CH; ++i) u[i] = v[i] = (v[i] == -INFINITY) ? 0.0f : expf(v[i] - m_new);
            for (int o = CH / 2; o > 0; o >>= 1)
                for (int i = 0; i < o; ++i) u[i] = u[i] + u[i + o];
            const float sc = (m == -INFINITY) ? 0.0f : expf(m - m_new);
            L = L * sc + u[0];
            m = m_new;
            sc_out[c] = sc;
            for (int i = 0; i < CH && s0 + i < ns; ++i) sv[s0 + i] = v[i];
        }
        INV[id[0] * H + id[1]] = L > 0.0f ? 1.0f / L : 0.0f;
    });
    launch(q, "prompt attention (Intel): context", sycl::range<3>((size_t) tt, H / CG, (size_t) (KV / 4)),
           [=](sycl::id<3> id) {
        const int t = t0 + (int) id[0], h0 = (int) id[1] * CG, c4 = (int) id[2];
        const int ns = n_sel_arr[t];
        const int* cl = cells_all + (size_t) t * n_sel_max;
        const float* sv = S + (id[0] * H + (size_t) h0) * NM;
        const float* scv = SC + (id[0] * H + (size_t) h0) * NC;
        float acc[CG][4];
        for (int g = 0; g < CG; ++g) acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.0f;
        for (int s0 = 0, c = 0; s0 < ns; s0 += CH, ++c) {
            for (int g = 0; g < CG; ++g) {
                const float sc = scv[(size_t) g * NC + c];
                for (int i = 0; i < 4; ++i) acc[g][i] = acc[g][i] * sc;
            }
            for (int s = 0; s < CH; ++s) {
                const bool in = s0 + s < ns;
                const L4 l = lat4(lat, q8, in ? cl[s0 + s] : -1, c4);
                for (int g = 0; g < CG; ++g) {
                    const float p = in ? sv[(size_t) g * NM + s0 + s] : 0.0f;
                    for (int i = 0; i < 4; ++i) acc[g][i] = acc[g][i] + p * l.v[i];
                }
            }
        }
        for (int g = 0; g < CG; ++g) {
            const float inv = INV[id[0] * H + (size_t) (h0 + g)];
            float* o = ctx + ((size_t) t * H + (size_t) (h0 + g)) * KV + 4 * c4;
            for (int i = 0; i < 4; ++i) o[i] = acc[g][i] * inv;
        }
    });
}

// check: `ctx` holds this file's result, `ref` the engine kernel's - the values that differ, counted on the host
void attn_check(const float* ctx, const float* ref, int T, int n_head, cudaStream_t s) {
    const size_t n = (size_t) T * n_head * KV;
    std::vector<float> A(n), B(n);
    cudaStreamSynchronize(s);
    cudaMemcpy(A.data(), ctx, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(B.data(), ref, n * sizeof(float), cudaMemcpyDeviceToHost);
    size_t bad = 0, first = n;
    for (size_t i = 0; i < n; ++i)
        if (std::memcmp(&A[i], &B[i], sizeof(float)) != 0) {
            if (bad++ == 0) first = i;
        }
    static std::atomic<long long> calls{0}, wrong{0};
    const long long c = calls.fetch_add(1) + 1, w = wrong.fetch_add(bad != 0 ? 1 : 0) + (bad != 0 ? 1 : 0);
    if (bad != 0)
        std::fprintf(stderr, "maya (Intel) attention check: %zu of %zu values differ (first: token %zu head %zu column "
                             "%zu: %.9g against the engine's %.9g)\n", bad, n, first / ((size_t) n_head * KV),
                     first / KV % (size_t) n_head, first % KV, (double) A[first], (double) B[first]);
    if (bad != 0 || (c & (c - 1)) == 0)
        std::fprintf(stderr, "maya (Intel) attention check: %lld launches compared, %lld with a difference\n", c, w);
}

// check of the matrix units against this file's form: the two figures of tests/sycl_prompt_attn_parity.cpp - the
// context's relative L2 over all of it, and the worst (token, head) - counted on the host
void attn_check_near(const float* ctx, const float* ref, int T, int n_head, cudaStream_t s) {
    const size_t n = (size_t) T * n_head * KV;
    std::vector<float> A(n), B(n);
    cudaStreamSynchronize(s);
    cudaMemcpy(A.data(), ctx, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(B.data(), ref, n * sizeof(float), cudaMemcpyDeviceToHost);
    double num = 0.0, den = 0.0, worst = 0.0;
    size_t worst_at = 0;
    for (size_t r = 0; r < n / KV; ++r) {
        double rn = 0.0, rd = 0.0;
        for (int j = 0; j < KV; ++j) {
            const double d = (double) A[r * KV + j] - (double) B[r * KV + j];
            rn += d * d;
            rd += (double) B[r * KV + j] * (double) B[r * KV + j];
        }
        num += rn, den += rd;
        const double rel = std::sqrt(rn / std::max(1e-30, rd));
        if (rel > worst) worst = rel, worst_at = r;
    }
    const double rel = std::sqrt(num / std::max(1e-30, den));
    const bool ok = rel <= 2e-3 && worst <= 2e-2;
    static std::atomic<long long> calls{0}, wrong{0};
    const long long c = calls.fetch_add(1) + 1, w = wrong.fetch_add(ok ? 0 : 1) + (ok ? 0 : 1);
    if (c == 1 || !ok || (c & (c - 1)) == 0)
        std::fprintf(stderr, "maya (Intel) attention check: %lld launches of the matrix units against the F32 form on "
                             "%d tokens: relative L2 %.3e, worst head %.3e%s; %lld outside\n",
                     c, T, rel, worst, ok ? "" : " - outside 2e-3 and 2e-2", w);
}

thread_local bool engine_kernel = false;   // (check: the engine's own launch, asked from here, is not taken)

// This file's form for T tokens into ctx (check_engine: MAYA_GLM_INTEL_ATTN=check - the engine's kernel run beside it
// and compared).  false: no memory for the scores.
bool f32_form(const float* q_abs, const uint16_t* lat, const int* cells, const int* n_sel, int n_sel_max, int n_head,
              float scale, int T, float* ctx, cudaStream_t s, bool lat_q8, bool check_engine) {
    const int nmax = (n_sel_max + CH - 1) / CH * CH;
    const size_t per_tok = (size_t) n_head * ((size_t) nmax + (size_t) (nmax / CH) + 1) * sizeof(float);
    static const size_t budget = [] {
        const char* e = std::getenv("MAYA_GLM_INTEL_ATTN_MB");
        const long long mb = e != nullptr ? std::atoll(e) : 64;
        return (size_t) (mb < 1 ? 1 : mb) << 20;
    }();
    Scratch& sc = scratch();
    // (one scratch a card: a launch on another stream waits for the stream that used it last)
    if (sc.last != nullptr && sc.last != s) cudaStreamSynchronize(sc.last);
    if (sc.bytes < per_tok) {
        if (sc.p != nullptr) {
            if (sc.last != nullptr) cudaStreamSynchronize(sc.last);
            cudaFree(sc.p);
            sc = Scratch{};
        }
        float* p = nullptr;
        size_t bytes = per_tok > budget ? per_tok : budget;
        while (cudaMalloc((void**) &p, bytes) != cudaSuccess) {
            cudaGetLastError();
            p = nullptr;
            if (bytes == per_tok) break;
            bytes = bytes / 2 > per_tok ? bytes / 2 : per_tok;
        }
        if (p == nullptr) {
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                std::fprintf(stderr, "maya (Intel): no memory for the prompt attention's scores (%.0f MB) - the "
                                     "engine's own kernel runs\n", (double) per_tok / 1048576.0);
            return false;
        }
        sc.p = p, sc.bytes = bytes;
    }
    sc.last = s;
    const int tile = (int) std::min<size_t>((size_t) T, sc.bytes / per_tok);
    float* S = sc.p;
    float* SC = S + (size_t) tile * n_head * nmax;
    float* INV = SC + (size_t) tile * n_head * (nmax / CH);
    sycl::queue& q = queue_of(s);
    for (int t0 = 0; t0 < T; t0 += tile)
        attn_tile(q, q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8, t0, std::min(tile, T - t0), nmax, S,
                  SC, INV);
    if (check_engine) {
        float* ref = nullptr;
        if (cudaMalloc((void**) &ref, (size_t) T * n_head * KV * sizeof(float)) == cudaSuccess) {
            engine_kernel = true;
            maya::kernels::glmb::mla_attn(q_abs, lat, cells, n_sel, n_sel_max, n_head, KV, scale, T, ref, s, lat_q8);
            engine_kernel = false;
            attn_check(ctx, ref, T, n_head, s);
            cudaFree(ref);
        } else {
            cudaGetLastError();
        }
    }
    return true;
}

}  // namespace

// The prompt attention for T tokens (the engine's mla_attn).  false: not taken - the caller launches the engine's
// kernel (tools/intel_src_pass.py, LINE_PATCH: in front of that launch).  MAYA_GLM_INTEL_ATTN_XMX: the matrix units
// (sycl_glm_prompt_attn_xmx.cpp) first; not asked for, or not taken there, this file's F32 form as MAYA_GLM_INTEL_ATTN
// says.
bool prompt_attn(const float* q_abs, const uint16_t* lat, const int* cells, const int* n_sel, int n_sel_max, int n_head,
                 float scale, int T, float* ctx, cudaStream_t s, bool lat_q8) {
    if (engine_kernel || T <= 0 || n_sel_max <= 0 || n_head <= 0) return false;
    const int xm = xmx_mode();
    if (xm != 0) {
        float* ref = nullptr;
        if (xm == 2 && cudaMalloc((void**) &ref, (size_t) T * n_head * KV * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            std::fprintf(stderr, "maya (Intel) attention check: no room for the F32 form's answer of %d tokens - the "
                                 "matrix units are not compared\n",
                         T);
        }
        if (prompt_attn_xmx(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, T, ctx, s, lat_q8)) {
            if (ref != nullptr) {
                if (n_head % CG == 0 && f32_form(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, T, ref, s, lat_q8, false))
                    attn_check_near(ctx, ref, T, n_head, s);
                cudaFree(ref);
            }
            return true;
        }
        if (ref != nullptr) cudaFree(ref);
    }
    if (mode() == 0 || n_head % CG != 0) return false;
    return f32_form(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, T, ctx, s, lat_q8, mode() == 2);
}

}  // namespace maya::sycl_compat::glm
