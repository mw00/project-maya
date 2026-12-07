// Project Maya - qwen4moe
//
// q4_exl3.cpp - EXL3 weights on the CPU, and an EXL3 model directory read as the GGUF it stands for (q4_exl3.h,
// docs/qwen4moe/EXL3.md). Specification: exllamav3 (MIT, Copyright (c) 2025 turboderp), as EXL3.md states it; the
// HF -> GGUF tensor map is llama.cpp's convert_hf_to_gguf.py for qwen4exp at c1ba741d (ref/llama.cpp-qwen4/conversion).

#include "q4_exl3.h"

#include "cpu/q4_cpu.h"
#include "cpu/q4_exl3_simd.h"

#include "q4_check.h"
#include "q4_os.h"
#include "q4_quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>

namespace q4 {

namespace {

// ---- FP16 rounding of an exact value (round to nearest, ties to even), returned as the float it rounds to -------

float round_fp16(double v) {
    if (v == 0.0 || !std::isfinite(v)) {
        return (float) v;
    }
    int e = 0;
    (void) std::frexp(std::fabs(v), &e);           // |v| in [2^(e-1), 2^e)
    const int    ex  = std::max(e - 1, -14);        // the binade, subnormals at the bottom
    const double ulp = std::ldexp(1.0, ex - 10);    // 11 significant bits
    const double q   = std::nearbyint(v / ulp);     // the default rounding mode: to nearest, ties to even
    return (float) (q * ulp);                       // (exact in float; an overflow is not reachable from a codebook)
}

float fp16f(uint16_t h) { return fp16_to_fp32(h); }

// ---- codebooks (EXL3.md 3) -----------------------------------------------------------------------------------------

float cb_mul1(uint32_t s) {
    const uint32_t x   = s * 0x83DCD12Du;
    const uint32_t sum = (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
    // (1024 + sum) as FP16 times 0x1eee plus 0xc931, one rounding (the device's FP16 fma)
    return round_fp16((double) (1024u + sum) * (double) fp16f(0x1eee) + (double) fp16f(0xc931));
}

float cb_lop3(uint32_t x) {  // (x & 0x8fff8fff) ^ 0x3b603b60 as two FP16 halves, their FP16 sum
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    return round_fp16((double) fp16f((uint16_t) (x & 0xffffu)) + (double) fp16f((uint16_t) (x >> 16)));
}

float cb_mcg(uint32_t s) { return cb_lop3(s * 0xCBAC1FEDu); }
float cb_3inst(uint32_t s) { return cb_lop3(s * 89226354u + 64248484u); }

// The tile permutation (EXL3.md 2): position t of the bitstream is element perm[t] (row-major r * 16 + c) of the tile
struct tile_perm {
    uint8_t p[256];
    tile_perm() {
        for (int t = 0; t < 32; ++t) {
            const int r0 = (t % 4) * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9;
            const int c0 = t / 4, c1 = c0 + 8;
            const int v[8] = {r0 * 16 + c0, r1 * 16 + c0, r2 * 16 + c0, r3 * 16 + c0,
                              r0 * 16 + c1, r1 * 16 + c1, r2 * 16 + c1, r3 * 16 + c1};
            for (int k = 0; k < 8; ++k) {
                p[t * 8 + k] = (uint8_t) v[k];
            }
        }
    }
};
const tile_perm k_perm;

}  // namespace

const float * exl3_codebook(int cb) {
    static std::once_flag    once[3];
    static std::vector<float> tab[3];
    if (cb < 0 || cb > 2) {
        throw error("EXL3: unknown codebook " + std::to_string(cb));
    }
    std::call_once(once[cb], [cb] {
        tab[cb].resize(65536);
        for (uint32_t s = 0; s < 65536; ++s) {
            tab[cb][s] = cb == 2 ? cb_mul1(s) : cb == 1 ? cb_mcg(s) : cb_3inst(s);
        }
    });
    return tab[cb].data();
}

namespace {

// where position t's 16-bit state lies in a tile of K bits a weight: the words i0, i1 (circular) as one 64-bit value,
// shifted right by sh - the same for every tile, so worked out once per K
struct tile_layout {
    uint8_t i0[256], i1[256], sh[256];
    explicit tile_layout(int K) {
        const int nw = 8 * K, nbits = 256 * K;
        for (int t = 0; t < 256; ++t) {
            const int b1 = (t + 1) * K + nbits;  // end (exclusive) of the window, unwrapped
            const int b0 = b1 - 16;
            i0[t]        = (uint8_t) ((b0 >> 5) % nw);
            i1[t]        = (uint8_t) (((b1 - 1) >> 5) % nw);
            sh[t]        = (uint8_t) ((((b1 - 1) >> 5) + 1) * 32 - b1);
        }
    }
};

const tile_layout & layout_of(int K) {
    static const tile_layout k[8] = {tile_layout(1), tile_layout(2), tile_layout(3), tile_layout(4),
                                     tile_layout(5), tile_layout(6), tile_layout(7), tile_layout(8)};
    return k[K - 1];
}

}  // namespace

namespace cpu {

const exl3_layout & exl3_layout_of(int K) {
    static exl3_layout     k[8];
    static std::once_flag  once[8];
    if (K < 1 || K > 8) {
        throw error("EXL3: " + std::to_string(K) + " bits a weight");
    }
    std::call_once(once[K - 1], [K] {
        const tile_layout & t = layout_of(K);
        exl3_layout &       L = k[K - 1];
        int                 n[16] = {0};
        for (int p = 0; p < 256; ++p) {
            L.i0[p]  = t.i0[p];
            L.i1[p]  = t.i1[p];
            L.sh[p]  = t.sh[p];
            L.row[p] = k_perm.p[p] / 16;
            L.col[p] = k_perm.p[p] % 16;
            L.col_pos[L.col[p]][n[L.col[p]]++] = p;
        }
    });
    return k[K - 1];
}

}  // namespace cpu

void exl3_decode_tile(const uint8_t * tile, int K, const float * codebook, float * out256) {
    // the stream as 32-bit words, each the little-endian pair of two 16-bit words of the file; bits read MSB first
    const int nw = 8 * K;
    uint32_t  w[64];
    std::memcpy(w, tile, (size_t) nw * 4);  // (the pairs' little-endian order is the host's: x86, ARM)
    const tile_layout & L = layout_of(K);
    for (int t = 0; t < 256; ++t) {
        const uint64_t m = ((uint64_t) w[L.i0[t]] << 32) | w[L.i1[t]];
        out256[k_perm.p[t]] = codebook[(m >> L.sh[t]) & 0xffffu];
    }
}

void exl3_had128(float * x) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                const float a = x[j], b = x[j + h];
                x[j]     = a + b;
                x[j + h] = a - b;
            }
        }
    }
    const float sc = 0.08838834764831845f;  // 1 / sqrt(128)
    for (int i = 0; i < 128; ++i) {
        x[i] *= sc;
    }
}

namespace {

struct exl3_dims {
    int64_t         n_in, n_out, kt, nt;
    int             K;
    const uint8_t * trellis;
    const uint16_t *suh, *svh;
    const float *   cb;
    int             cbi  = 2;  // the codebook's number
    int             simd = 0;  // 0 the scalar path, 1 AVX2, 2 AVX-512 (cpu/q4_exl3_simd.h)
};

exl3_dims dims_of(const gguf_tensor & w, int64_t slice) {
    if (!is_exl3_type(w.type) || w.x3 == nullptr) {
        throw error("tensor " + w.name + " is not an EXL3 matrix");
    }
    exl3_dims d;
    d.n_in    = w.ne[0];
    d.n_out   = w.ne[1];
    d.kt      = d.n_in / 16;
    d.nt      = d.n_out / 16;
    d.K       = w.x3->K;
    d.trellis = w.data + (uint64_t) slice * exl3_slice_bytes(d.K, d.n_in, d.n_out);
    d.suh     = w.x3->suh + (uint64_t) slice * (uint64_t) d.n_in;
    d.svh     = w.x3->svh + (uint64_t) slice * (uint64_t) d.n_out;
    d.cb      = exl3_codebook(w.x3->cb);
    d.cbi     = w.x3->cb;
    return d;
}

// xh = H(x * suh) per block of 128, for T inputs
void input_transform(const exl3_dims & d, const float * x, int64_t xs, int64_t T, float * xh) {
#if defined(Q4_EXL3_SIMD)
    if (d.simd > 0) {  // the same bits as below
        for (int64_t t = 0; t < T; ++t) {
            (d.simd == 2 ? cpu::exl3_in_avx512 : cpu::exl3_in_avx2)(x + t * xs, d.suh, d.n_in, xh + t * d.n_in);
        }
        return;
    }
#endif
    for (int64_t t = 0; t < T; ++t) {
        float * o = xh + t * d.n_in;
        for (int64_t i = 0; i < d.n_in; ++i) {
            o[i] = x[t * xs + i] * fp16f(d.suh[i]);
        }
        for (int64_t b = 0; b < d.n_in; b += 128) {
            exl3_had128(o + b);
        }
    }
}

// yr[t][o] for the output tile columns [nb0, nb1): sum over the inputs in order (tile rows, then rows in a tile)
void tile_columns(const exl3_dims & d, const float * xh, int64_t T, int64_t nb0, int64_t nb1, float * yr) {
#if defined(Q4_EXL3_SIMD)
    if (d.simd == 2) {
        cpu::exl3_cols_avx512(cpu::exl3_layout_of(d.K), d.trellis, d.K, d.cbi, d.n_in, d.n_out, xh, T, nb0, nb1, yr);
        return;
    }
    if (d.simd == 1) {
        cpu::exl3_cols_avx2(cpu::exl3_layout_of(d.K), d.trellis, d.K, d.cbi, d.n_in, d.n_out, xh, T, nb0, nb1, yr);
        return;
    }
#endif
    const uint64_t tb = exl3_tile_bytes(d.K);
    float          tile[256];
    std::vector<float> acc((size_t) (T * 16));
    for (int64_t nb = nb0; nb < nb1; ++nb) {
        std::fill(acc.begin(), acc.end(), 0.0f);
        for (int64_t kb = 0; kb < d.kt; ++kb) {
            exl3_decode_tile(d.trellis + ((uint64_t) kb * (uint64_t) d.nt + (uint64_t) nb) * tb, d.K, d.cb, tile);
            for (int64_t t = 0; t < T; ++t) {
                const float * xr = xh + t * d.n_in + kb * 16;
                float *       a  = acc.data() + t * 16;
                for (int r = 0; r < 16; ++r) {
                    const float xv = xr[r];
                    for (int c = 0; c < 16; ++c) {
                        a[c] += tile[r * 16 + c] * xv;
                    }
                }
            }
        }
        for (int64_t t = 0; t < T; ++t) {
            std::memcpy(yr + t * d.n_out + nb * 16, acc.data() + t * 16, 16 * sizeof(float));
        }
    }
}

// y = H(yr) * svh per block of 128
void output_transform(const exl3_dims & d, float * yr, int64_t T, float * y, int64_t ys) {
#if defined(Q4_EXL3_SIMD)
    if (d.simd > 0) {  // the same bits as below
        for (int64_t t = 0; t < T; ++t) {
            (d.simd == 2 ? cpu::exl3_out_avx512 : cpu::exl3_out_avx2)(yr + t * d.n_out, d.svh, d.n_out, y + t * ys);
        }
        return;
    }
#endif
    for (int64_t t = 0; t < T; ++t) {
        float * r = yr + t * d.n_out;
        for (int64_t b = 0; b < d.n_out; b += 128) {
            exl3_had128(r + b);
        }
        for (int64_t o = 0; o < d.n_out; ++o) {
            y[t * ys + o] = r[o] * fp16f(d.svh[o]);
        }
    }
}

// the vector lane to use: the one asked for if this CPU runs it (and the build has it), else the best below
int simd_level(int asked) {
#if defined(Q4_EXL3_SIMD)
    const cpu::cpu_features & f = cpu::features();
    const int best = cpu::runs_avx512(f) ? 2 : cpu::runs_avx2(f) ? 1 : 0;
    return asked < 0 ? best : std::min(asked, best);
#else
    (void) asked;
    return 0;
#endif
}

}  // namespace

int exl3_simd_best() {
    return simd_level(-1);
}

bool exl3_moe_expert_k4_mul1(const uint8_t * gate_tr, const uint16_t * gate_suh, const uint16_t * gate_svh,
                             const uint8_t * up_tr, const uint16_t * up_suh, const uint16_t * up_svh,
                             const uint8_t * down_tr, const uint16_t * down_suh, const uint16_t * down_svh,
                             int64_t n_embd, int64_t n_ff, int64_t T, const float * h_x, const int32_t * tok_ids,
                             const float * wts, uint16_t * out_f16) {
#if defined(Q4_EXL3_SIMD)
    if (simd_level(-1) == 2) {
        cpu::exl3_moe_expert_k4_mul1_avx512(gate_tr, gate_suh, gate_svh, up_tr, up_suh, up_svh, down_tr, down_suh,
                                            down_svh, n_embd, n_ff, T, h_x, tok_ids, wts, out_f16);
        return true;
    }
#endif
    (void) gate_tr; (void) gate_suh; (void) gate_svh;
    (void) up_tr;   (void) up_suh;   (void) up_svh;
    (void) down_tr; (void) down_suh; (void) down_svh;
    (void) n_embd;  (void) n_ff;     (void) T;
    (void) h_x;     (void) tok_ids;  (void) wts; (void) out_f16;
    return false;
}

void exl3_in_gather_k4(const float * h_x, const int32_t * tok_ids, const uint16_t * suh, int64_t n_in, int64_t T,
                       float * xh) {
#if defined(Q4_EXL3_SIMD)
    cpu::exl3_in_gather_avx512(h_x, tok_ids, suh, n_in, T, xh);
#else
    (void) h_x; (void) tok_ids; (void) suh; (void) n_in; (void) T; (void) xh;
#endif
}

void exl3_k4_mul1_strip_out(const uint8_t * trellis, const uint16_t * svh, int64_t n_in, int64_t n_out,
                            const float * xh, int64_t T, int64_t nb0, int64_t nb1, float * y_out) {
#if defined(Q4_EXL3_SIMD)
    cpu::exl3_k4_mul1_strip_out_avx512(trellis, svh, n_in, n_out, xh, T, nb0, nb1, y_out);
#else
    (void) trellis; (void) svh; (void) n_in; (void) n_out; (void) xh; (void) T; (void) nb0; (void) nb1; (void) y_out;
#endif
}

void exl3_swiglu_in_k4(const float * g_in, const float * u_in, const uint16_t * down_suh, int64_t n_ff, int64_t T,
                       float * xh_down) {
#if defined(Q4_EXL3_SIMD)
    cpu::exl3_swiglu_in_avx512(g_in, u_in, down_suh, n_ff, T, xh_down);
#else
    (void) g_in; (void) u_in; (void) down_suh; (void) n_ff; (void) T; (void) xh_down;
#endif
}

void exl3_k4_mul1_down_strip_f16(const uint8_t * trellis, const uint16_t * svh, int64_t n_in, int64_t n_out,
                                 const float * xh, int64_t T, int64_t nb0, int64_t nb1, const float * wts,
                                 uint16_t * out_f16) {
#if defined(Q4_EXL3_SIMD)
    cpu::exl3_k4_mul1_down_strip_f16_avx512(trellis, svh, n_in, n_out, xh, T, nb0, nb1, wts, out_f16);
#else
    (void) trellis; (void) svh; (void) n_in; (void) n_out; (void) xh; (void) T; (void) nb0; (void) nb1; (void) wts; (void) out_f16;
#endif
}

void exl3_in_chunk128_k4(const float * x128, const uint16_t * suh128, float * xh128) {
#if defined(Q4_EXL3_SIMD)
    cpu::exl3_in_chunk128_avx512(x128, suh128, xh128);
#else
    (void) x128; (void) suh128; (void) xh128;
#endif
}

void exl3_k4_mul1_raw(const uint8_t * trellis, int64_t n_in, int64_t n_out, const float * xh, int64_t T, int64_t nb0,
                      int64_t nb1, float * yr) {
#if defined(Q4_EXL3_SIMD)
    cpu::exl3_k4_mul1_raw_avx512(trellis, n_in, n_out, xh, T, nb0, nb1, yr);
#else
    (void) trellis; (void) n_in; (void) n_out; (void) xh; (void) T; (void) nb0; (void) nb1; (void) yr;
#endif
}

void exl3_gu_swiglu_chunk128_k4(const float * yr_g128, const uint16_t * g_svh128, const float * yr_u128,
                                const uint16_t * u_svh128, const uint16_t * d_suh128, float * xh_d128) {
#if defined(Q4_EXL3_SIMD)
    cpu::exl3_gu_swiglu_chunk128_avx512(yr_g128, g_svh128, yr_u128, u_svh128, d_suh128, xh_d128);
#else
    (void) yr_g128; (void) g_svh128; (void) yr_u128; (void) u_svh128; (void) d_suh128; (void) xh_d128;
#endif
}

void exl3_down_out_chunk128_k4(const float * yr_d128, const uint16_t * d_svh128, float wt, bool first, float * out128) {
#if defined(Q4_EXL3_SIMD)
    cpu::exl3_down_out_chunk128_avx512(yr_d128, d_svh128, wt, first, out128);
#else
    (void) yr_d128; (void) d_svh128; (void) wt; (void) first; (void) out128;
#endif
}

void exl3_matmul(const gguf_tensor & w, int64_t slice, const float * x, int64_t xs, int64_t T, float * y, int64_t ys,
                 int n_threads, int simd) {
    if (T <= 0) {
        return;
    }
    exl3_dims d = dims_of(w, slice);
    d.simd      = simd_level(simd);
    std::vector<float> xh((size_t) (T * d.n_in)), yr((size_t) (T * d.n_out));
    input_transform(d, x, xs, T, xh.data());
    const int nth = std::max(1, std::min<int>(n_threads, (int) d.nt));
    if (nth == 1) {
        tile_columns(d, xh.data(), T, 0, d.nt, yr.data());
    } else {
        std::vector<std::thread> th;
        for (int k = 0; k < nth; ++k) {
            const int64_t a = d.nt * k / nth, b = d.nt * (k + 1) / nth;
            th.emplace_back([&, a, b] { tile_columns(d, xh.data(), T, a, b, yr.data()); });
        }
        for (std::thread & t : th) {
            t.join();
        }
    }
    output_transform(d, yr.data(), T, y, ys);
}

void exl3_matmul_parts(const gguf_tensor & w, int64_t slice, const float * x, int64_t xs, int64_t T, float * y,
                       int64_t ys, const std::function<void(int64_t, const std::function<void(int64_t, int64_t)> &)> & par,
                       int simd) {
    if (T <= 0) {
        return;
    }
    exl3_dims d = dims_of(w, slice);
    d.simd      = simd_level(simd);
    std::vector<float> xh((size_t) (T * d.n_in)), yr((size_t) (T * d.n_out));
    input_transform(d, x, xs, T, xh.data());
    par(d.nt, [&](int64_t a, int64_t b) { tile_columns(d, xh.data(), T, a, b, yr.data()); });
    output_transform(d, yr.data(), T, y, ys);
}

void exl3_matmul_batch(const std::vector<exl3_job> & jobs,
                       const std::function<void(int64_t, const std::function<void(int64_t, int64_t)> &)> & par,
                       int simd) {
    const int              lvl = simd_level(simd);
    std::vector<exl3_dims> d;
    std::vector<int64_t>   x_off, y_off, nt_off;  // each job's place in xh / yr and in the tile columns
    int64_t                nx = 0, ny = 0, ncols = 0;
    for (const exl3_job & j : jobs) {
        d.push_back(dims_of(*j.w, j.slice));
        d.back().simd = lvl;
        x_off.push_back(nx);
        y_off.push_back(ny);
        nt_off.push_back(ncols);
        nx += j.T * d.back().n_in;
        ny += j.T * d.back().n_out;
        ncols += j.T > 0 ? d.back().nt : 0;
    }
    if (ncols == 0) {
        return;
    }
    thread_local std::vector<float> xh, yr;
    if (xh.size() < (size_t) nx) {
        xh.resize((size_t) nx);
    }
    if (yr.size() < (size_t) ny) {
        yr.resize((size_t) ny);
    }
    float * const xh_p = xh.data();
    float * const yr_p = yr.data();
    const bool    wide = nx > (int64_t) 1 << 16;  // (the transforms on the pool only when they are not small)
    auto          in   = [&](int64_t a, int64_t b) {
        for (int64_t k = a; k < b; ++k) {
            if (jobs[(size_t) k].T > 0) {
                input_transform(d[(size_t) k], jobs[(size_t) k].x, jobs[(size_t) k].xs, jobs[(size_t) k].T,
                                xh_p + x_off[(size_t) k]);
            }
        }
    };
    wide ? par((int64_t) jobs.size(), in) : in(0, (int64_t) jobs.size());
    par(ncols, [&](int64_t a, int64_t b) {
        // the jobs whose tile columns [nt_off, nt_off + nt) meet [a, b)
        for (size_t k = 0; k < jobs.size(); ++k) {
            if (jobs[k].T <= 0) {
                continue;
            }
            const int64_t lo = std::max(a, nt_off[k]), hi = std::min(b, nt_off[k] + d[k].nt);
            if (lo < hi) {
                tile_columns(d[k], xh_p + x_off[k], jobs[k].T, lo - nt_off[k], hi - nt_off[k],
                             yr_p + y_off[k]);
            }
        }
    });
    auto out = [&](int64_t a, int64_t b) {
        for (int64_t k = a; k < b; ++k) {
            if (jobs[(size_t) k].T > 0) {
                output_transform(d[(size_t) k], yr_p + y_off[(size_t) k], jobs[(size_t) k].T, jobs[(size_t) k].y,
                                 jobs[(size_t) k].ys);
            }
        }
    };
    wide ? par((int64_t) jobs.size(), out) : out(0, (int64_t) jobs.size());
}

void exl3_dequantize(const gguf_tensor & w, int64_t slice, float * out) {
    // column by column of the identity: the matrix applied to every unit input
    const exl3_dims    d = dims_of(w, slice);
    std::vector<float> e((size_t) d.n_in, 0.0f), col((size_t) d.n_out);
    for (int64_t i = 0; i < d.n_in; ++i) {
        e[(size_t) i] = 1.0f;
        exl3_matmul(w, slice, e.data(), d.n_in, 1, col.data(), d.n_out, 1, 0);  // (the scalar path: exact sums)
        e[(size_t) i] = 0.0f;
        for (int64_t o = 0; o < d.n_out; ++o) {
            out[o * d.n_in + i] = col[(size_t) o];
        }
    }
}

void exl3_ring_row(const gguf_tensor & t, uint64_t row, float * out) {
    if (!is_exl3_ring_type(t.type) || t.x3 == nullptr) {
        throw error("tensor " + t.name + " is not an EXL3 n-gram table");
    }
    const int       K   = t.x3->K;
    const int64_t   dim = t.ne[0];
    const uint64_t  rb  = row_bytes(t.type, dim);
    const uint8_t * p   = t.data + row * rb;
    uint16_t        sc;
    std::memcpy(&sc, p, 2);
    const float   scale = fp16f(sc);
    const int64_t words = dim * K / 16;
    // the symbol of every position: K bits at bit i K of the little-endian 16-bit words, read through two words
    uint32_t              sym_stk[512];
    std::vector<uint32_t> sym_heap;
    uint32_t *            sym = sym_stk;
    if (dim > 512) {
        sym_heap.resize((size_t) dim);
        sym = sym_heap.data();
    }
    const uint32_t mask = (1u << K) - 1u;
    auto           word = [&](int64_t i) -> uint32_t {
        if (i >= words) {
            i -= words;
        }
        uint16_t v;
        std::memcpy(&v, p + 2 + 2 * i, 2);
        return (uint32_t) v;
    };
    for (int64_t i = 0; i < dim; ++i) {
        const int64_t  bit = i * K;
        const int64_t  w0  = bit >> 4;
        const uint32_t win = word(w0) | (word(w0 + 1) << 16);
        sym[i]             = (win >> (bit & 15)) & mask;
    }
    const auto &     off  = t.x3->head_offsets;
    const int64_t    head = (int64_t) (std::upper_bound(off.begin(), off.end(), row) - off.begin()) - 1;
    const float *    cb   = exl3_codebook(t.x3->cb);
    const uint16_t * hb   = head >= 0 ? (t.x3->head_bias + (uint64_t) head * (uint64_t) dim) : nullptr;
    const int        nj   = (15 + K) / K;
    for (int64_t i = 0; i < dim; ++i) {
        uint32_t s   = 0;
        int64_t  idx = i;
        for (int j = 0; j < nj; ++j) {
            s |= sym[idx] << (j * K);
            if (--idx < 0) {
                idx += dim;
            }
        }
        s &= 0xffffu;
        const float bias = hb != nullptr ? fp16f(hb[i]) : 0.0f;
        out[i]           = cb[s] * scale + bias;
    }
}

}  // namespace q4
