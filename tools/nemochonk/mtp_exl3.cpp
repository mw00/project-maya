// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - nemochonk
//
// mtp_exl3: a NemoChonk MTP drafter file (mtp-*.gguf) with its routed experts re-quantised to EXL3, on the CPU.
//
//   mtp_exl3 --src mtp-NemoChonk-Flash-...-MXFP4.gguf --out mtp-NemoChonk-Flash-...-EXL3-2.0.gguf
//            [--bits 2] [--threads N] [--drop-embd-head] [--experts N] [--pre 24] [--seed S]
//   mtp_exl3 --selftest DIR
//
// The drafter's routed experts (blk.N.ffn_up_exps / ffn_down_exps, MXFP4 as fetch_mtp_gguf.py writes them: 11.2 MiB
// an expert for Flash) become EXL3 expert sets at K bits a weight (src/nemochonk/nc_exl3.h: the trunk's format, the
// engine's EXL3 expert kernels; K = 2: 5.29 MiB an expert). Every other tensor is copied byte for byte, and so is the
// metadata (plus one key naming the conversion). --drop-embd-head leaves out token_embd / output: the engine then
// drafts with the trunk's (what MAYA_NC_MTP_SHARE=1 and MAYA_NC_HELPER_DRAFT=1 do anyway).
//
// The quantiser is exllamav3's scheme without a Hessian (an identity one: a drafter's error only lowers its share of
// accepted drafts, every draft is verified): per matrix W [n_out][n_in]
//   svh = sv * r * a, suh = su, Wi^T = H (diag(sv / r) W diag(su)) H
// with sv, su random signs (seeded per tensor and expert), r the RMS of each row of W, H the 128-point Hadamard
// transform of each 128-block on both sides, and Wi's 16x16 tiles each a tail-biting trellis of 256 K-bit steps found
// by Viterbi over all 65536 states of the "mul1" codebook (one pass over a window of 2 x pre steps around the ring's
// seam fixes the 16 - K bits the ring's ends share, then a full pass with them fixed), a the least-squares scale of the
// whole matrix. Each matrix is decoded back with the engine's own reference (nc_exl3.cpp) and its relative error
// reported (Gaussian data at K = 2: 0.069, about 11.6 dB).
//
// Streaming: one expert at a time (both matrices), read with pread and dropped from the page cache, written with
// pwrite; <out>.partial and <out>.partial.progress let a second run continue where the first stopped. The file is
// renamed to <out> when every expert is done.
//
// Build (no other dependency):
//   g++ -O3 -march=native -std=c++17 -pthread -I src/nemochonk tools/nemochonk/mtp_exl3.cpp src/nemochonk/nc_exl3.cpp
// (the CMake build makes it as nc_mtp_exl3).

#include "nc_exl3.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mtpq {

[[noreturn]] void fail(const char * fmt, ...) {
    char    buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    throw std::runtime_error(buf);
}

void logf(const char * fmt, ...) {
    char    buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    char       ts[32];
    std::strftime(ts, sizeof(ts), "%H:%M:%S", std::localtime(&now));
    std::fprintf(stderr, "%s %s\n", ts, buf);
    std::fflush(stderr);
}

// ------------------------------------------------------------------ small numeric helpers
uint16_t f32_to_f16(float f) {   // round to nearest even
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    x &= 0x7FFFFFFFu;
    if (x >= 0x47800000u) { return (uint16_t) (sign | (x > 0x7F800000u ? 0x7E00u : 0x7C00u)); }
    if (x < 0x38800000u) {
        if (x < 0x33000000u) { return (uint16_t) sign; }
        const int      sh = 126 - (int) (x >> 23);
        const uint32_t m = (x & 0x7FFFFFu) | 0x800000u;
        uint32_t       r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1u))) { ++r; }
        return (uint16_t) (sign | r);
    }
    uint32_t       r = (((x >> 23) - 112u) << 10) | ((x & 0x7FFFFFu) >> 13);
    const uint32_t rem = x & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) { ++r; }
    return (uint16_t) (sign | r);
}

float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31;
    uint32_t       e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, u;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; ++sh; }
            u = s | ((uint32_t) (113 - sh) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// MXFP4 (ggml block: an E8M0 byte, then 16 bytes: value j's code in the low nibble of byte j, value j + 16's in the
// high one; the value is kvalues[code] * 2^(e - 128), ggml's doubled E2M1 table with the halved scale).
void dequant_mxfp4(const uint8_t * src, float * dst, int64_t n) {
    static const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    for (int64_t b = 0; b < n / 32; ++b) {
        const uint8_t * q = src + b * 17;
        const float     d = std::ldexp(1.0f, (int) q[0] - 128);
        float *         o = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
            o[j] = (float) kv[q[1 + j] & 15] * d;
            o[j + 16] = (float) kv[q[1 + j] >> 4] * d;
        }
    }
}

// ------------------------------------------------------------------ the trellis encoder
inline uint32_t rotl16(uint32_t x, int r) {
    r &= 15;
    return r == 0 ? x : (((x << r) | (x >> (16 - r))) & 0xFFFFu);
}
inline uint32_t rotr16(uint32_t x, int r) { return rotl16(x, (16 - (r & 15)) & 15); }

// tile step p <-> (row r = input, column c = output), nc_exl3.h's nc_exl3_step
struct step_map {
    uint8_t r[256], c[256];
    step_map() {
        for (int rr = 0; rr < 16; ++rr) {
            for (int cc = 0; cc < 16; ++cc) {
                const int p = nc_exl3_step(rr, cc);
                r[p] = (uint8_t) rr;
                c[p] = (uint8_t) cc;
            }
        }
    }
};
const step_map & smap() {
    static const step_map m;
    return m;
}

// Viterbi over the 65536 16-bit states. Step p's state is s_p = (s_{p-1} << K | b_p) & 0xFFFF; its value
// nc_exl3_value(s_p). The costs are kept in place at the physical index rotr16(s, K p): a step then replaces one K-bit
// field of the index (at bit f = 16 - K p mod 16) - the dropped bits j by the new bits q - so each group of 2^K entries
// that differ only in that field is read and written in place, contiguously for every field above the lowest bits.
// K must divide 16 (1, 2, 4, 8).
struct encoder {
    int                  K, NB, NR, NH;
    const float *        cb;   // [NR][65536]: the codebook in step p's physical order (p mod NR)
    std::vector<float>   a;
    std::vector<uint8_t> bt;   // [steps][NH]: the predecessor field j of each group

    static const std::vector<float> & tables(int K) {
        static std::vector<float> t[9];
        static std::once_flag     once[9];
        std::call_once(once[K], [K] {
            const int NR = 16 / K;
            t[K].resize((size_t) NR * 65536);
            for (int r = 0; r < NR; ++r) {
                for (uint32_t x = 0; x < 65536; ++x) { t[K][(size_t) r * 65536 + x] = nc_exl3_value(rotl16(x, K * r)); }
            }
        });
        return t[K];
    }

    explicit encoder(int k) : K(k), NB(1 << k), NR(16 / k), NH(1 << (16 - k)), a(65536) {
        if (k != 1 && k != 2 && k != 4 && k != 8) { fail("--bits %d: this encoder takes 1, 2, 4 or 8", k); }
        cb = tables(k).data();
    }

    template <int KK, int F>
    static void step_f(float * __restrict a, const float * __restrict cbp, uint8_t * __restrict bp, float t) {
        constexpr int NBB = 1 << KK, LO = 1 << F, HI = 1 << (16 - F - KK);
        for (int hi = 0; hi < HI; ++hi) {
            float * __restrict ab = a + ((size_t) hi << (F + KK));
            const float * __restrict cbb = cbp + ((size_t) hi << (F + KK));
            uint8_t * __restrict bb = bp + ((size_t) hi << F);
            for (int lo = 0; lo < LO; ++lo) {
                float   m;
                uint8_t am;
                if constexpr (NBB == 4) {
                    const float a0 = ab[lo], a1 = ab[lo + LO], a2 = ab[lo + 2 * LO], a3 = ab[lo + 3 * LO];
                    const bool  c01 = a1 < a0, c23 = a3 < a2;
                    const float m01 = c01 ? a1 : a0, m23 = c23 ? a3 : a2;
                    const bool  c = m23 < m01;
                    m = c ? m23 : m01;
                    am = (uint8_t) (c ? 2 + (int) c23 : (int) c01);
                } else {
                    m = ab[lo];
                    am = 0;
                    for (int j = 1; j < NBB; ++j) {
                        const float v = ab[lo + j * LO];
                        const bool  c = v < m;
                        m = c ? v : m;
                        am = c ? (uint8_t) j : am;
                    }
                }
                bb[lo] = am;
                for (int q = 0; q < NBB; ++q) {
                    const float d = cbb[lo + q * LO] - t;
                    ab[lo + q * LO] = m + d * d;
                }
            }
        }
    }
    template <int KK, int F = 0>
    static void step_k(int f, float * a, const float * cbp, uint8_t * bp, float t) {
        if constexpr (F + KK <= 16) {
            if (f == F) {
                step_f<KK, F>(a, cbp, bp, t);
                return;
            }
            step_k<KK, F + KK>(f, a, cbp, bp, t);
        }
    }
    void step(int f, const float * cbp, uint8_t * bp, float t) {
        switch (K) {
            case 1: step_k<1>(f, a.data(), cbp, bp, t); break;
            case 2: step_k<2>(f, a.data(), cbp, bp, t); break;
            case 4: step_k<4>(f, a.data(), cbp, bp, t); break;
            default: step_k<8>(f, a.data(), cbp, bp, t); break;
        }
    }

    // n steps over t[0 .. n); fixed >= 0: only states with s_0 >> K == fixed start. After it a holds step n - 1's costs.
    void run(const float * t, int n, int fixed) {
        bt.resize((size_t) n * (size_t) NH);
        for (uint32_t s = 0; s < 65536; ++s) {
            const float d = cb[s] - t[0];
            a[s] = (fixed < 0 || (int) (s >> K) == fixed) ? d * d : 1e30f;
        }
        for (int p = 1; p < n; ++p) {
            const int r = p % NR;
            step((16 - K * r) & 15, cb + (size_t) r * 65536, bt.data() + (size_t) p * (size_t) NH, t[p]);
        }
    }
    uint32_t logical(uint32_t x, int p) const { return rotl16(x, K * (p % NR)); }
    void     back(int n, uint32_t s, uint16_t * st) const {
        for (int p = n - 1; p >= 0; --p) {
            st[p] = (uint16_t) s;
            if (p == 0) { break; }
            const int      r = p % NR, f = (16 - K * r) & 15;
            const uint32_t x = rotr16(s, K * r);
            const uint32_t h = ((x >> (f + K)) << f) | (x & ((1u << f) - 1u));
            const uint32_t j = bt[(size_t) p * (size_t) NH + h];
            s = (s >> K) | (j << (16 - K));
        }
    }

    // One tile: t[256] targets in step order -> st[256] states, tail-biting (s_255's low 16 - K bits = s_0's high).
    // Returns the squared error.
    float encode(const float * t, uint16_t * st, int pre) {
        float    tr[512];
        uint16_t sr[512];
        pre = std::max(8, std::min(pre, 128));
        for (int i = 0; i < pre; ++i) {
            tr[i] = t[256 - pre + i];
            tr[pre + i] = t[i];
        }
        run(tr, 2 * pre, -1);
        uint32_t bx = 0;
        for (uint32_t x = 1; x < 65536; ++x) {
            if (a[x] < a[bx]) { bx = x; }
        }
        back(2 * pre, logical(bx, 2 * pre - 1), sr);
        const uint32_t mask = (1u << (16 - K)) - 1u, O = sr[pre - 1] & mask;
        run(t, 256, (int) O);
        int64_t bf = -1;
        float   bc = 0.0f;
        for (uint32_t x = 0; x < 65536; ++x) {
            const uint32_t s = logical(x, 255);
            if ((s & mask) == O && (bf < 0 || a[x] < bc)) {
                bf = s;
                bc = a[x];
            }
        }
        back(256, (uint32_t) bf, st);
        return bc;
    }
};

// The states of a tile as its 8 K uint32 words (the ring of 256 K bits, MSB first: step p's new bits at [p K, p K + K)).
void pack_tile(const uint16_t * st, int K, uint32_t * w) {
    std::memset(w, 0, (size_t) 8 * K * sizeof(uint32_t));
    for (int p = 0; p < 256; ++p) {
        const uint32_t v = st[p] & ((1u << K) - 1u);
        for (int b = 0; b < K; ++b) {
            const uint32_t bit = (v >> (K - 1 - b)) & 1u;
            const int      pos = p * K + b;
            w[pos >> 5] |= bit << (31 - (pos & 31));
        }
    }
}

// ------------------------------------------------------------------ threads
void parallel_for(int n, int threads, const std::function<void(int, int)> & fn) {
    threads = std::max(1, std::min(threads, n));
    if (threads == 1) {
        for (int i = 0; i < n; ++i) { fn(i, 0); }
        return;
    }
    std::atomic<int>         next{0};
    std::vector<std::thread> th;
    std::exception_ptr       err;
    std::mutex               err_mu;
    for (int t = 0; t < threads; ++t) {
        th.emplace_back([&, t] {
            try {
                for (int i; (i = next.fetch_add(1)) < n;) { fn(i, t); }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!err) { err = std::current_exception(); }
                next.store(n);
            }
        });
    }
    for (auto & x : th) { x.join(); }
    if (err) { std::rethrow_exception(err); }
}

// ------------------------------------------------------------------ one matrix
struct mat_stats {
    double err2 = 0, ref2 = 0;   // the decoded matrix's squared error and the source's squared norm
    double rel() const { return ref2 > 0 ? err2 / ref2 : 0.0; }
};

struct quantizer {
    int                   K, threads, pre;
    std::vector<encoder*> enc;   // one a thread
    explicit quantizer(int k, int th, int pr) : K(k), threads(std::max(1, th)), pre(pr) {
        for (int i = 0; i < threads; ++i) { enc.push_back(new encoder(k)); }
    }
    ~quantizer() {
        for (auto * e : enc) { delete e; }
    }
    quantizer(const quantizer &) = delete;
    quantizer & operator=(const quantizer &) = delete;

    // W [n_out][n_in] (rows: outputs) -> blob (nc_exl3_row_bytes * n_out bytes). seed picks the signs.
    mat_stats quantize(const float * W, int64_t n_in, int64_t n_out, uint64_t seed, uint8_t * blob) const {
        const int      k2 = 2 * K;
        const uint32_t type = nc_exl3_type(k2, n_in, n_out);
        if (!nc_exl3_dims_ok(type, n_in, n_out)) {
            fail("matrix %" PRId64 " x %" PRId64 " is not EXL3-able (whole 128-blocks)", n_in, n_out);
        }
        const uint64_t stride = nc_exl3_row_bytes(type, n_in) * (uint64_t) n_out;
        std::memset(blob, 0, (size_t) stride);
        std::vector<float> rr((size_t) n_out), sv((size_t) n_out), su((size_t) n_in);
        for (int64_t o = 0; o < n_out; ++o) { sv[(size_t) o] = (splitmix64(seed * 2 + 0x5f + (uint64_t) o * 0x10001) & 1) ? -1.f : 1.f; }
        for (int64_t i = 0; i < n_in; ++i) { su[(size_t) i] = (splitmix64(seed * 2 + 0x2b + (uint64_t) i * 0x20003) & 1) ? -1.f : 1.f; }
        // T = H (diag(sv / r) W diag(su)) H, rows = outputs; T[o][i] = Wi[i][o]
        std::vector<float> T((size_t) (n_in * n_out));
        parallel_for((int) (n_out / 128), threads, [&](int ob, int) {
            for (int64_t o = ob * 128; o < ob * 128 + 128; ++o) {
                const float * w = W + o * n_in;
                double        s2 = 0;
                for (int64_t i = 0; i < n_in; ++i) { s2 += (double) w[i] * w[i]; }
                float r = (float) std::sqrt(s2 / (double) n_in);
                if (!(r > 1e-20f)) { r = 1.0f; }
                rr[(size_t) o] = r;
                const float g = sv[(size_t) o] / r;
                float *     t = T.data() + o * n_in;
                for (int64_t i = 0; i < n_in; ++i) { t[i] = w[i] * g * su[(size_t) i]; }
                for (int64_t i0 = 0; i0 < n_in; i0 += 128) { nc::exl3_had128(t + i0); }
            }
            float col[128];
            for (int64_t i = 0; i < n_in; ++i) {
                for (int c = 0; c < 128; ++c) { col[c] = T[(size_t) ((ob * 128 + c) * n_in + i)]; }
                nc::exl3_had128(col);
                for (int c = 0; c < 128; ++c) { T[(size_t) ((ob * 128 + c) * n_in + i)] = col[c]; }
            }
        });
        // the tiles; tile (it, jt) = Wi[it*16 .. +16][jt*16 .. +16]
        const int64_t       nti = n_in / 16, ntj = n_out / 16;
        const step_map &    sm = smap();
        const int           n_chunks = (int) (nti * ntj / 16);
        std::vector<double> qt((size_t) n_chunks, 0.0), qq((size_t) n_chunks, 0.0);   // (summed in order: the same
                                                                                       //  scale with any thread count)
        parallel_for(n_chunks, threads, [&](int chunk, int th) {
            encoder & E = *enc[(size_t) th];
            float     t[256];
            uint16_t  st[256];
            uint32_t  w[64];
            for (int64_t tile = (int64_t) chunk * 16; tile < (int64_t) chunk * 16 + 16; ++tile) {
                const int64_t it = tile / ntj, jt = tile % ntj;
                for (int p = 0; p < 256; ++p) {
                    t[p] = T[(size_t) ((jt * 16 + sm.c[p]) * n_in + it * 16 + sm.r[p])];
                }
                E.encode(t, st, pre);
                double a = 0, b = 0;
                for (int p = 0; p < 256; ++p) {
                    const float q = nc_exl3_value(st[p]);
                    a += (double) q * t[p];
                    b += (double) q * q;
                }
                qt[(size_t) chunk] += a;
                qq[(size_t) chunk] += b;
                pack_tile(st, K, w);
                std::memcpy(blob + (size_t) (it * ntj + jt) * (size_t) (16 * k2), w, (size_t) (16 * k2));
            }
        });
        double sqt = 0, sqq = 0;
        for (int i = 0; i < n_chunks; ++i) {
            sqt += qt[(size_t) i];
            sqq += qq[(size_t) i];
        }
        const double alpha = sqq > 0 ? sqt / sqq : 1.0;
        uint8_t *    svh = blob + nc_exl3_svh_off(type, n_in, n_out);
        uint8_t *    suh = blob + nc_exl3_suh_off(type, n_in, n_out);
        for (int64_t o = 0; o < n_out; ++o) {
            const uint16_t h = f32_to_f16((float) (sv[(size_t) o] * rr[(size_t) o] * alpha));
            std::memcpy(svh + 2 * o, &h, 2);
        }
        for (int64_t i = 0; i < n_in; ++i) {
            const uint16_t h = f32_to_f16(su[(size_t) i]);
            std::memcpy(suh + 2 * i, &h, 2);
        }
        // decode with the engine's reference and measure
        std::vector<double> e2((size_t) threads, 0.0), r2((size_t) threads, 0.0);
        std::vector<float>  s_uh((size_t) n_in), s_vh((size_t) n_out);
        nc::exl3_scales(blob, type, n_in, n_out, s_uh.data(), s_vh.data());
        parallel_for((int) (n_out / 128), threads, [&](int ob, int th) {
            std::vector<float> scratch((size_t) (128 * n_in)), rows((size_t) (128 * n_in));
            nc::exl3_block_rows(blob, type, n_in, n_out, ob * 128, s_uh.data(), s_vh.data(), scratch.data(), rows.data());
            double e = 0, r = 0;
            for (int c = 0; c < 128; ++c) {
                const float * w = W + (ob * 128 + c) * n_in;
                const float * d = rows.data() + (size_t) c * (size_t) n_in;
                for (int64_t i = 0; i < n_in; ++i) {
                    const double x = (double) d[i] - w[i];
                    e += x * x;
                    r += (double) w[i] * w[i];
                }
            }
            e2[(size_t) th] += e;
            r2[(size_t) th] += r;
        });
        mat_stats ms;
        for (int i = 0; i < threads; ++i) {
            ms.err2 += e2[(size_t) i];
            ms.ref2 += r2[(size_t) i];
        }
        return ms;
    }
};

// ------------------------------------------------------------------ GGUF
struct gguf_tinfo {
    std::string name;
    uint32_t    n_dims = 0;
    int64_t     ne[4] = {1, 1, 1, 1};
    uint32_t    type = 0;
    uint64_t    offset = 0;   // in the data section
    uint64_t    size = 0;     // bytes (from the offsets: up to the next tensor / the end of the file)
};

struct gguf_src {
    int                     fd = -1;
    uint64_t                file_size = 0;
    uint32_t                version = 0;
    uint64_t                n_kv = 0;
    std::vector<uint8_t>    kv_bytes;   // the metadata section as it is
    uint64_t                alignment = 32;
    uint64_t                data_start = 0;
    std::vector<gguf_tinfo> t;

    ~gguf_src() {
        if (fd >= 0) { ::close(fd); }
    }
    void pread_all(void * dst, uint64_t n, uint64_t off) const {
        uint8_t * p = (uint8_t *) dst;
        while (n > 0) {
            const ssize_t r = ::pread(fd, p, (size_t) std::min<uint64_t>(n, 1ull << 30), (off_t) off);
            if (r <= 0) { fail("read failed at offset %" PRIu64, off); }
            p += r;
            n -= (uint64_t) r;
            off += (uint64_t) r;
        }
    }
};

struct reader {
    const gguf_src & g;
    uint64_t         pos;
    std::vector<uint8_t> buf;
    uint64_t             buf_off = 0;
    reader(const gguf_src & s, uint64_t p) : g(s), pos(p) {}
    void get(void * dst, uint64_t n) {
        if (pos + n > g.file_size) { fail("truncated GGUF header"); }
        if (pos < buf_off || pos + n > buf_off + buf.size()) {
            buf_off = pos;
            buf.resize((size_t) std::min<uint64_t>(std::max<uint64_t>(n, 1u << 20), g.file_size - pos));
            g.pread_all(buf.data(), buf.size(), pos);
        }
        std::memcpy(dst, buf.data() + (pos - buf_off), (size_t) n);
        pos += n;
    }
    uint32_t    u32() { uint32_t v; get(&v, 4); return v; }
    uint64_t    u64() { uint64_t v; get(&v, 8); return v; }
    std::string str() {
        const uint64_t n = u64();
        if (n > (1ull << 30)) { fail("bad GGUF string length"); }
        std::string s((size_t) n, '\0');
        if (n) { get(&s[0], n); }
        return s;
    }
    void skip_val(uint32_t ty, bool top, const std::string & key, uint64_t & align) {
        static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (ty == 8) {
            str();
        } else if (ty == 9) {
            const uint32_t et = u32();
            const uint64_t n = u64();
            if (et == 8) {
                for (uint64_t i = 0; i < n; ++i) { str(); }
            } else if (et < 13 && sz[et] > 0) {
                std::vector<uint8_t> tmp;
                uint64_t             left = n * (uint64_t) sz[et];
                while (left > 0) {
                    const uint64_t c = std::min<uint64_t>(left, 1u << 20);
                    tmp.resize((size_t) c);
                    get(tmp.data(), c);
                    left -= c;
                }
            } else {
                fail("bad GGUF array type %u", et);
            }
        } else if (ty < 13 && sz[ty] > 0) {
            uint8_t v[8] = {0};
            get(v, (uint64_t) sz[ty]);
            if (top && key == "general.alignment" && ty == 4) {
                uint32_t a;
                std::memcpy(&a, v, 4);
                align = a;
            }
        } else {
            fail("bad GGUF value type %u", ty);
        }
    }
};

void open_src(const std::string & path, gguf_src & g) {
    g.fd = ::open(path.c_str(), O_RDONLY);
    if (g.fd < 0) { fail("cannot open %s", path.c_str()); }
    struct stat sb;
    if (fstat(g.fd, &sb) != 0) { fail("cannot stat %s", path.c_str()); }
    g.file_size = (uint64_t) sb.st_size;
    reader rd(g, 0);
    char   magic[4];
    rd.get(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) { fail("%s: not a GGUF file", path.c_str()); }
    g.version = rd.u32();
    if (g.version < 2) { fail("%s: GGUF version %u is not supported", path.c_str(), g.version); }
    const uint64_t n_t = rd.u64();
    g.n_kv = rd.u64();
    const uint64_t kv0 = rd.pos;
    for (uint64_t i = 0; i < g.n_kv; ++i) {
        const std::string key = rd.str();
        const uint32_t    ty = rd.u32();
        rd.skip_val(ty, true, key, g.alignment);
    }
    const uint64_t kv1 = rd.pos;
    g.kv_bytes.resize((size_t) (kv1 - kv0));
    g.pread_all(g.kv_bytes.data(), g.kv_bytes.size(), kv0);
    g.t.resize((size_t) n_t);
    for (auto & ti : g.t) {
        ti.name = rd.str();
        ti.n_dims = rd.u32();
        if (ti.n_dims < 1 || ti.n_dims > 4) { fail("tensor %s: %u dims", ti.name.c_str(), ti.n_dims); }
        for (uint32_t d = 0; d < ti.n_dims; ++d) { ti.ne[d] = (int64_t) rd.u64(); }
        ti.type = rd.u32();
        ti.offset = rd.u64();
    }
    if (g.alignment == 0 || (g.alignment & (g.alignment - 1)) != 0) { fail("bad general.alignment"); }
    g.data_start = (rd.pos + g.alignment - 1) / g.alignment * g.alignment;
    std::vector<size_t> ord(g.t.size());
    for (size_t i = 0; i < ord.size(); ++i) { ord[i] = i; }
    std::sort(ord.begin(), ord.end(), [&](size_t x, size_t y) { return g.t[x].offset < g.t[y].offset; });
    for (size_t k = 0; k < ord.size(); ++k) {
        const uint64_t end = (k + 1 < ord.size()) ? g.t[ord[k + 1]].offset : g.file_size - g.data_start;
        if (end < g.t[ord[k]].offset) { fail("bad tensor offsets"); }
        g.t[ord[k]].size = end - g.t[ord[k]].offset;
    }
}

void put(std::vector<uint8_t> & o, const void * p, size_t n) {
    o.insert(o.end(), (const uint8_t *) p, (const uint8_t *) p + n);
}
void put_u32(std::vector<uint8_t> & o, uint32_t v) { put(o, &v, 4); }
void put_u64(std::vector<uint8_t> & o, uint64_t v) { put(o, &v, 8); }
void put_str(std::vector<uint8_t> & o, const std::string & s) {
    put_u64(o, s.size());
    put(o, s.data(), s.size());
}

struct out_file {
    int fd = -1;
    ~out_file() {
        if (fd >= 0) { ::close(fd); }
    }
    void pwrite_all(const void * src, uint64_t n, uint64_t off) const {
        const uint8_t * p = (const uint8_t *) src;
        while (n > 0) {
            const ssize_t r = ::pwrite(fd, p, (size_t) std::min<uint64_t>(n, 1ull << 30), (off_t) off);
            if (r <= 0) { fail("write failed at offset %" PRIu64, off); }
            p += r;
            n -= (uint64_t) r;
            off += (uint64_t) r;
        }
    }
};

int sync_data(int fd) {
#if defined(__APPLE__)
    return ::fsync(fd);
#else
    return ::fdatasync(fd);
#endif
}

void drop_cache(int fd, uint64_t off, uint64_t n) {
#if defined(POSIX_FADV_DONTNEED)
    (void) posix_fadvise(fd, (off_t) off, (off_t) n, POSIX_FADV_DONTNEED);
#else
    (void) fd; (void) off; (void) n;
#endif
}

struct options {
    std::string src, out;
    int         bits = 2;
    int         threads = 0;
    int         pre = 24;
    int         max_experts = -1;   // < 0: all (else only the first N are converted: for timing; the file is not finished)
    uint64_t    seed = 0x4d54505133ull;
    bool        drop_embd_head = false;
    bool        quiet = false;
};

bool is_expert_tensor(const gguf_tinfo & t) {
    auto ends = [&](const char * s) {
        const size_t n = std::strlen(s);
        return t.name.size() >= n && t.name.compare(t.name.size() - n, n, s) == 0;
    };
    // (ggml-org's drafter GGUF writes every tensor with 4 dims, trailing ones included: count the real ones)
    uint32_t nd = t.n_dims;
    while (nd > 1 && t.ne[nd - 1] == 1) { --nd; }
    return nd == 3 && (ends("ffn_up_exps.weight") || ends("ffn_down_exps.weight"));
}

struct summary {
    uint64_t in_bytes = 0, out_bytes = 0, src_exp_bytes = 0, out_exp_bytes = 0;
    uint64_t per_expert_src = 0, per_expert_out = 0;
    int64_t  n_expert = 0;
    double   rel_up = 0, rel_down = 0;   // mean relative squared error of the decoded matrices
};

// Returns the summary; writes <out> (or <out>.partial when max_experts stops early).
summary convert(const options & op) {
    const int K = op.bits;
    if (K != 1 && K != 2 && K != 4 && K != 8) { fail("--bits %d: 1, 2, 4 or 8", K); }
    gguf_src g;
    open_src(op.src, g);
    // the plan: tensor infos with new types / sizes / offsets
    struct plan_t {
        size_t   src;
        uint32_t type;
        uint64_t size, offset;
        bool     exl3;
        int64_t  n_in, n_out, n_exp;
        uint64_t stride_src, stride_out;
    };
    std::vector<plan_t> plan;
    int64_t             n_expert = -1;
    for (size_t i = 0; i < g.t.size(); ++i) {
        const gguf_tinfo & t = g.t[i];
        if (op.drop_embd_head && (t.name == "token_embd.weight" || t.name == "output.weight")) { continue; }
        plan_t p{};
        p.src = i;
        if (is_expert_tensor(t)) {
            if (t.type != 39) { fail("tensor %s: type %u, this tool reads MXFP4 (39) experts", t.name.c_str(), t.type); }
            p.exl3 = true;
            p.n_in = t.ne[0];
            p.n_out = t.ne[1];
            p.n_exp = t.ne[2];
            if (p.n_in % 32) { fail("tensor %s: rows of %" PRId64, t.name.c_str(), p.n_in); }
            p.stride_src = (uint64_t) (p.n_in / 32 * 17) * (uint64_t) p.n_out;
            if (t.size < p.stride_src * (uint64_t) p.n_exp) { fail("tensor %s: short data", t.name.c_str()); }
            p.type = nc_exl3_type(2 * K, p.n_in, p.n_out);
            if (!nc_exl3_dims_ok(p.type, p.n_in, p.n_out) || nc_exl3_hdr_for(p.n_in, p.n_out) > 63) {
                fail("tensor %s (%" PRId64 " x %" PRId64 ") cannot be EXL3 (whole 128-blocks only)", t.name.c_str(),
                     p.n_in, p.n_out);
            }
            p.stride_out = nc_exl3_row_bytes(p.type, p.n_in) * (uint64_t) p.n_out;
            p.size = p.stride_out * (uint64_t) p.n_exp;
            if (n_expert >= 0 && n_expert != p.n_exp) { fail("expert tensors disagree on the expert count"); }
            n_expert = p.n_exp;
        } else {
            p.type = t.type;
            p.size = t.size;
        }
        plan.push_back(p);
    }
    if (n_expert <= 0) { fail("%s: no routed-expert tensors (blk.N.ffn_up_exps / ffn_down_exps)", op.src.c_str()); }
    // header
    std::vector<uint8_t> hdr;
    put(hdr, "GGUF", 4);
    put_u32(hdr, g.version);
    put_u64(hdr, plan.size());
    put_u64(hdr, g.n_kv + 1);
    put(hdr, g.kv_bytes.data(), g.kv_bytes.size());
    {
        char note[512];
        const char * base = std::strrchr(op.src.c_str(), '/');
        std::snprintf(note, sizeof(note),
                      "routed experts EXL3 K=%d (tools/nemochonk/mtp_exl3.cpp: Viterbi, identity Hessian, pre %d, "
                      "seed %" PRIu64 ") from %s%s", K, op.pre, op.seed, base ? base + 1 : op.src.c_str(),
                      op.drop_embd_head ? "; token_embd/output left out (the trunk's are used)" : "");
        put_str(hdr, "nemochonk.mtp.experts_requant");
        put_u32(hdr, 8);
        put_str(hdr, note);
    }
    uint64_t off = 0;
    for (auto & p : plan) {
        p.offset = off;
        off += (p.size + g.alignment - 1) / g.alignment * g.alignment;
    }
    for (const auto & p : plan) {
        const gguf_tinfo & t = g.t[p.src];
        put_str(hdr, t.name);
        // (the real dims: ggml-org writes trailing ones, and the engine reads an EXL3 expert set only as 3 dims)
        uint32_t nd = t.n_dims;
        while (nd > 1 && t.ne[nd - 1] == 1) { --nd; }
        put_u32(hdr, nd);
        for (uint32_t d = 0; d < nd; ++d) { put_u64(hdr, (uint64_t) t.ne[d]); }
        put_u32(hdr, p.type);
        put_u64(hdr, p.offset);
    }
    while (hdr.size() % g.alignment) { hdr.push_back(0); }
    const uint64_t data0 = hdr.size();
    const uint64_t total = data0 + off;

    // resume
    const std::string partial = op.out + ".partial", prog = op.out + ".partial.progress";
    char sig[512];
    std::snprintf(sig, sizeof(sig), "src_size %" PRIu64 " bits %d pre %d seed %" PRIu64 " drop %d total %" PRIu64,
                  g.file_size, K, op.pre, op.seed, (int) op.drop_embd_head, total);
    int  done_experts = 0;
    bool copied = false;
    {
        std::FILE * f = std::fopen(prog.c_str(), "r");
        struct stat sb;
        if (f && ::stat(partial.c_str(), &sb) == 0 && (uint64_t) sb.st_size == total) {
            char line[600] = {0};
            if (std::fgets(line, sizeof(line), f)) {
                std::string l(line);
                while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) { l.pop_back(); }
                int c = 0, e = 0;
                if (l == sig && std::fscanf(f, "copied %d experts %d", &c, &e) == 2) {
                    copied = c != 0;
                    done_experts = e;
                }
            }
        }
        if (f) { std::fclose(f); }
    }
    out_file of;
    of.fd = ::open(partial.c_str(), O_RDWR | O_CREAT, 0644);
    if (of.fd < 0) { fail("cannot open %s", partial.c_str()); }
    if (!copied && done_experts == 0) {
        if (::ftruncate(of.fd, 0) != 0 || ::ftruncate(of.fd, (off_t) total) != 0) {
            fail("cannot size %s", partial.c_str());
        }
    }
    auto save_progress = [&](int c, int e) {
        if (sync_data(of.fd) != 0) { fail("fdatasync failed"); }
        const std::string tmp = prog + ".tmp";
        std::FILE *       f = std::fopen(tmp.c_str(), "w");
        if (!f) { fail("cannot write %s", tmp.c_str()); }
        std::fprintf(f, "%s\ncopied %d experts %d\n", sig, c, e);
        std::fclose(f);
        if (std::rename(tmp.c_str(), prog.c_str()) != 0) { fail("cannot write %s", prog.c_str()); }
    };
    if (done_experts > 0 || copied) {
        logf("resuming %s: copied %d, %d of %" PRId64 " experts done", partial.c_str(), (int) copied, done_experts,
             n_expert);
    }

    summary sm;
    sm.in_bytes = g.file_size;
    sm.out_bytes = total;
    sm.n_expert = n_expert;
    if (!copied) {
        of.pwrite_all(hdr.data(), hdr.size(), 0);
        std::vector<uint8_t> buf;
        for (const auto & p : plan) {
            if (p.exl3) { continue; }
            const gguf_tinfo & t = g.t[p.src];
            for (uint64_t o = 0; o < p.size;) {
                const uint64_t n = std::min<uint64_t>(p.size - o, 64ull << 20);
                buf.resize((size_t) n);
                g.pread_all(buf.data(), n, g.data_start + t.offset + o);
                of.pwrite_all(buf.data(), n, data0 + p.offset + o);
                drop_cache(g.fd, g.data_start + t.offset + o, n);
                o += n;
            }
        }
        save_progress(1, 0);
        drop_cache(of.fd, 0, total);
        copied = true;
    }
    const int nthreads = op.threads > 0 ? op.threads : (int) std::max(1u, std::thread::hardware_concurrency());
    quantizer qz(K, nthreads, op.pre);
    std::vector<const plan_t *> exl;
    for (const auto & p : plan) {
        if (p.exl3) { exl.push_back(&p); }
    }
    for (const auto * p : exl) {
        sm.src_exp_bytes += p->stride_src * (uint64_t) p->n_exp;
        sm.out_exp_bytes += p->size;
        sm.per_expert_src += p->stride_src;
        sm.per_expert_out += p->stride_out;
    }
    const int64_t        stop = op.max_experts >= 0 ? std::min<int64_t>(op.max_experts, n_expert) : n_expert;
    std::vector<uint8_t> raw, blob;
    std::vector<float>   W;
    double               sum_rel[2] = {0, 0};
    int                  n_rel[2] = {0, 0};
    const auto           t_start = std::chrono::steady_clock::now();
    for (int64_t e = done_experts; e < stop; ++e) {
        double rel[4] = {0, 0, 0, 0};
        for (size_t k = 0; k < exl.size(); ++k) {
            const plan_t &     p = *exl[k];
            const gguf_tinfo & t = g.t[p.src];
            raw.resize((size_t) p.stride_src);
            const uint64_t src_off = g.data_start + t.offset + (uint64_t) e * p.stride_src;
            g.pread_all(raw.data(), raw.size(), src_off);
            drop_cache(g.fd, src_off, raw.size());
            W.resize((size_t) (p.n_in * p.n_out));
            dequant_mxfp4(raw.data(), W.data(), p.n_in * p.n_out);
            blob.resize((size_t) p.stride_out);
            const uint64_t seed = splitmix64(op.seed ^ (uint64_t) (p.src + 1) * 0x100000001B3ull) ^ (uint64_t) e;
            const mat_stats ms = qz.quantize(W.data(), p.n_in, p.n_out, seed, blob.data());
            const uint64_t  dst = data0 + p.offset + (uint64_t) e * p.stride_out;
            of.pwrite_all(blob.data(), blob.size(), dst);
            const bool up = t.name.find("ffn_up_exps") != std::string::npos;
            sum_rel[up ? 0 : 1] += ms.rel();
            n_rel[up ? 0 : 1] += 1;
            rel[k] = ms.rel();
        }
        if ((e + 1) % 4 == 0 || e + 1 == stop) {
            save_progress(1, (int) (e + 1));
            drop_cache(of.fd, 0, total);
        }
        if (!op.quiet) {
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            const double per = el / (double) (e + 1 - done_experts);
            logf("expert %" PRId64 "/%" PRId64 ": rel err %.4f %.4f  %.1f s/expert, ETA %.0f min", e + 1, n_expert,
                 rel[0], rel[1], per, per * (double) (stop - e - 1) / 60.0);
        }
    }
    sm.rel_up = n_rel[0] ? sum_rel[0] / n_rel[0] : 0;
    sm.rel_down = n_rel[1] ? sum_rel[1] / n_rel[1] : 0;
    if (stop == n_expert) {
        if (::fsync(of.fd) != 0) { fail("fsync failed"); }
        if (std::rename(partial.c_str(), op.out.c_str()) != 0) { fail("cannot rename to %s", op.out.c_str()); }
        std::remove(prog.c_str());
    }
    return sm;
}

// ------------------------------------------------------------------ self-test
// (a) Gaussian tiles at each K: chains, tail-biting, the engine's state reading of the packed words, the error;
// (b) a tiny MXFP4 drafter-like GGUF through convert(): layout, copied bytes, decoded experts.
int selftest(const std::string & dir) {
    int fails = 0;
    auto check = [&](bool ok, const char * what, double v) {
        std::printf("  %-58s %s (%.5g)\n", what, ok ? "ok" : "FAIL", v);
        if (!ok) { ++fails; }
    };
    const double want[9] = {0, 0.30, 0.075, 0, 0.0075, 0, 0, 0, 0.0004};
    for (int K : {1, 2, 4}) {
        encoder E(K);
        uint64_t rs = 12345 + (uint64_t) K;
        double   qq = 0, tt = 0, qt = 0;
        bool     chain_ok = true, words_ok = true;
        for (int it = 0; it < 24; ++it) {
            float t[256];
            for (int i = 0; i < 256; i += 2) {   // Box-Muller
                rs = splitmix64(rs);
                const double u1 = ((rs >> 11) + 1.0) / 9007199254740993.0;
                rs = splitmix64(rs);
                const double u2 = (rs >> 11) / 9007199254740992.0;
                t[i] = (float) (std::sqrt(-2 * std::log(u1)) * std::cos(6.283185307179586 * u2));
                t[i + 1] = (float) (std::sqrt(-2 * std::log(u1)) * std::sin(6.283185307179586 * u2));
            }
            uint16_t st[256];
            E.encode(t, st, 24);
            const uint32_t mask = (1u << (16 - K)) - 1u;
            for (int p = 1; p < 256; ++p) {
                if ((((uint32_t) st[p - 1] << K) & 0xFFFFu) != (st[p] & ~((1u << K) - 1u))) { chain_ok = false; }
            }
            if ((st[255] & mask) != (uint32_t) (st[0] >> K)) { chain_ok = false; }
            uint32_t w[64];
            pack_tile(st, K, w);
            for (int p = 0; p < 256; ++p) {
                if (nc_exl3_state(w, K, p) != st[p]) { words_ok = false; }
                const float q = nc_exl3_value(st[p]);
                qq += (double) q * q;
                qt += (double) q * t[p];
                tt += (double) t[p] * t[p];
            }
        }
        const double al = qt / qq, mse = (tt - 2 * al * qt + al * al * qq) / tt;
        char what[128];
        std::snprintf(what, sizeof(what), "K=%d: state chain and tail-biting", K);
        check(chain_ok, what, 0);
        std::snprintf(what, sizeof(what), "K=%d: nc_exl3_state reads the packed words back", K);
        check(words_ok, what, 0);
        std::snprintf(what, sizeof(what), "K=%d: relative squared error of Gaussian tiles < %.4g", K, want[K]);
        check(mse < want[K], what, mse);
    }
    // the MXFP4 reader against hand values
    {
        uint8_t blk[17] = {130};
        for (int j = 0; j < 16; ++j) { blk[1 + j] = (uint8_t) (j | ((15 - j) << 4)); }
        float v[32];
        dequant_mxfp4(blk, v, 32);
        static const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        bool ok = true;
        for (int j = 0; j < 16; ++j) {
            ok = ok && v[j] == kv[j] * 4.0f && v[j + 16] == kv[15 - j] * 4.0f;
        }
        check(ok, "MXFP4 block: E8M0 2^(e-128) times the doubled E2M1 table", 0);
    }
    // a tiny drafter-like file
    {
        const int64_t L = 128, F = 256, NE = 3;
        std::vector<uint8_t> f;
        std::vector<uint8_t> kv;
        put_str(kv, "general.architecture");
        put_u32(kv, 8);
        put_str(kv, "nemochonk");
        put_str(kv, "nemochonk.expert_count");
        put_u32(kv, 4);
        put_u32(kv, (uint32_t) NE);
        struct tdef {
            std::string name;
            std::vector<int64_t> ne;
            uint32_t type;
            std::vector<uint8_t> data;
        };
        std::vector<tdef> ts;
        uint64_t          rs = 99;
        auto              rnd8 = [&]() { rs = splitmix64(rs); return (uint8_t) rs; };
        {
            tdef a{"blk.1.ffn_norm.weight", {L}, 0, {}};
            for (int64_t i = 0; i < L; ++i) {
                const float x = 1.0f + 0.01f * (float) i;
                put(a.data, &x, 4);
            }
            ts.push_back(a);
        }
        auto mx = [&](const std::string & n, int64_t n_in, int64_t n_out) {
            tdef t{n, {n_in, n_out, NE}, 39, {}};
            for (int64_t b = 0; b < n_in / 32 * n_out * NE; ++b) {
                t.data.push_back((uint8_t) (118 + (rnd8() % 5)));
                for (int j = 0; j < 16; ++j) { t.data.push_back(rnd8()); }
            }
            ts.push_back(t);
        };
        mx("blk.1.ffn_up_exps.weight", L, F);
        {
            tdef b{"blk.1.token_embd_like.weight", {L, 3}, 0, {}};
            for (int i = 0; i < 3 * L; ++i) {
                const float x = (float) i * 0.5f;
                put(b.data, &x, 4);
            }
            ts.push_back(b);
        }
        mx("blk.1.ffn_down_exps.weight", F, L);
        put(f, "GGUF", 4);
        put_u32(f, 3);
        put_u64(f, ts.size());
        put_u64(f, 2);
        put(f, kv.data(), kv.size());
        uint64_t off = 0;
        std::vector<uint64_t> offs;
        for (auto & t : ts) {
            put_str(f, t.name);
            put_u32(f, (uint32_t) t.ne.size());
            for (int64_t x : t.ne) { put_u64(f, (uint64_t) x); }
            put_u32(f, t.type);
            put_u64(f, off);
            offs.push_back(off);
            off += (t.data.size() + 31) / 32 * 32;
        }
        while (f.size() % 32) { f.push_back(0); }
        const uint64_t d0 = f.size();
        f.resize((size_t) (d0 + off), 0);
        for (size_t i = 0; i < ts.size(); ++i) {
            std::memcpy(f.data() + d0 + offs[i], ts[i].data.data(), ts[i].data.size());
        }
        const std::string src = dir + "/mtp-selftest-MXFP4.gguf", out = dir + "/mtp-selftest-EXL3.gguf";
        {
            std::FILE * fp = std::fopen(src.c_str(), "wb");
            if (!fp) { fail("cannot write %s", src.c_str()); }
            std::fwrite(f.data(), 1, f.size(), fp);
            std::fclose(fp);
        }
        std::remove(out.c_str());
        for (int K : {2, 4}) {
            options op;
            op.src = src;
            op.out = out;
            op.bits = K;
            op.threads = 3;
            op.quiet = true;
            // first stop after one expert, then resume: the result must be the same as one run
            op.max_experts = 1;
            convert(op);
            op.max_experts = -1;
            const summary sm = convert(op);
            if (K == 2) {   // one run, another thread count: the same bytes
                options op2 = op;
                op2.out = out + ".one";
                op2.threads = 2;
                convert(op2);
                std::FILE * a = std::fopen(out.c_str(), "rb");
                std::FILE * b = std::fopen(op2.out.c_str(), "rb");
                bool        eq = a && b;
                for (int ca = 0, cb = 0; eq;) {
                    ca = std::fgetc(a);
                    cb = std::fgetc(b);
                    eq = ca == cb;
                    if (ca == EOF) { break; }
                }
                if (a) { std::fclose(a); }
                if (b) { std::fclose(b); }
                std::remove(op2.out.c_str());
                check(eq, "K=2: stopped + resumed (3 threads) = one run (2 threads), byte for byte", 0);
            }
            gguf_src      o;
            open_src(out, o);
            char what[160];
            bool ok = o.t.size() == ts.size() && o.n_kv == 3;
            for (size_t i = 0; ok && i < ts.size(); ++i) {
                ok = o.t[i].name == ts[i].name && o.t[i].n_dims == ts[i].ne.size();
                for (size_t d = 0; ok && d < ts[i].ne.size(); ++d) { ok = o.t[i].ne[d] == ts[i].ne[d]; }
            }
            std::snprintf(what, sizeof(what), "K=%d: output tensors, names, shapes, one more key", K);
            check(ok, what, 0);
            bool same = true;
            for (size_t i : {(size_t) 0, (size_t) 2}) {
                std::vector<uint8_t> b(ts[i].data.size());
                o.pread_all(b.data(), b.size(), o.data_start + o.t[i].offset);
                same = same && o.t[i].type == ts[i].type && b == ts[i].data;
            }
            std::snprintf(what, sizeof(what), "K=%d: the other tensors copied byte for byte", K);
            check(same, what, 0);
            double worst = 0;
            bool   types = true;
            for (size_t i : {(size_t) 1, (size_t) 3}) {
                const int64_t  n_in = ts[i].ne[0], n_out = ts[i].ne[1];
                const uint32_t ty = nc_exl3_type(2 * K, n_in, n_out);
                const uint64_t st = nc_exl3_row_bytes(ty, n_in) * (uint64_t) n_out;
                types = types && o.t[i].type == ty && nc_exl3_dims_ok(ty, n_in, n_out) &&
                        o.t[i].size >= st * (uint64_t) NE;
                for (int64_t e = 0; e < NE; ++e) {
                    std::vector<uint8_t> b((size_t) st);
                    o.pread_all(b.data(), st, o.data_start + o.t[i].offset + (uint64_t) e * st);
                    std::vector<float> W((size_t) (n_in * n_out)), x((size_t) n_in), y((size_t) n_out);
                    const uint64_t     ss = (uint64_t) (n_in / 32 * 17) * (uint64_t) n_out;
                    dequant_mxfp4(ts[i].data.data() + e * ss, W.data(), n_in * n_out);
                    // y = W x through the engine's reference product, against the float product
                    for (int64_t j = 0; j < n_in; ++j) { x[(size_t) j] = std::sin(0.37f * (float) j + (float) e); }
                    nc::exl3_matmul_ref(b.data(), ty, n_in, n_out, x.data(), n_in, 1, y.data(), n_out);
                    double e2 = 0, r2 = 0;
                    for (int64_t oo = 0; oo < n_out; ++oo) {
                        double ref = 0;
                        for (int64_t j = 0; j < n_in; ++j) { ref += (double) W[(size_t) (oo * n_in + j)] * x[(size_t) j]; }
                        e2 += (y[(size_t) oo] - ref) * (y[(size_t) oo] - ref);
                        r2 += ref * ref;
                    }
                    worst = std::max(worst, e2 / r2);
                }
            }
            std::snprintf(what, sizeof(what), "K=%d: expert types (k2 %d), sizes", K, 2 * K);
            check(types, what, 0);
            std::snprintf(what, sizeof(what), "K=%d: y = W x of every expert, relative squared error < %.4g", K,
                          2 * want[K]);
            check(worst < 2 * want[K], what, worst);
            std::snprintf(what, sizeof(what), "K=%d: matrix errors (up %.4f, down %.4f) < %.4g", K, sm.rel_up,
                          sm.rel_down, 1.5 * want[K]);
            check(sm.rel_up < 1.5 * want[K] && sm.rel_down < 1.5 * want[K], what, std::max(sm.rel_up, sm.rel_down));
            std::remove(out.c_str());
        }
        std::remove(src.c_str());
    }
    std::printf("mtp_exl3 selftest: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}

}  // namespace mtpq

#ifndef MTP_EXL3_NO_MAIN
int main(int argc, char ** argv) {
    using namespace mtpq;
    options     op;
    std::string selftest_dir;
    auto        need = [&](int & i) -> const char * {
        if (i + 1 >= argc) { fail("%s needs a value", argv[i]); }
        return argv[++i];
    };
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--src") { op.src = need(i); }
            else if (a == "--out") { op.out = need(i); }
            else if (a == "--bits") { op.bits = std::atoi(need(i)); }
            else if (a == "--threads") { op.threads = std::atoi(need(i)); }
            else if (a == "--pre") { op.pre = std::atoi(need(i)); }
            else if (a == "--experts") { op.max_experts = std::atoi(need(i)); }
            else if (a == "--seed") { op.seed = std::strtoull(need(i), nullptr, 0); }
            else if (a == "--drop-embd-head") { op.drop_embd_head = true; }
            else if (a == "--selftest") { selftest_dir = need(i); }
            else { fail("unknown argument %s (see the head of tools/nemochonk/mtp_exl3.cpp)", a.c_str()); }
        }
        if (!selftest_dir.empty()) { return selftest(selftest_dir); }
        if (op.src.empty() || op.out.empty()) {
            std::fprintf(stderr, "usage: mtp_exl3 --src MTP.gguf --out OUT.gguf [--bits 2] [--threads N] "
                                 "[--drop-embd-head] [--experts N] [--pre 24] [--seed S] | --selftest DIR\n");
            return 2;
        }
        const auto    t0 = std::chrono::steady_clock::now();
        const summary sm = convert(op);
        const double  el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double  MiB = 1024.0 * 1024.0;
        std::printf("mtp_exl3: %s -> %s%s\n", op.src.c_str(), op.out.c_str(),
                    (op.max_experts >= 0 && op.max_experts < sm.n_expert) ? ".partial (stopped early: --experts)" : "");
        std::printf("  file            %.1f MiB -> %.1f MiB\n", sm.in_bytes / MiB, sm.out_bytes / MiB);
        std::printf("  routed experts  %" PRId64 " x %.2f MiB = %.1f MiB  ->  %" PRId64 " x %.2f MiB = %.1f MiB (EXL3 K=%d)\n",
                    sm.n_expert, sm.per_expert_src / MiB, sm.src_exp_bytes / MiB, sm.n_expert, sm.per_expert_out / MiB,
                    sm.out_exp_bytes / MiB, op.bits);
        std::printf("  rel sq error    up %.4f  down %.4f (decoded with nc_exl3.cpp, against the MXFP4 weights)\n",
                    sm.rel_up, sm.rel_down);
        std::printf("  time            %.0f s\n", el);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "mtp_exl3: %s\n", e.what());
        return 1;
    }
}
#endif
