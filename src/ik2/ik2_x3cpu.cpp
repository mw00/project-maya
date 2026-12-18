// x3cpu.cpp - see x3cpu.h.  Build: g++ -O3 -march=native (needs AVX2, FMA, F16C).
//
// The decode (K = 3).  A tile's 768-bit stream, MSB-first in its 24 uint32 words; step p's 16-bit state is the window
// ending at bit 3 (p + 1) (mod 768).  Steps come in groups g of 8 (p = 8 g + j): the windows of steps j = 0..3 lie in
// the big-endian 32 bits at stream byte 3 g - 2 (A_g; state_j = A_g >> (13 - 3 j)), those of j = 4..7 in the 32 bits at
// byte 3 g - 1 (B_g; state_j = B_g >> (21 - 3 j)).  Eight groups (a batch b = g / 8) at once: A and B for the 8 groups
// are two PSHUFBs of one 2 x 16-byte load (the word byte swap folded in).  Step p sits at tile row
// (p/8 % 4) 2 + (p & 1) + 8 (p/2 & 1) and column p/32 + 8 (p/4 & 1): for a batch b, dword lane l (group 8 b + l) and
// step j, row = (l & 3) 2 + {0, 1, 8, 9}[j & 3] and column = 2 b + (l >> 2) + 8 (j >> 2) - so the inputs are 4 fixed
// lane arrangements of the tile row's 16 x values (precomputed once per row slice), and the sums go to 8 accumulator
// vectors per tile column (reduced 4 lanes -> 1 column at the end).
// The codebook: x = s 0x83DCD12D (mod 2^32) through 16-bit multiplies (16 states a vector), bytesum by PMADDUBSW,
// value = fp16((1024 + bs) h(0x1eee) + h(0xc931)): the F32 FMA bs m + (1024 m + b) is exact (the result is an
// integer < 2^22 times 2^-18), so rounding it once to FP16 (VCVTPS2PH) gives the GPU's half FMA bit for bit.
#include "ik2_x3cpu.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace {

// ------------------------------------------------------------------ thread pool (persistent, spin then futex wait)
struct Pool {
    std::vector<std::thread> th;
    std::atomic<uint32_t> gen{0};
    std::atomic<int> pending{0};
    std::atomic<bool> quit{false};
    void (*fn)(void*, int) = nullptr;
    void* arg = nullptr;
    int active = 0;   // participants of the current region (worker ids 1..active-1 run it)

    void worker(int id) {
        uint32_t seen = 0;
        for (;;) {
            uint32_t g;
            int spins = 0;
            while ((g = gen.load(std::memory_order_acquire)) == seen) {
                if (quit.load(std::memory_order_relaxed)) return;
                if (++spins < 20000) {
                    _mm_pause();
                } else {
                    gen.wait(seen, std::memory_order_acquire);
                }
            }
            seen = g;
            if (quit.load(std::memory_order_relaxed)) return;
            if (id < active) {
                fn(arg, id);
                pending.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    void ensure(int n) {
        while ((int) th.size() + 1 < n) {
            const int id = (int) th.size() + 1;
            th.emplace_back([this, id] { worker(id); });
        }
    }
    void run(int n, void (*f)(void*, int), void* a) {
        n = std::max(1, n);
        ensure(n);
        if (n == 1) {
            f(a, 0);
            return;
        }
        fn = f;
        arg = a;
        active = n;
        pending.store(n - 1, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_acq_rel);
        gen.notify_all();
        f(a, 0);
        while (pending.load(std::memory_order_acquire) != 0) _mm_pause();
    }
    ~Pool() {
        quit = true;
        gen.fetch_add(1);
        gen.notify_all();
        for (auto& t : th) t.join();
    }
};
Pool& pool() {
    static Pool p;
    return p;
}

// ------------------------------------------------------------------ Hadamard (orthonormal 128-point, in place)
inline void fwht128(float* v, float scale) {
    __m256 r[16];
    for (int i = 0; i < 16; ++i) r[i] = _mm256_loadu_ps(v + 8 * i);
    const __m256 s1 = _mm256_setr_ps(1, -1, 1, -1, 1, -1, 1, -1);
    const __m256 s2 = _mm256_setr_ps(1, 1, -1, -1, 1, 1, -1, -1);
    const __m256 s4 = _mm256_setr_ps(1, 1, 1, 1, -1, -1, -1, -1);
    for (int i = 0; i < 16; ++i) {
        __m256 x = r[i];
        x = _mm256_fmadd_ps(x, s1, _mm256_permute_ps(x, 0xB1));
        x = _mm256_fmadd_ps(x, s2, _mm256_permute_ps(x, 0x4E));
        x = _mm256_fmadd_ps(x, s4, _mm256_permute2f128_ps(x, x, 1));
        r[i] = x;
    }
    for (int h = 1; h < 16; h <<= 1)
        for (int i = 0; i < 16; ++i)
            if (!(i & h)) {
                const __m256 a = r[i], b = r[i + h];
                r[i] = _mm256_add_ps(a, b);
                r[i + h] = _mm256_sub_ps(a, b);
            }
    const __m256 sc = _mm256_set1_ps(scale);
    for (int i = 0; i < 16; ++i) _mm256_storeu_ps(v + 8 * i, _mm256_mul_ps(r[i], sc));
}
const float kInvSqrt128 = 0.08838834764831845f;

inline __m256 h2f8(const uint16_t* p) { return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) p)); }

// ------------------------------------------------------------------ one matrix's prepared input
// xr = H(x suh) (scale), arranged per 16-row slice as 4 x 8 floats: X_r[l] = xr[16 kt + (l & 3) 2 + {0,1,8,9}[r]]
void prep_input(const float* x, const uint16_t* suh, int k, float scale, float* tmp, float* xarr) {
    for (int i = 0; i < k; i += 8)
        _mm256_storeu_ps(tmp + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), h2f8(suh + i)));
    for (int i = 0; i < k; i += 128) fwht128(tmp + i, kInvSqrt128 * scale);
    // even / odd rows of each 8-row half: [x0 x2 x4 x6 x0 x2 x4 x6], [x1 x3 ...], [x8 x10 ...], [x9 ...]
    const __m256i ev = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6), od = _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7);
    for (int kt = 0; kt < k / 16; ++kt) {
        const __m256 lo = _mm256_loadu_ps(tmp + 16 * kt), hi = _mm256_loadu_ps(tmp + 16 * kt + 8);
        float* o = xarr + 32 * kt;
        _mm256_store_ps(o + 0, _mm256_permutevar8x32_ps(lo, ev));
        _mm256_store_ps(o + 8, _mm256_permutevar8x32_ps(lo, od));
        _mm256_store_ps(o + 16, _mm256_permutevar8x32_ps(hi, ev));
        _mm256_store_ps(o + 24, _mm256_permutevar8x32_ps(hi, od));
    }
}
// y = H(z) svh (y may be z)
void finish_output(const float* z, const uint16_t* svh, int n, float* y) {
    if (y != z) std::memcpy(y, z, sizeof(float) * n);
    for (int i = 0; i < n; i += 128) fwht128(y + i, kInvSqrt128);
    for (int i = 0; i < n; i += 8) _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), h2f8(svh + i)));
}

// ------------------------------------------------------------------ the decode GEMV kernel
// two packed 16-bit state vectors' values: s holds (even step | odd step << 16) per dword lane
// The codebook value from bs (16-bit lanes: even step | odd step << 16), all without port-0/1-heavy conversions:
//   float bits 0x4B000000 | bs = 2^23 + bs (exact); fma(2^23 + bs, m, b - 2^23 m) = bs m + (1024 m + b) exactly
//   (b - 2^23 m = -56771.453125 and the result are both exact in F32); then round to FP16 precision on the F32 bits
//   (ties to even, as VCVTPS2PH - rcheck.cpp checks all 65536 states bit-exact; values below FP16's normal range
//   are multiples of 2^-18 with <= 4 significant bits, unchanged).
#ifndef X3_RMODE
#define X3_RMODE 1
#endif
inline __m256 x3_round16(__m256 f) {
#if X3_RMODE == 0   // integer, ties to even
    const __m256i u = _mm256_castps_si256(f);
    const __m256i odd = _mm256_and_si256(_mm256_srli_epi32(u, 13), _mm256_set1_epi32(1));
    const __m256i r = _mm256_add_epi32(_mm256_add_epi32(u, _mm256_set1_epi32(0xFFF)), odd);
    return _mm256_castsi256_ps(_mm256_and_si256(r, _mm256_set1_epi32((int) 0xFFFFE000u)));
#elif X3_RMODE == 1   // f + K - K, K = 1.5 2^(e + 13): the F32 add rounds at f's FP16 ulp (ties to even)
    const __m256 K = _mm256_castsi256_ps(_mm256_add_epi32(
        _mm256_and_si256(_mm256_castps_si256(f), _mm256_set1_epi32(0x7F800000)), _mm256_set1_epi32((13 << 23) + 0x400000)));
    return _mm256_sub_ps(_mm256_add_ps(f, K), K);
#elif X3_RMODE == 3   // (timing experiment only: no rounding - wrong values)
    return f;
#else
    return _mm256_cvtph_ps(_mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT));
#endif
}
inline void x3_bs_vals(__m256i bs, __m256& ve, __m256& vo) {
    const __m256i magic = _mm256_set1_epi32(0x4B000000);
    const __m256 cM = _mm256_set1_ps(1774.f / 262144.f);             // fp16 0x1eee, exact
    const __m256 cB = _mm256_set1_ps(-56771.453125f);                // 1024 h(0x1eee) + h(0xc931) - 2^23 h(0x1eee)
    const __m256 fe = _mm256_castsi256_ps(_mm256_blend_epi16(bs, magic, 0xAA));
    const __m256 fo = _mm256_castsi256_ps(_mm256_or_si256(_mm256_srli_epi32(bs, 16), magic));
    ve = x3_round16(_mm256_fmadd_ps(fe, cM, cB));
    vo = x3_round16(_mm256_fmadd_ps(fo, cM, cB));
}
// states (even | odd << 16 per dword) -> bs = bytesum(s 0x83DCD12D mod 2^32) per 16-bit lane: the product's low half
// s 0xD12D, its high half hi16(s 0xD12D) + lo16(s 0x83DC)
inline __m256i x3_bytesum(__m256i s) {
    const __m256i cLo = _mm256_set1_epi16((short) 0xD12D), cHi = _mm256_set1_epi16((short) 0x83DC);
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i lo16 = _mm256_mullo_epi16(s, cLo);
    const __m256i hi16 = _mm256_add_epi16(_mm256_mulhi_epu16(s, cLo), _mm256_mullo_epi16(s, cHi));
    return _mm256_add_epi16(_mm256_maddubs_epi16(lo16, ones8), _mm256_maddubs_epi16(hi16, ones8));
}
#define X3_DECODE_PAIR(s, ve, vo) x3_bs_vals(x3_bytesum(s), ve, vo)

constexpr int kMaxCols = 16;   // tile columns a chunk at most
#ifndef X3_TWOSTAGE
#define X3_TWOSTAGE 1
#endif

// z[16 nt + c] for nt in [nt0, nt1): the trellis tr ([KT][NT][96 bytes]), the prepared input xarr
void gemv_cols(const uint8_t* tr, int KT, int NT, const float* xarr, int nt0, int nt1, float* z) {
    alignas(32) float acc[kMaxCols][8][8];
    const int nc = nt1 - nt0;
    std::memset(acc, 0, sizeof(float) * 64 * nc);

    // byte selection: the A / B dwords of a 16-byte lane whose first byte is stream word w's first byte;
    // stream byte r (relative) is memory byte 4 (r >> 2) + 3 - (r & 3); A_d = stream bytes 2 + 3 d .. +3 (BE),
    // B_d = 3 + 3 d .. +3.
    alignas(32) int8_t ca[32], cb[32];
    for (int lane = 0; lane < 2; ++lane)
        for (int d = 0; d < 4; ++d)
            for (int i = 0; i < 4; ++i) {   // i: big-endian byte index (0 most significant) -> LE position 3 - i
                const int ra = 2 + 3 * d + i, rb = 3 + 3 * d + i;
                ca[16 * lane + 4 * d + 3 - i] = (int8_t) (4 * (ra >> 2) + 3 - (ra & 3));
                cb[16 * lane + 4 * d + 3 - i] = (int8_t) (4 * (rb >> 2) + 3 - (rb & 3));
            }
    const __m256i CA = _mm256_load_si256((const __m256i*) ca), CB = _mm256_load_si256((const __m256i*) cb);
    const size_t row = (size_t) NT * 96;
#if X3_TWOSTAGE
    alignas(32) __m256i bsb[kMaxCols * 16];
#endif
    constexpr int PF = 4;   // rows ahead to prefetch

    for (int kt = 0; kt < KT; ++kt) {
        const float* xa = xarr + 32 * kt;
        const __m256 X0 = _mm256_load_ps(xa), X1 = _mm256_load_ps(xa + 8), X8 = _mm256_load_ps(xa + 16),
                     X9 = _mm256_load_ps(xa + 24);
        const uint8_t* rp = tr + (size_t) kt * row + (size_t) nt0 * 96;
        if (kt + PF < KT) {
            const uint8_t* pp = rp + PF * row;
            for (int off = 0; off < nc * 96; off += 64) _mm_prefetch((const char*) pp + off, _MM_HINT_T0);
        }
#if X3_TWOSTAGE
        // stage 1 (integer): the row's tiles -> bytesums (16-bit, 16 vectors a tile); stage 2 (float): values and
        // FMAs.  Two short dependency chains instead of one long one: the out-of-order window overlaps them.
        for (int c = 0; c < nc; ++c) {
            const uint8_t* t = rp + 96 * c;
            __m256i* o = bsb + 16 * c;
#pragma GCC unroll 4
            for (int b = 0; b < 4; ++b) {
                __m128i l0;
                if (b == 0)
                    l0 = _mm_alignr_epi8(_mm_loadu_si128((const __m128i*) t), _mm_loadu_si128((const __m128i*) (t + 80)), 12);
                else
                    l0 = _mm_loadu_si128((const __m128i*) (t + 24 * b - 4));
                const __m256i src = _mm256_inserti128_si256(_mm256_castsi128_si256(l0),
                                                            _mm_loadu_si128((const __m128i*) (t + 24 * b + 8)), 1);
                const __m256i A = _mm256_shuffle_epi8(src, CA), B = _mm256_shuffle_epi8(src, CB);
                o[4 * b + 0] = x3_bytesum(_mm256_blend_epi16(_mm256_srli_epi32(A, 13), _mm256_slli_epi32(A, 6), 0xAA));
                o[4 * b + 1] = x3_bytesum(_mm256_blend_epi16(_mm256_srli_epi32(B, 9), _mm256_slli_epi32(B, 10), 0xAA));
                o[4 * b + 2] = x3_bytesum(_mm256_blend_epi16(_mm256_srli_epi32(A, 7), _mm256_slli_epi32(A, 12), 0xAA));
                o[4 * b + 3] = x3_bytesum(_mm256_blend_epi16(_mm256_srli_epi32(B, 3), _mm256_slli_epi32(B, 16), 0xAA));
            }
        }
        for (int c = 0; c < nc; ++c) {
            const __m256i* bp = bsb + 16 * c;
            float(*a)[8] = acc[c];
#pragma GCC unroll 4
            for (int b = 0; b < 4; ++b) {
                __m256 lo = _mm256_load_ps(a[2 * b]), hi = _mm256_load_ps(a[2 * b + 1]);
                __m256 v0, v1;
                x3_bs_vals(bp[4 * b + 0], v0, v1);
                lo = _mm256_fmadd_ps(v0, X0, lo);
                lo = _mm256_fmadd_ps(v1, X1, lo);
                x3_bs_vals(bp[4 * b + 1], v0, v1);
                hi = _mm256_fmadd_ps(v0, X0, hi);
                hi = _mm256_fmadd_ps(v1, X1, hi);
                x3_bs_vals(bp[4 * b + 2], v0, v1);
                lo = _mm256_fmadd_ps(v0, X8, lo);
                lo = _mm256_fmadd_ps(v1, X9, lo);
                x3_bs_vals(bp[4 * b + 3], v0, v1);
                hi = _mm256_fmadd_ps(v0, X8, hi);
                hi = _mm256_fmadd_ps(v1, X9, hi);
                _mm256_store_ps(a[2 * b], lo);
                _mm256_store_ps(a[2 * b + 1], hi);
            }
        }
#else
        for (int c = 0; c < nc; ++c) {
            const uint8_t* t = rp + 96 * c;
            float(*a)[8] = acc[c];
#pragma GCC unroll 4
            for (int b = 0; b < 4; ++b) {
                __m128i l0;
                if (b == 0)
                    l0 = _mm_alignr_epi8(_mm_loadu_si128((const __m128i*) t), _mm_loadu_si128((const __m128i*) (t + 80)), 12);
                else
                    l0 = _mm_loadu_si128((const __m128i*) (t + 24 * b - 4));
                const __m256i src = _mm256_inserti128_si256(_mm256_castsi128_si256(l0),
                                                            _mm_loadu_si128((const __m128i*) (t + 24 * b + 8)), 1);
                const __m256i A = _mm256_shuffle_epi8(src, CA), B = _mm256_shuffle_epi8(src, CB);
                __m256 lo = _mm256_load_ps(a[2 * b]), hi = _mm256_load_ps(a[2 * b + 1]);
                __m256 v0, v1;
                X3_DECODE_PAIR(_mm256_blend_epi16(_mm256_srli_epi32(A, 13), _mm256_slli_epi32(A, 6), 0xAA), v0, v1);
                lo = _mm256_fmadd_ps(v0, X0, lo);
                lo = _mm256_fmadd_ps(v1, X1, lo);
                X3_DECODE_PAIR(_mm256_blend_epi16(_mm256_srli_epi32(B, 9), _mm256_slli_epi32(B, 10), 0xAA), v0, v1);
                hi = _mm256_fmadd_ps(v0, X0, hi);
                hi = _mm256_fmadd_ps(v1, X1, hi);
                X3_DECODE_PAIR(_mm256_blend_epi16(_mm256_srli_epi32(A, 7), _mm256_slli_epi32(A, 12), 0xAA), v0, v1);
                lo = _mm256_fmadd_ps(v0, X8, lo);
                lo = _mm256_fmadd_ps(v1, X9, lo);
                X3_DECODE_PAIR(_mm256_blend_epi16(_mm256_srli_epi32(B, 3), _mm256_slli_epi32(B, 16), 0xAA), v0, v1);
                hi = _mm256_fmadd_ps(v0, X8, hi);
                hi = _mm256_fmadd_ps(v1, X9, hi);
                _mm256_store_ps(a[2 * b], lo);
                _mm256_store_ps(a[2 * b + 1], hi);
            }
        }
#endif
    }
    // reduce: acc[c][2 b + jh] lanes 0..3 -> column 2 b + 8 jh, lanes 4..7 -> 2 b + 1 + 8 jh
    for (int c = 0; c < nc; ++c) {
        float* o = z + 16 * (nt0 + c);
        for (int b = 0; b < 4; ++b)
            for (int jh = 0; jh < 2; ++jh) {
                const float* v = acc[c][2 * b + jh];
                o[2 * b + 8 * jh] = (v[0] + v[1]) + (v[2] + v[3]);
                o[2 * b + 1 + 8 * jh] = (v[4] + v[5]) + (v[6] + v[7]);
            }
    }
}

// ------------------------------------------------------------------ parallel regions over tile-column chunks
struct Seg {
    const uint8_t* tr;
    int KT, NT;
    const float* xarr;
    float* z;
};
struct Chunk {
    int seg, nt0, nt1;
};
struct Region {
    std::vector<Seg> segs;
    std::vector<Chunk> chunks;
    std::atomic<int> next{0};
};
void region_fn(void* p, int) {
    Region& r = *(Region*) p;
    for (;;) {
        const int i = r.next.fetch_add(1, std::memory_order_relaxed);
        if (i >= (int) r.chunks.size()) return;
        const Chunk& c = r.chunks[i];
        const Seg& s = r.segs[c.seg];
        gemv_cols(s.tr, s.KT, s.NT, s.xarr, c.nt0, c.nt1, s.z);
    }
}
void run_region(Region& r, int n_threads) {
    int total = 0;
    for (auto& s : r.segs) total += s.NT;
    // chunks: about 3 per thread, 2..kMaxCols columns
    int ch = total / std::max(1, 3 * n_threads);
    ch = std::max(2, std::min(kMaxCols, ch));
    for (int i = 0; i < (int) r.segs.size(); ++i)
        for (int nt = 0; nt < r.segs[i].NT; nt += ch) r.chunks.push_back({i, nt, std::min(r.segs[i].NT, nt + ch)});
    r.next = 0;
    pool().run(std::min(n_threads, (int) r.chunks.size()), region_fn, &r);
}

// ------------------------------------------------------------------ vector math for the activation
inline __m256 exp256(__m256 x) {   // Cephes expf, |rel err| ~ 1e-7
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.f)), _mm256_set1_ps(88.f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.f)));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}
inline __m256 tanh256(__m256 x) {   // Cephes tanhf: polynomial below 0.625, else 1 - 2 / (e^2|x| + 1)
    const __m256 sgn = _mm256_set1_ps(-0.f);
    const __m256 ax = _mm256_andnot_ps(sgn, x);
    const __m256 z = _mm256_mul_ps(x, x);
    __m256 p = _mm256_set1_ps(-5.70498872745E-3f);
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(2.06390887954E-2f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-5.37397155531E-2f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.33314422036E-1f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-3.33332819422E-1f));
    const __m256 small = _mm256_fmadd_ps(_mm256_mul_ps(p, z), x, x);
    const __m256 e = exp256(_mm256_add_ps(ax, ax));
    const __m256 big = _mm256_sub_ps(_mm256_set1_ps(1.f), _mm256_div_ps(_mm256_set1_ps(2.f), _mm256_add_ps(e, _mm256_set1_ps(1.f))));
    const __m256 bigs = _mm256_or_ps(big, _mm256_and_ps(x, sgn));
    return _mm256_blendv_ps(bigs, small, _mm256_cmp_ps(ax, _mm256_set1_ps(0.625f), _CMP_LT_OQ));
}

struct Work {   // per-expert scratch (thread-local, reused)
    std::vector<float> tmp, xg, xu, xd, zg, zu, zd;
};
float* af(std::vector<float>& v, size_t n) {   // 32-byte aligned view of a vector
    if (v.size() < n + 8) v.resize(n + 8);
    return (float*) (((uintptr_t) v.data() + 31) & ~(uintptr_t) 31);
}

}  // namespace

void x3_set_threads(int n) { pool().ensure(std::max(1, n)); }

bool x3_matvec(const uint8_t* part, int k, int n, int k2, const float* x, float* y, int n_threads) {
    if (k2 != 6 || k % 128 || n % 128) return false;
    static thread_local Work w;
    const uint16_t* suh = (const uint16_t*) part;
    const uint16_t* svh = suh + k;
    const uint8_t* tr = part + 2 * (size_t) k + 2 * (size_t) n;
    float* tmp = af(w.tmp, k);
    float* xa = af(w.xg, 2 * (size_t) k);
    float* z = af(w.zg, n);
    prep_input(x, suh, k, 1.f, tmp, xa);
    Region r;
    r.segs.push_back({tr, k / 16, n / 16, xa, z});
    run_region(r, n_threads);
    finish_output(z, svh, n, y);
    return true;
}

bool x3_experts_forward(int ne, const uint8_t* const* parts, int C, int F, int k2, const float* const* x,
                        const float* sg, const float* su, float gcap, float ucap, float* const* y, int n_threads) {
    if (k2 != 6 || C % 128 || F % 128) return false;
    static thread_local std::vector<Work> ws;
    if ((int) ws.size() < ne) ws.resize(ne);
    std::vector<float*> xg(ne), xu(ne), xd(ne), zg(ne), zu(ne), zd(ne);
    Region r1;
    for (int e = 0; e < ne; ++e) {
        Work& w = ws[e];
        const uint8_t *gp = parts[3 * e], *up = parts[3 * e + 1];
        float* tmp = af(w.tmp, C);
        xg[e] = af(w.xg, 2 * (size_t) C);
        xu[e] = af(w.xu, 2 * (size_t) C);
        xd[e] = af(w.xd, 2 * (size_t) F);
        zg[e] = af(w.zg, F);
        zu[e] = af(w.zu, F);
        zd[e] = af(w.zd, C);
        prep_input(x[e], (const uint16_t*) gp, C, sg ? sg[e] : 1.f, tmp, xg[e]);
        prep_input(x[e], (const uint16_t*) up, C, su ? su[e] : 1.f, tmp, xu[e]);
        const size_t trofs = 2 * (size_t) C + 2 * (size_t) F;
        r1.segs.push_back({gp + trofs, C / 16, F / 16, xg[e], zg[e]});
        r1.segs.push_back({up + trofs, C / 16, F / 16, xu[e], zu[e]});
    }
    run_region(r1, n_threads);
    Region r2;
    for (int e = 0; e < ne; ++e) {
        Work& w = ws[e];
        const uint8_t *gp = parts[3 * e], *up = parts[3 * e + 1], *dp = parts[3 * e + 2];
        finish_output(zg[e], (const uint16_t*) gp + C, F, zg[e]);
        finish_output(zu[e], (const uint16_t*) up + C, F, zu[e]);
        const __m256 gc = _mm256_set1_ps(gcap), igc = _mm256_set1_ps(1.f / gcap);
        const __m256 uc = _mm256_set1_ps(ucap), iuc = _mm256_set1_ps(1.f / ucap), one = _mm256_set1_ps(1.f);
        float* h = af(w.tmp, C);
        for (int i = 0; i < F; i += 8) {
            const __m256 g = _mm256_load_ps(zg[e] + i), u = _mm256_load_ps(zu[e] + i);
            const __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, exp256(_mm256_sub_ps(_mm256_setzero_ps(), g))));
            __m256 hv = _mm256_mul_ps(_mm256_mul_ps(gc, tanh256(_mm256_mul_ps(g, igc))), sig);
            hv = _mm256_mul_ps(hv, _mm256_mul_ps(uc, tanh256(_mm256_mul_ps(u, iuc))));
            _mm256_store_ps(h + i, _mm256_cvtph_ps(_mm256_cvtps_ph(hv, _MM_FROUND_TO_NEAREST_INT)));
        }
        prep_input(h, (const uint16_t*) dp, F, 1.f, af(w.zd, C), xd[e]);
        r2.segs.push_back({dp + 2 * (size_t) F + 2 * (size_t) C, F / 16, C / 16, xd[e], zd[e]});
    }
    run_region(r2, n_threads);
    for (int e = 0; e < ne; ++e) finish_output(zd[e], (const uint16_t*) parts[3 * e + 2] + F, C, y[e]);
    return true;
}

bool x3_expert_forward(const uint8_t* gate_part, const uint8_t* up_part, const uint8_t* down_part, int C, int F,
                       int k2, const float* x, float sg, float su, float gcap, float ucap, float* y, int n_threads) {
    const uint8_t* parts[3] = {gate_part, up_part, down_part};
    return x3_experts_forward(1, parts, C, F, k2, &x, &sg, &su, gcap, ucap, &y, n_threads);
}
