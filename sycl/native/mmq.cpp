// sycl/native/mmq.cpp - the port's answer to include/maya/prefill/moe_mmq.hpp and moe_mmq_strata.hpp: the batched prompt
// path's expert products, for the types the packs' experts have (IQ1_S, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q5_K).
//
// A CUDA or HIP build compiles llama.cpp's MMQ kernels (ggml-cuda's mmq.cuh, around the matrix instructions of those
// GPUs) into maya_mmq. None of that is translated here. This is a kernel of the port's, on the model of Strata's own
// Intel kernel for the same path (Strata/sycl/src/prefill/esimd_moe.dp.cpp): the weights stay in their blocks and every
// sub-block of 32 is decoded to integer values in registers; the activations are llama.cpp's q8_1 blocks as
// ggml-cuda's quantize_mmq_q8_1 rounds them; the 32-wide dot products are exact in int32; the scales are applied per
// sub-block and the sub-blocks are accumulated in ascending order of the columns.  An output value never depends on
// which other rows or experts are in its launch, which is what maya's whole tiles are for (moe_mmq.hpp,
// set_whole_tiles).
//
// The weights, as ggml-quants.c decodes them (a codebook's bytes are its values):
//   IQ1_S    dl * (g + delta):  g one of {-1, 0, 1}^8 from a table of 2048 entries, delta +0.125 or -0.125 a 32
//   IQ2_XXS  db * grid[j] * sign:  grid 8 bytes (8, 25 or 43), one sign bit a value
//   IQ2_S    db0 * grid[j] * sign for the first 16 of a 32, db1 * grid[j] * sign for its last 16: grid as IQ2_XXS's
//   IQ3_XXS  db * grid[j] * sign:  grid 4 bytes (4, 12, ... 62) a code, two codes an 8-vector
//   IQ3_S    db * grid[j] * sign:  grid 4 bytes a code as IQ3_XXS's, 512 codes (a code's ninth bit in the block's qh),
//            the odd magnitudes 1 to 15; a sign bit a weight; a scale a 32 of its own
//   IQ4_XS   dl * kvalues_iq4nl[nibble]:  the codebook's 16 values (-127 .. 113), a 4-bit code a weight; a code's place
//            (the first 16 of a 32 its low nibbles, the last 16 its high ones); ls 6 bits, dl = d * (ls - 32) a 32
//   Q5_K     d * sc * q - dmin * mn:  q 0..31 (a 4-bit code and the 5th bit in the block's qh), sc and mn 6 bits a 32
// With the activations of a 32 as x ~ dx * q and `sum` the sum of their floats (quantize below), a 32 of IQ1_S gives
//   sum_i x_i * (g_i + delta)  =  dx * (q . g) + delta * sum      the dot exact, as ggml's MMQ uses its summs
// one of IQ2_XXS or IQ3_XXS gives dx * (q . w), one of IQ2_S dx * (db0 * (q0 . w0) + db1 * (q1 . w1)) over its
// two 16s, one of IQ4_XS (dl * dx) * (q . w), and one of Q5_K (d * sc * dx) * (q . w) - dmin * mn * sum.
//
// Two kernels give the product, an output the same bits from either: MulMatQ, one work-item a weight row of one expert
// over 4 of the expert's rows a step (the reference, plain SIMD arithmetic: about 340 G products a second on the B60);
// and MulMatXmx on the matrix units (sub-groups of 16, tiles of 8 rows by 16 weight rows by 32), launched unless
// MAYA_SYCL_MMQ_SIMD=1 says otherwise or the device does not answer the layout probe.
//
// The fused gate/up product with the SwiGLU in its write-back (Context::run_glu) is not here: glu_supported answers no,
// and a caller takes the plain product followed by maya's own SwiGLU kernel.

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>

#include "ggml.h"

#include "maya/prefill/failure.hpp"
#include "maya/prefill/moe_mmq.hpp"
#include "maya/prefill/moe_mmq_strata.hpp"
#include "maya/sycl_queue.hpp"

#define GGML_COMMON_DECL_SYCL
#define GGML_COMMON_IMPL_SYCL
#include "ggml-common.h"

namespace maya_sycl_mmq {

using maya::gpuport::q_of;

constexpr int QK8_1_MMQ = 4 * QK8_1;
constexpr int SUBS = 8;

// ggml-cuda's block_q8_1_mmq, ds4 layout: (scale, sum) of each 32 as a pair of halves, then the 128 int8.
struct Q8Block {
    sycl::half ds[2 * 4];
    int8_t qs[QK8_1_MMQ];
};
static_assert(sizeof(Q8Block) == 144);
static_assert(sizeof(block_iq1_s) == 50 && sizeof(block_iq2_xxs) == 66);
static_assert(sizeof(block_iq3_xxs) == 98 && sizeof(block_iq2_s) == 82);
static_assert(sizeof(block_iq3_s) == 110);
static_assert(sizeof(block_iq4_xs) == 136 && sizeof(block_q5_K) == 176);

constexpr int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }

using I16x8 = sycl::vec<int16_t, 8>;
using I32x8 = sycl::vec<int32_t, 8>;

inline I16x8 as_int16(const void* p) {
    return (*reinterpret_cast<const sycl::vec<int8_t, 8>*>(p)).convert<int16_t>();
}

inline I32x8 widen(const I16x8& v) { return v.convert<int32_t>(); }

// ggml-common.h keeps the IQ1_S grid for SYCL as iq1s_grid_gpu: an entry is its 8 values as nibbles n = g + 1, the
// low nibble of each byte one of the first four and the high nibble one of the last four (ggml-sycl dequantize.hpp).
inline I16x8 grid_iq1s(uint32_t packed) {
    const int16_t n[8] = {(int16_t)(packed & 15),       (int16_t)((packed >> 8) & 15),  (int16_t)((packed >> 16) & 15),
                          (int16_t)((packed >> 24) & 15), (int16_t)((packed >> 4) & 15),  (int16_t)((packed >> 12) & 15),
                          (int16_t)((packed >> 20) & 15), (int16_t)((packed >> 28) & 15)};
    return I16x8(n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7]) - I16x8((int16_t)1);
}

inline int32_t sum8(const I32x8& v) {
    return ((((((v.s0() + v.s1()) + v.s2()) + v.s3()) + v.s4()) + v.s5()) + v.s6()) + v.s7();
}

// the dequantizer to FP16 by bits: a float as the half ToF16 stores, as its 16 bits
inline uint16_t half_bits(float f) {
    const sycl::half h = f;
    uint16_t b;
    std::memcpy(&b, &h, sizeof b);
    return b;
}

// three half values picked by two bits: the first when neither is set, the second by bit 0, the third by bit 1 (alone,
// as an IQ1_S nibble w + 1 = 2 has it, or with bit 0, as IQ2's 43 has both)
struct Pick3 {
    uint32_t h0, d1, d2;
};
inline uint32_t pick3(const Pick3& L, uint32_t b0, uint32_t b1) {
    return L.h0 ^ (L.d1 & (0u - b0)) ^ (L.d2 & (0u - b1));
}
// a sub-block's three magnitudes under one scale: db * 8, db * 25, db * 43 (the IQ2 grids' bytes)
inline Pick3 three(float db) {
    const uint32_t h8 = half_bits(db * 8.0f), h25 = half_bits(db * 25.0f);
    return {h8, h8 ^ h25, h25 ^ half_bits(db * 43.0f)};
}
// a group's eight values from its grid: a byte's low two bits pick its magnitude (8: 00, 25: 01, 43: 11) and its sign
// bit turns the half's; the first four values go to y[0] and the last four to y[1], both zeroed by the caller
inline void words16(const Pick3& L, uint64_t grid, uint32_t signs, uint64_t (&y)[2]) {
    for (int j = 0; j < 8; ++j) {
        const uint32_t v = (uint32_t)(grid >> (8 * j)) & 255u;
        const uint32_t h = pick3(L, v & 1u, (v >> 1) & 1u) ^ (((signs >> j) & 1u) << 15);
        y[j / 4] |= (uint64_t)h << (16 * (j & 3));
    }
}

// ggml-cuda's quantize_mmq_q8_1, one block of one row a work-item: per 32 the scale from the largest magnitude
// (d = 1 / (127 / amax), as ggml rounds it), the int8 rounded half away from zero, and the sum of the floats added as
// its eight threads add theirs (four apart, then two, then one).  A 32 of zeros has d = 0.  The columns past `cols`
// up to the 512 multiple are zeros.
struct Quantize {
    const float* x;
    const int32_t* ids;
    Q8Block* xq;
    int64_t cols, ld, rows, cblks;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t i = it.get_global_linear_id();
        if (i >= cblks * rows) return;  // the launch is rounded up to a work-group
        const int64_t cb = i / rows, r = i - cb * rows;
        const float* src = x + (int64_t)(ids ? ids[r] : r) * ld;
        Q8Block& b = xq[i];  // column block by column block: row r + 1 follows row r by one block
        for (int k = 0; k < 4; ++k) {
            float v[QK8_1], t[8] = {}, amax = 0.0f;
            for (int j = 0; j < QK8_1; ++j) {
                const int64_t col = cb * QK8_1_MMQ + k * QK8_1 + j;
                v[j] = col < cols ? src[col] : 0.0f;
                t[j / 4] += v[j];
                amax = sycl::fmax(amax, sycl::fabs(v[j]));
            }
            const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
            b.ds[2 * k] = sycl::half(amax == 0.0f ? 0.0f : 1.0f / d_inv);
            b.ds[2 * k + 1] = sycl::half(((t[0] + t[4]) + (t[2] + t[6])) + ((t[1] + t[5]) + (t[3] + t[7])));
            for (int j = 0; j < QK8_1; ++j) b.qs[k * QK8_1 + j] = (int8_t)(int)sycl::round(v[j] * d_inv);
        }
    }
};

// The decoded weights of one type: a sub-block is 32 weights as four 8-vectors of integers, under PARTS scales (1: the
// whole sub-block; 2: its first 16 and its last 16 weights) and, for IQ1_S, an offset.
//   sub(blk, d, s)                     the sub-block s of the weight block at blk, whose half d is passed as a float
//   scales(k, scale, offset)           the sub-block's scales, a part each, and its offset
//   term(k, p, dx, sum, dot)           what part p of a sub-block adds to an output: of the activation scale dx, the
//                                      sum of its floats and the part's int32 dot (quantize below); with the scales
//                                      and the offset in place of k, for the kernel that keeps only those
//   value(k, l, j)                     one weight as a float (the dequantizer to FP16)
// Both product kernels below add the parts' terms to an output in order, so an output has the same bits from either.
struct IQ1S {
    static constexpr int BYTES = sizeof(block_iq1_s);
    static constexpr int PARTS = 1;
    struct Sub {
        I16x8 w[4];
        float dl, delta;
    };
    static Sub sub(const uint8_t* blk, float d, int s) {
        const block_iq1_s* b = reinterpret_cast<const block_iq1_s*>(blk);
        const uint16_t h = b->qh[s];
        Sub r;
        r.dl = d * (2.0f * (float)((h >> 12) & 7) + 1.0f);
        r.delta = (h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 4; ++l) r.w[l] = grid_iq1s(iq1s_grid_gpu[b->qs[4 * s + l] | (((h >> (3 * l)) & 7) << 8)]);
        return r;
    }
    static void scales(const Sub& k, float* scale, float& offset) {
        scale[0] = k.dl;
        offset = k.delta;
    }
    static float term(int, const float* scale, float offset, float dx, float sum, int32_t dot) {
        return scale[0] * (dx * (float)dot + offset * sum);
    }
    static float term(const Sub& k, int p, float dx, float sum, int32_t dot) {
        float scale[PARTS], offset;
        scales(k, scale, offset);
        return term(p, scale, offset, dx, sum, dot);
    }
    static float value(const Sub& k, int l, int j) { return k.dl * ((float)k.w[l][j] + k.delta); }
    // ToF16Fast: the group l of the sub-block as two words of four half bits, each of value()'s three floats
    static void group16(const uint8_t* blk, float d, int s, int l, uint64_t (&y)[2]) {
        const block_iq1_s* b = reinterpret_cast<const block_iq1_s*>(blk);
        const uint16_t h = b->qh[s];
        const float dl = d * (2.0f * (float)((h >> 12) & 7) + 1.0f);
        const float delta = (h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
        const uint32_t hm = half_bits(dl * (-1.0f + delta)), h0 = half_bits(dl * (0.0f + delta)),
                       h1 = half_bits(dl * (1.0f + delta));
        const Pick3 L{hm, hm ^ h0, hm ^ h1};
        const uint32_t packed = iq1s_grid_gpu[b->qs[4 * s + l] | (((h >> (3 * l)) & 7) << 8)];
        for (int j = 0; j < 4; ++j) {  // a byte's low nibble: one of the first four values; its high nibble: one of the last four
            const uint32_t n0 = (packed >> (8 * j)) & 15u, n1 = (packed >> (8 * j + 4)) & 15u;
            y[0] |= (uint64_t)pick3(L, n0 & 1u, (n0 >> 1) & 1u) << (16 * j);
            y[1] |= (uint64_t)pick3(L, n1 & 1u, (n1 >> 1) & 1u) << (16 * j);
        }
    }
};

// IQ2_XXS and IQ3_XXS have one scale a sub-block, IQ2_S two (its first 16 and its last 16 weights): the 8-vectors of a
// part are dotted on their own.
template <int Parts>
struct Scaled {
    static constexpr int PARTS = Parts;
    struct Sub {
        I16x8 w[4];
        float db[Parts];
    };
    static void scales(const Sub& k, float* scale, float& offset) {
        for (int p = 0; p < Parts; ++p) scale[p] = k.db[p];
        offset = 0.0f;
    }
    static float term(int p, const float* scale, float, float dx, float, int32_t dot) {
        return (scale[p] * dx) * (float)dot;
    }
    static float term(const Sub& k, int p, float dx, float, int32_t dot) { return (k.db[p] * dx) * (float)dot; }
    static float value(const Sub& k, int l, int j) { return k.db[Parts == 1 ? 0 : l / 2] * (float)k.w[l][j]; }

  protected:
    // The 8 values of a code with the sign of its place: a set bit negates
    static I16x8 with_signs(const I16x8& v, uint8_t signs) {
        const I16x8 neg = (I16x8((int16_t)signs) >> I16x8(0, 1, 2, 3, 4, 5, 6, 7)) & I16x8((int16_t)1);
        return v * (I16x8((int16_t)1) - neg - neg);
    }
};

struct IQ2XXS : Scaled<1> {
    static constexpr int BYTES = sizeof(block_iq2_xxs);
    static Sub sub(const uint8_t* blk, float d, int s) {
        const block_iq2_xxs* b = reinterpret_cast<const block_iq2_xxs*>(blk);
        const uint32_t lo = b->qs[4 * s] | ((uint32_t)b->qs[4 * s + 1] << 16);
        const uint32_t hi = b->qs[4 * s + 2] | ((uint32_t)b->qs[4 * s + 3] << 16);
        Sub r;
        r.db[0] = d * (0.5f + (float)(hi >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l)
            r.w[l] = with_signs(as_int16(reinterpret_cast<const uint8_t*>(iq2xxs_grid + ((lo >> (8 * l)) & 255))),
                                ksigns_iq2xs[(hi >> (7 * l)) & 127]);
        return r;
    }
    static void group16(const uint8_t* blk, float d, int s, int l, uint64_t (&y)[2]) {
        const block_iq2_xxs* b = reinterpret_cast<const block_iq2_xxs*>(blk);
        const uint32_t lo = b->qs[4 * s] | ((uint32_t)b->qs[4 * s + 1] << 16);
        const uint32_t hi = b->qs[4 * s + 2] | ((uint32_t)b->qs[4 * s + 3] << 16);
        words16(three(d * (0.5f + (float)(hi >> 28)) * 0.25f), iq2xxs_grid[(lo >> (8 * l)) & 255u],
                ksigns_iq2xs[(hi >> (7 * l)) & 127], y);
    }
};

struct IQ3XXS : Scaled<1> {
    static constexpr int BYTES = sizeof(block_iq3_xxs);
    static Sub sub(const uint8_t* blk, float d, int s) {
        const block_iq3_xxs* b = reinterpret_cast<const block_iq3_xxs*>(blk);
        const uint8_t* qs = b->qs + 8 * s;  // the sub-block's 8 codes; a code is 4 values, two of them an 8-vector
        const uint8_t* ss = b->qs + QK_K / 4 + 4 * s;  // then its 4: 4 scales of 4 bits, and 7 sign bits a group
        const uint32_t aux = ss[0] | ((uint32_t)ss[1] << 8) | ((uint32_t)ss[2] << 16) | ((uint32_t)ss[3] << 24);
        Sub r;
        r.db[0] = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t* g0 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + qs[2 * l]);
            const uint8_t* g1 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + qs[2 * l + 1]);
            r.w[l] = with_signs(I16x8((int16_t)g0[0], (int16_t)g0[1], (int16_t)g0[2], (int16_t)g0[3], (int16_t)g1[0],
                                      (int16_t)g1[1], (int16_t)g1[2], (int16_t)g1[3]),
                                ksigns_iq2xs[(aux >> (7 * l)) & 127]);
        }
        return r;
    }
};

struct IQ2S : Scaled<2> {
    static constexpr int BYTES = sizeof(block_iq2_s);
    static Sub sub(const uint8_t* blk, float d, int s) {
        const block_iq2_s* b = reinterpret_cast<const block_iq2_s*>(blk);
        const uint8_t* qs = b->qs + 4 * s;  // the sub-block's 4 codes, a code an 8-vector
        const uint8_t* signs = b->qs + QK_K / 8 + 4 * s;  // its 4 sign bytes
        Sub r;
        r.db[0] = d * (0.5f + (float)(b->scales[s] & 0xf)) * 0.25f;
        r.db[1] = d * (0.5f + (float)(b->scales[s] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const int code = qs[l] | ((b->qh[s] << (8 - 2 * l)) & 0x300);  // 8 bits here, 2 in the block's qh
            r.w[l] = with_signs(as_int16(reinterpret_cast<const uint8_t*>(iq2s_grid + code)), signs[l]);
        }
        return r;
    }
    static void group16(const uint8_t* blk, float d, int s, int l, uint64_t (&y)[2]) {
        const block_iq2_s* b = reinterpret_cast<const block_iq2_s*>(blk);
        words16(three(d * (0.5f + (float)((b->scales[s] >> (4 * (l / 2))) & 0xf)) * 0.25f),
                iq2s_grid[b->qs[4 * s + l] | ((b->qh[s] << (8 - 2 * l)) & 0x300)], b->qs[QK_K / 8 + 4 * s + l], y);
    }
};

struct IQ3S : Scaled<1> {
    static constexpr int BYTES = sizeof(block_iq3_s);
    static Sub sub(const uint8_t* blk, float d, int s) {
        const block_iq3_s* b = reinterpret_cast<const block_iq3_s*>(blk);
        const int j = s / 2, half = s % 2;  // a scale byte and 8 sign bytes serve two sub-blocks
        const uint8_t* qs = b->qs + 16 * j + 8 * half;  // the sub-block's 8 codes; a code is 4 values, two of them an 8-vector
        const uint8_t h = b->qh[2 * j + half];  // the codes' ninth bits, code k's in bit k
        const uint8_t* signs = b->signs + 8 * j + 4 * half;  // a sign bit a weight of the sub-block
        const uint32_t sg = (uint32_t)signs[0] | ((uint32_t)signs[1] << 8) | ((uint32_t)signs[2] << 16) |
                           ((uint32_t)signs[3] << 24);
        Sub r;
        r.db[0] = d * (1.0f + 2.0f * (float)((b->scales[j] >> (4 * half)) & 0xf));
        for (int l = 0; l < 4; ++l) {
            const uint8_t* g0 = reinterpret_cast<const uint8_t*>(
                iq3s_grid + (qs[2 * l] | (uint32_t)((h >> (2 * l)) & 1) << 8));
            const uint8_t* g1 = reinterpret_cast<const uint8_t*>(
                iq3s_grid + (qs[2 * l + 1] | (uint32_t)((h >> (2 * l + 1)) & 1) << 8));
            r.w[l] = with_signs(I16x8((int16_t)g0[0], (int16_t)g0[1], (int16_t)g0[2], (int16_t)g0[3], (int16_t)g1[0],
                                      (int16_t)g1[1], (int16_t)g1[2], (int16_t)g1[3]),
                                (uint8_t)(sg >> (8 * l)));
        }
        return r;
    }
};

struct IQ4XS : Scaled<1> {
    static constexpr int BYTES = sizeof(block_iq4_xs);
    static Sub sub(const uint8_t* blk, float d, int s) {
        const block_iq4_xs* b = reinterpret_cast<const block_iq4_xs*>(blk);
        const int ls = ((b->scales_l[s >> 1] >> (4 * (s & 1))) & 0xf) | (((b->scales_h >> (2 * s)) & 3) << 4);
        const uint8_t* q = b->qs + 16 * s;  // the sub-block's 16 codes: 8 of the first 16 weights, then 8 of the last 16
        Sub r;
        r.db[0] = d * (float)(ls - 32);
        for (int l = 0; l < 4; ++l) {
            const uint8_t* c = q + 8 * (l % 2);
            const int sh = 4 * (l / 2);  // the first 16 weights are the codes' low nibbles, the last 16 the high ones
            r.w[l] = I16x8(kvalues_iq4nl[(c[0] >> sh) & 0xf], kvalues_iq4nl[(c[1] >> sh) & 0xf], kvalues_iq4nl[(c[2] >> sh) & 0xf],
                           kvalues_iq4nl[(c[3] >> sh) & 0xf], kvalues_iq4nl[(c[4] >> sh) & 0xf], kvalues_iq4nl[(c[5] >> sh) & 0xf],
                           kvalues_iq4nl[(c[6] >> sh) & 0xf], kvalues_iq4nl[(c[7] >> sh) & 0xf]);
        }
        return r;
    }
};

// Q5_K is the one type with an offset of its own making: a weight is d * sc * q - dmin * mn, so a 32 adds
// (d * sc * dx) * (q . xq) - dmin * mn * sum to an output, as IQ1_S's delta does, through the offset.  Its codes are
// read as 32-bit words (the weights of an expert begin on a 4-byte boundary, as the 176-byte block keeps them).
struct Q5K {
    static constexpr int BYTES = sizeof(block_q5_K);
    static constexpr int PARTS = 1;
    struct Sub {
        I16x8 w[4];
        float dl, dm;
    };
    static Sub sub(const uint8_t* blk, float d, int s) {
        const block_q5_K* b = reinterpret_cast<const block_q5_K*>(blk);
        int sc, mn;  // the sub-block's 6-bit scale and minimum (get_scale_min_k4)
        if (s < 4) {
            sc = b->scales[s] & 63;
            mn = b->scales[s + 4] & 63;
        } else {
            sc = (b->scales[s + 4] & 0xf) | ((b->scales[s - 4] >> 6) << 4);
            mn = (b->scales[s + 4] >> 4) | ((b->scales[s] >> 6) << 4);
        }
        // Two sub-blocks' 32 codes, four a word: the even one's are the low nibbles, the odd one's the high; a code's 5th
        // bit is the sub-block's bit of its byte of qh.  The four codes of a word are folded to their five bits at once: a
        // code at a time, with shifts and picks of its own, made MulMatQ<Q5K> six times slower on the B60.
        const uint32_t* qw = reinterpret_cast<const uint32_t*>(b->qs + 32 * (s >> 1));
        const uint32_t* hw = reinterpret_cast<const uint32_t*>(b->qh);
        const bool odd = (s & 1) != 0;
        const uint32_t nib = odd ? 0xF0F0F0F0u : 0x0F0F0F0Fu, fifth = (1u << s) * 0x01010101u;
        const int drop = s >= 4 ? s - 4 : 4 - s;  // from the 5th bit's place in its byte to a code's bit 4
        const auto q5 = [&](int i) {
            const uint32_t q = qw[i / 4] & nib, h = hw[i / 4] & fifth;
            const uint32_t c = ((odd ? q >> 4 : q) | (s >= 4 ? h >> drop : h << drop)) & 0x1F1F1F1Fu;
            return (int16_t)((c >> (8 * (i % 4))) & 0x1F);
        };
        Sub r;
        r.dl = d * (float)sc;
        r.dm = *reinterpret_cast<const sycl::half*>(blk + 2) * (float)mn;
        r.w[0] = I16x8(q5(0), q5(1), q5(2), q5(3), q5(4), q5(5), q5(6), q5(7));
        r.w[1] = I16x8(q5(8), q5(9), q5(10), q5(11), q5(12), q5(13), q5(14), q5(15));
        r.w[2] = I16x8(q5(16), q5(17), q5(18), q5(19), q5(20), q5(21), q5(22), q5(23));
        r.w[3] = I16x8(q5(24), q5(25), q5(26), q5(27), q5(28), q5(29), q5(30), q5(31));
        return r;
    }
    static void scales(const Sub& k, float* scale, float& offset) {
        scale[0] = k.dl;
        offset = -k.dm;
    }
    static float term(int, const float* scale, float offset, float dx, float sum, int32_t dot) {
        return (scale[0] * dx) * (float)dot + offset * sum;
    }
    static float term(const Sub& k, int p, float dx, float sum, int32_t dot) {
        float scale[PARTS], offset;
        scales(k, scale, offset);
        return term(p, scale, offset, dx, sum, dot);
    }
    static float value(const Sub& k, int l, int j) { return k.dl * (float)k.w[l][j] - k.dm; }
};

// One work-item: one weight row j of one expert, over that expert's rows R at a time (a decoded sub-block serves R
// rows).  A work-group of 256 takes 256 / R weight rows; an expert's rows are walked in order, so the work-groups of
// an expert with many rows run longer than the rest.
template <typename T>
struct MulMatQ {
    static constexpr int R = 4;
    static constexpr int J = 256 / R;

    const uint8_t* w;
    const Q8Block* xq;
    const int32_t* bounds;
    const int32_t* ids;
    float* dst;
    int64_t w_rows, bpr, stride_blocks, total_rows, ld_dst, gpe;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t g = it.get_group_linear_id();
        const int j = (int)((g % gpe) * J) + (int)it.get_local_linear_id();
        if (j >= w_rows) return;
        const int64_t e = g / gpe;
        const int32_t lo = bounds[e], hi = bounds[e + 1];
        if (hi <= lo) return;
        const uint8_t* wrow = w + (e * stride_blocks + j * bpr) * T::BYTES;
        int64_t r0 = lo;
        for (; r0 + R <= hi; r0 += R) multiply<R>(wrow, j, r0, R);
        if (r0 < hi) multiply<0>(wrow, j, r0, hi - r0);
    }

    // NR > 0: R full rows; NR == 0: nr rows (the last group of an expert)
    template <int NR>
    void multiply(const uint8_t* wrow, int j, int64_t r0, int64_t nr) const {
        const int rows = NR > 0 ? NR : (int)nr;
        float acc[R] = {};
        float* out[R];
        const Q8Block* x0[R];
        for (int t = 0; t < R; ++t) {
            if (NR == 0 && t >= rows) break;
            out[t] = dst + (int64_t)ids[r0 + t] * ld_dst + j;
            x0[t] = xq + (r0 + t);
        }
        for (int64_t ib = 0; ib < bpr; ++ib) {
            const uint8_t* blk = wrow + ib * T::BYTES;
            const float d = *reinterpret_cast<const sycl::half*>(blk);
            for (int s = 0; s < SUBS; ++s) {
                const typename T::Sub k = T::sub(blk, d, s);
                const int q = s % 4;
                for (int t = 0; t < R; ++t) {
                    if (NR == 0 && t >= rows) break;
                    const Q8Block& x = x0[t][(ib * 2 + s / 4) * total_rows];
                    constexpr int per = 4 / T::PARTS;  // 8-vectors a part
                    for (int p = 0; p < T::PARTS; ++p) {
                        I32x8 v(0);
                        for (int l = per * p; l < per * (p + 1); ++l)
                            v += widen(as_int16(x.qs + 32 * q + 8 * l) * k.w[l]);
                        acc[t] += T::term(k, p, (float)x.ds[2 * q], (float)x.ds[2 * q + 1], sum8(v));
                    }
                }
            }
        }
        for (int t = 0; t < R; ++t) {
            if (NR == 0 && t >= rows) break;
            *out[t] = acc[t];
        }
    }
};

// ---- the product on the matrix units --------------------------------------------------------------------------
// A sub-group of 16 work-items takes 16 weight rows of one expert (N) against the expert's rows 8 at a time (M), a
// weight sub-block of 32 (K) a step: the one int8 shape this card's matrix units take (8 x 32 by 32 x 16; the
// documentation's 8 x 32 by 32 x 8 is refused).  Each work-item decodes its row's sub-block to int8 into the work-
// group's local memory and keeps the sub-block's scales and offset; the sub-group reads the tile of each part into a B
// fragment (a type of two scales a sub-block: the part's 16 columns in place, the other 16 zero); kTiles A fragments in
// a row are read from the rows' q8_1 blocks (a row of 32 int8, 144 bytes apart) and multiplied with each part's
// fragment one after the other, each product going into T::term as it is read.  An 8 x 16 product falls to the
// work-items as its columns: work-item n holds column n and its 8 elements are the 8 rows, which is asked of the device
// once a process (LayoutProbe); another layout leaves the product to MulMatQ.  So a work-item scales the 8 products of
// its own weight row: each with its row's activation scale and offset sum and the weight row's scales and offset.  The
// sub-blocks are accumulated in ascending order of the columns, a sub-block's parts in theirs, as MulMatQ does, so an
// output has the bits MulMatQ gives it (sycl/tests/mmq_parity.dp.cpp holds the two kernels against each other).
// MAYA_SYCL_MMQ_SIMD=1 keeps MulMatQ.
constexpr int kXm = 8, kXk = 32, kXn = 16, kSg = 16, kEle = kXm * kXn / kSg, kTiles = 4;
static_assert(kEle == kXm && kXn == kSg, "a work-item's elements are the rows of its column");

namespace matrix = sycl::ext::oneapi::experimental::matrix;
using Fa = matrix::joint_matrix<sycl::sub_group, int8_t, matrix::use::a, kXm, kXk, matrix::layout::row_major>;
using Fb = matrix::joint_matrix<sycl::sub_group, int8_t, matrix::use::b, kXk, kXn, matrix::layout::col_major>;
using Fc = matrix::joint_matrix<sycl::sub_group, int32_t, matrix::use::accumulator, kXm, kXn, matrix::layout::dynamic>;

template <typename T>
struct MulMatXmx {
    const uint8_t* w;
    const Q8Block* xq;
    const int32_t* bounds;
    const int32_t* ids;
    float* dst;
    int64_t w_rows, bpr, stride_blocks, total_rows, ld_dst, gpe;

    // a sub-group's share of the work-group's memory: a B tile a part, an A tile staged for the rows a pass lacks
    static constexpr int kSlm = T::PARTS * kXn * kXk + kXm * kXk;

    // One sub-block of one pass: the 8 products of the work-item's weight row with each tile's rows, scaled and folded
    // into the accumulators.  The loops are unrolled and all they index is registers: a rolled loop left the
    // accumulators, the fragments and the scales in memory, a load and a store an element.

    // One part of one sub-block: the tile's rows with the part's fragment in a product of its own, added to the
    // accumulators as it is read.  An element goes into T::term through no array in between, and a fragment is written
    // once: through an array, icpx 2026.2 gave every row of a tile the last row's product; with two products in one
    // fragment, both terms read the second; rows whole and wrong where the SIMD kernel was right.
    void add_part(sycl::sub_group sg, const Fa& fa, const Fb& fb, const Fc& zero, const float* sc, float of,
                  const float (&dx)[kXm], const float (&sum)[kXm], int p, float (&acc)[kEle]) const {
        Fc fc;
        matrix::joint_matrix_mad(sg, fc, fa, fb, zero);
        auto vals = sycl::ext::oneapi::detail::get_wi_data(sg, fc);
#pragma unroll
        for (int i = 0; i < kEle; ++i) acc[i] += T::term(p, sc, of, dx[i], sum[i], (int32_t)vals[i]);
    }

    template <bool Whole>
    void tiles(sycl::sub_group sg, int64_t xbase, int q, int64_t nr, const float* sc, float of,
               const Fb (&fb)[T::PARTS], Fa (&fa)[kTiles], float (&acc)[kTiles][kEle], auto staged) const {
        const int lane = (int)sg.get_local_linear_id();
        Fc fzero;
        matrix::joint_matrix_fill(sg, fzero, 0);
#pragma unroll
        for (int t = 0; t < kTiles; ++t) {
            const int64_t last = Whole ? kXm - 1 : std::max<int64_t>(std::min<int64_t>(nr - kXm * t, kXm), 1) - 1;
            if (last == kXm - 1) {
                const int8_t* src = reinterpret_cast<const int8_t*>(xq + xbase + kXm * t) + 16 + kXk * q;
                matrix::joint_matrix_load(sg, fa[t], sycl::address_space_cast<sycl::access::address_space::global_space,
                                                               sycl::access::decorated::no, const int8_t>(src),
                                         sizeof(Q8Block));
            } else {  // the tile lacks rows: read for them the tile's last row (they add nothing: a 0 scale), through
                const int sm = lane >> 1, sh = 16 * (lane & 1);  // the work-group's memory, as the load takes whole tiles
                const sycl::vec<int8_t, 16> v = *reinterpret_cast<const sycl::vec<int8_t, 16>*>(
                    reinterpret_cast<const int8_t*>(xq + xbase + kXm * t + (sm < last ? sm : last)) + 16 + kXk * q + sh);
                *reinterpret_cast<sycl::vec<int8_t, 16>*>(staged.get() + kXk * sm + sh) = v;
                sycl::group_barrier(sg);
                matrix::joint_matrix_load(sg, fa[t], staged, kXk);
                sycl::group_barrier(sg);
            }
        }
#pragma unroll
        for (int t = 0; t < kTiles; ++t) {
            const int64_t last = Whole ? kXm - 1 : std::max<int64_t>(std::min<int64_t>(nr - kXm * t, kXm), 1) - 1;
            float dx[kXm], sum[kXm];
#pragma unroll
            for (int m = 0; m < kXm; ++m) {
                const sycl::half2 both =
                    *reinterpret_cast<const sycl::half2*>(xq[xbase + kXm * t + (m < last ? m : last)].ds + 2 * q);
                const sycl::float2 f = both.convert<float, sycl::rounding_mode::automatic>();
                dx[m] = m <= last ? f[0] : 0.0f;
                sum[m] = m <= last ? f[1] : 0.0f;
            }
                add_part(sg, fa[t], fb[0], fzero, sc, of, dx, sum, 0, acc[t]);
                if constexpr (T::PARTS == 2) add_part(sg, fa[t], fb[1], fzero, sc, of, dx, sum, 1, acc[t]);
        }
    }

    void operator()(sycl::nd_item<1> it, const sycl::local_accessor<int8_t, 1>& slm) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id(), sub = (int)sg.get_group_linear_id();
        const int64_t g = it.get_group_linear_id(), e = g / gpe;
        const int j0 = (int)((g % gpe) * (kSg * kXn)) + sub * kXn;
        const int32_t lo = bounds[e], hi = bounds[e + 1];
        if (j0 >= w_rows || hi <= lo) return;
        const int rows_w = (int)std::min<int64_t>(kXn, w_rows - j0);  // the weight rows this sub-group has
        const auto tile = slm.get_pointer() + sub * kSlm;
        const auto staged = tile + T::PARTS * kXn * kXk;
        const uint8_t* const wrow = lane < rows_w ? w + (e * stride_blocks + (j0 + lane) * bpr) * T::BYTES : w;
        Fa fa[kTiles];
        Fb fb[T::PARTS];
        for (int64_t r0 = lo; r0 < hi; r0 += kXm * kTiles) {
            const int64_t nr = std::min<int64_t>(kXm * kTiles, hi - r0);  // the rows of this pass
            float acc[kTiles][kEle] = {};
            for (int64_t ib = 0; ib < bpr; ++ib) {
                for (int s = 0; s < SUBS; ++s) {
                    // a work-item without a weight row scales by 0 and stores nothing
                    float sc[T::PARTS] = {}, of = 0.0f;
                    if (lane < rows_w) {
                        const uint8_t* blk = wrow + ib * T::BYTES;
                        const typename T::Sub k = T::sub(blk, *reinterpret_cast<const sycl::half*>(blk), s);
                        for (int p = 0; p < T::PARTS; ++p) {
                            int8_t* part = tile.get() + p * kXn * kXk + kXk * lane;
                            int8_t* mine = part + 16 * p;  // the part's weights, in the 16 columns they pair with
                            constexpr int per = 4 / T::PARTS;  // 8-vectors a part
                            for (int l = 0; l < per; ++l)
                                *reinterpret_cast<sycl::vec<int8_t, 8>*>(mine + 8 * l) =
                                    k.w[per * p + l].template convert<int8_t>();
                            if constexpr (T::PARTS == 2) {  // the other 16 columns: zeros, the dot stops at this part
                                int8_t* other = part + 16 * (1 - p);
                                *reinterpret_cast<sycl::vec<int8_t, 8>*>(other) = sycl::vec<int8_t, 8>((int8_t)0);
                                *reinterpret_cast<sycl::vec<int8_t, 8>*>(other + 8) = sycl::vec<int8_t, 8>((int8_t)0);
                            }
                        }
                        T::scales(k, sc, of);
                    }
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int p = 0; p < T::PARTS; ++p) matrix::joint_matrix_load(sg, fb[p], tile + p * kXn * kXk, kXk);
                    const int64_t xbase = (ib * 2 + s / 4) * total_rows + r0;
                    if (nr == kXm * kTiles)
                        tiles<true>(sg, xbase, s % 4, nr, sc, of, fb, fa, acc, staged);
                    else
                        tiles<false>(sg, xbase, s % 4, nr, sc, of, fb, fa, acc, staged);
                    sycl::group_barrier(sg);
                }
            }
            for (int t = 0; t < kTiles; ++t)
                for (int i = 0; i < kEle; ++i)
                    if (lane < rows_w && kXm * t + i < nr)
                        dst[(int64_t)ids[r0 + kXm * t + i] * ld_dst + j0 + lane] = acc[t][i];
        }
    }
};

// Which (row, column) of an 8 x 16 product each work-item's 8 elements are: A the identity and
// B[k][n] = 16 k + n - 112 (k < 8) give 16 m + n - 112 at (m, n).  One sub-group.
struct LayoutProbe {
    int32_t* out;

    void operator()(sycl::nd_item<1> it, const sycl::local_accessor<int8_t, 1>& slm) const {
        if (it.get_global_linear_id() >= kSg) return;
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        int8_t* tile = slm.get_pointer().get();
        for (int i = lane; i < kXm * kXk; i += kSg) tile[i] = (int8_t)(i / kXk == i % kXk);
        for (int i = lane; i < kXk * kXn; i += kSg) {
            const int n = i / kXk, k = i % kXk;
            tile[kXm * kXk + i] = (int8_t)(k < kXm ? kXn * k + n - kXn * (kXm - 1) : 0);
        }
        sycl::group_barrier(sg);
        Fa fa;
        Fb fb;
        Fc fc, fzero;
        matrix::joint_matrix_load(sg, fa, slm.get_pointer(), kXk);
        matrix::joint_matrix_load(sg, fb, slm.get_pointer() + kXm * kXk, kXk);
        matrix::joint_matrix_fill(sg, fzero, 0);
        matrix::joint_matrix_mad(sg, fc, fa, fb, fzero);
        auto vals = sycl::ext::oneapi::detail::get_wi_data(sg, fc);
        for (int i = 0; i < kEle; ++i) out[kEle * lane + i] = (int32_t)vals[i];
    }
};

// ggml-cuda's dequantizer to FP16 (convert.cu) for the same types, in two shapes of kernel: a work-item eight values
// either way and the same bits (mmq_parity: ggml's decode rounded to half).  ToF16: 32 work-items a weight block,
// each value's float made, converted and stored by itself.  ToF16Fast, for the types with a group16: the group's
// three magnitudes converted once and picked by each value's bits, the eight halves written as two 64-bit words -
// the form maya's Intel route wrote for an Arc B580, where the other stores at a third of the memory speed
// (src/platform/sycl_glm_prompt_f16.cpp).
template <typename T>
struct ToF16 {
    const uint8_t* w;
    sycl::half* y;
    int64_t blocks;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t i = it.get_global_linear_id();
        if (i >= blocks * 32) return;
        const uint8_t* blk = w + (i / 32) * T::BYTES;
        const typename T::Sub k = T::sub(blk, *reinterpret_cast<const sycl::half*>(blk), (int)((i / 4) % SUBS));
        const int l = (int)(i % 4);
        for (int j = 0; j < 8; ++j) y[8 * i + j] = sycl::half(T::value(k, l, j));
    }
};

template <typename T>
struct ToF16Fast {
    const uint8_t* w;
    uint64_t* y;
    int64_t blocks;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t i = it.get_global_linear_id();
        if (i >= blocks * 32) return;
        const uint8_t* blk = w + (i / 32) * T::BYTES;
        uint64_t v[2] = {};
        T::group16(blk, *reinterpret_cast<const sycl::half*>(blk), (int)((i / 4) % SUBS), (int)(i % 4), v);
        y[2 * i] = v[0], y[2 * i + 1] = v[1];
    }
};

template <typename T, typename = void>
struct HasGroup16 : std::false_type {};
template <typename T>
struct HasGroup16<T, std::void_t<decltype(&T::group16)>> : std::true_type {};

// what the picks rest on: every IQ1_S grid nibble is 0, 1 or 2, and every IQ2_XXS and IQ2_S grid byte is 8, 25 or 43.
// MAYA_SYCL_MMQ_F16=0 asks for ToF16 for every type
inline bool f16_fast_ok() {
    static const bool ok = [] {
        for (int i = 0; i < 2048; ++i)
            for (int k = 0; k < 8; ++k)
                if (((iq1s_grid_gpu[i] >> (4 * k)) & 15u) > 2u) return false;
        for (int i = 0; i < 256 + 1024; ++i)
            for (int k = 0; k < 8; ++k) {
                const uint32_t v = (uint32_t)((i < 256 ? iq2xxs_grid[i] : iq2s_grid[i - 256]) >> (8 * k)) & 255u;
                if (v != 8 && v != 25 && v != 43) return false;
            }
        const char* e = std::getenv("MAYA_SYCL_MMQ_F16");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return ok;
}

struct Swiglu {
    const float* gu;
    float* h;
    int64_t rows, n_ff;
    bool interleaved;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t i = it.get_global_linear_id();
        if (i >= rows * n_ff) return;
        const int64_t r = i / n_ff, k = i - r * n_ff;
        const float* row = gu + r * 2 * n_ff;
        const float g = interleaved ? row[2 * k] : row[k], u = interleaved ? row[2 * k + 1] : row[n_ff + k];
        h[i] = g / (1.0f + sycl::exp(-g)) * u;
    }
};

struct Iota {
    int32_t* dst;
    int64_t n;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t i = it.get_global_linear_id();
        if (i < n) dst[i] = (int32_t)i;
    }
};

// One launch of `items` work-items on the stream's queue; an error of it goes to the prompt path as maya's CUDA one
// does (include/maya/prefill/failure.hpp).
template <typename F>
void launch(void* stream, int64_t items, const char* what, F&& kernel) {
    sycl::queue& q = *q_of(stream);
    const size_t global = (size_t)((items + 255) / 256) * 256;
    try {
        q.submit([&](sycl::handler& h) {
            kernel(h, sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(256)));
        });
    } catch (const sycl::exception& x) {
        std::fprintf(stderr, "prefill mmq: %s: %s\n", what, x.what());
        maya::prefill::fail(std::string("prefill mmq: ") + what + ": " + x.what());
    }
}

}  // namespace maya_sycl_mmq

namespace maya::prefill::mmq {

using namespace maya_sycl_mmq;

bool built() { return true; }

// The types the packs' experts have, and the decoded weights behind each, for the templates: a ggml type outside them
// ends the process with a line (the prompt path asks `supported` first).
template <class F>
void by_type(int t, F&& f) {
    switch (t) {
        case GGML_TYPE_IQ1_S: f(IQ1S{}); return;
        case GGML_TYPE_IQ2_XXS: f(IQ2XXS{}); return;
        case GGML_TYPE_IQ2_S: f(IQ2S{}); return;
        case GGML_TYPE_IQ3_XXS: f(IQ3XXS{}); return;
        case GGML_TYPE_IQ3_S: f(IQ3S{}); return;
        case GGML_TYPE_IQ4_XS: f(IQ4XS{}); return;
        case GGML_TYPE_Q5_K: f(Q5K{}); return;
        default: break;
    }
    std::fprintf(stderr, "prefill mmq: type %d is not covered\n", t);
    std::exit(1);
}

bool supported(int t) {
    return t == GGML_TYPE_IQ1_S || t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ3_XXS ||
           t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ4_XS || t == GGML_TYPE_Q5_K;
}

size_t matrix_bytes(int t, int64_t rows, int64_t cols) {
    return (size_t)rows * (size_t)(cols / ggml_blck_size((ggml_type)t)) * ggml_type_size((ggml_type)t);
}

size_t q8_bytes(int64_t rows, int64_t cols) {
    return (size_t)rows * (size_t)pad512(cols) * sizeof(Q8Block) / QK8_1_MMQ + 128 * sizeof(Q8Block);
}

void pool_slab(int, void*, size_t) {}  // the kernels here have no scratch to lend it to

size_t q8_block_bytes() { return sizeof(Q8Block); }

void quantize(const float* x, const int32_t* ids, void* xq, int, int64_t cols, int64_t ld, int64_t rows, void* stream) {
    if (rows <= 0) return;
    const int64_t cblks = pad512(cols) / QK8_1_MMQ;
    launch(stream, rows * cblks, "quantize", [&](sycl::handler& h, sycl::nd_range<1> r) {
        h.parallel_for(r, Quantize{x, ids, (Q8Block*)xq, cols, ld, rows, cblks});
    });
}

Context::Context() {}
Context::~Context() {}

// MMQ finds an expert at a whole number of blocks: a stride that is not one is refused without a launch.
static std::atomic<int> g_refused{0};

int launch_errors() { return g_refused.load(std::memory_order_relaxed); }

static bool stride_refused(const Product& p) {
    const ggml_type t = (ggml_type)p.type;
    if (!supported(p.type) || p.expert_bytes % ggml_type_size(t) == 0) return false;
    if (g_refused.fetch_add(1, std::memory_order_relaxed) < 8)
        std::fprintf(stderr, "prefill mmq: type %d: expert stride %zu B is not whole %zu-B blocks (refused)\n", (int)t,
                     p.expert_bytes, ggml_type_size(t));
    return true;
}

// The matrix units' product is launched in the layout MulMatXmx is written for (a work-item's 8 elements: the rows of
// its column), asked of the device once a process: 0 not yet, 1 had, -1 another (MulMatQ is launched then, and the
// line says so).
static int g_xmx = 0;

static void ask_layout(sycl::queue& q) {
    g_xmx = -1;
    int32_t* out = sycl::malloc_device<int32_t>(kEle * kSg, q);
    if (out) {
        try {
            launch(&q, kSg, "layout_probe", [&](sycl::handler& h, sycl::nd_range<1> r) {
                sycl::local_accessor<int8_t, 1> slm(kXm * kXk + kXk * kXn, h);
                h.parallel_for(r, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] { LayoutProbe{out}(it, slm); });
            });
            q.wait_and_throw();
            int32_t host[kEle * kSg];
            q.memcpy(host, out, sizeof host).wait();
            g_xmx = 1;
            for (int i = 0; i < kEle * kSg; ++i)  // out[kEle * work-item + element]: 16 row + column - 112
                if (host[i] != kXn * (i % kEle) + (i / kEle) - kXn * (kXm - 1)) {
                    std::fprintf(stderr, "prefill mmq: the matrix units' product does not fall to the work-items as the kernel is written"
                                     " (the rows of a column)\n");
                    g_xmx = -1;
                }
        } catch (const std::exception& x) {
            std::fprintf(stderr, "prefill mmq: the matrix units' product is not had of the device (%s)\n", x.what());
            g_xmx = -1;
        }
        sycl::free(out, q);
    }
    if (g_xmx < 0) std::fprintf(stderr, "prefill mmq: the SIMD product is used\n");
}

void Context::run(const Product& p, void* stream) {
    if (p.n <= 0 || p.max_rows <= 0) return;
    if (stride_refused(p)) return;
    sycl::queue& q = *q_of(stream);
    if (g_xmx == 0) ask_layout(q);
    const char* simd = std::getenv("MAYA_SYCL_MMQ_SIMD");
    const bool units = g_xmx > 0 && !(simd && simd[0] == '1');
    const int64_t bpr = p.w_cols / ggml_blck_size((ggml_type)p.type);
    const int64_t per = units ? (p.w_rows + kSg * kXn - 1) / (kSg * kXn) : (p.w_rows + MulMatQ<IQ1S>::J - 1) / MulMatQ<IQ1S>::J;
    const auto go = [&](auto type) {
        using T = decltype(type);
        const uint8_t* w = (const uint8_t*)p.w;
        const Q8Block* xq = (const Q8Block*)p.xq;
        const int64_t stride = (int64_t)(p.expert_bytes / T::BYTES);
        if (units) {
            launch(stream, (int64_t)p.n * per * 256, "mul_mat_q", [&](sycl::handler& h, sycl::nd_range<1> r) {
                sycl::local_accessor<int8_t, 1> slm(16 * MulMatXmx<T>::kSlm, h);
                h.parallel_for(r, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                    MulMatXmx<T>{w, xq, p.bounds, p.ids, p.dst, p.w_rows, bpr, stride, p.total_rows, p.ld_dst, per}(it, slm);
                });
            });
        } else {
            launch(stream, (int64_t)p.n * per * 256, "mul_mat_q", [&](sycl::handler& h, sycl::nd_range<1> r) {
                h.parallel_for(r, MulMatQ<T>{w, xq, p.bounds, p.ids, p.dst, p.w_rows, bpr, stride, p.total_rows, p.ld_dst, per});
            });
        }
    };
    by_type(p.type, go);
}

void Context::run_glu(const Product&, float, void*) {
    std::fprintf(stderr, "prefill mmq: this build has no fused gate/up product\n");
    std::exit(1);
}

bool glu_supported(int, int64_t) { return false; }

static std::atomic<bool> g_whole_tiles{true};

bool set_whole_tiles(bool on) { return g_whole_tiles.exchange(on); }
bool whole_tiles() { return g_whole_tiles.load(); }

void gather_native(const void* gate, const void* up, size_t gu_half_bytes, const void* down, size_t d_bytes, void* gu_dst,
                   void* d_dst, void* stream) {
    sycl::queue& q = *q_of(stream);
    if (gu_half_bytes) {
        q.memcpy(gu_dst, gate, gu_half_bytes);
        q.memcpy((uint8_t*)gu_dst + gu_half_bytes, up, gu_half_bytes);
    }
    if (d_bytes) q.memcpy(d_dst, down, d_bytes);
}

void gather_strata_q2(const uint8_t*, void*, void*, void*) {
    std::fprintf(stderr, "prefill mmq: this build has no MMQ product for Q2_0, so no Strata blob to gather for it\n");
    std::exit(1);
}

void swiglu(const float* gu, float* h, int64_t rows, int64_t n_ff, bool interleaved, void* stream) {
    if (rows <= 0) return;
    launch(stream, rows * n_ff, "swiglu",
           [&](sycl::handler& hd, sycl::nd_range<1> r) { hd.parallel_for(r, Swiglu{gu, h, rows, n_ff, interleaved}); });
}

void iota(int32_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    launch(stream, n, "iota", [&](sycl::handler& hd, sycl::nd_range<1> r) { hd.parallel_for(r, Iota{dst, n}); });
}

bool to_f16_supported(int t) { return supported(t); }

bool to_f16(int t, const void* w, uint16_t* dst, int64_t n, void* stream) {
    if (!supported(t)) return false;
    // (the fast shape stores 64-bit words: the weights at an even address, the halves at one of eight)
    const bool fast = ((uintptr_t)w & 1) == 0 && ((uintptr_t)dst & 7) == 0 && f16_fast_ok();
    const auto go = [&](auto type) {
        using T = decltype(type);
        launch(stream, n / 256 * 32, "to_f16", [&](sycl::handler& h, sycl::nd_range<1> r) {
            if constexpr (HasGroup16<T>::value) {
                if (fast) {
                    h.parallel_for(r, ToF16Fast<T>{(const uint8_t*)w, (uint64_t*)dst, n / 256});
                    return;
                }
            }
            h.parallel_for(r, ToF16<T>{(const uint8_t*)w, (sycl::half*)dst, n / 256});
        });
    };
    by_type(t, go);
    return true;
}

}  // namespace maya::prefill::mmq

namespace maya::prefill::mmq_strata {

using namespace maya_sycl_mmq;
using maya::prefill::mmq::supported;

int block_bytes() { return sizeof(Q8Block); }

int64_t blocks(int64_t rows, int64_t cols) { return rows * pad512(cols) / QK8_1_MMQ; }

// the blocks quantize writes carry the 8 halves of the ds4 layout for the types this build covers
int ds_halves(int t) { return supported(t) ? 8 : 0; }

bool sm70_check(int, int, int64_t, int, std::string& why) {
    why = "this build has no MMQ kernels of CUDA's (no sm_70 instance to check)";
    return false;
}

}  // namespace maya::prefill::mmq_strata
