// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
//
// Project Maya - Maya-Core
//
// The AVX2 kernels of the CPU lane (q4_cpu.h; the arithmetic and the rules of this file: q4_cpu_kernels.h; the design:
// docs/maya-core/CPU_LANE.md). Built on x86-64 only, with -mavx2 -mfma -mf16c (GCC, clang) or /arch:AVX2 (MSVC); the
// dispatcher calls register_avx2 only on a CPU that reports AVX2, FMA and F16C, with an OS that saves the YMM state.
// The AVX-512 lane starts from the kernels registered here (for the types it does not implement itself).
//
// The kernels are in q4_cpu_x86_avx2.inc (shared with q4_cpu_avx512.cpp). What is there: vec_dot and gemm for the 17 lane types, each bit-identical to the generic lane
// (tests/maya-core/test_cpu_lane.cpp checks every one):
//   F32, F16, BF16   one 8-float accumulator per (row, token): _mm256_mul_ps then _mm256_add_ps (the reference's eight
//                    partial sums, never fused), k_reduce8, then the n % 8 tail in order. F16 through vcvtph2ps (equal
//                    to k_fp16), BF16 shifted left by 16.
//   32-value blocks  Q8_0, Q5_1, IQ4_NL against q8_32: each block's int32 sum with vpmaddubsw / vpmaddwd, the sums of
//                    8 blocks gathered into one vector, then the FP32 operations of the contract on 8 lanes at once
//                    (lane k = acc[b % 8] of block b = 8 g + k, so the order of every partial sum is kept).
//   256-value blocks the K and IQ types against q8_256: the block is decoded per 32 values into |w| (unsigned bytes) and
//                    the sign of w, the activations take the sign (vpsignb), vpmaddubsw pairs them (no saturation:
//                    |w| <= 128, |q| <= 127), vpmaddwd applies the multiplier of each 16 values, int32 sums; then the
//                    scalar FP32 operations of the contract. Unsigned weights (Q4_K, Q5_K, Q5_1) skip the sign step.
// A gemm decodes each weight block once per tile of tokens and gives every (row, token) the operations of its vec_dot;
// a gemm of one token (a matvec) runs the fused vec_dot.
// Also here: both activation quantizers, with the bytes of the generic ones.
// Not here: AVX-VNNI kernels (vpmaddwd applies each group's
// multiplier in the same instruction that widens the pairs, which VNNI cannot do; see CPU_LANE.md).
// Rules (q4_cpu_kernels.h): static functions only, no standard-library containers or algorithms, no global object with
// a constructor; the IQ tables come from iq_tables.h; unaligned loads only (blocks sit at any
// address); the code written from the block formats of q4_cpu_kernels.h and q4_quant.cpp.

#include "q4_cpu_kernels.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && \
    (defined(_MSC_VER) || (defined(__FMA__) && defined(__F16C__)))
#define Q4_CPU_AVX2_KERNELS 1  // this file is compiled with its instruction-set flags
#include <immintrin.h>
#include "../src/quant/iq_tables.h"
#endif

// no fused multiply-add (see q4_cpu_kernels.h); GCC gets -ffp-contract=off from cmake/maya-core.cmake
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace q4 {
namespace cpu {

#if defined(Q4_CPU_AVX2_KERNELS)

#if defined(_MSC_VER) && !defined(__clang__)
#define K_INL         __forceinline
#define K_NOINL       __declspec(noinline)
#define K_VNNI2       /* MSVC: AVX-VNNI intrinsics need no attribute */
#define K_VNNI2_ENTRY __declspec(noinline)
#else
#define K_INL         inline __attribute__((always_inline))
#define K_NOINL       __attribute__((noinline))
#define K_VNNI2       __attribute__((target("avxvnni")))
#define K_VNNI2_ENTRY __attribute__((target("avxvnni"), flatten, noinline))
#endif

namespace {
#include "q4_cpu_x86_avx2.inc"

// ---------------------------------------------------------------------------------------------------------------
// FITQ 1.0 AVX2 (and optional AVX-VNNI) 16-row strip kernels
//
// Pure-SIMD tile decoding (zero scalar bit extraction, zero stack-to-vector forwarding stalls) specialized per
// code at compile time, plus decode-once accumulation for batches up to 8 tokens (verify windows).

// Decodes one 16x16 FITQ tile (Code 0..6) into 8 __m256i vectors (each holds 2 tile rows = 32 uint8 weights).
template <int8_t Code>
static K_INL void fitq_decode_tile_avx2(const uint8_t * tile_ptr, __m256i qrows[8]) {
    if constexpr (Code == 0) {
        // t2: monolithic SyAv, kS=8, L=32, W=16 (64 bytes)
        const __m256i vK = _mm256_setr_epi32((int) 0x229C08B7u, (int) 0x1721C301u, (int) 0x1CBE79B1u, (int) 0xEF93FDEDu,
                                             (int) 0x229C08B7u, (int) 0x1721C301u, (int) 0x1CBE79B1u, (int) 0xEF93FDEDu);
        const __m256i vM = _mm256_set1_epi32((int) 0x87878787u);
        const __m256i shuf_k8 = _mm256_setr_epi8(7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
                                                 7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7);
        const __m128i w_lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile_ptr));
        const __m128i w_hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile_ptr + 48));
        for (int pair = 0; pair < 8; ++pair) {
            const __m128i lo = (pair == 0)
                                   ? _mm_alignr_epi8(w_lo, w_hi, 12)
                                   : _mm_loadl_epi64(reinterpret_cast<const __m128i *>(tile_ptr + 4 * (2 * pair - 1)));
            const __m128i hi = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(tile_ptr + 4 * (2 * pair)));
            const __m256i vx = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1), shuf_k8);
            const __m256i p  = _mm256_mullo_epi32(vx, vK);
            const __m256i y  = _mm256_and_si256(p, vM);
            qrows[pair]      = _mm256_add_epi32(p, _mm256_add_epi32(y, _mm256_slli_epi32(y, 4)));
        }
    } else if constexpr (Code == 1) {
        // t2p5: monolithic SyAv, kS=10, L=32, W=20 (80 bytes); period 16 steps = 5 words
        const __m256i vK = _mm256_setr_epi32((int) 0x229C08B7u, (int) 0x1721C301u, (int) 0x1CBE79B1u, (int) 0xEF93FDEDu,
                                             (int) 0x229C08B7u, (int) 0x1721C301u, (int) 0x1CBE79B1u, (int) 0xEF93FDEDu);
        const __m256i vM      = _mm256_set1_epi32((int) 0x87878787u);
        const __m256i idx_hi0 = _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2);
        const __m256i idx_lo0 = _mm256_setr_epi32(1, 1, 1, 2, 2, 2, 3, 3);
        const __m256i shl0    = _mm256_setr_epi32(10, 20, 30, 8, 18, 28, 6, 16);
        const __m256i shr0    = _mm256_setr_epi32(22, 12, 2, 24, 14, 4, 26, 16);
        const __m256i idx_hi1 = _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5);
        const __m256i idx_lo1 = _mm256_setr_epi32(3, 4, 4, 4, 5, 5, 5, 5);
        const __m256i shl1    = _mm256_setr_epi32(26, 4, 14, 24, 2, 12, 22, 0);
        const __m256i shr1    = _mm256_setr_epi32(6, 28, 18, 8, 30, 20, 10, 32);
        const __m256i idx_g3  = _mm256_setr_epi32(2, 3, 4, 5, 6, 7, 7, 7);
        for (int grp = 0; grp < 4; ++grp) {
            __m256i vw;
            if (grp == 0) {
                const __m128i lo = _mm_alignr_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(tile_ptr)),
                                                   _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile_ptr + 64)), 12);
                const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile_ptr + 12));
                vw               = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            } else if (grp == 1) {
                vw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(tile_ptr + 16));
            } else if (grp == 2) {
                vw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(tile_ptr + 36));
            } else {
                vw = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(tile_ptr + 48)),
                                                 idx_g3);
            }
            const __m256i vx0 = _mm256_or_si256(_mm256_sllv_epi32(_mm256_permutevar8x32_epi32(vw, idx_hi0), shl0),
                                                _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(vw, idx_lo0), shr0));
            const __m256i p0  = _mm256_mullo_epi32(vx0, vK);
            const __m256i y0  = _mm256_and_si256(p0, vM);
            qrows[2 * grp]    = _mm256_add_epi32(p0, _mm256_add_epi32(y0, _mm256_slli_epi32(y0, 4)));

            const __m256i vx1   = _mm256_or_si256(_mm256_sllv_epi32(_mm256_permutevar8x32_epi32(vw, idx_hi1), shl1),
                                                  _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(vw, idx_lo1), shr1));
            const __m256i p1    = _mm256_mullo_epi32(vx1, vK);
            const __m256i y1    = _mm256_and_si256(p1, vM);
            qrows[2 * grp + 1]  = _mm256_add_epi32(p1, _mm256_add_epi32(y1, _mm256_slli_epi32(y1, 4)));
        }
    } else if constexpr (Code == 2) {
        // t3: monolithic SyAv, kS=12, L=32, W=24 (96 bytes); period 8 steps = 3 words
        const __m256i vK = _mm256_setr_epi32((int) 0x229C08B7u, (int) 0x1721C301u, (int) 0x1CBE79B1u, (int) 0xEF93FDEDu,
                                             (int) 0x229C08B7u, (int) 0x1721C301u, (int) 0x1CBE79B1u, (int) 0xEF93FDEDu);
        const __m256i vM     = _mm256_set1_epi32((int) 0x87878787u);
        const __m256i idx_hi = _mm256_setr_epi32(0, 0, 1, 1, 1, 2, 2, 3);
        const __m256i idx_lo = _mm256_setr_epi32(1, 1, 2, 2, 2, 3, 3, 3);
        const __m256i shl    = _mm256_setr_epi32(12, 24, 4, 16, 28, 8, 20, 0);
        const __m256i shr    = _mm256_setr_epi32(20, 8, 28, 16, 4, 24, 12, 32);
        const __m128i w_lo   = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile_ptr));
        const __m128i w_hi   = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile_ptr + 80));
        for (int pair = 0; pair < 8; ++pair) {
            const __m128i v128 = (pair == 0)
                                     ? _mm_alignr_epi8(w_lo, w_hi, 12)
                                     : _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile_ptr + 4 * (3 * pair - 1)));
            const __m256i vw   = _mm256_broadcastsi128_si256(v128);
            const __m256i vx   = _mm256_or_si256(_mm256_sllv_epi32(_mm256_permutevar8x32_epi32(vw, idx_hi), shl),
                                                 _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(vw, idx_lo), shr));
            const __m256i p    = _mm256_mullo_epi32(vx, vK);
            const __m256i y    = _mm256_and_si256(p, vM);
            qrows[pair]        = _mm256_add_epi32(p, _mm256_add_epi32(y, _mm256_slli_epi32(y, 4)));
        }
    } else if constexpr (Code == 3) {
        // t3p5: Q2 (L=24, kS_c=6, W_c=12, 48 bytes; period 16 steps = 3 words) + f=2 (16 words at +48)
        const __m256i vK0 = _mm256_setr_epi32((int) 0xA4B0A0D3u, (int) 0x56A38BFBu, (int) 0x67BC822Du, (int) 0xED744423u,
                                              (int) 0xA4B0A0D3u, (int) 0x56A38BFBu, (int) 0x67BC822Du, (int) 0xED744423u);
        const __m256i v0F     = _mm256_set1_epi32(0x0F0F0F0F);
        const __m256i v03     = _mm256_set1_epi32(0x03030303);
        const __m256i idx_hi0 = _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 1, 1);
        const __m256i idx_lo0 = _mm256_setr_epi32(1, 1, 1, 2, 2, 2, 2, 2);
        const __m256i shl0    = _mm256_setr_epi32(14, 20, 26, 0, 6, 12, 18, 24);
        const __m256i shr0    = _mm256_setr_epi32(18, 12, 6, 32, 26, 20, 14, 8);
        const __m256i idx_hi1 = _mm256_setr_epi32(1, 2, 2, 2, 2, 2, 3, 3);
        const __m256i idx_lo1 = _mm256_setr_epi32(2, 3, 3, 3, 3, 3, 3, 3);
        const __m256i shl1    = _mm256_setr_epi32(30, 4, 10, 16, 22, 28, 2, 8);
        const __m256i shr1    = _mm256_setr_epi32(2, 28, 22, 16, 10, 4, 30, 24);
        const __m256i idx_f2  = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
        const __m256i sh_f2   = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        const __m128i w_lo    = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile_ptr));
        const __m128i w_hi    = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile_ptr + 32));
        const uint8_t * wf    = tile_ptr + 48;
        for (int grp = 0; grp < 4; ++grp) {
            const __m128i v128 = (grp == 0)
                                     ? _mm_alignr_epi8(w_lo, w_hi, 12)
                                     : _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile_ptr + 4 * (3 * grp - 1)));
            const __m256i vw   = _mm256_broadcastsi128_si256(v128);

            const __m256i vx0 = _mm256_srli_epi32(
                _mm256_or_si256(_mm256_sllv_epi32(_mm256_permutevar8x32_epi32(vw, idx_hi0), shl0),
                                _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(vw, idx_lo0), shr0)),
                8);
            const __m256i a0  = _mm256_mullo_epi32(vx0, vK0);
            const __m256i cv0 = _mm256_add_epi32(_mm256_and_si256(a0, v0F), _mm256_and_si256(_mm256_srli_epi32(a0, 4), v0F));
            const __m256i vf0 = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(
                                      _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(wf + 16 * grp))),
                                      idx_f2),
                                  sh_f2),
                v03);
            qrows[2 * grp] = _mm256_add_epi32(cv0, _mm256_slli_epi32(vf0, 2));

            const __m256i vx1 = _mm256_srli_epi32(
                _mm256_or_si256(_mm256_sllv_epi32(_mm256_permutevar8x32_epi32(vw, idx_hi1), shl1),
                                _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(vw, idx_lo1), shr1)),
                8);
            const __m256i a1  = _mm256_mullo_epi32(vx1, vK0);
            const __m256i cv1 = _mm256_add_epi32(_mm256_and_si256(a1, v0F), _mm256_and_si256(_mm256_srli_epi32(a1, 4), v0F));
            const __m256i vf1 = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(
                                      _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(wf + 16 * grp + 8))),
                                      idx_f2),
                                  sh_f2),
                v03);
            qrows[2 * grp + 1] = _mm256_add_epi32(cv1, _mm256_slli_epi32(vf1, 2));
        }
    } else {
        // t4 (4), t5 (5), t6 (6): Q3 (L=32, kS_c=8, W_c=16, 64 bytes) + f=2/3/4 at +64
        const __m256i vK0 = _mm256_setr_epi32((int) 0xA4B0A0D3u, (int) 0x56A38BFBu, (int) 0x67BC822Du, (int) 0xED744423u,
                                              (int) 0xA4B0A0D3u, (int) 0x56A38BFBu, (int) 0x67BC822Du, (int) 0xED744423u);
        const __m256i vK1 = _mm256_setr_epi32((int) 0xCA260199u, (int) 0xE0A3BAE7u, (int) 0x30541CA5u, (int) 0x6764AA37u,
                                              (int) 0xCA260199u, (int) 0xE0A3BAE7u, (int) 0x30541CA5u, (int) 0x6764AA37u);
        const __m256i v0F     = _mm256_set1_epi32(0x0F0F0F0F);
        const __m256i shuf_k8 = _mm256_setr_epi8(7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
                                                 7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7);
        const __m128i w_lo    = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile_ptr));
        const __m128i w_hi    = _mm_loadu_si128(reinterpret_cast<const __m128i *>(tile_ptr + 48));
        const uint8_t * wf    = tile_ptr + 64;

        const __m256i v03     = _mm256_set1_epi32(0x03030303);
        const __m256i idx_f2  = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
        const __m256i sh_f2   = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        const __m256i idx_t5a = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 0, 1);
        const __m256i sh_t5a  = _mm256_setr_epi32(0, 3, 0, 3, 0, 3, 6, 7);
        const __m256i m_t5a   = _mm256_setr_epi32(0x07070707, 0x07070707, 0x07070707, 0x07070707,
                                                  0x07070707, 0x07070707, 0x03030303, 0x01010101);
        const __m256i idx_t5b = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 1, 2);
        const __m256i sh_t5b  = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 4, 5);
        const __m256i m_t5b   = _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0x04040404, 0x06060606);
        const __m128i m0F_128 = _mm_set1_epi32(0x0F0F0F0F);
        (void) v03;
        (void) idx_f2;
        (void) sh_f2;
        (void) idx_t5a;
        (void) sh_t5a;
        (void) m_t5a;
        (void) idx_t5b;
        (void) sh_t5b;
        (void) m_t5b;
        (void) m0F_128;

        for (int pair = 0; pair < 8; ++pair) {
            const __m128i lo = (pair == 0)
                                   ? _mm_alignr_epi8(w_lo, w_hi, 12)
                                   : _mm_loadl_epi64(reinterpret_cast<const __m128i *>(tile_ptr + 4 * (2 * pair - 1)));
            const __m128i hi = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(tile_ptr + 4 * (2 * pair)));
            const __m256i vx = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1), shuf_k8);
            const __m256i a  = _mm256_mullo_epi32(vx, vK0);
            const __m256i b  = _mm256_mullo_epi32(vx, vK1);
            const __m256i cv = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_and_si256(a, v0F), _mm256_and_si256(_mm256_srli_epi32(a, 4), v0F)),
                _mm256_and_si256(b, v0F));

            if constexpr (Code == 4) {
                const __m256i vf = _mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_permutevar8x32_epi32(
                                          _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(wf + 8 * pair))),
                                          idx_f2),
                                      sh_f2),
                    v03);
                qrows[pair] = _mm256_add_epi32(cv, _mm256_slli_epi32(vf, 2));
            } else if constexpr (Code == 5) {
                const __m128i u128 = (pair < 7)
                                         ? _mm_loadu_si128(reinterpret_cast<const __m128i *>(wf + 12 * pair))
                                         : _mm_srli_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wf + 80)), 4);
                const __m256i u256 = _mm256_broadcastsi128_si256(u128);
                const __m256i va   = _mm256_and_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(u256, idx_t5a), sh_t5a),
                                                      m_t5a);
                const __m256i vb   = _mm256_and_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(u256, idx_t5b), sh_t5b),
                                                      m_t5b);
                const __m256i vf   = _mm256_or_si256(va, vb);
                qrows[pair]        = _mm256_add_epi32(_mm256_slli_epi32(cv, 2),
                                                      _mm256_sub_epi32(_mm256_slli_epi32(vf, 3), vf));
            } else {
                const __m128i u    = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wf + 16 * pair));
                const __m128i u_lo = _mm_and_si128(u, m0F_128);
                const __m128i u_hi = _mm_and_si128(_mm_srli_epi32(u, 4), m0F_128);
                const __m256i vf   = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi32(u_lo, u_hi)),
                                                             _mm_unpackhi_epi32(u_lo, u_hi), 1);
                qrows[pair]        = _mm256_add_epi32(_mm256_slli_epi32(cv, 2),
                                                      _mm256_add_epi32(_mm256_slli_epi32(vf, 1), vf));
            }
        }
    }
}

#if defined(Q4_CPU_CC_AVXVNNI)
K_VNNI2 static __m256i fitq_dpbusd_a2(__m256i acc, __m256i u, __m256i a) {
    return _mm256_dpbusd_avx_epi32(acc, u, a);
}
#endif

// Exact int32 accumulation of 2 rows (u: 32 uint8) against broadcast activation (a: 2x16 int8).
// SmallQ=true (t3p5, t4): q <= 57, direct maddubs never saturates.
// SmallQ=false (non-VNNI): bias-shifted (u ^ 0x80) = u - 128 -> |s8| <= 128, 2*128*127 = 32512 <= 32767, exact!
template <bool Vnni, bool SmallQ>
static K_INL __m256i fitq_acc_pair_avx2(__m256i acc, __m256i u, __m256i a, __m256i v80, __m256i ones16) {
#if defined(Q4_CPU_CC_AVXVNNI)
    if constexpr (Vnni) {
        (void) v80;
        (void) ones16;
        return fitq_dpbusd_a2(acc, u, a);
    } else
#endif
    if constexpr (SmallQ) {
        (void) v80;
        const __m256i p16 = _mm256_maddubs_epi16(u, a);
        return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
    } else {
        const __m256i vs  = _mm256_xor_si256(u, v80);
        const __m256i vu  = _mm256_abs_epi8(vs);
        const __m256i vas = _mm256_sign_epi8(a, vs);
        const __m256i p16 = _mm256_maddubs_epi16(vu, vas);
        return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
    }
}

static K_INL void fitq_store_pair_avx2(__m256i acc, int32_t bias, int32_t * out) {
    const __m256i s1 = _mm256_hadd_epi32(acc, acc);
    const __m256i s2 = _mm256_hadd_epi32(s1, s1);
    out[0]           = _mm256_cvtsi256_si32(s2) + bias;
    out[1]           = _mm256_extract_epi32(s2, 4) + bias;
}

// The scalar stages are kept for h < 4. At h = 4 one vector holds four low values and their four high partners.
// swapped - v has u - w in its upper half, which is the half selected below. At h >= 8 each vector holds eight
// independent butterflies, so the same add and subtract operations as the scalar loop apply lane by lane.
static K_INL void fwht_blocks_avx2(float * s, int32_t n, int32_t block) {
    for (int32_t b0 = 0; b0 + block <= n; b0 += block) {
        float * const v = s + b0;
        for (int32_t h = 1; h < block; h <<= 1) {
            if (h < 4) {
                for (int32_t i0 = 0; i0 < block; i0 += 2 * h) {
                    float * const lo = v + i0;
                    float * const hi = v + i0 + h;
                    for (int32_t j = 0; j < h; ++j) {
                        const float u = lo[j];
                        const float w = hi[j];
                        lo[j]         = u + w;
                        hi[j]         = u - w;
                    }
                }
                continue;
            }
            if (h == 4) {
                for (int32_t i0 = 0; i0 < block; i0 += 8) {
                    float * const lo  = v + i0;
                    const __m256  x   = _mm256_loadu_ps(lo);
                    const __m256  sw  = _mm256_permute2f128_ps(x, x, 0x01);
                    const __m256  sum = _mm256_add_ps(x, sw);
                    const __m256  dif = _mm256_sub_ps(sw, x);
                    _mm256_storeu_ps(lo, _mm256_blend_ps(sum, dif, 0xF0));
                }
                continue;
            }
            for (int32_t i0 = 0; i0 < block; i0 += 2 * h) {
                float * const lo = v + i0;
                float * const hi = v + i0 + h;
                for (int32_t j = 0; j < h; j += 8) {
                    const __m256 u = _mm256_loadu_ps(lo + j);
                    const __m256 w = _mm256_loadu_ps(hi + j);
                    _mm256_storeu_ps(lo + j, _mm256_add_ps(u, w));
                    _mm256_storeu_ps(hi + j, _mm256_sub_ps(u, w));
                }
            }
        }
    }
}

// Pack two vectors of eight rounded int32 values into sixteen int8 values in their original order. The first packs
// arrange each 128-bit lane as eight consecutive values; the second packs duplicate each half, and unpacklo_epi64
// keeps the first eight bytes of each half. Values have already been clamped to [-127, 127].
static K_INL __m128i fitq_pack16_avx2(__m256i a, __m256i b) {
    const __m256i idx_lo = _mm256_setr_epi32(0, 1, 2, 3, 0, 1, 2, 3);
    const __m256i idx_hi = _mm256_setr_epi32(4, 5, 6, 7, 4, 5, 6, 7);
    const __m256i b_lo   = _mm256_permutevar8x32_epi32(b, idx_lo);
    const __m256i a_hi   = _mm256_permutevar8x32_epi32(a, idx_hi);
    const __m256i x      = _mm256_blend_epi32(a, b_lo, 0xF0);
    const __m256i y      = _mm256_blend_epi32(a_hi, b, 0xF0);
    const __m256i p16    = _mm256_packs_epi32(x, y);
    const __m256i p8     = _mm256_packs_epi16(p16, p16);
    return _mm_unpacklo_epi64(_mm256_castsi256_si128(p8), _mm256_extracti128_si256(p8, 1));
}

static K_INL __m256i fitq_round8_avx2(__m256 x, __m256 inv_s, __m256i lo, __m256i hi) {
    const __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(x, inv_s));
    return _mm256_min_epi32(_mm256_max_epi32(q, lo), hi);
}

// Round and clamp exactly as quant_row's clamp_i8. The vector path uses the same MXCSR rounding mode as rint and cvtps;
// the tail uses the same conversion instruction, so both paths have identical tie behavior.
static void fitq_quant_a8_avx2(const float * s, int32_t n, float inv_s, int8_t * q, int32_t * sum_out) {
    const __m256  vinv = _mm256_set1_ps(inv_s);
    const __m256i vlo  = _mm256_set1_epi32(-127);
    const __m256i vhi  = _mm256_set1_epi32(127);
    __m256i       sums = _mm256_setzero_si256();
    int32_t       i = 0, tail = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i a = fitq_round8_avx2(_mm256_loadu_ps(s + i), vinv, vlo, vhi);
        const __m256i b = fitq_round8_avx2(_mm256_loadu_ps(s + i + 8), vinv, vlo, vhi);
        sums            = _mm256_add_epi32(sums, a);
        sums            = _mm256_add_epi32(sums, b);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(q + i), fitq_pack16_avx2(a, b));
    }
    for (; i < n; ++i) {
        const __m128 v  = _mm_set_ss(s[i] * inv_s);
        int32_t      qi = _mm_cvtsi128_si32(_mm_cvtps_epi32(v));
        if (qi < -127) {
            qi = -127;
        } else if (qi > 127) {
            qi = 127;
        }
        q[i] = (int8_t) qi;
        tail += qi;
    }
    __m128i h = _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
    h         = _mm_hadd_epi32(h, h);
    h         = _mm_hadd_epi32(h, h);
    *sum_out  = _mm_cvtsi128_si32(h) + tail;
}

static void fitq_fp16_scale_avx2(const uint16_t * s, float * y, int32_t n, float scale) {
    const __m256 vscale = _mm256_set1_ps(scale);
    int32_t      i      = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(s + i));
        const __m256  v = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(vscale, v));
    }
    for (; i < n; ++i) {
        y[i] = scale * k_fp16(s[i]);
    }
}

// Eight lanes of q4x_expf. Every scalar operation has a vector counterpart here, including the explicit FMAs and the
// integer exponent construction. Special values are computed as zero in the main path and selected afterwards, so no
// NaN or infinity reaches the integer conversions.
static K_INL __m256 fitq_exp8_avx2(__m256 x) {
    const __m256 zero    = _mm256_setzero_ps();
    const __m256 one     = _mm256_set1_ps(1.0f);
    const __m256 sign    = _mm256_set1_ps(-0.0f);
    const __m256 isnan   = _mm256_cmp_ps(x, x, _CMP_NEQ_UQ);
    const __m256 hi_mask = _mm256_cmp_ps(x, _mm256_set1_ps(0x1.62e42ep+6f), _CMP_GT_OQ);
    const __m256 lo_mask = _mm256_cmp_ps(x, _mm256_set1_ps(-0x1.9fe368p+6f), _CMP_LT_OQ);
    const __m256 special = _mm256_or_ps(_mm256_or_ps(isnan, hi_mask), lo_mask);
    const __m256 x0      = _mm256_blendv_ps(x, zero, special);

    const __m256 shift = _mm256_set1_ps(0x1.8p+23f);
    const __m256 t     = _mm256_fmadd_ps(x0, _mm256_set1_ps(0x1.715476p+0f), shift);
    const __m256 fn    = _mm256_sub_ps(t, shift);
    const __m256 nf    = _mm256_xor_ps(fn, sign);
    const __m256 r_hi  = _mm256_fmadd_ps(nf, _mm256_set1_ps(0x1.62e4p-1f), x0);
    const __m256 q     = _mm256_mul_ps(fn, _mm256_set1_ps(0x1.7f7cp-20f));
    const __m256 r     = _mm256_sub_ps(r_hi, q);
    const __m256 bv    = _mm256_sub_ps(r, r_hi);
    const __m256 nq    = _mm256_xor_ps(q, sign);
    const __m256 r_err = _mm256_add_ps(_mm256_sub_ps(r_hi, _mm256_sub_ps(r, bv)),
                                       _mm256_sub_ps(nq, bv));

    __m256 c = _mm256_set1_ps(0x1.6a236ep-10f);
    c        = _mm256_fmadd_ps(c, r, _mm256_set1_ps(0x1.123a5ap-7f));
    c        = _mm256_fmadd_ps(c, r, _mm256_set1_ps(0x1.5558f4p-5f));
    c        = _mm256_fmadd_ps(c, r, _mm256_set1_ps(0x1.55549p-3f));
    c        = _mm256_fmadd_ps(c, r, _mm256_set1_ps(0x1.fffffcp-2f));
    const __m256 r2   = _mm256_mul_ps(r, r);
    const __m256 s_hi = _mm256_add_ps(one, r);
    const __m256 s_lo = _mm256_add_ps(_mm256_sub_ps(one, s_hi), r);
    const __m256 lo0  = _mm256_fmadd_ps(fn, _mm256_set1_ps(-0x1.1cf79ap-36f), r_err);
    const __m256 lo   = _mm256_add_ps(_mm256_fmadd_ps(r2, c, lo0), s_lo);
    const __m256 y    = _mm256_add_ps(s_hi, lo);

    const __m256i n       = _mm256_cvttps_epi32(fn);
    const __m256i ybits   = _mm256_castps_si256(y);
    const __m256  normal  = _mm256_castsi256_ps(_mm256_add_epi32(ybits, _mm256_slli_epi32(n, 23)));
    const __m256i sub_n   = _mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(64)), 23);
    const __m256  sub     = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_add_epi32(ybits, sub_n)),
                                          _mm256_set1_ps(0x1p-64f));
    const __m256i submask = _mm256_cmpgt_epi32(_mm256_set1_epi32(-125), n);
    __m256        out     = _mm256_blendv_ps(normal, sub, _mm256_castsi256_ps(submask));
    const __m256  inf     = _mm256_castsi256_ps(_mm256_set1_epi32(0x7f800000));
    out                   = _mm256_blendv_ps(out, inf, hi_mask);
    out                   = _mm256_blendv_ps(out, zero, lo_mask);
    out                   = _mm256_blendv_ps(out, _mm256_add_ps(x, x), isnan);
    return out;
}

static void fitq_swiglu8_avx2(const float * gate, const float * up, float * out, int32_t n) {
    const __m256 one  = _mm256_set1_ps(1.0f);
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int32_t i = 0; i + 8 <= n; i += 8) {
        const __m256 g = _mm256_loadu_ps(gate + i);
        const __m256 u = _mm256_loadu_ps(up + i);
        const __m256 e = fitq_exp8_avx2(_mm256_xor_ps(g, sign));
        const __m256 s = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(s, u));
    }
}

template <int8_t Code, bool Vnni>
static K_INL void fitq_strip_avx2_1_impl(const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                         const int32_t * xsum, int32_t * acc_out) {
    constexpr int    kW[7]    = {16, 20, 24, 28, 32, 40, 48};
    constexpr bool   SmallQ   = (!Vnni && (Code == 3 || Code == 4));
    constexpr bool   add_bias = (!Vnni && !SmallQ);
    constexpr size_t tstride  = (Code >= 0) ? (size_t) kW[Code >= 0 ? Code : 0] * 4 : 0;
    const int64_t    tiles_k  = K / 16;
    const __m256i    v80      = _mm256_set1_epi8((char) 0x80u);
    const __m256i    ones16   = _mm256_set1_epi16(1);

    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    __m256i a4 = _mm256_setzero_si256();
    __m256i a5 = _mm256_setzero_si256();
    __m256i a6 = _mm256_setzero_si256();
    __m256i a7 = _mm256_setzero_si256();

    for (int64_t tc = 0; tc < tiles_k; ++tc) {
        __m256i qrows[8];
        if constexpr (Code < 0) {
            for (int p = 0; p < 8; ++p) {
                const __m128i lo = _mm_loadu_si128(
                    reinterpret_cast<const __m128i *>(strip_data + (size_t) (2 * p + 0) * (size_t) K + (size_t) tc * 16));
                const __m128i hi = _mm_loadu_si128(
                    reinterpret_cast<const __m128i *>(strip_data + (size_t) (2 * p + 1) * (size_t) K + (size_t) tc * 16));
                qrows[p] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            }
        } else {
            fitq_decode_tile_avx2<Code>(strip_data + (size_t) tc * tstride, qrows);
        }
        const __m256i va0 = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i *>(a_q + tc * 16)));
        a0 = fitq_acc_pair_avx2<Vnni, SmallQ>(a0, qrows[0], va0, v80, ones16);
        a1 = fitq_acc_pair_avx2<Vnni, SmallQ>(a1, qrows[1], va0, v80, ones16);
        a2 = fitq_acc_pair_avx2<Vnni, SmallQ>(a2, qrows[2], va0, v80, ones16);
        a3 = fitq_acc_pair_avx2<Vnni, SmallQ>(a3, qrows[3], va0, v80, ones16);
        a4 = fitq_acc_pair_avx2<Vnni, SmallQ>(a4, qrows[4], va0, v80, ones16);
        a5 = fitq_acc_pair_avx2<Vnni, SmallQ>(a5, qrows[5], va0, v80, ones16);
        a6 = fitq_acc_pair_avx2<Vnni, SmallQ>(a6, qrows[6], va0, v80, ones16);
        a7 = fitq_acc_pair_avx2<Vnni, SmallQ>(a7, qrows[7], va0, v80, ones16);
    }
    const int32_t b0 = add_bias ? 128 * xsum[0] : 0;
    fitq_store_pair_avx2(a0, b0, acc_out + 0);
    fitq_store_pair_avx2(a1, b0, acc_out + 2);
    fitq_store_pair_avx2(a2, b0, acc_out + 4);
    fitq_store_pair_avx2(a3, b0, acc_out + 6);
    fitq_store_pair_avx2(a4, b0, acc_out + 8);
    fitq_store_pair_avx2(a5, b0, acc_out + 10);
    fitq_store_pair_avx2(a6, b0, acc_out + 12);
    fitq_store_pair_avx2(a7, b0, acc_out + 14);
}

template <int8_t Code, bool Vnni>
static K_INL void fitq_strip_avx2_n_impl(const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                         const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    constexpr int    kW[7]    = {16, 20, 24, 28, 32, 40, 48};
    constexpr bool   SmallQ   = (!Vnni && (Code == 3 || Code == 4));
    constexpr bool   add_bias = (!Vnni && !SmallQ);
    constexpr size_t tstride  = (Code >= 0) ? (size_t) kW[Code >= 0 ? Code : 0] * 4 : 0;
    const int64_t    tiles_k  = K / 16;
    const __m256i    v80      = _mm256_set1_epi8((char) 0x80u);
    const __m256i    ones16   = _mm256_set1_epi16(1);

    // Decode one tile for two tokens at a time. The partial sums stay in an aligned stack array rather than becoming
    // 64 live YMM accumulators on a 16-YMM CPU. Each update loads and stores one partial, keeping the register working
    // set to the decoded rows, one activation row and one accumulator.
    constexpr int64_t TB = 2;
    for (int64_t t0 = 0; t0 < nt; t0 += TB) {
        const int64_t tn = (nt - t0) < TB ? (nt - t0) : TB;
        alignas(32) __m256i partial[TB][8];
        for (int64_t t = 0; t < tn; ++t) {
            for (int p = 0; p < 8; ++p) {
                partial[t][p] = _mm256_setzero_si256();
            }
        }
        for (int64_t tc = 0; tc < tiles_k; ++tc) {
            __m256i qrows[8];
            if constexpr (Code < 0) {
                for (int p = 0; p < 8; ++p) {
                    const __m128i lo = _mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(strip_data + (size_t) (2 * p + 0) * (size_t) K + (size_t) tc * 16));
                    const __m128i hi = _mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(strip_data + (size_t) (2 * p + 1) * (size_t) K + (size_t) tc * 16));
                    qrows[p] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                }
            } else {
                fitq_decode_tile_avx2<Code>(strip_data + (size_t) tc * tstride, qrows);
            }
            for (int64_t t = 0; t < tn; ++t) {
                const __m256i va = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(a_q + (t0 + t) * K + tc * 16)));
                for (int p = 0; p < 8; ++p) {
                    partial[t][p] = fitq_acc_pair_avx2<Vnni, SmallQ>(partial[t][p], qrows[p], va, v80, ones16);
                }
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            const int32_t bt = add_bias ? 128 * xsum[t0 + t] : 0;
            for (int p = 0; p < 8; ++p) {
                fitq_store_pair_avx2(partial[t][p], bt, acc_out + (t0 + t) * 16 + 2 * p);
            }
        }
    }
}

template <int8_t Code>
static K_NOINL void fitq_strip_avx2_1(const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                      const int32_t * xsum, int32_t * acc_out) {
    fitq_strip_avx2_1_impl<Code, false>(strip_data, K, a_q, xsum, acc_out);
}

template <int8_t Code>
static K_NOINL void fitq_strip_avx2_n(const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                      const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    fitq_strip_avx2_n_impl<Code, false>(strip_data, K, a_q, xsum, nt, acc_out);
}

static void fitq_strip_avx2(int8_t code, const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                            const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    if (nt == 1) {
        switch (code) {
            case -1: fitq_strip_avx2_1<-1>(strip_data, K, a_q, xsum, acc_out); return;
            case 0:  fitq_strip_avx2_1<0>(strip_data, K, a_q, xsum, acc_out); return;
            case 1:  fitq_strip_avx2_1<1>(strip_data, K, a_q, xsum, acc_out); return;
            case 2:  fitq_strip_avx2_1<2>(strip_data, K, a_q, xsum, acc_out); return;
            case 3:  fitq_strip_avx2_1<3>(strip_data, K, a_q, xsum, acc_out); return;
            case 4:  fitq_strip_avx2_1<4>(strip_data, K, a_q, xsum, acc_out); return;
            case 5:  fitq_strip_avx2_1<5>(strip_data, K, a_q, xsum, acc_out); return;
            default: fitq_strip_avx2_1<6>(strip_data, K, a_q, xsum, acc_out); return;
        }
    }
    switch (code) {
        case -1: fitq_strip_avx2_n<-1>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 0:  fitq_strip_avx2_n<0>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 1:  fitq_strip_avx2_n<1>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 2:  fitq_strip_avx2_n<2>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 3:  fitq_strip_avx2_n<3>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 4:  fitq_strip_avx2_n<4>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 5:  fitq_strip_avx2_n<5>(strip_data, K, a_q, xsum, nt, acc_out); return;
        default: fitq_strip_avx2_n<6>(strip_data, K, a_q, xsum, nt, acc_out); return;
    }
}

#if defined(Q4_CPU_CC_AVXVNNI)
template <int8_t Code>
K_VNNI2_ENTRY static void fitq_strip_avxvnni_1(const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                               const int32_t * xsum, int32_t * acc_out) {
    fitq_strip_avx2_1_impl<Code, true>(strip_data, K, a_q, xsum, acc_out);
}

template <int8_t Code>
K_VNNI2_ENTRY static void fitq_strip_avxvnni_n(const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                               const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    fitq_strip_avx2_n_impl<Code, true>(strip_data, K, a_q, xsum, nt, acc_out);
}

static void fitq_strip_avxvnni(int8_t code, const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                               const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    if (nt == 1) {
        switch (code) {
            case -1: fitq_strip_avxvnni_1<-1>(strip_data, K, a_q, xsum, acc_out); return;
            case 0:  fitq_strip_avxvnni_1<0>(strip_data, K, a_q, xsum, acc_out); return;
            case 1:  fitq_strip_avxvnni_1<1>(strip_data, K, a_q, xsum, acc_out); return;
            case 2:  fitq_strip_avxvnni_1<2>(strip_data, K, a_q, xsum, acc_out); return;
            case 3:  fitq_strip_avxvnni_1<3>(strip_data, K, a_q, xsum, acc_out); return;
            case 4:  fitq_strip_avxvnni_1<4>(strip_data, K, a_q, xsum, acc_out); return;
            case 5:  fitq_strip_avxvnni_1<5>(strip_data, K, a_q, xsum, acc_out); return;
            default: fitq_strip_avxvnni_1<6>(strip_data, K, a_q, xsum, acc_out); return;
        }
    }
    switch (code) {
        case -1: fitq_strip_avxvnni_n<-1>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 0:  fitq_strip_avxvnni_n<0>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 1:  fitq_strip_avxvnni_n<1>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 2:  fitq_strip_avxvnni_n<2>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 3:  fitq_strip_avxvnni_n<3>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 4:  fitq_strip_avxvnni_n<4>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 5:  fitq_strip_avxvnni_n<5>(strip_data, K, a_q, xsum, nt, acc_out); return;
        default: fitq_strip_avxvnni_n<6>(strip_data, K, a_q, xsum, nt, acc_out); return;
    }
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// activation quantizers: the bytes of the generic ones (act_format in q4_cpu_kernels.h). x * id is rounded by
// vcvtps2dq to the nearest integer, ties to even, as the generic lane's 1.5 * 2^23 addition does for |v| <= 127.

K_INL float yquiet_nan() {
    const uint32_t bits = 0x7FC00000u;
    float          f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// the scale d of a block and the multiplier id; false: every q of the block is 0
template <int B> K_INL bool yquant_scale(const float * x, float & d, float & id) {
    // |x| as integers: the order of the floats, with infinity and then the NaNs above every finite value
    const __m256i mag = _mm256_set1_epi32(0x7FFFFFFF);
    __m256i       m0  = _mm256_setzero_si256();
    __m256i       m1  = _mm256_setzero_si256();
    for (int j = 0; j < B; j += 16) {
        m0 = _mm256_max_epu32(m0, _mm256_and_si256(ld256(x + j), mag));
        m1 = _mm256_max_epu32(m1, _mm256_and_si256(ld256(x + j + 8), mag));
    }
    m0                 = _mm256_max_epu32(m0, m1);
    __m128i m          = _mm_max_epu32(_mm256_castsi256_si128(m0), _mm256_extracti128_si256(m0, 1));
    m                  = _mm_max_epu32(m, _mm_shuffle_epi32(m, 0x4E));
    m                  = _mm_max_epu32(m, _mm_shuffle_epi32(m, 0xB1));
    const uint32_t top = (uint32_t) _mm_cvtsi128_si32(m);
    if (top > 0x7F7FFFFFu) {  // above FLT_MAX: NaN or infinity
        d = yquiet_nan();
        return false;
    }
    float amax;
    std::memcpy(&amax, &top, 4);
    if (!(amax >= k_act_tiny)) {
        d = 0.0f;
        return false;
    }
    d  = amax / 127.0f;
    id = 127.0f / amax;
    return true;
}

// 32 values into q; the result holds the int32 sums of each 4 of them
K_INL __m256i yquant32(const float * x, __m256 id, int8_t * q) {
    __m256i i[4];
    for (int k = 0; k < 4; ++k) {
        i[k] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 8 * k), id));
    }
    // the two packs work per 128-bit half: dwords 0, 4, 1, 5, 2, 6, 3, 7 of the result are in order
    const __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(i[0], i[1]), _mm256_packs_epi32(i[2], i[3]));
    const __m256i v = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(q), v);
    return _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), v), _mm256_set1_epi16(1));
}

void yquant_q8_32(const float * x, int64_t n, int8_t * q, float * d, int16_t * s) {
    for (int64_t b = 0; b < n / 32; ++b) {
        float id;
        if (!yquant_scale<32>(x + 32 * b, d[b], id)) {
            std::memset(q + 32 * b, 0, 32);
            s[b] = 0;
            continue;
        }
        s[b] = (int16_t) hsum_i32(yquant32(x + 32 * b, _mm256_set1_ps(id), q + 32 * b));
    }
}

void yquant_q8_256(const float * x, int64_t n, int8_t * q, float * d, int16_t * s) {
    for (int64_t b = 0; b < n / 256; ++b) {
        const float * xb = x + 256 * b;
        int8_t *      qb = q + 256 * b;
        int16_t *     sb = s + 16 * b;
        float         id;
        if (!yquant_scale<256>(xb, d[b], id)) {
            std::memset(qb, 0, 256);
            std::memset(sb, 0, 32);
            continue;
        }
        const __m256 vid = _mm256_set1_ps(id);
        for (int h = 0; h < 2; ++h) {
            __m256i p[4];  // register c, 128-bit half l: the four partial sums of group 2 c + l
            for (int c = 0; c < 4; ++c) {
                p[c] = yquant32(xb + 128 * h + 32 * c, vid, qb + 128 * h + 32 * c);
            }
            const __m256i g = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
            // groups 0, 2, 4, 6 in the low half and 1, 3, 5, 7 in the high one
            const __m128i lo = _mm256_castsi256_si128(g);
            const __m128i hi = _mm256_extracti128_si256(g, 1);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(sb + 8 * h),
                             _mm_packs_epi32(_mm_unpacklo_epi32(lo, hi), _mm_unpackhi_epi32(lo, hi)));
        }
    }
}

}  // namespace

#endif  // Q4_CPU_AVX2_KERNELS

void register_avx2(kernel_table & t, const cpu_features & f, char * extras, size_t extras_size) {
    (void) t;
    (void) f;
    if (extras != nullptr && extras_size > 0) {
        extras[0] = 0;
    }
#if defined(Q4_CPU_AVX2_KERNELS)
    t.type[wt::F32]     = {fdot<0>, fgemm<0>};
    t.type[wt::F16]     = {fdot<1>, fgemm<1>};
    t.type[wt::BF16]    = {fdot<2>, fgemm<2>};
    t.type[wt::Q4_0]    = {dot32<t_q4_0>, gemm32<t_q4_0>};
    t.type[wt::Q8_0]    = {dot32<t_q8_0>, gemm32<t_q8_0>};
    t.type[wt::Q5_1]    = {dot32<t_q5_1>, gemm32<t_q5_1>};
    t.type[wt::IQ4_NL]  = {dot32<t_iq4_nl>, gemm32<t_iq4_nl>};
    t.type[wt::Q3_K]    = {dot256<t_q3_K>, gemm256_q3_K_multirow};
    t.type[wt::Q4_K]    = {dot256<t_q4_K>, gemm256<t_q4_K>};
    t.type[wt::Q5_K]    = {dot256<t_q5_K>, gemm256<t_q5_K>};
    t.type[wt::Q6_K]    = {dot256<t_q6_K>, gemm256<t_q6_K>};
    t.type[wt::IQ4_XS]  = {dot256<t_iq4_xs>, gemm256<t_iq4_xs>};
    t.type[wt::IQ3_XXS] = {dot256<t_iq3_xxs>, gemm256<t_iq3_xxs>};
    t.type[wt::IQ3_S]   = {dot256<t_iq3_s>, gemm256<t_iq3_s>};
    t.type[wt::IQ2_XXS] = {dot256<t_iq2_xxs>, gemm256<t_iq2_xxs>};
    t.type[wt::IQ2_XS]  = {dot256<t_iq2_xs>, gemm256<t_iq2_xs>};
    t.type[wt::IQ2_S]   = {dot256<t_iq2_s>, gemm256<t_iq2_s>};
    t.type[wt::IQ1_S]   = {dot256<t_iq1_s>, gemm256<t_iq1_s>};
    t.type[wt::IQ1_M]   = {dot256<t_iq1_m>, gemm256<t_iq1_m>};
    t.fitq_strip        = fitq_strip_avx2;
    t.fitq_fwht         = fwht_blocks_avx2;
    t.fitq_quant_a8     = fitq_quant_a8_avx2;
    t.quant[(int) act_format::q8_32]  = yquant_q8_32;
    t.quant[(int) act_format::q8_256] = yquant_q8_256;
    if (f.f16c) {
        t.fitq_fp16_scale = fitq_fp16_scale_avx2;
    }
    if (f.fma) {
        t.fitq_swiglu8 = fitq_swiglu8_avx2;
    }
#if defined(Q4_CPU_CC_AVXVNNI)
    if (f.avxvnni) {
        t.fitq_strip = fitq_strip_avxvnni;
        if (extras != nullptr && extras_size > 4) {
            std::memcpy(extras, "vnni", 5);
        }
    }
#endif
#endif
}

}  // namespace cpu
}  // namespace q4
