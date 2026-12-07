// Project Maya - qwen4moe
//
// cpu/q4_exl3_simd.h - the EXL3 products of the CPU's vector lanes (q4_exl3.h, docs/qwen4moe/EXL3.md 2-4): the
// AVX-512 and AVX2 kernels of q4_exl3_avx512.cpp and q4_exl3_avx2.cpp, each compiled with its own flags and run only
// where the CPU has them (q4_exl3.cpp picks one from the reference's lane).
//
// A kernel computes the raw sums yr[t][o] = sum_i Wq[i][o] xh[t][i] of the output tile columns [nb0, nb1) (the input
// and output transforms are q4_exl3.cpp's). It decodes a tile's 256 positions 16 (or 8) at a time in the bitstream's
// order - the words of each position's window picked from the tile's words in registers, the codebook computed - and
// keeps one sum per position and column of x across the tile column's tiles: position t multiplies the input of its
// row. At the end each output column adds its 16 positions. Its sums are not the scalar path's bit for bit (another
// order, fused multiply-adds); the tests hold them to a tolerance.
#pragma once

#include <cstdint>

namespace q4 {
namespace cpu {

// where position t of a tile of K bits a weight lies and goes
struct exl3_layout {
    int32_t i0[256], i1[256], sh[256];  // its state: ((w[i0] << 32 | w[i1]) >> sh) & 0xffff, sh 0 .. 31
    int32_t row[256], col[256];         // element (row = input, col = output) of the tile
    int32_t col_pos[16][16];            // the positions of each column, in position order
};

const exl3_layout & exl3_layout_of(int K);  // K 1 .. 8 (q4_exl3.cpp)

// the input transform xh = H(x * suh) and the output one y = H(yr) * svh over n values (blocks of 128), bit for bit
// the scalar path's (the same butterflies in the same order; yr is overwritten)
void exl3_in_avx512(const float * x, const uint16_t * suh, int64_t n, float * xh);
void exl3_out_avx512(float * yr, const uint16_t * svh, int64_t n, float * y);
void exl3_in_avx2(const float * x, const uint16_t * suh, int64_t n, float * xh);
void exl3_out_avx2(float * yr, const uint16_t * svh, int64_t n, float * y);

void exl3_cols_avx512(const exl3_layout & L, const uint8_t * trellis, int K, int cb, int64_t n_in, int64_t n_out,
                      const float * xh, int64_t T, int64_t nb0, int64_t nb1, float * yr);
void exl3_cols_avx2(const exl3_layout & L, const uint8_t * trellis, int K, int cb, int64_t n_in, int64_t n_out,
                    const float * xh, int64_t T, int64_t nb0, int64_t nb1, float * yr);

// Fused single-expert K=4 MUL1 MoE block on AVX-512: gathers T rows from h_x[tok_ids[t]], computes
// SwiGLU(gate(x), up(x)) -> down -> scales by wts[t] -> packs FP16 directly into out_f16[t * n_embd].
void exl3_moe_expert_k4_mul1_avx512(const uint8_t * gate_tr, const uint16_t * gate_suh, const uint16_t * gate_svh,
                                    const uint8_t * up_tr, const uint16_t * up_suh, const uint16_t * up_svh,
                                    const uint8_t * down_tr, const uint16_t * down_suh, const uint16_t * down_svh,
                                    int64_t n_embd, int64_t n_ff, int64_t T, const float * h_x,
                                    const int32_t * tok_ids, const float * wts, uint16_t * out_f16);

// Fine-grained column-strip K=4 MUL1 AVX-512 primitives for multi-core hybrid MoE prefill:
void exl3_in_gather_avx512(const float * h_x, const int32_t * tok_ids, const uint16_t * suh, int64_t n_in, int64_t T,
                           float * xh);
void exl3_k4_mul1_strip_out_avx512(const uint8_t * trellis, const uint16_t * svh, int64_t n_in, int64_t n_out,
                                   const float * xh, int64_t T, int64_t nb0, int64_t nb1, float * y_out);
void exl3_swiglu_in_avx512(const float * g_in, const float * u_in, const uint16_t * down_suh, int64_t n_ff, int64_t T,
                           float * xh_down);
void exl3_k4_mul1_down_strip_f16_avx512(const uint8_t * trellis, const uint16_t * svh, int64_t n_in, int64_t n_out,
                                        const float * xh, int64_t T, int64_t nb0, int64_t nb1, const float * wts,
                                        uint16_t * out_f16);

// Zero-allocation tile/chunk AVX-512 primitives for low-latency CPU RPC MoE decode:
void exl3_in_chunk128_avx512(const float * x128, const uint16_t * suh128, float * xh128);
void exl3_k4_mul1_raw_avx512(const uint8_t * trellis, int64_t n_in, int64_t n_out, const float * xh, int64_t T,
                             int64_t nb0, int64_t nb1, float * yr);
void exl3_gu_swiglu_chunk128_avx512(const float * yr_g128, const uint16_t * g_svh128, const float * yr_u128,
                                    const uint16_t * u_svh128, const uint16_t * d_suh128, float * xh_d128);
void exl3_down_out_chunk128_avx512(const float * yr_d128, const uint16_t * d_svh128, float wt, bool first,
                                   float * out128);

}  // namespace cpu
}  // namespace q4
