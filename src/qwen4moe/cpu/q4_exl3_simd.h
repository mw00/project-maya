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

}  // namespace cpu
}  // namespace q4
