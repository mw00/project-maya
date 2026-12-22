// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - nemochonk
//
// EXL3 routed experts: exllamav3's trellis quantisation (the format in include/maya/kernels/exl3.hpp), read by this
// engine as one more routed-expert tensor type. This header is the whole format: the type ids, the per-expert blob
// tools/nemochonk/pack_exl3.py writes, and the decode arithmetic, shared by the loader, the CPU reference (nc_ref),
// the GPU kernels (gpu/nc_exl3_gpu.cu) and the tests.
//
// A dense matrix can be the same thing (pack_exl3.py --dense exl3): a 2-D tensor ne = {n_in, n_out} of the same type
// id whose data is one blob. The loader keeps it (MAYA_NC_DENSE_EXL3 names the families that run natively) or decodes
// it to Q8_0 rows (nc_model.h: exl3_dense_q8_0). A matrix whose rows the engine wants in another order than the
// release's, in units smaller than a rotation block (the GDP mixer's attn_v), comes with an I32 tensor
// <name less .weight>.row_perm [n_out]: row_perm[o] is the engine's row of the blob's output o.
//
// The weight. A linear layer y = W x with n_in inputs and n_out outputs (n_in, n_out multiples of 128) is stored as
//   y = svh * H(Wi^T H(suh * x))
// with suh [n_in], svh [n_out] FP16 scale-and-sign vectors, H the orthonormal 128-point Sylvester Hadamard transform
// applied to each 128-block, and Wi [n_in][n_out] the inner matrix. Wi is cut into 16x16 tiles; a tile is a
// tail-biting trellis of 256 steps of K bits (16 K int16 words, read as 8 K little-endian uint32 words, MSB first).
// Step p's 16-bit state is the window ending at bit S(p) = (p + 1) K modulo 256 K, for a half-integer K = KA + 0.5
// (exllamav3 1.6's 1.5 / 2.5 / 3.5 bits) S(p) = floor((p + 1) 2 K / 2): steps of KA and KA + 1 bits alternating, even
// steps KA (exllamav3's dq8_half, the GPU kernels' frag8_half); its value is
//   (1024 + bytesum(state * 0x83DCD12D)) * fp16(0x1eee) + fp16(0xc931)  =  bytesum * NC_EXL3_C1 + NC_EXL3_C0
// (the "mul1" codebook, the only one read here). Step p sits at tile row (input) r, column (output) c with
//   p = (r & 1) | (r >> 3) << 1 | (c >> 3) << 2 | (r >> 1 & 3) << 3 | (c & 7) << 5.
// exllamav3 rounds each value to FP16; this engine keeps the exact product on every path (the difference is at most
// half an FP16 ulp, about 60 dB under the quantisation noise), so the CPU reference and the GPU agree.
//
// The type id. A GGUF tensor of an EXL3 expert set has ne = {n_in, n_out, n_expert} like every other expert tensor and
// the engine-internal type NC_EXL3_TYPE_BASE | hdr << 8 | k2 with k2 = 2 K (K 1..8, or 1.5 / 2.5 / 3.5) and hdr the
// per-row share of the scale vectors. row_bytes(type, n_in) = n_in k2 / 16 + hdr, so the usual
// expert_stride = row_bytes * n_out holds and placement, tiering, staging and the SSD reads need to know nothing
// more. The "rows" themselves are not addressable: an expert is one blob.
//
// The blob of one expert matrix (expert_stride bytes, 4-byte aligned):
//   [0, n_in n_out k2 / 16)   the trellis as exllamav3 stores it, [n_in / 16][n_out / 16][8 k2 int16]: tile
//                             (it, jt) = Wi[it*16 .. +16][jt*16 .. +16] at ((it * n_out / 16) + jt) * 16 k2 bytes
//   then 2 n_out bytes        svh, FP16
//   then 2 n_in bytes         suh, FP16
//   then zero padding to expert_stride.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// (host code only: the device kernels are gpu/nc_exl3_gpu.cu's own, the shared EXL3 decode core)
#define NC_EXL3_FN inline
#define NC_EXL3_CONSTEXPR inline constexpr

constexpr uint32_t NC_EXL3_TYPE_BASE = 0x4000u;      // ids 0x4000 .. 0x7fff: BASE | hdr << 8 | k2
constexpr uint32_t NC_EXL3_MUL1      = 0x83DCD12Du;
constexpr float    NC_EXL3_C1        = 1774.0f / 262144.0f;   // fp16(0x1eee)
constexpr float    NC_EXL3_C0        = -3.453125f;            // 1024 fp16(0x1eee) + fp16(0xc931)

NC_EXL3_CONSTEXPR bool nc_exl3_is(uint32_t type) { return (type & ~0x3FFFu) == NC_EXL3_TYPE_BASE; }
NC_EXL3_CONSTEXPR int  nc_exl3_k2(uint32_t type) { return (int) (type & 0xFFu); }
NC_EXL3_CONSTEXPR int  nc_exl3_hdr(uint32_t type) { return (int) ((type >> 8) & 0x3Fu); }
// Header bytes a row for an n_in x n_out matrix: the two scale vectors spread over the n_out rows.
NC_EXL3_CONSTEXPR int nc_exl3_hdr_for(int64_t n_in, int64_t n_out) {
    return (int) ((2 * n_out + 2 * n_in + n_out - 1) / n_out);
}
NC_EXL3_CONSTEXPR uint32_t nc_exl3_type(int k2, int64_t n_in, int64_t n_out) {
    return NC_EXL3_TYPE_BASE | ((uint32_t) nc_exl3_hdr_for(n_in, n_out) << 8) | (uint32_t) k2;
}
NC_EXL3_CONSTEXPR uint64_t nc_exl3_row_bytes(uint32_t type, int64_t n_in) {
    return (uint64_t) n_in * (uint64_t) nc_exl3_k2(type) / 16u + (uint64_t) nc_exl3_hdr(type);
}
NC_EXL3_CONSTEXPR uint64_t nc_exl3_trellis_bytes(uint32_t type, int64_t n_in, int64_t n_out) {
    return (uint64_t) n_in * (uint64_t) n_out * (uint64_t) nc_exl3_k2(type) / 16u;
}
NC_EXL3_CONSTEXPR uint64_t nc_exl3_svh_off(uint32_t type, int64_t n_in, int64_t n_out) {
    return nc_exl3_trellis_bytes(type, n_in, n_out);
}
NC_EXL3_CONSTEXPR uint64_t nc_exl3_suh_off(uint32_t type, int64_t n_in, int64_t n_out) {
    return nc_exl3_trellis_bytes(type, n_in, n_out) + 2u * (uint64_t) n_out;
}
// The bitrates this engine reads: K 1..8 (k2 even) and the half-integer 1.5 / 2.5 / 3.5 (k2 3, 5, 7: mul1 only, like
// exllamav3, whose only codebook is the one read here). A tile is 16 k2 bytes, so a half-integer tile is whole words.
NC_EXL3_CONSTEXPR bool nc_exl3_k2_ok(int k2) {
    return (k2 >= 2 && k2 <= 16 && (k2 & 1) == 0) || k2 == 3 || k2 == 5 || k2 == 7;
}
// True when this engine can run the type on a matrix of these sizes (nc_exl3_k2_ok, whole 128-blocks, a header
// that holds both scale vectors).
NC_EXL3_CONSTEXPR bool nc_exl3_dims_ok(uint32_t type, int64_t n_in, int64_t n_out) {
    return nc_exl3_is(type) && nc_exl3_k2_ok(nc_exl3_k2(type)) &&
           n_in > 0 && n_out > 0 && (n_in % 128) == 0 && (n_out % 128) == 0 &&
           nc_exl3_hdr(type) == nc_exl3_hdr_for(n_in, n_out);
}

// Step index of tile row (input) r, column (output) c.
NC_EXL3_CONSTEXPR int nc_exl3_step(int r, int c) {
    return (r & 1) | ((r >> 3) << 1) | ((c >> 3) << 2) | (((r >> 1) & 3) << 3) | ((c & 7) << 5);
}

// The 16-bit state of step p of a tile of 4 k2 uint32 words (k2 = 2 K; nc_exl3_k2_ok).
NC_EXL3_FN uint32_t nc_exl3_state_k2(const uint32_t * w, int k2, int p) {
    const int W  = 4 * k2;
    const int b1 = ((p + 1) * k2) / 2 + 128 * k2;  // S(p), one turn ahead so the window never starts below bit 0
    int       i1 = ((b1 - 1) >> 5) - W;            // 0 .. W - 1
    int       i0 = (b1 - 16) >> 5;                 // W - 1 .. 2 W - 1
    const int sh = ((((b1 - 1) >> 5) + 1) << 5) - b1;
    if (i0 >= W) { i0 -= W; }
    const uint64_t m = ((uint64_t) w[i0] << 32) | (uint64_t) w[i1];
    return (uint32_t) (m >> sh) & 0xFFFFu;
}

// The same for an integer K: a tile of 8 K uint32 words.
NC_EXL3_FN uint32_t nc_exl3_state(const uint32_t * w, int K, int p) { return nc_exl3_state_k2(w, 2 * K, p); }

// bytesum(state * mul1): the value is bytesum * NC_EXL3_C1 + NC_EXL3_C0.
NC_EXL3_FN uint32_t nc_exl3_bytesum(uint32_t state) {
    const uint32_t x = state * NC_EXL3_MUL1;
    const uint32_t y = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
    return (y + (y >> 16)) & 0x7FFu;
}

NC_EXL3_FN float nc_exl3_value(uint32_t state) {
    return (float) nc_exl3_bytesum(state) * NC_EXL3_C1 + NC_EXL3_C0;
}

// The tile (it, jt) of an expert blob: inputs it*16 .. +16, outputs jt*16 .. +16.
NC_EXL3_FN const uint32_t * nc_exl3_tile(const uint8_t * blob, int k2, int64_t n_out, int64_t it, int64_t jt) {
    return (const uint32_t *) (blob + ((uint64_t) it * (uint64_t) (n_out >> 4) + (uint64_t) jt) * (uint64_t) (16 * k2));
}

namespace nc {

// In-place orthonormal 128-point Hadamard transform (Sylvester order).
void exl3_had128(float * v);

// Inner-matrix column of output o: dst[i] = Wi[i][o], n_in values.
void exl3_inner_col(const uint8_t * blob, uint32_t type, int64_t n_in, int64_t n_out, int64_t o, float * dst);

// The scale vectors as float.
void exl3_scales(const uint8_t * blob, uint32_t type, int64_t n_in, int64_t n_out, float * suh, float * svh);

// xh[i] = H(suh * x): the input side of the product, n_in values. x and xh may not overlap.
void exl3_prep_x(const float * suh, const float * x, int64_t n_in, float * xh);

// Reference product for one 128-block of outputs: y[o0 .. o0 + 128) = svh * H(Wi^T xh). scratch: n_in floats.
void exl3_block_out(const uint8_t * blob, uint32_t type, int64_t n_in, int64_t n_out, int64_t o0, const float * svh,
                    const float * xh, float * scratch, float * y);

// The same for T inputs, each column decoded once: y[t * ys + c] = (svh * H(Wi^T xh[t]))[o0 + c], xh: [T][n_in].
// The sums of exl3_block_out, input by input. scratch: n_in floats.
void exl3_block_out_n(const uint8_t * blob, uint32_t type, int64_t n_in, int64_t n_out, int64_t o0, const float * svh,
                      const float * xh, int64_t T, float * scratch, float * y, int64_t ys);

// Whole reference product, T inputs: y[t * ys + o] = (W x[t * xs])[o]. Single-threaded.
void exl3_matmul_ref(const uint8_t * blob, uint32_t type, int64_t n_in, int64_t n_out, const float * x, int64_t xs,
                     int64_t T, float * y, int64_t ys);

// A part of a dense EXL3 matrix as a matrix of its own (a tensor-parallel card's share): the rotations are per
// 128-block on both sides, so whole 128-blocks of the outputs, or of the inputs, with their scales are a blob again.
struct exl3_part {
    std::vector<uint8_t> blob;
    uint32_t             type = 0;
    int64_t              n_in = 0, n_out = 0;
    std::vector<int32_t> row_perm;   // the part's rows of its outputs; empty: in order
};
// The engine's rows [ranges[2 i], + ranges[2 i + 1]) for i < n_ranges, numbered in that order (row_perm: the matrix's
// own permutation, or null).  False when those rows are not whole 128-blocks of the blob's outputs.
bool exl3_rows_part(const uint8_t * blob, uint32_t type, int64_t n_in, int64_t n_out, const int32_t * row_perm,
                    const int64_t * ranges, int n_ranges, exl3_part & out);
// The inputs [col0, col0 + n_cols), every output (row_perm stays the matrix's).  False when not whole 128-blocks.
bool exl3_cols_part(const uint8_t * blob, uint32_t type, int64_t n_in, int64_t n_out, int64_t col0, int64_t n_cols,
                    exl3_part & out);

// One row of float weights as GGUF Q8_0 blocks (n_in / 32 of them: d FP16, 32 int8), the way pack_exl3.py makes its
// Q8_0 matrices (exl3_format.q8_0: d = fp16(max |x| / 127), q = rint(x / d)) - so a dense EXL3 matrix decoded at load
// is the matrix a --dense q8_0 pack holds, up to the last bit of the decode's float sums.
void exl3_q8_0_row(const float * row, int64_t n_in, uint8_t * dst);

// The weight itself, one 128-block of outputs: rows[c * n_in + i] = W[o0 + c][i] = svh[o0 + c] suh[i] (H Wi H)[i][c],
// the GGUF row layout (suh, svh: exl3_scales). scratch: 128 n_in floats.
void exl3_block_rows(const uint8_t * blob, uint32_t type, int64_t n_in, int64_t n_out, int64_t o0, const float * suh,
                     const float * svh, float * scratch, float * rows);

}  // namespace nc
