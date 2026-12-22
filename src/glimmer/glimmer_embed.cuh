#pragma once
// src/glimmer/glimmer_embed.cuh - input rows from the token embedding table in GPU memory.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::glimmer::kernels {

// The formats k_embed_rows reads: BF16, Q4_K, Q6_K.
inline bool embed_type_ok(int ggml_type) { return ggml_type == 30 || ggml_type == 12 || ggml_type == 14; }

namespace embed {
__device__ __forceinline__ float half_at(const uint8_t* p) {
    const unsigned short b = *reinterpret_cast<const unsigned short*>(p);
    return __half2float(*reinterpret_cast<const __half*>(&b));
}

// Value i of a 256-value block, rounded as strata::quant::dequant_row does it (no fused multiply-add).
__device__ __forceinline__ float value(int type, const uint8_t* row, int blk, int i) {
    if (type == 12) {                                        // d, dmin, scales[12], qs[128]
        const uint8_t* x = row + blk * 144;
        const uint8_t* s = x + 4;
        const int j = i >> 5;
        const int sc = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
        const int mn = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
        const uint8_t b = x[16 + (i >> 6) * 32 + (i & 31)];
        const float q = static_cast<float>((i & 32) ? b >> 4 : b & 15);
        return __fsub_rn(__fmul_rn(__fmul_rn(half_at(x), static_cast<float>(sc)), q), __fmul_rn(half_at(x + 2), static_cast<float>(mn)));
    }
    if (type == 14) {                                        // ql[128], qh[64], scales[16], d
        const uint8_t* x = row + blk * 210;
        const int n = i >> 7, l = i & 31, part = (i >> 5) & 3;
        const uint8_t lo = x[n * 64 + (part & 1) * 32 + l], hi = x[128 + n * 32 + l];
        const int q = ((part & 2) ? lo >> 4 : lo & 15) | (((hi >> (2 * part)) & 3) << 4);
        return __fmul_rn(__fmul_rn(half_at(x + 208), static_cast<float>(static_cast<int8_t>(x[192 + (i >> 4)]))), static_cast<float>(q - 32));
    }
    return __uint_as_float(static_cast<unsigned>(reinterpret_cast<const uint16_t*>(row)[blk * 256 + i]) << 16);
}
}  // namespace embed

// Grid: rows, block: 256. A row whose id is below 0 (a picture's) is left alone. eps < 0: no RMS norm.
__global__ void k_embed_rows(const uint8_t* __restrict__ table, int type, size_t row_bytes, int vocab, const int32_t* __restrict__ ids,
                             float* __restrict__ out, int H, float eps) {
    int id = ids[blockIdx.x];
    if (id < 0) return;
    if (id >= vocab) id = 0;
    const uint8_t* row = table + static_cast<size_t>(id) * row_bytes;
    float* o = out + static_cast<size_t>(blockIdx.x) * H;
    const int tid = static_cast<int>(threadIdx.x), nb = H / 256;
    double sum = 0.0;
    for (int b = 0; b < nb; ++b) {
        const float v = embed::value(type, row, b, tid);
        o[b * 256 + tid] = v;
        sum += static_cast<double>(v) * v;
    }
    if (eps < 0.0f) return;
    __shared__ double part[8];
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    if ((tid & 31) == 0) part[tid >> 5] = sum;
    __syncthreads();
    sum = 0.0;
    for (int w = 0; w < 8; ++w) sum += part[w];
    const float inv = 1.0f / sqrtf(static_cast<float>(sum / H) + eps);
    for (int b = 0; b < nb; ++b) o[b * 256 + tid] *= inv;
}

}  // namespace strata::glimmer::kernels
