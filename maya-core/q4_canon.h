// Project Maya - Maya-Core
//
// q4_canon.h - the canonical reduction orders of the GPU kernels, computed on the CPU (docs/maya-core/GPU_DESIGN.md,
// section 5.3). A canonical GPU kernel gives exactly these bits at every sub-group width (16, 32, 64), on every
// backend and in the CPU emulation; the kernel tests compare against these functions bit for bit (class B), and the
// GPU backend's CPU lane computes expert rows with them, so an expert gives the same bits wherever it runs.
//
//   q4c_sum16(v)              the 16-lane butterfly of q4_sum16 (q4_gpu.h): XOR distances 8, 4, 2, 1, that is
//                             (((v0+v8)+(v4+v12))+((v2+v10)+(v6+v14))) + (((v1+v9)+(v5+v13))+((v3+v11)+(v7+v15)))
//   q4c_block_sum16(v, nt)    q4_block_sum16<NT>: q4c_sum16 per 16 threads, then lane l adds the group sums l,
//                             l + 16, ... in ascending order (lanes past the last group start from +0), q4c_sum16
//   q4c_seg_len(k)            Lr: the largest power of two <= 32 with 16*Lr <= k (at least 1)
//   q4c_dot16(a, b, k)        the canonical dot product: lane l of 16 runs one fma chain over the segments
//                             s = l, l + 16, ... of Lr values each (in increasing order), then q4c_sum16
//   q4c_vsum16(a, k)          the canonical sum of k values: q4c_dot16 with ones (fma(a, 1, acc) rounds as acc + a)
//   q4c_gemv_row(type, row, x, k)   one weight row in its GGUF blocks: q4::dequantize_row, then q4c_dot16
//
// Each GPU package writes the CPU twins of its own kernels from these (tests/maya-core/gpu/q4c_<family>.h). Header
// only; the fma is q4x_fma (q4_exact.h), correctly rounded on every compiler. Build with -ffp-contract=off (or MSVC
// /fp:precise): the additions here must stay separate roundings.

#pragma once

#include "q4_exact.h"
#include "q4_quant.h"

#include <cstddef>
#include <cstdint>
#include <vector>

// v[0..15] summed in the order of q4_sum16
inline float q4c_sum16(const float * v) {
    float a[8], b[4];
    for (int i = 0; i < 8; ++i) {
        a[i] = v[i] + v[i + 8];  // xor 8
    }
    for (int i = 0; i < 4; ++i) {
        b[i] = a[i] + a[i + 4];  // xor 4
    }
    const float c0 = b[0] + b[2];  // xor 2
    const float c1 = b[1] + b[3];
    return c0 + c1;  // xor 1
}

// v[0..nt-1] (one value per thread of a work-group of nt threads, nt a multiple of 64, at most 1024) summed in the
// order of q4_block_sum16<nt>
inline float q4c_block_sum16(const float * v, int nt) {
    const int ng = nt / 16;
    float     red[64];
    for (int g = 0; g < ng; ++g) {
        red[g] = q4c_sum16(v + 16 * g);
    }
    float s[16];
    for (int l = 0; l < 16; ++l) {
        s[l] = l < ng ? red[l] : 0.0f;
        for (int g = l + 16; g < ng; g += 16) {
            s[l] += red[g];
        }
    }
    return q4c_sum16(s);
}

// the segment length of the canonical dot product of k values (q4_seg_len of q4_gpu.h)
inline int q4c_seg_len(int64_t k) {
    int l = 32;
    while (l > 1 && (int64_t) l * 16 > k) {
        l >>= 1;
    }
    return l;
}

// the 16 lane accumulators of the canonical dot product of a[0..k) and b[0..k) (before the final q4c_sum16)
inline void q4c_dot16_lanes(const float * a, const float * b, int64_t k, float acc[16]) {
    const int64_t lr = q4c_seg_len(k);
    for (int l = 0; l < 16; ++l) {
        float s = 0.0f;
        for (int64_t seg = l; seg * lr < k; seg += 16) {
            const int64_t e1 = seg * lr + lr < k ? seg * lr + lr : k;
            for (int64_t e = seg * lr; e < e1; ++e) {
                s = q4x_fma(a[e], b[e], s);
            }
        }
        acc[l] = s;
    }
}

// the canonical dot product of a[0..k) and b[0..k)
inline float q4c_dot16(const float * a, const float * b, int64_t k) {
    float acc[16];
    q4c_dot16_lanes(a, b, k, acc);
    return q4c_sum16(acc);
}

// the canonical sum of a[0..k)
inline float q4c_vsum16(const float * a, int64_t k) {
    const int64_t lr = q4c_seg_len(k);
    float         acc[16];
    for (int l = 0; l < 16; ++l) {
        float s = 0.0f;
        for (int64_t seg = l; seg * lr < k; seg += 16) {
            const int64_t e1 = seg * lr + lr < k ? seg * lr + lr : k;
            for (int64_t e = seg * lr; e < e1; ++e) {
                s = s + a[e];
            }
        }
        acc[l] = s;
    }
    return q4c_sum16(acc);
}

// the canonical dot product of one stored row (k values of ggml type `type`, its GGUF blocks) with x[0..k): the row
// decoded by q4::dequantize_row (bit-exact with the GPU decoders), then q4c_dot16. Throws q4::error for a type
// dequantize_row cannot read or a k that is not a whole number of blocks.
inline float q4c_gemv_row(uint32_t type, const void * row, const float * x, int64_t k) {
    thread_local std::vector<float> w;
    if ((int64_t) w.size() < k) {
        w.resize((size_t) k);
    }
    q4::dequantize_row(type, row, w.data(), k);
    return q4c_dot16(w.data(), x, k);
}

// y[r] = q4c_gemv_row of rows r = 0 .. n_out-1 (row r at rows + r*row_bytes) with x
inline void q4c_gemv(uint32_t type, const void * rows, uint64_t row_bytes, int64_t n_out, const float * x, int64_t k,
                     float * y) {
    for (int64_t r = 0; r < n_out; ++r) {
        y[r] = q4c_gemv_row(type, (const uint8_t *) rows + (uint64_t) r * row_bytes, x, k);
    }
}
