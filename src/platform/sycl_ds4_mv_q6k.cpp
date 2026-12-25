// src/platform/sycl_ds4_mv_q6k.cpp - Intel GPUs: iq::mv()'s one-column Q6_K product in the vector API, the SAME sums.
//
// A decoded token's dense products on DeepSeek at Maya-XS (the attention's wq_a, wq_b, wo_a, wo_b and wkv, the
// indexer's wq_b) are Q6_K weights over quantized activations, one column.  The launcher's kernels for them are a
// warp a row, their byte products the compatibility layer's software form; here a thread takes a row and its thirty-two
// lanes dot the block's bytes on the card's own dp4a - the form of the GLM engine's product (sycl_glm_mv_q6k.cpp)
// without the activation's rearrangement: the weights are read in frames where they lie (sycl_q6k_frame.hpp) and the
// activation's quantized bytes and scales as they are.  Eight sums a sub-block and the chain over the blocks are the
// launcher's, so the product is its bit for bit, whichever of its forms ran.  No state and no second launch.
//
// The jobs of a call go in one launch, a thread a job and row; eight jobs a launch at most (the Arc's limit on a
// kernel's arguments).  The door (mv_q6k) is asked in iq::mv() under the Intel build's guard and marks the jobs it
// took; MAYA_DS4_INTEL_MV_Q6K is read there.  Compiled only by the Intel targets (CMakeLists.txt, MAYA_ENABLE_SYCL).
//
// Alone on an Arc Pro B60, back to back behind other work and the weights cold in memory, rows x inputs, the
// launcher's -> this (us); tests/ds4_gguf_test.cu (test_mv_q6k_door) holds the bits:
//   32768 x 1280   240.3 -> 125.0       5120 x 8192    156.2 ->  86.7
//   1024 x 4096, eight jobs in one call  137.2 -> 103.3
//    4096 x 1280    36.0 ->  17.4       1280 x 5120     29.3 ->  15.6
//     512 x 5120    15.2 ->  11.9
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "ds4_iq.cuh"
#include "maya_ds4_sycl.h"
#include "sycl_q6k_frame.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>

namespace maya::sycl_compat::ds4 {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using maya::ds4::gguf::iq::MvJob;
using maya::ds4::gguf::iq::kQ6_K;
using q6k_frame::exact;
using q6k_frame::kBlockBytes;
using q6k_frame::kFrame;
using q6k_frame::words;

template <int N>
MAYA_ALWAYS_INLINE simd<float, N> rounded(simd<float, N> product) {
    return product + 0.0f;
}

MAYA_ALWAYS_INLINE simd<int, 8> hsum(simd<int, 32> v) {
    simd<int, 16> a = v.select<16, 2>(0) + v.select<16, 2>(1);
    return a.select<8, 2>(0) + a.select<8, 2>(1);
}

template <int Q>
MAYA_ALWAYS_INLINE void step(simd<float, 32>& acc, const uint8_t* row, const int8_t* xq, const float* xd, int b,
                             const uint8_t* end) {
    const uint8_t* blk = row + (size_t) b * kBlockBytes;
    const uint8_t* frame = (const uint8_t*) ((uintptr_t) blk & ~(uintptr_t) 31);
    const int r = (int) (blk - frame), k = r >> 2, half = (r & 2) != 0;
    simd<int, 32> f0, f1;
    if (blk + kFrame > end) {
        exact(frame, r, f0, f1);
    } else {
        f0 = esimd::block_load<int, 32>((const int*) frame, esimd::properties{esimd::alignment<32>});
        f1 = esimd::block_load<int, 32>((const int*) (frame + 128), esimd::properties{esimd::alignment<32>});
    }
    simd<int, 32> g0, g1;
    switch (k) {
        case 0: words<0>(f0, f1, half, g0, g1); break;
        case 1: words<1>(f0, f1, half, g0, g1); break;
        case 2: words<2>(f0, f1, half, g0, g1); break;
        case 3: words<3>(f0, f1, half, g0, g1); break;
        case 4: words<4>(f0, f1, half, g0, g1); break;
        case 5: words<5>(f0, f1, half, g0, g1); break;
        case 6: words<6>(f0, f1, half, g0, g1); break;
        default: words<7>(f0, f1, half, g0, g1); break;
    }
    simd<int, 32> vs;
    vs.select<8, 1>(0) = g1.select<8, 1>(0);
    vs.select<8, 1>(8) = g1.select<8, 1>(0) >> 2;
    vs.select<8, 1>(16) = g1.select<8, 1>(8);
    vs.select<8, 1>(24) = g1.select<8, 1>(8) >> 2;
    simd<int, 32> ql = (g0 & 0x0f0f0f0f) | ((vs << 4) & 0x30303030);
    simd<int, 32> qh = ((g0 >> 4) & 0x0f0f0f0f) | (vs & 0x30303030);
    simd<int, 32> qa, qb;
    qa.select<16, 1>(0) = ql.select<16, 1>(0);
    qa.select<16, 1>(16) = qh.select<16, 1>(0);
    qb.select<16, 1>(0) = ql.select<16, 1>(16);
    qb.select<16, 1>(16) = qh.select<16, 1>(16);
    const simd<int, 32> x0 = esimd::block_load<int, 32>((const int*) (xq + (size_t) 256 * b),
                                                       esimd::properties{esimd::alignment<32>});
    const simd<int, 32> x1 = esimd::block_load<int, 32>((const int*) (xq + (size_t) 256 * b + 128),
                                                       esimd::properties{esimd::alignment<32>});
    const simd<int, 32> zero = 0, ones = 0x01010101;
    simd<int, 8> p0 = hsum(esimd::dp4a<int>(zero, qa, x0)) + hsum(esimd::dp4a<int>(zero, ones, x0)) * -32;
    simd<int, 8> p1 = hsum(esimd::dp4a<int>(zero, qb, x1)) + hsum(esimd::dp4a<int>(zero, ones, x1)) * -32;
    const int w16 = g1[16], w17 = g1[17], w18 = g1[18], w19 = g1[19];
    simd<int, 4> c00, c01, c10, c11;
    c00[0] = (int) (int8_t) w16;
    c00[1] = (int) (int8_t) (w16 >> 16);
    c00[2] = (int) (int8_t) w17;
    c00[3] = (int) (int8_t) (w17 >> 16);
    c01[0] = (int) (int8_t) (w16 >> 8);
    c01[1] = (int) (int8_t) (w16 >> 24);
    c01[2] = (int) (int8_t) (w17 >> 8);
    c01[3] = (int) (int8_t) (w17 >> 24);
    c10[0] = (int) (int8_t) w18;
    c10[1] = (int) (int8_t) (w18 >> 16);
    c10[2] = (int) (int8_t) w19;
    c10[3] = (int) (int8_t) (w19 >> 16);
    c11[0] = (int) (int8_t) (w18 >> 8);
    c11[1] = (int) (int8_t) (w18 >> 24);
    c11[2] = (int) (int8_t) (w19 >> 8);
    c11[3] = (int) (int8_t) (w19 >> 24);
    const simd<int, 4> i0 = c00 * p0.select<4, 2>(0) + c01 * p0.select<4, 2>(1);
    const simd<int, 4> i1 = c10 * p1.select<4, 2>(0) + c11 * p1.select<4, 2>(1);
    const float d = __half2float(__ushort_as_half((unsigned short) (g1[20] & 0xffff)));
    simd<float, 8> xd8 = esimd::block_load<float, 8>(xd + (size_t) 8 * b, esimd::properties{esimd::alignment<32>});
    acc.select<4, 1>(8 * Q) =
        xd8.select<4, 1>(0) * rounded(d * esimd::convert<float>(i0)) + acc.select<4, 1>(8 * Q);
    acc.select<4, 1>(8 * Q + 4) =
        xd8.select<4, 1>(4) * rounded(d * esimd::convert<float>(i1)) + acc.select<4, 1>(8 * Q + 4);
}

MAYA_ALWAYS_INLINE void chain(simd<float, 32>& acc, const uint8_t* row, const int8_t* xq, const float* xd, int nb,
                              const uint8_t* end) {
    int b = 0;
    for (; b + 3 < nb; b += 4) {
        step<0>(acc, row, xq, xd, b, end);
        step<1>(acc, row, xq, xd, b + 1, end);
        step<2>(acc, row, xq, xd, b + 2, end);
        step<3>(acc, row, xq, xd, b + 3, end);
    }
    for (; b < nb; ++b) {
        switch (b & 3) {
            case 0: step<0>(acc, row, xq, xd, b, end); break;
            case 1: step<1>(acc, row, xq, xd, b, end); break;
            case 2: step<2>(acc, row, xq, xd, b, end); break;
            default: step<3>(acc, row, xq, xd, b, end); break;
        }
    }
}

MAYA_ALWAYS_INLINE void finish(simd<float, 32> acc, const MvJob& J, int index) {
    simd<float, 16> a16 = acc.select<16, 1>(0) + acc.select<16, 1>(16);
    simd<float, 8> b8 = a16.select<8, 1>(0) + a16.select<8, 1>(8);
    simd<float, 4> c4 = b8.select<4, 1>(0) + b8.select<4, 1>(4);
    const simd<float, 2> e2 = c4.select<2, 1>(0) + c4.select<2, 1>(2);
    const float total = e2[0] + e2[1];
    const float scaled = J.alpha * total + 0.0f;
    J.y[index] = scaled + (J.bias != nullptr ? J.bias[index] : 0.0f);
}

MAYA_ALWAYS_INLINE void row_dot(const MvJob& J, int index) {
    const int nb = J.k / 256;
    const uint8_t* row = J.w + (size_t) index * J.ld;
    const uint8_t* end = J.w + (size_t) (J.n - 1) * J.ld + (size_t) nb * kBlockBytes;
    simd<float, 32> acc = 0.0f;
    chain(acc, row, J.xq, J.xd, nb, end);
    finish(acc, J, index);
}

// the job as the kernel takes it: a block is 256 weights and the activation's blocks are read in aligned loads
bool serves(const MvJob& J) {
    return J.type == kQ6_K && J.ncol == 1 && J.n > 0 && J.k > 0 && (J.k & 255) == 0 && J.w != nullptr &&
           J.xq != nullptr && J.xd != nullptr && J.y != nullptr && ((uintptr_t) J.xq & 31) == 0 &&
           ((uintptr_t) J.xd & 31) == 0;
}

// (tests) the launches the door made so far: a call that never reached it is told by them
std::atomic<long> g_launches{0};

}  // namespace

// iq::mv()'s one-column Q6_K jobs through the kernel above, eight a launch: each job it took is marked in taken, the
// others stay with the caller - also those of a launch that failed
void mv_q6k(const MvJob* jobs, int n, bool* taken, cudaStream_t s) {
    int served[64], count = 0;
    for (int i = 0; i < n && i < 64; ++i)
        if (serves(jobs[i])) served[count++] = i;
    try {
        sycl::queue& q = maya::sycl_compat::queue_of(s);
        for (int at = 0; at < count; at += 8) {
            const int in = std::min(8, count - at);
            MvJob J[8];
            int rows = 0;
            for (int j = 0; j < in; ++j) {
                J[j] = jobs[served[at + j]];
                rows = std::max(rows, J[j].n);
            }
            if (in == 1) {
                const MvJob A = J[0];
                q.parallel_for(sycl::range<1>((size_t) rows),
                               [=](sycl::id<1> id) [[intel::sycl_explicit_simd]] { row_dot(A, (int) id[0]); });
            } else {
                q.parallel_for(sycl::range<2>((size_t) in, (size_t) rows), [=](sycl::id<2> id) [[intel::sycl_explicit_simd]] {
                    const int j = (int) id[0], index = (int) id[1];
                    if (index < J[j].n) row_dot(J[j], index);
                });
            }
            for (int j = 0; j < in; ++j) taken[served[at + j]] = true;
            g_launches.fetch_add(1, std::memory_order_relaxed);
        }
    } catch (const sycl::exception& x) {
        std::fprintf(stderr, "maya (Intel): iq::mv()'s Q6_K product in the vector API failed to launch (%s) - its own "
                             "kernels run for what is left\n",
                     x.what());
    }
}

long mv_q6k_launches() { return g_launches.load(std::memory_order_relaxed); }

}  // namespace maya::sycl_compat::ds4
