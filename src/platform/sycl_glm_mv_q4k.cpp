// src/platform/sycl_glm_mv_q4k.cpp - Intel GPUs: mv()'s one-column Q4_K product in the vector API, the SAME sums.
//
// mv()'s kernel for Q4_K (mv_kernel_t<12>) is a warp a row: a lane takes dot_q4_K's step (lane & 15) of every second
// block, sums its blocks in order, and the warp adds the 32 lanes as its butterfly does (16, 8, 4, 2, 1).  Its byte
// products are the compatibility layer's software form - 314 thousand million four-byte products a second on an Arc Pro
// B60, where the card's own instruction gives 1190 to 2335 to a kernel written wholly in the vector API.  Here a thread
// takes a row and its thirty-two lanes stand for the warp's virtual lanes: two blocks of weights a round, the integer
// dots on dp4a, every float operation in dot_q4_K's order, the same butterfly at the end.  The activation's
// rearrangements (the words the low and the high nibbles pair with, each step's two scale halves and two sums of
// activation bytes) are made once a product by a small kernel in front (rearrange): 512 bytes a weight block, in a
// scratch a card.
//
// Bit for bit mv_kernel_t<12>'s, by the lane's slice and order and by one more rule: a product is the sum of itself
// and a written zero before the sum that takes it (rounded).  The build compiles without contraction, and the
// library's kernel comes out so; a kernel in the vector API does not - the card's compiler fused each product into
// the sum that took it, and about half the rows moved by one or two units of the last place.
//
// Alone on an Arc Pro B60, launches back to back, rows x inputs, mv_kernel_t<12> -> this (us):
//   2048 x 4096   26.0 -> 14.9       512 x 4096     7.7 ->  6.9       1536 x 4096   23.1 -> 13.8
//   16384 x 1536  71.5 -> 38.9       4096 x 16384  182.5 -> 128.9      4096 x 2048   25.9 -> 14.5
// (the shapes of GLM Maya-XS's dense Q4_K products; tests/sycl_mv_q4k_parity.cpp holds the bits).
//
// MAYA_GLM_INTEL_MV_Q4K=1 asks for it.  Off by default.  The door (mv_q4k) is asked in mv() in front of the launcher's
// kernel for the type (tools/intel_src_pass.py, LINE_PATCH) and takes a batch whose every job is one column over
// quantized activations with an even number of weight blocks; any other batch stays with mv_kernel_t<12>.
// mv_q4k_forced() is the door without the setting, for the test.  Compiled only by the Intel targets (CMakeLists.txt,
// MAYA_ENABLE_SYCL).
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "maya/kernels/glm_fast.hpp"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace maya::sycl_compat::glm {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using maya::kernels::glmf::MvJob;

constexpr int kQK = 256, kBlockBytes = 144, kSteps = 16, kMaxIn = 1 << 24;
constexpr size_t kRearrangedBlock = 512;   // a weight block's rearranged activation: 32 and 32 words, 16 and 16 scales, 16 and 16 sums

template <class R, class F>
void launch(sycl::queue& q, const char* name, R range, F f) {
    Prof& P = prof();
    if (!P.mode) {
        q.parallel_for(range, f);
        return;
    }
    const double t0 = Prof::now();
    const sycl::event e = q.parallel_for(range, f);
    const double t1 = Prof::now();
    if (P.mode >= 2) sycl::event(e).wait();
    P.add(name, t1 - t0, Prof::now() - t1);
}

template <int N>
simd<float, N> rounded(simd<float, N> product) {
    return product + 0.0f;
}

struct Rearranged {
    int* low;     // nb * 32: the words the low nibbles pair with, by the block's word
    int* high;    // nb * 32: the high nibbles'
    float* d0;    // nb * 16: each step's first activation scale
    float* d1;    // nb * 16: its second
    int* s0;      // nb * 16: the sum of the step's first eight activation bytes
    int* s1;      // nb * 16: of its second eight
};

Rearranged layout(uint8_t* p, int nb) {
    int* low = (int*) p;
    int* high = low + (size_t) nb * 32;
    float* d0 = (float*) (high + (size_t) nb * 32);
    float* d1 = d0 + nb * kSteps;
    int* s0 = (int*) (d1 + nb * kSteps);
    return {low, high, d0, d1, s0, s0 + nb * kSteps};
}

// dot_q4_K's activation halves, a work-item a weight block: block b's 8 q8_1 blocks
void rearrange(sycl::queue& q, const block_q8_1* x, int nb, const Rearranged& a, const int* skip) {
    launch(q, "(intel) mv Q4_K: the activation rearranged", nb, [=](sycl::id<1> i) {
        if (skip == nullptr || *skip == 0) {
            const int b = (int) i[0];
            const block_q8_1* xb = x + (size_t) 8 * b;
            for (int e = 0; e < 32; ++e) {
                std::memcpy(a.low + (size_t) b * 32 + e, xb[2 * (e / 8)].qs + 4 * (e % 8), 4);
                std::memcpy(a.high + (size_t) b * 32 + e, xb[2 * (e / 8) + 1].qs + 4 * (e % 8), 4);
            }
            for (int st = 0; st < kSteps; ++st) {
                const int r = st % 4;
                for (int h = 0; h < 2; ++h) {
                    const block_q8_1& c = xb[2 * (st / 4) + h];
                    int sum = 0;
                    for (int k = 0; k < 4; ++k) sum += (int) c.qs[4 * r + k] + (int) c.qs[16 + 4 * r + k];
                    (h ? a.d1 : a.d0)[(size_t) b * kSteps + st] = __low2float(c.ds);
                    (h ? a.s1 : a.s0)[(size_t) b * kSteps + st] = sum;
                }
            }
        }
    });
}

// a thread a row; lane l is step l & 15 of block 2j + (l >> 4), j ascending - row_dot's loop
void product(sycl::queue& q, const MvJob& J, const Rearranged& a, int nb, const int* skip) {
    const uint8_t* w = (const uint8_t*) J.w;
    const float alpha = J.alpha;
    const float* bias = J.bias;
    float* y = J.y;
    launch(q, "(intel) mv Q4_K: the product in the vector API", J.n_out, [=](sycl::id<1> i) [[intel::sycl_explicit_simd]] {
        if (skip == nullptr || *skip == 0) {
            const uint8_t* row = w + (size_t) i[0] * ((size_t) nb * kBlockBytes);
            simd<unsigned, 32> step = 0u;
#pragma unroll
            for (int k = 0; k < 32; ++k) step[k] = (unsigned) (k % kSteps);
            const simd<unsigned, 32> even_shift = (step & 4u) * 4u;
            const esimd::simd_mask<32> upper_subblocks = (step & 8u) != 0u;
            simd<float, 32> acc = 0.0f;
            for (int j = 0; j < nb / 2; ++j) {
                simd<int, 32> d1_0, d1_1;
                simd<unsigned, 32> wa, wb, wc;
                simd<float, 32> dv, dmv;
                const simd<float, 32> fd0 = esimd::block_load<float, 32>(a.d0 + (size_t) 32 * j);
                const simd<float, 32> fd1 = esimd::block_load<float, 32>(a.d1 + (size_t) 32 * j);
                const simd<int, 32> p20 = esimd::block_load<int, 32>(a.s0 + (size_t) 32 * j);
                const simd<int, 32> p21 = esimd::block_load<int, 32>(a.s1 + (size_t) 32 * j);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint8_t* b = row + (size_t) (2 * j + h) * kBlockBytes;
                    const simd<unsigned, 4> head = esimd::block_load<unsigned, 4>((const unsigned*) b);
                    const simd<int, 32> q4 = esimd::block_load<int, 32>((const int*) (b + 16));
                    const simd<int, 32> lo = q4 & 0x0f0f0f0f;
                    const simd<int, 32> hi = (q4 >> 4) & 0x0f0f0f0f;
                    simd<int, 32> gl = esimd::dp4a<int>(simd<int, 32>(0), lo,
                                                        esimd::block_load<int, 32>(a.low + (size_t) (2 * j + h) * 32));
                    simd<int, 32> gh = esimd::dp4a<int>(simd<int, 32>(0), hi,
                                                        esimd::block_load<int, 32>(a.high + (size_t) (2 * j + h) * 32));
                    simd<int, 16> a0, a1;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        a0.select<4, 1>(4 * c) = gl.select<4, 1>(8 * c) + gl.select<4, 1>(8 * c + 4);
                        a1.select<4, 1>(4 * c) = gh.select<4, 1>(8 * c) + gh.select<4, 1>(8 * c + 4);
                    }
                    d1_0.select<16, 1>(16 * h) = a0;
                    d1_1.select<16, 1>(16 * h) = a1;
                    wa.select<16, 1>(16 * h) = simd<unsigned, 16>(head[1]);
                    wb.select<16, 1>(16 * h) = simd<unsigned, 16>(head[2]);
                    wc.select<16, 1>(16 * h) = simd<unsigned, 16>(head[3]);
                    dv.select<16, 1>(16 * h) = simd<float, 16>(__half2float(__ushort_as_half((unsigned short) (head[0] & 0xFFFFu))));
                    dmv.select<16, 1>(16 * h) = simd<float, 16>(__half2float(__ushort_as_half((unsigned short) (head[0] >> 16))));
                }
                const simd<unsigned, 32> ba0 = (wa >> even_shift) & 0xFFu, bb0 = (wb >> even_shift) & 0xFFu,
                                         bc0 = (wc >> even_shift) & 0xFFu;
                const simd<unsigned, 32> ba1 = (wa >> (even_shift + 8u)) & 0xFFu, bb1 = (wb >> (even_shift + 8u)) & 0xFFu,
                                         bc1 = (wc >> (even_shift + 8u)) & 0xFFu;
                simd<unsigned, 32> sc0u = esimd::merge(((ba0 & 0xC0u) >> 2) | (bc0 & 0x0Fu), ba0 & 0x3Fu, upper_subblocks);
                simd<unsigned, 32> m0u = esimd::merge(((bb0 & 0xC0u) >> 2) | (bc0 >> 4), bb0 & 0x3Fu, upper_subblocks);
                simd<unsigned, 32> sc1u = esimd::merge(((ba1 & 0xC0u) >> 2) | (bc1 & 0x0Fu), ba1 & 0x3Fu, upper_subblocks);
                simd<unsigned, 32> m1u = esimd::merge(((bb1 & 0xC0u) >> 2) | (bc1 >> 4), bb1 & 0x3Fu, upper_subblocks);
                const simd<int, 32> sc0 = sc0u.bit_cast_view<int>(), m0 = m0u.bit_cast_view<int>();
                const simd<int, 32> sc1 = sc1u.bit_cast_view<int>(), m1 = m1u.bit_cast_view<int>();
                simd<float, 32> sd = 0.0f, sm = 0.0f;
                sd = sd + rounded(fd0 * esimd::convert<float>(d1_0 * sc0));
                sm = sm + rounded(fd0 * esimd::convert<float>(p20 * m0));
                sd = sd + rounded(fd1 * esimd::convert<float>(d1_1 * sc1));
                sm = sm + rounded(fd1 * esimd::convert<float>(p21 * m1));
                acc = acc + (rounded(dv * sd) - rounded(dmv * sm));
            }
            simd<float, 16> a = acc.select<16, 1>(0) + acc.select<16, 1>(16);
            simd<float, 8> b = a.select<8, 1>(0) + a.select<8, 1>(8);
            simd<float, 4> c = b.select<4, 1>(0) + b.select<4, 1>(4);
            const simd<float, 2> e = c.select<2, 1>(0) + c.select<2, 1>(2);
            const float total = e[0] + e[1];
            const float scaled = alpha * total + 0.0f;
            y[(size_t) i[0]] = scaled + (bias != nullptr ? bias[(size_t) i[0]] : 0.0f);
        }
    });
}

struct Scratch {
    uint8_t* base = nullptr;
    uint8_t* p = nullptr;
    size_t bytes = 0;
    cudaStream_t last = nullptr;
};
// A scratch a card: the rearranged activation lives in the current card's memory, and a card's stream reaches no other
// card's - on a layer split each part takes its own
Scratch& scratch() {
    static Scratch tab[8];
    int d = 0;
    cudaGetDevice(&d);
    return tab[d >= 0 && d < 8 ? d : 0];
}

int mode() {   // MAYA_GLM_INTEL_MV_Q4K: 0 off (default), 1 the vector API's kernel
    static const int m = [] {
        const char* e = std::getenv("MAYA_GLM_INTEL_MV_Q4K");
        return e != nullptr && std::atoi(e) != 0 ? 1 : 0;
    }();
    return m;
}

// the job as the kernels take it: one column, quantized activations, an even number of weight blocks
bool takes(const MvJob& J) {
    return J.ncol == 1 && J.w != nullptr && J.xq != nullptr && J.y != nullptr && J.n_out > 0 && J.n_in > 0 &&
           J.n_in <= kMaxIn && J.n_in % (2 * kQK) == 0;
}

bool run(const MvJob* jobs, int n, const int* skip, cudaStream_t s) {
    if (n <= 0) return false;
    int nb = 0;
    for (int i = 0; i < n; ++i) {
        if (!takes(jobs[i])) return false;
        nb = std::max(nb, jobs[i].n_in / kQK);
    }
    Scratch& sc = scratch();
    // (one scratch a card: a launch on another stream waits for the stream that used it last)
    if (sc.last != nullptr && sc.last != s) cudaStreamSynchronize(sc.last);
    const size_t bytes = (size_t) nb * kRearrangedBlock;
    if (sc.bytes < bytes) {
        if (sc.base != nullptr) {
            if (sc.last != nullptr) cudaStreamSynchronize(sc.last);
            cudaFree(sc.base);
            sc = Scratch{};
        }
        uint8_t* base = nullptr;
        if (cudaMalloc((void**) &base, bytes + 127) != cudaSuccess) {
            cudaGetLastError();
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                std::fprintf(stderr, "maya (Intel): no memory for the Q4_K product's rearranged activation (%.0f KB) - "
                                     "mv()'s own kernel runs\n",
                             (double) bytes / 1024.0);
            return false;
        }
        sc.base = base;
        sc.p = (uint8_t*) (((uintptr_t) base + 127) & ~(uintptr_t) 127);
        sc.bytes = bytes;
    }
    sc.last = s;
    sycl::queue& q = queue_of(s);
    try {
        for (int i = 0; i < n; ++i) {
            const int blocks = jobs[i].n_in / kQK;
            const Rearranged a = layout(sc.p, blocks);
            rearrange(q, (const block_q8_1*) jobs[i].xq, blocks, a, skip);
            product(q, jobs[i], a, blocks, skip);
        }
    } catch (const sycl::exception& x) {
        std::fprintf(stderr, "maya (Intel): the Q4_K product's launch failed (%s) - mv()'s own kernel runs\n", x.what());
        return false;
    }
    return true;
}

}  // namespace

// mv()'s Q4_K batch through the vector API's kernel; false: not taken - the caller launches mv_kernel_t<12>
// (tools/intel_src_pass.py, LINE_PATCH).  MAYA_GLM_INTEL_MV_Q4K, read once.
bool mv_q4k(const MvJob* jobs, int n, const int* skip, cudaStream_t s) {
    return mode() != 0 && run(jobs, n, skip, s);
}

// the door without its setting, for tests/sycl_mv_q4k_parity.cpp
bool mv_q4k_forced(const MvJob* jobs, int n, const int* skip, cudaStream_t s) {
    return run(jobs, n, skip, s);
}

}  // namespace maya::sycl_compat::glm
