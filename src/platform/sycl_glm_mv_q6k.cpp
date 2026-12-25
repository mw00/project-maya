// src/platform/sycl_glm_mv_q6k.cpp - Intel GPUs: mv()'s one-column Q6_K product in the vector API, the SAME sums.
//
// mv()'s kernel for Q6_K (mv_kernel_t<14>) is a warp a row: a lane takes dot_q6_K's step (lane) of every block, the
// blocks one after the other, and the warp adds the 32 lanes as its butterfly does (16, 8, 4, 2, 1).  A block is 210
// bytes and every lane reads its own two words and a scale byte out of it, 4 or 8 bytes from its neighbours' - and
// the byte products are the compatibility layer's software form.  Here a thread takes a row and its thirty-two lanes
// stand for the warp's virtual lanes: the block is read whole, the frame moved to the block's first byte (the frame
// is the 256 bytes from the 32-byte line the block starts in: a block starts at any even byte, so its words are one of
// eight word shifts and, or not, half a word on), the lane's word of low nibbles is the first one it holds, the high
// bits and the scales are given to the lanes that take them, the integer dots on dp4a, every float operation in
// dot_q6_K's order, the same butterfly at the end.  The activation's 32 words and 32 scales a block (the word the low
// and the high bits pair with, each step's two q8_1 blocks' scales) are made once a product by a small kernel in front
// (rearrange): 512 bytes a weight block, in a scratch a card.
//
// Bit for bit mv_kernel_t<14>'s, by the lane's slice and order and by one more rule: a product is the sum of itself
// and a written zero before the sum that takes it (rounded).  The build compiles without contraction, and the
// library's kernel comes out so; a kernel in the vector API does not.
//
// MAYA_GLM_INTEL_MV_Q6K=1 asks for it.  Off by default.  The door (mv_q6k) is asked in mv() in front of the launcher's
// kernel for the type (tools/intel_src_pass.py, LINE_PATCH) and takes a batch whose every job is one column over
// quantized activations with a multiple of 256 weights a row and at least kMvQ6kMinBytes of weights (the jobs of a
// batch that read one input share its rearrangement); any other batch stays with mv_kernel_t<14>.
// mv_q6k_forced() is the door without the setting, for the test.  Compiled only by the Intel targets (CMakeLists.txt,
// MAYA_ENABLE_SYCL).
//
// Alone on an Arc Pro B60, the kernels back to back behind other work, the weights read from memory as a token reads
// them, rows x inputs, mv_kernel_t<14> -> this (us):
//   8192 x 4096    106.1 ->  83.6      4096 x 8192   113.1 ->  92.4     16384 x 1536    90.9 ->  65.7
//   4096 x 16384   220.6 -> 174.9     12288 x 4096   153.5 -> 116.0     4096 x 12288   167.0 -> 130.3
//   154880 x 4096 1844.6 -> 1262.7
// (the shapes of GLM Maya-M's dense Q6_K products; tests/sycl_mv_q6k_parity.cpp holds the bits).  The same over the
// small ones: 2048 x 4096 33.0 -> 31.0, 1536 x 4096 29.5 -> 29.7, 512 x 4096 12.4 -> 18.0 - a thread's row is a chain
// of its loads' latencies in both kernels there, the card's compiler waiting at each load (four blocks asked for
// together changed nothing), and the door's second launch stands against the gain - so they stay with mv()'s kernel.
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

#if defined(_MSC_VER)
#define MAYA_ALWAYS_INLINE __forceinline
#else
#define MAYA_ALWAYS_INLINE __attribute__((always_inline)) inline
#endif

namespace maya::sycl_compat::glm {
namespace {

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;
using maya::kernels::glmf::MvJob;

constexpr int kQK = 256, kBlockBytes = sizeof(block_q6_K), kFrame = 256, kMaxIn = 1 << 24;
constexpr size_t kRearrangedBlock = 512;   // a weight block's rearranged activation: 32 and 32 words, 32 and 32 scales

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
    int* u0;      // nb * 32: the word the low and the high bits of the step's first eight weights pair with
    int* u1;      // nb * 32: the word the second eight pair with
    float* d0;    // nb * 32: the step's first q8_1 block's scale
    float* d1;    // nb * 32: its second's
};

Rearranged layout(uint8_t* p, int nb) {
    int* u0 = (int*) p;
    int* u1 = u0 + (size_t) nb * 32;
    float* d0 = (float*) (u1 + (size_t) nb * 32);
    return {u0, u1, d0, d0 + (size_t) nb * 32};
}

// dot_q6_K's step e of a weight block: the words its low and its high bits pair with, and the scales - a work-item a
// weight block
void rearrange_q6k(sycl::queue& q, const block_q8_1* x, int nb, const Rearranged& a, const int* skip) {
    launch(q, "(intel) mv Q6_K: the activation rearranged", nb, [=](sycl::id<1> i) {
        if (skip == nullptr || *skip == 0) {
            const int b = (int) i[0];
            const block_q8_1* xb = x + (size_t) 8 * b;
            for (int e = 0; e < 32; ++e) {
                const int first = 4 * (e >> 4) + ((e & 15) >> 3);   // the first of the step's two q8_1 blocks
                std::memcpy(a.u0 + (size_t) b * 32 + e, xb[first].qs + 4 * (e & 7), 4);
                std::memcpy(a.u1 + (size_t) b * 32 + e, xb[first + 2].qs + 4 * (e & 7), 4);
                a.d0[(size_t) b * 32 + e] = __low2float(xb[first].ds);
                a.d1[(size_t) b * 32 + e] = __low2float(xb[first + 2].ds);
            }
        }
    });
}

// the block's words where its frame puts them: g0 is its first 128 bytes and g1 the next 84 (the high bits, the scales,
// the block's scale), each read from the word it starts in and the one after when it starts half a word on
template <int K>
void words(simd<int, 32> f0, simd<int, 32> f1, bool half, simd<int, 32>& g0, simd<int, 32>& g1) {
    simd<int, 32> a = 0, b = 0, c = 0, d = 0;
    a.select<32 - K, 1>(0) = f0.select<32 - K, 1>(K);
    c.select<22, 1>(0) = f1.select<22, 1>(K);
    d.select<22, 1>(0) = f1.select<22, 1>(K + 1);
    b.select<31 - K, 1>(0) = f0.select<31 - K, 1>(K + 1);
    b.select<K + 1, 1>(31 - K) = f1.select<K + 1, 1>(0);
    if constexpr (K > 0) a.select<K, 1>(32 - K) = f1.select<K, 1>(0);
    if (half) {
        const simd<unsigned, 32> ua = a.bit_cast_view<unsigned>(), ub = b.bit_cast_view<unsigned>();
        const simd<unsigned, 32> uc = c.bit_cast_view<unsigned>(), ud = d.bit_cast_view<unsigned>();
        simd<unsigned, 32> t0 = (ua >> 16) | (ub << 16), t1 = (uc >> 16) | (ud << 16);
        g0 = t0.bit_cast_view<int>();
        g1 = t1.bit_cast_view<int>();
    } else {
        g0 = a;
        g1 = c;
    }
}

// the frame read where its 256 bytes would pass the weights' end (the two last blocks of the last row): sixteen-byte
// pieces from the frame's start to the block's last byte and not past it; the rest of the frame stays zero
MAYA_ALWAYS_INLINE void exact(const uint8_t* frame, int r, simd<int, 32>& f0, simd<int, 32>& f1) {
    f0 = 0;
    f1 = 0;
    const int pieces = (r + kBlockBytes) / 16, rest = (r + kBlockBytes) % 16;
#pragma unroll
    for (int m = 0; m < 15; ++m) {
        auto& to = m < 8 ? f0 : f1;
        if (m < pieces)
            to.select<4, 1>(4 * (m & 7)) = esimd::block_load<int, 4>((const int*) (frame + 16 * m),
                                                                   esimd::properties{esimd::alignment<16>});
    }
    simd<int, 4> last = 0;
    const uint8_t* tail = frame + 16 * pieces;
    int at = 0;
    if (rest >= 8) {
        last.select<2, 1>(0) = esimd::block_load<int, 2>((const int*) tail, esimd::properties{esimd::alignment<8>});
        at = 8;
    }
    if (rest % 8 >= 4) {
        last[at >> 2] = esimd::block_load<int, 1>((const int*) (tail + at), esimd::properties{esimd::alignment<4>})[0];
        at += 4;
    }
    if (rest % 4 == 2)
        last[at >> 2] = (int) esimd::block_load<short, 1>((const short*) (tail + at), esimd::properties{esimd::alignment<2>})[0];
    if (rest > 0) f1.select<4, 1>(4 * (pieces & 7)) = last;
}

// a signed byte of a word, as the int the scale is
MAYA_ALWAYS_INLINE int byte(int word, int at) { return (int) (int8_t) (word >> at); }

// a thread a row; lane l is dot_q6_K's step l of every block, the blocks ascending - row_dot's loop
void product_q6k(sycl::queue& q, const MvJob& J, const Rearranged& a, int nb, const int* skip) {
    const uint8_t* w = (const uint8_t*) J.w;
    const uint8_t* end = w + (size_t) J.n_out * ((size_t) nb * kBlockBytes);
    const float alpha = J.alpha;
    const float* bias = J.bias;
    float* y = J.y;
    launch(q, "(intel) mv Q6_K: the product in the vector API", J.n_out, [=](sycl::id<1> i) [[intel::sycl_explicit_simd]] {
        if (skip == nullptr || *skip == 0) {
            const uint8_t* row = w + (size_t) i[0] * ((size_t) nb * kBlockBytes);
            simd<float, 32> acc = 0.0f;
            for (int j = 0; j < nb; ++j) {
                const uint8_t* blk = row + (size_t) j * kBlockBytes;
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
                // the high bits: step l takes the word (l & 7) of its eight, the steps 8 to 15 and 24 to 31 two bits down
                simd<int, 16> qh = g1.select<16, 1>(0);
                simd<int, 32> vh;
                vh.select<8, 1>(0) = qh.select<8, 1>(0);
                vh.select<8, 1>(8) = qh.select<8, 1>(0) >> 2;
                vh.select<8, 1>(16) = qh.select<8, 1>(8);
                vh.select<8, 1>(24) = qh.select<8, 1>(8) >> 2;
                // the scales: four steps a scale, dot_q6_K's scales[scale_offset + 4 i]
                simd<int, 32> sc0, sc1;
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        sc0.select<4, 1>(16 * h + 4 * c) = simd<int, 4>(byte(g1[16 + 2 * h], 8 * c));
                        sc1.select<4, 1>(16 * h + 4 * c) = simd<int, 4>(byte(g1[17 + 2 * h], 8 * c));
                    }
                const simd<int, 32> vi0 = (((g0 & 0x0f0f0f0f) | ((vh << 4) & 0x30303030)) + 0x60606060) ^ 0x80808080;
                const simd<int, 32> vi1 = ((((g0 >> 4) & 0x0f0f0f0f) | (vh & 0x30303030)) + 0x60606060) ^ 0x80808080;
                const simd<int, 32> u0 = esimd::block_load<int, 32>(a.u0 + (size_t) 32 * j);
                const simd<int, 32> u1 = esimd::block_load<int, 32>(a.u1 + (size_t) 32 * j);
                const simd<float, 32> d0 = esimd::block_load<float, 32>(a.d0 + (size_t) 32 * j);
                const simd<float, 32> d1 = esimd::block_load<float, 32>(a.d1 + (size_t) 32 * j);
                const simd<int, 32> p0 = esimd::dp4a<int>(simd<int, 32>(0), vi0, u0) * sc0;
                const simd<int, 32> p1 = esimd::dp4a<int>(simd<int, 32>(0), vi1, u1) * sc1;
                simd<float, 32> sd = 0.0f;
                sd = sd + rounded(d0 * esimd::convert<float>(p0));
                sd = sd + rounded(d1 * esimd::convert<float>(p1));
                const float d = __half2float(__ushort_as_half((unsigned short) (g1[20] & 0xffff)));
                acc = acc + rounded(simd<float, 32>(d) * sd);
            }
            simd<float, 16> a16 = acc.select<16, 1>(0) + acc.select<16, 1>(16);
            simd<float, 8> b = a16.select<8, 1>(0) + a16.select<8, 1>(8);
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

int mode() {   // MAYA_GLM_INTEL_MV_Q6K: 0 off (default), 1 the vector API's kernel
    static const int m = [] {
        const char* e = std::getenv("MAYA_GLM_INTEL_MV_Q6K");
        return e != nullptr && std::atoi(e) != 0 ? 1 : 0;
    }();
    return m;
}

// the job as the kernels take it: one column, quantized activations, weights a row a multiple of a block, and at least
// kMvQ6kMinBytes of them (under it the product's gain is the size of its rearrangement's launch)
bool takes(const MvJob& J) {
    return J.ncol == 1 && J.w != nullptr && J.xq != nullptr && J.y != nullptr && J.n_out > 0 && J.n_in > 0 &&
           J.n_in <= kMaxIn && J.n_in % kQK == 0 &&
           (int64_t) J.n_out * ((size_t) J.n_in / kQK) * kBlockBytes >= (size_t) kMvQ6kMinBytes;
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
                std::fprintf(stderr, "maya (Intel): no memory for the Q6_K product's rearranged activation (%.0f KB) - "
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
        // (the jobs of a batch read one input as a rule: its rearrangement is made once for those that read the same
        // quantized activations over the same number of blocks)
        const void* last_x = nullptr;
        int last_blocks = 0;
        for (int i = 0; i < n; ++i) {
            const int blocks = jobs[i].n_in / kQK;
            if (jobs[i].xq != last_x || blocks != last_blocks) {
                rearrange_q6k(q, (const block_q8_1*) jobs[i].xq, blocks, layout(sc.p, blocks), skip);
                last_x = jobs[i].xq;
                last_blocks = blocks;
            }
            product_q6k(q, jobs[i], layout(sc.p, blocks), blocks, skip);
        }
    } catch (const sycl::exception& x) {
        std::fprintf(stderr, "maya (Intel): the Q6_K product's launch failed (%s) - mv()'s own kernel runs\n", x.what());
        return false;
    }
    return true;
}

}  // namespace

// mv()'s Q6_K batch through the vector API's kernel; false: not taken - the caller launches mv_kernel_t<14>
// (tools/intel_src_pass.py, LINE_PATCH).  MAYA_GLM_INTEL_MV_Q6K, read once.
bool mv_q6k(const MvJob* jobs, int n, const int* skip, cudaStream_t s) {
    return mode() != 0 && run(jobs, n, skip, s);
}

// the door without its setting, for tests/sycl_mv_q6k_parity.cpp
bool mv_q6k_forced(const MvJob* jobs, int n, const int* skip, cudaStream_t s) {
    return run(jobs, n, skip, s);
}

}  // namespace maya::sycl_compat::glm
