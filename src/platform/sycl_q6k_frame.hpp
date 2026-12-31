// src/platform/sycl_q6k_frame.hpp - a Q6_K weight block as the vector API's products read it (sycl_glm_mv_q6k.cpp,
// sycl_ds4_mv_q6k.cpp): the block is read whole in a frame, the 256 bytes from the 32-byte line it starts in, so that
// the read is one aligned load of 128 bytes and another.
#pragma once

#include <sycl/ext/intel/esimd.hpp>

#include <cstdint>

#if defined(_MSC_VER)
#define MAYA_ALWAYS_INLINE __forceinline
#else
#define MAYA_ALWAYS_INLINE __attribute__((always_inline)) inline
#endif

namespace maya::sycl_compat::q6k_frame {

namespace esimd = sycl::ext::intel::esimd;
using esimd::simd;

constexpr int kBlockBytes = 210, kFrame = 256;

// the block's words where its frame puts them: g0 is its first 128 bytes and g1 the next 84 (the high bits, the scales,
// the block's scale), each read from the word it starts in and the one after when it starts half a word on
template <int K>
inline void words(simd<int, 32> f0, simd<int, 32> f1, bool half, simd<int, 32>& g0, simd<int, 32>& g1) {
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
MAYA_ALWAYS_INLINE inline void exact(const uint8_t* frame, int r, simd<int, 32>& f0, simd<int, 32>& f1) {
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

}  // namespace maya::sycl_compat::q6k_frame
