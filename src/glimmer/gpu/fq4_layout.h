/* SPDX-License-Identifier: MIT */
// Where an FQ4 block's nibbles and scales are, in the wide and the packed layout (glimmer/gpu/fq4.h).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

extern "C" {
#include "fq4.h"
}

namespace fq4 {

constexpr uint32_t kDmOff = FQ4_TILE_ROWS * sizeof(float);  // wide: dm[16] behind d[16]
constexpr uint32_t kDBits = 10, kDmBits = 16, kExpBits = 3;  // the word's fields: d's mantissa, dm's, an exponent each
constexpr uint32_t kMant = 23;                               // a float's
constexpr uint32_t kDmShift = kDBits + kExpBits, kRatioShift = kDmShift + kDmBits;
constexpr uint32_t kRatioBias = 2;  // exp(dm) - exp(d) from -2
constexpr uint32_t kDLow = (1u << (kMant - kDBits)) - 1u, kDmLow = (1u << (kMant - kDmBits)) - 1u;
static_assert(kRatioShift + kExpBits == 32, "one word");
static_assert(FQ4_PACKED_PAIR_BYTES == 2u * (FQ4_NIBBLE_BYTES + FQ4_TILE_ROWS * sizeof(uint32_t)), "a pair's bytes");

template <bool PACKED>
struct Layout {
  __host__ __device__ static uint64_t row_bytes(uint32_t nb) {
    return PACKED ? (uint64_t) (nb >> 1) * FQ4_PACKED_PAIR_BYTES : (uint64_t) nb * FQ4_TILE_BYTES;
  }
  // block b's nibbles in its tile row, and its scales from there
  __host__ __device__ static uint64_t block(uint32_t b) {
    return PACKED ? (uint64_t) (b >> 1) * FQ4_PACKED_PAIR_BYTES + (b & 1u) * FQ4_NIBBLE_BYTES
                  : (uint64_t) b * FQ4_TILE_BYTES;
  }
  __host__ __device__ static uint32_t scales(uint32_t b) {
    return PACKED ? 2u * FQ4_NIBBLE_BYTES - (b & 1u) * (FQ4_NIBBLE_BYTES - FQ4_TILE_ROWS * (uint32_t) sizeof(uint32_t))
                  : FQ4_NIBBLE_BYTES;
  }
};

__device__ inline uint32_t pack(float d, float dm, uint32_t base) {
  const uint32_t x = __float_as_uint(d), y = __float_as_uint(dm), e = x >> kMant;
  return ((x >> (kMant - kDBits)) & ((1u << kDBits) - 1u)) | (e - base) << kDBits |
         ((y >> (kMant - kDmBits)) & ((1u << kDmBits) - 1u)) << kDmShift |
         ((y >> kMant) - e + kRatioBias) << kRatioShift;
}

__device__ inline void unpack(uint32_t s, uint32_t base, float& d, float& dm) {
  const uint32_t x = ((s & ((1u << kDmShift) - 1u)) << (kMant - kDBits)) + (base << kMant);
  const uint32_t ratio_mant = (s >> (kDmShift - (kMant - kDmBits))) & ~kDmLow;
  d = __uint_as_float(x);
  dm = __uint_as_float((x & ~((1u << kMant) - 1u)) + ratio_mant - (kRatioBias << kMant));
}

// all but d's reach of the base, which takes the whole matrix to know. a sign or a NaN fails here: x >> kMant past 254
__device__ inline bool packs(float d, float dm) {
  const uint32_t x = __float_as_uint(d), y = __float_as_uint(dm), ex = x >> kMant, ey = y >> kMant;
  return ex > 0u && ex < 255u && ey > 0u && ey < 255u && (x & kDLow) == 0u && (y & kDmLow) == 0u &&
         ey - ex + kRatioBias < (1u << kExpBits);
}

// eight rows' scales as they load, and as the block's end needs them: raw words avoid float/sNaN punning on packed
struct Scales8 {
  uint4 d0, d1, dm0, dm1;
};

template <bool PACKED>
__device__ inline Scales8 load8(const uint8_t* blk, uint32_t b, uint32_t hf) {
  const uint4* p = (const uint4*) (blk + Layout<PACKED>::scales(b) + hf * 32u);
  Scales8 s = {p[0], p[1], {}, {}};
  if constexpr (!PACKED) {
    const uint4* q = (const uint4*) (blk + Layout<PACKED>::scales(b) + kDmOff + hf * 32u);
    s.dm0 = q[0], s.dm1 = q[1];
  }
  return s;
}

template <bool PACKED>
__device__ inline void finish8(const Scales8& s, uint32_t base, float (&d)[8], float (&dm)[8]) {
  const uint32_t a[8] = {s.d0.x, s.d0.y, s.d0.z, s.d0.w, s.d1.x, s.d1.y, s.d1.z, s.d1.w};
  if constexpr (PACKED) {
#pragma unroll
    for (int j = 0; j < 8; j++) unpack(a[j], base, d[j], dm[j]);
  } else {
    const uint32_t m[8] = {s.dm0.x, s.dm0.y, s.dm0.z, s.dm0.w, s.dm1.x, s.dm1.y, s.dm1.z, s.dm1.w};
#pragma unroll
    for (int j = 0; j < 8; j++) d[j] = __uint_as_float(a[j]), dm[j] = __uint_as_float(m[j]);
  }
}

// one row's
struct RawScale {
  uint32_t d, dm;
};

struct Scale {
  float d, dm;
};

template <bool PACKED>
__device__ inline RawScale load1(const uint8_t* blk, uint32_t b, uint32_t r) {
  const uint8_t* p = blk + Layout<PACKED>::scales(b) + ((r & 1u) * 8u + (r >> 1)) * 4u;
  uint32_t dm = 0u;
  if constexpr (!PACKED) dm = *(const uint32_t*) (p + kDmOff);
  return {*(const uint32_t*) p, dm};
}

template <bool PACKED>
__device__ inline Scale finish1(RawScale s, uint32_t base) {
  Scale out;
  if constexpr (PACKED)
    unpack(s.d, base, out.d, out.dm);
  else
    out = {__uint_as_float(s.d), __uint_as_float(s.dm)};
  return out;
}

}  // namespace fq4
