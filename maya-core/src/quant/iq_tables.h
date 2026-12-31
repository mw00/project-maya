// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
#pragma once

#include "../../include/maya/quant_types.h"

namespace maya::quant {

// Keep the file data separate from the derived lookup tables. Byte zero is
// the first lane. Only the IQ1 lattice needs a different device representation.
struct Magnitudes {
    uint64_t twoRows256[256];
    uint64_t twoRows512[512];
    uint64_t twoRows1024[1024];
    uint32_t threeRows256[256];
    uint32_t threeRows512[512];
    int8_t curveLevels[16];
};

struct Codebooks {
    uint64_t ternaryRows[2048];
    Magnitudes magnitudes;
};

static constexpr Codebooks books = {
#include "iq_grids.inc"
};

struct Signs {
    uint8_t evenMask[128];
    uint64_t laneMask[128];
};

static constexpr Signs makeSigns() {
    Signs result{};
    for (unsigned code = 0; code < 128; ++code) {
        unsigned parity = code;
        parity ^= parity >> 4;
        parity ^= parity >> 2;
        parity ^= parity >> 1;
        const unsigned bits = code | ((parity & 1) << 7);
        result.evenMask[code] = static_cast<uint8_t>(bits);
        for (unsigned lane = 0; lane < 8; ++lane) {
            if (bits & (1u << lane)) result.laneMask[code] |= uint64_t{255} << (8 * lane);
        }
    }
    return result;
}

struct FloatFour {
    int8_t twiceE2M1[16];
};

static constexpr FloatFour makeFloatFour() {
    FloatFour result{};
    for (int code = 0; code < 16; ++code) {
        const int exponent = (code >> 1) & 3;
        const int fraction = code & 1;
        const int twice = exponent ? (2 + fraction) << (exponent - 1) : fraction;
        result.twiceE2M1[code] = static_cast<int8_t>(code & 8 ? -twice : twice);
    }
    return result;
}

struct PackedOctets {
    uint32_t ternaryPairs[2048];
};

static constexpr PackedOctets packOctets() {
    PackedOctets result{};
    for (unsigned i = 0; i < 2048; ++i) {
        // Bias each signed byte separately. Keep lanes 0..3 in low nibbles.
        const uint64_t row = books.ternaryRows[i];
        const uint64_t biased = ((row & 0x0303030303030303ULL) + 0x0101010101010101ULL) & 0x0303030303030303ULL;
        result.ternaryPairs[i] = static_cast<uint32_t>(biased) | (static_cast<uint32_t>(biased >> 32) << 4);
    }
    return result;
}

#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
static __device__ const Magnitudes grids = books.magnitudes;
static __device__ const Signs signs = makeSigns();
static __device__ const FloatFour fp4 = makeFloatFour();
static __device__ const PackedOctets packed = packOctets();
#else
// The CPU, emulated device and SYCL compiler can use ordinary constant data.
static constexpr Magnitudes grids = books.magnitudes;
static constexpr Signs signs = makeSigns();
static constexpr FloatFour fp4 = makeFloatFour();
static constexpr PackedOctets packed = packOctets();
#endif

}  // namespace maya::quant

namespace mq = maya::quant;
