// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::quant {

// Geometry only. Files are little endian and a row can start at an unaligned
// address. Read individual bytes instead of casting a file pointer to a record.
// Binary16 fields hold their bit patterns. Counts are values per record.
inline constexpr int binaryCount = 128, pairCount = 64, largeCount = 256;
inline constexpr int centredFourCount = 32, affineFourCount = 32, curveCount = 32;
inline constexpr int centredFiveCount = 32, affineFiveCount = 32, signedByteCount = 32;
inline constexpr int mxCount = 32, nvCount = 64;
inline constexpr float ternaryShift = 0.125f;

struct CentredFour {
    uint16_t scale;
    uint8_t codes[16];
};
static_assert(sizeof(CentredFour) == 18 && alignof(CentredFour) == 2);
static_assert(offsetof(CentredFour, scale) == 0 && offsetof(CentredFour, codes) == 2);

struct alignas(4) AffineFour {
    uint16_t scale;
    uint16_t intercept;
    uint8_t codes[16];
};
static_assert(sizeof(AffineFour) == 20 && alignof(AffineFour) == 4);
static_assert(offsetof(AffineFour, scale) == 0 && offsetof(AffineFour, intercept) == 2 &&
              offsetof(AffineFour, codes) == 4);

struct CentredFive {
    uint16_t scale;
    uint8_t fifth[4];
    uint8_t codes[16];
};
static_assert(sizeof(CentredFive) == 22 && alignof(CentredFive) == 2);
static_assert(offsetof(CentredFive, scale) == 0 && offsetof(CentredFive, fifth) == 2 &&
              offsetof(CentredFive, codes) == 6);

struct alignas(4) AffineFive {
    uint16_t scale;
    uint16_t intercept;
    uint8_t fifth[4];
    uint8_t codes[16];
};
static_assert(sizeof(AffineFive) == 24 && alignof(AffineFive) == 4);
static_assert(offsetof(AffineFive, scale) == 0 && offsetof(AffineFive, intercept) == 2 &&
              offsetof(AffineFive, fifth) == 4 && offsetof(AffineFive, codes) == 8);

struct SignedBytes {
    uint16_t scale;
    int8_t codes[32];
};
static_assert(sizeof(SignedBytes) == 34 && alignof(SignedBytes) == 2);
static_assert(offsetof(SignedBytes, scale) == 0 && offsetof(SignedBytes, codes) == 2);

struct alignas(4) SummedBytes {
    uint16_t scale;
    uint16_t scaledSum;
    int8_t codes[32];
};
static_assert(sizeof(SummedBytes) == 36 && alignof(SummedBytes) == 4);
static_assert(offsetof(SummedBytes, scale) == 0 && offsetof(SummedBytes, scaledSum) == 2 &&
              offsetof(SummedBytes, codes) == 4);

struct alignas(4) GroupTwo {
    uint8_t factors[16];
    uint8_t codes[64];
    uint16_t scale;
    uint16_t minimum;
};
static_assert(sizeof(GroupTwo) == 84 && alignof(GroupTwo) == 4);
static_assert(offsetof(GroupTwo, factors) == 0 && offsetof(GroupTwo, codes) == 16 &&
              offsetof(GroupTwo, scale) == 80 && offsetof(GroupTwo, minimum) == 82);

struct GroupThree {
    uint8_t nonnegative[32];
    uint8_t codes[64];
    uint8_t factors[12];
    uint16_t scale;
};
static_assert(sizeof(GroupThree) == 110 && alignof(GroupThree) == 2);
static_assert(offsetof(GroupThree, nonnegative) == 0 && offsetof(GroupThree, codes) == 32 &&
              offsetof(GroupThree, factors) == 96 && offsetof(GroupThree, scale) == 108);

struct alignas(4) GroupFour {
    uint16_t scale;
    uint16_t minimum;
    uint8_t factors[12];
    uint8_t codes[128];
};
static_assert(sizeof(GroupFour) == 144 && alignof(GroupFour) == 4);
static_assert(offsetof(GroupFour, scale) == 0 && offsetof(GroupFour, minimum) == 2 &&
              offsetof(GroupFour, factors) == 4 && offsetof(GroupFour, codes) == 16);

struct alignas(4) GroupFive {
    uint16_t scale;
    uint16_t minimum;
    uint8_t factors[12];
    uint8_t fifth[32];
    uint8_t codes[128];
};
static_assert(sizeof(GroupFive) == 176 && alignof(GroupFive) == 4);
static_assert(offsetof(GroupFive, scale) == 0 && offsetof(GroupFive, minimum) == 2 &&
              offsetof(GroupFive, factors) == 4 && offsetof(GroupFive, fifth) == 16 &&
              offsetof(GroupFive, codes) == 48);

struct GroupSix {
    uint8_t low[128];
    uint8_t upper[64];
    int8_t factors[16];
    uint16_t scale;
};
static_assert(sizeof(GroupSix) == 210 && alignof(GroupSix) == 2);
static_assert(offsetof(GroupSix, low) == 0 && offsetof(GroupSix, upper) == 128 &&
              offsetof(GroupSix, factors) == 192 && offsetof(GroupSix, scale) == 208);

struct alignas(4) GroupBytes {
    float factor;
    int8_t codes[256];
    int16_t partialSums[16];
};
static_assert(sizeof(GroupBytes) == 292 && alignof(GroupBytes) == 4);
static_assert(offsetof(GroupBytes, factor) == 0 && offsetof(GroupBytes, codes) == 4 &&
              offsetof(GroupBytes, partialSums) == 260);

struct LatticeTwo256 {
    uint16_t scale;
    uint8_t records[64];
};
static_assert(sizeof(LatticeTwo256) == 66 && alignof(LatticeTwo256) == 2);
static_assert(offsetof(LatticeTwo256, scale) == 0 && offsetof(LatticeTwo256, records) == 2);

struct LatticeTwo512 {
    uint16_t scale;
    uint16_t indicesAndSigns[32];
    uint8_t factors[8];
};
static_assert(sizeof(LatticeTwo512) == 74 && alignof(LatticeTwo512) == 2);
static_assert(offsetof(LatticeTwo512, scale) == 0 && offsetof(LatticeTwo512, indicesAndSigns) == 2 &&
              offsetof(LatticeTwo512, factors) == 66);

struct LatticeThree256 {
    uint16_t scale;
    uint8_t indicesAndControls[96];
};
static_assert(sizeof(LatticeThree256) == 98 && alignof(LatticeThree256) == 2);
static_assert(offsetof(LatticeThree256, scale) == 0 && offsetof(LatticeThree256, indicesAndControls) == 2);

struct ShiftedOctets {
    uint16_t scale;
    uint8_t low[32];
    uint16_t controls[8];
};
static_assert(sizeof(ShiftedOctets) == 50 && alignof(ShiftedOctets) == 2);
static_assert(offsetof(ShiftedOctets, scale) == 0 && offsetof(ShiftedOctets, low) == 2 &&
              offsetof(ShiftedOctets, controls) == 34);

struct CurveFour {
    uint16_t scale;
    uint8_t codes[16];
};
static_assert(sizeof(CurveFour) == 18 && alignof(CurveFour) == 2);
static_assert(offsetof(CurveFour, scale) == 0 && offsetof(CurveFour, codes) == 2);

struct LatticeThree512 {
    uint16_t scale;
    uint8_t low[64];
    uint8_t high[8];
    uint8_t signs[32];
    uint8_t factors[4];
};
static_assert(sizeof(LatticeThree512) == 110 && alignof(LatticeThree512) == 2);
static_assert(offsetof(LatticeThree512, scale) == 0 && offsetof(LatticeThree512, low) == 2 &&
              offsetof(LatticeThree512, high) == 66 && offsetof(LatticeThree512, signs) == 74 &&
              offsetof(LatticeThree512, factors) == 106);

struct LatticeTwo1024 {
    uint16_t scale;
    uint8_t lowsAndSigns[64];
    uint8_t high[8];
    uint8_t factors[8];
};
static_assert(sizeof(LatticeTwo1024) == 82 && alignof(LatticeTwo1024) == 2);
static_assert(offsetof(LatticeTwo1024, scale) == 0 && offsetof(LatticeTwo1024, lowsAndSigns) == 2 &&
              offsetof(LatticeTwo1024, high) == 66 && offsetof(LatticeTwo1024, factors) == 74);

struct GroupCurveFour {
    uint16_t scale;
    uint16_t highPairs;
    uint8_t lowNibbles[4];
    uint8_t codes[128];
};
static_assert(sizeof(GroupCurveFour) == 136 && alignof(GroupCurveFour) == 2);
static_assert(offsetof(GroupCurveFour, scale) == 0 && offsetof(GroupCurveFour, highPairs) == 2 &&
              offsetof(GroupCurveFour, lowNibbles) == 4 && offsetof(GroupCurveFour, codes) == 8);

struct SplitShiftOctets {
    uint8_t low[32];
    uint8_t upper[16];
    uint8_t fragments[8];
};
static_assert(sizeof(SplitShiftOctets) == 56 && alignof(SplitShiftOctets) == 1);
static_assert(offsetof(SplitShiftOctets, low) == 0 && offsetof(SplitShiftOctets, upper) == 32 &&
              offsetof(SplitShiftOctets, fragments) == 48);

struct TritFraction {
    uint8_t mainDigits[48];
    uint8_t tailDigits[4];
    uint16_t scale;
};
static_assert(sizeof(TritFraction) == 54 && alignof(TritFraction) == 2);
static_assert(offsetof(TritFraction, mainDigits) == 0 && offsetof(TritFraction, tailDigits) == 48 &&
              offsetof(TritFraction, scale) == 52);

struct TritPairs {
    uint8_t codes[64];
    uint16_t scale;
};
static_assert(sizeof(TritPairs) == 66 && alignof(TritPairs) == 2);
static_assert(offsetof(TritPairs, codes) == 0 && offsetof(TritPairs, scale) == 64);

struct MicroscaleFour {
    uint8_t exponent;
    uint8_t codes[16];
};
static_assert(sizeof(MicroscaleFour) == 17 && alignof(MicroscaleFour) == 1);
static_assert(offsetof(MicroscaleFour, exponent) == 0 && offsetof(MicroscaleFour, codes) == 1);

struct QuarterScaleFour {
    uint8_t scales[4];
    uint8_t codes[32];
};
static_assert(sizeof(QuarterScaleFour) == 36 && alignof(QuarterScaleFour) == 1);
static_assert(offsetof(QuarterScaleFour, scales) == 0 && offsetof(QuarterScaleFour, codes) == 4);

struct BinarySigns {
    uint16_t scale;
    uint8_t bits[16];
};
static_assert(sizeof(BinarySigns) == 18 && alignof(BinarySigns) == 2);
static_assert(offsetof(BinarySigns, scale) == 0 && offsetof(BinarySigns, bits) == 2);

struct AdjacentPairs {
    uint16_t scale;
    uint8_t codes[16];
};
static_assert(sizeof(AdjacentPairs) == 18 && alignof(AdjacentPairs) == 2);
static_assert(offsetof(AdjacentPairs, scale) == 0 && offsetof(AdjacentPairs, codes) == 2);

}  // namespace maya::quant
