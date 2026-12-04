// include/strata/kernels/kv_fp8.hpp - the FP8 (E4M3) KV format of the QSA pools (lane Q4-KV, `--kv fp8`).
//
// Same pool layout as INT8 (kv_q8.hpp): one byte per value, one FP16 scale per 64 values of a cell and head, so the
// host copy, the streaming blocks, the snapshots (format +32) and the pool sizes are INT8's.  Only the byte differs:
// E4M3 (1 sign, 4 exponent, 3 mantissa bits, bias 7, max 448, no infinity, NaN = 0x7F / 0xFF, never written):
//     scale = fp16(max|x| / 448),  code = e4m3(x / scale)  (round to nearest even, saturating),  x' = fp16(e4m3 * scale)
// The conversions are plain integer / float arithmetic (no cuda_fp8.h), so the same code runs on CUDA of every
// architecture and on HIP.
//
// COMPILED ONLY WHERE THE BUILD ASKS FOR IT: STRATA_KV_FP8 is defined by cmake/strata_geometry.cmake for every geometry
// except the default flash_next (the q4_lite builds), so the Flash-Next engine's kernels and their parameter lists are the
// text they were: the macros below are empty / false there.  The format is a process-wide switch (the engine runs one KV
// format): kv_fp8_enabled() is what `QsaAttnPools::fp8` takes at construction and what the INT8 append / gather launchers read.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#define MAYA_QWEN_KVF8_MEMCPY __builtin_memcpy   // clang HIP with the MSVC STL (Windows): std::memcpy is host-only inside a __host__ __device__ function
#else
#define MAYA_QWEN_KVF8_MEMCPY std::memcpy
#endif
#if defined(__CUDACC__) || defined(__HIPCC__)
#define MAYA_QWEN_KVF8_HD __host__ __device__ __forceinline__
#else
#define MAYA_QWEN_KVF8_HD inline
#endif

namespace maya::qwen::kernels {

#if defined(MAYA_QWEN_KV_FP8)
inline constexpr bool kKvFp8Built = true;
inline bool& kv_fp8_flag() {
    static bool on = false;
    return on;
}
inline bool kv_fp8_enabled() { return kv_fp8_flag(); }
inline void kv_set_fp8(bool on) { kv_fp8_flag() = on; }
#else
inline constexpr bool kKvFp8Built = false;
inline constexpr bool kv_fp8_enabled() { return false; }
inline void kv_set_fp8(bool) {}
#endif

inline constexpr float kKvFp8Max = 448.0f;

/// E4M3 byte -> float (exact).  Codes 0x7F / 0xFF (NaN) are never written; they would decode to 480.
MAYA_QWEN_KVF8_HD float kv_fp8_to_f32(uint8_t c) {
    const uint32_t mag = (uint32_t) (c & 0x7F);
    uint32_t bits;
    float f;
    if (mag < 8) {   // subnormal: m * 2^-9
        f = (float) mag * (1.0f / 512.0f);
        MAYA_QWEN_KVF8_MEMCPY(&bits, &f, 4);
    } else {         // normal: exponent + 120, mantissa in the top 3 bits
        bits = (mag << 20) + 0x3C000000u;
        MAYA_QWEN_KVF8_MEMCPY(&f, &bits, 4);
    }
    return (c & 0x80) ? -f : f;
}

/// float -> E4M3 byte, round to nearest even, saturating at +-448 (NaN -> 0).
MAYA_QWEN_KVF8_HD uint8_t kv_fp8_from_f32(float x) {
    float a = x < 0.0f ? -x : x;
    if (!(a == a)) return 0;
    if (a > kKvFp8Max) a = kKvFp8Max;
    uint32_t code;
    if (a < 0.015625f) {   // below 2^-6: subnormal, steps of 2^-9 (a == 2^-6 is the first normal, code 8)
        const float t = a * 512.0f;
        uint32_t r = (uint32_t) t;
        const float rem = t - (float) r;
        if (rem > 0.5f || (rem == 0.5f && (r & 1u))) ++r;
        code = r;   // 0..8; 8 = 0x08 = the smallest normal, as it should be
    } else {
        uint32_t bits;
        MAYA_QWEN_KVF8_MEMCPY(&bits, &a, 4);
        const uint32_t r = bits + 0x7FFFFu + ((bits >> 20) & 1u);   // round half to even on the 20 dropped bits
        code = (r >> 20) - (120u << 3);
        if (code > 0x7Eu) code = 0x7Eu;
    }
    return (uint8_t) (code | (x < 0.0f ? 0x80u : 0u));
}

}  // namespace strata::kernels

// An extra kernel parameter / launch argument / test that exists only in the builds that have the format.
#if defined(MAYA_QWEN_KV_FP8)
#define MAYA_QWEN_KVF8_PARAM(name) , bool name = false
#define MAYA_QWEN_KVF8_ARG , ::maya::qwen::kernels::kv_fp8_enabled()
#define MAYA_QWEN_KVF8_ARG3 , 0, 0, ::maya::qwen::kernels::kv_fp8_enabled()
#define MAYA_QWEN_KVF8_IS(name) (name)
#else
#define MAYA_QWEN_KVF8_PARAM(name)
#define MAYA_QWEN_KVF8_ARG
#define MAYA_QWEN_KVF8_ARG3
#define MAYA_QWEN_KVF8_IS(name) false
#endif
