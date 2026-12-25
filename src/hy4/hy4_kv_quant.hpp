// src/hy4/hy4_kv_quant.hpp - host-side 4-bit latent KV codec (nvfp4 + rq4) and row-format helpers.
//
// Pure host, header-only, NO CUDA include.  Included by the engine's host plan and kernels; the kernels implement
// the matching device-side codec and attention/dequant paths.
//
// Geometry (Hy4 indexed layer, see hy4_model.hpp:4-6 / hy4_pack.hpp:52):
//   one latent row = normed `kv_cmpr` (kv_lora values) + rotated `k_pe` (rope values).
//   We quantize ONLY the kv_cmpr part; `k_pe` stays F16 and is appended verbatim.
//   kv_lora=512, rope=64 -> F16 row 1152B, q8 row 672B, nvfp4/rq4 row 400B.
//
//   nvfp4 : E2M1 4-bit code (256B) + E4M3 scale, one per 32 values (16B) + k_pe 128B = 400B.
//   rq4   : Lloyd-Max 4-bit code (256B) + one FP16 scale for the row (2B) + k_pe 128B = 386B -> align16 400B.
//           "rq4" = latent residual/4-bit; this is the Hy4 name for Ling's rk4v4 codec.
//
// IMPORTANT (Hy4-specific): the F16 kernel stores v[i] = x[i] * r * w[i] with
// r = 1/sqrt(sum(x^2)/kv_lora + eps) (hy4_kernels.cu:985-1007), i.e. a per-row
// RMS norm followed by a per-dimension weight.  The codec MUST act on v (after
// r*w), and a reader must invert in exactly the reverse order.  `rmsnorm_weighted`
// below models that prefix step explicitly; the tests quantize its output.
//
// (Kernel integration: kv_store_4bit_kernel writes the 4-bit rows; the legacy attention paths dequantize and
//  inverse-rotate at tile load, while the opt-in fast paths use warp-register dequantization and a Q/O H256 basis shift.)
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace hy4::kv_quant {

enum class KvFmt : uint8_t {
    F16   = 0,
    Q8    = 1,
    NVFP4 = 2,
    RQ4   = 3,
};

inline const char* fmt_name(KvFmt f) {
    switch (f) {
        case KvFmt::F16:   return "f16";
        case KvFmt::Q8:    return "q8";
        case KvFmt::NVFP4: return "nvfp4";
        case KvFmt::RQ4:   return "rq4";
    }
    return "";
}

inline size_t align16(size_t x) { return (x + 15u) & ~size_t(15u); }

// Bytes per latent row, including the untouched k_pe tail, 16B aligned so the
// uint4-based kv_gather/kv_pick kernels keep working unchanged.  The 4-bit
// device kernels currently require the production 512 + 64 geometry.
inline size_t kv_row_bytes(KvFmt fmt, int kv_lora = 512, int rope = 64) {
    switch (fmt) {
        case KvFmt::F16:
            return align16(size_t(kv_lora + rope) * 2u);
        case KvFmt::Q8:
            // kv_lora int8 + kv_lora/16 F16 scales + rope F16 k_pe.
            return align16(size_t(kv_lora) + size_t(kv_lora) / 16u + size_t(rope) * 2u);
        case KvFmt::NVFP4:
            // kv_lora/2 E2M1 code bytes + kv_lora/32 E4M3 scale bytes + rope F16.
            return align16(size_t(kv_lora) / 2u + size_t(kv_lora) / 32u + size_t(rope) * 2u);
        case KvFmt::RQ4:
            // kv_lora/2 Lloyd-Max code bytes + 2B FP16 scale + rope F16.
            return align16(size_t(kv_lora) / 2u + 2u + size_t(rope) * 2u);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// FP16 host conversion (RNE) - used by rq4's row scale.
// ---------------------------------------------------------------------------
inline uint16_t float_to_half_rn(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof x);
    uint32_t sign = (x >> 16) & 0x8000u;
    int e = int((x >> 23) & 0xffu);
    uint32_t m = x & 0x7fffffu;
    if (e == 0xff) return uint16_t(sign | 0x7c00u | (m ? 0x200u : 0u)); // inf/NaN
    int he = e - 127 + 15;
    if (he >= 31) return uint16_t(sign | 0x7c00u);                       // -> inf
    if (he <= 0) {
        if (he < -10) return uint16_t(sign);                             // -> 0
        uint32_t mm = m | 0x800000u;
        int sh = 14 - he;                                                // 4..24
        uint32_t h = mm >> sh;
        uint32_t rem = mm & ((1u << sh) - 1u);
        uint32_t half = 1u << (sh - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return uint16_t(sign | h);
    }
    uint32_t h = uint32_t(he) << 10 | (m >> 13);
    uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return uint16_t(sign | h);
}

inline float half_to_float(uint16_t h) {
    bool neg = (h & 0x8000u) != 0;
    int e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    float v;
    if (e == 0)      v = std::ldexp(float(m), -24);                      // subnormal
    else if (e == 31) v = m ? std::numeric_limits<float>::quiet_NaN()
                            : std::numeric_limits<float>::infinity();
    else             v = std::ldexp(1.0f + float(m) / 1024.0f, e - 15);
    return neg ? -v : v;
}

// ---------------------------------------------------------------------------
// E4M3 (FN, bias 7, max finite 448, NaN 0x7F) host equivalent of __nv_fp8_e4m3.
// Decode is direct; encode is round-to-nearest-even via nearest representable
// code search (only 127 positive codes, and there are only 16 scales per row).
// ---------------------------------------------------------------------------
inline float fp8_e4m3_decode_raw(uint8_t c) {
    int e = (c >> 3) & 0x0fu;
    int m = c & 0x07u;
    float v = e ? std::ldexp(1.0f + float(m) / 8.0f, e - 7)
                : std::ldexp(float(m), -9);                              // subnormal
    return (c & 0x80u) ? -v : v;
}

inline float fp8_e4m3_decode(uint8_t c) {
    // 0x7F / 0xFF are NaN in E4M3FN; a codec never emits them, but be explicit.
    if ((c & 0x7fu) == 0x7fu) return std::numeric_limits<float>::quiet_NaN();
    return fp8_e4m3_decode_raw(c);
}

inline uint8_t fp8_e4m3_encode(float f) {
    bool neg = std::signbit(f);
    float af = std::fabs(f);
    if (af == 0.0f) return neg ? 0x80u : 0x00u;
    if (std::isnan(f)) return 0x7fu;
    if (std::isinf(f)) return 0x7fu;
    if (af > 448.0f) return uint8_t(neg ? 0xfeu : 0x7eu);
    int best = 0;
    float best_d = std::numeric_limits<float>::infinity();
    for (int c = 0; c < 0x7f; ++c) {                                     // skip NaN 0x7F
        float d = std::fabs(fp8_e4m3_decode_raw(uint8_t(c)) - af);
        if (d < best_d || (d == best_d && (c & 1) == 0)) { best_d = d; best = c; }
    }
    return uint8_t(best | (neg ? 0x80u : 0u));                            // tie -> even code
}

// ---------------------------------------------------------------------------
// E2M1 (4-bit): positive magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6; sign bit = 8.
// Two values per byte, even index in the low nibble (matches the GPU packing).
// ---------------------------------------------------------------------------
inline constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

inline float e2m1_decode(uint8_t code) {
    float v = kE2M1[code & 7u];
    return (code & 8u) ? -v : v;
}

inline uint8_t e2m1_encode_one(float x) {
    bool neg = std::signbit(x);
    float af = std::fabs(x);
    int best = 0;
    float best_d = std::numeric_limits<float>::infinity();
    for (int k = 0; k < 8; ++k) {
        float d = std::fabs(kE2M1[k] - af);
        if (d < best_d || (d == best_d && (k & 1) == 0)) { best_d = d; best = k; }
    }
    return uint8_t(best | (neg ? 8u : 0u));
}

// ---------------------------------------------------------------------------
// nvfp4: quantize kv_cmpr only.  code = n/2 bytes, scale = n/group bytes.
// ---------------------------------------------------------------------------
inline void quantize_nvfp4(const float* v, int n, uint8_t* code, uint8_t* scale, int group = 32) {
    std::fill(code, code + n / 2, uint8_t(0));
    for (int g = 0; g < n / group; ++g) {
        const float* p = v + size_t(g) * group;
        float am = 0.0f;
        for (int i = 0; i < group; ++i) am = std::fmax(am, std::fabs(p[i]));
        float s = am / 6.0f;                                             // 6 = max E2M1 magnitude
        uint8_t sb = s > 0.0f ? fp8_e4m3_encode(s) : 0u;
        scale[g] = sb;
        float se = fp8_e4m3_decode(sb);                                  // quantize with the stored scale
        uint8_t* cp = code + size_t(g) * (group / 2);
        for (int i = 0; i < group; ++i) {
            uint8_t q = se > 0.0f ? e2m1_encode_one(p[i] / se) : 0u;
            if (i & 1) cp[i / 2] = uint8_t(cp[i / 2] | (q << 4));
            else       cp[i / 2] = q;
        }
    }
}

inline void dequantize_nvfp4(const uint8_t* code, const uint8_t* scale, int n, float* out, int group = 32) {
    for (int g = 0; g < n / group; ++g) {
        float se = fp8_e4m3_decode(scale[g]);
        const uint8_t* cp = code + size_t(g) * (group / 2);
        for (int i = 0; i < group; ++i) {
            uint8_t q = (i & 1) ? uint8_t(cp[i / 2] >> 4) : uint8_t(cp[i / 2] & 0x0fu);
            out[size_t(g) * group + i] = e2m1_decode(q) * se;
        }
    }
}

// ---------------------------------------------------------------------------
// rq4: Lloyd-Max 4-bit codebook (16 levels, Gaussian-optimal) + one FP16 scale.
// This is Hy4's name for Ling's rk4v4 latent codec.  code = n/2 bytes, scale = 1 half.
// Negative codes 0..7 map to -lvl[7..0], positive codes 8..15 to +lvl[0..7].
// ---------------------------------------------------------------------------
inline constexpr float kRq4Lvl[8] = {0.12549f, 0.38868f, 0.66122f, 0.94022f,
                                     1.22955f, 1.53576f, 1.88177f, 2.30285f};
inline constexpr float kRq4Max = 2.30285f;

inline float rq4_level(uint8_t c) {
    return c < 8u ? -kRq4Lvl[7u - c] : kRq4Lvl[c - 8u];
}

inline uint8_t rq4_encode_one(float x) {
    float y = std::fmax(-kRq4Max, std::fmin(kRq4Max, x));
    int best = 8;
    float best_d = std::numeric_limits<float>::infinity();
    for (int c = 0; c < 16; ++c) {
        float d = std::fabs(rq4_level(uint8_t(c)) - y);
        if (d < best_d || (d == best_d && (c & 1) == 0)) { best_d = d; best = c; }
    }
    return uint8_t(best);
}

inline void quantize_rq4(const float* v, int n, uint8_t* code, uint16_t& scale) {
    float am = 0.0f;
    for (int i = 0; i < n; ++i) am = std::fmax(am, std::fabs(v[i]));
    float s = am / kRq4Max;
    scale = s > 0.0f ? float_to_half_rn(s) : 0u;
    float se = half_to_float(scale);
    std::fill(code, code + n / 2, uint8_t(0));
    for (int i = 0; i < n; ++i) {
        uint8_t q = se > 0.0f ? rq4_encode_one(v[i] / se) : 8u;             // 8 = +smallest level ~ 0
        if (i & 1) code[i / 2] = uint8_t(code[i / 2] | (q << 4));
        else       code[i / 2] = q;
    }
}

inline void dequantize_rq4(const uint8_t* code, uint16_t scale, int n, float* out) {
    float se = half_to_float(scale);
    for (int i = 0; i < n; ++i) {
        uint8_t q = (i & 1) ? uint8_t(code[i / 2] >> 4) : uint8_t(code[i / 2] & 0x0fu);
        out[i] = rq4_level(q) * se;
    }
}

// ---------------------------------------------------------------------------
// H256 rotation: 512 = 2 x 256, each half is a normalized Walsh-Hadamard
// transform (divide the unnormalized FWHT by sqrt(256)=16), so H*H = I and the
// forward/inverse are the same operation.  `inverse` is kept for API symmetry
// and both branches are intentionally identical (self-inverse).
// ---------------------------------------------------------------------------
inline void h256_rotate(const float* in, float* out, bool inverse) {
    (void) inverse; // H is self-inverse: rot(rot(x)) == x
    float t[512];
    std::copy(in, in + 512, t);
    for (int base = 0; base < 512; base += 256) {
        for (int len = 1; len < 256; len <<= 1) {
            for (int i = 0; i < 256; i += len << 1) {
                for (int j = 0; j < len; ++j) {
                    float a = t[base + i + j], b = t[base + i + len + j];
                    t[base + i + j] = a + b;
                    t[base + i + len + j] = a - b;
                }
            }
        }
    }
    for (int i = 0; i < 512; ++i) out[i] = t[i] * (1.0f / 16.0f);
}

// ---------------------------------------------------------------------------
// Hy4's r*w prefix step (hy4_kernels.cu:994-998): per-row RMS norm then a
// per-dimension weight.  The codec acts on the OUTPUT of this function.
// ---------------------------------------------------------------------------
inline void rmsnorm_weighted(const float* x, const float* w, int n, float eps, float* v) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float r = 1.0f / std::sqrt(ss / float(n) + eps);
    for (int i = 0; i < n; ++i) v[i] = x[i] * r * w[i];
}

struct QuantStats {
    float rel_l2;    // ||ref-got|| / ||ref||
    float max_abs;   // max |ref-got|
};

inline QuantStats quant_error(const float* ref, const float* got, int n) {
    double num = 0.0, den = 0.0;
    float mx = 0.0f;
    for (int i = 0; i < n; ++i) {
        float d = ref[i] - got[i];
        num += double(d) * d;
        den += double(ref[i]) * ref[i];
        mx = std::fmax(mx, std::fabs(d));
    }
    return QuantStats{float(std::sqrt(num / std::fmax(den, 1e-30))), mx};
}

} // namespace hy4::kv_quant
