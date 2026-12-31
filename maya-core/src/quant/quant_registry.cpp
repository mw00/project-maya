// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
#include "include/maya/quant_registry.h"
#include "include/maya/side_table.h"
#include "q4_gguf.h"
#include "q4_quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace maya::quantreg {
namespace {

uint16_t read_half(const uint8_t * p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
void write_half(uint8_t * p, uint16_t h) {
    p[0] = static_cast<uint8_t>(h);
    p[1] = static_cast<uint8_t>(h >> 8);
}

float half_value(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t man = h & 0x3ffu;
    float out = 0.0f;
    if (exp == 0) {
        out = static_cast<float>(std::ldexp(static_cast<double>(man), -24));
        return (h & 0x8000u) ? -out : out;
    }
    if (exp == 31) {
        uint32_t bits = sign | 0x7f800000u | (man << 13);
        std::memcpy(&out, &bits, sizeof out);
        return out;
    }
    const uint32_t bits = sign | ((exp + 112) << 23) | (man << 13);
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

uint16_t half_bits(float value) {
    uint32_t x;
    std::memcpy(&x, &value, sizeof x);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t exp = (x >> 23) & 0xffu;
    const uint32_t man = x & 0x7fffffu;
    if (exp == 0xffu) return static_cast<uint16_t>(sign | (man ? 0x7e00u : 0x7c00u));
    const int e = static_cast<int>(exp) - 127;
    if (e > 15) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e >= -14) {
        int he = e + 15;
        uint32_t q = (man | 0x800000u) >> 13;
        const uint32_t rem = man & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) ++q;
        if (q == 0x800u) {
            q = 0x400u;
            ++he;
        }
        if (he >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | (he << 10) | (q & 0x3ffu));
    }
    const int shift = -14 - e + 13;
    if (shift >= 32) return static_cast<uint16_t>(sign);
    const uint64_t m = static_cast<uint64_t>(man | 0x800000u);
    uint64_t q = m >> shift;
    const uint64_t half = 1ull << (shift - 1);
    const uint64_t rem = m & ((1ull << shift) - 1);
    if (rem > half || (rem == half && (q & 1u))) ++q;
    if (q >= 0x400u) return static_cast<uint16_t>(sign | 0x0400u);
    return static_cast<uint16_t>(sign | q);
}

const char * family_name(uint32_t family) {
    switch (family) {
    case exl3:
        return "EXL3";
    case mxfp8:
        return "MXFP8";
    case nvfp4:
        return "NVFP4";
    case iq1_s:
        return "IQ1_S";
    case iq1_m:
        return "IQ1_M";
    case iq2_xxs:
        return "IQ2_XXS";
    case iq2_xs:
        return "IQ2_XS";
    case iq2_s:
        return "IQ2_S";
    case iq3_xxs:
        return "IQ3_XXS";
    case iq3_s:
        return "IQ3_S";
    case iq4_nl:
        return "IQ4_NL";
    case iq4_xs:
        return "IQ4_XS";
    case mxfp4:
        return "MXFP4";
    default:
        return nullptr;
    }
}

bool valid_family(uint32_t family) { return family_name(family) != nullptr; }

// EXL3 CPU reference stub: a 16x16 tile layout placeholder with a half scale
// per tile and signed four-bit residual codes. The final EXL3 decoder is a
// later work item; this stub fixes the registry contract and test vectors.
constexpr uint32_t exl3_values = 256;
constexpr uint32_t exl3_bytes = 2 + exl3_values / 2;

int exl3_decode(const uint8_t * src, uint32_t n, float * dst) {
    const float scale = half_value(read_half(src));
    if (!std::isfinite(scale)) return -1;
    for (uint32_t i = 0; i < n; ++i) {
        const uint8_t byte = src[2 + i / 2];
        const uint8_t nib = (i & 1u) ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0x0fu);
        const int code = static_cast<int>(nib) - 8;
        dst[i] = static_cast<float>(static_cast<double>(code) * 0.25 * scale);
    }
    return 0;
}

int exl3_encode(const float * src, uint32_t n, uint8_t * dst) {
    float amax = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        if (!std::isfinite(src[i])) return -1;
        amax = std::max(amax, std::fabs(src[i]));
    }
    const float scale = amax > 0.0f ? amax / 2.0f : 1.0f;  // code range [-8, 7] * 0.25 => +/-2
    write_half(dst, half_bits(scale));
    for (uint32_t base = 0; base < n; base += 2) {
        uint8_t low = 0, high = 0;
        for (uint32_t j = 0; j < 2 && base + j < n; ++j) {
            const double q = std::nearbyint(static_cast<double>(src[base + j]) / (0.25 * scale));
            const int code = static_cast<int>(std::max(-8.0, std::min(7.0, q))) + 8;
            if (j == 0) low = static_cast<uint8_t>(code & 0x0f);
            else high = static_cast<uint8_t>(code & 0x0f);
        }
        dst[2 + base / 2] = static_cast<uint8_t>(low | (high << 4));
    }
    return 0;
}

maya::side::row_type side_kind(uint32_t family) {
    if (family == mxfp8) return maya::side::row_mxfp8;
    if (family == nvfp4) return maya::side::row_nvfp4;
    return static_cast<maya::side::row_type>(0);
}

int iq_stub_decode(uint32_t family, const uint8_t * src, uint32_t n, float * dst) {
    const geometry g = geometry_of(family);
    if (g.values_per_block == 0 || g.bytes_per_block == 0) return -1;
    const float salt = 1.0f + static_cast<float>(family) * 0.001f;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t block = i / g.values_per_block;
        const uint32_t within = i % g.values_per_block;
        const uint8_t byte = src[static_cast<size_t>(block) * g.bytes_per_block +
                                (within * 7u + block * 3u) % g.bytes_per_block];
        const int8_t sv = static_cast<int8_t>(byte);
        dst[i] = static_cast<float>(static_cast<double>(sv) / 96.0 * salt +
                                    static_cast<double>(within) * 1e-5);
    }
    return 0;
}

int iq_stub_encode(uint32_t family, const float * src, uint32_t n, uint8_t * dst) {
    const geometry g = geometry_of(family);
    if (g.values_per_block == 0 || g.bytes_per_block == 0) return -1;
    const uint32_t blocks = n / g.values_per_block;
    for (uint32_t b = 0; b < blocks; ++b) {
        for (uint32_t j = 0; j < g.bytes_per_block; ++j) {
            const float v = src[b * g.values_per_block + (j * 5u + b) % g.values_per_block];
            if (!std::isfinite(v)) return -1;
            const long q = std::lround(static_cast<double>(v) * 32.0);
            const int clamped = static_cast<int>(std::max(-127L, std::min(127L, q)));
            dst[static_cast<size_t>(b) * g.bytes_per_block + j] = static_cast<uint8_t>(static_cast<int8_t>(clamped));
        }
    }
    return 0;
}

}  // namespace

geometry geometry_of(uint32_t family) {
    switch (family) {
    case exl3:
        return {exl3_values, exl3_bytes};
    case mxfp8:
        return {32, 33};
    case nvfp4:
        return {16, 9};
    case iq1_s:
        return {256, 50};
    case iq1_m:
        return {256, 56};
    case iq2_xxs:
        return {256, 66};
    case iq2_xs:
        return {256, 74};
    case iq2_s:
        return {256, 82};
    case iq3_xxs:
        return {256, 98};
    case iq3_s:
        return {256, 110};
    case iq4_nl:
        return {32, 18};
    case iq4_xs:
        return {256, 136};
    case mxfp4:
        return {32, 17};
    default:
        return {};
    }
}

size_t row_bytes(uint32_t family, uint32_t n_in) {
    const geometry g = geometry_of(family);
    if (g.values_per_block == 0 || g.bytes_per_block == 0 || n_in == 0) return 0;
    if (n_in % g.values_per_block != 0) return 0;
    return static_cast<size_t>(n_in / g.values_per_block) * g.bytes_per_block;
}

int decode_row_ref(uint32_t family, const uint8_t * src, uint32_t n_in, float * dst) {
    if (!valid_family(family) || !src || !dst) return -1;
    const geometry g = geometry_of(family);
    if (g.values_per_block == 0 || n_in == 0 || n_in % g.values_per_block != 0) return -1;
    if (family == mxfp8 || family == nvfp4) {
        try {
            maya::side::decode_row(side_kind(family), n_in, src, 1.0f, dst);
            return 0;
        } catch (const std::exception &) {
            return -1;
        }
    }
    if (family == mxfp4) {
        try {
            q4::dequantize_row(q4::T_MXFP4, src, dst, static_cast<int64_t>(n_in));
            return 0;
        } catch (const std::exception &) {
            return -1;
        }
    }
    if (family == exl3) {
        const uint32_t blocks = n_in / exl3_values;
        for (uint32_t b = 0; b < blocks; ++b) {
            if (exl3_decode(src + static_cast<size_t>(b) * exl3_bytes, exl3_values,
                            dst + static_cast<size_t>(b) * exl3_values) != 0)
                return -1;
        }
        return 0;
    }
    return iq_stub_decode(family, src, n_in, dst);
}

int pack_row_ref(uint32_t family, const float * src, uint32_t n_in, uint8_t * dst) {
    if (!valid_family(family) || !src || !dst) return -1;
    const geometry g = geometry_of(family);
    if (g.values_per_block == 0 || n_in == 0 || n_in % g.values_per_block != 0) return -1;
    if (family == mxfp8 || family == nvfp4) {
        try {
            maya::side::encode_row(side_kind(family), n_in, src, 1.0f, dst);
            return 0;
        } catch (const std::exception &) {
            return -1;
        }
    }
    if (family == mxfp4) {
        for (uint32_t i = 0; i < n_in; ++i) {
            if (!std::isfinite(src[i])) return -1;
        }
        try {
            q4::quantize_row(q4::T_MXFP4, src, dst, static_cast<int64_t>(n_in));
            return 0;
        } catch (const std::exception &) {
            return -1;
        }
    }
    if (family == exl3) {
        const uint32_t blocks = n_in / exl3_values;
        for (uint32_t b = 0; b < blocks; ++b) {
            if (exl3_encode(src + static_cast<size_t>(b) * exl3_values, exl3_values,
                            dst + static_cast<size_t>(b) * exl3_bytes) != 0)
                return -1;
        }
        return 0;
    }
    return iq_stub_encode(family, src, n_in, dst);
}

int gemv_ref(uint32_t family, const uint8_t * weights, const float * x, uint32_t n_in, uint32_t n_out, float * y) {
    if (!valid_family(family) || !weights || !x || !y || n_out == 0) return -1;
    const size_t rb = row_bytes(family, n_in);
    if (rb == 0) return -1;
    std::vector<float> row(n_in);
    for (uint32_t o = 0; o < n_out; ++o) {
        if (decode_row_ref(family, weights + static_cast<size_t>(o) * rb, n_in, row.data()) != 0) return -1;
        double acc = 0.0;
        for (uint32_t i = 0; i < n_in; ++i) acc += static_cast<double>(row[i]) * static_cast<double>(x[i]);
        y[o] = static_cast<float>(acc);
    }
    return 0;
}

bool Registry::add(const entry & item) {
    if (!item.name || !*item.name || item.family == 0 || item.block.values_per_block == 0 ||
        item.block.bytes_per_block == 0)
        return false;
    for (const auto & e : items_) {
        if (e.family == item.family || std::strcmp(e.name, item.name) == 0) return false;
    }
    items_.push_back(item);
    return true;
}

const entry *Registry::find(uint32_t family) const {
    for (const auto & e : items_) {
        if (e.family == family) return &e;
    }
    return nullptr;
}

const entry *Registry::find_name(const char * name) const {
    if (!name) return nullptr;
    for (const auto & e : items_) {
        if (std::strcmp(e.name, name) == 0) return &e;
    }
    return nullptr;
}

std::string Registry::check() const {
    std::unordered_set<uint32_t> families;
    std::unordered_set<std::string> names;
    for (const auto & e : items_) {
        if (!e.name || !*e.name) return "entry without a name";
        if (e.family == 0) return "entry with an unknown family";
        if (e.block.values_per_block == 0 || e.block.bytes_per_block == 0) return "entry with zero geometry";
        if (valid_family(e.family)) {
            const geometry expect = geometry_of(e.family);
            if (e.block.values_per_block != expect.values_per_block ||
                e.block.bytes_per_block != expect.bytes_per_block)
                return "entry geometry disagrees with family";
        }
        if (!families.insert(e.family).second) return "duplicate family";
        if (!names.insert(e.name).second) return "duplicate name";
    }
    return {};
}

const Registry &builtin() {
    static const Registry registry = [] {
        Registry r;
        for (uint32_t f = exl3; f <= mxfp4; ++f) {
            entry e{};
            e.family = f;
            e.name = family_name(f);
            e.block = geometry_of(f);
            r.add(e);
        }
        return r;
    }();
    return registry;
}

}  // namespace maya::quantreg
