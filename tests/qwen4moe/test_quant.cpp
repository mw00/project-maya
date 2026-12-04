// Project Maya - qwen4moe
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - ggml/src/ggml-quants.c and ggml/src/ggml-impl.h.
// Tests for the weight formats (src/qwen4moe/q4_quant.cpp). Self-contained: no llama.cpp at test time.
//   test_quant                 checks against tests/qwen4moe/quant_goldens.bin (run from the repository root)
//   test_quant GOLDENS.bin     the same with another golden file
//
// The goldens are outputs of ggml itself (llama.cpp PR #33626, commit c1ba741d), written by
// tools/qwen4/make_quant_goldens.cpp (format described there): for every weight format, a few hundred blocks and
// the floats ggml decodes them to (a hash per block, and the first values in full), the bytes of ggml's reference
// quantizers for a shared input, and the FP16 / BF16 / FP8 conversions of special and random floats.
// The comparisons are bit-exact; "NaN-aware" means any NaN matches any NaN (a NaN made by arithmetic, such as
// inf * 0, has a platform-dependent sign and payload), while the NaN payload rules of the scalar conversions are
// checked separately against known bit patterns.
// Also checked without goldens: every FP16 / BF16 / E4M3 code round trip, every FP16 and BF16 rounding tie, the
// quantizers' round-trip error, dot_row_f32 against dequantize_row and a double-precision dot, unaligned inputs,
// and the errors for bad calls.

#include "q4_gguf.h"
#include "q4_quant.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

uint32_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

float float_of(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool is_nan_bits(uint32_t u) { return (u & 0x7FFFFFFFu) > 0x7F800000u; }

const float k_inf = std::numeric_limits<float>::infinity();

// bit-exact, except that any NaN matches any NaN
bool same_value(uint32_t a, uint32_t b) { return a == b || (is_nan_bits(a) && is_nan_bits(b)); }

uint64_t hash_floats(const float * v, size_t n) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = bits_of(v[i]);
        if (is_nan_bits(u)) {
            u = 0x7FC00000u;
        }
        for (int b = 0; b < 4; ++b) {
            h ^= (u >> (8 * b)) & 0xFFu;
            h *= 0x100000001B3ull;
        }
    }
    return h;
}

struct rng {
    uint64_t s;
    explicit rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uniform() { return (double) (next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        const double u1 = 1.0 - uniform();
        const double u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

uint32_t rd32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

uint64_t rd64(const uint8_t * p) { return (uint64_t) rd32(p) | ((uint64_t) rd32(p + 4) << 32); }

const char * tname(uint32_t t) { return q4::type_name(t); }

int64_t block_of(uint32_t t) { return q4::get_type_info(t)->block; }

// ---------------------------------------------------------------------------------------------------------------
// goldens

struct record {
    uint32_t        kind = 0, type = 0, flags = 0, n = 0, n_full = 0, chunk = 0;
    const uint8_t * payload = nullptr;
    uint64_t        bytes   = 0;
};

enum : uint32_t { K_DEQUANT = 1, K_QINPUT = 2, K_QUANT = 3, K_CONVERT = 4 };

bool load_goldens(const std::string & path, std::vector<uint8_t> & file, std::vector<record> & out) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "FAIL: cannot open %s (run from the repository root, or pass the path)\n", path.c_str());
        return false;
    }
    uint8_t buf[65536];
    size_t  got;
    while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) {
        file.insert(file.end(), buf, buf + got);
    }
    std::fclose(f);
    if (file.size() < 16 || std::memcmp(file.data(), "Q4QG", 4) != 0 || rd32(file.data() + 4) != 1) {
        std::fprintf(stderr, "FAIL: %s is not a version 1 quantisation golden file\n", path.c_str());
        return false;
    }
    const uint32_t count = rd32(file.data() + 8);
    size_t         pos   = 16;
    for (uint32_t i = 0; i < count; ++i) {
        if (pos + 32 > file.size()) {
            std::fprintf(stderr, "FAIL: %s is truncated\n", path.c_str());
            return false;
        }
        record r;
        const uint8_t * h = file.data() + pos;
        r.kind            = rd32(h);
        r.type            = rd32(h + 4);
        r.flags           = rd32(h + 8);
        r.n               = rd32(h + 12);
        r.n_full          = rd32(h + 16);
        r.chunk           = rd32(h + 20);
        r.bytes           = rd64(h + 24);
        pos += 32;
        if (r.bytes > file.size() - pos) {
            std::fprintf(stderr, "FAIL: %s is truncated\n", path.c_str());
            return false;
        }
        r.payload = file.data() + pos;
        pos += (size_t) r.bytes;
        out.push_back(r);
    }
    return pos == file.size();
}

// the input codes of an enumerated record: 0, 1, ..., n-1 in the type's element size
std::vector<uint8_t> enumerated_input(uint32_t type, uint32_t n) {
    const int64_t        es = q4::get_type_info(type)->bytes;
    std::vector<uint8_t> v((size_t) n * (size_t) es);
    for (uint32_t c = 0; c < n; ++c) {
        for (int64_t k = 0; k < es; ++k) {
            v[(size_t) c * (size_t) es + (size_t) k] = (uint8_t) (c >> (8 * k));
        }
    }
    return v;
}

struct dq_case {
    uint32_t             type = 0;
    std::vector<uint8_t> input;  // row bytes
    int64_t              n    = 0;
};

std::vector<dq_case> g_cases;  // the dequantize inputs, reused by the dot and alignment tests

void check_dequant(const record & r) {
    const q4::type_info * ti = q4::get_type_info(r.type);
    CHECK(ti != nullptr);
    if (!ti) return;
    const int64_t n         = r.n;
    const bool    enumerated = (r.flags & 1) != 0;
    const size_t  in_bytes   = enumerated ? 0 : (size_t) q4::row_bytes(r.type, n);
    const size_t  n_hash     = (size_t) ((n + r.chunk - 1) / r.chunk);
    CHECK(r.bytes == in_bytes + 8 * n_hash + 4 * (uint64_t) r.n_full);
    if (r.bytes != in_bytes + 8 * n_hash + 4 * (uint64_t) r.n_full) return;

    dq_case c;
    c.type  = r.type;
    c.n     = n;
    c.input = enumerated ? enumerated_input(r.type, r.n) : std::vector<uint8_t>(r.payload, r.payload + in_bytes);

    std::vector<float> y((size_t) n);
    bool               threw = false;
    try {
        q4::dequantize_row(r.type, c.input.data(), y.data(), n);
    } catch (const q4::error & e) {
        std::fprintf(stderr, "FAIL dequantize %s: %s\n", tname(r.type), e.what());
        threw = true;
    }
    CHECK(!threw);
    if (threw) return;

    const uint8_t * hashes = r.payload + in_bytes;
    size_t          ok     = 0;
    for (size_t k = 0; k < n_hash; ++k) {
        const size_t m = std::min<size_t>(r.chunk, (size_t) n - k * r.chunk);
        if (hash_floats(y.data() + k * r.chunk, m) == rd64(hashes + 8 * k)) {
            ++ok;
        } else if (ok + 8 > k) {  // name the first few
            std::fprintf(stderr, "FAIL dequantize %s: chunk %zu (values %zu..%zu) differs from ggml\n", tname(r.type), k,
                         k * r.chunk, k * r.chunk + m - 1);
        }
    }
    const uint8_t * full    = hashes + 8 * n_hash;
    size_t          full_ok = 0;
    for (uint32_t i = 0; i < r.n_full; ++i) {
        const uint32_t want = rd32(full + 4 * i);
        const uint32_t got  = bits_of(y[i]);
        if (same_value(want, got)) {
            ++full_ok;
        } else if (full_ok + 4 > i) {
            std::fprintf(stderr, "FAIL dequantize %s: value %u is 0x%08x (%g), ggml gives 0x%08x (%g)\n", tname(r.type), i,
                         got, (double) y[i], want, (double) float_of(want));
        }
    }
    CHECK(ok == n_hash);
    CHECK(full_ok == r.n_full);
    const bool  per_block = r.chunk == (uint32_t) ti->block;
    const char * unit     = per_block ? "blocks" : "runs of 256";
    std::printf("  %-8s dequantize  %4zu/%-4zu %-11s bit-exact (%6" PRId64 " values; %4u compared value by value: %u ok)\n",
                tname(r.type), ok, n_hash, unit, n, r.n_full, (unsigned) full_ok);
    g_cases.push_back(std::move(c));
}

void check_quant(const record & r, const std::vector<float> & input) {
    CHECK(r.n == input.size());
    if (r.n != input.size()) return;
    const q4::type_info * ti = q4::get_type_info(r.type);
    CHECK(q4::quant_can_quantize(r.type));
    if (!ti || !q4::quant_can_quantize(r.type)) return;
    std::vector<uint8_t> out((size_t) q4::row_bytes(r.type, r.n), 0xCD);
    CHECK(out.size() == r.bytes);
    if (out.size() != r.bytes) return;
    q4::quantize_row(r.type, input.data(), out.data(), r.n);
    const int64_t nb = r.n / ti->block;
    int64_t       ok = 0;
    for (int64_t b = 0; b < nb; ++b) {
        if (std::memcmp(out.data() + b * ti->bytes, r.payload + b * ti->bytes, (size_t) ti->bytes) == 0) {
            ++ok;
        } else if (ok + 4 > b) {
            std::fprintf(stderr, "FAIL quantize %s: block %" PRId64 " differs from ggml's reference quantizer\n", tname(r.type), b);
        }
    }
    CHECK(ok == nb);
    std::printf("  %-8s quantize    %4" PRId64 "/%-4" PRId64 " blocks      byte-exact (%u values)\n", tname(r.type), ok, nb, r.n);
}

void check_convert(const record & r) {
    const size_t width = r.type == q4::T_F8_E4M3 ? 1 : 2;
    CHECK(r.bytes == (uint64_t) r.n * (4 + width));
    if (r.bytes != (uint64_t) r.n * (4 + width)) return;
    const uint8_t * out = r.payload + 4 * (size_t) r.n;
    uint32_t        ok  = 0;
    for (uint32_t i = 0; i < r.n; ++i) {
        const float    x    = float_of(rd32(r.payload + 4 * i));
        const uint32_t want = width == 1 ? out[i] : (uint32_t) (out[2 * i] | (out[2 * i + 1] << 8));
        uint32_t       got  = 0;
        if (r.type == q4::T_F16) {
            got = q4::fp32_to_fp16(x);
        } else if (r.type == q4::T_BF16) {
            got = q4::fp32_to_bf16(x);
        } else {
            got = q4::fp32_to_e4m3(x);
        }
        if (got == want) {
            ++ok;
        } else if (ok + 4 > i) {
            std::fprintf(stderr, "FAIL fp32 -> %s of 0x%08x: 0x%x, ggml gives 0x%x\n", tname(r.type), bits_of(x), got, want);
        }
    }
    CHECK(ok == r.n);
    std::printf("  %-8s fp32 ->      %4u/%-4u values      bit-exact\n", tname(r.type), ok, r.n);
}

// ---------------------------------------------------------------------------------------------------------------
// conversions against known bit patterns, and exhaustive round trips and ties

void check_known_patterns() {
    struct h2f { uint16_t h; uint32_t f; };
    const h2f h16[] = {
        {0x0000, 0x00000000}, {0x8000, 0x80000000}, {0x3C00, 0x3F800000}, {0xBC00, 0xBF800000}, {0x0001, 0x33800000},
        {0x8001, 0xB3800000}, {0x03FF, 0x387FC000}, {0x0400, 0x38800000}, {0x7BFF, 0x477FE000}, {0x7C00, 0x7F800000},
        {0xFC00, 0xFF800000}, {0x7E00, 0x7FC00000}, {0x7C01, 0x7FC02000}, {0xFE01, 0xFFC02000}, {0x7FFF, 0x7FFFE000},
        {0x3555, 0x3EAAA000},
    };
    for (const h2f & t : h16) {
        CHECK(bits_of(q4::fp16_to_fp32(t.h)) == t.f);
    }
    struct f2h { uint32_t f; uint16_t h; };
    const f2h f16[] = {
        {0x3F800000, 0x3C00}, {0x477FE000, 0x7BFF}, {0x477FEFFF, 0x7BFF}, {0x477FF000, 0x7C00}, {0x7F7FFFFF, 0x7C00},
        {0xFF800000, 0xFC00}, {0x33000000, 0x0000}, {0x33000001, 0x0001}, {0xB3000000, 0x8000}, {0x33C00000, 0x0002},
        {0x3F801000, 0x3C00}, {0x3F803000, 0x3C02}, {0x3F801001, 0x3C01}, {0x7FC00001, 0x7E00}, {0xFFFFFFFF, 0xFE00},
        {0x7F800001, 0x7E00}, {0x80000000, 0x8000}, {0x387FE000, 0x0400}, {0x387FDFFF, 0x03FF}, {0x00000001, 0x0000},
    };
    for (const f2h & t : f16) {
        CHECK(q4::fp32_to_fp16(float_of(t.f)) == t.h);
    }
    const f2h bf[] = {
        {0x3F800000, 0x3F80}, {0x3F808000, 0x3F80}, {0x3F818000, 0x3F82}, {0x3F808001, 0x3F81}, {0x7F7F8000, 0x7F80},
        {0x7F7F7FFF, 0x7F7F}, {0x7F800001, 0x7FC0}, {0xFF800001, 0xFFC0}, {0x7FA00000, 0x7FE0}, {0x00008000, 0x0000},
        {0x00018000, 0x0002}, {0x80000000, 0x8000}, {0xFF800000, 0xFF80},
    };
    for (const f2h & t : bf) {
        CHECK(q4::fp32_to_bf16(float_of(t.f)) == t.h);
    }
    CHECK(bits_of(q4::bf16_to_fp32(0x3F80)) == 0x3F800000);
    CHECK(bits_of(q4::bf16_to_fp32(0xFFC1)) == 0xFFC10000);

    struct e2f { uint8_t e; uint32_t f; };
    const e2f e4[] = {
        {0x00, 0x00000000}, {0x80, 0x80000000}, {0x01, 0x3B000000}, {0x07, 0x3C600000}, {0x08, 0x3C800000},
        {0x38, 0x3F800000}, {0xB8, 0xBF800000}, {0x7E, 0x43E00000}, {0xFE, 0xC3E00000}, {0x7F, 0x7FC00000},
        {0xFF, 0x7FC00000},
    };
    for (const e2f & t : e4) {
        CHECK(bits_of(q4::e4m3_to_fp32(t.e)) == t.f);
    }
    struct f2e { float f; uint8_t e; };
    const f2e fe[] = {
        {448.0f, 0x7E}, {-448.0f, 0xFE}, {464.0f, 0x7E}, {1e9f, 0x7E}, {1.0f, 0x38}, {-0.0f, 0x80}, {0.001953125f, 0x01},
        {0.0009765625f, 0x00}, {0.0029296875f, 0x02}, {1.0625f, 0x38}, {1.1875f, 0x3A}, {0.015625f, 0x08},
        {0.0146484375f, 0x08}, {240.0f, 0x77},
    };
    for (const f2e & t : fe) {
        CHECK(q4::fp32_to_e4m3(t.f) == t.e);
    }
    CHECK(q4::fp32_to_e4m3(float_of(0x7F800000)) == 0x7E);
    CHECK(q4::fp32_to_e4m3(float_of(0xFF800000)) == 0xFE);
    CHECK(q4::fp32_to_e4m3(float_of(0x7FC00000)) == 0x7F);
    CHECK(q4::fp32_to_e4m3(float_of(0xFFC00000)) == 0x7F);
    std::printf("  scalar conversions vs known bit patterns: %zu fp16->fp32, %zu fp32->fp16, %zu fp32->bf16, %zu e4m3->fp32, %zu fp32->e4m3\n",
                sizeof(h16) / sizeof(h16[0]), sizeof(f16) / sizeof(f16[0]), sizeof(bf) / sizeof(bf[0]),
                sizeof(e4) / sizeof(e4[0]), sizeof(fe) / sizeof(fe[0]) + 4);
}

void check_exhaustive_conversions() {
    // FP16: every code round trips (NaN codes stay NaN with their sign); every tie between neighbours rounds to the
    // even one, and one float either side of it to the nearer one
    int bad = 0, ties = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const float    f   = q4::fp16_to_fp32((uint16_t) h);
        const bool     nan = (h & 0x7C00) == 0x7C00 && (h & 0x3FF);
        const uint16_t back = q4::fp32_to_fp16(f);
        if (nan ? !(std::isnan(f) && back == ((h & 0x8000) | 0x7E00)) : back != h) {
            ++bad;
        }
        if ((h & 0x7FFF) < 0x7C00) {
            // the next code away from zero; past the largest finite code (65504) it is infinity, reached from 65520
            const uint16_t up  = (uint16_t) (h + 1);
            const double   mid = (h & 0x7FFF) == 0x7BFF ? ((h & 0x8000) ? -65520.0 : 65520.0)
                                                         : ((double) f + (double) q4::fp16_to_fp32(up)) * 0.5;
            const float    m   = (float) mid;
            if ((double) m != mid) {
                ++bad;  // a tie between halves is always a float
                continue;
            }
            const uint16_t even = (h & 1) ? up : (uint16_t) h;
            if (q4::fp32_to_fp16(m) != even) ++bad;
            if (q4::fp32_to_fp16(std::nextafter(m, 0.0f)) != (uint16_t) h) ++bad;
            if (q4::fp32_to_fp16(std::nextafter(m, (h & 0x8000) ? -k_inf : k_inf)) != up) ++bad;
            ++ties;
        }
    }
    CHECK(bad == 0);
    std::printf("  fp16: 65536 codes round trip, %d ties to even (+/- 1 ulp): %d errors\n", ties, bad);

    bad  = 0;
    ties = 0;
    for (uint32_t b = 0; b < 65536; ++b) {
        const float f   = q4::bf16_to_fp32((uint16_t) b);
        const bool  nan = (b & 0x7F80) == 0x7F80 && (b & 0x7F);
        if (nan ? !std::isnan(f) || q4::fp32_to_bf16(f) != (b | 0x40) : q4::fp32_to_bf16(f) != b) {
            ++bad;
        }
        if ((b & 0x7FFF) < 0x7F80) {
            const uint16_t up  = (uint16_t) (b + 1);
            const double   mid = (b & 0x7FFF) == 0x7F7F ? (double) float_of(((uint32_t) b << 16) | 0x8000u)
                                                         : ((double) f + (double) q4::bf16_to_fp32(up)) * 0.5;
            const float    m   = (float) mid;
            if ((double) m != mid) {
                ++bad;
                continue;
            }
            const uint16_t even = (b & 1) ? up : (uint16_t) b;
            if (q4::fp32_to_bf16(m) != even) ++bad;
            if (q4::fp32_to_bf16(std::nextafter(m, 0.0f)) != (uint16_t) b) ++bad;
            if (q4::fp32_to_bf16(std::nextafter(m, (b & 0x8000) ? -k_inf : k_inf)) != up) ++bad;
            ++ties;
        }
    }
    CHECK(bad == 0);
    std::printf("  bf16: 65536 codes round trip, %d ties to even (+/- 1 ulp): %d errors\n", ties, bad);

    bad = 0;
    for (uint32_t e = 0; e < 256; ++e) {
        const float f = q4::e4m3_to_fp32((uint8_t) e);
        if ((e & 0x7F) == 0x7F) {
            if (!std::isnan(f) || q4::fp32_to_e4m3(f) != 0x7F) ++bad;
        } else if (q4::fp32_to_e4m3(f) != e) {
            ++bad;
        }
    }
    CHECK(bad == 0);
    std::printf("  e4m3: 256 codes round trip: %d errors\n", bad);
}

// ---------------------------------------------------------------------------------------------------------------
// quantizer round trips

void check_round_trips() {
    rng                r(2024);
    const int64_t      n = 4096;
    std::vector<float> x((size_t) n), y((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const double scale = std::ldexp(1.0, (int) (i / 256) - 8);  // a different magnitude per 256 values
        x[(size_t) i]      = (float) (r.normal() * scale);
    }
    // allowed error: half a step of the format (plus the FP16 rounding of the block scale), from the block's
    // absolute maximum, or its range for the formats with a minimum, or the value itself for the scalar formats
    struct rt { uint32_t type; double tol; };
    const rt cases[] = {
        {q4::T_F32, 0.0},          {q4::T_F16, 1.0 / 2048},          {q4::T_BF16, 1.0 / 256},
        {q4::T_F8_E4M3, 1.0 / 16}, {q4::T_Q8_0, 0.5 / 127 + 1.0 / 1024}, {q4::T_Q4_0, 1.0 / 8 + 1.0 / 128},
        {q4::T_Q5_0, 1.0 / 16 + 1.0 / 128}, {q4::T_Q4_1, 0.5 / 15 + 1.0 / 128}, {q4::T_Q5_1, 0.5 / 31 + 1.0 / 128},
        {q4::T_MXFP4, 0.5},        {q4::T_NVFP4, 0.5},               {q4::T_Q2_0, 0.5 + 1.0 / 1024},
        {q4::T_TQ1_0, 0.5 + 1.0 / 1024}, {q4::T_TQ2_0, 0.5 + 1.0 / 1024},
    };
    for (const rt & c : cases) {
        const int64_t        bs = block_of(c.type);
        std::vector<uint8_t> q((size_t) q4::row_bytes(c.type, n));
        q4::quantize_row(c.type, x.data(), q.data(), n);
        q4::dequantize_row(c.type, q.data(), y.data(), n);
        double worst = 0.0;  // error / allowed error
        for (int64_t b = 0; b < n; b += bs) {
            double amax = 0.0, lo = 1e300, hi = -1e300;
            for (int64_t i = b; i < b + bs; ++i) {
                amax = std::max(amax, std::fabs((double) x[(size_t) i]));
                lo   = std::min(lo, (double) x[(size_t) i]);
                hi   = std::max(hi, (double) x[(size_t) i]);
            }
            for (int64_t i = b; i < b + bs; ++i) {
                const double v   = (double) x[(size_t) i];
                const double err = std::fabs(v - (double) y[(size_t) i]);
                double       allowed;
                switch (c.type) {
                    case q4::T_F32: allowed = 0.0; break;
                    case q4::T_F16: allowed = std::max(std::fabs(v) * c.tol, std::ldexp(1.0, -25)); break;  // subnormal step / 2
                    case q4::T_BF16: allowed = std::fabs(v) * c.tol; break;
                    case q4::T_F8_E4M3:  // subnormal step / 2, and saturation at 448
                        allowed = std::max({std::fabs(v) * c.tol, std::ldexp(1.0, -10), std::fabs(v) - 448.0});
                        break;
                    case q4::T_Q4_1: case q4::T_Q5_1: allowed = (hi - lo) * c.tol + std::fabs(lo) / 2048; break;
                    default: allowed = amax * c.tol; break;
                }
                worst = std::max(worst, allowed > 0.0 ? err / allowed : (err > 0.0 ? 1e30 : 0.0));
            }
        }
        CHECK(worst <= 1.0);
        // re-quantising the decoded values gives the same bytes for the formats whose codes are exact multiples
        bool same = true;
        if (c.type == q4::T_F32 || c.type == q4::T_F16 || c.type == q4::T_BF16 || c.type == q4::T_F8_E4M3 ||
            c.type == q4::T_Q8_0 || c.type == q4::T_Q2_0 || c.type == q4::T_TQ1_0 || c.type == q4::T_TQ2_0) {
            std::vector<uint8_t> q2(q.size());
            q4::quantize_row(c.type, y.data(), q2.data(), n);
            same = q2 == q;
            CHECK(same);
        }
        std::printf("  %-8s round trip of %" PRId64 " values: worst error %.3f of the allowed%s\n", tname(c.type), n, worst,
                    same ? "" : ", NOT idempotent");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// dot_row_f32

void check_dots() {
    rng    r(99);
    double worst_same = 0.0, worst_mixed = 0.0;
    int    rows = 0, types = 0;
    for (const dq_case & c : g_cases) {
        const q4::type_info * ti = q4::get_type_info(c.type);
        std::vector<float>    y((size_t) c.n);
        q4::dequantize_row(c.type, c.input.data(), y.data(), c.n);
        // rows of up to 4096 values made of whole blocks whose values are finite and moderate
        std::vector<uint8_t> row;
        std::vector<float>   deq;
        int                  rows_here = 0;
        auto flush = [&]() {
            if (deq.empty()) return;
            const int64_t      m = (int64_t) deq.size();
            std::vector<float> xs((size_t) m), xm((size_t) m);
            for (int64_t i = 0; i < m; ++i) {
                const float mag = (float) (0.25 + r.uniform());
                xm[(size_t) i]  = (r.next() & 1) ? -mag : mag;
                xs[(size_t) i]  = (deq[(size_t) i] < 0.0f) ? -mag : mag;  // every product >= 0: no cancellation
            }
            for (int pass = 0; pass < 2; ++pass) {
                const std::vector<float> & x   = pass ? xm : xs;
                double                     ref = 0.0, mag = 0.0;
                for (int64_t i = 0; i < m; ++i) {
                    ref += (double) deq[(size_t) i] * (double) x[(size_t) i];
                    mag += std::fabs((double) deq[(size_t) i] * (double) x[(size_t) i]);
                }
                const float got = q4::dot_row_f32(c.type, row.data(), x.data(), m);
                if (mag == 0.0) {
                    CHECK(got == 0.0f);
                    continue;
                }
                const double err = std::fabs((double) got - ref) / (pass ? mag : std::fabs(ref));
                if (pass) {
                    worst_mixed = std::max(worst_mixed, err);
                } else {
                    worst_same = std::max(worst_same, err);
                }
                if (!(err < 1e-5)) {
                    std::fprintf(stderr, "FAIL dot_row_f32 %s, %" PRId64 " values: %.9g, double reference %.9g\n", tname(c.type),
                                 m, (double) got, ref);
                    ++g_fail;
                }
            }
            // the same row at an odd address gives the same result
            std::vector<uint8_t> shifted(row.size() + 1);
            std::memcpy(shifted.data() + 1, row.data(), row.size());
            CHECK(bits_of(q4::dot_row_f32(c.type, shifted.data() + 1, xm.data(), m)) ==
                  bits_of(q4::dot_row_f32(c.type, row.data(), xm.data(), m)));
            row.clear();
            deq.clear();
            ++rows;
            ++rows_here;
        };
        for (int64_t b = 0; b < c.n / ti->block && rows_here < 8; ++b) {
            const float * v  = y.data() + b * ti->block;
            bool          ok = true;
            for (int64_t i = 0; i < ti->block; ++i) {
                ok = ok && std::isfinite(v[i]) && std::fabs(v[i]) < 1e30f;
            }
            if (!ok) continue;
            row.insert(row.end(), c.input.begin() + b * ti->bytes, c.input.begin() + (b + 1) * ti->bytes);
            deq.insert(deq.end(), v, v + ti->block);
            // a length that is not a multiple of 256 now and then (whole blocks)
            const int64_t want = (rows_here % 2) ? 4096 : std::max<int64_t>(ti->block, 4096 - 3 * ti->block);
            if ((int64_t) deq.size() >= want) flush();
        }
        flush();
        ++types;
    }
    CHECK(worst_same < 1e-5);
    CHECK(worst_mixed < 1e-5);
    std::printf("  dot_row_f32: %d rows over %d formats; worst relative error %.3g (same-sign products), %.3g of sum|a*x| "
                "(mixed signs); bound 1e-5\n",
                rows, types, worst_same, worst_mixed);
}

// ---------------------------------------------------------------------------------------------------------------
// alignment and errors

void check_unaligned() {
    int bad = 0, n_types = 0;
    for (const dq_case & c : g_cases) {
        const q4::type_info * ti = q4::get_type_info(c.type);
        const int64_t         nb = std::min<int64_t>(c.n / ti->block, 16);
        const int64_t         m  = nb * ti->block;
        std::vector<uint8_t>  buf((size_t) (nb * ti->bytes) + 3);
        std::vector<float>    a((size_t) m), b((size_t) m);
        q4::dequantize_row(c.type, c.input.data(), a.data(), m);
        for (int off = 1; off <= 3; ++off) {
            std::memcpy(buf.data() + off, c.input.data(), (size_t) (nb * ti->bytes));
            q4::dequantize_row(c.type, buf.data() + off, b.data(), m);
            if (std::memcmp(a.data(), b.data(), (size_t) m * sizeof(float)) != 0) ++bad;
        }
        ++n_types;
    }
    CHECK(bad == 0);
    std::printf("  unaligned rows (offsets 1..3) decode identically: %d formats, %d errors\n", n_types, bad);
}

template <typename F> bool throws(F f) {
    try {
        f();
    } catch (const q4::error &) {
        return true;
    }
    return false;
}

void check_errors() {
    float   y[512] = {};
    uint8_t q[1024] = {};
    const uint32_t decode_all[] = {
        q4::T_F32,    q4::T_F16,     q4::T_BF16,   q4::T_F8_E4M3, q4::T_Q4_0,    q4::T_Q4_1,   q4::T_Q5_0,  q4::T_Q5_1,
        q4::T_Q8_0,   q4::T_Q2_K,    q4::T_Q3_K,   q4::T_Q4_K,    q4::T_Q5_K,    q4::T_Q6_K,   q4::T_IQ1_S, q4::T_IQ1_M,
        q4::T_IQ2_XXS, q4::T_IQ2_XS, q4::T_IQ2_S,  q4::T_IQ3_XXS, q4::T_IQ3_S,   q4::T_IQ4_NL, q4::T_IQ4_XS, q4::T_TQ1_0,
        q4::T_TQ2_0,  q4::T_MXFP4,   q4::T_NVFP4,  q4::T_Q1_0,    q4::T_Q2_0,
    };
    for (uint32_t t : decode_all) {
        CHECK(q4::quant_can_dequantize(t));
    }
    const uint32_t encode_all[] = {q4::T_F32,  q4::T_F16,  q4::T_BF16, q4::T_Q8_0, q4::T_F8_E4M3, q4::T_Q4_0,  q4::T_Q4_1,
                                   q4::T_Q5_0, q4::T_Q5_1, q4::T_Q1_0, q4::T_Q2_0, q4::T_MXFP4,   q4::T_NVFP4, q4::T_TQ1_0,
                                   q4::T_TQ2_0};
    for (uint32_t t : encode_all) {
        CHECK(q4::quant_can_quantize(t));
    }
    CHECK(!q4::quant_can_dequantize(q4::T_Q8_1));
    CHECK(!q4::quant_can_dequantize(q4::T_Q8_K));
    CHECK(!q4::quant_can_dequantize(q4::T_I32));
    CHECK(!q4::quant_can_dequantize(4));
    CHECK(!q4::quant_can_dequantize(q4::T_COUNT + 7));
    CHECK(!q4::quant_can_quantize(q4::T_Q4_K));
    CHECK(!q4::quant_can_quantize(q4::T_IQ2_XXS));
    CHECK(throws([&] { q4::dequantize_row(q4::T_Q4_K, q, y, 100); }));
    CHECK(throws([&] { q4::dequantize_row(q4::T_Q8_0, q, y, 33); }));
    CHECK(throws([&] { q4::dequantize_row(q4::T_Q8_0, q, y, -32); }));
    CHECK(throws([&] { q4::dequantize_row(q4::T_Q8_1, q, y, 32); }));
    CHECK(throws([&] { q4::dequantize_row(999, q, y, 32); }));
    CHECK(throws([&] { q4::quantize_row(q4::T_Q4_K, y, q, 256); }));
    CHECK(throws([&] { q4::quantize_row(q4::T_Q4_0, y, q, 48); }));
    CHECK(throws([&] { q4::dot_row_f32(q4::T_IQ2_S, q, y, 128); }));
    CHECK(!throws([&] { q4::dequantize_row(q4::T_Q4_K, q, y, 0); }));
    CHECK(q4::dot_row_f32(q4::T_Q8_0, q, y, 0) == 0.0f);
    std::printf("  supported formats and errors for bad calls: checked\n");
}

}  // namespace

int main(int argc, char ** argv) {
    const auto        t0   = std::chrono::steady_clock::now();
    const std::string path = argc > 1 ? argv[1] : "tests/qwen4moe/quant_goldens.bin";

    std::vector<uint8_t> file;
    std::vector<record>  recs;
    if (!load_goldens(path, file, recs)) {
        return 1;
    }
    std::printf("test_quant: %s (%zu bytes, %zu records)\n", path.c_str(), file.size(), recs.size());

    std::vector<float> qinput;
    int                n_dq = 0, n_q = 0, n_cv = 0;
    for (const record & r : recs) {
        switch (r.kind) {
            case K_DEQUANT:
                check_dequant(r);
                ++n_dq;
                break;
            case K_QINPUT:
                qinput.resize(r.n);
                CHECK(r.bytes == 4ull * r.n);
                for (uint32_t i = 0; i < r.n && r.bytes == 4ull * r.n; ++i) qinput[i] = float_of(rd32(r.payload + 4 * i));
                break;
            case K_QUANT:
                check_quant(r, qinput);
                ++n_q;
                break;
            case K_CONVERT:
                check_convert(r);
                ++n_cv;
                break;
            default:
                std::fprintf(stderr, "FAIL: unknown record kind %u\n", r.kind);
                ++g_fail;
        }
    }
    CHECK(n_dq == 29);
    CHECK(n_q == 14);
    CHECK(n_cv == 3);
    // F32 "quantisation" is a copy
    {
        std::vector<float> back(qinput.size());
        q4::quantize_row(q4::T_F32, qinput.data(), back.data(), (int64_t) qinput.size());
        CHECK(std::memcmp(back.data(), qinput.data(), qinput.size() * 4) == 0);
    }

    std::printf("conversions\n");
    check_known_patterns();
    check_exhaustive_conversions();
    std::printf("round trips\n");
    check_round_trips();
    std::printf("dot products, alignment, errors\n");
    check_dots();
    check_unaligned();
    check_errors();

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (g_fail) {
        std::printf("test_quant: %d FAILED (%.0f ms)\n", g_fail, ms);
        return 1;
    }
    std::printf("test_quant: OK (%.0f ms)\n", ms);
    return 0;
}
