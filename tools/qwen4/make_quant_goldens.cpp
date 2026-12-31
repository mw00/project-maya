// Project Maya - qwen4moe
//
// Development tool: writes tests/maya-core/quant_goldens.bin, the reference outputs that tests/maya-core/test_quant.cpp
// checks the engine's weight decoders and encoders against (see make_quant_goldens.md for how to build and run it).
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT. This tool links ggml (libggml-base from a CPU build of
// that commit) and records what ggml's own code produces for deterministic inputs: the type traits' to_float, the
// quantizers behind ggml_quantize_chunk (the reference ones without an importance matrix), and the FP16 / BF16 /
// FP8 scalar conversions. It uses only ggml's public API (ggml.h); the engine's code is not involved.
//
// Inputs, per weight format: blocks quantised by ggml from rows of zeros, tiny, huge, one-signed, constant, tied and
// heavy-tailed values (with and without an importance matrix), random bytes (so every code, every scale sign and
// NaN / infinite scales occur), and blocks whose scale fields hold special FP16 values (signed zeros, subnormals,
// 65504, infinities, quiet and signalling NaNs) over all-zero, all-one or random codes.
//
// File format (all little-endian):
//   header   "Q4QG", u32 version (1), u32 record count, u32 0
//   record   u32 kind, u32 type (ggml id), u32 flags, u32 n, u32 n_full, u32 chunk, u64 payload bytes, payload
//   kind 1   dequantize: the row bytes of n values of `type` (left out with flag 1: the input is then every code
//            0, 1, ..., n-1 of the 1- or 2-byte type, in order), then one u64 hash per `chunk` values of the expected
//            floats, then the bits (u32) of the first n_full expected floats
//   kind 2   quantize input: the n FP32 inputs (u32 bits) of the kind 3 records that follow
//   kind 3   quantize: the expected bytes of quantize_row(type, input, n)
//   kind 4   scalar conversion: n FP32 inputs (u32 bits), then the n expected codes (F16 / BF16: u16, F8_E4M3: u8)
//   hash     FNV-1a 64 over the 4 little-endian bytes of each value's bits, every NaN first replaced by 0x7fc00000
//            (a NaN made by arithmetic, such as inf * 0, has a platform-dependent sign and payload)

#include "ggml.h"

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr uint32_t k_version = 1;

enum : uint32_t { K_DEQUANT = 1, K_QINPUT = 2, K_QUANT = 3, K_CONVERT = 4 };
enum : uint32_t { F_ENUMERATED = 1 };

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

// splitmix64: a small deterministic generator
struct rng {
    uint64_t s;
    explicit rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uniform() { return (double) (next() >> 11) * (1.0 / 9007199254740992.0); }  // [0, 1)
    double normal() {
        const double u1 = 1.0 - uniform();
        const double u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
    uint32_t below(uint32_t n) { return (uint32_t) (next() % n); }
};

uint64_t hash_floats(const float * v, size_t n) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = bits_of(v[i]);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
            u = 0x7FC00000u;
        }
        for (int b = 0; b < 4; ++b) {
            h ^= (u >> (8 * b)) & 0xFFu;
            h *= 0x100000001B3ull;
        }
    }
    return h;
}

struct writer {
    std::vector<uint8_t> out;
    uint32_t             records = 0;

    void bytes(const void * p, size_t n) {
        const uint8_t * b = static_cast<const uint8_t *>(p);
        out.insert(out.end(), b, b + n);
    }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) out.push_back((uint8_t) (v >> (8 * i)));
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) out.push_back((uint8_t) (v >> (8 * i)));
    }
    void record(uint32_t kind, uint32_t type, uint32_t flags, uint32_t n, uint32_t n_full, uint32_t chunk,
                const std::vector<uint8_t> & payload) {
        u32(kind);
        u32(type);
        u32(flags);
        u32(n);
        u32(n_full);
        u32(chunk);
        u64(payload.size());
        bytes(payload.data(), payload.size());
        ++records;
    }
};

void append(std::vector<uint8_t> & v, const void * p, size_t n) {
    const uint8_t * b = static_cast<const uint8_t *>(p);
    v.insert(v.end(), b, b + n);
}

void append_u64(std::vector<uint8_t> & v, uint64_t x) {
    for (int i = 0; i < 8; ++i) v.push_back((uint8_t) (x >> (8 * i)));
}

void append_floats(std::vector<uint8_t> & v, const float * f, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t u = bits_of(f[i]);
        for (int b = 0; b < 4; ++b) v.push_back((uint8_t) (u >> (8 * b)));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// float rows for the quantizers

bool is_iq(ggml_type t) {
    switch (t) {
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

// One row of 256 values of shape `kind`. `wild` allows the shapes outside the range where every reference
// quantizer is well defined (1e30 magnitudes, subnormals); they only feed the dequantize records.
void make_row(rng & r, int kind, float * x) {
    const int n = 256;
    switch (kind) {
        case 0:  // zeros of both signs
            for (int i = 0; i < n; ++i) x[i] = (r.next() & 1) ? -0.0f : 0.0f;
            break;
        case 1:  // tiny
            for (int i = 0; i < n; ++i) x[i] = (float) (r.normal() * 1e-30);
            break;
        case 2:  // beyond the FP16 range of the scales
            for (int i = 0; i < n; ++i) x[i] = (float) (r.normal() * 1e6);
            break;
        case 3:
            for (int i = 0; i < n; ++i) x[i] = (float) r.normal();
            break;
        case 4: {  // small values with outliers
            for (int i = 0; i < n; ++i) x[i] = (float) (r.normal() * 0.02);
            x[r.below(n)] = 1.5f;
            x[r.below(n)] = -2.25f;
            break;
        }
        case 5:  // positive only
            for (int i = 0; i < n; ++i) x[i] = (float) (r.uniform() + 1e-3);
            break;
        case 6:  // negative only
            for (int i = 0; i < n; ++i) x[i] = (float) -(r.uniform() + 1e-3);
            break;
        case 7: {  // a power-of-two scale per row
            const double s = std::ldexp(1.0, (int) r.below(41) - 20);
            for (int i = 0; i < n; ++i) x[i] = (float) (r.normal() * s);
            break;
        }
        case 8:  // constant
            for (int i = 0; i < n; ++i) x[i] = 0.5f;
            break;
        case 9:  // a single non-zero value per 32
            for (int i = 0; i < n; ++i) x[i] = (i % 32 == 7) ? -3.0f : 0.0f;
            break;
        case 10:  // halves: rounding ties
            for (int i = 0; i < n; ++i) x[i] = (float) ((int) r.below(33) - 16) * 0.5f;
            break;
        case 11:  // heavy tails
            for (int i = 0; i < n; ++i) x[i] = (float) (r.normal() * std::exp(1.5 * r.normal()));
            break;
        case 12:  // huge
            for (int i = 0; i < n; ++i) x[i] = (float) (r.normal() * 1e30);
            break;
        case 13:  // subnormal
            for (int i = 0; i < n; ++i) x[i] = (float) (r.normal() * 1e-40);
            break;
        default:
            for (int i = 0; i < n; ++i) x[i] = 0.0f;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// dequantize records

const uint16_t k_special_f16[16] = {
    0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3C00, 0xBC00,
    0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7C01, 0x7D55,
};

// byte offsets of the FP16 scale fields of a block (empty: the format has none)
std::vector<int> f16_fields(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_1: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: return {0, 2};
        case GGML_TYPE_Q2_K: return {80, 82};
        case GGML_TYPE_Q3_K: return {108};
        case GGML_TYPE_Q6_K: return {208};
        case GGML_TYPE_TQ1_0: return {52};
        case GGML_TYPE_TQ2_0: return {64};
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q5_0: case GGML_TYPE_Q8_0: case GGML_TYPE_Q1_0: case GGML_TYPE_Q2_0:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ4_XS:
            return {0};
        default: return {};
    }
}

void put16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) v;
    p[1] = (uint8_t) (v >> 8);
}

// Overwrites the scales of one block with special values (variant i).
void set_special_scales(ggml_type t, uint8_t * b, int i) {
    static const uint8_t e8m0[8]  = {0, 1, 2, 126, 127, 128, 254, 255};
    static const uint8_t ue4m3[8] = {0x00, 0x7F, 0x80, 0xFF, 0x01, 0x08, 0x7E, 0xFE};
    if (t == GGML_TYPE_MXFP4) {
        b[0] = e8m0[i % 8];
        return;
    }
    if (t == GGML_TYPE_NVFP4) {
        for (int s = 0; s < 4; ++s) b[s] = ue4m3[(i + 3 * s) % 8];
        return;
    }
    if (t == GGML_TYPE_IQ1_M) {
        // the FP16 super-scale lives in the top nibble of the four u16 scale words (bytes 48..55)
        const uint16_t v = k_special_f16[i % 16];
        for (int k = 0; k < 4; ++k) {
            uint8_t * w  = b + 48 + 2 * k;
            uint16_t  sc = (uint16_t) (w[0] | (w[1] << 8));
            sc           = (uint16_t) ((sc & 0x0FFF) | (((v >> (4 * k)) & 0xF) << 12));
            put16(w, sc);
        }
        return;
    }
    const std::vector<int> f = f16_fields(t);
    for (size_t k = 0; k < f.size(); ++k) {
        put16(b + f[k], k_special_f16[(i + 5 * (int) k) % 16]);
    }
}

struct dq_plan {
    ggml_type type;
    int       n_blocks;  // total
};

// The blocks of one dequantize record: quantised rows (reference path, then with an importance matrix), random
// bytes, and special-scale blocks.
std::vector<uint8_t> make_blocks(ggml_type t, int n_blocks, uint64_t seed) {
    const int64_t bs  = ggml_blck_size(t);
    const size_t  tsz = ggml_type_size(t);
    rng           r(seed);

    const int n_quant   = n_blocks / 4;      // reference path
    const int n_imatrix = n_blocks / 4;      // with an importance matrix
    const int n_special = n_blocks / 8;
    const int n_random  = n_blocks - n_quant - n_imatrix - n_special;

    std::vector<uint8_t> blocks;
    blocks.reserve((size_t) n_blocks * tsz);

    // quantised rows of 256 values
    auto quantize_rows = [&](int count, bool with_imatrix) {
        const int64_t per_row = 256 / bs;  // blocks per row
        const int     rows    = (int) ((count + per_row - 1) / per_row);
        std::vector<float> x(256), w(256, 1.0f);
        std::vector<uint8_t> q(ggml_row_size(t, 256));
        int done = 0;
        for (int row = 0; row < rows; ++row) {
            const int n_kinds = is_iq(t) ? 12 : 14;
            make_row(r, row % n_kinds, x.data());
            for (int i = 0; i < 256; ++i) {
                w[(size_t) i] = with_imatrix ? (float) (0.1 + 10.0 * r.uniform()) : 1.0f;
            }
            const bool need_w = with_imatrix || ggml_quantize_requires_imatrix(t) || is_iq(t);
            ggml_quantize_chunk(t, x.data(), q.data(), 0, 1, 256, need_w ? w.data() : nullptr);
            for (int64_t k = 0; k < per_row && done < count; ++k, ++done) {
                append(blocks, q.data() + k * tsz, tsz);
            }
        }
    };
    quantize_rows(n_quant, false);
    quantize_rows(n_imatrix, true);

    // random bytes
    std::vector<uint8_t> blk(tsz);
    for (int i = 0; i < n_random; ++i) {
        for (size_t k = 0; k < tsz; ++k) blk[k] = (uint8_t) r.next();
        append(blocks, blk.data(), tsz);
    }

    // special scales over all-zero, all-one and random codes
    for (int i = 0; i < n_special; ++i) {
        for (size_t k = 0; k < tsz; ++k) {
            blk[k] = (i % 3 == 0) ? (uint8_t) r.next() : (i % 3 == 1) ? 0xFF : 0x00;
        }
        set_special_scales(t, blk.data(), i);
        append(blocks, blk.data(), tsz);
    }
    return blocks;
}

void add_dequant(writer & w, ggml_type t, const std::vector<uint8_t> & input, int64_t n, bool enumerated,
                 uint32_t n_full, uint32_t chunk) {
    std::vector<float> y((size_t) n);
    if (t == GGML_TYPE_F32) {
        std::memcpy(y.data(), input.data(), (size_t) n * 4);  // ggml has no to_float for F32: it is the identity
    } else {
        const ggml_type_traits * tr = ggml_get_type_traits(t);
        if (!tr->to_float) {
            std::fprintf(stderr, "no to_float for %s\n", ggml_type_name(t));
            std::exit(1);
        }
        tr->to_float(input.data(), y.data(), n);
    }
    std::vector<uint8_t> payload;
    if (!enumerated) {
        append(payload, input.data(), input.size());
    }
    for (int64_t i = 0; i < n; i += chunk) {
        append_u64(payload, hash_floats(y.data() + i, (size_t) chunk));
    }
    append_floats(payload, y.data(), n_full);
    w.record(K_DEQUANT, (uint32_t) t, enumerated ? (uint32_t) F_ENUMERATED : 0u, (uint32_t) n, n_full, chunk, payload);
    std::printf("  dequant  %-8s %6" PRId64 " values  %7zu bytes\n", ggml_type_name(t), n, payload.size() + 32);
}

// ---------------------------------------------------------------------------------------------------------------
// special and random FP32 inputs

std::vector<float> special_floats() {
    const uint32_t bits[] = {
        0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7F800001, 0xFF800001,
        0x7FA00000, 0x7FFFFFFF, 0xFFFFFFFF, 0x7F7FFFFF, 0xFF7FFFFF, 0x00800000, 0x80800000, 0x00000001,
        0x80000001, 0x007FFFFF, 0x807FFFFF, 0x3F800000, 0xBF800000, 0x3F000000, 0x33000000, 0x33000001,
        0x337FFFFF, 0x33800000, 0x387FFFFF, 0x38800000, 0x38FFFFFF, 0x477FE000, 0x477FEFFF, 0x477FF000,
        0x477FF001, 0x47800000, 0xC77FF000, 0x3C000000, 0x3B800000, 0x43E00000, 0x43E80000, 0x43F00000,
        0x3F808000, 0x3F818000, 0x3F800001, 0x3F807FFF, 0x3F80FFFF, 0x7F7F8000, 0x7F7F7FFF, 0x3A800000,
    };
    std::vector<float> v;
    for (uint32_t b : bits) v.push_back(float_of(b));
    return v;
}

// FP32 inputs for the scalar conversions: specials, values at and next to the rounding ties of each target format,
// and random bit patterns.
std::vector<float> conversion_inputs(rng & r) {
    std::vector<float> v = special_floats();
    // E4M3: every code's value, the midpoints to the next code, and one float either side of them
    for (int c = 0; c < 0x7E; ++c) {
        uint8_t code0 = (uint8_t) c, code1 = (uint8_t) (c + 1);
        float   f0, f1;
        ggml_get_type_traits(GGML_TYPE_F8_E4M3)->to_float(&code0, &f0, 1);
        ggml_get_type_traits(GGML_TYPE_F8_E4M3)->to_float(&code1, &f1, 1);
        const float mid = (float) (((double) f0 + (double) f1) * 0.5);
        for (float x : {f0, mid, std::nextafter(mid, 0.0f), std::nextafter(mid, 1e30f)}) {
            v.push_back(x);
            v.push_back(-x);
        }
    }
    for (float x : {448.0f, 464.0f, 463.9f, 464.1f, 480.0f, 1e9f, 0.001953125f, 0.0009765625f, 0.0009765626f}) {
        v.push_back(x);
        v.push_back(-x);
    }
    // FP16 and BF16 ties (half-way between neighbours) and their neighbours, over the whole range
    for (int i = 0; i < 400; ++i) {
        const uint16_t h  = (uint16_t) (r.below(0x7BFF));
        const float    lo = ggml_fp16_to_fp32(h), hi = ggml_fp16_to_fp32((uint16_t) (h + 1));
        const float    mid = (float) (((double) lo + (double) hi) * 0.5);
        for (float x : {mid, std::nextafter(mid, 0.0f), std::nextafter(mid, 1e30f)}) v.push_back((r.next() & 1) ? -x : x);
        ggml_bf16_t b;
        b.bits = (uint16_t) (r.below(0x7F7F));
        const float blo = ggml_bf16_to_fp32(b);
        b.bits          = (uint16_t) (b.bits + 1);
        const float bhi = ggml_bf16_to_fp32(b);
        const float bmid = (float) (((double) blo + (double) bhi) * 0.5);
        for (float x : {bmid, std::nextafter(bmid, 0.0f), std::nextafter(bmid, 1e30f)}) v.push_back((r.next() & 1) ? -x : x);
    }
    // random: any bits, and values in the FP16 range
    while (v.size() < 4608) {
        v.push_back(float_of((uint32_t) r.next()));
        v.push_back((float) (r.normal() * std::ldexp(1.0, (int) r.below(40) - 26)));
    }
    return v;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s OUT.bin   (writes the qwen4moe quantisation goldens)\n", argv[0]);
        return 2;
    }
    writer w;

    std::printf("dequantize records\n");
    rng r(0x51ED270B0B5ull);

    // F32: the identity, over special and random bit patterns
    {
        std::vector<float> v = special_floats();
        while (v.size() < 512) v.push_back(float_of((uint32_t) r.next()));
        std::vector<uint8_t> in(v.size() * 4);
        std::memcpy(in.data(), v.data(), in.size());
        add_dequant(w, GGML_TYPE_F32, in, (int64_t) v.size(), false, 512, 256);
    }
    // F16, BF16: every code; F8_E4M3: every code
    {
        std::vector<uint8_t> in(65536 * 2);
        for (uint32_t c = 0; c < 65536; ++c) put16(in.data() + 2 * c, (uint16_t) c);
        add_dequant(w, GGML_TYPE_F16, in, 65536, true, 1024, 256);
        add_dequant(w, GGML_TYPE_BF16, in, 65536, true, 1024, 256);
        std::vector<uint8_t> in8(256);
        for (uint32_t c = 0; c < 256; ++c) in8[c] = (uint8_t) c;
        add_dequant(w, GGML_TYPE_F8_E4M3, in8, 256, true, 256, 256);
    }
    // block formats
    const dq_plan plans[] = {
        {GGML_TYPE_Q4_0, 512},    {GGML_TYPE_Q4_1, 512},   {GGML_TYPE_Q5_0, 512},    {GGML_TYPE_Q5_1, 512},
        {GGML_TYPE_Q8_0, 512},    {GGML_TYPE_IQ4_NL, 512}, {GGML_TYPE_MXFP4, 512},   {GGML_TYPE_NVFP4, 256},
        {GGML_TYPE_Q2_0, 256},    {GGML_TYPE_Q1_0, 256},   {GGML_TYPE_Q2_K, 256},    {GGML_TYPE_Q3_K, 256},
        {GGML_TYPE_Q4_K, 256},    {GGML_TYPE_Q5_K, 256},   {GGML_TYPE_Q6_K, 256},    {GGML_TYPE_TQ1_0, 256},
        {GGML_TYPE_TQ2_0, 256},   {GGML_TYPE_IQ2_XXS, 256}, {GGML_TYPE_IQ2_XS, 256}, {GGML_TYPE_IQ2_S, 256},
        {GGML_TYPE_IQ3_XXS, 256}, {GGML_TYPE_IQ3_S, 256},  {GGML_TYPE_IQ1_S, 256},   {GGML_TYPE_IQ1_M, 256},
        {GGML_TYPE_IQ4_XS, 256},
    };
    uint64_t seed = 1000;
    for (const dq_plan & p : plans) {
        const std::vector<uint8_t> blocks = make_blocks(p.type, p.n_blocks, seed++);
        const int64_t              bs     = ggml_blck_size(p.type);
        add_dequant(w, p.type, blocks, (int64_t) p.n_blocks * bs, false, 512, (uint32_t) bs);
    }

    // quantize records: one shared input of 33 rows of 256, every value finite and in the range where the
    // reference quantizers are well defined
    std::printf("quantize records\n");
    {
        const int          n_rows = 33;
        rng                q(77);
        std::vector<float> x((size_t) n_rows * 256);
        for (int row = 0; row < 24; ++row) {
            make_row(q, row % 12, x.data() + 256 * row);
        }
        float * c = x.data() + 24 * 256;  // crafted rows
        // Q8_0 ties: amax 127 makes d = 1, so the codes are roundf of the halves
        for (int i = 0; i < 256; ++i) c[i] = (i % 32 == 0) ? 127.0f : (float) ((int) (i % 32) - 16) + 0.5f;
        c += 256;
        // MXFP4: block maxima just below and at powers of two
        for (int b = 0; b < 8; ++b) {
            const int   e   = -12 + 5 * b;
            const float top = std::ldexp(1.0f, e);
            for (int i = 0; i < 32; ++i) c[32 * b + i] = (float) (q.normal() * 0.25) * top;
            c[32 * b + 3] = (b & 1) ? top : std::nextafter(top, 0.0f);
            c[32 * b + 9] = -std::nextafter(top, 0.0f) * 0.5f;
        }
        c += 256;
        // NVFP4: sub-block maxima across the UE4M3 range, including above 448 * 6 and the subnormal scales
        for (int s = 0; s < 16; ++s) {
            const float top = std::ldexp(1.0f, -12 + 2 * s) * (1.0f + 0.37f * (float) (s % 3));
            for (int i = 0; i < 16; ++i) c[16 * s + i] = (float) (q.normal() * 0.3) * top;
            c[16 * s + 5] = top;
        }
        c += 256;
        // ternary ties: exact halves of the block maximum
        for (int i = 0; i < 256; ++i) c[i] = (i == 0) ? 2.0f : (float) ((int) (i % 5) - 2) * 0.5f;
        c += 256;
        // FP16 / BF16 / E4M3 ties next to their neighbours
        for (int i = 0; i < 256; i += 4) {
            const uint16_t h   = (uint16_t) (q.below(0x7BFF));
            const float    mid = (float) (((double) ggml_fp16_to_fp32(h) + (double) ggml_fp16_to_fp32((uint16_t) (h + 1))) * 0.5);
            c[i]     = mid;
            c[i + 1] = -std::nextafter(mid, 0.0f);
            c[i + 2] = std::nextafter(mid, 1e30f);
            c[i + 3] = (float) (q.normal() * 300.0);
        }
        c += 256;
        // constant blocks and the extremes of the well-defined range
        for (int i = 0; i < 256; ++i) c[i] = (i < 64) ? -7.0f : (i < 128) ? 1e30f * (float) ((i & 1) ? 1 : -1) : (i < 192) ? 1e-30f : 65504.0f;
        c += 256;
        // positive and negative zero with a few values
        for (int i = 0; i < 256; ++i) c[i] = (i % 17 == 0) ? (float) (q.normal()) : ((i & 1) ? -0.0f : 0.0f);
        c += 256;
        for (int i = 0; i < 256; ++i) c[i] = (float) (q.normal() * 1e4);
        c += 256;
        // NVFP4 scale encoder edge cases: sub-block maxima of 6 * s for scale inputs s at the edges of the reference's
        // UE4M3 rounding (rounded to zero, the half-up subnormal rounding and its cap at 7, the subnormal / normal
        // boundary, the first dropped bit with its carry, exponent field 15 and above 448)
        {
            const float s_in[16] = {0.0f,         0.0009765625f, 0.00048828125f, 0.0146484375f, 0.01513671875f, 0.015625f,
                                    1.0625f,      1.9375f,       240.0f,         248.0f,        256.0f,         300.0f,
                                    448.0f,       1000.0f,       0.0703125f,     3.0e-8f};
            for (int s = 0; s < 16; ++s) {
                const float top = 6.0f * s_in[s];
                for (int i = 0; i < 16; ++i) {
                    const double v = q.normal() * 0.3;
                    c[16 * s + i]  = (float) (v < -0.99 ? -0.99 : v > 0.99 ? 0.99 : v) * top;
                }
                c[16 * s + s] = (s & 1) ? -top : top;
            }
        }

        std::vector<uint8_t> in;
        append_floats(in, x.data(), x.size());
        w.record(K_QINPUT, 0, 0, (uint32_t) x.size(), 0, 0, in);

        // (F32 is the identity: the test checks it without a record)
        const ggml_type qtypes[] = {
            GGML_TYPE_F16,  GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q8_0,  GGML_TYPE_Q4_0,  GGML_TYPE_Q4_1,
            GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q1_0,    GGML_TYPE_Q2_0,  GGML_TYPE_MXFP4, GGML_TYPE_NVFP4,
            GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0,
        };
        for (ggml_type t : qtypes) {
            std::vector<uint8_t> out(ggml_row_size(t, (int64_t) x.size()));
            const size_t         got = ggml_quantize_chunk(t, x.data(), out.data(), 0, n_rows, 256, nullptr);
            if (got != out.size()) {
                std::fprintf(stderr, "quantize %s: %zu bytes, expected %zu\n", ggml_type_name(t), got, out.size());
                return 1;
            }
            w.record(K_QUANT, (uint32_t) t, 0, (uint32_t) x.size(), 0, 0, out);
            std::printf("  quantize %-8s %6zu values  %7zu bytes\n", ggml_type_name(t), x.size(), out.size() + 32);
        }
    }

    // scalar conversions
    std::printf("conversion records\n");
    {
        rng                      c(31337);
        const std::vector<float> v = conversion_inputs(c);
        std::vector<uint8_t>     in;
        append_floats(in, v.data(), v.size());
        {
            std::vector<uint8_t> p = in;
            for (float f : v) {
                const uint16_t h = ggml_fp32_to_fp16(f);
                p.push_back((uint8_t) h);
                p.push_back((uint8_t) (h >> 8));
            }
            w.record(K_CONVERT, GGML_TYPE_F16, 0, (uint32_t) v.size(), 0, 0, p);
        }
        {
            std::vector<uint8_t> p = in;
            for (float f : v) {
                const ggml_bf16_t h = ggml_fp32_to_bf16(f);
                p.push_back((uint8_t) h.bits);
                p.push_back((uint8_t) (h.bits >> 8));
            }
            w.record(K_CONVERT, GGML_TYPE_BF16, 0, (uint32_t) v.size(), 0, 0, p);
        }
        {
            std::vector<uint8_t> p = in;
            std::vector<uint8_t> codes(v.size());
            ggml_get_type_traits(GGML_TYPE_F8_E4M3)->from_float_ref(v.data(), codes.data(), (int64_t) v.size());
            append(p, codes.data(), codes.size());
            w.record(K_CONVERT, GGML_TYPE_F8_E4M3, 0, (uint32_t) v.size(), 0, 0, p);
        }
        std::printf("  convert  f16 / bf16 / f8_e4m3: %zu inputs each\n", v.size());
    }
    ggml_quantize_free();

    writer file;
    file.bytes("Q4QG", 4);
    file.u32(k_version);
    file.u32(w.records);
    file.u32(0);
    file.bytes(w.out.data(), w.out.size());

    FILE * f = std::fopen(argv[1], "wb");
    if (!f || std::fwrite(file.out.data(), 1, file.out.size(), f) != file.out.size() || std::fclose(f) != 0) {
        std::fprintf(stderr, "cannot write %s\n", argv[1]);
        return 1;
    }
    std::printf("wrote %s: %u records, %zu bytes\n", argv[1], w.records, file.out.size());
    return 0;
}
