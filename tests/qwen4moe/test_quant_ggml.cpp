// Project Maya - qwen4moe
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - ggml/src/ggml-quants.c, ggml/src/ggml-cpu/ggml-cpu.c and
// ggml/src/ggml-cpu/quants.c.
// Tests the engine's weight formats (src/qwen4moe/q4_quant.cpp) against ggml on rows of the published
// unsloth/Qwen4-35B-A3B-GGUF files, plus ggml-quantized, random and edge-case blocks of every type the engine decodes:
// tests/qwen4moe/quant/ggml_goldens.bin, written by tools/qwen4/quant_goldens.cpp (format described there and in
// tests/qwen4moe/quant/README.md). Self-contained: no llama.cpp and no network at test time.
//   test_quant_ggml                 checks the committed goldens (run from the repository root)
//   test_quant_ggml GOLDENS.bin     the same with another golden file
//
// 1. dequantize_row is bit-identical to ggml's to_float on every golden block (any NaN matches any NaN: a NaN made by
//    arithmetic, such as inf * 0, has a platform-dependent sign and payload).
// 2. quantize_row gives the bytes of ggml's reference quantizers (ggml_quantize_chunk without an importance matrix)
//    for every type the engine can write, on real rows of the model.
// 3. dot_row_f32 against the float ggml-cpu's vec_dot returns. ggml converts the activations to the weight type's
//    vec_dot_type first (ggml-cpu.c type_traits_cpu, lines 218-425: F32 for F32 / F16 / F8_E4M3, BF16 for BF16,
//    Q8_1 for Q4_1 / Q5_1, Q8_0 for Q1_0 / Q2_0 / Q4_0 / Q5_0 / Q8_0 / IQ4_NL / MXFP4 / NVFP4, Q8_K for the K, IQ and
//    TQ formats) and sums integer products per block, while the engine multiplies decoded FP32 weights with FP32
//    activations in eight float lanes per 256 values and adds the runs in double. No type shares ggml's summation
//    order, so nothing is bit-exact by design (the check counts how many results happen to be), and two bars apply:
//    a. the same inputs: dot_row_f32 of the row with the activations ggml actually used (its Q8_0 / Q8_1 / Q8_K /
//       BF16 activation bytes, decoded) must be within k_bar_same * sum|w_i x_i| of ggml's float, after adding the
//       one rounding ggml's Q4_1 / Q5_1 dot makes on purpose (it uses Q8_1's s = fp16(d * sum q) for the min term,
//       quants.c ggml_vec_dot_q4_1_q8_1_generic / _q5_1_). 2^-16 * sum|w_i x_i| bounds the float rounding of either
//       summation order with a wide margin (each is a few hundred ulps of the sum of magnitudes at worst; the measured
//       maximum is printed);
//    b. the engine's real inputs: dot_row_f32 with the FP32 activations differs from ggml's float by the activation
//       rounding ggml adds; Cauchy-Schwarz bounds it by ||w|| * ||x - x_q|| (x_q: the activations ggml used), so the
//       bar is that plus bar a. The measured ratio to ||w|| * ||x - x_q|| is printed per type.
//    The spread between ggml's own two implementations (the native vec_dot of the generator's build and the scalar
//    _generic one) is printed next to it.

#include "q4_gguf.h"
#include "q4_quant.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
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

enum : uint32_t { K_INFO = 1, K_ACTS = 2, K_ACTQ = 3, K_SAMPLE = 4, K_QSRC = 5 };
enum : uint32_t { S_REAL = 0, S_GGML = 1, S_GGML_IMATRIX = 2, S_RANDOM = 3, S_EDGE = 4, S_COUNT = 5 };

const char * const k_source_name[S_COUNT] = { "real", "ggml", "imatrix", "random", "edge" };

constexpr double k_bar_same = 1.0 / 65536.0;  // bar a, relative to sum |w_i x_i|

// What ggml-cpu converts the activations to for each weight type: .vec_dot_type in type_traits_cpu,
// ggml/src/ggml-cpu/ggml-cpu.c at c1ba741d (the line is cited). Every golden sample must agree with it.
struct dot_spec {
    uint32_t type, vec_dot_type;
    int      line;
};

const dot_spec k_dot_specs[] = {
    { q4::T_F32, q4::T_F32, 222 },      { q4::T_F16, q4::T_F32, 228 },      { q4::T_Q1_0, q4::T_Q8_0, 234 },
    { q4::T_Q2_0, q4::T_Q8_0, 240 },    { q4::T_Q4_0, q4::T_Q8_0, 246 },    { q4::T_Q4_1, q4::T_Q8_1, 256 },
    { q4::T_Q5_0, q4::T_Q8_0, 266 },    { q4::T_Q5_1, q4::T_Q8_1, 272 },    { q4::T_Q8_0, q4::T_Q8_0, 278 },
    { q4::T_MXFP4, q4::T_Q8_0, 293 },   { q4::T_NVFP4, q4::T_Q8_0, 299 },   { q4::T_F8_E4M3, q4::T_F32, 305 },
    { q4::T_Q2_K, q4::T_Q8_K, 311 },    { q4::T_Q3_K, q4::T_Q8_K, 317 },    { q4::T_Q4_K, q4::T_Q8_K, 323 },
    { q4::T_Q5_K, q4::T_Q8_K, 333 },    { q4::T_Q6_K, q4::T_Q8_K, 339 },    { q4::T_IQ2_XXS, q4::T_Q8_K, 349 },
    { q4::T_IQ2_XS, q4::T_Q8_K, 355 },  { q4::T_IQ3_XXS, q4::T_Q8_K, 362 }, { q4::T_IQ3_S, q4::T_Q8_K, 368 },
    { q4::T_IQ2_S, q4::T_Q8_K, 374 },   { q4::T_IQ1_S, q4::T_Q8_K, 380 },   { q4::T_IQ1_M, q4::T_Q8_K, 386 },
    { q4::T_IQ4_NL, q4::T_Q8_0, 392 },  { q4::T_IQ4_XS, q4::T_Q8_K, 398 },  { q4::T_BF16, q4::T_BF16, 407 },
    { q4::T_TQ1_0, q4::T_Q8_K, 413 },   { q4::T_TQ2_0, q4::T_Q8_K, 419 },
};

const dot_spec * spec_of(uint32_t type) {
    for (const dot_spec & d : k_dot_specs) {
        if (d.type == type) return &d;
    }
    return nullptr;
}

// the types the published files use: each needs >= 64 real blocks
const uint32_t k_real_types[] = {
    q4::T_F32,     q4::T_F16,    q4::T_BF16,  q4::T_Q8_0,   q4::T_Q5_1,    q4::T_Q4_K,
    q4::T_Q5_K,    q4::T_Q6_K,   q4::T_IQ1_S, q4::T_IQ1_M,  q4::T_IQ2_XXS, q4::T_IQ2_XS,
    q4::T_IQ2_S,   q4::T_IQ3_XXS, q4::T_IQ3_S, q4::T_IQ4_NL, q4::T_IQ4_XS,
};

uint16_t rd16(const uint8_t * p) { return (uint16_t) (p[0] | (p[1] << 8)); }

uint32_t rd32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

uint64_t rd64(const uint8_t * p) { return (uint64_t) rd32(p) | ((uint64_t) rd32(p + 4) << 32); }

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

// FNV-1a 64 over the float bits, every NaN first replaced by 0x7fc00000 (as the generator does)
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

const char * tname(uint32_t t) {
    const char * n = q4::type_name(t);
    return n ? n : "?";
}

// ---------------------------------------------------------------------------------------------------------------
// the golden file

struct reader {
    const uint8_t * p;
    size_t          n, pos = 0;
    bool            ok     = true;
    bool            need(size_t k) {
        if (!ok || k > n - pos) {
            ok = false;
            return false;
        }
        return true;
    }
    uint32_t u32() {
        if (!need(4)) return 0;
        const uint32_t v = rd32(p + pos);
        pos += 4;
        return v;
    }
    const uint8_t * take(size_t k) {
        if (!need(k)) return nullptr;
        const uint8_t * v = p + pos;
        pos += k;
        return v;
    }
};

struct actq_rows {
    uint32_t        type = 0, n_act = 0, n = 0, row_bytes = 0;
    const uint8_t * data = nullptr;
};

struct sample {
    uint32_t        type = 0, source = 0, n_rows = 0, n_per_row = 0, chunk = 0, n_full = 0, vdt = 0, n_act = 0;
    std::string     name;
    const uint8_t * bytes = nullptr;
    size_t          row_bytes = 0;
    const uint8_t * hashes = nullptr;  // one u64 per chunk
    const uint8_t * full   = nullptr;  // n_full f32
    const uint8_t * dots   = nullptr;  // n_rows x n_act x (u32 native, u32 generic)
};

struct goldens {
    std::vector<uint8_t>            file;
    std::string                     info;
    std::vector<std::vector<float>> acts;
    std::vector<actq_rows>          actq;
    std::vector<sample>             samples;
    std::vector<float>              qsrc;
    uint32_t                        qsrc_rows = 0, qsrc_per_row = 0;
};

bool load(const std::string & path, goldens & g) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "FAIL: cannot open %s (run from the repository root, or pass the path)\n", path.c_str());
        return false;
    }
    uint8_t buf[65536];
    size_t  got;
    while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) {
        g.file.insert(g.file.end(), buf, buf + got);
    }
    std::fclose(f);
    if (g.file.size() < 16 || std::memcmp(g.file.data(), "Q4GG", 4) != 0 || rd32(g.file.data() + 4) != 1 ||
        rd32(g.file.data() + 12) != 16) {
        std::fprintf(stderr, "FAIL: %s is not a version 1 ggml golden file\n", path.c_str());
        return false;
    }
    const uint32_t count = rd32(g.file.data() + 8);
    size_t         pos   = 16;
    for (uint32_t i = 0; i < count; ++i) {
        if (g.file.size() - pos < 16) {
            std::fprintf(stderr, "FAIL: %s is truncated\n", path.c_str());
            return false;
        }
        const uint32_t kind  = rd32(g.file.data() + pos);
        const uint64_t bytes = rd64(g.file.data() + pos + 8);
        pos += 16;
        if (bytes > g.file.size() - pos) {
            std::fprintf(stderr, "FAIL: %s is truncated\n", path.c_str());
            return false;
        }
        reader r{ g.file.data() + pos, (size_t) bytes };
        pos += (size_t) bytes;
        if (kind == K_INFO) {
            const uint8_t * text = r.take(r.n);
            if (text) g.info.assign((const char *) text, r.n);
        } else if (kind == K_ACTS) {
            const uint32_t n_act = r.u32(), n = r.u32();
            const uint8_t * v    = r.take((size_t) n_act * n * 4);
            if (v) {
                g.acts.assign(n_act, std::vector<float>(n));
                for (uint32_t a = 0; a < n_act; ++a) {
                    for (uint32_t k = 0; k < n; ++k) g.acts[a][k] = float_of(rd32(v + 4 * ((size_t) a * n + k)));
                }
            }
        } else if (kind == K_ACTQ) {
            actq_rows q;
            q.type      = r.u32();
            q.n_act     = r.u32();
            q.n         = r.u32();
            q.row_bytes = r.u32();
            q.data      = r.take((size_t) q.n_act * q.row_bytes);
            g.actq.push_back(q);
        } else if (kind == K_SAMPLE) {
            sample s;
            s.type                = r.u32();
            s.source              = r.u32();
            s.n_rows              = r.u32();
            s.n_per_row           = r.u32();
            s.chunk               = r.u32();
            s.n_full              = r.u32();
            s.vdt                 = r.u32();
            s.n_act               = r.u32();
            const uint32_t name_n = r.u32();
            const uint8_t * nm    = r.take(name_n);
            if (nm) s.name.assign((const char *) nm, name_n);
            const q4::type_info * ti = q4::get_type_info(s.type);
            if (!ti || s.chunk == 0 || s.n_per_row % ti->block != 0 ||
                ((uint64_t) s.n_rows * s.n_per_row) % s.chunk != 0) {
                r.ok = false;
            } else {
                s.row_bytes            = (size_t) (s.n_per_row / ti->block * ti->bytes);
                const uint64_t n_vals  = (uint64_t) s.n_rows * s.n_per_row;
                s.bytes                = r.take(s.row_bytes * s.n_rows);
                s.hashes               = r.take((size_t) (n_vals / s.chunk) * 8);
                s.full                 = r.take((size_t) s.n_full * 4);
                s.dots                 = r.take((size_t) s.n_rows * s.n_act * 8);
                if (s.n_full > n_vals) r.ok = false;
            }
            g.samples.push_back(s);
        } else if (kind == K_QSRC) {
            g.qsrc_rows        = r.u32();
            g.qsrc_per_row     = r.u32();
            const uint8_t * v  = r.take((size_t) g.qsrc_rows * g.qsrc_per_row * 4);
            if (v) {
                g.qsrc.resize((size_t) g.qsrc_rows * g.qsrc_per_row);
                for (size_t k = 0; k < g.qsrc.size(); ++k) g.qsrc[k] = float_of(rd32(v + 4 * k));
            }
        } else {
            r.ok = false;
        }
        if (!r.ok || r.pos != r.n) {
            std::fprintf(stderr, "FAIL: %s: record %u (kind %u) is malformed\n", path.c_str(), i, kind);
            return false;
        }
    }
    if (pos != g.file.size()) {
        std::fprintf(stderr, "FAIL: %s has trailing bytes\n", path.c_str());
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// per-type results

struct type_stats {
    int64_t blocks[S_COUNT] = { 0, 0, 0, 0, 0 };
    int64_t bad_chunks      = 0;
    int64_t dots = 0, dots_exact = 0;
    double  max_same = 0.0;     // |q4(x_q) - ggml| / sum|w x_q|
    double  max_real = 0.0;     // |q4(x) - ggml| / (||w|| ||x - x_q||), rows with x != x_q
    double  max_real_rel = 0.0; // |q4(x) - ggml| / (||w|| ||x||)
    double  max_spread = 0.0;   // |ggml native - ggml generic| / sum|w x_q|
    int     enc_checked = 0;
};

std::vector<type_stats> g_stats(q4::T_COUNT);

// ---------------------------------------------------------------------------------------------------------------
// 1. decoding

void check_decode(const sample & s, std::vector<float> & y) {
    const uint64_t n = (uint64_t) s.n_rows * s.n_per_row;
    y.assign((size_t) n, 0.0f);
    if (!q4::quant_can_dequantize(s.type)) {
        std::fprintf(stderr, "FAIL: the engine cannot decode %s (%s)\n", tname(s.type), s.name.c_str());
        ++g_fail;
        return;
    }
    q4::dequantize_row(s.type, s.bytes, y.data(), (int64_t) n);
    type_stats & st      = g_stats[s.type];
    int          reports = 0;
    for (uint64_t c = 0; c < n / s.chunk; ++c) {
        if (hash_floats(y.data() + c * s.chunk, s.chunk) == rd64(s.hashes + 8 * c)) {
            continue;
        }
        ++st.bad_chunks;
        ++g_fail;
        if (reports++ < 3) {
            std::fprintf(stderr, "FAIL %s %s: values %" PRIu64 "..%" PRIu64 " differ from ggml's to_float\n",
                         tname(s.type), s.name.c_str(), c * s.chunk, (c + 1) * s.chunk - 1);
            for (uint64_t k = c * s.chunk; k < (c + 1) * s.chunk && k < s.n_full; ++k) {
                const uint32_t want = rd32(s.full + 4 * k);
                if (bits_of(y[k]) != want && !(is_nan_bits(want) && is_nan_bits(bits_of(y[k])))) {
                    std::fprintf(stderr, "    [%" PRIu64 "] engine %.9g (0x%08x) ggml %.9g (0x%08x)\n", k,
                                 (double) y[k], bits_of(y[k]), (double) float_of(want), want);
                }
            }
        }
    }
    // the values kept in full must also match (they are covered by the hashes; this checks the file)
    for (uint32_t k = 0; k < s.n_full; ++k) {
        const uint32_t want = rd32(s.full + 4 * k);
        CHECK(bits_of(y[k]) == want || (is_nan_bits(want) && is_nan_bits(bits_of(y[k]))));
    }
    const q4::type_info * ti = q4::get_type_info(s.type);
    st.blocks[s.source] += (int64_t) (n / ti->block);
}

// ---------------------------------------------------------------------------------------------------------------
// 3. dot products

// the activations ggml used, as floats (its Q8_0 / Q8_1 / Q8_K / BF16 bytes decoded; F32 as given)
std::vector<std::vector<float>> effective_activations(const goldens & g, uint32_t vdt) {
    if (vdt == q4::T_F32) {
        return g.acts;
    }
    for (const actq_rows & q : g.actq) {
        if (q.type != vdt) continue;
        std::vector<std::vector<float>> out(q.n_act, std::vector<float>(q.n));
        for (uint32_t a = 0; a < q.n_act; ++a) {
            const uint8_t * row = q.data + (size_t) a * q.row_bytes;
            float *         x   = out[a].data();
            if (vdt == q4::T_Q8_0 || vdt == q4::T_BF16) {
                q4::dequantize_row(vdt, row, x, q.n);
            } else if (vdt == q4::T_Q8_1) {  // ggml_half d, ggml_half s, int8 qs[32]
                for (uint32_t b = 0; b < q.n / 32; ++b) {
                    const uint8_t * blk = row + 36 * b;
                    const float     d   = q4::fp16_to_fp32(rd16(blk));
                    for (int k = 0; k < 32; ++k) x[32 * b + k] = d * (float) (int8_t) blk[4 + k];
                }
            } else if (vdt == q4::T_Q8_K) {  // float d, int8 qs[256], int16 bsums[16]
                for (uint32_t b = 0; b < q.n / 256; ++b) {
                    const uint8_t * blk = row + 292 * b;
                    const float     d   = float_of(rd32(blk));
                    for (int k = 0; k < 256; ++k) x[256 * b + k] = d * (float) (int8_t) blk[4 + k];
                }
            } else {
                std::fprintf(stderr, "FAIL: no decoder for activation type %u\n", vdt);
                ++g_fail;
            }
        }
        return out;
    }
    std::fprintf(stderr, "FAIL: the goldens have no %s activations\n", tname(vdt));
    ++g_fail;
    return {};
}

// Q4_1 / Q5_1 against Q8_1: ggml's min term is m * s with s = fp16(d * sum q) stored in the activation block, where
// the decoded activations give m * d16 * sum q. Returns ggml's term minus the decoded one, summed over the row.
double q8_1_min_term_rounding(uint32_t type, const uint8_t * w, const uint8_t * xq, uint32_t n) {
    const q4::type_info * ti  = q4::get_type_info(type);
    double                sum = 0.0;
    for (uint32_t b = 0; b < n / 32; ++b) {
        const float     m   = q4::fp16_to_fp32(rd16(w + b * ti->bytes + 2));
        const uint8_t * blk = xq + 36 * b;
        const double    d   = q4::fp16_to_fp32(rd16(blk));
        const double    s   = q4::fp16_to_fp32(rd16(blk + 2));
        int             qs  = 0;
        for (int k = 0; k < 32; ++k) qs += (int8_t) blk[4 + k];
        sum += (double) m * (s - d * qs);
    }
    return sum;
}

void check_dots(const goldens & g, const sample & s, const std::vector<float> & w) {
    const dot_spec * spec = spec_of(s.type);
    if (!spec || spec->vec_dot_type != s.vdt) {
        std::fprintf(stderr, "FAIL %s: vec_dot_type %s, expected %s (ggml-cpu.c:%d)\n", s.name.c_str(), tname(s.vdt),
                     spec ? tname(spec->vec_dot_type) : "none", spec ? spec->line : 0);
        ++g_fail;
        return;
    }
    if (s.n_act == 0) return;
    const std::vector<std::vector<float>> xq = effective_activations(g, s.vdt);
    if (xq.size() < s.n_act || g.acts.size() < s.n_act) {
        std::fprintf(stderr, "FAIL %s: activations missing\n", s.name.c_str());
        ++g_fail;
        return;
    }
    const actq_rows * q8_1 = nullptr;
    for (const actq_rows & q : g.actq) {
        if (q.type == q4::T_Q8_1) q8_1 = &q;
    }
    type_stats & st = g_stats[s.type];
    for (uint32_t r = 0; r < s.n_rows; ++r) {
        const uint8_t * row = s.bytes + r * s.row_bytes;
        const float *   wr  = w.data() + (size_t) r * s.n_per_row;
        for (uint32_t a = 0; a < s.n_act; ++a) {
            const uint8_t * d      = s.dots + 8 * ((size_t) r * s.n_act + a);
            const float     native = float_of(rd32(d));
            const uint32_t  gbits  = rd32(d + 4);
            const float *   x      = g.acts[a].data();
            const float *   x_q    = xq[a].data();

            double mag = 0.0, ww = 0.0, xx = 0.0, ee = 0.0;
            for (uint32_t k = 0; k < s.n_per_row; ++k) {
                mag += std::fabs((double) wr[k] * (double) x_q[k]);
                ww += (double) wr[k] * (double) wr[k];
                xx += (double) x[k] * (double) x[k];
                ee += ((double) x[k] - (double) x_q[k]) * ((double) x[k] - (double) x_q[k]);
            }
            double correction = 0.0;
            if (s.vdt == q4::T_Q8_1 && q8_1) {
                correction = q8_1_min_term_rounding(s.type, row, q8_1->data + (size_t) a * q8_1->row_bytes,
                                                    s.n_per_row);
            }

            // a. the same inputs
            const float  same     = q4::dot_row_f32(s.type, row, x_q, s.n_per_row);
            const double err_same = std::fabs((double) same + correction - (double) native);
            const double bar_same = k_bar_same * (mag + std::fabs(correction));
            if (!(err_same <= bar_same)) {
                std::fprintf(stderr,
                             "FAIL %s row %u act %u: engine %.9g, ggml %.9g (same inputs; |diff| %.3g > bar %.3g)\n",
                             s.name.c_str(), r, a, (double) same, (double) native, err_same, bar_same);
                ++g_fail;
            }
            if (mag > 0.0) st.max_same = std::max(st.max_same, err_same / mag);
            if (bits_of(same) == bits_of(native)) ++st.dots_exact;
            ++st.dots;

            // b. the engine's own inputs (FP32 activations)
            const float  real     = q4::dot_row_f32(s.type, row, x, s.n_per_row);
            const double err_real = std::fabs((double) real - (double) native);
            const double cs       = std::sqrt(ww) * std::sqrt(ee);
            const double bar_real = cs + std::fabs(correction) + bar_same;
            if (!(err_real <= bar_real)) {
                std::fprintf(stderr,
                             "FAIL %s row %u act %u: engine %.9g, ggml %.9g (FP32 inputs; |diff| %.3g > bar %.3g)\n",
                             s.name.c_str(), r, a, (double) real, (double) native, err_real, bar_real);
                ++g_fail;
            }
            if (cs > 0.0) st.max_real = std::max(st.max_real, err_real / cs);
            if (ww > 0.0 && xx > 0.0) st.max_real_rel = std::max(st.max_real_rel, err_real / std::sqrt(ww * xx));

            // ggml against itself
            if (!is_nan_bits(gbits) && mag > 0.0) {
                st.max_spread = std::max(st.max_spread, std::fabs((double) float_of(gbits) - (double) native) / mag);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 2. encoding

void check_encode(const goldens & g, const sample & s) {
    if (s.source != S_GGML || !q4::quant_can_quantize(s.type)) return;
    const uint64_t n = (uint64_t) s.n_rows * s.n_per_row;
    if (g.qsrc.size() < n || s.n_per_row != g.qsrc_per_row) {
        std::fprintf(stderr, "FAIL %s: the quantizer input is missing\n", s.name.c_str());
        ++g_fail;
        return;
    }
    std::vector<uint8_t> out(s.row_bytes * s.n_rows, 0);
    for (uint32_t r = 0; r < s.n_rows; ++r) {
        q4::quantize_row(s.type, g.qsrc.data() + (size_t) r * s.n_per_row, out.data() + r * s.row_bytes,
                         s.n_per_row);
    }
    if (std::memcmp(out.data(), s.bytes, out.size()) != 0) {
        size_t k = 0;
        while (out[k] == s.bytes[k]) ++k;
        std::fprintf(stderr, "FAIL %s: quantize_row differs from ggml at byte %zu (engine 0x%02x, ggml 0x%02x)\n",
                     s.name.c_str(), k, out[k], s.bytes[k]);
        ++g_fail;
    }
    ++g_stats[s.type].enc_checked;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string path = argc > 1 ? argv[1] : "tests/qwen4moe/quant/ggml_goldens.bin";
    goldens           g;
    if (!load(path, g)) {
        return 1;
    }
    std::printf("test_quant_ggml: %s (%zu bytes, %zu samples)\n", path.c_str(), g.file.size(), g.samples.size());
    {
        const size_t at = g.info.find("ggml_cpu_features=");
        if (at != std::string::npos) {
            std::printf("  goldens made with %s\n", g.info.substr(at, g.info.find('\n', at) - at).c_str());
        }
    }

    std::vector<float> w;
    for (const sample & s : g.samples) {
        if (s.type >= q4::T_COUNT || s.source >= S_COUNT) {
            std::fprintf(stderr, "FAIL: sample %s has type %u source %u\n", s.name.c_str(), s.type, s.source);
            ++g_fail;
            continue;
        }
        check_decode(s, w);
        check_encode(g, s);
        check_dots(g, s, w);
    }

    // coverage: every type the engine decodes, and >= 64 real blocks of every type in the published files
    for (uint32_t t = 0; t < q4::T_COUNT; ++t) {
        if (!q4::quant_can_dequantize(t)) continue;
        const type_stats & st = g_stats[t];
        int64_t            all = 0;
        for (int64_t b : st.blocks) all += b;
        if (all == 0) {
            std::fprintf(stderr, "FAIL: no golden blocks for %s\n", tname(t));
            ++g_fail;
        }
        if (q4::quant_can_quantize(t) && t != q4::T_F32 && st.enc_checked == 0) {
            std::fprintf(stderr, "FAIL: no encoder golden for %s\n", tname(t));
            ++g_fail;
        }
    }
    for (uint32_t t : k_real_types) {
        if (g_stats[t].blocks[S_REAL] < 64) {
            std::fprintf(stderr, "FAIL: only %" PRId64 " real %s blocks\n", g_stats[t].blocks[S_REAL], tname(t));
            ++g_fail;
        }
    }

    std::printf("  %-8s %6s %6s %6s %6s %6s  %-10s %5s %5s  %9s %9s %9s %9s\n", "type", k_source_name[0],
                k_source_name[1], k_source_name[2], k_source_name[3], k_source_name[4], "activation", "dots", "exact",
                "same", "fp32/cs", "fp32/wx", "ggml/ggml");
    for (uint32_t t = 0; t < q4::T_COUNT; ++t) {
        const type_stats & st = g_stats[t];
        if (!q4::quant_can_dequantize(t)) continue;
        const dot_spec * spec = spec_of(t);
        char             act[32];
        std::snprintf(act, sizeof(act), "%s:%d", spec ? tname(spec->vec_dot_type) : "?", spec ? spec->line : 0);
        std::printf("  %-8s %6" PRId64 " %6" PRId64 " %6" PRId64 " %6" PRId64 " %6" PRId64 "  %-10s %5" PRId64
                    " %5" PRId64 "  %9.2e %9.2e %9.2e %9.2e%s\n",
                    tname(t), st.blocks[0], st.blocks[1], st.blocks[2], st.blocks[3], st.blocks[4], act, st.dots,
                    st.dots_exact, st.max_same, st.max_real, st.max_real_rel, st.max_spread,
                    st.bad_chunks ? "  DECODE MISMATCH" : "");
    }
    std::printf("  blocks per source; activation: ggml-cpu's vec_dot_type (ggml-cpu.c line); dots: rows x activations\n"
                "  exact: bit-identical to ggml given ggml's inputs\n"
                "  same: max |engine - ggml| / sum|w x_q| given ggml's inputs (bar %.2e)\n"
                "  fp32/cs: max |engine - ggml| / (||w|| ||x - x_q||) with FP32 inputs (bar 1, plus the same bar)\n"
                "  fp32/wx: max |engine - ggml| / (||w|| ||x||) with FP32 inputs\n"
                "  ggml/ggml: max |native - generic| / sum|w x_q|, ggml against itself\n",
                k_bar_same);

    if (g_fail) {
        std::printf("test_quant_ggml: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_quant_ggml: all checks passed\n");
    return 0;
}
