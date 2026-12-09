// Project Maya - qwen4moe
//
// Development tool: writes tests/qwen4moe/quant/ggml_goldens.bin, the outputs of ggml itself that
// tests/qwen4moe/test_quant_ggml.cpp checks the engine's weight decoders, encoders and dot products against. Built and
// run by tools/qwen4/quant_goldens.sh; the format is described below and in tests/qwen4moe/quant/README.md.
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT. The tool links ggml-base and ggml-cpu of a CPU build of
// that commit and records what ggml computes; none of the engine's code is involved.
//
// Samples (every type the engine decodes, src/qwen4moe/q4_quant.cpp):
//   source 0  real rows of unsloth/Qwen4-35B-A3B-GGUF, listed in tests/qwen4moe/quant/real_samples.tsv and fetched by
//             the build script (byte ranges, sha256-checked): every weight type the published files use, from
//             expert, attention, embedding and n-gram ("engram") tensors, >= 64 blocks per type;
//   source 1  ggml_quantize_chunk without an importance matrix, of eight real rows (QSRC below);
//   source 2  ggml_quantize_chunk with an importance matrix (made from the activations; only where it changes the
//             bytes, or where ggml requires one);
//   source 3  random bytes, with every fp16 scale field made finite (MXFP4: exponents 100..150);
//   source 4  edge cases, decoded only: every code of F16, BF16 and F8_E4M3; for the block formats, blocks whose fp16
//             scales are 0, -0, the smallest subnormal, +-65504, +-infinity and NaN in every combination; every
//             MXFP4 exponent and every NVFP4 scale byte.
// For each sample the file holds the bytes, the floats ggml's to_float (ggml-base) decodes them to, and for each row
// and activation the float ggml-cpu's vec_dot returns after converting the activation with the from_float of the
// type's vec_dot_type (both from ggml_get_type_traits_cpu), plus the result of the scalar "_generic" vec_dot of the
// same commit where one exists. Each vec_dot result is also checked here against a one-column ggml_mul_mat computed by
// the CPU backend (one thread, a plain buffer: no repacking), which must return the same float.
//
// File format (every integer little-endian; floats are IEEE-754 binary32 bit patterns):
//   header   char[4] "Q4GG", u32 version (1), u32 record count, u32 header bytes (16)
//   record   u32 kind, u32 0, u64 payload bytes, payload
//   kind 1   INFO: UTF-8 text, one "key=value" per line (commit, ggml-cpu build features, sources)
//   kind 2   ACTS: u32 n_act, u32 n, then n_act x n f32: the activation vectors
//   kind 3   ACTQ: u32 type (a vec_dot_type), u32 n_act, u32 n, u32 row bytes, then n_act rows of that many bytes:
//            ggml-cpu's from_float of each activation vector. Quantization is block-local, so the first k values of
//            a row are its first k / block blocks.
//   kind 4   SAMPLE: u32 type, u32 source, u32 n_rows, u32 n_per_row, u32 chunk, u32 n_full, u32 vec_dot_type,
//            u32 n_act (0: decode only), u32 name bytes, the name (UTF-8 provenance), then the row bytes (n_rows rows
//            of n_per_row values), one u64 hash per chunk of decoded values, the first n_full decoded floats, and
//            n_rows x n_act pairs (u32 bits of ggml-cpu's vec_dot result, u32 bits of the _generic result or the
//            quiet NaN 0x7fc00000 when the type has none), row-major.
//   kind 5   QSRC: u32 n_rows, u32 n_per_row, then the f32 values ggml_quantize_chunk was given (sources 1 and 2).
//   hash     FNV-1a 64 over the 4 little-endian bytes of each float's bits, every NaN first replaced by 0x7fc00000.
// The output is deterministic (fixed seeds, one thread): two runs give the same bytes on the same build.

#include "ggml-cpu.h"
#include "ggml.h"

#include <cctype>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

// The scalar dot products of ggml-cpu (ggml/src/ggml-cpu/quants.c): exported by libggml-cpu at c1ba741d, declared
// here because no public header declares them.
extern "C" {
#define Q4_GENERIC(name) \
    void name(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
Q4_GENERIC(ggml_vec_dot_q1_0_q8_0_generic)
Q4_GENERIC(ggml_vec_dot_q2_0_q8_0_generic)
Q4_GENERIC(ggml_vec_dot_q4_0_q8_0_generic)
Q4_GENERIC(ggml_vec_dot_q4_1_q8_1_generic)
Q4_GENERIC(ggml_vec_dot_q5_0_q8_0_generic)
Q4_GENERIC(ggml_vec_dot_q5_1_q8_1_generic)
Q4_GENERIC(ggml_vec_dot_q8_0_q8_0_generic)
Q4_GENERIC(ggml_vec_dot_mxfp4_q8_0_generic)
Q4_GENERIC(ggml_vec_dot_nvfp4_q8_0_generic)
Q4_GENERIC(ggml_vec_dot_q2_K_q8_K_generic)
Q4_GENERIC(ggml_vec_dot_q3_K_q8_K_generic)
Q4_GENERIC(ggml_vec_dot_q4_K_q8_K_generic)
Q4_GENERIC(ggml_vec_dot_q5_K_q8_K_generic)
Q4_GENERIC(ggml_vec_dot_q6_K_q8_K_generic)
Q4_GENERIC(ggml_vec_dot_tq1_0_q8_K_generic)
Q4_GENERIC(ggml_vec_dot_tq2_0_q8_K_generic)
Q4_GENERIC(ggml_vec_dot_iq2_xxs_q8_K_generic)
Q4_GENERIC(ggml_vec_dot_iq2_xs_q8_K_generic)
Q4_GENERIC(ggml_vec_dot_iq2_s_q8_K_generic)
Q4_GENERIC(ggml_vec_dot_iq3_xxs_q8_K_generic)
Q4_GENERIC(ggml_vec_dot_iq3_s_q8_K_generic)
Q4_GENERIC(ggml_vec_dot_iq1_s_q8_K_generic)
Q4_GENERIC(ggml_vec_dot_iq1_m_q8_K_generic)
Q4_GENERIC(ggml_vec_dot_iq4_nl_q8_0_generic)
Q4_GENERIC(ggml_vec_dot_iq4_xs_q8_K_generic)
#undef Q4_GENERIC
}

namespace {

constexpr uint32_t k_version = 1;
constexpr int      k_n_act   = 3;
constexpr int      k_act_len = 4096;
constexpr int64_t  k_n_full  = 64;  // decoded values kept in full per sample (the rest is checked by hash)

enum : uint32_t { K_INFO = 1, K_ACTS = 2, K_ACTQ = 3, K_SAMPLE = 4, K_QSRC = 5 };
enum : uint32_t { S_REAL = 0, S_GGML = 1, S_GGML_IMATRIX = 2, S_RANDOM = 3, S_EDGE = 4 };

using vec_dot_fn = void (*)(int, float *, size_t, const void *, size_t, const void *, size_t, int);

vec_dot_fn generic_of(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q1_0:    return ggml_vec_dot_q1_0_q8_0_generic;
        case GGML_TYPE_Q2_0:    return ggml_vec_dot_q2_0_q8_0_generic;
        case GGML_TYPE_Q4_0:    return ggml_vec_dot_q4_0_q8_0_generic;
        case GGML_TYPE_Q4_1:    return ggml_vec_dot_q4_1_q8_1_generic;
        case GGML_TYPE_Q5_0:    return ggml_vec_dot_q5_0_q8_0_generic;
        case GGML_TYPE_Q5_1:    return ggml_vec_dot_q5_1_q8_1_generic;
        case GGML_TYPE_Q8_0:    return ggml_vec_dot_q8_0_q8_0_generic;
        case GGML_TYPE_MXFP4:   return ggml_vec_dot_mxfp4_q8_0_generic;
        case GGML_TYPE_NVFP4:   return ggml_vec_dot_nvfp4_q8_0_generic;
        case GGML_TYPE_Q2_K:    return ggml_vec_dot_q2_K_q8_K_generic;
        case GGML_TYPE_Q3_K:    return ggml_vec_dot_q3_K_q8_K_generic;
        case GGML_TYPE_Q4_K:    return ggml_vec_dot_q4_K_q8_K_generic;
        case GGML_TYPE_Q5_K:    return ggml_vec_dot_q5_K_q8_K_generic;
        case GGML_TYPE_Q6_K:    return ggml_vec_dot_q6_K_q8_K_generic;
        case GGML_TYPE_TQ1_0:   return ggml_vec_dot_tq1_0_q8_K_generic;
        case GGML_TYPE_TQ2_0:   return ggml_vec_dot_tq2_0_q8_K_generic;
        case GGML_TYPE_IQ2_XXS: return ggml_vec_dot_iq2_xxs_q8_K_generic;
        case GGML_TYPE_IQ2_XS:  return ggml_vec_dot_iq2_xs_q8_K_generic;
        case GGML_TYPE_IQ2_S:   return ggml_vec_dot_iq2_s_q8_K_generic;
        case GGML_TYPE_IQ3_XXS: return ggml_vec_dot_iq3_xxs_q8_K_generic;
        case GGML_TYPE_IQ3_S:   return ggml_vec_dot_iq3_s_q8_K_generic;
        case GGML_TYPE_IQ1_S:   return ggml_vec_dot_iq1_s_q8_K_generic;
        case GGML_TYPE_IQ1_M:   return ggml_vec_dot_iq1_m_q8_K_generic;
        case GGML_TYPE_IQ4_NL:  return ggml_vec_dot_iq4_nl_q8_0_generic;
        case GGML_TYPE_IQ4_XS:  return ggml_vec_dot_iq4_xs_q8_K_generic;
        default:                return nullptr;
    }
}

// every type the engine decodes (src/qwen4moe/q4_quant.cpp), in ggml id order
const ggml_type k_types[] = {
    GGML_TYPE_F32,     GGML_TYPE_F16,    GGML_TYPE_Q4_0,    GGML_TYPE_Q4_1,  GGML_TYPE_Q5_0,   GGML_TYPE_Q5_1,
    GGML_TYPE_Q8_0,    GGML_TYPE_Q2_K,   GGML_TYPE_Q3_K,    GGML_TYPE_Q4_K,  GGML_TYPE_Q5_K,   GGML_TYPE_Q6_K,
    GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ1_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ2_S,   GGML_TYPE_IQ4_XS, GGML_TYPE_IQ1_M,   GGML_TYPE_BF16,  GGML_TYPE_TQ1_0,  GGML_TYPE_TQ2_0,
    GGML_TYPE_MXFP4,   GGML_TYPE_NVFP4,  GGML_TYPE_Q1_0,    GGML_TYPE_Q2_0,  GGML_TYPE_F8_E4M3,
};

bool is_element(ggml_type t) { return ggml_blck_size(t) == 1; }

// byte offsets of the fp16 scale fields in one block (ggml/src/ggml-common.h)
std::vector<size_t> half_fields(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:  return { 0, 2 };
        case GGML_TYPE_Q2_K:  return { 80, 82 };
        case GGML_TYPE_Q3_K:  return { 108 };
        case GGML_TYPE_Q6_K:  return { 208 };
        case GGML_TYPE_TQ1_0: return { 52 };
        case GGML_TYPE_TQ2_0: return { 64 };
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4: return {};      // no plain fp16 field
        default:              return { 0 };  // Q1_0, Q2_0, Q4_0, Q5_0, Q8_0 and the other IQ formats start with d
    }
}

[[noreturn]] void die(const std::string & msg) {
    std::fprintf(stderr, "quant_goldens: %s\n", msg.c_str());
    std::exit(1);
}

uint32_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// splitmix64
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

struct bytes_out {
    std::vector<uint8_t> v;
    void raw(const void * p, size_t n) {
        const uint8_t * b = static_cast<const uint8_t *>(p);
        v.insert(v.end(), b, b + n);
    }
    void u32(uint32_t x) {
        for (int i = 0; i < 4; ++i) v.push_back((uint8_t) (x >> (8 * i)));
    }
    void u64(uint64_t x) {
        for (int i = 0; i < 8; ++i) v.push_back((uint8_t) (x >> (8 * i)));
    }
    void f32(float f) { u32(bits_of(f)); }
};

struct writer {
    bytes_out out;
    uint32_t  records = 0;
    void record(uint32_t kind, const bytes_out & payload) {
        out.u32(kind);
        out.u32(0);
        out.u64(payload.v.size());
        out.raw(payload.v.data(), payload.v.size());
        ++records;
    }
};

std::vector<std::string> split_tabs(const std::string & line) {
    std::vector<std::string> f;
    std::string              cur;
    for (char c : line) {
        if (c == '\t') {
            f.push_back(cur);
            cur.clear();
        } else if (c != '\r') {
            cur += c;
        }
    }
    f.push_back(cur);
    return f;
}

std::string upper(std::string s) {
    for (char & c : s) c = (char) std::toupper((unsigned char) c);
    return s;
}

ggml_type type_by_name(const std::string & name) {
    for (ggml_type t : k_types) {
        if (upper(ggml_type_name(t)) == upper(name)) {
            return t;
        }
    }
    die("type " + name + " is not one the engine decodes");
}

struct real_sample {
    std::string          id, file, tensor, role;
    ggml_type            type      = GGML_TYPE_F32;
    int64_t              first_row = 0, values = 0, per_row = 0, offset = 0, bytes = 0;
    std::vector<uint8_t> data;
};

// columns: id, type, file, tensor, dims, row, rows, values, per_row, role, header, tensor_offset, offset, bytes, sha256
std::vector<real_sample> read_samples(const std::string & tsv, const std::string & cache) {
    std::ifstream in(tsv);
    if (!in) die("cannot read " + tsv);
    std::vector<real_sample> out;
    std::string              line;
    bool                     header = false;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        const std::vector<std::string> f = split_tabs(line);
        if (!header) {
            if (f.size() != 15 || f[0] != "id") die("bad header line in " + tsv);
            header = true;
            continue;
        }
        if (f.size() != 15) die("bad line in " + tsv + ": " + line);
        real_sample s;
        s.id        = f[0];
        s.type      = type_by_name(f[1]);
        s.file      = f[2];
        s.tensor    = f[3];
        s.first_row = std::stoll(f[5]);
        s.values    = std::stoll(f[7]);
        s.per_row   = std::stoll(f[8]);
        s.role      = f[9];
        s.offset    = std::stoll(f[12]);
        s.bytes     = std::stoll(f[13]);
        if ((int64_t) ggml_row_size(s.type, s.values) != s.bytes || s.per_row <= 0 || s.values % s.per_row != 0) {
            die("sample " + s.id + ": sizes do not match its type");
        }
        const std::string path = cache + "/" + s.id + ".bin";
        std::ifstream     bin(path, std::ios::binary);
        if (!bin) die("cannot read " + path + " (tools/qwen4/quant_goldens.sh fetches it)");
        s.data.assign(std::istreambuf_iterator<char>(bin), std::istreambuf_iterator<char>());
        if ((int64_t) s.data.size() != s.bytes) die(path + ": wrong size");
        out.push_back(std::move(s));
    }
    if (out.empty()) die("no samples in " + tsv);
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// activations

std::vector<std::vector<float>>   g_acts;                    // k_n_act x k_act_len
std::vector<std::vector<uint8_t>> g_actq(GGML_TYPE_COUNT);  // per vec_dot_type: from_float of each activation
std::vector<size_t>               g_actq_row_bytes(GGML_TYPE_COUNT, 0);
size_t                            g_mul_mat_checked = 0;

void make_activations() {
    g_acts.assign(k_n_act, std::vector<float>(k_act_len));
    rng r(0x5157454E34ull);
    for (int i = 0; i < k_act_len; ++i) {
        g_acts[0][i] = (float) r.normal();  // like a normed hidden state
    }
    for (int i = 0; i < k_act_len; ++i) {
        g_acts[1][i] = (float) (r.normal() * std::exp(0.75 * r.normal()));  // heavy tails
    }
    const int   outlier_at[6] = { 5, 700, 1337, 2047, 2900, 4000 };
    const float outlier[6]    = { 48.0f, -61.5f, 33.25f, -40.0f, 55.0f, -29.75f };
    for (int k = 0; k < 6; ++k) {
        g_acts[1][outlier_at[k]] = outlier[k];
    }
    for (int i = 0; i < k_act_len; ++i) {
        const double v = r.normal();
        g_acts[2][i]   = v > 0.0 ? (float) (0.05 * v) : 0.0f;  // small, non-negative, many zeros
    }
    for (int i = 256; i < 512; ++i) {
        g_acts[2][i] = 0.0f;  // a whole Q8_K block of zeros
    }
    for (int i = 1024; i < 1056; ++i) {
        g_acts[2][i] = 0.375f;  // a constant Q8_0 block
    }
}

const uint8_t * actq_row(ggml_type vdt, int a) {
    if (g_actq[vdt].empty()) die(std::string("no converted activations for ") + ggml_type_name(vdt));
    return g_actq[vdt].data() + (size_t) a * g_actq_row_bytes[vdt];
}

// what a one-column ggml_mul_mat of the CPU backend returns for row w (n values of type t) and activation x
float mul_mat_one(ggml_type t, const uint8_t * w, const float * x, int64_t n) {
    static std::vector<uint8_t> pool(size_t(32) << 20);  // tensors, graph and the planner's work buffer
    const size_t                wb  = ggml_row_size(t, n);
    ggml_init_params            ip  = { pool.size(), pool.data(), false };
    ggml_context *              ctx = ggml_init(ip);
    if (!ctx) die("ggml_init failed");
    ggml_tensor * a = ggml_new_tensor_2d(ctx, t, n, 1);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 1);
    std::memcpy(a->data, w, wb);
    std::memcpy(b->data, x, (size_t) n * 4);
    // NVFP4 and F8_E4M3 tensors carry a scale that ggml-cpu multiplies the dot products by afterwards
    // (ggml_compute_forward_mul_mat_scale): 1 here, so the result is the dot product itself
    ggml_tensor * scale = nullptr;
    if (ggml_needs_scale(t)) {
        scale                       = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        *(float *) scale->data      = 1.0f;
    }
    ggml_tensor * c  = ggml_mul_mat_ext(ctx, a, b, scale, nullptr);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    if (ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS) die("ggml_graph_compute failed");
    float y;
    std::memcpy(&y, c->data, 4);
    ggml_free(ctx);
    return y;
}

struct type_count {
    int64_t blocks[5] = { 0, 0, 0, 0, 0 };  // per source
};

std::vector<type_count> g_count(GGML_TYPE_COUNT);

void add_sample(writer & w, ggml_type t, uint32_t source, const std::string & name, const uint8_t * data,
                int64_t n_values, int64_t n_per_row, bool with_dots) {
    if (n_per_row <= 0 || n_values % n_per_row != 0) die(name + ": bad row split");
    if (with_dots && n_per_row > k_act_len) die(name + ": rows longer than the activations");
    const int64_t                n_rows    = n_values / n_per_row;
    const size_t                 row_bytes = ggml_row_size(t, n_per_row);
    const ggml_type_traits_cpu * cpu       = ggml_get_type_traits_cpu(t);
    const ggml_type              vdt       = cpu->vec_dot_type;
    const int64_t                bs        = ggml_blck_size(t);
    const int64_t                chunk     = bs > 1 ? bs : 32;
    const uint32_t               n_act     = with_dots ? k_n_act : 0;
    if (!cpu->vec_dot) die(name + ": ggml-cpu has no vec_dot for this type");
    if (n_values % chunk != 0) die(name + ": not a whole number of hash chunks");

    // the floats ggml decodes the rows to
    std::vector<float> y((size_t) n_values);
    if (t == GGML_TYPE_F32) {
        std::memcpy(y.data(), data, (size_t) n_values * 4);
    } else {
        const ggml_type_traits * tr = ggml_get_type_traits(t);
        if (!tr->to_float) die(name + ": no to_float");
        tr->to_float(data, y.data(), n_values);
    }

    bytes_out     p;
    const int64_t n_full = n_values < k_n_full ? n_values : k_n_full;
    p.u32((uint32_t) t);
    p.u32(source);
    p.u32((uint32_t) n_rows);
    p.u32((uint32_t) n_per_row);
    p.u32((uint32_t) chunk);
    p.u32((uint32_t) n_full);
    p.u32((uint32_t) vdt);
    p.u32(n_act);
    p.u32((uint32_t) name.size());
    p.raw(name.data(), name.size());
    p.raw(data, (size_t) n_rows * row_bytes);
    for (int64_t i = 0; i < n_values; i += chunk) {
        p.u64(hash_floats(y.data() + i, (size_t) chunk));
    }
    for (int64_t i = 0; i < n_full; ++i) {
        p.f32(y[(size_t) i]);
    }

    const vec_dot_fn gen = generic_of(t);
    for (int64_t r = 0; r < n_rows && with_dots; ++r) {
        const uint8_t * wr = data + (size_t) r * row_bytes;
        for (int a = 0; a < k_n_act; ++a) {
            const uint8_t * xq = actq_row(vdt, a);
            float           s  = 0.0f;
            cpu->vec_dot((int) n_per_row, &s, 0, wr, 0, xq, 0, 1);
            uint32_t sg_bits = 0x7FC00000u;
            if (gen) {
                float sg = 0.0f;
                gen((int) n_per_row, &sg, 0, wr, 0, xq, 0, 1);
                sg_bits = bits_of(sg);
            }
            const float mm = mul_mat_one(t, wr, g_acts[a].data(), n_per_row);
            if (bits_of(mm) != bits_of(s)) {
                char buf[320];
                std::snprintf(buf, sizeof(buf), "%s row %" PRId64 " act %d: vec_dot %.9g but ggml_mul_mat %.9g",
                              name.c_str(), r, a, (double) s, (double) mm);
                die(buf);
            }
            ++g_mul_mat_checked;
            p.f32(s);
            p.u32(sg_bits);
        }
    }
    w.record(K_SAMPLE, p);
    g_count[t].blocks[source] += n_values / bs;
}

uint16_t finite_half(uint16_t h) {
    return ((h >> 10) & 0x1F) == 0x1F ? (uint16_t) (h & ~0x4000u) : h;  // exponent 31 -> 15
}

void put16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) v;
    p[1] = (uint8_t) (v >> 8);
}

uint16_t get16(const uint8_t * p) { return (uint16_t) (p[0] | (p[1] << 8)); }

// IQ1_M keeps its fp16 scale in the top nibbles of its four u16 scales (bytes 48..55)
uint16_t iq1m_scale(const uint8_t * b) {
    uint16_t s = 0;
    for (int k = 0; k < 4; ++k) s = (uint16_t) (s | ((get16(b + 48 + 2 * k) >> 12) << (4 * k)));
    return s;
}

void set_iq1m_scale(uint8_t * b, uint16_t h) {
    for (int k = 0; k < 4; ++k) {
        const uint16_t v = (uint16_t) ((get16(b + 48 + 2 * k) & 0x0FFF) | (((h >> (4 * k)) & 0xF) << 12));
        put16(b + 48 + 2 * k, v);
    }
}

std::vector<uint8_t> random_bytes(size_t n, rng & r) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = (uint8_t) (r.next() >> 56);
    return v;
}

// random blocks with finite scales
std::vector<uint8_t> random_blocks(ggml_type t, int64_t n_values, rng & r) {
    const size_t         tb = ggml_type_size(t);
    const int64_t        nb = n_values / ggml_blck_size(t);
    std::vector<uint8_t> v  = random_bytes(tb * (size_t) nb, r);
    for (int64_t i = 0; i < nb; ++i) {
        uint8_t * b = v.data() + (size_t) i * tb;
        for (size_t off : half_fields(t)) put16(b + off, finite_half(get16(b + off)));
        if (t == GGML_TYPE_IQ1_M) set_iq1m_scale(b, finite_half(iq1m_scale(b)));
        if (t == GGML_TYPE_MXFP4) b[0] = (uint8_t) (100 + b[0] % 51);
    }
    return v;
}

// 0, -0, smallest subnormal, 65504, -65504, +inf, -inf, NaN
const uint16_t k_special_half[8] = { 0x0000, 0x8000, 0x0001, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00 };

// edge cases of one block format: 64 blocks of random payload whose fp16 fields take every pair of special values,
// or every value of the MXFP4 exponent (256 blocks) / of the NVFP4 scale bytes
std::vector<uint8_t> edge_blocks(ggml_type t, int64_t & n_values, rng & r) {
    const size_t  tb = ggml_type_size(t);
    const int64_t nb = t == GGML_TYPE_MXFP4 ? 256 : 64;
    n_values         = nb * ggml_blck_size(t);
    std::vector<uint8_t>      v  = random_bytes(tb * (size_t) nb, r);
    const std::vector<size_t> hf = half_fields(t);
    for (int64_t i = 0; i < nb; ++i) {
        uint8_t * b = v.data() + (size_t) i * tb;
        for (size_t k = 0; k < hf.size(); ++k) put16(b + hf[k], k_special_half[(i >> (3 * k)) & 7]);
        if (t == GGML_TYPE_IQ1_M) set_iq1m_scale(b, k_special_half[i & 7]);
        if (t == GGML_TYPE_MXFP4) b[0] = (uint8_t) i;
        if (t == GGML_TYPE_NVFP4) {
            for (int k = 0; k < 4; ++k) b[k] = (uint8_t) (4 * i + k);
        }
    }
    return v;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s REAL_SAMPLES.tsv CACHE_DIR OUT.bin\n", argv[0]);
        return 2;
    }
    ggml_cpu_init();

    const std::vector<real_sample> samples = read_samples(argv[1], argv[2]);
    make_activations();

    writer w;

    // INFO
    {
        std::ostringstream s;
        s << "generator=tools/qwen4/quant_goldens.cpp\n";
        s << "format_version=" << k_version << "\n";
        s << "specification=llama.cpp PR #33626, commit c1ba741d (ggml-base and ggml-cpu of a CPU build)\n";
        s << "ggml_cpu_features=";
        const struct {
            const char * n;
            int (*f)(void);
        } feats[] = {
            { "sse3", ggml_cpu_has_sse3 },
            { "ssse3", ggml_cpu_has_ssse3 },
            { "avx", ggml_cpu_has_avx },
            { "avx2", ggml_cpu_has_avx2 },
            { "f16c", ggml_cpu_has_f16c },
            { "fma", ggml_cpu_has_fma },
            { "bmi2", ggml_cpu_has_bmi2 },
            { "avx_vnni", ggml_cpu_has_avx_vnni },
            { "avx512", ggml_cpu_has_avx512 },
            { "avx512_vbmi", ggml_cpu_has_avx512_vbmi },
            { "avx512_vnni", ggml_cpu_has_avx512_vnni },
            { "avx512_bf16", ggml_cpu_has_avx512_bf16 },
            { "amx_int8", ggml_cpu_has_amx_int8 },
            { "neon", ggml_cpu_has_neon },
            { "arm_fma", ggml_cpu_has_arm_fma },
            { "dotprod", ggml_cpu_has_dotprod },
            { "matmul_int8", ggml_cpu_has_matmul_int8 },
            { "sve", ggml_cpu_has_sve },
            { "llamafile", ggml_cpu_has_llamafile },
        };
        bool first = true;
        for (const auto & f : feats) {
            if (f.f()) {
                s << (first ? "" : ",") << f.n;
                first = false;
            }
        }
        s << "\n";
        s << "real_rows=unsloth/Qwen4-35B-A3B-GGUF revision 85a51187d937d87d799be9a10fa30732ee31432c (Apache-2.0), "
             "listed in tests/qwen4moe/quant/real_samples.tsv\n";
        s << "activations=" << k_n_act << " x " << k_act_len
          << " (normal; heavy-tailed with outliers; small non-negative with a zero and a constant block)\n";
        s << "dot=ggml_get_type_traits_cpu(type)->vec_dot after from_float of its vec_dot_type, one thread; equal to "
             "a one-column ggml_mul_mat in a plain CPU buffer\n";
        bytes_out         p;
        const std::string text = s.str();
        p.raw(text.data(), text.size());
        w.record(K_INFO, p);
    }

    // ACTS
    {
        bytes_out p;
        p.u32(k_n_act);
        p.u32(k_act_len);
        for (const auto & a : g_acts) {
            for (float v : a) p.f32(v);
        }
        w.record(K_ACTS, p);
    }

    // ACTQ: the vec_dot_type of every type, converted with ggml-cpu's from_float
    {
        std::vector<bool> need(GGML_TYPE_COUNT, false);
        for (ggml_type t : k_types) need[ggml_get_type_traits_cpu(t)->vec_dot_type] = true;
        for (int vt = 0; vt < GGML_TYPE_COUNT; ++vt) {
            if (!need[vt]) continue;
            const ggml_type_traits_cpu * c  = ggml_get_type_traits_cpu((ggml_type) vt);
            const size_t                 rb = ggml_row_size((ggml_type) vt, k_act_len);
            g_actq_row_bytes[vt]            = rb;
            g_actq[vt].assign(rb * k_n_act, 0);
            for (int a = 0; a < k_n_act; ++a) {
                if (vt == GGML_TYPE_F32) {
                    std::memcpy(g_actq[vt].data() + a * rb, g_acts[a].data(), rb);
                } else {
                    if (!c->from_float) die(std::string("no from_float for ") + ggml_type_name((ggml_type) vt));
                    c->from_float(g_acts[a].data(), g_actq[vt].data() + a * rb, k_act_len);
                }
            }
            if (vt == GGML_TYPE_F32) continue;  // F32 activations are ACTS
            bytes_out p;
            p.u32((uint32_t) vt);
            p.u32(k_n_act);
            p.u32(k_act_len);
            p.u32((uint32_t) rb);
            p.raw(g_actq[vt].data(), g_actq[vt].size());
            w.record(K_ACTQ, p);
            std::printf("activations as %-5s %6zu bytes per row\n", ggml_type_name((ggml_type) vt), rb);
        }
    }

    // source 0: real rows
    for (const real_sample & s : samples) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s %s %s row %" PRId64 " (%s)", s.id.c_str(), s.file.c_str(),
                      s.tensor.c_str(), s.first_row, s.role.c_str());
        add_sample(w, s.type, S_REAL, name, s.data.data(), s.values, s.per_row, true);
    }
    std::printf("real samples: %zu\n", samples.size());

    // sources 1 and 2: ggml's quantizers on eight real rows of 2048 values (BF16 and F32 tensors of the same model)
    {
        const char *       src_ids[] = { "r005", "r007", "r008", "r010", "r006", "r000" };
        std::vector<float> src;
        std::string        src_names;
        for (const char * id : src_ids) {
            const real_sample * s = nullptr;
            for (const real_sample & c : samples) {
                if (c.id == id) s = &c;
            }
            if (!s) die(std::string("quantizer source ") + id + " missing from the samples");
            std::vector<float> v((size_t) s->values);
            if (s->type == GGML_TYPE_F32) {
                std::memcpy(v.data(), s->data.data(), v.size() * 4);
            } else {
                ggml_get_type_traits(s->type)->to_float(s->data.data(), v.data(), s->values);
            }
            src.insert(src.end(), v.begin(), v.end());
            src_names += (src_names.empty() ? "" : ",") + std::string(id);
        }
        const int64_t n_per_row = 2048;
        const int64_t n_rows    = 8;
        if ((int64_t) src.size() < n_rows * n_per_row) die("quantizer sources too short");
        src.resize((size_t) (n_rows * n_per_row));
        {
            bytes_out p;
            p.u32((uint32_t) n_rows);
            p.u32((uint32_t) n_per_row);
            for (float v : src) p.f32(v);
            w.record(K_QSRC, p);
        }

        // an importance matrix like llama-imatrix's (mean square activation per column), from the activations
        std::vector<float> imatrix((size_t) n_per_row);
        for (int64_t j = 0; j < n_per_row; ++j) {
            double s2 = 0.0;
            for (int a = 0; a < k_n_act; ++a) s2 += (double) g_acts[a][j] * (double) g_acts[a][j];
            imatrix[(size_t) j] = (float) (s2 / k_n_act + 1e-4);
        }

        for (ggml_type t : k_types) {
            if (t == GGML_TYPE_F32) continue;  // nothing to quantize
            const int64_t        rows  = is_element(t) ? 2 : n_rows;
            const size_t         bytes = ggml_row_size(t, n_per_row) * (size_t) rows;
            std::vector<uint8_t> plain, weighted;
            if (!ggml_quantize_requires_imatrix(t)) {
                plain.resize(bytes);
                if (ggml_quantize_chunk(t, src.data(), plain.data(), 0, rows, n_per_row, nullptr) != bytes) {
                    die(std::string("quantize ") + ggml_type_name(t));
                }
            }
            if (!is_element(t)) {
                weighted.resize(bytes);
                if (ggml_quantize_chunk(t, src.data(), weighted.data(), 0, rows, n_per_row, imatrix.data()) != bytes) {
                    die(std::string("quantize ") + ggml_type_name(t) + " with an importance matrix");
                }
                if (weighted == plain) weighted.clear();  // the importance matrix changed nothing
            }
            if (!plain.empty()) {
                add_sample(w, t, S_GGML, std::string("ggml_quantize_chunk(") + ggml_type_name(t) + ") of QSRC",
                           plain.data(), rows * n_per_row, n_per_row, true);
            }
            if (!weighted.empty()) {
                add_sample(w, t, S_GGML_IMATRIX,
                           std::string("ggml_quantize_chunk(") + ggml_type_name(t) + ", imatrix) of QSRC",
                           weighted.data(), rows * n_per_row, n_per_row, true);
            }
        }
        std::printf("quantizer sources: %s\n", src_names.c_str());
    }
    ggml_quantize_free();

    // sources 3 and 4: random blocks and edge cases
    for (ggml_type t : k_types) {
        rng r(0xB10C5EEDull ^ ((uint64_t) t << 32));
        if (!is_element(t)) {
            const std::vector<uint8_t> v = random_blocks(t, 4096, r);
            add_sample(w, t, S_RANDOM, std::string("random ") + ggml_type_name(t) + " blocks with finite scales",
                       v.data(), 4096, 2048, true);
            int64_t                    n_edge = 0;
            const std::vector<uint8_t> e      = edge_blocks(t, n_edge, r);
            add_sample(w, t, S_EDGE, std::string("edge-case ") + ggml_type_name(t) + " scales", e.data(), n_edge,
                       n_edge, false);
        } else if (t != GGML_TYPE_F32) {
            const int64_t        n_codes = t == GGML_TYPE_F8_E4M3 ? 256 : 65536;
            std::vector<uint8_t> v((size_t) n_codes * ggml_type_size(t));
            for (int64_t c = 0; c < n_codes; ++c) {
                if (t == GGML_TYPE_F8_E4M3) {
                    v[(size_t) c] = (uint8_t) c;
                } else {
                    put16(v.data() + 2 * c, (uint16_t) c);
                }
            }
            add_sample(w, t, S_EDGE, std::string("every ") + ggml_type_name(t) + " code", v.data(), n_codes, n_codes,
                       false);
        }
    }

    std::printf("%-8s %8s %8s %8s %8s %8s  (blocks per source)\n", "type", "real", "ggml", "imatrix", "random",
                "edge");
    for (ggml_type t : k_types) {
        const type_count & c = g_count[t];
        std::printf("%-8s %8" PRId64 " %8" PRId64 " %8" PRId64 " %8" PRId64 " %8" PRId64 "\n", ggml_type_name(t),
                    c.blocks[0], c.blocks[1], c.blocks[2], c.blocks[3], c.blocks[4]);
    }
    std::printf("vec_dot results checked against ggml_mul_mat: %zu\n", g_mul_mat_checked);

    bytes_out file;
    file.raw("Q4GG", 4);
    file.u32(k_version);
    file.u32(w.records);
    file.u32(16);
    file.raw(w.out.v.data(), w.out.v.size());

    FILE * f = std::fopen(argv[3], "wb");
    if (!f) die(std::string("cannot write ") + argv[3]);
    const bool ok = std::fwrite(file.v.data(), 1, file.v.size(), f) == file.v.size();
    if (std::fclose(f) != 0 || !ok) die(std::string("cannot write ") + argv[3]);
    std::printf("wrote %s: %u records, %zu bytes\n", argv[3], w.records, file.v.size());
    return 0;
}
