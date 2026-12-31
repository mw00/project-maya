// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// exl3_ik2_loader.cpp - Clean-room Inkling 2 Mini EXL3 weight loader, trellis/Hadamard
// codecs (mcg / mul1 / uniform tile, 1.5..8.0 bpw), and #1537 active-expert shortlist.

#include "exl3_ik2_loader.h"

#include "cpu/q4_cpu_exl3.h"
#include "q4_quant.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace maya::exl3_ik2 {

namespace {

inline uint32_t unpack_bits_u8(const uint8_t *src, uint32_t bit_off, uint32_t width) {
    const uint32_t bp    = bit_off >> 3;
    const uint32_t shift = bit_off & 7u;
    uint32_t v = static_cast<uint32_t>(src[bp]);
    if (shift + width > 8u) {
        v |= static_cast<uint32_t>(src[bp + 1u]) << 8;
    }
    return (v >> shift) & ((1u << width) - 1u);
}

inline void pack_bits_u8(uint8_t *dst, uint32_t bit_off, uint32_t width, uint32_t val) {
    for (uint32_t b = 0u; b < width; ++b) {
        const uint32_t pos = bit_off + b;
        if ((val >> b) & 1u) {
            dst[pos >> 3] |= static_cast<uint8_t>(1u << (pos & 7u));
        }
    }
}

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return x;
}

inline void fwht_block_f32(float *v, uint32_t n) {
    for (uint32_t len = 1u; len < n; len <<= 1) {
        for (uint32_t i = 0u; i < n; i += 2u * len) {
            for (uint32_t j = 0u; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const float inv = (n == 16u) ? 0.25f : 0.08838834764831845f;
    for (uint32_t i = 0u; i < n; ++i) v[i] *= inv;
}

inline void fwht_block_fp64(double *v, uint32_t n) {
    for (uint32_t len = 1u; len < n; len <<= 1) {
        for (uint32_t i = 0u; i < n; i += 2u * len) {
            for (uint32_t j = 0u; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (uint32_t i = 0u; i < n; ++i) v[i] *= inv;
}

std::string to_lower_ascii(std::string s) {
    for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::vector<float> decode_tensor_vec_f32(const q4::gguf_tensor *t) {
    if (!t || !t->data) throw std::invalid_argument("exl3_ik2: null tensor");
    const int64_t ne0 = t->ne[0];
    const int64_t nr  = t->nrows();
    if (ne0 <= 0 || nr <= 0) throw std::invalid_argument("exl3_ik2: empty tensor " + t->name);
    std::vector<float> out(static_cast<size_t>(ne0) * static_cast<size_t>(nr), 0.0f);
    if (t->type == q4::T_F32) {
        std::memcpy(out.data(), t->data, out.size() * sizeof(float));
        return out;
    }
    const uint64_t rb = q4::row_bytes(t->type, ne0);
    for (int64_t r = 0; r < nr; ++r) {
        q4::dequantize_row(t->type, t->data + static_cast<size_t>(r) * static_cast<size_t>(rb),
                           out.data() + static_cast<size_t>(r) * static_cast<size_t>(ne0), ne0);
    }
    return out;
}

bool parse_ik2_stem(const std::string &stem, uint32_t &phys_layer_out, Exl3Role &role_out) {
    if (stem == "output") {
        phys_layer_out = kGlobalLayer;
        role_out = Exl3Role::Output;
        return true;
    }
    if (stem.rfind("blk.", 0) != 0) return false;
    const size_t dot = stem.find('.', 4);
    if (dot == std::string::npos || dot <= 4) return false;
    uint32_t layer = 0u;
    for (size_t i = 4; i < dot; ++i) {
        if (stem[i] < '0' || stem[i] > '9') return false;
        layer = layer * 10u + static_cast<uint32_t>(stem[i] - '0');
    }
    const std::string suffix = stem.substr(dot + 1);
    phys_layer_out = layer;
    if (suffix == "attn_q")             { role_out = Exl3Role::AttnQ; return true; }
    if (suffix == "attn_k")             { role_out = Exl3Role::AttnK; return true; }
    if (suffix == "attn_v")             { role_out = Exl3Role::AttnV; return true; }
    if (suffix == "attn_output")        { role_out = Exl3Role::AttnOutput; return true; }
    if (suffix == "attn_gate")          { role_out = Exl3Role::AttnGate; return true; }
    if (suffix == "attn_rel")           { role_out = Exl3Role::AttnRel; return true; }
    if (suffix == "attn_sink_proj")     { role_out = Exl3Role::AttnSinkProj; return true; }
    if (suffix == "ffn_gate_inp")       { role_out = Exl3Role::FfnGateInp; return true; }
    if (suffix == "ffn_gate_up_exps")   { role_out = Exl3Role::FfnGateUpExps; return true; }
    if (suffix == "ffn_gate_exps")      { role_out = Exl3Role::FfnGateExps; return true; }
    if (suffix == "ffn_up_exps")        { role_out = Exl3Role::FfnUpExps; return true; }
    if (suffix == "ffn_down_exps")      { role_out = Exl3Role::FfnDownExps; return true; }
    return false;
}

bool role_expected_dims(Exl3Role role,
                        uint32_t E, uint32_t H, uint32_t KVH, uint32_t HD, uint32_t REL,
                        uint32_t NE, uint32_t NFF, uint32_t V,
                        uint32_t &n_in, uint32_t &n_out, uint32_t &n_exp) {
    n_exp = 1u;
    switch (role) {
        case Exl3Role::AttnQ:         n_in = E;      n_out = H * HD;    return true;
        case Exl3Role::AttnK:         n_in = E;      n_out = KVH * HD;  return true;
        case Exl3Role::AttnV:         n_in = E;      n_out = KVH * HD;  return true;
        case Exl3Role::AttnOutput:    n_in = H * HD; n_out = E;         return true;
        case Exl3Role::AttnGate:      n_in = E;      n_out = H * HD;    return true;
        case Exl3Role::AttnRel:       n_in = E;      n_out = H * REL;   return true;
        case Exl3Role::AttnSinkProj:  n_in = E;      n_out = H;         return true;
        case Exl3Role::FfnGateInp:    n_in = E;      n_out = NE;        return true;
        case Exl3Role::Output:        n_in = E;      n_out = V;         return true;
        case Exl3Role::FfnGateUpExps: n_in = E;      n_out = 2u * NFF;  n_exp = NE; return true;
        case Exl3Role::FfnGateExps:   n_in = E;      n_out = NFF;       n_exp = NE; return true;
        case Exl3Role::FfnUpExps:     n_in = E;      n_out = NFF;       n_exp = NE; return true;
        case Exl3Role::FfnDownExps:   n_in = NFF;    n_out = E;         n_exp = NE; return true;
    }
    return false;
}

bool read_env_flag(const char *name, bool default_val) {
    const char *v = std::getenv(name);
    if (!v || !*v) return default_val;
    const std::string s = to_lower_ascii(v);
    if (s == "0" || s == "off" || s == "false" || s == "no") return false;
    if (s == "1" || s == "on" || s == "true" || s == "yes") return true;
    return default_val;
}

uint32_t read_env_u32(const char *name, uint32_t default_val) {
    const char *v = std::getenv(name);
    if (!v || !*v) return default_val;
    char *end = nullptr;
    const unsigned long val = std::strtoul(v, &end, 10);
    if (end == v || (end && *end != '\0') || val == 0ul) return default_val;
    return static_cast<uint32_t>(val);
}

uint32_t infer_bits_x2_from_bytes(Exl3Codebook cb, uint32_t n_out, uint32_t n_in,
                                  uint32_t n_expert, size_t total_bytes) {
    static const uint32_t kRates[] = {3u, 4u, 5u, 6u, 7u, 8u, 10u, 12u, 16u};
    for (uint32_t bx2 : kRates) {
        const size_t one = expected_matrix_bytes(cb, n_out, n_in, bx2);
        if (one > 0u && one * static_cast<size_t>(n_expert) == total_bytes) {
            return bx2;
        }
    }
    return 0u;
}

bool get_meta_u32_any(const q4::gguf_model_file &file, const std::vector<std::string> &keys, uint32_t &out) {
    for (const auto &k : keys) {
        if (file.get(k, out)) return true;
    }
    return false;
}

bool get_meta_f32_any(const q4::gguf_model_file &file, const std::vector<std::string> &keys, float &out) {
    for (const auto &k : keys) {
        if (file.get(k, out)) return true;
    }
    return false;
}

bool get_meta_str_any(const q4::gguf_model_file &file, const std::vector<std::string> &keys, std::string &out) {
    for (const auto &k : keys) {
        if (file.get(k, out)) return true;
    }
    return false;
}

void validate_matrix_view(const Exl3MatrixView &m) {
    if (!valid_bits_x2(m.bits_x2)) {
        throw std::invalid_argument("exl3_ik2: unsupported bits_x2=" + std::to_string(m.bits_x2) +
                                    " for tensor " + m.stem);
    }
    if (m.n_in == 0u || m.n_out == 0u || m.n_expert == 0u) {
        throw std::invalid_argument("exl3_ik2: zero dimension for tensor " + m.stem);
    }
    if (m.codebook == Exl3Codebook::UniformTile) {
        if ((m.n_in & 255u) != 0u) {
            throw std::invalid_argument("exl3_ik2: UniformTile requires n_in multiple of 256 for " + m.stem);
        }
    } else {
        if ((m.n_in & 15u) != 0u || (m.n_out & 15u) != 0u) {
            throw std::invalid_argument("exl3_ik2: trellis requires n_in and n_out multiples of 16 for " + m.stem);
        }
    }
    const size_t exp_one = expected_matrix_bytes(m.codebook, m.n_out, m.n_in, m.bits_x2);
    if (m.trellis_data == nullptr || m.expert_trellis_bytes != exp_one ||
        m.trellis_bytes != exp_one * static_cast<size_t>(m.n_expert)) {
        throw std::invalid_argument("exl3_ik2: trellis byte size mismatch for " + m.stem);
    }
    if (!m.suh.empty()) {
        const size_t want = m.suh_per_expert ? (static_cast<size_t>(m.n_expert) * m.n_in) : m.n_in;
        if (m.suh.size() != want) {
            throw std::invalid_argument("exl3_ik2: suh size mismatch for " + m.stem);
        }
        if (m.had_dim_in != 16u && m.had_dim_in != 128u) {
            throw std::invalid_argument("exl3_ik2: invalid had_dim_in for " + m.stem);
        }
        if ((m.n_in % m.had_dim_in) != 0u) {
            throw std::invalid_argument("exl3_ik2: n_in not divisible by had_dim_in for " + m.stem);
        }
    }
    if (!m.svh.empty()) {
        const size_t want = m.svh_per_expert ? (static_cast<size_t>(m.n_expert) * m.n_out) : m.n_out;
        if (m.svh.size() != want) {
            throw std::invalid_argument("exl3_ik2: svh size mismatch for " + m.stem);
        }
        if (m.had_dim_out != 16u && m.had_dim_out != 128u) {
            throw std::invalid_argument("exl3_ik2: invalid had_dim_out for " + m.stem);
        }
        if ((m.n_out % m.had_dim_out) != 0u) {
            throw std::invalid_argument("exl3_ik2: n_out not divisible by had_dim_out for " + m.stem);
        }
    }
    if (!m.expert_scale.empty() && m.expert_scale.size() != m.n_expert) {
        throw std::invalid_argument("exl3_ik2: expert_scale size mismatch for " + m.stem);
    }
}

}  // namespace

bool valid_bits_x2(uint32_t bits_x2) {
    return maya::exl3::valid_bits_x2(bits_x2);
}

uint32_t bpw_to_bits_x2(float bpw) {
    if (!std::isfinite(bpw) || bpw < 1.5f || bpw > 8.0f) return 0u;
    const float doubled = bpw * 2.0f;
    const uint32_t rounded = static_cast<uint32_t>(std::lrintf(doubled));
    if (std::fabs(doubled - static_cast<float>(rounded)) > 1e-3f) return 0u;
    return valid_bits_x2(rounded) ? rounded : 0u;
}

float bits_x2_to_bpw(uint32_t bits_x2) {
    return 0.5f * static_cast<float>(bits_x2);
}

bool parse_codebook(const std::string &name, Exl3Codebook &out) {
    const std::string low = to_lower_ascii(name);
    if (low == "mcg") {
        out = Exl3Codebook::Mcg;
        return true;
    }
    if (low == "mul1" || low == "exl3" || low == "trellis") {
        out = Exl3Codebook::Mul1;
        return true;
    }
    if (low == "tile" || low == "uniform_tile" || low == "h6") {
        out = Exl3Codebook::UniformTile;
        return true;
    }
    return false;
}

const char *codebook_name(Exl3Codebook cb) {
    switch (cb) {
        case Exl3Codebook::Mcg:         return "mcg";
        case Exl3Codebook::Mul1:        return "mul1";
        case Exl3Codebook::UniformTile: return "tile";
    }
    return "unknown";
}

size_t trellis_tile_bytes(uint32_t bits_x2) {
    return static_cast<size_t>(bits_x2) * 16u;
}

size_t expected_matrix_bytes(Exl3Codebook cb, uint32_t n_out, uint32_t n_in, uint32_t bits_x2) {
    if (!valid_bits_x2(bits_x2) || n_out == 0u || n_in == 0u) return 0u;
    if (cb == Exl3Codebook::UniformTile) {
        if ((n_in & 255u) != 0u) return 0u;
        return static_cast<size_t>(n_out) * static_cast<size_t>(n_in / 256u) * maya::exl3::tile_bytes(bits_x2);
    }
    if ((n_in & 15u) != 0u || (n_out & 15u) != 0u) return 0u;
    return static_cast<size_t>(n_out >> 4) * static_cast<size_t>(n_in >> 4) * trellis_tile_bytes(bits_x2);
}

float decode_trellis_state_f32(uint32_t state, uint32_t width, Exl3Codebook cb) {
    const uint32_t n_bins = 1u << width;
    const uint32_t mask   = n_bins - 1u;
    const float    half   = 0.5f * static_cast<float>(mask);
    const uint32_t q      = state & mask;
    const float    base   = (static_cast<float>(q) - half) / half;

    uint32_t h = 0u;
    if (cb == Exl3Codebook::Mcg) {
        h = (state * 35237u + 1u) & 0xFFFFu;
        h ^= (h >> 7);
        h = (h * 27947u) & 0xFFFFu;
    } else {
        h = ((state * 12139u) ^ (state >> 5)) & 0xFFFFu;
        h = (h * 46377u + 17u) & 0xFFFFu;
    }
    const float step   = 2.0f / static_cast<float>(n_bins);
    const float u      = (static_cast<float>(h) * (1.0f / 32767.5f)) - 1.0f;
    const float dither = u * (0.25f * step);
    return base + dither;
}

double decode_trellis_state_fp64(uint32_t state, uint32_t width, Exl3Codebook cb) {
    return static_cast<double>(decode_trellis_state_f32(state, width, cb));
}

void fwht_f32(float *vec, uint32_t dim, uint32_t had_dim) {
    if (had_dim != 16u && had_dim != 128u) {
        throw std::invalid_argument("exl3_ik2::fwht_f32: had_dim must be 16 or 128");
    }
    if ((dim % had_dim) != 0u) {
        throw std::invalid_argument("exl3_ik2::fwht_f32: dim must be multiple of had_dim");
    }
    for (uint32_t off = 0u; off < dim; off += had_dim) {
        fwht_block_f32(vec + off, had_dim);
    }
}

void fwht_fp64(double *vec, uint32_t dim, uint32_t had_dim) {
    if (had_dim != 16u && had_dim != 128u) {
        throw std::invalid_argument("exl3_ik2::fwht_fp64: had_dim must be 16 or 128");
    }
    if ((dim % had_dim) != 0u) {
        throw std::invalid_argument("exl3_ik2::fwht_fp64: dim must be multiple of had_dim");
    }
    for (uint32_t off = 0u; off < dim; off += had_dim) {
        fwht_block_fp64(vec + off, had_dim);
    }
}

const uint8_t *Exl3MatrixView::expert_trellis(uint32_t e) const {
    if (e >= n_expert || trellis_data == nullptr) {
        throw std::out_of_range("exl3_ik2::expert_trellis: expert out of range");
    }
    return trellis_data + static_cast<size_t>(e) * expert_trellis_bytes;
}

const float *Exl3MatrixView::expert_suh(uint32_t e) const {
    if (suh.empty()) return nullptr;
    if (e >= n_expert) throw std::out_of_range("exl3_ik2::expert_suh: expert out of range");
    return suh_per_expert ? (suh.data() + static_cast<size_t>(e) * n_in) : suh.data();
}

const float *Exl3MatrixView::expert_svh(uint32_t e) const {
    if (svh.empty()) return nullptr;
    if (e >= n_expert) throw std::out_of_range("exl3_ik2::expert_svh: expert out of range");
    return svh_per_expert ? (svh.data() + static_cast<size_t>(e) * n_out) : svh.data();
}

float Exl3MatrixView::scale_of(uint32_t e) const {
    if (expert_scale.empty()) return 1.0f;
    if (e >= expert_scale.size()) throw std::out_of_range("exl3_ik2::scale_of: expert out of range");
    return expert_scale[e];
}

void pack_trellis_matrix(const float *w_fp32, uint32_t n_out, uint32_t n_in,
                         uint32_t bits_x2, Exl3Codebook cb,
                         uint32_t had_dim_in, uint32_t had_dim_out,
                         uint64_t seed,
                         std::vector<uint8_t> &trellis_out,
                         std::vector<float> &suh_out,
                         std::vector<float> &svh_out) {
    if (!valid_bits_x2(bits_x2)) {
        throw std::invalid_argument("exl3_ik2::pack_trellis_matrix: invalid bits_x2");
    }
    if (cb == Exl3Codebook::UniformTile) {
        throw std::invalid_argument("exl3_ik2::pack_trellis_matrix: requires mcg or mul1 codebook");
    }
    if (n_out == 0u || n_in == 0u || (n_out & 15u) != 0u || (n_in & 15u) != 0u) {
        throw std::invalid_argument("exl3_ik2::pack_trellis_matrix: dims must be non-zero multiples of 16");
    }
    if (had_dim_in != 0u && ((had_dim_in != 16u && had_dim_in != 128u) || (n_in % had_dim_in) != 0u)) {
        throw std::invalid_argument("exl3_ik2::pack_trellis_matrix: invalid had_dim_in");
    }
    if (had_dim_out != 0u && ((had_dim_out != 16u && had_dim_out != 128u) || (n_out % had_dim_out) != 0u)) {
        throw std::invalid_argument("exl3_ik2::pack_trellis_matrix: invalid had_dim_out");
    }

    // Generate deterministic Rademacher sign vectors suh[n_in] and svh[n_out].
    suh_out.resize(n_in);
    svh_out.resize(n_out);
    for (uint32_t k = 0u; k < n_in; ++k) {
        suh_out[k] = (mix64(seed ^ (static_cast<uint64_t>(k) * 0x9e3779b97f4a7c15ull)) & 1ull) ? -1.0f : 1.0f;
    }
    for (uint32_t m = 0u; m < n_out; ++m) {
        svh_out[m] = (mix64(seed ^ 0x517cc1b727220a95ull ^ (static_cast<uint64_t>(m) * 0xbf58476d1ce4e5b9ull)) & 1ull)
                         ? -1.0f : 1.0f;
    }

    // Rotate W into trellis domain: W_rot = H_out * (diag(svh)^-1 * W * diag(suh)^-1) * H_in.
    std::vector<double> wrot(static_cast<size_t>(n_out) * static_cast<size_t>(n_in), 0.0);
    for (uint32_t m = 0u; m < n_out; ++m) {
        const double sv = static_cast<double>(svh_out[m]);
        for (uint32_t k = 0u; k < n_in; ++k) {
            wrot[static_cast<size_t>(m) * n_in + k] =
                static_cast<double>(w_fp32[static_cast<size_t>(m) * n_in + k]) * sv * static_cast<double>(suh_out[k]);
        }
    }
    if (had_dim_in != 0u) {
        for (uint32_t m = 0u; m < n_out; ++m) {
            fwht_fp64(wrot.data() + static_cast<size_t>(m) * n_in, n_in, had_dim_in);
        }
    }
    if (had_dim_out != 0u) {
        std::vector<double> col(n_out);
        for (uint32_t k = 0u; k < n_in; ++k) {
            for (uint32_t m = 0u; m < n_out; ++m) col[m] = wrot[static_cast<size_t>(m) * n_in + k];
            fwht_fp64(col.data(), n_out, had_dim_out);
            for (uint32_t m = 0u; m < n_out; ++m) wrot[static_cast<size_t>(m) * n_in + k] = col[m];
        }
    }

    double amax = 0.0;
    for (double v : wrot) amax = std::max(amax, std::fabs(v));
    const float alpha = (amax > 0.0) ? static_cast<float>(amax) : 1.0f;
    // Fold global amplitude scale into svh so trellis values stay normalized in [-1, +1].
    for (float &v : svh_out) v *= alpha;
    const double inv_alpha = 1.0 / static_cast<double>(alpha);

    const uint32_t tiles_m = n_out >> 4;
    const uint32_t tiles_k = n_in >> 4;
    const size_t   tb      = trellis_tile_bytes(bits_x2);
    trellis_out.assign(static_cast<size_t>(tiles_m) * static_cast<size_t>(tiles_k) * tb, 0u);

    const bool     odd  = (bits_x2 & 1u) != 0u;
    const uint32_t w_lo = bits_x2 >> 1;

    for (uint32_t tm = 0u; tm < tiles_m; ++tm) {
        for (uint32_t tk = 0u; tk < tiles_k; ++tk) {
            uint8_t *tp = trellis_out.data() + (static_cast<size_t>(tm) * tiles_k + tk) * tb;
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint32_t row     = tm * 16u + r;
                const uint32_t w_use   = (!odd || r < 8u) ? w_lo : (w_lo + 1u);
                const uint32_t bit_row = (!odd || r < 8u)
                                             ? (r * 16u * w_lo)
                                             : (128u * w_lo + (r - 8u) * 16u * (w_lo + 1u));
                const uint32_t mask    = (1u << w_use) - 1u;
                const double   half    = 0.5 * static_cast<double>(mask);

                uint32_t state = ((r * 0x9E37u) + 0x1357u) & 0xFFFFu;
                uint32_t bpos  = bit_row;
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint32_t col = tk * 16u + c;
                    const double target = std::max(-1.0, std::min(1.0,
                        wrot[static_cast<size_t>(row) * n_in + col] * inv_alpha));
                    int q0 = static_cast<int>(std::lrint((target + 1.0) * half));
                    q0 = std::max(0, std::min(static_cast<int>(mask), q0));

                    uint32_t best_q = static_cast<uint32_t>(q0);
                    double   best_err = 1e30;
                    const int lo_q = std::max(0, q0 - 1);
                    const int hi_q = std::min(static_cast<int>(mask), q0 + 1);
                    for (int cand = lo_q; cand <= hi_q; ++cand) {
                        const uint32_t next_st = ((state << w_use) | static_cast<uint32_t>(cand)) & 0xFFFFu;
                        const double   val     = decode_trellis_state_fp64(next_st, w_use, cb);
                        const double   err     = std::fabs(val - target);
                        if (err < best_err) {
                            best_err = err;
                            best_q   = static_cast<uint32_t>(cand);
                        }
                    }
                    pack_bits_u8(tp, bpos, w_use, best_q);
                    bpos += w_use;
                    state = ((state << w_use) | best_q) & 0xFFFFu;
                }
            }
        }
    }
}

void pack_uniform_tile_matrix(const float *w_fp32, uint32_t n_out, uint32_t n_in,
                              uint32_t bits_x2, bool tile_hadamard,
                              uint64_t seed,
                              std::vector<uint8_t> &tiles_out,
                              std::vector<float> &suh_out,
                              std::vector<float> &svh_out,
                              uint32_t had_dim_in,
                              uint32_t had_dim_out) {
    if (!valid_bits_x2(bits_x2) || (n_in & 255u) != 0u || n_out == 0u || n_in == 0u) {
        throw std::invalid_argument("exl3_ik2::pack_uniform_tile_matrix: invalid dims or bits_x2");
    }
    std::vector<float> work(w_fp32, w_fp32 + static_cast<size_t>(n_out) * n_in);
    suh_out.clear();
    svh_out.clear();

    if (had_dim_in != 0u) {
        suh_out.resize(n_in);
        for (uint32_t k = 0u; k < n_in; ++k) {
            suh_out[k] = (mix64(seed ^ (static_cast<uint64_t>(k) * 0x9e3779b97f4a7c15ull)) & 1ull) ? -1.0f : 1.0f;
        }
        for (uint32_t m = 0u; m < n_out; ++m) {
            float *row = work.data() + static_cast<size_t>(m) * n_in;
            for (uint32_t k = 0u; k < n_in; ++k) row[k] *= suh_out[k];
            fwht_f32(row, n_in, had_dim_in);
        }
    }
    if (had_dim_out != 0u) {
        svh_out.resize(n_out);
        for (uint32_t m = 0u; m < n_out; ++m) {
            svh_out[m] = (mix64(seed ^ 0x517cc1b727220a95ull ^ (static_cast<uint64_t>(m) * 0xbf58476d1ce4e5b9ull)) & 1ull)
                             ? -1.0f : 1.0f;
        }
        std::vector<float> col(n_out);
        for (uint32_t k = 0u; k < n_in; ++k) {
            for (uint32_t m = 0u; m < n_out; ++m) col[m] = work[static_cast<size_t>(m) * n_in + k] * svh_out[m];
            fwht_f32(col.data(), n_out, had_dim_out);
            for (uint32_t m = 0u; m < n_out; ++m) work[static_cast<size_t>(m) * n_in + k] = col[m];
        }
    }

    const uint32_t nt = n_in / 256u;
    const size_t   tb = maya::exl3::tile_bytes(bits_x2);
    tiles_out.assign(static_cast<size_t>(n_out) * nt * tb, 0u);
    for (uint32_t o = 0u; o < n_out; ++o) {
        for (uint32_t ti = 0u; ti < nt; ++ti) {
            const uint16_t salt = static_cast<uint16_t>((seed + o * 31u + ti) & 0x7fffu);
            maya::exl3::pack_tile(work.data() + static_cast<size_t>(o) * n_in + static_cast<size_t>(ti) * 256u,
                                  tiles_out.data() + (static_cast<size_t>(o) * nt + ti) * tb,
                                  bits_x2, tile_hadamard, salt);
        }
    }
}

void dequant_matrix_fp64(const Exl3MatrixView &m, uint32_t expert, double *out_fp64) {
    validate_matrix_view(m);
    const uint8_t *tr = m.expert_trellis(expert);
    const double   sc = static_cast<double>(m.scale_of(expert));
    const size_t   total = static_cast<size_t>(m.n_out) * static_cast<size_t>(m.n_in);

    if (m.codebook == Exl3Codebook::UniformTile) {
        const uint32_t nt = m.n_in / 256u;
        const size_t   tb = maya::exl3::tile_bytes(m.bits_x2);
        float tile_f[256];
        for (uint32_t o = 0u; o < m.n_out; ++o) {
            for (uint32_t ti = 0u; ti < nt; ++ti) {
                maya::exl3::dequant_tile_scalar(tr + (static_cast<size_t>(o) * nt + ti) * tb, m.bits_x2, tile_f);
                for (uint32_t k = 0u; k < 256u; ++k) {
                    out_fp64[static_cast<size_t>(o) * m.n_in + static_cast<size_t>(ti) * 256u + k] =
                        static_cast<double>(tile_f[k]) * sc;
                }
            }
        }
    } else {
        const uint32_t tiles_m = m.n_out >> 4;
        const uint32_t tiles_k = m.n_in >> 4;
        const size_t   tb      = trellis_tile_bytes(m.bits_x2);
        const bool     odd     = (m.bits_x2 & 1u) != 0u;
        const uint32_t w_lo    = m.bits_x2 >> 1;

        for (uint32_t tm = 0u; tm < tiles_m; ++tm) {
            for (uint32_t tk = 0u; tk < tiles_k; ++tk) {
                const uint8_t *tp = tr + (static_cast<size_t>(tm) * tiles_k + tk) * tb;
                for (uint32_t r = 0u; r < 16u; ++r) {
                    const uint32_t row     = tm * 16u + r;
                    const uint32_t w_use   = (!odd || r < 8u) ? w_lo : (w_lo + 1u);
                    const uint32_t bit_row = (!odd || r < 8u)
                                                 ? (r * 16u * w_lo)
                                                 : (128u * w_lo + (r - 8u) * 16u * (w_lo + 1u));
                    uint32_t state = ((r * 0x9E37u) + 0x1357u) & 0xFFFFu;
                    uint32_t bpos  = bit_row;
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        const uint32_t code = unpack_bits_u8(tp, bpos, w_use);
                        bpos += w_use;
                        state = ((state << w_use) | code) & 0xFFFFu;
                        out_fp64[static_cast<size_t>(row) * m.n_in + tk * 16u + c] =
                            decode_trellis_state_fp64(state, w_use, m.codebook) * sc;
                    }
                }
            }
        }
    }

    const float *suh = m.expert_suh(expert);
    if (suh != nullptr && m.had_dim_in != 0u) {
        for (uint32_t o = 0u; o < m.n_out; ++o) {
            double *row = out_fp64 + static_cast<size_t>(o) * m.n_in;
            fwht_fp64(row, m.n_in, m.had_dim_in);
            for (uint32_t k = 0u; k < m.n_in; ++k) row[k] *= static_cast<double>(suh[k]);
        }
    }
    const float *svh = m.expert_svh(expert);
    if (svh != nullptr && m.had_dim_out != 0u) {
        std::vector<double> col(m.n_out);
        for (uint32_t k = 0u; k < m.n_in; ++k) {
            for (uint32_t o = 0u; o < m.n_out; ++o) col[o] = out_fp64[static_cast<size_t>(o) * m.n_in + k];
            fwht_fp64(col.data(), m.n_out, m.had_dim_out);
            for (uint32_t o = 0u; o < m.n_out; ++o) {
                out_fp64[static_cast<size_t>(o) * m.n_in + k] = col[o] * static_cast<double>(svh[o]);
            }
        }
    }
    (void) total;
}

void dequant_matrix_f32(const Exl3MatrixView &m, uint32_t expert, float *out_f32) {
    const size_t total = static_cast<size_t>(m.n_out) * static_cast<size_t>(m.n_in);
    std::vector<double> tmp(total);
    dequant_matrix_fp64(m, expert, tmp.data());
    for (size_t i = 0; i < total; ++i) out_f32[i] = static_cast<float>(tmp[i]);
}

void cpu_gemm_f32(const Exl3MatrixView &m, uint32_t expert, const float *x, float *y, uint32_t T) {
    if (T == 0u) return;
    validate_matrix_view(m);
    const uint8_t *tr  = m.expert_trellis(expert);
    const float   *suh = m.expert_suh(expert);
    const float   *svh = m.expert_svh(expert);
    const float    sc  = m.scale_of(expert);

    std::vector<float> x_rot;
    const float *x_use = x;
    if (suh != nullptr && m.had_dim_in != 0u) {
        x_rot.resize(static_cast<size_t>(T) * m.n_in);
        for (uint32_t t = 0u; t < T; ++t) {
            const float *xr = x + static_cast<size_t>(t) * m.n_in;
            float       *dr = x_rot.data() + static_cast<size_t>(t) * m.n_in;
            for (uint32_t k = 0u; k < m.n_in; ++k) dr[k] = xr[k] * suh[k];
            fwht_f32(dr, m.n_in, m.had_dim_in);
        }
        x_use = x_rot.data();
    }

    if (m.codebook == Exl3Codebook::UniformTile) {
        maya::exl3::gemm_simd(tr, x_use, y, T, m.n_out, m.n_in, m.bits_x2);
        if (sc != 1.0f) {
            const size_t n = static_cast<size_t>(T) * m.n_out;
            for (size_t i = 0; i < n; ++i) y[i] *= sc;
        }
    } else {
        const uint32_t tiles_m = m.n_out >> 4;
        const uint32_t tiles_k = m.n_in >> 4;
        const size_t   tb      = trellis_tile_bytes(m.bits_x2);
        const bool     odd     = (m.bits_x2 & 1u) != 0u;
        const uint32_t w_lo    = m.bits_x2 >> 1;

        for (uint32_t t = 0u; t < T; ++t) {
            const float *xt = x_use + static_cast<size_t>(t) * m.n_in;
            float       *yt = y + static_cast<size_t>(t) * m.n_out;
            for (uint32_t tm = 0u; tm < tiles_m; ++tm) {
                for (uint32_t r = 0u; r < 16u; ++r) {
                    const uint32_t w_use   = (!odd || r < 8u) ? w_lo : (w_lo + 1u);
                    const uint32_t bit_row = (!odd || r < 8u)
                                                 ? (r * 16u * w_lo)
                                                 : (128u * w_lo + (r - 8u) * 16u * (w_lo + 1u));
                    float acc = 0.0f;
                    for (uint32_t tk = 0u; tk < tiles_k; ++tk) {
                        const uint8_t *tp = tr + (static_cast<size_t>(tm) * tiles_k + tk) * tb;
                        const float   *xk = xt + static_cast<size_t>(tk) * 16u;
                        uint32_t state = ((r * 0x9E37u) + 0x1357u) & 0xFFFFu;
                        uint32_t bpos  = bit_row;
                        for (uint32_t c = 0u; c < 16u; ++c) {
                            const uint32_t code = unpack_bits_u8(tp, bpos, w_use);
                            bpos += w_use;
                            state = ((state << w_use) | code) & 0xFFFFu;
                            acc += decode_trellis_state_f32(state, w_use, m.codebook) * xk[c];
                        }
                    }
                    yt[tm * 16u + r] = acc * sc;
                }
            }
        }
    }

    if (svh != nullptr && m.had_dim_out != 0u) {
        for (uint32_t t = 0u; t < T; ++t) {
            float *yt = y + static_cast<size_t>(t) * m.n_out;
            fwht_f32(yt, m.n_out, m.had_dim_out);
            for (uint32_t o = 0u; o < m.n_out; ++o) yt[o] *= svh[o];
        }
    }
}

void cpu_gemm_fp64(const Exl3MatrixView &m, uint32_t expert, const float *x, double *y, uint32_t T) {
    if (T == 0u) return;
    validate_matrix_view(m);
    std::vector<double> w_dq(static_cast<size_t>(m.n_out) * static_cast<size_t>(m.n_in));
    dequant_matrix_fp64(m, expert, w_dq.data());
    for (uint32_t t = 0u; t < T; ++t) {
        const float *xt = x + static_cast<size_t>(t) * m.n_in;
        double      *yt = y + static_cast<size_t>(t) * m.n_out;
        for (uint32_t o = 0u; o < m.n_out; ++o) {
            const double *wr = w_dq.data() + static_cast<size_t>(o) * m.n_in;
            double acc = 0.0;
            for (uint32_t k = 0u; k < m.n_in; ++k) acc += wr[k] * static_cast<double>(xt[k]);
            yt[o] = acc;
        }
    }
}

void cpu_moe_forward_fp64(const Exl3MatrixView *m_gu,
                          const Exl3MatrixView *m_g,
                          const Exl3MatrixView *m_u,
                          const Exl3MatrixView &m_d,
                          const float *x, const int32_t *sel, const float *wts,
                          uint32_t T, uint32_t k_used,
                          float gate_cap, float up_cap,
                          double *out_fp64) {
    const uint32_t E   = m_d.n_out;
    const uint32_t NFF = m_d.n_in;
    std::fill(out_fp64, out_fp64 + static_cast<size_t>(T) * E, 0.0);

    std::vector<double> gu_row(m_gu ? static_cast<size_t>(2u * NFF) : 0u);
    std::vector<double> g_row(NFF), u_row(NFF);
    std::vector<float>  act_f32(NFF);
    std::vector<double> dn_row(E);

    for (uint32_t t = 0u; t < T; ++t) {
        const float *xt = x + static_cast<size_t>(t) * E;
        for (uint32_t ki = 0u; ki < k_used; ++ki) {
            const int32_t eid = sel[static_cast<size_t>(t) * k_used + ki];
            const double  wt  = static_cast<double>(wts[static_cast<size_t>(t) * k_used + ki]);
            if (eid < 0 || static_cast<uint32_t>(eid) >= m_d.n_expert || wt == 0.0) continue;
            const uint32_t e = static_cast<uint32_t>(eid);

            if (m_gu != nullptr) {
                cpu_gemm_fp64(*m_gu, e, xt, gu_row.data(), 1u);
                for (uint32_t j = 0u; j < NFF; ++j) {
                    g_row[j] = gu_row[j];
                    u_row[j] = gu_row[NFF + j];
                }
            } else {
                cpu_gemm_fp64(*m_g, e, xt, g_row.data(), 1u);
                cpu_gemm_fp64(*m_u, e, xt, u_row.data(), 1u);
            }

            for (uint32_t j = 0u; j < NFF; ++j) {
                const double gv = g_row[j];
                const double uv = u_row[j];
                const double sg = 1.0 / (1.0 + std::exp(-gv));
                const double gt = static_cast<double>(gate_cap) * std::tanh(gv / static_cast<double>(gate_cap)) * sg;
                const double ut = static_cast<double>(up_cap) * std::tanh(uv / static_cast<double>(up_cap));
                act_f32[j] = static_cast<float>(gt * ut);
            }

            cpu_gemm_fp64(m_d, e, act_f32.data(), dn_row.data(), 1u);
            double *ot = out_fp64 + static_cast<size_t>(t) * E;
            for (uint32_t j = 0u; j < E; ++j) ot[j] += wt * dn_row[j];
        }
    }
}

// ---- #1537 Exl3ExpertShortlist -----------------------------------------------------------------

Exl3ShortlistConfig Exl3ShortlistConfig::from_env(uint32_t default_cap) {
    Exl3ShortlistConfig cfg{};
    cfg.enabled          = read_env_flag("MAYA_IK2_EXL3_SHORTLIST", true);
    cfg.capacity         = read_env_u32("MAYA_IK2_EXL3_SHORTLIST_CAP", default_cap > 0u ? default_cap : 32u);
    cfg.bypass_full_scan = read_env_flag("MAYA_IK2_EXL3_SHORTLIST_BYPASS", false);
    return cfg;
}

void Exl3ExpertShortlist::configure(uint32_t n_phys_layers, uint32_t n_expert, const Exl3ShortlistConfig &cfg) {
    cfg_ = cfg;
    n_expert_ = n_expert;
    eff_capacity_ = (n_expert_ == 0u) ? 0u : std::max<uint32_t>(1u, std::min<uint32_t>(cfg.capacity, n_expert_));
    layers_.clear();
    layers_.resize(n_phys_layers);
    for (auto &ls : layers_) {
        ls.entries.assign(n_expert_, Entry{});
        ls.slot_owner.assign(eff_capacity_, -1);
        ls.step_seq = 0u;
        ls.resident = 0u;
        ls.stats = Exl3ShortlistStats{};
        ls.stats.capacity = eff_capacity_;
    }
}

void Exl3ExpertShortlist::reset() {
    for (auto &ls : layers_) {
        for (auto &e : ls.entries) e = Entry{};
        std::fill(ls.slot_owner.begin(), ls.slot_owner.end(), -1);
        ls.step_seq = 0u;
        ls.resident = 0u;
        ls.stats = Exl3ShortlistStats{};
        ls.stats.capacity = eff_capacity_;
    }
}

void Exl3ExpertShortlist::plan_step(uint32_t phys_layer, const int32_t *sel_ids, size_t n_sel,
                                    Exl3ShortlistPlan &out_plan) {
    out_plan.active_experts.clear();
    out_plan.used_shortlist = false;
    if (phys_layer >= layers_.size() || n_expert_ == 0u) return;

    LayerState &ls = layers_[phys_layer];

    // Deduplicate unique valid experts in deterministic ascending expert_id order.
    std::vector<uint32_t> unique_ids;
    unique_ids.reserve(n_sel);
    for (size_t i = 0; i < n_sel; ++i) {
        const int32_t id = sel_ids[i];
        if (id >= 0 && static_cast<uint32_t>(id) < n_expert_) {
            unique_ids.push_back(static_cast<uint32_t>(id));
        }
    }
    std::sort(unique_ids.begin(), unique_ids.end());
    unique_ids.erase(std::unique(unique_ids.begin(), unique_ids.end()), unique_ids.end());

    if (!cfg_.enabled || cfg_.bypass_full_scan || eff_capacity_ == 0u) {
        ++ls.stats.full_scan_fallbacks;
        ls.stats.experts_touched += unique_ids.size();
        ls.stats.experts_skipped += (n_expert_ >= unique_ids.size()) ? (n_expert_ - unique_ids.size()) : 0u;
        for (uint32_t eid : unique_ids) {
            Exl3ShortlistAction act{};
            act.expert_id   = eid;
            act.slot        = -1;
            act.need_upload = false;
            act.is_hit      = false;
            out_plan.active_experts.push_back(act);
        }
        return;
    }

    out_plan.used_shortlist = true;
    ++ls.step_seq;
    if (cfg_.decay_interval > 0u && (ls.step_seq % cfg_.decay_interval) == 0u) {
        for (auto &ent : ls.entries) ent.hits >>= 1;
    }

    // Track which experts are needed in this step so we never evict an expert needed right now.
    std::vector<uint8_t> needed(n_expert_, 0u);
    for (uint32_t eid : unique_ids) needed[eid] = 1u;

    // First pass: register hits & record misses.
    std::vector<uint32_t> misses;
    out_plan.active_experts.reserve(unique_ids.size());
    for (uint32_t eid : unique_ids) {
        ++ls.stats.lookups;
        Entry &ent = ls.entries[eid];
        ++ent.hits;
        ent.last_step = ls.step_seq;
        if (ent.slot >= 0) {
            ++ls.stats.hits;
            Exl3ShortlistAction act{};
            act.expert_id   = eid;
            act.slot        = ent.slot;
            act.need_upload = false;
            act.is_hit      = true;
            out_plan.active_experts.push_back(act);
        } else {
            ++ls.stats.misses;
            misses.push_back(eid);
        }
    }

    // Second pass: admit misses into free slots or evict lowest-ranked non-needed resident.
    // Deterministic victim selection: lowest hits, then oldest last_step, then HIGHEST expert_id
    // (so lower expert_id deterministically wins ties and stays resident).
    auto victim_is_worse = [&](uint32_t cand, uint32_t cur_victim) -> bool {
        const Entry &a = ls.entries[cand];
        const Entry &b = ls.entries[cur_victim];
        if (a.hits != b.hits) return a.hits < b.hits;
        if (a.last_step != b.last_step) return a.last_step < b.last_step;
        return cand > cur_victim;
    };

    for (uint32_t eid : misses) {
        int32_t assigned_slot = -1;
        int32_t evicted_id    = -1;

        if (ls.resident < eff_capacity_) {
            for (uint32_t s = 0u; s < eff_capacity_; ++s) {
                if (ls.slot_owner[s] < 0) {
                    assigned_slot = static_cast<int32_t>(s);
                    break;
                }
            }
            if (assigned_slot >= 0) {
                ls.slot_owner[static_cast<size_t>(assigned_slot)] = static_cast<int32_t>(eid);
                ls.entries[eid].slot = assigned_slot;
                ++ls.resident;
                ++ls.stats.admissions;
            }
        } else {
            int32_t victim_eid = -1;
            for (uint32_t s = 0u; s < eff_capacity_; ++s) {
                const int32_t owner = ls.slot_owner[s];
                if (owner < 0 || needed[static_cast<size_t>(owner)] != 0u) continue;
                if (victim_eid < 0 || victim_is_worse(static_cast<uint32_t>(owner), static_cast<uint32_t>(victim_eid))) {
                    victim_eid = owner;
                }
            }
            if (victim_eid >= 0) {
                assigned_slot = ls.entries[static_cast<size_t>(victim_eid)].slot;
                ls.entries[static_cast<size_t>(victim_eid)].slot = -1;
                ls.slot_owner[static_cast<size_t>(assigned_slot)] = static_cast<int32_t>(eid);
                ls.entries[eid].slot = assigned_slot;
                evicted_id = victim_eid;
                ++ls.stats.evictions;
                ++ls.stats.admissions;
            } else {
                // Step has more unique active experts than shortlist capacity: overflow fallback.
                ++ls.stats.full_scan_fallbacks;
            }
        }

        Exl3ShortlistAction act{};
        act.expert_id      = eid;
        act.slot           = assigned_slot;
        act.need_upload    = true;
        act.is_hit         = false;
        act.evicted_expert = evicted_id;
        out_plan.active_experts.push_back(act);
    }

    // Keep output actions in deterministic ascending expert_id order.
    std::sort(out_plan.active_experts.begin(), out_plan.active_experts.end(),
              [](const Exl3ShortlistAction &a, const Exl3ShortlistAction &b) {
                  return a.expert_id < b.expert_id;
              });

    ls.stats.resident_count = ls.resident;
    ls.stats.experts_touched += unique_ids.size();
    ls.stats.experts_skipped += (n_expert_ >= unique_ids.size()) ? (n_expert_ - unique_ids.size()) : 0u;
}

void Exl3ExpertShortlist::record_h2d_bytes(uint32_t phys_layer, uint64_t bytes) {
    if (phys_layer < layers_.size()) {
        layers_[phys_layer].stats.h2d_bytes += bytes;
    }
}

bool Exl3ExpertShortlist::is_resident(uint32_t phys_layer, uint32_t expert_id) const {
    return slot_of(phys_layer, expert_id) >= 0;
}

int32_t Exl3ExpertShortlist::slot_of(uint32_t phys_layer, uint32_t expert_id) const {
    if (phys_layer >= layers_.size() || expert_id >= n_expert_) return -1;
    return layers_[phys_layer].entries[expert_id].slot;
}

std::vector<uint32_t> Exl3ExpertShortlist::resident_experts_ranked(uint32_t phys_layer) const {
    std::vector<uint32_t> res;
    if (phys_layer >= layers_.size()) return res;
    const LayerState &ls = layers_[phys_layer];
    for (uint32_t e = 0u; e < n_expert_; ++e) {
        if (ls.entries[e].slot >= 0) res.push_back(e);
    }
    std::sort(res.begin(), res.end(), [&](uint32_t a, uint32_t b) {
        const Entry &ea = ls.entries[a];
        const Entry &eb = ls.entries[b];
        if (ea.hits != eb.hits) return ea.hits > eb.hits;
        if (ea.last_step != eb.last_step) return ea.last_step > eb.last_step;
        return a < b;
    });
    return res;
}

Exl3ShortlistStats Exl3ExpertShortlist::layer_stats(uint32_t phys_layer) const {
    if (phys_layer >= layers_.size()) return Exl3ShortlistStats{};
    return layers_[phys_layer].stats;
}

Exl3ShortlistStats Exl3ExpertShortlist::stats() const {
    Exl3ShortlistStats tot{};
    tot.capacity = eff_capacity_;
    for (const auto &ls : layers_) {
        tot.lookups             += ls.stats.lookups;
        tot.hits                += ls.stats.hits;
        tot.misses              += ls.stats.misses;
        tot.admissions          += ls.stats.admissions;
        tot.evictions           += ls.stats.evictions;
        tot.full_scan_fallbacks += ls.stats.full_scan_fallbacks;
        tot.experts_touched     += ls.stats.experts_touched;
        tot.experts_skipped     += ls.stats.experts_skipped;
        tot.h2d_bytes           += ls.stats.h2d_bytes;
        tot.resident_count      += ls.stats.resident_count;
    }
    return tot;
}

// ---- Exl3Ik2Loader -----------------------------------------------------------------------------

void Exl3Ik2Loader::clear() {
    summary_ = Exl3Ik2Summary{};
    matrices_.clear();
    by_role_.clear();
    by_stem_.clear();
}

void Exl3Ik2Loader::register_matrix(Exl3MatrixView view) {
    validate_matrix_view(view);
    const size_t idx = matrices_.size();
    const uint64_t rkey = role_key(view.phys_layer, view.role);
    if (by_role_.find(rkey) != by_role_.end()) {
        throw std::invalid_argument("exl3_ik2: duplicate EXL3 matrix for stem " + view.stem);
    }
    if (view.is_moe()) ++summary_.n_moe_tensors;
    else ++summary_.n_dense_tensors;
    summary_.total_packed_bytes += view.trellis_bytes +
                                   view.suh.size() * sizeof(float) +
                                   view.svh.size() * sizeof(float);
    by_role_.emplace(rkey, idx);
    by_stem_.emplace(view.stem, idx);
    matrices_.push_back(std::move(view));
}

const Exl3MatrixView *Exl3Ik2Loader::find(uint32_t phys_layer, Exl3Role role) const {
    auto it = by_role_.find(role_key(phys_layer, role));
    return (it == by_role_.end()) ? nullptr : &matrices_[it->second];
}

const Exl3MatrixView *Exl3Ik2Loader::find_by_stem(const std::string &stem) const {
    auto it = by_stem_.find(stem);
    return (it == by_stem_.end()) ? nullptr : &matrices_[it->second];
}

void Exl3Ik2Loader::parse_from_gguf(const q4::gguf_model_file &file,
                                    uint32_t n_phys_layers,
                                    uint32_t n_embd, uint32_t n_head, uint32_t n_kv_head,
                                    uint32_t head_dim, uint32_t rel_length,
                                    uint32_t n_expert, uint32_t n_ff, uint32_t n_vocab) {
    clear();

    // Parse global EXL3 defaults from GGUF metadata (supports inkling2.exl3.*, inkling2_loop.exl3.*, exl3.*).
    std::string cb_str;
    if (get_meta_str_any(file, {"inkling2.exl3.codebook", "inkling2_loop.exl3.codebook", "exl3.codebook"}, cb_str)) {
        if (!parse_codebook(cb_str, summary_.default_codebook)) {
            throw std::invalid_argument("exl3_ik2: unknown EXL3 codebook metadata '" + cb_str + "'");
        }
    }
    uint32_t bx2_meta = 0u;
    if (get_meta_u32_any(file, {"inkling2.exl3.bits_x2", "inkling2_loop.exl3.bits_x2", "exl3.bits_x2"}, bx2_meta)) {
        if (!valid_bits_x2(bx2_meta)) {
            throw std::invalid_argument("exl3_ik2: unsupported exl3.bits_x2=" + std::to_string(bx2_meta));
        }
        summary_.default_bits_x2 = bx2_meta;
    } else {
        float bpw_meta = 0.0f;
        if (get_meta_f32_any(file, {"inkling2.exl3.bpw", "inkling2_loop.exl3.bpw", "exl3.bpw",
                                    "inkling2.exl3.bits", "inkling2_loop.exl3.bits", "exl3.bits"}, bpw_meta)) {
            const uint32_t conv = bpw_to_bits_x2(bpw_meta);
            if (conv == 0u) {
                throw std::invalid_argument("exl3_ik2: unsupported exl3.bpw=" + std::to_string(bpw_meta));
            }
            summary_.default_bits_x2 = conv;
        }
    }
    uint32_t had_meta = 0u;
    if (get_meta_u32_any(file, {"inkling2.exl3.hadamard_dim", "inkling2_loop.exl3.hadamard_dim", "exl3.hadamard_dim"},
                         had_meta)) {
        if (had_meta != 16u && had_meta != 128u) {
            throw std::invalid_argument("exl3_ik2: unsupported exl3.hadamard_dim=" + std::to_string(had_meta));
        }
        summary_.default_had_dim = had_meta;
    }
    uint32_t cap_meta = 0u;
    if (get_meta_u32_any(file, {"inkling2.exl3.shortlist_capacity", "inkling2_loop.exl3.shortlist_capacity",
                                "exl3.shortlist_capacity"}, cap_meta) && cap_meta > 0u) {
        summary_.suggested_shortlist_cap = cap_meta;
    }

    // Discover all EXL3 payload tensors (<stem>.trellis or <stem>.exl3).
    for (const q4::gguf_tensor &t : file.tensors()) {
        bool is_trellis = false;
        bool is_tile    = false;
        std::string stem;
        if (t.name.size() > 8u && t.name.compare(t.name.size() - 8u, 8u, ".trellis") == 0) {
            is_trellis = true;
            stem = t.name.substr(0u, t.name.size() - 8u);
        } else if (t.name.size() > 5u && t.name.compare(t.name.size() - 5u, 5u, ".exl3") == 0) {
            is_tile = true;
            stem = t.name.substr(0u, t.name.size() - 5u);
        } else {
            continue;
        }

        uint32_t phys = kGlobalLayer;
        Exl3Role role = Exl3Role::AttnQ;
        if (!parse_ik2_stem(stem, phys, role)) continue;
        if (phys != kGlobalLayer && phys >= n_phys_layers) {
            throw std::invalid_argument("exl3_ik2: layer index out of range for tensor " + t.name);
        }

        uint32_t n_in = 0u, n_out = 0u, n_exp = 1u;
        if (!role_expected_dims(role, n_embd, n_head, n_kv_head, head_dim, rel_length,
                                n_expert, n_ff, n_vocab, n_in, n_out, n_exp)) {
            continue;
        }

        Exl3MatrixView view{};
        view.stem       = stem;
        view.phys_layer = phys;
        view.role       = role;
        view.n_in       = n_in;
        view.n_out      = n_out;
        view.n_expert   = n_exp;

        // Per-tensor codebook override or global default.
        view.codebook = is_tile ? Exl3Codebook::UniformTile : summary_.default_codebook;
        if (is_trellis && view.codebook == Exl3Codebook::UniformTile) {
            view.codebook = Exl3Codebook::Mul1;
        }
        std::string t_cb;
        if (file.get(stem + ".exl3.codebook", t_cb)) {
            if (!parse_codebook(t_cb, view.codebook)) {
                throw std::invalid_argument("exl3_ik2: invalid per-tensor codebook '" + t_cb + "' for " + stem);
            }
        }

        // Per-tensor bits_x2 / bpw override, else infer from payload bytes, else validate default.
        uint32_t t_bx2 = 0u;
        float    t_bpw = 0.0f;
        if (file.get(stem + ".exl3.bits_x2", t_bx2)) {
            if (!valid_bits_x2(t_bx2)) {
                throw std::invalid_argument("exl3_ik2: invalid per-tensor bits_x2=" + std::to_string(t_bx2) +
                                            " for " + stem);
            }
            view.bits_x2 = t_bx2;
        } else if (file.get(stem + ".exl3.bpw", t_bpw)) {
            const uint32_t conv = bpw_to_bits_x2(t_bpw);
            if (conv == 0u) {
                throw std::invalid_argument("exl3_ik2: invalid per-tensor bpw=" + std::to_string(t_bpw) +
                                            " for " + stem);
            }
            view.bits_x2 = conv;
        } else {
            const uint32_t inferred = infer_bits_x2_from_bytes(view.codebook, n_out, n_in, n_exp,
                                                               static_cast<size_t>(t.nbytes));
            view.bits_x2 = (inferred != 0u) ? inferred : summary_.default_bits_x2;
        }

        uint32_t thad = 0u;
        if (file.get(stem + ".exl3.tile_hadamard", thad)) {
            view.tile_hadamard = (thad != 0u);
        }

        view.trellis_data         = t.data;
        view.trellis_bytes        = static_cast<size_t>(t.nbytes);
        view.expert_trellis_bytes = expected_matrix_bytes(view.codebook, n_out, n_in, view.bits_x2);

        // Optional Hadamard sign vectors suh / svh.
        const uint32_t pref_had = summary_.default_had_dim;
        view.had_dim_in  = (pref_had == 128u && (n_in % 128u) == 0u) ? 128u : 16u;
        view.had_dim_out = (pref_had == 128u && (n_out % 128u) == 0u) ? 128u : 16u;

        if (const q4::gguf_tensor *t_suh = file.tensor(stem + ".suh")) {
            view.suh = decode_tensor_vec_f32(t_suh);
            view.suh_per_expert = (n_exp > 1u && view.suh.size() == static_cast<size_t>(n_exp) * n_in);
        } else {
            view.had_dim_in = 0u;
        }
        if (const q4::gguf_tensor *t_svh = file.tensor(stem + ".svh")) {
            view.svh = decode_tensor_vec_f32(t_svh);
            view.svh_per_expert = (n_exp > 1u && view.svh.size() == static_cast<size_t>(n_exp) * n_out);
        } else {
            view.had_dim_out = 0u;
        }
        if (const q4::gguf_tensor *t_sc = file.tensor(stem + ".scale")) {
            view.expert_scale = decode_tensor_vec_f32(t_sc);
        }

        register_matrix(std::move(view));
    }
}

}  // namespace maya::exl3_ik2
