// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
//
// q4t_tiny_fitq.h - a small synthetic Qwen4-MoE checkpoint in the FITQ 1.0 container, written into a folder for the
// tests that need a FITQ model and must not depend on a downloaded one. The weights are random; what matters is the
// structure: linear-attention and full-attention layers in turn, a PLE layer, routed experts of several byte sizes
// (their codes differ, as in real files), the drafter block, and a vocabulary large enough for the draft head's
// prefix. q4::model::load(folder) reads it as it reads a real checkpoint.
//
// The container builder is the one of tests/qwen4moe/test_fitq.cpp (kept there for the format's own tests).
#pragma once

#include "q4_fitq.h"
#include "q4_quant.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace q4t {

// Simple deterministic PRNG for synthetic test data
struct rng32 {
    uint32_t s;
    explicit rng32(uint32_t seed) : s(seed ? seed : 0xA5A5A5A5u) {}
    uint32_t next() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float next_f32(float lo = -1.0f, float hi = 1.0f) {
        return lo + (hi - lo) * ((float) (next() & 0x00FFFFFFu) / (float) 0x01000000u);
    }
};

struct syn_record {
    std::string                             extra_json;  // comma-separated JSON fields inside record object (sorted)
    std::map<std::string, std::vector<uint8_t>> parts;
};

struct syn_fitq_builder {
    std::map<std::string, syn_record> records;
    std::string                       meta_extra;   // optional sorted JSON members before "names"
    std::string                       names_json =
        "\"embedding\":\"model.language_model.embed_tokens.weight\","
        "\"experts\":\"mlp.experts\","
        "\"head\":\"lm_head.weight\","
        "\"layers\":\"model.language_model.layers.\"";
    std::string                       partial_json = "null";
    std::string                       source_files_json;  // optional raw JSON object for meta.source_files
    std::string                       drafter_json;       // optional raw JSON object for meta.drafter
    std::string                       model_meta_json;    // optional raw JSON object for meta.model

    static std::string jstr(const std::string & s) {
        std::string o = "\"";
        for (unsigned char c : s) {
            if (c == '"') o += "\\\"";
            else if (c == '\\') o += "\\\\";
            else if (c == '\n') o += "\\n";
            else if (c == '\r') o += "\\r";
            else if (c == '\t') o += "\\t";
            else o.push_back((char) c);
        }
        o.push_back('"');
        return o;
    }

    static std::string f32_exact_json(float v) {
        std::ostringstream os;
        os << std::setprecision(17) << (double) v;
        std::string s = os.str();
        if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
            s += ".0";
        }
        return s;
    }

    void add_exact(const std::string & name, const std::string & dtype, const std::vector<int64_t> & shape,
                   const void * data, size_t nbytes, const std::string & role = "exact_misc", int layer = -1) {
        syn_record r;
        std::ostringstream os;
        os << "\"dtype\":" << jstr(dtype) << ",\"kind\":\"exact\",\"layer\":" << layer;
        r.extra_json = os.str() + "|ROLE|" + role + "|SHAPE|";
        std::ostringstream sh;
        sh << "[";
        for (size_t i = 0; i < shape.size(); ++i) {
            sh << (i ? "," : "") << shape[i];
        }
        sh << "]";
        r.extra_json = "\"dtype\":" + jstr(dtype) + ",\"kind\":\"exact\",\"layer\":" + std::to_string(layer) +
                       ",\"role\":" + jstr(role) + ",\"shape\":" + sh.str();
        std::vector<uint8_t> buf(nbytes);
        if (nbytes > 0) std::memcpy(buf.data(), data, nbytes);
        r.parts["data"] = std::move(buf);
        records[name]   = std::move(r);
    }

    void add_signs(const std::string & name, int64_t n, int32_t block, const std::vector<uint32_t> & bits,
                   int layer = -1) {
        syn_record r;
        r.extra_json = "\"block\":" + std::to_string(block) + ",\"kind\":\"signs\",\"layer\":" +
                       std::to_string(layer) + ",\"n\":" + std::to_string(n) + ",\"role\":\"signs\",\"shape\":[" +
                       std::to_string(n) + "]";
        std::vector<uint8_t> buf(bits.size() * 4);
        std::memcpy(buf.data(), bits.data(), buf.size());
        r.parts["bits"] = std::move(buf);
        records[name]   = std::move(r);
    }

    void add_packed(const std::string & name, int8_t code, int64_t N, int64_t K, float unit, int32_t rot_in,
                    int32_t rot_out, const std::string & sign_in, const std::vector<uint32_t> & streams,
                    const std::vector<uint16_t> & s_row, const std::vector<uint32_t> & out_signs,
                    const std::string & role = "attn", int layer = 0) {
        const q4::fitq_code_info * ci = q4::fitq_code_spec(code);
        syn_record                 r;
        std::ostringstream         os;
        os << "\"L\":" << ci->L << ",\"V\":" << ci->V << ",\"centre\":" << f32_exact_json(ci->centre)
           << ",\"code\":" << jstr(ci->name) << ",\"effort\":\"1x\",\"kS\":" << ci->kS
           << ",\"kind\":\"packed\",\"layer\":" << layer << ",\"role\":" << jstr(role)
           << ",\"rot_in\":" << rot_in << ",\"rot_out\":" << rot_out << ",\"shape\":[" << N << "," << K << "]"
           << ",\"sign_in\":" << (rot_in > 1 ? jstr(sign_in) : std::string("null"))
           << ",\"unit\":" << f32_exact_json(unit);
        r.extra_json = os.str();
        if (rot_out > 1) {
            std::vector<uint8_t> osb(out_signs.size() * 4);
            std::memcpy(osb.data(), out_signs.data(), osb.size());
            r.parts["out_signs"] = std::move(osb);
        }
        {
            std::vector<uint8_t> srb(s_row.size() * 2);
            std::memcpy(srb.data(), s_row.data(), srb.size());
            r.parts["s_row"] = std::move(srb);
        }
        {
            std::vector<uint8_t> sb(streams.size() * 4);
            std::memcpy(sb.data(), streams.data(), sb.size());
            r.parts["streams"] = std::move(sb);
        }
        records[name] = std::move(r);
    }

    void add_plain8(const std::string & name, int64_t N, int64_t K, int32_t rot_in, int32_t rot_out,
                    const std::string & sign_in, const std::vector<uint8_t> & u8,
                    const std::vector<uint16_t> & s_row, const std::vector<uint32_t> & out_signs,
                    const std::string & role = "head", int layer = -1) {
        syn_record         r;
        std::ostringstream os;
        os << "\"kind\":\"plain8\",\"layer\":" << layer << ",\"role\":" << jstr(role)
           << ",\"rot_in\":" << rot_in << ",\"rot_out\":" << rot_out << ",\"shape\":[" << N << "," << K << "]"
           << ",\"sign_in\":" << (rot_in > 1 ? jstr(sign_in) : std::string("null"));
        r.extra_json = os.str();
        if (rot_out > 1) {
            std::vector<uint8_t> osb(out_signs.size() * 4);
            std::memcpy(osb.data(), out_signs.data(), osb.size());
            r.parts["out_signs"] = std::move(osb);
        }
        {
            std::vector<uint8_t> srb(s_row.size() * 2);
            std::memcpy(srb.data(), s_row.data(), srb.size());
            r.parts["s_row"] = std::move(srb);
        }
        r.parts["u8"] = u8;
        records[name] = std::move(r);
    }

    void add_int8row(const std::string & name, int64_t R, int64_t d, const std::vector<uint8_t> & u8,
                     const std::vector<uint16_t> & scale, const std::string & role = "embedding", int layer = -1) {
        syn_record         r;
        std::ostringstream os;
        os << "\"kind\":\"int8row\",\"layer\":" << layer << ",\"role\":" << jstr(role) << ",\"shape\":[" << R << ","
           << d << "]";
        r.extra_json = os.str();
        {
            std::vector<uint8_t> sb(scale.size() * 2);
            std::memcpy(sb.data(), scale.data(), sb.size());
            r.parts["scale"] = std::move(sb);
        }
        r.parts["u8"] = u8;
        records[name] = std::move(r);
    }

    void add_packedrow(const std::string & name, int8_t code, int64_t R, int64_t d, float unit,
                       const std::vector<uint32_t> & streams, const std::vector<uint16_t> & scale,
                       const std::string & role = "table", int layer = 0) {
        const q4::fitq_code_info * ci = q4::fitq_code_spec(code);
        syn_record                 r;
        std::ostringstream         os;
        os << "\"L\":" << ci->L << ",\"V\":" << ci->V << ",\"centre\":" << f32_exact_json(ci->centre)
           << ",\"code\":" << jstr(ci->name) << ",\"effort\":\"1x\",\"kS\":" << ci->kS
           << ",\"kind\":\"packedrow\",\"layer\":" << layer << ",\"role\":" << jstr(role) << ",\"shape\":[" << R
           << "," << d << "],\"unit\":" << f32_exact_json(unit);
        r.extra_json = os.str();
        {
            std::vector<uint8_t> sb(scale.size() * 2);
            std::memcpy(sb.data(), scale.data(), sb.size());
            r.parts["scale"] = std::move(sb);
        }
        {
            std::vector<uint8_t> stb(streams.size() * 4);
            std::memcpy(stb.data(), streams.data(), stb.size());
            r.parts["streams"] = std::move(stb);
        }
        records[name] = std::move(r);
    }

    std::vector<uint8_t> build_bytes() const {
        // 1. Lay out payload parts in code-point order of tensor names, then part names.
        std::vector<uint8_t>                    payload;
        std::map<std::string, std::string>      tsha;
        std::ostringstream                      tens_json;
        tens_json << "{";
        bool first_t = true;
        for (const auto & kv : records) {
            if (!first_t) tens_json << ",";
            first_t = false;
            q4::sha256_state   sh;
            std::ostringstream pj;
            pj << "{";
            bool first_p = true;
            for (const auto & pk : kv.second.parts) {
                if (!first_p) pj << ",";
                first_p = false;
                if (!payload.empty()) {
                    const size_t aligned = (payload.size() + 63u) & ~63u;
                    payload.resize(aligned, 0u);
                }
                const uint64_t off = payload.size();
                const uint64_t nb  = pk.second.size();
                payload.insert(payload.end(), pk.second.begin(), pk.second.end());
                sh.update(pk.second.data(), pk.second.size());
                pj << jstr(pk.first) << ":[" << off << "," << nb << "]";
            }
            pj << "}";
            tsha[kv.first] = sh.finish_hex();

            // Merge extra_json and "parts":... in alphabetical order (parts sits between layer/n and role)
            // Note: FITQ 1.0 readers parse JSON keys regardless of order; we emit valid unique keys cleanly.
            tens_json << jstr(kv.first) << ":{" << kv.second.extra_json << ",\"parts\":" << pj.str() << "}";
        }
        tens_json << "}";
        const std::string R = tens_json.str();

        std::ostringstream tsha_json;
        tsha_json << "{";
        bool first_s = true;
        for (const auto & kv : tsha) {
            if (!first_s) tsha_json << ",";
            first_s = false;
            tsha_json << jstr(kv.first) << ":" << jstr(kv.second);
        }
        tsha_json << "}";
        const std::string T = tsha_json.str();

        const std::string w_in = std::string("{\"tensor_sha256\":") + T + ",\"tensors\":" + R + "}";
        const std::string wsha = q4::fitq_sha256_hex(w_in.data(), w_in.size());

        std::ostringstream meta;
        meta << "{";
        bool need_comma = false;
        auto add_raw    = [&](const std::string & k, const std::string & raw_v) {
            if (need_comma) meta << ",";
            need_comma = true;
            meta << jstr(k) << ":" << raw_v;
        };
        if (!drafter_json.empty()) add_raw("drafter", drafter_json);
        if (!meta_extra.empty()) {
            if (need_comma) meta << ",";
            meta << meta_extra;
            need_comma = true;
        }
        if (!model_meta_json.empty()) add_raw("model", model_meta_json);
        add_raw("names", "{" + names_json + "}");
        add_raw("partial", partial_json);
        const std::string z64(64, '0');
        add_raw("signature", jstr(z64));
        add_raw("snapshot", "\"1.0\"");
        if (!source_files_json.empty()) add_raw("source_files", source_files_json);
        add_raw("tensor_sha256", T);
        add_raw("weights_sha256", jstr(wsha));
        meta << "}";

        std::string hdr = std::string("{\"format\":\"FITQ\",\"meta\":") + meta.str() + ",\"tensors\":" + R +
                          ",\"version\":1}";

        // Sign header
        const std::string sig    = q4::fitq_sha256_hex(hdr.data(), hdr.size());
        const size_t      spos   = hdr.find("\"signature\":\"") + 13;
        hdr.replace(spos, 64, sig);

        const uint64_t total_hdr = ((16ull + hdr.size() + 63ull) & ~63ull) - 16ull;
        const uint64_t pad       = total_hdr - hdr.size();

        std::vector<uint8_t> out;
        out.reserve((size_t) (16ull + total_hdr + payload.size()));
        const char mg[4] = {'F', 'I', 'T', 'Q'};
        out.insert(out.end(), mg, mg + 4);
        const uint32_t ver = 1u;
        out.insert(out.end(), reinterpret_cast<const uint8_t *>(&ver), reinterpret_cast<const uint8_t *>(&ver) + 4);
        out.insert(out.end(), reinterpret_cast<const uint8_t *>(&total_hdr),
                   reinterpret_cast<const uint8_t *>(&total_hdr) + 8);
        out.insert(out.end(), hdr.begin(), hdr.end());
        out.insert(out.end(), (size_t) pad, (uint8_t) ' ');
        out.insert(out.end(), payload.begin(), payload.end());
        return out;
    }
};

inline void write_file_bytes(const std::filesystem::path & p, const std::vector<uint8_t> & b) {
    std::ofstream os(p, std::ios::binary);
    os.write(reinterpret_cast<const char *>(b.data()), (std::streamsize) b.size());
    os.close();
}

inline void write_file_str(const std::filesystem::path & p, const std::string & s) {
    std::ofstream os(p, std::ios::binary);
    os.write(s.data(), (std::streamsize) s.size());
    os.close();
}

// The shape of the tiny checkpoint. Every width is a multiple of 16 (the format's tiles).
struct tiny_fitq_opts {
    int64_t  n_vocab  = 640;   // at least 512: the draft head's prefix needs that many rows to be allowed
    int64_t  n_embd   = 64;    // the hidden size: a multiple of 64
    int64_t  n_ff     = 32;    // the width of a routed expert (and of the shared one): a multiple of 16
    int64_t  idx_dim  = 16;    // the indexer's head size: a multiple of 16
    int64_t  n_layers = 4;     // layer il is a linear-attention layer when il is even, a full-attention one when odd
    int64_t  n_expert = 8;     // routed experts a layer; expert e and e + 4 have the same byte sizes, no others
    int64_t  n_used   = 2;     // experts an input picks
    bool     mtp      = true;  // with the drafter block
    uint32_t seed     = 0xFEEDFACEu;
};

// Writes model.fitq, config.json, tokenizer.json and chat_template.jinja into `dir` (created) and returns the
// folder as q4::model::load takes it.
inline std::string make_tiny_fitq(const std::filesystem::path & dir, const tiny_fitq_opts & o = tiny_fitq_opts()) {
    namespace fs = std::filesystem;
    rng32 rng(o.seed);
    fs::create_directories(dir);

    const int64_t V = o.n_vocab, E = o.n_embd, hc = 4, hc_dim = E * hc, hc_lr = 16;
    const int64_t n_head = E / 32, n_head_kv = 1, hd = 32, nq = n_head * hd, nkv = n_head_kv * hd;
    const int64_t idx_heads = 2, idx_dim = o.idx_dim, idx_budget = 8, idx_ratio = 2;
    const int64_t S = 16, Hk = 2, Hv = 4, kd = S * Hk, vd = S * Hv, cd = 2 * kd + vd, d_conv = 4;
    const int64_t n_expert = o.n_expert, n_used = o.n_used, n_ff = o.n_ff, n_ff_sh = o.n_ff;
    const int64_t ple_ngram = 3, ple_hpg = 1, ple_heads = 2, ple_hd = E / 2, ple_conv_k = 4;  // 2 * ple_hd == E
    const int64_t n_layers = o.n_layers;

    auto make_bf16 = [&](int64_t n, float scale) {
        std::vector<uint16_t> out((size_t) n);
        for (int64_t i = 0; i < n; ++i) {
            out[(size_t) i] = q4::fp32_to_bf16(rng.next_f32(-scale, scale));
        }
        return out;
    };

    syn_fitq_builder b;

    auto add_bf16 = [&](const std::string & name, const std::vector<int64_t> & shape, float scale,
                        const std::string & role, int layer) {
        int64_t nel = 1;
        for (int64_t d : shape) {
            nel *= d;
        }
        auto buf = make_bf16(nel, scale);
        b.add_exact(name, "BF16", shape, buf.data(), buf.size() * 2, role, layer);
    };

    auto add_rand_signs = [&](const std::string & name, int64_t n, int32_t blk, int layer) {
        const size_t          nw = (size_t) ((n + 31) / 32);
        std::vector<uint32_t> bits(nw);
        for (size_t i = 0; i < nw; ++i) {
            bits[i] = rng.next();
        }
        if (n & 31) {
            bits.back() &= ((1u << (n & 31)) - 1u);
        }
        b.add_signs(name, n, blk, bits, layer);
    };

    auto rand_out_signs = [&](int64_t N, int32_t ro) {
        std::vector<uint32_t> os;
        if (ro > 1) {
            os.resize((size_t) ((N + 31) / 32));
            for (auto & v : os) {
                v = rng.next();
            }
            if (N & 31) {
                os.back() &= ((1u << (N & 31)) - 1u);
            }
        }
        return os;
    };

    auto add_rand_packed = [&](const std::string & name, int8_t code, int64_t N, int64_t K, int32_t ri, int32_t ro,
                               const std::string & sin_name, const std::string & role, int layer) {
        const q4::fitq_code_info * ci = q4::fitq_code_spec(code);
        const size_t               nw = (size_t) ((N / 16) * (K / 16) * ci->W);
        std::vector<uint32_t>      st(nw);
        for (size_t i = 0; i < nw; ++i) {
            st[i] = rng.next();
        }
        std::vector<uint16_t> sr((size_t) N);
        for (int64_t r = 0; r < N; ++r) {
            sr[(size_t) r] = q4::fp32_to_fp16(rng.next_f32(0.02f, 0.08f));
        }
        b.add_packed(name, code, N, K, 0.0625f, ri, ro, sin_name, st, sr, rand_out_signs(N, ro), role, layer);
    };

    auto add_rand_plain8 = [&](const std::string & name, int64_t N, int64_t K, int32_t ri, int32_t ro,
                               const std::string & sin_name, const std::string & role, int layer) {
        std::vector<uint8_t> u8((size_t) (N * K));
        for (auto & v : u8) {
            v = (uint8_t) (rng.next() & 0xFFu);
        }
        std::vector<uint16_t> sr((size_t) N);
        for (int64_t r = 0; r < N; ++r) {
            sr[(size_t) r] = q4::fp32_to_fp16(rng.next_f32(0.002f, 0.01f));
        }
        b.add_plain8(name, N, K, ri, ro, sin_name, u8, sr, rand_out_signs(N, ro), role, layer);
    };

    // the embedding (int8row), the head (plain8) and the final mixer
    {
        std::vector<uint8_t>  eu8((size_t) (V * E));
        std::vector<uint16_t> esc((size_t) V);
        for (auto & v : eu8) {
            v = (uint8_t) (rng.next() & 0xFFu);
        }
        for (int64_t r = 0; r < V; ++r) {
            esc[(size_t) r] = q4::fp32_to_fp16(0.01f);
        }
        b.add_int8row("model.language_model.embed_tokens.weight", V, E, eu8, esc, "embedding", -1);
    }
    add_rand_signs("HEAD.in.lm_head", E, (int32_t) E, -1);
    add_rand_plain8("lm_head.weight", V, E, (int32_t) E, 1, "HEAD.in.lm_head", "head", -1);
    add_bf16("model.language_model.hyper_connection_mixer.hc_norm.weight", {hc_dim}, 0.1f, "mixer_final", -1);
    add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", {hc_lr, hc_dim}, 0.05f,
             "mixer_final", -1);
    add_bf16("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", {hc_dim, hc_lr}, 0.05f,
             "mixer_final", -1);

    auto add_layer_tensors = [&](const std::string & hpre, const std::string & spre, int layer_num, bool is_recr,
                                 bool is_ple) {
        add_bf16(hpre + "attn_hyper_connection.hc_norm.weight", {hc_dim}, 0.1f, "norms", layer_num);
        add_bf16(hpre + "attn_hyper_connection.input_mix_weight_down.weight", {hc_lr, hc_dim}, 0.05f, "mixer", layer_num);
        add_bf16(hpre + "attn_hyper_connection.input_mix_weight_up.weight", {hc_dim, hc_lr}, 0.05f, "mixer", layer_num);
        add_bf16(hpre + "attn_hyper_connection.block_inject_weight.weight", {hc, hc_dim}, 0.05f, "mixer_inject",
                 layer_num);
        add_bf16(hpre + "mlp_hyper_connection.hc_norm.weight", {hc_dim}, 0.1f, "norms", layer_num);
        add_bf16(hpre + "mlp_hyper_connection.input_mix_weight_down.weight", {hc_lr, hc_dim}, 0.05f, "mixer", layer_num);
        add_bf16(hpre + "mlp_hyper_connection.input_mix_weight_up.weight", {hc_dim, hc_lr}, 0.05f, "mixer", layer_num);
        add_bf16(hpre + "mlp_hyper_connection.block_inject_weight.weight", {hc, hc_dim}, 0.05f, "mixer_inject",
                 layer_num);

        if (is_recr) {
            add_rand_signs(spre + "in.qkv", E, (int32_t) E, layer_num);
            add_rand_signs(spre + "in.out", vd, (int32_t) vd, layer_num);
            add_rand_packed(hpre + "linear_attn.in_proj_qkv.weight", q4::FITQ_T6, cd, E, (int32_t) E, (int32_t) S,
                            spre + "in.qkv", "linear_attn", layer_num);
            add_rand_packed(hpre + "linear_attn.in_proj_z.weight", q4::FITQ_T5, vd, E, (int32_t) E, (int32_t) S,
                            spre + "in.qkv", "linear_attn", layer_num);
            add_bf16(hpre + "linear_attn.in_proj_a.weight", {Hv, E}, 0.05f, "linear_gate", layer_num);
            add_bf16(hpre + "linear_attn.in_proj_b.weight", {Hv, E}, 0.05f, "linear_gate", layer_num);
            add_rand_plain8(hpre + "linear_attn.out_proj.weight", E, vd, (int32_t) vd, (int32_t) S, spre + "in.out",
                            "linear_attn", layer_num);
            add_bf16(hpre + "linear_attn.conv1d.weight", {cd, 1, d_conv}, 0.05f, "exact_misc", layer_num);
            add_bf16(hpre + "linear_attn.dt_bias", {Hv}, 0.1f, "exact_misc", layer_num);
            add_bf16(hpre + "linear_attn.A_log", {Hv}, 0.5f, "exact_misc", layer_num);
            std::vector<uint16_t> sn((size_t) S, q4::fp32_to_bf16(0.95f));
            b.add_exact(hpre + "linear_attn.norm.weight", "BF16", {S}, sn.data(), sn.size() * 2, "norms", layer_num);
        } else {
            add_rand_signs(spre + "in.attn", E, (int32_t) E, layer_num);
            add_rand_signs(spre + "in.o", nq, (int32_t) nq, layer_num);
            add_rand_packed(hpre + "self_attn.q_proj.weight", q4::FITQ_T6, 2 * nq, E, (int32_t) E, 16,
                            spre + "in.attn", "attn", layer_num);
            add_rand_packed(hpre + "self_attn.k_proj.weight", q4::FITQ_T4, nkv, E, (int32_t) E, 16, spre + "in.attn",
                            "attn", layer_num);
            add_rand_packed(hpre + "self_attn.v_proj.weight", q4::FITQ_T4, nkv, E, (int32_t) E, 16, spre + "in.attn",
                            "attn", layer_num);
            add_rand_plain8(hpre + "self_attn.o_proj.weight", E, nq, (int32_t) nq, 16, spre + "in.o", "attn", layer_num);
            add_bf16(hpre + "self_attn.q_norm.weight", {hd}, 0.1f, "norms", layer_num);
            add_bf16(hpre + "self_attn.k_norm.weight", {hd}, 0.1f, "norms", layer_num);
            add_rand_packed(hpre + "self_attn.indexer.index_qk_proj.weight", q4::FITQ_T4,
                            idx_heads * idx_dim + idx_dim, E, (int32_t) E, (int32_t) idx_dim, spre + "in.attn",
                            "indexer", layer_num);
            add_bf16(hpre + "self_attn.indexer.q_layernorm.weight", {idx_dim}, 0.1f, "norms", layer_num);
            add_bf16(hpre + "self_attn.indexer.k_layernorm.weight", {idx_dim}, 0.1f, "norms", layer_num);
        }

        if (is_ple) {
            add_bf16(hpre + "ple.key_proj.weight", {hc_dim, E}, 0.05f, "ple_proj", layer_num);
            add_bf16(hpre + "ple.value_proj.weight", {E, E}, 0.05f, "ple_proj", layer_num);
            add_bf16(hpre + "ple.norm_key.weight", {hc_dim}, 0.1f, "norms", layer_num);
            add_bf16(hpre + "ple.norm_query.weight", {hc_dim}, 0.1f, "norms", layer_num);
            add_bf16(hpre + "ple.norm_conv.weight", {hc_dim}, 0.1f, "norms", layer_num);
            add_bf16(hpre + "ple.conv1d.weight", {hc_dim, 1, ple_conv_k}, 0.05f, "exact_misc", layer_num);

            const int64_t mults[3] = {101, 211, 307};
            const int64_t offs[2]  = {0, 32};
            const int64_t vsz[2]   = {32, 32};
            b.add_exact(hpre + "ple.ple_embedding.layer_multipliers", "I64", {3}, mults, sizeof(mults), "table_const",
                        layer_num);
            b.add_exact(hpre + "ple.ple_embedding.ngram_heads_offsets", "I64", {2}, offs, sizeof(offs), "table_const",
                        layer_num);
            b.add_exact(hpre + "ple.ple_embedding.ngram_heads_vocab_sizes", "I64", {2}, vsz, sizeof(vsz), "table_const",
                        layer_num);
            const uint32_t sw = q4::fitq_packedrow_stride_words(q4::FITQ_T4, (int32_t) ple_hd);
            for (int sh = 0; sh < 4; ++sh) {  // four shards of 16 rows of ple_hd values
                std::vector<uint32_t> prs(16 * sw);
                for (auto & v : prs) {
                    v = rng.next();
                }
                std::vector<uint16_t> psc(16, q4::fp32_to_fp16(0.05f));
                b.add_packedrow(hpre + "ple.ple_embedding.ngram_embedding.shard_" + std::to_string(sh) + ".weight",
                                q4::FITQ_T4, 16, ple_hd, 0.0625f, prs, psc, "table", layer_num);
            }
        }

        // the router, the shared expert, and routed experts whose codes (so their byte sizes) repeat every four
        add_bf16(hpre + "mlp.gate.weight", {n_expert, E}, 0.05f, "router", layer_num);
        add_bf16(hpre + "mlp.shared_expert_gate.weight", {1, E}, 0.05f, "router", layer_num);
        add_bf16(hpre + "mlp.shared_expert.gate_proj.weight", {n_ff_sh, E}, 0.05f, "shared", layer_num);
        add_bf16(hpre + "mlp.shared_expert.up_proj.weight", {n_ff_sh, E}, 0.05f, "shared", layer_num);
        add_bf16(hpre + "mlp.shared_expert.down_proj.weight", {E, n_ff_sh}, 0.05f, "shared", layer_num);

        add_rand_signs(spre + "in.exp_gu", E, (int32_t) E, layer_num);
        const int8_t ecodes[4] = {q4::FITQ_T2, q4::FITQ_T3, q4::FITQ_T3P5, q4::FITQ_T4};
        for (int64_t e = 0; e < n_expert; ++e) {
            const std::string ep = hpre + "mlp.experts." + std::to_string(e) + ".";
            const std::string ds = spre + "in.exp_dn." + std::to_string(e);
            add_rand_signs(ds, n_ff, (int32_t) n_ff, layer_num);
            add_rand_packed(ep + "gate_up", ecodes[e & 3], 2 * n_ff, E, (int32_t) E, 16, spre + "in.exp_gu", "experts",
                            layer_num);
            add_rand_packed(ep + "down", ecodes[(e + 1) & 3], E, n_ff, (int32_t) n_ff, 16, ds, "experts", layer_num);
        }
    };

    std::string layer_types;
    for (int64_t il = 0; il < n_layers; ++il) {
        const bool recr = (il % 2) == 0;
        add_layer_tensors("model.language_model.layers." + std::to_string(il) + ".", "L" + std::to_string(il) + ".",
                          (int) il, recr, il == 0);
        layer_types += std::string(il ? "," : "") + (recr ? "\"linear_attention\"" : "\"full_attention\"");
    }

    if (o.mtp) {  // the drafter block, with its embedding and hidden projections apart
        add_layer_tensors("mtp.layers.0.", "MTP.", -1, false, false);
        add_rand_signs("MTP.in.fc_e", E, (int32_t) E, -1);
        add_rand_signs("MTP.in.fc_h", E, (int32_t) E, -1);
        add_rand_packed("mtp.fc_embedding.weight", q4::FITQ_T4, E, E, (int32_t) E, 16, "MTP.in.fc_e", "mtp", -1);
        add_rand_packed("mtp.fc_hidden.weight", q4::FITQ_T4, E, E, (int32_t) E, 16, "MTP.in.fc_h", "mtp", -1);
        add_bf16("mtp.pre_fc_norm_embedding.weight", {E}, 0.1f, "mtp", -1);
        add_bf16("mtp.pre_fc_norm_hidden.weight", {hc_dim}, 0.1f, "mtp", -1);
        add_bf16("mtp.hyper_connection_mixer.hc_norm.weight", {hc_dim}, 0.1f, "mtp", -1);
        add_bf16("mtp.hyper_connection_mixer.input_mix_weight_down.weight", {hc_lr, hc_dim}, 0.05f, "mtp", -1);
        add_bf16("mtp.hyper_connection_mixer.input_mix_weight_up.weight", {hc_dim, hc_lr}, 0.05f, "mtp", -1);
    }

    std::ostringstream cfg;
    cfg << "{\"model_type\":\"qwen4_moe\",\"text_config\":{"
        << "\"vocab_size\":" << V << ",\"max_position_embeddings\":1024,\"hidden_size\":" << E
        << ",\"num_hidden_layers\":" << n_layers << ",\"rms_norm_eps\":1e-06"
        << ",\"num_experts\":" << n_expert << ",\"num_experts_per_tok\":" << n_used
        << ",\"moe_intermediate_size\":" << n_ff << ",\"shared_expert_intermediate_size\":" << n_ff_sh
        << ",\"num_attention_heads\":" << n_head << ",\"num_key_value_heads\":" << n_head_kv
        << ",\"head_dim\":" << hd << ",\"hc_count\":" << hc << ",\"hc_lowrank\":" << hc_lr
        << ",\"linear_conv_kernel_dim\":" << d_conv << ",\"linear_key_head_dim\":" << S
        << ",\"linear_value_head_dim\":" << S << ",\"linear_num_key_heads\":" << Hk
        << ",\"linear_num_value_heads\":" << Hv << ",\"indexer_n_heads\":" << idx_heads
        << ",\"indexer_head_dim\":" << idx_dim << ",\"indexer_budget\":" << idx_budget
        << ",\"indexer_compress_ratio\":" << idx_ratio
        << ",\"partial_rotary_factor\":0.5,\"rope_parameters\":{\"mrope_section\":[4,2,2],\"rope_theta\":10000}"
        << ",\"layer_types\":[" << layer_types << "]"
        << ",\"ngram_size\":" << ple_ngram << ",\"heads_per_ngram\":" << ple_hpg
        << ",\"ple_conv_kernel_size\":" << ple_conv_k << ",\"ple_embed_dim\":" << (ple_heads * ple_hd)
        << ",\"ple_layer_ids\":[1],\"eos_token_id\":" << (V - 1) << ",\"bos_token_id\":" << (V - 1) << "}}";
    const std::string cfg_s = cfg.str();
    write_file_str(dir / "config.json", cfg_s);

    std::ostringstream tok;
    tok << "{\"model\":{\"vocab\":{";
    for (int64_t i = 0; i < V; ++i) {
        tok << (i ? "," : "") << "\"t" << i << "\":" << i;
    }
    tok << "}},\"added_tokens\":[{\"id\":" << (V - 1) << ",\"content\":\"<|im_end|>\",\"special\":true}]}";
    const std::string tok_s  = tok.str();
    const std::string tmpl_s = "{{ messages[0].content }}";
    write_file_str(dir / "tokenizer.json", tok_s);
    write_file_str(dir / "chat_template.jinja", tmpl_s);

    b.model_meta_json = "{\"config\":" + cfg_s + ",\"config_sha256\":\"" +
                        q4::fitq_sha256_hex(cfg_s.data(), cfg_s.size()) + "\",\"model_type\":\"qwen4_moe\"}";
    b.source_files_json = "{\"chat_template.jinja\":{\"bytes\":" + std::to_string(tmpl_s.size()) + ",\"sha256\":\"" +
                          q4::fitq_sha256_hex(tmpl_s.data(), tmpl_s.size()) + "\"}," +
                          "\"config.json\":{\"bytes\":" + std::to_string(cfg_s.size()) + ",\"sha256\":\"" +
                          q4::fitq_sha256_hex(cfg_s.data(), cfg_s.size()) + "\"}," +
                          "\"tokenizer.json\":{\"bytes\":" + std::to_string(tok_s.size()) + ",\"sha256\":\"" +
                          q4::fitq_sha256_hex(tok_s.data(), tok_s.size()) + "\"}}";
    write_file_bytes(dir / "model.fitq", b.build_bytes());
    return dir.string();
}

}  // namespace q4t
