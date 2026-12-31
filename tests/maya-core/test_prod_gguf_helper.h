// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Compact production-valid GGUF builders for live unit tests
// across all five plug-in production modules (ik2, glm53, nemochonk, ds4, hy4).

#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace maya_test_prod {

struct ProdModelDims {
    std::string id;
    std::string arch;
    uint32_t    n_layer = 0;
    uint32_t    n_embd  = 0;
    uint32_t    n_vocab = 0;
};

struct MiniKv {
    uint64_t count = 0;
    std::vector<uint8_t> buf;

    void put_u32(uint32_t v) {
        const size_t n = buf.size();
        buf.resize(n + 4);
        std::memcpy(buf.data() + n, &v, 4);
    }
    void put_u64(uint64_t v) {
        const size_t n = buf.size();
        buf.resize(n + 8);
        std::memcpy(buf.data() + n, &v, 8);
    }
    void put_str(const std::string &s) {
        put_u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void str(const std::string &k, const std::string &v) {
        put_str(k);
        put_u32(8u);
        put_str(v);
        ++count;
    }
    void u32(const std::string &k, uint32_t v) {
        put_str(k);
        put_u32(4u);
        put_u32(v);
        ++count;
    }
    void f32(const std::string &k, float v) {
        put_str(k);
        put_u32(6u);
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        put_u32(bits);
        ++count;
    }
    void u32_arr(const std::string &k, const std::vector<uint32_t> &v) {
        put_str(k);
        put_u32(9u);
        put_u32(4u);
        put_u64(v.size());
        for (uint32_t x : v) put_u32(x);
        ++count;
    }
    void i32_arr(const std::string &k, const std::vector<int32_t> &v) {
        put_str(k);
        put_u32(9u);
        put_u32(5u);
        put_u64(v.size());
        for (int32_t x : v) {
            uint32_t bits = 0;
            std::memcpy(&bits, &x, 4);
            put_u32(bits);
        }
        ++count;
    }
    void str_arr(const std::string &k, const std::vector<std::string> &v) {
        put_str(k);
        put_u32(9u);
        put_u32(8u);
        put_u64(v.size());
        for (const auto &s : v) put_str(s);
        ++count;
    }
};

struct MiniTensor {
    std::string          name;
    uint32_t             ggml_type = 0;
    std::vector<int64_t> ne;
    std::vector<uint8_t> data;
};

inline uint32_t det_hash(const std::string &s, uint64_t idx) {
    uint64_t h = 14695981039346656037ull ^ (idx * 1099511628211ull);
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return static_cast<uint32_t>(h ^ (h >> 32));
}

inline MiniTensor make_f32_tensor(const std::string &name, std::vector<int64_t> ne) {
    MiniTensor t;
    t.name      = name;
    t.ggml_type = 0u;  // F32
    t.ne        = std::move(ne);
    uint64_t nel = 1;
    for (int64_t d : t.ne) nel *= static_cast<uint64_t>(d);
    const bool is_norm = (name.find("norm") != std::string::npos);
    t.data.resize(static_cast<size_t>(nel) * 4u);
    for (uint64_t i = 0; i < nel; ++i) {
        const uint32_t r = det_hash(name, i);
        const float v = is_norm ? (0.9f + static_cast<float>(r % 200u) * 0.001f)
                                : (static_cast<float>(static_cast<int32_t>(r % 2001u) - 1000) * 0.00025f);
        std::memcpy(t.data.data() + static_cast<size_t>(i) * 4u, &v, 4u);
    }
    return t;
}

inline MiniTensor make_bf16_tensor(const std::string &name, std::vector<int64_t> ne) {
    MiniTensor t;
    t.name      = name;
    t.ggml_type = 30u;  // BF16
    t.ne        = std::move(ne);
    uint64_t nel = 1;
    for (int64_t d : t.ne) nel *= static_cast<uint64_t>(d);
    t.data.resize(static_cast<size_t>(nel) * 2u);
    for (uint64_t i = 0; i < nel; ++i) {
        const uint32_t r = det_hash(name, i);
        const float v = static_cast<float>(static_cast<int32_t>(r % 2001u) - 1000) * 0.00025f;
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4u);
        const uint16_t bf = static_cast<uint16_t>(bits >> 16);
        std::memcpy(t.data.data() + static_cast<size_t>(i) * 2u, &bf, 2u);
    }
    return t;
}

inline void write_gguf_file(const std::string &path, const MiniKv &kv, const std::vector<MiniTensor> &tensors) {
    std::vector<uint8_t> out;
    auto put_u32 = [&](uint32_t v) {
        const size_t n = out.size();
        out.resize(n + 4);
        std::memcpy(out.data() + n, &v, 4);
    };
    auto put_u64 = [&](uint64_t v) {
        const size_t n = out.size();
        out.resize(n + 8);
        std::memcpy(out.data() + n, &v, 8);
    };
    auto put_str = [&](const std::string &s) {
        put_u64(s.size());
        out.insert(out.end(), s.begin(), s.end());
    };
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    put_u32(3u);
    put_u64(tensors.size());
    put_u64(kv.count);
    out.insert(out.end(), kv.buf.begin(), kv.buf.end());

    uint64_t rel_off = 0;
    std::vector<uint64_t> offs(tensors.size(), 0);
    for (size_t i = 0; i < tensors.size(); ++i) {
        rel_off = (rel_off + 31ull) & ~31ull;
        offs[i] = rel_off;
        rel_off += tensors[i].data.size();
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        put_str(tensors[i].name);
        put_u32(static_cast<uint32_t>(tensors[i].ne.size()));
        for (int64_t d : tensors[i].ne) put_u64(static_cast<uint64_t>(d));
        put_u32(tensors[i].ggml_type);
        put_u64(offs[i]);
    }
    while ((out.size() & 31u) != 0u) out.push_back(0u);
    const size_t data_base = out.size();
    out.resize(data_base + static_cast<size_t>(rel_off), 0u);
    for (size_t i = 0; i < tensors.size(); ++i) {
        std::memcpy(out.data() + data_base + static_cast<size_t>(offs[i]),
                    tensors[i].data.data(), tensors[i].data.size());
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("test_prod_gguf_helper: cannot open " + path);
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
    if (!f) throw std::runtime_error("test_prod_gguf_helper: cannot write " + path);
}

inline void add_dummy_tokenizer(MiniKv &kv, uint32_t V) {
    kv.str("tokenizer.ggml.model", "gpt2");
    kv.str("tokenizer.ggml.pre", "qwen4");
    kv.str("tokenizer.chat_template", "{{ prompt }}");
    std::vector<std::string> toks(V);
    std::vector<int32_t> ttypes(V, 1);
    for (uint32_t i = 0; i < V; ++i) {
        toks[i] = (i == 0u) ? "<|endoftext|>" : ("tok" + std::to_string(i));
        if (i == 0u) ttypes[i] = 3;
    }
    kv.str_arr("tokenizer.ggml.tokens", toks);
    kv.i32_arr("tokenizer.ggml.token_type", ttypes);
    kv.u32("tokenizer.ggml.eos_token_id", 0u);
    kv.u32("tokenizer.ggml.bos_token_id", 1u);
}

// Writes a compact, 100% production-valid GGUF accepted by the real production module and
// executable on both cpu_model and gpu_model for any of {"ik2", "glm53", "nemochonk", "ds4", "hy4"}.
// Optional `min_layers` lets tests request >= 3 layers on compact families (nemochonk/ds4/hy4);
// optional `scale_tensor`/`scale_factor` scales one named tensor's weights for causal layer probes.
inline ProdModelDims write_compact_prod_model_gguf(const std::string &path,
                                                   const std::string &model_id,
                                                   uint32_t vocab_size = 64u,
                                                   bool with_tokenizer = true,
                                                   bool tp_divisible = false,
                                                   const std::string &hy4_arch = "hy_v4_flash",
                                                   uint32_t min_layers = 0u,
                                                   const std::string &scale_tensor = "",
                                                   float scale_factor = 1.0f) {
    MiniKv kv;
    std::vector<MiniTensor> ts;
    ProdModelDims dims;
    dims.id      = model_id;
    dims.n_vocab = vocab_size;
    if (with_tokenizer) add_dummy_tokenizer(kv, vocab_size);

    if (model_id == "ik2") {
        const uint32_t E = 2304u;
        const uint32_t H = tp_divisible ? 8u : 4u;
        const uint32_t KVH = tp_divisible ? 8u : 2u;
        const uint32_t HD = 8u;
        const uint32_t NE = 128u;
        const uint32_t FF = tp_divisible ? 8u : 1u;
        const uint32_t REL = 4u, EXT = 4u;
        dims.arch    = "inkling2";
        dims.n_layer = 48u;
        dims.n_embd  = E;
        kv.str("general.architecture", "inkling2");
        kv.str("general.name", "compact-prod-ik2");
        kv.u32("inkling2.block_count", 48u);
        kv.u32("inkling2.context_length", 512u);
        kv.u32("inkling2.embedding_length", E);
        kv.u32("inkling2.attention.head_count", H);
        kv.u32("inkling2.attention.head_count_kv", KVH);
        kv.u32("inkling2.attention.key_length", HD);
        kv.u32("inkling2.expert_count", NE);
        kv.u32("inkling2.expert_used_count", 1u);
        kv.u32("inkling2.feed_forward_length", FF);
        kv.u32("inkling2.vocab_size", vocab_size);
        kv.u32("inkling2.attention.relative_length", REL);
        kv.u32("inkling2.attention.relative_extent", EXT);
        kv.u32("inkling2.num_loops", 3u);
        kv.u32("inkling2.loop.core_start", 6u);
        kv.u32("inkling2.loop.core_end", 18u);
        ts.push_back(make_bf16_tensor("token_embd.weight", {E, vocab_size}));
        ts.push_back(make_f32_tensor("output_norm.weight", {E}));
        for (uint32_t l = 0; l < 24u; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
            ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
            ts.push_back(make_bf16_tensor(p + "attn_q.weight", {E, H * HD}));
            ts.push_back(make_bf16_tensor(p + "attn_k.weight", {E, KVH * HD}));
            ts.push_back(make_bf16_tensor(p + "attn_v.weight", {E, KVH * HD}));
            ts.push_back(make_bf16_tensor(p + "attn_output.weight", {H * HD, E}));
            ts.push_back(make_bf16_tensor(p + "attn_gate.weight", {E, H * HD}));
            ts.push_back(make_bf16_tensor(p + "attn_rel.weight", {E, H * REL}));
            ts.push_back(make_f32_tensor(p + "attn_rel_bias.weight", {REL, EXT}));
            ts.push_back(make_f32_tensor(p + "attn_sink_proj.weight", {E, H}));
            ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {E, NE}));
            ts.push_back(make_f32_tensor(p + "exp_probs_b.bias", {NE}));
            ts.push_back(make_bf16_tensor(p + "ffn_gate_exps.weight", {E, FF, NE}));
            ts.push_back(make_bf16_tensor(p + "ffn_up_exps.weight", {E, FF, NE}));
            ts.push_back(make_bf16_tensor(p + "ffn_down_exps.weight", {FF, E, NE}));
        }
    } else if (model_id == "glm53") {
        const uint32_t E = 4096u;
        const uint32_t H = tp_divisible ? 8u : 4u;
        const uint32_t NE = 288u;
        const uint32_t FF = tp_divisible ? 8u : 1u;
        const uint32_t FFD = tp_divisible ? 8u : 2u;
        const uint32_t SFF = tp_divisible ? 8u : 2u;
        const uint32_t KDA_D = 8u, DI = H * KDA_D, CK = 4u, QR = 8u, KVR = 8u, MK = 8u, MV = 8u;
        const uint32_t IH = 2u, ID = 8u;
        dims.arch    = "glm5-next";
        dims.n_layer = 45u;
        dims.n_embd  = E;
        kv.str("general.architecture", "glm5-next");
        kv.str("general.name", "compact-prod-glm53");
        kv.u32("glm5-next.block_count", 45u);
        kv.u32("glm5-next.context_length", 512u);
        kv.u32("glm5-next.embedding_length", E);
        kv.u32("glm5-next.attention.head_count", H);
        kv.u32("glm5-next.expert_count", NE);
        kv.u32("glm5-next.expert_used_count", 1u);
        kv.u32("glm5-next.feed_forward_length", FFD);
        kv.u32("glm5-next.expert_feed_forward_length", FF);
        kv.u32("glm5-next.expert_shared_feed_forward_length", SFF);
        kv.u32("glm5-next.leading_dense_block_count", 44u);
        kv.u32("glm5-next.vocab_size", vocab_size);
        kv.u32("glm5-next.kda.head_dim", KDA_D);
        kv.u32("glm5-next.ssm.conv_kernel", CK);
        kv.u32("glm5-next.attention.q_lora_rank", QR);
        kv.u32("glm5-next.attention.kv_lora_rank", KVR);
        kv.u32("glm5-next.attention.key_length_mla", MK);
        kv.u32("glm5-next.attention.value_length_mla", MV);
        kv.u32("glm5-next.attention.indexer.head_count", IH);
        kv.u32("glm5-next.attention.indexer.key_length", ID);
        kv.u32("glm5-next.hyper_connection.count", 1u);
        std::vector<uint32_t> kv_h(45u, 0u);
        for (size_t i = 3u; i < kv_h.size(); i += 4u) kv_h[i] = 1u;
        kv.u32_arr("glm5-next.attention.head_count_kv", kv_h);
        ts.push_back(make_bf16_tensor("token_embd.weight", {E, vocab_size}));
        ts.push_back(make_f32_tensor("output_norm.weight", {E}));
        for (uint32_t l = 0; l < 45u; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
            ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
            if (kv_h[l] == 0u) {
                ts.push_back(make_bf16_tensor(p + "attn_q.weight", {E, DI}));
                ts.push_back(make_bf16_tensor(p + "attn_k.weight", {E, DI}));
                ts.push_back(make_bf16_tensor(p + "attn_v.weight", {E, DI}));
                ts.push_back(make_bf16_tensor(p + "attn_output.weight", {DI, E}));
                ts.push_back(make_f32_tensor(p + "ssm_conv1d_q.weight", {CK, DI}));
                ts.push_back(make_f32_tensor(p + "ssm_conv1d_k.weight", {CK, DI}));
                ts.push_back(make_f32_tensor(p + "ssm_conv1d_v.weight", {CK, DI}));
                ts.push_back(make_bf16_tensor(p + "ssm_f_a.weight", {E, KDA_D}));
                ts.push_back(make_f32_tensor(p + "ssm_f_b.weight", {KDA_D, DI}));
                ts.push_back(make_f32_tensor(p + "ssm_beta.weight", {E, H}));
                ts.push_back(make_f32_tensor(p + "ssm_a", {H}));
                ts.push_back(make_f32_tensor(p + "ssm_dt.bias", {DI}));
                ts.push_back(make_bf16_tensor(p + "ssm_g_a.weight", {E, KDA_D}));
                ts.push_back(make_f32_tensor(p + "ssm_g_b.weight", {KDA_D, DI}));
                ts.push_back(make_f32_tensor(p + "ssm_norm.weight", {KDA_D}));
            } else {
                ts.push_back(make_bf16_tensor(p + "attn_q_a.weight", {E, QR}));
                ts.push_back(make_f32_tensor(p + "attn_q_a_norm.weight", {QR}));
                ts.push_back(make_f32_tensor(p + "attn_q_b.weight", {QR, H * MK}));
                ts.push_back(make_bf16_tensor(p + "attn_kv_a_mqa.weight", {E, KVR}));
                ts.push_back(make_f32_tensor(p + "attn_kv_a_norm.weight", {KVR}));
                ts.push_back(make_f32_tensor(p + "attn_k_b.weight", {MK, KVR, H}));
                ts.push_back(make_f32_tensor(p + "attn_v_b.weight", {KVR, MV, H}));
                ts.push_back(make_bf16_tensor(p + "attn_output.weight", {H * MV, E}));
                ts.push_back(make_f32_tensor(p + "indexer.k_norm.weight", {ID}));
                ts.push_back(make_f32_tensor(p + "indexer.proj.weight", {E, IH}));
                ts.push_back(make_bf16_tensor(p + "indexer.attn_k.weight", {E, ID}));
                ts.push_back(make_f32_tensor(p + "indexer.attn_q_b.weight", {QR, IH * ID}));
            }
            if (l < 44u) {
                ts.push_back(make_bf16_tensor(p + "ffn_gate.weight", {E, FFD}));
                ts.push_back(make_bf16_tensor(p + "ffn_up.weight", {E, FFD}));
                ts.push_back(make_bf16_tensor(p + "ffn_down.weight", {FFD, E}));
            } else {
                ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {E, NE}));
                ts.push_back(make_bf16_tensor(p + "ffn_gate_exps.weight", {E, FF, NE}));
                ts.push_back(make_bf16_tensor(p + "ffn_up_exps.weight", {E, FF, NE}));
                ts.push_back(make_bf16_tensor(p + "ffn_down_exps.weight", {FF, E, NE}));
                ts.push_back(make_bf16_tensor(p + "ffn_gate_shexp.weight", {E, SFF}));
                ts.push_back(make_bf16_tensor(p + "ffn_up_shexp.weight", {E, SFF}));
                ts.push_back(make_bf16_tensor(p + "ffn_down_shexp.weight", {SFF, E}));
            }
        }
    } else if (model_id == "nemochonk") {
        const uint32_t E = 64u;
        const uint32_t H = tp_divisible ? 8u : 4u;
        const uint32_t KVH = tp_divisible ? 8u : 1u;
        const uint32_t HD = tp_divisible ? 8u : 16u;
        const uint32_t NE = tp_divisible ? 8u : 4u;
        const uint32_t EFF = 32u, EL = 32u;
        const uint32_t n_pairs = (min_layers > 2u) ? ((min_layers + 1u) / 2u) : 1u;
        const uint32_t L = n_pairs * 2u;
        std::string pat;
        for (uint32_t p = 0; p < n_pairs; ++p) pat += "*E";
        dims.arch    = "nemochonk";
        dims.n_layer = L;
        dims.n_embd  = E;
        kv.str("general.architecture", "nemochonk");
        kv.str("general.name", "compact-prod-nemochonk");
        kv.u32("nemochonk.block_count", L);
        kv.u32("nemochonk.context_length", 512u);
        kv.u32("nemochonk.embedding_length", E);
        kv.u32("nemochonk.attention.head_count", H);
        kv.u32("nemochonk.attention.head_count_kv", KVH);
        kv.u32("nemochonk.attention.key_length", HD);
        kv.u32("nemochonk.expert_count", NE);
        kv.u32("nemochonk.expert_used_count", 2u);
        kv.u32("nemochonk.expert_feed_forward_length", EFF);
        kv.u32("nemochonk.moe.expert_latent_dim", EL);
        kv.u32("nemochonk.params.moe.expert_latent_dim", EL);
        kv.u32("nemochonk.expert_shared_count", 1u);
        kv.u32("nemochonk.wide_residual.num_residuals", 1u);
        kv.u32("nemochonk.params.residual.wide_residual.num_residuals", 1u);
        kv.u32("nemochonk.vocab_size", vocab_size);
        kv.str("nemochonk.hybrid_layer_pattern", pat);
        ts = {
            make_f32_tensor("tok_embeddings.weight", {E, vocab_size}),
            make_f32_tensor("norm.weight", {E}),
            make_f32_tensor("output.weight", {E, vocab_size}),
        };
        for (uint32_t p = 0; p < n_pairs; ++p) {
            const std::string lp = "layers." + std::to_string(p * 2u) + ".";
            ts.push_back(make_f32_tensor(lp + "attention_norm.weight", {E}));
            ts.push_back(make_f32_tensor(lp + "attention.wq.weight", {E, H * HD}));
            ts.push_back(make_f32_tensor(lp + "attention.wk.weight", {E, KVH * HD}));
            ts.push_back(make_f32_tensor(lp + "attention.wv.weight", {E, KVH * HD}));
            ts.push_back(make_f32_tensor(lp + "attention.wo.weight", {H * HD, E}));
            ts.push_back(make_f32_tensor(lp + "ffn_norm.weight", {E}));
            ts.push_back(make_f32_tensor(lp + "gate.weight", {E, NE}));
            ts.push_back(make_f32_tensor(lp + "routed_expert_down_proj.weight", {E, EL}));
            ts.push_back(make_f32_tensor(lp + "routed_expert_norm.weight", {EL}));
            ts.push_back(make_f32_tensor(lp + "routed_expert_up_proj.weight", {EL, E}));
            ts.push_back(make_f32_tensor(lp + "experts.w1.weight", {EL, EFF, NE}));
            ts.push_back(make_f32_tensor(lp + "experts.w2.weight", {EFF, EL, NE}));
            ts.push_back(make_f32_tensor(lp + "shared_experts.w1.weight", {E, EFF}));
            ts.push_back(make_f32_tensor(lp + "shared_experts.w2.weight", {EFF, E}));
        }
    } else if (model_id == "ds4") {
        const uint32_t E = 64u;
        const uint32_t H = tp_divisible ? 8u : 4u;
        const uint32_t NE = tp_divisible ? 8u : 4u;
        const uint32_t FF = 32u, QR = 32u, KVR = 32u, ROT = 8u;
        const uint32_t L = (min_layers > 2u) ? min_layers : 2u;
        dims.arch    = "deepseek41";
        dims.n_layer = L;
        dims.n_embd  = E;
        kv.str("general.architecture", "deepseek41");
        kv.str("general.name", "compact-prod-ds4");
        kv.u32("deepseek41.block_count", L);
        kv.u32("deepseek41.context_length", 512u);
        kv.u32("deepseek41.embedding_length", E);
        kv.u32("deepseek41.attention.head_count", H);
        kv.u32("deepseek41.attention.head_count_kv", 1u);
        kv.u32("deepseek41.attention.key_length", KVR);
        kv.u32("deepseek41.attention.q_lora_rank", QR);
        kv.u32("deepseek41.attention.qk_head_dim", KVR);
        kv.u32("deepseek41.rope.dimension_count", ROT);
        kv.u32("deepseek41.expert_count", NE);
        kv.u32("deepseek41.expert_used_count", 2u);
        kv.u32("deepseek41.expert_feed_forward_length", FF);
        kv.u32("deepseek41.hyper_connection.count", 2u);
        kv.u32("deepseek41.vocab_size", vocab_size);
        kv.u32_arr("deepseek41.attention.kv_source_layers", {0u});
        kv.u32_arr("deepseek41.attention.compress_ratios", std::vector<uint32_t>(L, 1u));
        ts.push_back(make_f32_tensor("token_embd.weight", {E, vocab_size}));
        ts.push_back(make_f32_tensor("output_norm.weight", {E}));
        ts.push_back(make_f32_tensor("output.weight", {E, vocab_size}));
        for (uint32_t l = 0; l < L; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            if (l == 0u) {
                ts.push_back(make_f32_tensor(p + "attn_compressor_kv.weight", {E, KVR}));
                ts.push_back(make_f32_tensor(p + "attn_compressor_norm.weight", {KVR}));
            }
            ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
            ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
            ts.push_back(make_f32_tensor(p + "hc_attn_fn.weight", {2 * E, 8}));
            ts.push_back(make_f32_tensor(p + "hc_attn_base.weight", {8}));
            ts.push_back(make_f32_tensor(p + "hc_attn_scale.weight", {3}));
            ts.push_back(make_f32_tensor(p + "hc_ffn_fn.weight", {2 * E, 8}));
            ts.push_back(make_f32_tensor(p + "hc_ffn_base.weight", {8}));
            ts.push_back(make_f32_tensor(p + "hc_ffn_scale.weight", {3}));
            ts.push_back(make_f32_tensor(p + "attn_q_a.weight", {E, QR}));
            ts.push_back(make_f32_tensor(p + "attn_q_a_norm.weight", {QR}));
            ts.push_back(make_f32_tensor(p + "attn_q_b.weight", {QR, H * KVR}));
            ts.push_back(make_f32_tensor(p + "attn_kv_a_mqa.weight", {E, KVR}));
            ts.push_back(make_f32_tensor(p + "attn_kv_a_norm.weight", {KVR}));
            ts.push_back(make_f32_tensor(p + "attn_output.weight", {H * KVR, E}));
            ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {E, NE}));
            ts.push_back(make_f32_tensor(p + "exp_probs_b.bias", {NE}));
            ts.push_back(make_f32_tensor(p + "ffn_gate_exps.weight", {E, FF, NE}));
            ts.push_back(make_f32_tensor(p + "ffn_up_exps.weight", {E, FF, NE}));
            ts.push_back(make_f32_tensor(p + "ffn_down_exps.weight", {FF, E, NE}));
            ts.push_back(make_f32_tensor(p + "ffn_gate_shexp.weight", {E, FF}));
            ts.push_back(make_f32_tensor(p + "ffn_up_shexp.weight", {E, FF}));
            ts.push_back(make_f32_tensor(p + "ffn_down_shexp.weight", {FF, E}));
        }
    } else if (model_id == "hy4") {
        const uint32_t E = 64u;
        const uint32_t H = tp_divisible ? 8u : 2u;
        const uint32_t NE = tp_divisible ? 8u : 4u;
        const uint32_t FF = 32u, QR = 16u, KL = 16u, KM = 16u, VM = 16u, ROT = 8u;
        const uint32_t L = (min_layers > 2u) ? min_layers : 2u;
        dims.arch    = hy4_arch;
        dims.n_layer = L;
        dims.n_embd  = E;
        const std::string hp = hy4_arch + ".";
        kv.str("general.architecture", hy4_arch);
        kv.str("general.name", "compact-prod-hy4");
        kv.u32(hp + "block_count", L);
        kv.u32(hp + "context_length", 512u);
        kv.u32(hp + "embedding_length", E);
        kv.u32(hp + "feed_forward_length", FF);
        kv.u32(hp + "expert_count", NE);
        kv.u32(hp + "expert_used_count", 2u);
        kv.u32(hp + "expert_feed_forward_length", FF);
        kv.u32(hp + "expert_latent_length", E);
        kv.u32(hp + "leading_dense_block_count", L);
        kv.u32(hp + "attention.head_count", H);
        kv.u32(hp + "attention.head_count_kv", 1u);
        kv.u32(hp + "attention.q_lora_rank", QR);
        kv.u32(hp + "attention.kv_lora_rank", KL);
        kv.u32(hp + "attention.key_length_mla", KM);
        kv.u32(hp + "attention.value_length_mla", VM);
        kv.u32(hp + "rope.dimension_count", ROT);
        kv.u32(hp + "hyper_connection.count", 1u);
        kv.u32(hp + "vocab_size", vocab_size);
        ts.push_back(make_f32_tensor("token_embd.weight", {E, vocab_size}));
        ts.push_back(make_f32_tensor("output.weight", {E, vocab_size}));
        ts.push_back(make_f32_tensor("output_norm.weight", {E}));
        ts.push_back(make_f32_tensor("output_hc_fn.weight", {E, 1}));
        ts.push_back(make_f32_tensor("output_hc_base.weight", {1}));
        ts.push_back(make_f32_tensor("output_hc_scale.weight", {1}));
        for (uint32_t l = 0; l < L; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            ts.push_back(make_f32_tensor(p + "hc_attn_fn.weight", {E, 2}));
            ts.push_back(make_f32_tensor(p + "hc_attn_base.weight", {2}));
            ts.push_back(make_f32_tensor(p + "hc_attn_scale.weight", {2}));
            ts.push_back(make_f32_tensor(p + "hc_ffn_fn.weight", {E, 2}));
            ts.push_back(make_f32_tensor(p + "hc_ffn_base.weight", {2}));
            ts.push_back(make_f32_tensor(p + "hc_ffn_scale.weight", {2}));
            ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
            ts.push_back(make_f32_tensor(p + "post_attention_norm.weight", {E}));
            ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
            ts.push_back(make_f32_tensor(p + "post_ffw_norm.weight", {E}));
            ts.push_back(make_f32_tensor(p + "attn_q_a.weight", {E, QR}));
            ts.push_back(make_f32_tensor(p + "attn_q_a_norm.weight", {QR}));
            ts.push_back(make_f32_tensor(p + "attn_q_b.weight", {QR, H * KM}));
            ts.push_back(make_f32_tensor(p + "attn_kv_a_mqa.weight", {E, KL + ROT}));
            ts.push_back(make_f32_tensor(p + "attn_kv_a_norm.weight", {KL}));
            ts.push_back(make_f32_tensor(p + "attn_k_b.weight", {KM - ROT, KL, H}));
            ts.push_back(make_f32_tensor(p + "attn_v_b.weight", {KL, VM, H}));
            ts.push_back(make_f32_tensor(p + "attn_gate.weight", {E, H * VM}));
            ts.push_back(make_f32_tensor(p + "attn_output.weight", {H * VM, E}));
            ts.push_back(make_f32_tensor(p + "ffn_gate.weight", {E, FF}));
            ts.push_back(make_f32_tensor(p + "ffn_up.weight", {E, FF}));
            ts.push_back(make_f32_tensor(p + "ffn_down.weight", {FF, E}));
        }
    } else {
        throw std::runtime_error("test_prod_gguf_helper: unknown model_id " + model_id);
    }

    if (!scale_tensor.empty() && scale_factor != 1.0f) {
        bool found = false;
        for (auto &t : ts) {
            if (t.name != scale_tensor) continue;
            found = true;
            if (t.ggml_type == 0u) {
                for (size_t off = 0; off + 4u <= t.data.size(); off += 4u) {
                    float v = 0.0f;
                    std::memcpy(&v, t.data.data() + off, 4u);
                    v *= scale_factor;
                    std::memcpy(t.data.data() + off, &v, 4u);
                }
            } else if (t.ggml_type == 30u) {
                for (size_t off = 0; off + 2u <= t.data.size(); off += 2u) {
                    uint16_t bf = 0;
                    std::memcpy(&bf, t.data.data() + off, 2u);
                    uint32_t bits = static_cast<uint32_t>(bf) << 16;
                    float v = 0.0f;
                    std::memcpy(&v, &bits, 4u);
                    v *= scale_factor;
                    std::memcpy(&bits, &v, 4u);
                    bf = static_cast<uint16_t>(bits >> 16);
                    std::memcpy(t.data.data() + off, &bf, 2u);
                }
            }
        }
        if (!found) {
            throw std::runtime_error("test_prod_gguf_helper: scale_tensor not found: " + scale_tensor);
        }
    }

    write_gguf_file(path, kv, ts);
    return dims;
}

}  // namespace maya_test_prod
