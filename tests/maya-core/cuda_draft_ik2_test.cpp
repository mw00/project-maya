// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
//
// Live Ampere/Blackwell CUDA runtime gate for Inkling 2 (ik2) DSpark speculative
// decoding (Task #17a): proves bit-exact draft-on == draft-off greedy parity in
// both fixed (forward_dspark_step) and adaptive (forward_dspark_auto) modes,
// with CUDA graph capture ON and OFF, reporting acceptance rate and tok/s gain.
//
// Usage:
//   q4_test_draft_ik2 [--real-ik2 <model.gguf> --real-dspark <dspark.gguf>] [--tokens N]

#include "include/maya/core_blocks.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/gpu_model.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

using clock_t = std::chrono::steady_clock;

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_draft_ik2 FAIL: " + msg);
}

uint64_t fnv1a(const std::string &s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

double unit_of(uint64_t seed, size_t i) {
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x1234567ull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
}

struct TensorDef {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = q4::T_F32;
    std::vector<uint8_t> raw;
};

struct KvWriter {
    std::vector<uint8_t> buf;
    uint64_t count = 0;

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
    void put_f32(float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        put_u32(u);
    }
    void put_str(const std::string &s) {
        put_u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8); put_str(v); ++count; }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4); put_u32(v); ++count; }
    void f32(const std::string &k, float v) { put_str(k); put_u32(6); put_f32(v); ++count; }
    void u32_array(const std::string &k, const std::vector<uint32_t> &v) {
        put_str(k); put_u32(9); put_u32(4); put_u64(v.size());
        for (uint32_t x : v) put_u32(x);
        ++count;
    }
    void bool_array(const std::string &k, const std::vector<uint8_t> &v) {
        put_str(k); put_u32(9); put_u32(7); put_u64(v.size());
        for (uint8_t x : v) buf.push_back(x ? 1 : 0);
        ++count;
    }
};

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

TensorDef make_tensor(const std::string &name, const std::vector<uint64_t> &dims, uint32_t type) {
    TensorDef td;
    td.name = name;
    td.dims = dims;
    td.type = type;
    uint64_t total = 1;
    for (uint64_t d : dims) total *= d;
    const uint64_t seed = fnv1a(name);
    const bool is_norm = name.find("norm") != std::string::npos || name.find(".scale") != std::string::npos;
    std::vector<float> vals(static_cast<size_t>(total));
    for (size_t i = 0; i < vals.size(); ++i) {
        vals[i] = is_norm ? static_cast<float>(0.9 + 0.1 * unit_of(seed, i))
                          : static_cast<float>(0.08 * unit_of(seed, i));
    }
    const int64_t ne0 = static_cast<int64_t>(dims[0]);
    const uint64_t rows = total / static_cast<uint64_t>(ne0);
    const size_t rb = static_cast<size_t>(q4::row_bytes(type, ne0));
    td.raw.resize(static_cast<size_t>(rows) * rb, 0);
    if (type == q4::T_F32) {
        std::memcpy(td.raw.data(), vals.data(), td.raw.size());
    } else if (type == q4::T_BF16) {
        for (size_t i = 0; i < vals.size(); ++i) {
            const uint16_t b = f32_to_bf16(vals[i]);
            std::memcpy(td.raw.data() + i * 2, &b, 2);
        }
    } else if (type == q4::T_Q8_0) {
        for (uint64_t r = 0; r < rows; ++r) {
            q4::quantize_row(type, vals.data() + static_cast<size_t>(r) * static_cast<size_t>(ne0),
                             td.raw.data() + static_cast<size_t>(r) * rb, ne0);
        }
    } else if (type == q4::T_NVFP4) {
        for (size_t i = 0; i < td.raw.size(); ++i) {
            td.raw[i] = static_cast<uint8_t>((fnv1a(name + std::to_string(i / 9)) + i * 31u) & 0xFFu);
        }
        for (size_t b = 0; b + 9 <= td.raw.size(); b += 9) td.raw[b] = 0x38u;  // E4M3 scale = 1.0
    } else {
        throw std::runtime_error("unsupported synthetic tensor type");
    }
    return td;
}

std::vector<uint8_t> make_gguf(const KvWriter &kv, const std::vector<TensorDef> &ts) {
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) { size_t n = out.size(); out.resize(n + 4); std::memcpy(out.data() + n, &v, 4); };
    auto push_u64 = [&](uint64_t v) { size_t n = out.size(); out.resize(n + 8); std::memcpy(out.data() + n, &v, 8); };
    auto push_str = [&](const std::string &s) { push_u64(s.size()); out.insert(out.end(), s.begin(), s.end()); };
    const uint32_t align = 32;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(3);
    push_u64(ts.size());
    push_u64(kv.count);
    out.insert(out.end(), kv.buf.begin(), kv.buf.end());

    uint64_t offset = 0;
    for (const auto &t : ts) {
        push_str(t.name);
        push_u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) push_u64(d);
        push_u32(t.type);
        push_u64(offset);
        offset = ((offset + t.raw.size() + align - 1) / align) * align;
    }
    while (out.size() % align != 0) out.push_back(0);
    for (const auto &t : ts) {
        out.insert(out.end(), t.raw.begin(), t.raw.end());
        while (out.size() % align != 0) out.push_back(0);
    }
    return out;
}

void write_bytes(const std::filesystem::path &p, const std::vector<uint8_t> &b) {
    std::ofstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("failed to write " + p.string());
    f.write(reinterpret_cast<const char *>(b.data()), static_cast<std::streamsize>(b.size()));
}

struct Loaded {
    std::unique_ptr<maya::loader::gguf_source> source;
    std::unique_ptr<maya::loader::model_files_storage> files;
    maya::loader::Module module;
    std::shared_ptr<maya_arch> instance;
    maya::loader::geometry_values geom{};
    std::unique_ptr<maya::loader::role_binder> binder;
};

Loaded load_model(const maya::loader::Registry &registry, const std::string &path) {
    Loaded out;
    out.source = maya::loader::gguf_source::open(path);
    out.files  = maya::loader::make_model_files(*out.source);
    maya_file_view view{};
    view.struct_size  = sizeof view;
    view.format       = "gguf";
    view.architecture = out.source->architecture().c_str();
    out.module        = registry.select(view);
    out.instance      = maya::loader::create(out.module, nullptr, &out.files->files);
    out.geom          = maya::loader::read_geometry(*out.source);
    out.binder        = std::make_unique<maya::loader::role_binder>(*out.source, out.files->files.n_layer);
    if (out.binder->bind(out.module, out.instance.get(), out.geom) != 0)
        throw std::runtime_error("bind failed: " + out.binder->error());
    return out;
}

uint32_t argmax_of(const std::vector<float> &v) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

std::pair<std::string, std::string> build_synthetic_ik2_and_dspark(const std::filesystem::path &dir) {
    const uint32_t n_logical = 8, n_phys = 4;
    const uint32_t E = 64, H = 4, KVH = 2, HD = 32, Q = H * HD, KV = KVH * HD, NE = 8, NEU = 2, FF = 64, V = 64;
    const uint32_t win = 6, rel_len = 4, rel_ext = 6, taps = 4, gate_rank = 16;

    KvWriter kv;
    kv.str("general.architecture", "inkling2");
    kv.u32("inkling2.block_count", n_logical);
    kv.u32("inkling2.context_length", 131072);
    kv.u32("inkling2.embedding_length", E);
    kv.u32_array("inkling2.attention.head_count", std::vector<uint32_t>(n_logical, H));
    kv.u32_array("inkling2.attention.head_count_kv", std::vector<uint32_t>(n_logical, KVH));
    kv.u32("inkling2.attention.key_length", HD);
    kv.u32("inkling2.attention.value_length", HD);
    kv.u32("inkling2.attention.sliding_window", win);
    kv.bool_array("inkling2.attention.sliding_window_pattern", {1, 1, 1, 1, 1, 1, 1, 0});
    kv.f32("inkling2.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.f32("inkling2.attention.qk_clip", 22.6274166f);
    kv.f32("inkling2.attention.relative_clip", 8.0f);
    kv.u32("inkling2.attention.relative_extent", rel_ext);
    kv.u32("inkling2.attention.relative_length", rel_len);
    kv.u32("inkling2.attn_res.block_size", 4);
    kv.u32("inkling2.shortconv.l_cache", taps);
    kv.u32("inkling2.expert_count", NE);
    kv.u32("inkling2.expert_used_count", NEU);
    kv.u32("inkling2.feed_forward_length", FF);
    kv.u32("inkling2.expert_feed_forward_length", FF);
    kv.f32("inkling2.expert_weights_scale", 8.0f);
    kv.f32("inkling2.activation.situ_beta", 4.0f);
    kv.f32("inkling2.activation.situ_linear_beta", 25.0f);
    kv.f32("inkling2.final_logit_softcapping", 30.0f);
    kv.u32("inkling2.num_loops", 3);
    kv.u32("inkling2.loop.core_start", 1);
    kv.u32("inkling2.loop.core_end", 3);
    kv.u32("inkling2.loop.gate_rank", gate_rank);
    kv.u32("inkling2.vocab_size", V);
    kv.str("inkling2.kv_format", "fp8");

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("token_embd.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("token_embd_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("output_res_query.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("loop_res_query.weight", {E, H}, q4::T_F32));
    ts.push_back(make_tensor("loop_kv_res_query.weight", {E, H}, q4::T_F32));
    for (uint32_t b = 0; b < n_phys; ++b) {
        const std::string bp = "blk." + std::to_string(b) + ".";
        const bool is_full = (b == 3);
        if (!is_full) {
            ts.push_back(make_tensor(bp + "attn_norm.weight", {E}, q4::T_F32));
            if (b > 0) ts.push_back(make_tensor(bp + "attn_res_query.weight", {E}, q4::T_F32));
        } else {
            ts.push_back(make_tensor(bp + "attn_q_inp_norm.weight", {E}, q4::T_F32));
            ts.push_back(make_tensor(bp + "attn_k_inp_norm.weight", {E}, q4::T_F32));
            ts.push_back(make_tensor(bp + "attn_v_inp_norm.weight", {E}, q4::T_F32));
            ts.push_back(make_tensor(bp + "attn_k_conv_proj.weight", {E, KVH * taps}, q4::T_BF16));
            ts.push_back(make_tensor(bp + "attn_v_conv_proj.weight", {E, KVH * taps}, q4::T_BF16));
            ts.push_back(make_tensor(bp + "attn_res_query.weight", {E, 3}, q4::T_F32));
        }
        ts.push_back(make_tensor(bp + "ffn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(bp + "attn_q.weight", {E, Q}, q4::T_Q8_0));
        ts.push_back(make_tensor(bp + "attn_k.weight", {E, KV}, q4::T_Q8_0));
        ts.push_back(make_tensor(bp + "attn_v.weight", {E, KV}, q4::T_Q8_0));
        ts.push_back(make_tensor(bp + "attn_output.weight", {Q, E}, q4::T_Q8_0));
        ts.push_back(make_tensor(bp + "attn_gate.weight", {E, Q}, q4::T_Q8_0));
        ts.push_back(make_tensor(bp + "attn_k_conv.weight", {taps, KV}, q4::T_F32));
        ts.push_back(make_tensor(bp + "attn_v_conv.weight", {taps, KV}, q4::T_F32));
        ts.push_back(make_tensor(bp + "attn_post_conv.weight", {taps, E}, q4::T_F32));
        ts.push_back(make_tensor(bp + "ffn_post_conv.weight", {taps, E}, q4::T_F32));
        ts.push_back(make_tensor(bp + "attn_q_clip.weight", {HD, H}, q4::T_F32));
        ts.push_back(make_tensor(bp + "attn_rel.weight", {E, H * rel_len}, q4::T_Q8_0));
        ts.push_back(make_tensor(bp + "attn_rel_bias.weight", {rel_len, rel_ext}, q4::T_F32));
        ts.push_back(make_tensor(bp + "attn_rel_clip.weight", {rel_len, H}, q4::T_F32));
        ts.push_back(make_tensor(bp + "attn_sink_proj.weight", {E, H}, q4::T_BF16));
        ts.push_back(make_tensor(bp + "ffn_res_query.weight", {E}, q4::T_F32));
        if (b >= 1 && b < 3) {
            for (const char *st : {"loop_attn_", "loop_k_", "loop_v_", "loop_mlp_"}) {
                ts.push_back(make_tensor(bp + st + "down.weight", {2 * E, gate_rank}, q4::T_F32));
                ts.push_back(make_tensor(bp + st + "forget.weight", {gate_rank, E}, q4::T_F32));
                ts.push_back(make_tensor(bp + st + "gain.weight", {gate_rank, E}, q4::T_F32));
            }
        }
        ts.push_back(make_tensor(bp + "ffn_gate_inp.weight", {E, NE}, q4::T_F32));
        ts.push_back(make_tensor(bp + "exp_probs_b.bias", {NE}, q4::T_F32));
        if (b < 3) {
            ts.push_back(make_tensor(bp + "ffn_gate_up_exps.weight", {E, 2 * FF, NE}, q4::T_NVFP4));
            ts.push_back(make_tensor(bp + "ffn_gate_up_exps.scale", {NE}, q4::T_F32));
            ts.push_back(make_tensor(bp + "ffn_down_exps.weight", {FF, E, NE}, q4::T_NVFP4));
            ts.push_back(make_tensor(bp + "ffn_down_exps.scale", {NE}, q4::T_F32));
        } else {
            ts.push_back(make_tensor(bp + "ffn_gate_up_exps.weight", {E, 2 * FF, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(bp + "ffn_down_exps.weight", {FF, E, NE}, q4::T_Q8_0));
        }
    }

    const auto model_p = dir / "ik2_target.gguf";
    write_bytes(model_p, make_gguf(kv, ts));

    const uint32_t ds_layers = 2, ds_block = 4, ds_rank = 16, ds_ff = 128;
    KvWriter dkv;
    dkv.str("general.architecture", "dflash");
    dkv.u32("dflash.block_count", ds_layers);
    dkv.u32("dflash.block_size", ds_block);
    dkv.u32("dflash.dspark.markov_rank", ds_rank);
    dkv.u32("dflash.embedding_length", E);
    dkv.u32("dflash.feed_forward_length", ds_ff);
    dkv.u32("dflash.attention.head_count", H);
    dkv.u32("dflash.attention.head_count_kv", KVH);
    dkv.u32("dflash.attention.key_length", HD);
    dkv.u32("dflash.attention.sliding_window", win);
    dkv.u32("dflash.vocab_size", V);
    dkv.u32("dflash.vocab_size_unpadded", V);
    dkv.f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    dkv.f32("dflash.rope.freq_base", 1e6f);
    dkv.f32("dflash.final_logit_softcapping", 30.0f);
    dkv.u32_array("dflash.target_layers", {2, 5, 8});
    dkv.bool_array("dflash.attention.sliding_window_pattern", {1, 0});

    std::vector<TensorDef> dts;
    dts.push_back(make_tensor("dspark_fuse.weight", {3, ds_layers + 1}, q4::T_F32));
    dts.push_back(make_tensor("dspark_norm.weight", {E}, q4::T_F32));
    dts.push_back(make_tensor("dspark_hidden_out.weight", {ds_rank, E}, q4::T_BF16));
    dts.push_back(make_tensor("dspark_hidden_out.bias", {E}, q4::T_F32));
    dts.push_back(make_tensor("joint_proj.weight", {2 * ds_rank + 2 * E, 3 * ds_rank}, q4::T_BF16));
    dts.push_back(make_tensor("joint_proj.bias", {3 * ds_rank}, q4::T_F32));
    dts.push_back(make_tensor("markov_w1.weight", {ds_rank, V}, q4::T_BF16));
    dts.push_back(make_tensor("mask_embd.weight", {E}, q4::T_F32));
    dts.push_back(make_tensor("output_norm.weight", {E}, q4::T_F32));
    for (uint32_t dl = 0; dl < ds_layers; ++dl) {
        const std::string dp = "blk." + std::to_string(dl) + ".";
        dts.push_back(make_tensor(dp + "attn_norm.weight", {E}, q4::T_F32));
        dts.push_back(make_tensor(dp + "attn_q.weight", {E, Q}, q4::T_Q8_0));
        dts.push_back(make_tensor(dp + "attn_k.weight", {E, KV}, q4::T_Q8_0));
        dts.push_back(make_tensor(dp + "attn_v.weight", {E, KV}, q4::T_Q8_0));
        dts.push_back(make_tensor(dp + "attn_k_ctx.weight", {E, KV}, q4::T_Q8_0));
        dts.push_back(make_tensor(dp + "attn_v_ctx.weight", {E, KV}, q4::T_Q8_0));
        dts.push_back(make_tensor(dp + "attn_q_norm.weight", {HD}, q4::T_F32));
        dts.push_back(make_tensor(dp + "attn_k_norm.weight", {HD}, q4::T_F32));
        dts.push_back(make_tensor(dp + "attn_k_ctx_norm.weight", {HD}, q4::T_F32));
        dts.push_back(make_tensor(dp + "attn_output.weight", {Q, E}, q4::T_Q8_0));
        dts.push_back(make_tensor(dp + "dflare_norm.weight", {E}, q4::T_F32));
        dts.push_back(make_tensor(dp + "ffn_norm.weight", {E}, q4::T_F32));
        dts.push_back(make_tensor(dp + "ffn_gate.weight", {E, ds_ff}, q4::T_Q8_0));
        dts.push_back(make_tensor(dp + "ffn_up.weight", {E, ds_ff}, q4::T_Q8_0));
        dts.push_back(make_tensor(dp + "ffn_down.weight", {ds_ff, E}, q4::T_Q8_0));
    }
    const auto draft_p = dir / "ik2_dspark.gguf";
    write_bytes(draft_p, make_gguf(dkv, dts));
    return {model_p.string(), draft_p.string()};
}

void run_gate_on_device(const maya::loader::Registry &registry, const maya_backend_ops_v1 *gpu_ops,
                        int dev_idx, const std::string &model_path, const std::string &dspark_path,
                        uint32_t n_tokens) {
    Loaded lm = load_model(registry, model_path);
    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
    const uint32_t prompt[4] = {2u, 9u, 15u, 27u};

    {
        maya::e2e::gpu_model gpu(lm.module, lm.instance.get(), *lm.source, *lm.binder,
                                 lm.files->files.n_layer, lm.geom, gpu_ops, dev_idx, /*repeatable=*/false);
        const q4_dev_info info = gpu.device_info();

        // 1. Draft-OFF baseline (CUDA graph ON)
        // P0-1 regression check: prompt prefill (count > 1) must run preload_ik2_weights_and_buffers()
        // so first decode (count == 1) never double-uploads experts outside ExpertPool.
        gpu.set_graph_capture(true);
        gpu.reset();
        const uint64_t allocs_before_pf = maya::e2e::gpu_model::global_live_allocs();
        const auto pf0 = gpu.forward(prompt, 4);
        const uint64_t allocs_after_pf = maya::e2e::gpu_model::global_live_allocs();
        require(allocs_after_pf > allocs_before_pf, "P0-1: ik2 prefill did not preload GPU buffers");
        uint32_t tok = argmax_of(pf0);
        std::vector<uint32_t> ref = {tok};
        const auto t_base0 = clock_t::now();
        for (uint32_t s = 1; s < n_tokens; ++s) {
            tok = gpu.forward_argmax(tok);
            if (s == 1) {
                const uint64_t allocs_after_dec1 = maya::e2e::gpu_model::global_live_allocs();
                // Allow a few graph/scratch buffers on first decode, but never a full second expert upload.
                require(allocs_after_dec1 <= allocs_after_pf + 16u,
                        "P0-1: first ik2 decode double-uploaded weights after prefill");
            }
            ref.push_back(tok);
        }
        const double base_s = std::chrono::duration<double>(clock_t::now() - t_base0).count();
        const double base_tps = static_cast<double>(n_tokens - 1) / std::max(1e-9, base_s);

        // 2. Attach DSpark and verify BOTH Fixed and Adaptive modes (graph ON and OFF)
        gpu.reset();
        gpu.attach_dspark(dspark_path);
        require(gpu.has_dspark() && gpu.dspark_block_size() >= 2, "DSpark attach failed");

        double fixed_tps = 0.0, adapt_tps = 0.0;
        uint64_t fixed_prop = 0, fixed_acc = 0, fixed_steps = 0;
        uint64_t adapt_prop = 0, adapt_acc = 0, adapt_steps = 0;

        for (int gmode = 0; gmode < 2; ++gmode) {
            const bool graph_on = (gmode == 0);
            gpu.set_graph_capture(graph_on);

            // Fixed DSpark
            gpu.reset();
            uint32_t cur = argmax_of(gpu.forward(prompt, 4));
            std::vector<uint32_t> seq_fix = {cur};
            uint64_t p_cnt = 0, a_cnt = 0, st_cnt = 0;
            const auto tf0 = clock_t::now();
            while (seq_fix.size() < ref.size()) {
                const auto sr = gpu.forward_dspark_step(cur);
                p_cnt += sr.proposed;
                a_cnt += sr.accepted;
                ++st_cnt;
                for (uint32_t j = 0; j < sr.emitted_count && seq_fix.size() < ref.size(); ++j) {
                    seq_fix.push_back(sr.emitted[j]);
                }
                cur = sr.emitted[sr.emitted_count - 1u];
            }
            const double fs = std::chrono::duration<double>(clock_t::now() - tf0).count();
            require(seq_fix == ref, std::string("ik2 Fixed DSpark greedy mismatch (graph=") + (graph_on ? "ON)" : "OFF)"));
            if (graph_on) {
                fixed_tps = static_cast<double>(n_tokens - 1) / std::max(1e-9, fs);
                fixed_prop = p_cnt; fixed_acc = a_cnt; fixed_steps = st_cnt;
            }

            // Adaptive DSpark (forward_dspark_auto with variable remaining budgets)
            gpu.reset();
            cur = argmax_of(gpu.forward(prompt, 4));
            std::vector<uint32_t> seq_ad = {cur};
            p_cnt = a_cnt = st_cnt = 0;
            const auto ta0 = clock_t::now();
            while (seq_ad.size() < ref.size()) {
                const uint32_t left = static_cast<uint32_t>(ref.size() - seq_ad.size());
                const auto sr = gpu.forward_dspark_auto(cur, left);
                require(sr.emitted_count >= 1 && sr.emitted_count <= left, "adaptive DSpark budget violation");
                p_cnt += sr.proposed;
                a_cnt += sr.accepted;
                ++st_cnt;
                seq_ad.insert(seq_ad.end(), sr.emitted, sr.emitted + sr.emitted_count);
                cur = seq_ad.back();
            }
            const double as = std::chrono::duration<double>(clock_t::now() - ta0).count();
            require(seq_ad == ref, std::string("ik2 Adaptive DSpark greedy mismatch (graph=") + (graph_on ? "ON)" : "OFF)"));
            if (graph_on) {
                adapt_tps = static_cast<double>(n_tokens - 1) / std::max(1e-9, as);
                adapt_prop = p_cnt; adapt_acc = a_cnt; adapt_steps = st_cnt;
            }
        }

        // P0-2 regression check: on-device rollback_dspark_last_step() must cleanly truncate
        // recurrent conv + KV state when a speculative block overshoots a caller's remaining budget.
        gpu.set_graph_capture(false);
        gpu.reset();
        {
            uint32_t cur = argmax_of(gpu.forward(prompt, 4));
            std::vector<uint32_t> seq_rb = {cur};
            bool tested_rollback = false;
            while (seq_rb.size() < ref.size()) {
                const auto sr = gpu.forward_dspark_step(cur);
                if (!tested_rollback && sr.emitted_count > 1u && seq_rb.size() + 1u < ref.size()) {
                    gpu.rollback_dspark_last_step(sr.emitted_count, 1u);
                    seq_rb.push_back(sr.emitted[0]);
                    cur = sr.emitted[0];
                    tested_rollback = true;
                    // Verify plain decode continues bit-exact from rolled-back recurrent + KV state.
                    while (seq_rb.size() < ref.size()) {
                        cur = gpu.forward_argmax(cur);
                        seq_rb.push_back(cur);
                    }
                    break;
                }
                for (uint32_t j = 0; j < sr.emitted_count && seq_rb.size() < ref.size(); ++j) {
                    seq_rb.push_back(sr.emitted[j]);
                }
                cur = sr.emitted[sr.emitted_count - 1u];
            }
            require(seq_rb == ref, "P0-2: ik2 rollback_dspark_last_step() diverged from greedy baseline");
        }

        const double fix_acc_pct = fixed_prop ? (100.0 * static_cast<double>(fixed_acc) / fixed_prop) : 0.0;
        const double ad_acc_pct  = adapt_prop ? (100.0 * static_cast<double>(adapt_acc) / adapt_prop) : 0.0;
        std::cout << "  PASS [ik2 DSpark] " << info.name << " (" << info.arch << ", " << n_tokens << "/" << n_tokens
                  << " exact greedy, graph ON+OFF):\n"
                  << "    draft-off : " << std::fixed << std::setprecision(1) << base_tps << " tok/s\n"
                  << "    fixed     : " << fixed_tps << " tok/s (acc=" << std::setprecision(1) << fix_acc_pct
                  << "% " << fixed_acc << "/" << fixed_prop << ", " << std::setprecision(2)
                  << (static_cast<double>(n_tokens - 1) / std::max<uint64_t>(1, fixed_steps)) << " tok/step)\n"
                  << "    adaptive  : " << std::setprecision(1) << adapt_tps << " tok/s (acc=" << ad_acc_pct
                  << "% " << adapt_acc << "/" << adapt_prop << ", " << std::setprecision(2)
                  << (static_cast<double>(n_tokens - 1) / std::max<uint64_t>(1, adapt_steps)) << " tok/step)\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == live_before, "ik2 DSpark GPU memory leak");
}

}  // namespace

int main(int argc, char **argv) {
    try {
        std::string real_ik2, real_dspark;
        uint32_t n_tokens = 32;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--real-ik2" && i + 1 < argc) real_ik2 = argv[++i];
            else if (a == "--real-dspark" && i + 1 < argc) real_dspark = argv[++i];
            else if (a == "--tokens" && i + 1 < argc) n_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
        }

        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) { std::cout << "SKIP q4_test_draft_ik2: no GPU backend\n"; return 77; }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) { std::cout << "SKIP q4_test_draft_ik2: 0 GPUs\n"; return 77; }

        maya::loader::Paths paths{};
        auto registry = maya::loader::builtin_registry(paths);

        std::filesystem::path tmp_dir;
        std::string model_p = real_ik2, draft_p = real_dspark;
        if (model_p.empty() || draft_p.empty()) {
            tmp_dir = std::filesystem::temp_directory_path() / "maya_draft_ik2_gate";
            std::filesystem::create_directories(tmp_dir);
            auto pair = build_synthetic_ik2_and_dspark(tmp_dir);
            model_p = pair.first;
            draft_p = pair.second;
        }

        std::cout << "q4_test_draft_ik2:\n";
        std::vector<int> seen_cc;
        for (size_t d = 0; d < devs.size(); ++d) {
            if (std::find(seen_cc.begin(), seen_cc.end(), devs[d].cc) != seen_cc.end()) continue;
            seen_cc.push_back(devs[d].cc);
            run_gate_on_device(registry, gpu_ops, static_cast<int>(d), model_p, draft_p, n_tokens);
        }
        if (!tmp_dir.empty()) std::filesystem::remove_all(tmp_dir);
        std::cout << "q4_test_draft_ik2: ALL PASSED (leaks=0)\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
