// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
//
// Wave W3 (Hy4-Flash) CPU end-to-end multi-layer reference test:
// - Real GGUF tensor-name map: 6 layers (leading dense + 512-expert top-16 MoE,
//   SWA + sinks + rel_bias + L2 clip, MLA with kv_lora_rank, 4-stream HC, Engram, DFly2 taps)
// - Prefill + decode numerical consistency vs full prefill
// - KV ring streaming + SSD spill reload bit-identical parity (FP16 and FP8)
// - Bounded direct-I/O Engram side-table reads from disk (side_table_ram_bytes == 0)
// - Uneven TP + exact host all-reduce planner hook verification
// - DFly2 drafter hook tap observation, propose/verify, and room invariance (checklist 4.2)

#ifndef Q4_GPU_EMU
#define Q4_GPU_EMU 1
#endif
#ifndef Q4_EMU_WARP
#define Q4_EMU_WARP 32
#endif

#include "gpu/q4k_hy4.h"
#include "include/maya/drafter.h"
#include "include/maya/model_recipe.h"
#include "include/maya/module_hooks.h"
#include "include/maya/multi_gpu.h"
#include "include/maya/side_table.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/exec/cpu_model.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("W3 hy4 CPU test failed: " + what);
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
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x73c91a3ull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
}

struct TensorDef {
    std::string name;
    std::vector<int64_t> ne;
    uint32_t type = q4::T_F32;
    std::vector<uint8_t> bytes;
};

TensorDef make_tensor(const std::string &name, const std::vector<int64_t> &ne, uint32_t type = q4::T_F32) {
    TensorDef t;
    t.name = name;
    t.ne = ne;
    t.type = type;
    const uint64_t seed = fnv1a(name);
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    std::vector<float> vals(static_cast<size_t>(n));
    const double in = static_cast<double>(ne[0] > 0 ? ne[0] : 1);
    for (int64_t i = 0; i < n; ++i) {
        const double u = unit_of(seed, static_cast<size_t>(i));
        if (name.find("hc_mix") != std::string::npos) {
            vals[static_cast<size_t>(i)] = static_cast<float>(0.25 + 0.02 * u);
        } else if (name.find("scale") != std::string::npos) {
            vals[static_cast<size_t>(i)] = 1.0f;
        } else if (ne.size() == 1 || name.find("norm") != std::string::npos) {
            vals[static_cast<size_t>(i)] =
                name.find("norm") != std::string::npos ? static_cast<float>(1.0 + 0.03 * u)
                                                       : static_cast<float>(0.08 * u);
        } else if (name.find("sinks") != std::string::npos || name.find("rel_bias") != std::string::npos) {
            vals[static_cast<size_t>(i)] = static_cast<float>(0.15 * u);
        } else {
            vals[static_cast<size_t>(i)] = static_cast<float>(0.35 / std::sqrt(in) * u);
        }
    }
    if (type == q4::T_F32) {
        t.bytes.resize(static_cast<size_t>(n) * 4);
        std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
    } else {
        const q4::type_info *ti = q4::get_type_info(type);
        require(ti != nullptr && ti->block > 0, "valid quant type");
        const int64_t row_w = ne[0];
        require(row_w % ti->block == 0, "row aligned to quant block");
        const int64_t nrows = n / row_w;
        const size_t row_bytes = static_cast<size_t>((row_w / ti->block) * ti->bytes);
        t.bytes.resize(static_cast<size_t>(nrows) * row_bytes);
        for (int64_t r = 0; r < nrows; ++r) {
            q4::quantize_row(type, vals.data() + static_cast<size_t>(r * row_w),
                             t.bytes.data() + static_cast<size_t>(r) * row_bytes, row_w);
        }
    }
    return t;
}

class KvWriter {
public:
    std::vector<uint8_t> bytes;
    uint64_t count = 0;

    void put_u32(uint32_t v) { for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_u64(uint64_t v) { for (int b = 0; b < 8; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_str(const std::string &s) { put_u64(s.size()); bytes.insert(bytes.end(), s.begin(), s.end()); }
    void key(const std::string &k) { put_str(k); }
    void f32(const std::string &k, float v) {
        key(k);
        put_u32(6);
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        put_u32(bits);
        ++count;
    }
    void bool_val(const std::string &k, bool v) {
        key(k);
        put_u32(7);
        bytes.push_back(v ? 1u : 0u);
        ++count;
    }
    void u32(const std::string &k, uint32_t v) { key(k); put_u32(4); put_u32(v); ++count; }
    void str(const std::string &k, const std::string &v) { key(k); put_u32(8); put_str(v); ++count; }
    void u32_array(const std::string &k, const std::vector<uint32_t> &vals) {
        key(k);
        put_u32(9);
        put_u32(4);
        put_u64(vals.size());
        for (uint32_t v : vals) put_u32(v);
        ++count;
    }
    void i32_array(const std::string &k, const std::vector<int32_t> &vals) {
        key(k);
        put_u32(9);
        put_u32(5);
        put_u64(vals.size());
        for (int32_t v : vals) put_u32(static_cast<uint32_t>(v));
        ++count;
    }
    void u64_array(const std::string &k, const std::vector<uint64_t> &vals) {
        key(k);
        put_u32(9);
        put_u32(10);
        put_u64(vals.size());
        for (uint64_t v : vals) put_u64(v);
        ++count;
    }
    void f32_array(const std::string &k, const std::vector<float> &vals) {
        key(k);
        put_u32(9);
        put_u32(6);
        put_u64(vals.size());
        for (float v : vals) {
            uint32_t bits = 0;
            std::memcpy(&bits, &v, 4);
            put_u32(bits);
        }
        ++count;
    }
    void bool_array(const std::string &k, const std::vector<uint8_t> &vals) {
        key(k);
        put_u32(9);
        put_u32(7);
        put_u64(vals.size());
        for (uint8_t v : vals) bytes.push_back(v ? 1u : 0u);
        ++count;
    }
};

void write_gguf(const std::string &path, const KvWriter &kv, const std::vector<TensorDef> &tensors) {
    std::vector<uint8_t> buf;
    auto push_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    auto push_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    auto push_str = [&](const std::string &s) { push_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); };
    const char magic[4] = {'G', 'G', 'U', 'F'};
    buf.insert(buf.end(), magic, magic + 4);
    push_u32(3);
    push_u64(tensors.size());
    push_u64(kv.count);
    buf.insert(buf.end(), kv.bytes.begin(), kv.bytes.end());
    uint64_t offset = 0;
    for (const auto &t : tensors) {
        push_str(t.name);
        push_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) push_u64(static_cast<uint64_t>(d));
        push_u32(t.type);
        push_u64(offset);
        offset = (offset + t.bytes.size() + 31ull) & ~31ull;
    }
    while ((buf.size() & 31u) != 0) buf.push_back(0);
    for (const auto &t : tensors) {
        buf.insert(buf.end(), t.bytes.begin(), t.bytes.end());
        while ((buf.size() & 31u) != 0) buf.push_back(0);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "open gguf for write");
    f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
    require(static_cast<bool>(f), "write gguf");
}

std::string make_engram_side_file(const std::string &path, uint64_t rows, uint32_t values, bool zeroed) {
    const uint64_t rb = maya::side::row_bytes(maya::side::row_mxfp8, values);
    require(rb > 0, "valid mxfp8 row bytes");
    std::vector<uint8_t> raw(static_cast<size_t>(rows * rb), 0);
    std::vector<float> row(values, 0.0f);
    for (uint64_t r = 0; r < rows; ++r) {
        if (!zeroed) {
            for (uint32_t i = 0; i < values; ++i)
                row[i] = static_cast<float>(0.65 * unit_of(0x485934454e47524dull ^ r, i));
        }
        maya::side::encode_row(maya::side::row_mxfp8, values, row.data(), 1.0f, raw.data() + static_cast<size_t>(r * rb));
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "open engram side file");
    f.write(reinterpret_cast<const char *>(raw.data()), static_cast<std::streamsize>(raw.size()));
    require(static_cast<bool>(f), "write engram side file");
    return path;
}

std::string build_hy4_gguf(const std::string &path) {
    constexpr uint32_t L = 6;
    constexpr uint32_t E = 64;
    constexpr uint32_t H = 4;
    constexpr uint32_t KVH = 2;
    constexpr uint32_t HD = 16;
    constexpr uint32_t ROT = 8;
    constexpr uint32_t KV_RANK = 24;
    constexpr uint32_t W = 8;
    constexpr uint32_t HC = 4;
    constexpr uint32_t NE = 512;
    constexpr uint32_t NEU = 16;
    constexpr uint32_t NFF = 64;
    constexpr uint32_t FF_EXP = 32;
    constexpr uint32_t NS = 32;
    constexpr uint32_t V = 64;

    KvWriter kv;
    kv.str("general.architecture", "hy4_flash");
    kv.str("maya.tensor_layout", "real_gguf");
    kv.str("maya.meta_prefix", "hy4");
    kv.u32_array("maya.layer_is_recurrent", {0, 0, 0, 0, 0, 0});
    kv.u32_array("maya.layer_is_side", {1, 0, 1, 0, 0, 0});
    kv.u32("hy4.block_count", L);
    kv.u32("hy4.context_length", 131072);
    kv.u32("hy4.embedding_length", E);
    kv.u32("hy4.attention.head_count", H);
    kv.u32("hy4.attention.head_count_kv", KVH);
    kv.u32("hy4.attention.key_length", HD);
    kv.u32("hy4.attention.kv_lora_rank", KV_RANK);
    kv.u32("hy4.expert_count", NE);
    kv.u32("hy4.expert_used_count", NEU);
    kv.u32("hy4.feed_forward_length", NFF);
    kv.u32("hy4.expert_feed_forward_length", FF_EXP);
    kv.u32("hy4.expert_shared_feed_forward_length", NS);
    kv.u32("hy4.hyper_connection.count", HC);
    kv.u32("hy4.rope.dimension_count", ROT);
    kv.u32("hy4.attention.sliding_window", W);
    kv.u32("hy4.leading_dense_block_count", 1);
    kv.u32("hy4.vocab_size", V);
    kv.str("hy4.kv_format", "fp8");

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("token_embd.weight", {E, V}, q4::T_F32));
    ts.push_back(make_tensor("output_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output.weight", {E, V}, q4::T_F32));

    for (uint32_t il = 0; il < L; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        ts.push_back(make_tensor(p + "hc_attn_norm.weight", {E, HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_mix.weight", {HC, HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));

        const bool is_swa = (il % 2 == 0);
        if (is_swa) {
            ts.push_back(make_tensor(p + "attn_q.weight", {E, E}, q4::T_F16));
            ts.push_back(make_tensor(p + "attn_k.weight", {E, static_cast<int64_t>(KVH) * HD}, q4::T_F16));
            ts.push_back(make_tensor(p + "attn_v.weight", {E, static_cast<int64_t>(KVH) * HD}, q4::T_F16));
            ts.push_back(make_tensor(p + "attn_output.weight", {E, E}, q4::T_F16));
            ts.push_back(make_tensor(p + "attn_sinks.weight", {H, 4}, q4::T_F32));
            ts.push_back(make_tensor(p + "attn_rel_bias.weight", {2 * static_cast<int64_t>(W) + 1, H}, q4::T_F32));
        } else {
            ts.push_back(make_tensor(p + "attn_q_a.weight", {E, static_cast<int64_t>(H) * HD}, q4::T_F16));
            ts.push_back(make_tensor(p + "attn_q_a_norm.weight", {HD}, q4::T_F32));
            ts.push_back(make_tensor(p + "attn_q_b.weight", {E, static_cast<int64_t>(H) * ROT}, q4::T_F16));
            ts.push_back(make_tensor(p + "attn_kv_a_mqa.weight", {E, KV_RANK}, q4::T_F16));
            ts.push_back(make_tensor(p + "attn_kv_a_norm.weight", {KV_RANK}, q4::T_F32));
            ts.push_back(make_tensor(p + "attn_kv_b.weight", {E, ROT}, q4::T_F16));
            ts.push_back(make_tensor(p + "attn_output.weight", {E, E}, q4::T_F16));
        }

        if (il == 0 || il == 2) {
            ts.push_back(make_tensor(p + "engram_key.weight", {E, E}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_value.weight", {E, E}, q4::T_F32));
            ts.push_back(make_tensor(p + "side_table.scale", {1}, q4::T_F32));
        }

        if (il == 0) {
            ts.push_back(make_tensor(p + "ffn_gate.weight", {E, NFF}, q4::T_F16));
            ts.push_back(make_tensor(p + "ffn_up.weight", {E, NFF}, q4::T_F16));
            ts.push_back(make_tensor(p + "ffn_down.weight", {NFF, E}, q4::T_F16));
        } else {
            ts.push_back(make_tensor(p + "ffn_gate_inp.weight", {E, NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "exp_probs_b.bias", {NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_gate_exps.weight", {E, FF_EXP, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up_exps.weight", {E, FF_EXP, NE}, q4::T_F16));
            ts.push_back(make_tensor(p + "ffn_down_exps.weight", {FF_EXP, E, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_gate_shexp.weight", {E, NS}, q4::T_F16));
            ts.push_back(make_tensor(p + "ffn_up_shexp.weight", {E, NS}, q4::T_F16));
            ts.push_back(make_tensor(p + "ffn_down_shexp.weight", {NS, E}, q4::T_F16));
            ts.push_back(make_tensor(p + "ffn_gate_inp_shexp.weight", {E}, q4::T_F32));
        }

        if (il == L - 2 || il == L - 1) {
            ts.push_back(make_tensor(p + "dfly2_proj.weight", {E, E}, q4::T_F32));
        }
    }

    write_gguf(path, kv, ts);
    return path;
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    require(a.size() == b.size() && !a.empty(), "vector sizes match");
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "finite logits");
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

int32_t argmax_row(const float *logits, uint32_t vocab) {
    uint32_t best = 0;
    float best_v = logits[0];
    for (uint32_t i = 1; i < vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return static_cast<int32_t>(best);
}

void verify_probe_and_info(const maya::loader::Module &mod, maya_arch *inst) {
    maya_file_view fv{};
    fv.struct_size = sizeof fv;
    fv.format = "gguf";
    maya_probe_result pr{};
    pr.struct_size = sizeof pr;

    for (const char *alias : {"hy4_flash", "hy_v4_flash", "hy4"}) {
        fv.architecture = alias;
        pr.score = 0;
        require(mod->probe(&fv, &pr) == 0 && pr.score == 10, std::string("probe accepts ") + alias);
    }
    fv.architecture = "unrelated_arch";
    pr.score = 0;
    require(mod->probe(&fv, &pr) == 0 && pr.score == 0, "probe rejects unrelated_arch");

    require(mod->info != nullptr, "module exposes info callback");
    std::map<std::string, std::string> info_map;
    maya_kv_sink sink{};
    sink.struct_size = sizeof sink;
    sink.context = &info_map;
    sink.emit = [](void *ctx, const char *k, const char *v) -> int {
        (*static_cast<std::map<std::string, std::string> *>(ctx))[k] = v;
        return 0;
    };
    require(mod->info(inst, &sink) == 0, "emit_info succeeds");
    require(info_map["tp_uneven_host_ar"] == "1", "info tp_uneven_host_ar");
    require(info_map["kv_ring_spill"] == "1", "info kv_ring_spill");
    require(info_map["engram_direct_io"] == "1", "info engram_direct_io");
    require(info_map["drafter"] == "dfly2", "info drafter=dfly2");
    require(info_map["tensor_map"] == "real_gguf_v1", "info tensor_map=real_gguf_v1");
}

void verify_uneven_tp_host_ar(const maya::loader::Module &mod, maya_arch *inst) {
    require(mod->cost_override != nullptr, "module exposes cost_override");
    maya_plan_req req{};
    req.struct_size = sizeof req;
    req.devices = 3;
    req.context_tokens = 8192;
    req.kv_format = MAYA_KV_FP8;
    req.drafter_enabled = 0;
    req.kv_ring_cells = 1024;
    req.kv_spill_enabled = 1;

    maya_cost_model cm{};
    cm.struct_size = sizeof cm;
    require(mod->cost_override(inst, &req, &cm) == 0, "cost_override base");
    require(cm.tp_supported == 1, "uneven TP supported");
    require(cm.tp_units == 4, "tp_units matches n_head");
    require(cm.host_ar_exact == 1, "host_ar_exact enabled");
    require(cm.side_table_ram_bytes == 0, "Engram side_table_ram_bytes == 0");
    require(cm.side_table_storage_bytes == 63500000000ull, "Engram storage accounting");
    require(cm.kv_resident_bytes > 0 && cm.kv_spill_bytes > 0, "ring resident + spill bytes computed");
    require(cm.drafter_extra_bytes == 0, "drafter_extra_bytes == 0");

    // Checklist 4.2: enabling DFly2 drafter must not change trunk KV or expert room.
    maya_plan_req req_d = req;
    req_d.drafter_enabled = 1;
    maya_cost_model cm_d{};
    cm_d.struct_size = sizeof cm_d;
    require(mod->cost_override(inst, &req_d, &cm_d) == 0, "cost_override drafter enabled");
    require(cm_d.kv_resident_bytes == cm.kv_resident_bytes, "drafter room invariance on resident KV");
    require(cm_d.kv_spill_bytes == cm.kv_spill_bytes, "drafter room invariance on spill KV");
    require(cm_d.drafter_extra_bytes == 0, "drafter room invariance extra bytes == 0");

    // Plan uneven TP across 3 devices for 4 heads ([2, 1, 1]) and verify exact host all-reduce.
    const maya::multigpu::tp_plan plan = maya::multigpu::plan_uneven_tp(req.devices, cm.tp_units);
    require(plan.check().empty(), "tp_plan invariants hold");
    require(plan.shards.size() == 3 && plan.shards[0].count() == 2 && plan.shards[1].count() == 1 &&
                plan.shards[2].count() == 1,
            "uneven 4-head split over 3 GPUs is [2, 1, 1]");

    constexpr uint32_t HD = 16;
    constexpr uint32_t E = 64;
    std::vector<float> x(E), wo(E * E);
    for (uint32_t i = 0; i < E; ++i) x[i] = static_cast<float>(unit_of(0x1111ull, i));
    for (uint32_t i = 0; i < E * E; ++i) wo[i] = static_cast<float>(0.25 * unit_of(0x2222ull, i));

    std::vector<float> ref(E, 0.0f);
    for (uint32_t o = 0; o < E; ++o) {
        double acc = 0.0;
        for (uint32_t i = 0; i < E; ++i) acc += static_cast<double>(wo[o * E + i]) * static_cast<double>(x[i]);
        ref[o] = static_cast<float>(acc);
    }

    std::vector<std::vector<float>> partials(plan.shards.size(), std::vector<float>(E, 0.0f));
    std::vector<const float *> ptrs(plan.shards.size(), nullptr);
    for (size_t d = 0; d < plan.shards.size(); ++d) {
        const uint32_t c0 = static_cast<uint32_t>(plan.shards[d].begin * HD);
        const uint32_t c1 = static_cast<uint32_t>(plan.shards[d].end * HD);
        for (uint32_t o = 0; o < E; ++o) {
            double acc = 0.0;
            for (uint32_t i = c0; i < c1; ++i) acc += static_cast<double>(wo[o * E + i]) * static_cast<double>(x[i]);
            partials[d][o] = static_cast<float>(acc);
        }
        ptrs[d] = partials[d].data();
    }

    std::vector<float> reduced(E, 0.0f);
    require(maya::multigpu::host_all_reduce(plan, ptrs.data(), E, reduced.data()) == 0, "host_all_reduce succeeds");
    const float diff = max_abs_diff(ref, reduced);
    require(diff < 1e-5f, "uneven TP + host AR matches single-device reference (diff=" + std::to_string(diff) + ")");
}

void verify_kv_ring_spill_parity(const maya::loader::Module &mod, maya_arch *inst,
                                 const maya::loader::gguf_source &src, const maya::loader::role_binder &binder,
                                 const maya::loader::geometry_values &geom, maya_kv_format fmt, const char *label) {
    const std::vector<uint32_t> prompt = {1, 5, 11, 23, 31, 42};
    const std::vector<uint32_t> dec_toks = {7, 19, 53};

    // Resident ring (large enough that 0 evictions occur)
    maya::e2e::cpu_model m_res(mod, inst, src, binder, 6, geom);
    m_res.enable_kv_ring(32, false, 0, fmt);
    m_res.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
    std::vector<float> res_last;
    for (uint32_t tok : dec_toks) res_last = m_res.forward(&tok, 1);
    const auto st_res = m_res.kv_stats();
    require(st_res.evictions == 0 && st_res.spill_writes == 0 && st_res.spill_reloads == 0,
            std::string(label) + ": resident ring has zero evictions/spills");

    // Aggressive spilling ring (3 resident cells, SSD spill enabled)
    maya::e2e::cpu_model m_spill(mod, inst, src, binder, 6, geom);
    m_spill.enable_kv_ring(3, true, 0, fmt);
    m_spill.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
    std::vector<float> spill_last;
    for (uint32_t tok : dec_toks) spill_last = m_spill.forward(&tok, 1);
    const auto st_spill = m_spill.kv_stats();
    require(st_spill.evictions > 0, std::string(label) + ": spilling ring triggered evictions");
    require(st_spill.spill_writes > 0, std::string(label) + ": spilling ring triggered spill writes");
    require(st_spill.spill_reloads > 0, std::string(label) + ": spilling ring triggered spill reloads");
    require(st_spill.spill_dropped == 0, std::string(label) + ": spilling ring dropped zero rows");
    require(res_last.size() == spill_last.size(), std::string(label) + ": output sizes match");
    require(std::memcmp(res_last.data(), spill_last.data(), res_last.size() * sizeof(float)) == 0,
            std::string(label) + ": spilled+reloaded KV logits are bit-identical to resident ring");
}

void verify_dfly2_drafter(const maya::loader::Module &mod, maya::e2e::cpu_model &model,
                          const std::vector<float> &last_logits) {
    require(mod->drafter != nullptr, "module exposes drafter hooks");
    const maya_drafter_hooks_v1 *dh = mod->drafter;
    require(dh->struct_size >= sizeof(maya_drafter_hooks_v1), "drafter hook struct_size");
    require(dh->family == maya::draft::dfly2, "drafter family == dfly2");
    require(dh->room_invariant == 1, "drafter room_invariant == 1");
    require(dh->n_taps >= 1 && dh->tap_layers != nullptr, "drafter declares tap layers");

    const std::vector<float> &tap4 = model.last_tap(4);
    const std::vector<float> &tap5 = model.last_tap(5);
    require(tap4.size() == 64 && tap5.size() == 64, "model captured DFly2 layer taps");

    const uint32_t taps[2] = {4u, 5u};
    maya::draft::config cfg{};
    cfg.family = dh->family;
    cfg.max_drafts = dh->max_drafts;
    cfg.vocab = 64;
    cfg.n_embd = 64;
    cfg.n_layer = 6;
    cfg.tap_layers = taps;
    cfg.n_taps = 2;
    cfg.temperature = 0.0f;
    cfg.seed = 42;
    require(maya::draft::check_config(cfg).empty(), "dfly2 config valid");

    maya::draft::Drafter dr(cfg);
    const uint32_t base_tok = static_cast<uint32_t>(argmax_row(last_logits.data(), 64));
    dr.begin(base_tok, 9);
    dr.observe_layer(4, tap4.data());
    dr.observe_layer(5, tap5.data());
    require(dr.has_evidence(), "dfly2 recorded tap evidence");

    uint32_t drafts[4] = {};
    float conf[4] = {};
    const uint32_t n_prop = dr.propose(4, drafts, conf);
    require(n_prop == 4, "dfly2 proposed 4 draft tokens");
    for (uint32_t i = 0; i < n_prop; ++i) {
        require(drafts[i] < 64 && std::isfinite(conf[i]) && conf[i] >= 0.0f, "valid draft token & confidence");
    }

    // Verify deterministic acceptance path: first 2 match, 3rd differs.
    const int32_t model_argmax[5] = {
        static_cast<int32_t>(drafts[0]),
        static_cast<int32_t>(drafts[1]),
        static_cast<int32_t>((drafts[2] + 1) % 64),
        0,
        0
    };
    uint32_t accepted = 0;
    uint32_t emitted[5] = {};
    const uint32_t n_emit = dr.verify(drafts, n_prop, model_argmax, &accepted, emitted, 5);
    require(accepted == 2 && n_emit == 3, "dfly2 verify accepted 2 drafts + 1 correction");
    require(emitted[0] == drafts[0] && emitted[1] == drafts[1] && emitted[2] == (drafts[2] + 1) % 64,
            "dfly2 emitted expected sequence");
}

// =============================================================================
// Independent double-precision ground-truth reference for production hy_v4_flash
// =============================================================================

struct Hy4GtMutation {
    bool drop_hc_eps = false;
    bool wrong_hc_mag = false;
    bool drop_post_attn_norm = false;
    bool wrong_eg_eps = false;
    bool drop_eg_hcs = false;
    bool wrong_swa_rope_base = false;
    bool drop_sinks = false;
    bool drop_attn_gate = false;
    bool drop_ix_pool_rope = false;
    bool drop_ix_relu = false;
    bool drop_router_bias = false;
    bool drop_swiglu_clamp = false;
};

static std::vector<double> decode_t_d(const q4::gguf_tensor *t) {
    require(t != nullptr && t->data != nullptr, "gt null tensor");
    const int64_t n = t->nelements();
    std::vector<float> f(static_cast<size_t>(n));
    if (t->type == q4::T_F32) {
        std::memcpy(f.data(), t->data, static_cast<size_t>(n) * 4u);
    } else if (t->type == q4::T_BF16) {
        for (int64_t i = 0; i < n; ++i) {
            uint16_t b = static_cast<uint16_t>(t->data[i * 2] | (t->data[i * 2 + 1] << 8));
            f[static_cast<size_t>(i)] = q4::bf16_to_fp32(b);
        }
    } else {
        const int64_t row_w = t->ne[0], nrows = n / row_w;
        const uint64_t rb = q4::row_bytes(t->type, row_w);
        for (int64_t r = 0; r < nrows; ++r) {
            q4::dequantize_row(t->type, t->data + static_cast<uint64_t>(r) * rb,
                               f.data() + static_cast<size_t>(r) * static_cast<size_t>(row_w), row_w);
        }
    }
    std::vector<double> d(static_cast<size_t>(n));
    for (size_t i = 0; i < d.size(); ++i) d[i] = static_cast<double>(f[i]);
    return d;
}

static std::vector<float> run_hy4_gt_reference(const q4::gguf_model_file &f, const std::vector<uint32_t> &toks,
                                               const Hy4GtMutation &mut = {}) {
    const std::string p = "hy_v4_flash.";
    uint32_t NL = 0, E = 0, NFF = 0, n_dense = 0, NE = 0, NEU = 0, FFE = 0, NLAT = 0;
    uint32_t QR = 0, KL = 0, KM = 0, VM = 0, R = 0, N_SWA = 0, IH = 0, ID = 0, TOPK = 0, KP = 0, HC = 4;
    float rms_eps = 1e-5f, hc_eps = 1e-6f, hc_mag = 2.0f, w_scale = 1.0f, rbase = 1e7f, rbase_swa = 1e4f;
    bool w_norm = true;
    require(f.get(p + "block_count", NL) && f.get(p + "embedding_length", E), "gt basic");
    f.get(p + "feed_forward_length", NFF);
    f.get(p + "leading_dense_block_count", n_dense);
    f.get(p + "expert_count", NE);
    f.get(p + "expert_used_count", NEU);
    f.get(p + "expert_feed_forward_length", FFE);
    if (!f.get(p + "expert_latent_length", NLAT) || NLAT == 0) NLAT = E;
    f.get(p + "expert_weights_scale", w_scale);
    f.get(p + "expert_weights_norm", w_norm);
    f.get(p + "attention.layer_norm_rms_epsilon", rms_eps);
    f.get(p + "attention.q_lora_rank", QR);
    f.get(p + "attention.kv_lora_rank", KL);
    f.get(p + "attention.key_length_mla", KM);
    f.get(p + "attention.value_length_mla", VM);
    f.get(p + "rope.dimension_count", R);
    f.get(p + "rope.freq_base", rbase);
    f.get(p + "rope.freq_base_swa", rbase_swa);
    f.get(p + "attention.sliding_window", N_SWA);
    f.get(p + "attention.indexer.head_count", IH);
    f.get(p + "attention.indexer.key_length", ID);
    f.get(p + "attention.indexer.top_k", TOPK);
    f.get(p + "attention.indexer.kpool", KP);
    f.get(p + "hyper_connection.count", HC);
    f.get(p + "hyper_connection.epsilon", hc_eps);
    f.get(p + "hyper_connection.magnitude", hc_mag);

    std::vector<uint32_t> heads, swa, ix;
    std::vector<float> swiglu_lim;
    f.get_key_or_arr(p + "attention.head_count", heads, NL);
    f.get_arr(p + "attention.sliding_window_pattern", swa);
    f.get_arr(p + "attention.indexer.types", ix);
    f.get_key_or_arr(p + "swiglu_clamp_exp", swiglu_lim, NL);

    std::vector<int32_t> eg_layers, eg_tm;
    std::vector<uint64_t> eg_mult, eg_primes, eg_offs;
    uint32_t eg_ngram = 3, eg_heads = 2, eg_dim = 16, eg_pad_id = 0;
    const bool has_eg = f.get_arr(p + "ple.layers", eg_layers) && !eg_layers.empty();
    if (has_eg) {
        f.get(p + "ple.ngram_size", eg_ngram);
        f.get(p + "ple.heads_per_ngram", eg_heads);
        f.get(p + "embedding_length_per_layer_input", eg_dim);
        f.get_arr(p + "ple.layer_multipliers", eg_mult);
        f.get_arr(p + "ple.head_vocab_sizes", eg_primes);
        f.get_arr(p + "ple.head_offsets", eg_offs);
        f.get_arr(p + "engram.token_map", eg_tm);
        f.get(p + "engram.pad_token_id", eg_pad_id);
    }

    const double d_hc_eps = mut.drop_hc_eps ? 0.0 : static_cast<double>(hc_eps);
    const double d_hc_mag = mut.wrong_hc_mag ? 1.0 : static_cast<double>(hc_mag);
    const double d_eg_eps = mut.wrong_eg_eps ? 1e-1 : 1.1920929e-7;

    auto sigd = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    auto rmsd = [](const double *x, const double *w, size_t n, double eps, double *y) {
        double ss = 0.0;
        for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
        const double r = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
        for (size_t i = 0; i < n; ++i) y[i] = x[i] * r * (w ? w[i] : 1.0);
    };
    auto mmd = [&](const q4::gguf_tensor *t, const std::vector<double> &x, size_t rows) {
        const auto w = decode_t_d(t);
        const size_t in = static_cast<size_t>(t->ne[0]), out = static_cast<size_t>(t->ne[1]);
        std::vector<double> y(rows * out, 0.0);
        for (size_t r = 0; r < rows; ++r)
            for (size_t o = 0; o < out; ++o) {
                double s = 0.0;
                for (size_t i = 0; i < in; ++i) s += w[o * in + i] * x[r * in + i];
                y[r * out + o] = s;
            }
        return y;
    };
    auto roped = [](double &a, double &b, double pos, uint32_t pi, uint32_t rot, double base) {
        const double th = pos * std::pow(base, -2.0 * static_cast<double>(pi) / static_cast<double>(rot));
        const double cs = std::cos(th), sn = std::sin(th);
        const double x0 = a, x1 = b;
        a = x0 * cs - x1 * sn;
        b = x0 * sn + x1 * cs;
    };

    const size_t T = toks.size(), HE = static_cast<size_t>(HC) * E;
    const auto emb_all = decode_t_d(f.tensor("token_embd.weight"));
    std::vector<double> xs(T * HE, 0.0);
    for (size_t t = 0; t < T; ++t)
        for (uint32_t s = 0; s < HC; ++s)
            for (uint32_t d = 0; d < E; ++d)
                xs[(t * HC + s) * E + d] = emb_all[static_cast<size_t>(toks[t]) * E + d];

    const uint32_t NOPE = KM - R, KR = KL + R;
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string bp = "blk." + std::to_string(il) + ".";

        // Engram
        int eg_mod = -1;
        for (size_t e = 0; e < eg_layers.size(); ++e)
            if (eg_layers[e] == static_cast<int32_t>(il)) eg_mod = static_cast<int>(e);
        if (has_eg && eg_mod >= 0) {
            const uint32_t cols = (eg_ngram - 1u) * eg_heads;
            const auto ln = decode_t_d(f.tensor(bp + "engram_lookup_norm.weight"));
            const auto kvb = decode_t_d(f.tensor(bp + "engram_kv_b.weight"));
            const auto eg = decode_t_d(f.tensor(bp + "engram_gate.weight"));
            const auto hcs = decode_t_d(f.tensor(bp + "engram_hc_scale.weight"));
            const auto gam = decode_t_d(f.tensor(bp + "engram_pre_gamma.weight"));
            const uint8_t *tbl = f.tensor("per_layer_token_embd.weight")->data;
            const int32_t pad = eg_tm[eg_pad_id];
            std::vector<double> r_in(T * cols * eg_dim, 0.0), valid(T, 0.0);
            for (size_t t = 0; t < T; ++t) {
                const int64_t c0 = toks[t] < eg_tm.size() ? eg_tm[toks[t]] : -1;
                valid[t] = (c0 < 0) ? 0.0 : 1.0;
                uint64_t tk[8] = {};
                tk[0] = static_cast<uint64_t>(c0 < 0 ? pad : c0);
                for (uint32_t sft = 1; sft < eg_ngram; ++sft) {
                    const int64_t cc = (t < sft || toks[t - sft] >= eg_tm.size()) ? -1 : eg_tm[toks[t - sft]];
                    tk[sft] = static_cast<uint64_t>(cc < 0 ? pad : cc);
                }
                uint64_t roll = tk[0] * eg_mult[static_cast<size_t>(eg_mod) * eg_ngram];
                for (uint32_t oo = 1; oo < eg_ngram; ++oo) {
                    roll ^= tk[oo] * eg_mult[static_cast<size_t>(eg_mod) * eg_ngram + oo];
                    for (uint32_t h = 0; h < eg_heads; ++h) {
                        const uint32_t col = (oo - 1u) * eg_heads + h;
                        const size_t ci = static_cast<size_t>(eg_mod) * cols + col;
                        const uint64_t row = (roll % eg_primes[ci]) + eg_offs[ci];
                        std::vector<double> raw(eg_dim);
                        for (uint32_t d = 0; d < eg_dim; ++d)
                            raw[d] = static_cast<double>(q4::e4m3_to_fp32(tbl[row * eg_dim + d]));
                        std::vector<double> rn(eg_dim);
                        rmsd(raw.data(), ln.data() + static_cast<size_t>(col) * eg_dim, eg_dim, d_eg_eps, rn.data());
                        for (uint32_t d = 0; d < eg_dim; ++d)
                            r_in[(t * cols + col) * eg_dim + d] = rn[d] * valid[t];
                    }
                }
            }
            const auto kvo = mmd(f.tensor(bp + "engram_kv.weight"), r_in, T);
            for (size_t t = 0; t < T; ++t) {
                if (valid[t] == 0.0) continue;
                std::vector<double> gt(HC, 0.0);
                for (uint32_t s = 0; s < HC; ++s) {
                    double sx = 0.0, sk = 0.0, sd = 0.0;
                    for (uint32_t d = 0; d < E; ++d) {
                        const double xv = xs[(t * HC + s) * E + d];
                        const double kvv = kvo[(t * (HC + 1) + s) * E + d] + kvb[static_cast<size_t>(s) * E + d];
                        sx += xv * xv;
                        sk += kvv * kvv;
                        sd += xv * kvv * eg[static_cast<size_t>(s) * E + d];
                    }
                    const double rx = 1.0 / std::sqrt(sx / E + d_eg_eps), rk = 1.0 / std::sqrt(sk / E + d_eg_eps);
                    const double dot = sd * rx * rk / std::sqrt(static_cast<double>(E));
                    const double mag = std::sqrt(std::max(std::fabs(dot), 1e-6));
                    gt[s] = sigd(dot < 0.0 ? -mag : mag);
                }
                double sv = 0.0;
                for (uint32_t d = 0; d < E; ++d) {
                    const double vv = kvo[(t * (HC + 1) + HC) * E + d] + kvb[static_cast<size_t>(HC) * E + d];
                    sv += vv * vv;
                }
                const double rv = 1.0 / std::sqrt(sv / E + d_eg_eps);
                for (uint32_t d = 0; d < E; ++d) {
                    const double sg = (kvo[(t * (HC + 1) + HC) * E + d] + kvb[static_cast<size_t>(HC) * E + d]) * rv * gam[d];
                    for (uint32_t s = 0; s < HC; ++s) {
                        const double hs = mut.drop_eg_hcs ? 0.0 : hcs[static_cast<size_t>(s) * E + d];
                        xs[(t * HC + s) * E + d] += sg * (gt[s] + hs);
                    }
                }
            }
        }

        // hc_pre attn
        auto do_hc_pre = [&](const std::string &kind, const std::string &nw_name, std::vector<double> &out,
                             std::vector<double> &post) {
            const auto fn = decode_t_d(f.tensor(bp + "hc_" + kind + "_fn.weight"));
            const auto base = decode_t_d(f.tensor(bp + "hc_" + kind + "_base.weight"));
            const auto sc = decode_t_d(f.tensor(bp + "hc_" + kind + "_scale.weight"));
            const auto nw = decode_t_d(f.tensor(bp + nw_name));
            out.assign(T * E, 0.0);
            post.assign(T * HC, 0.0);
            for (size_t t = 0; t < T; ++t) {
                const double *xt = xs.data() + t * HE;
                double ss = 0.0;
                for (size_t i = 0; i < HE; ++i) ss += xt[i] * xt[i];
                const double r_he = 1.0 / std::sqrt(ss / static_cast<double>(HE) + rms_eps);
                std::vector<double> pre(HC), cur(E, 0.0);
                for (uint32_t s = 0; s < HC; ++s) {
                    double m0 = 0.0, m1 = 0.0;
                    for (size_t i = 0; i < HE; ++i) {
                        m0 += fn[s * HE + i] * xt[i];
                        m1 += fn[(HC + s) * HE + i] * xt[i];
                    }
                    pre[s] = sigd(m0 * r_he * sc[0] + base[s]) + d_hc_eps;
                    post[t * HC + s] = sigd(m1 * r_he * sc[1] + base[HC + s]) * d_hc_mag + d_hc_eps;
                    for (uint32_t d = 0; d < E; ++d) cur[d] += pre[s] * xt[s * E + d];
                }
                rmsd(cur.data(), nw.data(), E, rms_eps, out.data() + t * E);
            }
        };

        std::vector<double> xa, pa;
        do_hc_pre("attn", "attn_norm.weight", xa, pa);
        const uint32_t Hl = heads[il];
        const bool is_swa_l = swa[il] != 0;
        const bool has_ix_l = ix[il] != 0;
        const double rb = (is_swa_l && !mut.wrong_swa_rope_base) ? rbase_swa : rbase;

        const auto qa = mmd(f.tensor(bp + "attn_q_a.weight"), xa, T);
        const auto qan = decode_t_d(f.tensor(bp + "attn_q_a_norm.weight"));
        std::vector<double> qr(T * QR);
        for (size_t t = 0; t < T; ++t) rmsd(qa.data() + t * QR, qan.data(), QR, rms_eps, qr.data() + t * QR);
        const auto q = mmd(f.tensor(bp + "attn_q_b.weight"), qr, T);
        const auto kvr = mmd(f.tensor(bp + "attn_kv_a_mqa.weight"), xa, T);
        const auto gate_a = mmd(f.tensor(bp + "attn_gate.weight"), xa, T);
        const auto kvan = decode_t_d(f.tensor(bp + "attn_kv_a_norm.weight"));

        std::vector<double> kv_c(T * KR, 0.0);
        for (size_t t = 0; t < T; ++t) {
            rmsd(kvr.data() + t * KR, kvan.data(), KL, rms_eps, kv_c.data() + t * KR);
            for (uint32_t pr = 0; pr < R / 2; ++pr) {
                double a = kvr[t * KR + KL + 2 * pr], b = kvr[t * KR + KL + 2 * pr + 1];
                roped(a, b, static_cast<double>(t), pr, R, rb);
                kv_c[t * KR + KL + 2 * pr] = a;
                kv_c[t * KR + KL + 2 * pr + 1] = b;
            }
        }
        const auto kb = decode_t_d(f.tensor(bp + "attn_k_b.weight"));
        std::vector<double> qcat(T * Hl * KR, 0.0);
        for (size_t t = 0; t < T; ++t)
            for (uint32_t h = 0; h < Hl; ++h) {
                const double *qh = q.data() + (t * Hl + h) * KM;
                double *qch = qcat.data() + (t * Hl + h) * KR;
                const double *kbh = kb.data() + static_cast<size_t>(h) * KL * NOPE;
                for (uint32_t o = 0; o < KL; ++o) {
                    double s = 0.0;
                    for (uint32_t i = 0; i < NOPE; ++i) s += kbh[o * NOPE + i] * qh[i];
                    qch[o] = s;
                }
                for (uint32_t pr = 0; pr < R / 2; ++pr) {
                    double a = qh[NOPE + 2 * pr], b = qh[NOPE + 2 * pr + 1];
                    roped(a, b, static_cast<double>(t), pr, R, rb);
                    qch[KL + 2 * pr] = a;
                    qch[KL + 2 * pr + 1] = b;
                }
            }

        std::vector<std::vector<size_t>> keys(T);
        if (has_ix_l) {
            auto iq = mmd(f.tensor(bp + "indexer.attn_q_b.weight"), qr, T);
            for (size_t t = 0; t < T; ++t)
                for (uint32_t h = 0; h < IH; ++h)
                    for (uint32_t pr = 0; pr < R / 2; ++pr)
                        roped(iq[(t * IH + h) * ID + (ID - R) + 2 * pr],
                              iq[(t * IH + h) * ID + (ID - R) + 2 * pr + 1], static_cast<double>(t), pr, R, rb);
            const auto ik_r = mmd(f.tensor(bp + "indexer.attn_k.weight"), xa, T);
            const auto ikn = decode_t_d(f.tensor(bp + "indexer.k_norm.weight"));
            std::vector<double> ik(T * ID);
            for (size_t t = 0; t < T; ++t) rmsd(ik_r.data() + t * ID, ikn.data(), ID, rms_eps, ik.data() + t * ID);
            const auto iv = mmd(f.tensor(bp + "indexer_compressor_value.weight"), ik, T);
            const auto ig = mmd(f.tensor(bp + "indexer_compressor_gate.weight"), ik, T);
            const auto ape = decode_t_d(f.tensor(bp + "indexer_compressor_ape.weight"));
            const auto pnw = decode_t_d(f.tensor(bp + "indexer_compressor_norm.weight"));
            const size_t np = T / KP;
            std::vector<double> pooled(np * ID, 0.0);
            for (size_t g = 0; g < np; ++g) {
                std::vector<double> pv(ID, 0.0);
                for (uint32_t d = 0; d < ID; ++d) {
                    double mx = -1e300;
                    for (uint32_t k = 0; k < KP; ++k) mx = std::max(mx, ig[(g * KP + k) * ID + d] + ape[k * ID + d]);
                    double den = 0.0, num = 0.0;
                    for (uint32_t k = 0; k < KP; ++k) {
                        const double e = std::exp(ig[(g * KP + k) * ID + d] + ape[k * ID + d] - mx);
                        den += e;
                        num += e * iv[(g * KP + k) * ID + d];
                    }
                    pv[d] = num / den;
                }
                rmsd(pv.data(), pnw.data(), ID, rms_eps, pooled.data() + g * ID);
                if (!mut.drop_ix_pool_rope) {
                    for (uint32_t pr = 0; pr < R / 2; ++pr)
                        roped(pooled[g * ID + (ID - R) + 2 * pr], pooled[g * ID + (ID - R) + 2 * pr + 1],
                              static_cast<double>(g * KP), pr, R, rb);
                }
            }
            const auto wt = mmd(f.tensor(bp + "indexer.proj.weight"), xa, T);
            const double wsc = 1.0 / std::sqrt(static_cast<double>(ID * IH));
            const size_t top_p = TOPK / KP - 1u;
            for (size_t t = 0; t < T; ++t) {
                const size_t nv = t / KP;
                std::vector<size_t> pk;
                if (nv <= top_p) {
                    for (size_t g = 0; g < nv; ++g) pk.push_back(g);
                } else {
                    std::vector<std::pair<double, size_t>> sc(nv);
                    for (size_t g = 0; g < nv; ++g) {
                        double sv = 0.0;
                        for (uint32_t h = 0; h < IH; ++h) {
                            double d = 0.0;
                            for (uint32_t c = 0; c < ID; ++c) d += iq[(t * IH + h) * ID + c] * pooled[g * ID + c];
                            if (mut.drop_ix_relu || d > 0.0) sv += d * wt[t * IH + h] * wsc;
                        }
                        sc[g] = {sv, g};
                    }
                    std::stable_sort(sc.begin(), sc.end(), [](auto a, auto b) {
                        return a.first != b.first ? a.first > b.first : a.second < b.second;
                    });
                    for (size_t i = 0; i < top_p; ++i) pk.push_back(sc[i].second);
                    std::sort(pk.begin(), pk.end());
                }
                for (size_t g : pk)
                    for (uint32_t k = 0; k < KP; ++k) keys[t].push_back(g * KP + k);
                for (size_t k = 0; k <= (t % KP); ++k) keys[t].push_back(nv * KP + k);
            }
        } else {
            for (size_t t = 0; t < T; ++t) {
                const size_t lo = (N_SWA > 0 && t + 1u > N_SWA) ? (t + 1u - N_SWA) : 0u;
                for (size_t j = lo; j <= t; ++j) keys[t].push_back(j);
            }
        }

        const auto *sk_t = f.tensor(bp + "attn_sinks.weight");
        std::vector<double> sk = (sk_t && !mut.drop_sinks) ? decode_t_d(sk_t) : std::vector<double>{};
        const double asc = 1.0 / std::sqrt(static_cast<double>(KM));
        std::vector<double> o_lat(T * Hl * KL, 0.0);
        for (size_t t = 0; t < T; ++t)
            for (uint32_t h = 0; h < Hl; ++h) {
                double m = sk.empty() ? -1e300 : sk[h];
                double den = sk.empty() ? 0.0 : 1.0;
                for (size_t j : keys[t]) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < KR; ++d) dot += qcat[(t * Hl + h) * KR + d] * kv_c[j * KR + d];
                    const double s = dot * asc;
                    if (s > m) {
                        const double a = (den > 0.0) ? std::exp(m - s) : 0.0;
                        m = s;
                        den = den * a + 1.0;
                        for (uint32_t d = 0; d < KL; ++d)
                            o_lat[(t * Hl + h) * KL + d] = o_lat[(t * Hl + h) * KL + d] * a + kv_c[j * KR + d];
                    } else {
                        const double w = std::exp(s - m);
                        den += w;
                        for (uint32_t d = 0; d < KL; ++d) o_lat[(t * Hl + h) * KL + d] += w * kv_c[j * KR + d];
                    }
                }
                for (uint32_t d = 0; d < KL; ++d) o_lat[(t * Hl + h) * KL + d] /= den;
            }
        const auto vb = decode_t_d(f.tensor(bp + "attn_v_b.weight"));
        std::vector<double> ob(T * Hl * VM, 0.0);
        for (size_t t = 0; t < T; ++t)
            for (uint32_t h = 0; h < Hl; ++h) {
                const double *vbh = vb.data() + static_cast<size_t>(h) * VM * KL;
                for (uint32_t o = 0; o < VM; ++o) {
                    double s = 0.0;
                    for (uint32_t i = 0; i < KL; ++i) s += vbh[o * KL + i] * o_lat[(t * Hl + h) * KL + i];
                    ob[(t * Hl + h) * VM + o] = mut.drop_attn_gate ? s : (s * sigd(gate_a[(t * Hl + h) * VM + o]));
                }
            }
        const auto ya = mmd(f.tensor(bp + "attn_output.weight"), ob, T);
        const auto pan = decode_t_d(f.tensor(bp + "post_attention_norm.weight"));
        for (size_t t = 0; t < T; ++t) {
            std::vector<double> yn(E);
            if (mut.drop_post_attn_norm) std::copy_n(ya.data() + t * E, E, yn.data());
            else rmsd(ya.data() + t * E, pan.data(), E, rms_eps, yn.data());
            for (uint32_t s = 0; s < HC; ++s)
                for (uint32_t d = 0; d < E; ++d) xs[(t * HC + s) * E + d] += yn[d] * pa[t * HC + s];
        }

        // FFN
        std::vector<double> xf, pf;
        do_hc_pre("ffn", "ffn_norm.weight", xf, pf);
        std::vector<double> yf(T * E, 0.0);
        if (il < n_dense) {
            const auto dg = mmd(f.tensor(bp + "ffn_gate.weight"), xf, T);
            const auto du = mmd(f.tensor(bp + "ffn_up.weight"), xf, T);
            std::vector<double> dh(dg.size());
            for (size_t i = 0; i < dg.size(); ++i) dh[i] = (dg[i] * sigd(dg[i])) * du[i];
            yf = mmd(f.tensor(bp + "ffn_down.weight"), dh, T);
        } else {
            const auto rl = mmd(f.tensor(bp + "ffn_gate_inp.weight"), xf, T);
            const auto rb_v = decode_t_d(f.tensor(bp + "exp_probs_b.bias"));
            const auto lat_in = mmd(f.tensor(bp + "ffn_routed_down.weight"), xf, T);
            const auto eg_w = decode_t_d(f.tensor(bp + "ffn_gate_exps.weight"));
            const auto eu_w = decode_t_d(f.tensor(bp + "ffn_up_exps.weight"));
            const auto ed_w = decode_t_d(f.tensor(bp + "ffn_down_exps.weight"));
            const double lim = mut.drop_swiglu_clamp ? 0.0 : static_cast<double>(swiglu_lim[il]);
            std::vector<double> lat_out(T * NLAT, 0.0);
            for (size_t t = 0; t < T; ++t) {
                std::vector<std::pair<double, uint32_t>> cand(NE);
                std::vector<double> pr(NE);
                for (uint32_t e = 0; e < NE; ++e) {
                    pr[e] = sigd(rl[t * NE + e]);
                    cand[e] = {pr[e] + (mut.drop_router_bias ? 0.0 : rb_v[e]), e};
                }
                std::stable_sort(cand.begin(), cand.end(), [](auto a, auto b) {
                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                });
                double sum = 0.0;
                for (uint32_t j = 0; j < NEU; ++j) sum += pr[cand[j].second];
                const double den = w_norm ? std::max(sum, 6.103515625e-5) : 1.0;
                for (uint32_t j = 0; j < NEU; ++j) {
                    const uint32_t ex = cand[j].second;
                    const double wt = pr[ex] / den * w_scale;
                    std::vector<double> he(FFE);
                    for (uint32_t o = 0; o < FFE; ++o) {
                        double gv = 0.0, uv = 0.0;
                        for (uint32_t i = 0; i < NLAT; ++i) {
                            gv += eg_w[(static_cast<size_t>(ex) * FFE + o) * NLAT + i] * lat_in[t * NLAT + i];
                            uv += eu_w[(static_cast<size_t>(ex) * FFE + o) * NLAT + i] * lat_in[t * NLAT + i];
                        }
                        if (lim > 0.0) {
                            gv = std::min(gv, lim);
                            uv = std::max(-lim, std::min(lim, uv));
                        }
                        he[o] = (gv * sigd(gv)) * uv;
                    }
                    for (uint32_t o = 0; o < NLAT; ++o) {
                        double dv = 0.0;
                        for (uint32_t i = 0; i < FFE; ++i)
                            dv += ed_w[(static_cast<size_t>(ex) * NLAT + o) * FFE + i] * he[i];
                        lat_out[t * NLAT + o] += wt * dv;
                    }
                }
            }
            yf = mmd(f.tensor(bp + "ffn_routed_up.weight"), lat_out, T);
            const auto sg = mmd(f.tensor(bp + "ffn_gate_shexp.weight"), xf, T);
            const auto su = mmd(f.tensor(bp + "ffn_up_shexp.weight"), xf, T);
            std::vector<double> sh(sg.size());
            for (size_t i = 0; i < sg.size(); ++i) sh[i] = (sg[i] * sigd(sg[i])) * su[i];
            const auto sy = mmd(f.tensor(bp + "ffn_down_shexp.weight"), sh, T);
            for (size_t i = 0; i < yf.size(); ++i) yf[i] += sy[i];
        }
        const auto pfn = decode_t_d(f.tensor(bp + "post_ffw_norm.weight"));
        for (size_t t = 0; t < T; ++t) {
            std::vector<double> yn(E);
            rmsd(yf.data() + t * E, pfn.data(), E, rms_eps, yn.data());
            for (uint32_t s = 0; s < HC; ++s)
                for (uint32_t d = 0; d < E; ++d) xs[(t * HC + s) * E + d] += yn[d] * pf[t * HC + s];
        }
    }

    const auto hfn = decode_t_d(f.tensor("output_hc_fn.weight"));
    const auto hbase = decode_t_d(f.tensor("output_hc_base.weight"));
    const auto hsc = decode_t_d(f.tensor("output_hc_scale.weight"));
    const auto onw = decode_t_d(f.tensor("output_norm.weight"));
    const double *xt = xs.data() + (T - 1) * HE;
    double ss = 0.0;
    for (size_t i = 0; i < HE; ++i) ss += xt[i] * xt[i];
    const double r_he = 1.0 / std::sqrt(ss / static_cast<double>(HE) + rms_eps);
    std::vector<double> hcur(E, 0.0), hn(E, 0.0);
    for (uint32_t s = 0; s < HC; ++s) {
        double m = 0.0;
        for (size_t i = 0; i < HE; ++i) m += hfn[s * HE + i] * xt[i];
        const double ps = sigd(m * r_he * hsc[0] + hbase[s]) + d_hc_eps;
        for (uint32_t d = 0; d < E; ++d) hcur[d] += ps * xt[s * E + d];
    }
    rmsd(hcur.data(), onw.data(), E, rms_eps, hn.data());
    const auto ld = mmd(f.tensor("output.weight"), hn, 1);
    std::vector<float> out(ld.size());
    for (size_t i = 0; i < ld.size(); ++i) out[i] = static_cast<float>(ld[i]);
    return out;
}

// Emulated GPU kernel entry wrappers for direct Q4_GPU_EMU testing of q4k_hy4.h.
template <int NT> __global__ void emu_hy4_hc_pre(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_hc_pre_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_hy4_hc_post(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_hc_post_norm_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_hy4_engram_rows(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_engram_rows_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_hy4_engram_mix(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_engram_mix_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_hy4_ix_select(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_ix_select_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_hy4_moe_route(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_moe_route_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_hy4_swiglu(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_swiglu_clamp_body<NT>(q4_item(), lds, a);
}

void verify_prod_hy4_ground_truth_and_emu(const maya::loader::Registry &reg, const std::filesystem::path &tmp_dir) {
    // 1. Build 4-layer production hy_v4_flash GGUF exercising ALL real features:
    //    blk.0 Dense + Indexed MLA, blk.1 MoE + Engram + Indexed MLA,
    //    blk.2 MoE + SWA MLA (2x heads), blk.3 MoE + SWA MLA.
    const uint32_t NL = 4, E = 64, V = 64, NFF = 128, NE = 8, NEU = 2, FFE = 64, NLAT = 32, SFF = 64;
    const uint32_t QR = 32, KL = 32, KM = 24, VM = 16, R = 8, NOPE = KM - R, KR = KL + R;
    const uint32_t IH = 4, ID = 16, KP = 2, TOPK = 4, N_SWA = 4, HC = 4;
    const uint32_t EG_NGRAM = 3, EG_HEADS = 2, EG_COLS = 4, EG_DIM = 16, EG_ROWS = 128;
    const std::vector<uint32_t> heads = {4, 4, 8, 8};
    const std::vector<uint8_t> swa = {0, 0, 1, 1};
    const std::vector<uint8_t> ix = {1, 1, 0, 0};

    KvWriter kv;
    kv.str("general.architecture", "hy_v4_flash");
    kv.u32("hy_v4_flash.block_count", NL);
    kv.u32("hy_v4_flash.context_length", 1024);
    kv.u32("hy_v4_flash.embedding_length", E);
    kv.u32("hy_v4_flash.vocab_size", V);
    kv.u32("hy_v4_flash.feed_forward_length", NFF);
    kv.u32("hy_v4_flash.leading_dense_block_count", 1);
    kv.u32("hy_v4_flash.expert_count", NE);
    kv.u32("hy_v4_flash.expert_used_count", NEU);
    kv.u32("hy_v4_flash.expert_feed_forward_length", FFE);
    kv.u32("hy_v4_flash.expert_shared_count", 1);
    kv.u32("hy_v4_flash.expert_latent_length", NLAT);
    kv.f32("hy_v4_flash.expert_weights_scale", 3.998f);
    kv.bool_val("hy_v4_flash.expert_weights_norm", true);
    kv.u32("hy_v4_flash.expert_gating_func", 2);
    kv.f32_array("hy_v4_flash.swiglu_clamp_exp", {0.25f, 0.25f, 0.25f, 0.25f});  // small clamp so mutation triggers!
    kv.f32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.u32("hy_v4_flash.attention.q_lora_rank", QR);
    kv.u32("hy_v4_flash.attention.kv_lora_rank", KL);
    kv.u32("hy_v4_flash.attention.key_length_mla", KM);
    kv.u32("hy_v4_flash.attention.value_length_mla", VM);
    kv.u32("hy_v4_flash.rope.dimension_count", R);
    kv.f32("hy_v4_flash.rope.freq_base", 10000000.0f);
    kv.f32("hy_v4_flash.rope.freq_base_swa", 10000.0f);
    kv.u32("hy_v4_flash.attention.sliding_window", N_SWA);
    kv.u32_array("hy_v4_flash.attention.head_count", heads);
    kv.u32("hy_v4_flash.attention.head_count_kv", 1);
    kv.bool_array("hy_v4_flash.attention.sliding_window_pattern", swa);
    kv.bool_array("hy_v4_flash.attention.indexer.types", ix);
    kv.u32("hy_v4_flash.attention.indexer.head_count", IH);
    kv.u32("hy_v4_flash.attention.indexer.key_length", ID);
    kv.u32("hy_v4_flash.attention.indexer.top_k", TOPK);
    kv.u32("hy_v4_flash.attention.indexer.kpool", KP);
    kv.bool_val("hy_v4_flash.attention.indexer.kpool_select_tail", true);
    kv.u32("hy_v4_flash.hyper_connection.count", HC);
    kv.f32("hy_v4_flash.hyper_connection.epsilon", 0.05f);  // large enough for mutation check
    kv.f32("hy_v4_flash.hyper_connection.magnitude", 2.0f);
    kv.i32_array("hy_v4_flash.ple.layers", {1});
    kv.u32("hy_v4_flash.ple.ngram_size", EG_NGRAM);
    kv.u32("hy_v4_flash.ple.heads_per_ngram", EG_HEADS);
    kv.u32("hy_v4_flash.embedding_length_per_layer_input", EG_DIM);
    kv.u64_array("hy_v4_flash.ple.layer_multipliers", {1315423911ull, 2654435761ull, 2246822519ull});
    kv.u64_array("hy_v4_flash.ple.head_vocab_sizes", {29ull, 31ull, 29ull, 31ull});
    kv.u64_array("hy_v4_flash.ple.head_offsets", {0ull, 32ull, 64ull, 96ull});
    std::vector<int32_t> tm(V);
    for (uint32_t i = 0; i < V; ++i) tm[i] = (i == 0) ? -1 : static_cast<int32_t>(i);  // token 0 dead!
    kv.i32_array("hy_v4_flash.engram.token_map", tm);
    kv.u32("hy_v4_flash.engram.pad_token_id", 1);

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("token_embd.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("output.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("output_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_fn.weight", {HC * E, HC}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_base.weight", {HC}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_scale.weight", {1}, q4::T_F32));
    // F8_E4M3 Engram table
    {
        TensorDef pt;
        pt.name = "per_layer_token_embd.weight";
        pt.ne = {EG_DIM, EG_ROWS};
        pt.type = q4::T_F8_E4M3;
        pt.bytes.resize(static_cast<size_t>(EG_DIM) * EG_ROWS);
        for (size_t i = 0; i < pt.bytes.size(); ++i) {
            pt.bytes[i] = q4::fp32_to_e4m3(static_cast<float>(0.8 * unit_of(0x4547ull, i)));
        }
        ts.push_back(std::move(pt));
    }
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t Hl = heads[il];
        ts.push_back(make_tensor(p + "hc_attn_fn.weight", {HC * E, 2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_base.weight", {2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_scale.weight", {2}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "post_attention_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_fn.weight", {HC * E, 2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_base.weight", {2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_scale.weight", {2}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "post_ffw_norm.weight", {E}, q4::T_F32));

        ts.push_back(make_tensor(p + "attn_q_a.weight", {E, QR}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_q_a_norm.weight", {QR}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_q_b.weight", {QR, Hl * KM}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_kv_a_mqa.weight", {E, KR}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_kv_a_norm.weight", {KL}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_k_b.weight", {NOPE, KL, Hl}, q4::T_BF16));
        ts.push_back(make_tensor(p + "attn_v_b.weight", {KL, VM, Hl}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_gate.weight", {E, Hl * VM}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_sinks.weight", {Hl}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_output.weight", {Hl * VM, E}, q4::T_Q8_0));

        if (ix[il]) {
            ts.push_back(make_tensor(p + "indexer.attn_k.weight", {E, ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.k_norm.weight", {ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.attn_q_b.weight", {QR, IH * ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.proj.weight", {E, IH}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_value.weight", {ID, ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_gate.weight", {ID, ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_ape.weight", {ID, KP}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_norm.weight", {ID}, q4::T_F32));
        }
        if (il == 1) {
            ts.push_back(make_tensor(p + "engram_kv.weight", {EG_COLS * EG_DIM, (HC + 1) * E}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "engram_kv_b.weight", {E, HC + 1}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_gate.weight", {E, HC}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_lookup_norm.weight", {EG_DIM, EG_COLS}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_hc_scale.weight", {E, HC}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_pre_gamma.weight", {E}, q4::T_F32));
        }
        if (il == 0) {
            ts.push_back(make_tensor(p + "ffn_gate.weight", {E, NFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up.weight", {E, NFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down.weight", {NFF, E}, q4::T_Q8_0));
        } else {
            ts.push_back(make_tensor(p + "ffn_gate_inp.weight", {E, NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "exp_probs_b.bias", {NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_routed_down.weight", {E, NLAT}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_routed_up.weight", {NLAT, E}, q4::T_Q8_0));
            // Scale expert weights up slightly so SwiGLU clamp=0.25 actually activates!
            auto mk_exp = [&](const std::string &nm, const std::vector<int64_t> &ne) {
                TensorDef t = make_tensor(nm, ne, q4::T_F32);
                float *fp = reinterpret_cast<float *>(t.bytes.data());
                for (size_t i = 0; i < t.bytes.size() / 4; ++i) fp[i] *= 8.0f;
                return t;
            };
            ts.push_back(mk_exp(p + "ffn_gate_exps.weight", {NLAT, FFE, NE}));
            ts.push_back(mk_exp(p + "ffn_up_exps.weight", {NLAT, FFE, NE}));
            ts.push_back(make_tensor(p + "ffn_down_exps.weight", {FFE, NLAT, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_gate_shexp.weight", {E, SFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up_shexp.weight", {E, SFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down_shexp.weight", {SFF, E}, q4::T_Q8_0));
        }
    }

    const std::filesystem::path gguf_path = tmp_dir / "hy4_prod_gt.gguf";
    write_gguf(gguf_path.string(), kv, ts);

    auto src = maya::loader::gguf_source::open(gguf_path.string());
    auto files = maya::loader::make_model_files(*src);
    const auto geom = maya::loader::read_geometry(*src);
    maya_file_view fv{sizeof fv, "gguf", src->architecture().c_str(), nullptr, nullptr};
    const maya::loader::Module mod = reg.select(fv);
    require(mod && std::strcmp(mod->id, "hy4") == 0, "prod hy_v4_flash picked by hy4 module");
    auto inst = maya::loader::create(mod, nullptr, &files->files);
    maya::loader::role_binder binder(*src, NL);
    require(binder.bind(mod, inst.get(), geom) == 0, "prod hy_v4_flash bind: " + binder.error());
    require(binder.bound_slot_count() == ts.size(),
            "prod hy_v4_flash 100% tensor coverage (" + std::to_string(binder.bound_slot_count()) + "/" +
                std::to_string(ts.size()) + ")");

    // Prefill(6) + 3 decode steps (includes dead token 0, sparse indexer pools > top_pools=1, SWA window eviction > 4).
    const std::vector<uint32_t> seq = {0u, 5u, 11u, 17u, 23u, 29u, 37u, 41u, 53u};
    maya::e2e::cpu_model m_full(mod, inst.get(), *src, binder, NL, geom);
    const auto cpu_full = m_full.forward(seq.data(), static_cast<uint32_t>(seq.size()));
    const auto gt_full = run_hy4_gt_reference(src->file(), seq);
    const float gt_diff = max_abs_diff(cpu_full, gt_full);
    require(gt_diff < 1e-4f, "prod hy4 CPU matches double GT reference (diff=" + std::to_string(gt_diff) + ")");

    // Chunked prefill + autoregressive decode parity.
    maya::e2e::cpu_model m_inc(mod, inst.get(), *src, binder, NL, geom);
    m_inc.forward(seq.data(), 6u);
    std::vector<float> cpu_inc;
    for (size_t i = 6; i < seq.size(); ++i) cpu_inc = m_inc.forward(&seq[i], 1u);
    const float inc_diff = max_abs_diff(cpu_full, cpu_inc);
    require(inc_diff < 1e-4f, "prod hy4 prefill+decode matches full prefill (diff=" + std::to_string(inc_diff) + ")");

    // 12 single-bug mutation checks (each MUST produce a detectable logit delta > 1e-4).
    auto check_mut = [&](const char *name, Hy4GtMutation m) {
        const auto bad = run_hy4_gt_reference(src->file(), seq, m);
        const float d = max_abs_diff(gt_full, bad);
        require(d > 1e-4f, std::string("mutation not detected: ") + name + " (diff=" + std::to_string(d) + ")");
    };
    { Hy4GtMutation m; m.drop_hc_eps = true; check_mut("drop_hc_eps", m); }
    { Hy4GtMutation m; m.wrong_hc_mag = true; check_mut("wrong_hc_mag", m); }
    { Hy4GtMutation m; m.drop_post_attn_norm = true; check_mut("drop_post_attn_norm", m); }
    { Hy4GtMutation m; m.wrong_eg_eps = true; check_mut("wrong_eg_eps", m); }
    { Hy4GtMutation m; m.drop_eg_hcs = true; check_mut("drop_eg_hcs", m); }
    { Hy4GtMutation m; m.wrong_swa_rope_base = true; check_mut("wrong_swa_rope_base", m); }
    { Hy4GtMutation m; m.drop_sinks = true; check_mut("drop_sinks", m); }
    { Hy4GtMutation m; m.drop_attn_gate = true; check_mut("drop_attn_gate", m); }
    { Hy4GtMutation m; m.drop_ix_pool_rope = true; check_mut("drop_ix_pool_rope", m); }
    { Hy4GtMutation m; m.drop_ix_relu = true; check_mut("drop_ix_relu", m); }
    { Hy4GtMutation m; m.drop_router_bias = true; check_mut("drop_router_bias", m); }
    { Hy4GtMutation m; m.drop_swiglu_clamp = true; check_mut("drop_swiglu_clamp", m); }

    // 2. Direct Q4_GPU_EMU kernel parity + NaN/bounds safety checks on q4k_hy4.h.
    {
        // SwiGLU clamp kernel check
        std::vector<float> g_in = {12.0f, -2.0f, 3.0f, 15.0f}, u_in = {15.0f, -15.0f, 4.0f, -20.0f}, out(4, 0.0f);
        q4a_hy4 a{};
        a.T = 1; a.E = 4; a.clamp_limit = 10.0f; a.x = g_in.data(); a.x2 = u_in.data(); a.out = out.data();
        Q4_LAUNCH((&emu_hy4_swiglu<64>), dim3(1), dim3(64), 0u, nullptr, a);
        for (int i = 0; i < 4; ++i) {
            const float gv = std::min(g_in[i], 10.0f);
            const float uv = std::max(-10.0f, std::min(10.0f, u_in[i]));
            const float ref = (gv / (1.0f + std::exp(-gv))) * uv;
            require(std::fabs(out[i] - ref) < 1e-5f, "emu swiglu_clamp mismatch");
        }
    }
    {
        // NaN-safe MoE router with top_k=20 (> 16) and NaN logits/bias
        const int NE_t = 32, K_t = 20;
        std::vector<float> logits(NE_t, 0.1f), bias(NE_t, 0.0f), wts(K_t, -1.0f);
        std::vector<int32_t> sel(K_t, -1);
        logits[3] = std::numeric_limits<float>::quiet_NaN();
        bias[7] = std::numeric_limits<float>::quiet_NaN();
        logits[5] = 2.0f;
        logits[12] = 2.0f;  // tie with 5 -> lower index 5 must come first
        q4a_hy4 a{};
        a.T = 1; a.n_expert = NE_t; a.top_k = K_t; a.norm_w = 1; a.routed_scale = 3.998f;
        a.x = logits.data(); a.w = bias.data(); a.sel_idx = sel.data(); a.out = wts.data();
        size_t lds = q4a_lds_step(0u, 64u * sizeof(float));
        lds = q4a_lds_step(lds, 64u * sizeof(float));
        lds = q4a_lds_step(lds, 64u * sizeof(int32_t));
        lds = q4a_lds_step(lds, static_cast<size_t>(K_t) * sizeof(int32_t));
        lds = q4a_lds_step(lds, static_cast<size_t>(K_t) * sizeof(float));
        Q4_LAUNCH((&emu_hy4_moe_route<64>), dim3(1), dim3(64), lds, nullptr, a);
        require(sel[0] == 5 && sel[1] == 12, "emu moe_route tie-break lower index");
        for (int i = 0; i < K_t; ++i) {
            require(sel[i] >= 0 && sel[i] < NE_t && std::isfinite(wts[i]), "emu moe_route NaN-safe bounds");
        }
    }
    {
        // NaN-safe ix_select tie-break + ascending order + tail expansion
        std::vector<float> sc = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.5f, 2.5f, 0.5f};
        std::vector<int32_t> idx(16, -1), nk(1, 0);
        q4a_hy4 a{};
        a.T = 1; a.KPOOL = 4; a.n_pools = 5; a.top_pools = 2; a.ldk = 16; a.pos0 = 22;  // nv=5, tail=3 (20,21,22)
        a.scores = sc.data(); a.sel_idx = idx.data(); a.sel_nk = nk.data();
        const size_t ix_lds = q4a_lds_step(0u, 64u * (sizeof(float) + sizeof(int32_t)));
        Q4_LAUNCH((&emu_hy4_ix_select<64>), dim3(1), dim3(64), ix_lds, nullptr, a);
        require(nk[0] == 11, "emu ix_select nk = 2*4 + 3 = 11");
        // Pools 2 and 3 selected (scores 2.5), expanded ascending: 8..11, 12..15, then tail 20,21,22.
        const int32_t exp[11] = {8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22};
        for (int i = 0; i < 11; ++i) require(idx[i] == exp[i], "emu ix_select exact order");
    }
    {
        // Engram rows + mix EMU kernel check (valid=1 vs valid=0 skip)
        const int cols = 2, hd = 16, E_t = 16, HC_t = 4;
        std::vector<uint8_t> raw(2 * cols * hd);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = q4::fp32_to_e4m3(0.25f * static_cast<float>((i % 7) + 1));
        std::vector<float> valid = {1.0f, 0.0f};
        std::vector<float> ln(cols * hd, 1.0f), r_out(2 * cols * hd, 99.0f);
        q4a_hy4 a{};
        a.T = 2; a.cols = cols; a.eg_dim = hd; a.eg_eps = 1.1920929e-7f;
        a.raw_u8 = raw.data(); a.x = valid.data(); a.w = ln.data(); a.out = r_out.data();
        const size_t red = q4a_lds_step(0u, Q4_RED_FLOATS(64) * sizeof(float));
        Q4_LAUNCH((&emu_hy4_engram_rows<64>), dim3(cols, 2), dim3(64), red, nullptr, a);
        for (int i = 0; i < cols * hd; ++i) {
            require(std::isfinite(r_out[i]) && r_out[i] != 0.0f, "emu engram_rows valid=1 nonzero");
            require(r_out[cols * hd + i] == 0.0f, "emu engram_rows valid=0 zeroed");
        }
        std::vector<float> x_st(2 * HC_t * E_t, 0.5f), kvo(2 * (HC_t + 1) * E_t, 0.3f);
        std::vector<float> kvb((HC_t + 1) * E_t, 0.1f), eg(HC_t * E_t, 1.0f), hcs(HC_t * E_t, 0.2f), gam(E_t, 1.0f);
        q4a_hy4 m{};
        m.T = 2; m.E = E_t; m.HC = HC_t; m.eg_eps = 1.1920929e-7f;
        m.x = kvo.data(); m.x2 = kvb.data(); m.x3 = eg.data(); m.x4 = hcs.data(); m.x5 = valid.data(); m.w = gam.data();
        m.out = x_st.data();
        Q4_LAUNCH((&emu_hy4_engram_mix<64>), dim3(2), dim3(64), q4a_lds_step(red, 8u * sizeof(float)), nullptr, m);
        require(x_st[0] != 0.5f, "emu engram_mix updates valid=1");
        require(x_st[HC_t * E_t] == 0.5f, "emu engram_mix skips valid=0");
    }

    // 3. Real 42-layer Hy4-Flash-Maya-XS schema coverage check (exact 1,380 tensors!).
    {
        struct SchemaCtx {
            uint32_t nl = 42;
            uint32_t heads[42];
            uint8_t swa[42];
            uint8_t ix[42];
            uint32_t eg_layers[4] = {1, 11, 21, 31};
            std::vector<std::string> bound;
            SchemaCtx() {
                for (uint32_t i = 0; i < 42; ++i) {
                    const bool is_ix = (i == 0 || (i >= 1 && (i - 1) % 4 == 0));
                    ix[i] = is_ix ? 1u : 0u;
                    swa[i] = is_ix ? 0u : 1u;
                    heads[i] = is_ix ? 32u : 64u;
                }
            }
        } sc;
        maya_gguf_view gv{};
        gv.struct_size = sizeof gv;
        gv.format = "gguf";
        gv.architecture = "hy_v4_flash";
        gv.context = &sc;
        gv.meta_u64 = [](const void *, const char *key, uint64_t *out) -> int {
            static const std::map<std::string, uint64_t> m = {
                {"hy_v4_flash.block_count", 42},
                {"hy_v4_flash.embedding_length", 3072},
                {"hy_v4_flash.vocab_size", 120832},
                {"hy_v4_flash.feed_forward_length", 13824},
                {"hy_v4_flash.leading_dense_block_count", 1},
                {"hy_v4_flash.expert_count", 512},
                {"hy_v4_flash.expert_used_count", 16},
                {"hy_v4_flash.expert_feed_forward_length", 1536},
                {"hy_v4_flash.expert_shared_count", 1},
                {"hy_v4_flash.expert_latent_length", 1536},
                {"hy_v4_flash.attention.q_lora_rank", 1024},
                {"hy_v4_flash.attention.kv_lora_rank", 512},
                {"hy_v4_flash.attention.key_length_mla", 256},
                {"hy_v4_flash.attention.value_length_mla", 256},
                {"hy_v4_flash.rope.dimension_count", 64},
                {"hy_v4_flash.attention.sliding_window", 512},
                {"hy_v4_flash.attention.indexer.head_count", 16},
                {"hy_v4_flash.attention.indexer.key_length", 128},
                {"hy_v4_flash.attention.indexer.top_k", 2048},
                {"hy_v4_flash.attention.indexer.kpool", 4},
                {"hy_v4_flash.hyper_connection.count", 4},
                {"hy_v4_flash.ple.ngram_size", 3},
                {"hy_v4_flash.ple.heads_per_ngram", 8},
                {"hy_v4_flash.embedding_length_per_layer_input", 96},
            };
            auto it = m.find(key);
            if (it == m.end()) return 0;
            *out = it->second;
            return 1;
        };
        gv.meta_array = [](const void *ctx, const char *key, uint64_t *out, uint32_t cap, uint32_t *cnt) -> int {
            const auto &s = *static_cast<const SchemaCtx *>(ctx);
            const std::string k(key);
            if (k == "hy_v4_flash.attention.head_count") {
                *cnt = 42;
                if (out) for (uint32_t i = 0; i < std::min(cap, 42u); ++i) out[i] = s.heads[i];
                return 1;
            }
            if (k == "hy_v4_flash.attention.sliding_window_pattern") {
                *cnt = 42;
                if (out) for (uint32_t i = 0; i < std::min(cap, 42u); ++i) out[i] = s.swa[i];
                return 1;
            }
            if (k == "hy_v4_flash.attention.indexer.types") {
                *cnt = 42;
                if (out) for (uint32_t i = 0; i < std::min(cap, 42u); ++i) out[i] = s.ix[i];
                return 1;
            }
            if (k == "hy_v4_flash.ple.layers") {
                *cnt = 4;
                if (out) for (uint32_t i = 0; i < std::min(cap, 4u); ++i) out[i] = s.eg_layers[i];
                return 1;
            }
            return 0;
        };
        gv.tensor = [](const void *, const char *name, maya_gguf_tensor *info) -> int {
            const std::string n(name);
            if (n == "blk.0.hc_attn_fn.weight" || n == "blk.0.ffn_gate.weight") {
                info->n_dims = 2;
                info->ne[0] = 3072;
                info->ne[1] = 13824;
                return 1;
            }
            if (n == "per_layer_token_embd.weight") {
                info->n_dims = 2;
                info->ne[0] = 96;
                info->ne[1] = 660006416ll;
                return 1;
            }
            return 0;
        };
        std::vector<uint8_t> zeros(42, 0);
        maya_model_files mf{};
        mf.struct_size = sizeof mf;
        mf.n_layer = 42;
        mf.is_recr = zeros.data();
        mf.is_ple = zeros.data();
        mf.gguf = &gv;
        auto inst42 = maya::loader::create(mod, nullptr, &mf);
        maya_binder b{};
        b.struct_size = sizeof b;
        b.required = 1;
        b.context = &sc;
        b.tensor = [](void *ctx, uint32_t, const char *name, const int64_t *, size_t, int, int) -> int {
            static_cast<SchemaCtx *>(ctx)->bound.emplace_back(name);
            return 1;
        };
        for (uint32_t il = 0; il < 42; ++il) {
            b.layer = il;
            require(mod->bind(inst42.get(), &b) == 0, "42-layer Hy4-Flash-Maya-XS schema bind layer " + std::to_string(il));
        }
        require(sc.bound.size() == 1380u,
                "42-layer Hy4-Flash-Maya-XS exact tensor count expected 1380, got " + std::to_string(sc.bound.size()));
    }
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    int pid_tag = 0;
    const auto uniq = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
                      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&pid_tag));
    const fs::path tmp_dir = fs::temp_directory_path() / ("maya_w3_hy4_cpu_test_" + std::to_string(uniq));
    fs::create_directories(tmp_dir);
    const std::string gguf_path = build_hy4_gguf((tmp_dir / "hy4_real.gguf").string());
    const std::string engram_path = make_engram_side_file((tmp_dir / "hy4.engram.bin").string(), 64, 64, false);
    const std::string engram_zero_path = make_engram_side_file((tmp_dir / "hy4_zero.engram.bin").string(), 64, 64, true);

    try {
        {
            maya::loader::Registry reg = maya::loader::builtin_registry({});
        auto src = maya::loader::gguf_source::open(gguf_path);
        auto files = maya::loader::make_model_files(*src);
        maya_file_view view{sizeof view, "gguf", src->architecture().c_str(), nullptr, nullptr};
        const maya::loader::Module mod = reg.select(view);
        require(mod && std::strcmp(mod->id, "hy4") == 0, "selected builtin hy4 module");

        auto inst = maya::loader::create(mod, nullptr, &files->files);
        const maya::loader::geometry_values geom = maya::loader::read_geometry(*src);
        require(geom.n_embd == 64 && geom.n_expert == 512 && geom.hc_mult == 4,
                "hy4 geometry matches real GGUF");

        maya::loader::role_binder binder(*src, 6);
        require(binder.bind(mod, inst.get(), geom) == 0, "bind succeeded: " + binder.error());

        // 1. Probe, info keys, uneven TP + exact host AR, and drafter room invariance.
        verify_probe_and_info(mod, inst.get());
        verify_uneven_tp_host_ar(mod, inst.get());

        // 2. Multi-layer prefill + decode consistency vs full prefill.
        const std::vector<uint32_t> all_toks = {1, 5, 11, 23, 31, 42, 7, 19, 53};
        maya::e2e::cpu_model m_full(mod, inst.get(), *src, binder, 6, geom);
        const std::vector<float> full_last = m_full.forward(all_toks.data(), static_cast<uint32_t>(all_toks.size()));
        require(full_last.size() == 64, "full forward returns vocab logits");

        maya::e2e::cpu_model m_inc(mod, inst.get(), *src, binder, 6, geom);
        m_inc.forward(all_toks.data(), 6);
        std::vector<float> inc_last;
        for (size_t i = 6; i < all_toks.size(); ++i) inc_last = m_inc.forward(&all_toks[i], 1);
        const float inc_diff = max_abs_diff(full_last, inc_last);
        require(inc_diff < 1e-4f, "prefill + decode matches full prefill (diff=" + std::to_string(inc_diff) + ")");

        // 3. DFly2 drafter hook & captured layer taps.
        verify_dfly2_drafter(mod, m_inc, inc_last);

        // 4. KV ring streaming + SSD spill reload parity (FP16 and FP8).
        verify_kv_ring_spill_parity(mod, inst.get(), *src, binder, geom, MAYA_KV_F16, "FP16");
        verify_kv_ring_spill_parity(mod, inst.get(), *src, binder, geom, MAYA_KV_FP8, "FP8");

        // 5. Bounded direct-I/O Engram side-table reads from disk.
        maya::side::table_desc desc{};
        desc.struct_size = sizeof desc;
        desc.kind = 2;  // Engram
        desc.type = maya::side::row_mxfp8;
        desc.rows = 64;
        desc.values = 64;
        desc.encoded = static_cast<uint32_t>(maya::side::row_bytes(maya::side::row_mxfp8, 64));
        desc.scale = 1.0f;
        desc.flags = 1u;  // request direct I/O
        const uint64_t bounded_cache = static_cast<uint64_t>(desc.encoded) * 4ull;  // 4 of 64 rows (< 7% of table)

        std::string err;
        auto engram_reader = maya::side::open_file(engram_path.c_str(), desc, bounded_cache, true, &err);
        require(engram_reader != nullptr && err.empty(), "open engram side file: " + err);
        auto zero_reader = maya::side::open_file(engram_zero_path.c_str(), desc, bounded_cache, true, &err);
        require(zero_reader != nullptr && err.empty(), "open zero engram side file: " + err);

        maya::e2e::cpu_model m_eng(mod, inst.get(), *src, binder, 6, geom);
        m_eng.attach_side_table(engram_reader.get());
        const std::vector<float> eng_out = m_eng.forward(all_toks.data(), 6);
        const auto est = engram_reader->stats();
        require(est.rows_read > 0, "engram direct-I/O reader read rows from disk");
        require(engram_reader->resident_bytes() <= engram_reader->budget_bytes(), "engram cache stays within budget");
        require(engram_reader->check().empty(), "engram reader invariants hold");

        maya::e2e::cpu_model m_zero(mod, inst.get(), *src, binder, 6, geom);
        m_zero.attach_side_table(zero_reader.get());
        const std::vector<float> zero_out = m_zero.forward(all_toks.data(), 6);
        const float eng_delta = max_abs_diff(eng_out, zero_out);
        require(eng_delta > 1e-4f, "engram direct-I/O rows affect forward logits (delta=" + std::to_string(eng_delta) + ")");
        }

        // 6. Production hy_v4_flash ground-truth, 12 mutation checks, Q4_GPU_EMU safety, and 42L 1380-tensor schema check.
        verify_prod_hy4_ground_truth_and_emu(maya::loader::builtin_registry({}), tmp_dir);

        fs::remove_all(tmp_dir);
        std::cout << "test_w3_hy4_cpu: PASS (legacy W3 + prod hy_v4_flash GT/12-mutations/EMU/42L-1380-schema)\n";
        return 0;
    } catch (const std::exception &e) {
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        std::cerr << e.what() << '\n';
        return 1;
    }
}
