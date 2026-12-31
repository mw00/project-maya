// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
//
// Wave W2 (Ling-3.2-air) CPU end-to-end multi-layer reference test:
// - Real GGUF tensor-name map: KDA linear attention + MLA latent attention
// - Mixed gate/up expert quant types per layer (Q8_0+F16, Q4_0+BF16, F16+Q8_0, F8_E4M3+F32, Q5_0+Q8_0)
// - Post-SiLU clamp epilogue (MAYA_EPI_SWIGLU_CLAMP) sensitivity and reference bounds
// - GPU vision memory lending (VLEND / VRECLAIM) state transitions and bit-identical tiled encode
// - Prefill + decode KDA/MLA numerical consistency

#include "include/maya/core_blocks.h"
#include "include/maya/model_recipe.h"
#include "include/maya/module_hooks.h"
#include "include/maya/vision_lend.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/exec/cpu_model.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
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

extern "C" const maya_module_v1 *q4_test_fixture_ling_entry(uint32_t);

namespace {

void require(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("W2 ling CPU test failed: " + what);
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
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x77112233ull);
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

TensorDef make_tensor(const std::string &name, const std::vector<int64_t> &ne, uint32_t type = q4::T_F32,
                      double gain = 0.5) {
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
        if (ne.size() == 1) {
            vals[static_cast<size_t>(i)] =
                name.find("norm") != std::string::npos ? static_cast<float>(1.0 + 0.04 * u)
                                                       : static_cast<float>(0.08 * u);
        } else {
            vals[static_cast<size_t>(i)] = static_cast<float>(gain / std::sqrt(in) * u);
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
    void put_f32(float v) { uint32_t bits; std::memcpy(&bits, &v, 4); put_u32(bits); }
    void put_str(const std::string &s) { put_u64(s.size()); bytes.insert(bytes.end(), s.begin(), s.end()); }
    void key(const std::string &k) { put_str(k); }
    void u32(const std::string &k, uint32_t v) { key(k); put_u32(4); put_u32(v); ++count; }
    void f32(const std::string &k, float v) { key(k); put_u32(6); put_f32(v); ++count; }
    void str(const std::string &k, const std::string &v) { key(k); put_u32(8); put_str(v); ++count; }
    void bool_array(const std::string &k, const std::vector<uint8_t> &values) {
        key(k);
        put_u32(9);
        put_u32(7);
        put_u64(values.size());
        for (uint8_t v : values) bytes.push_back(v ? 1 : 0);
        ++count;
    }
};

std::vector<uint8_t> make_gguf(const KvWriter &kv, const std::vector<TensorDef> &tensors, uint64_t align = 32) {
    KvWriter k = kv;
    k.u32("general.alignment", static_cast<uint32_t>(align));
    std::vector<uint8_t> out;
    auto put_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    auto put_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    put_u32(0x46554747u);
    put_u32(3);
    put_u64(tensors.size());
    put_u64(k.count);
    out.insert(out.end(), k.bytes.begin(), k.bytes.end());
    uint64_t offset = 0;
    for (const TensorDef &t : tensors) {
        put_u64(t.name.size());
        out.insert(out.end(), t.name.begin(), t.name.end());
        put_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) put_u64(static_cast<uint64_t>(d));
        put_u32(t.type);
        put_u64(offset);
        offset += (t.bytes.size() + align - 1) / align * align;
    }
    while (out.size() % align) out.push_back(0);
    for (const TensorDef &t : tensors) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % align) out.push_back(0);
    }
    return out;
}

void write_bytes(const std::string &path, const std::vector<uint8_t> &bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!f) throw std::runtime_error("short write " + path);
}

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        const uint64_t salt = static_cast<uint64_t>(std::rand()) ^
                              static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this));
        path = std::filesystem::temp_directory_path() / ("maya_w2_ling_" + std::to_string(salt));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string file(const std::string &name) const { return (path / name).string(); }
};

void check_vlend_vreclaim_transitions(const maya::loader::Module &mod) {
    require(mod->vision != nullptr && mod->vision->struct_size >= sizeof(maya_vision_hooks_v1), "vision hooks present");
    require(mod->vision->lending_mode == 1, "W2 GPU vision lending mode enabled");
    require(mod->vision->patch == 14 && mod->vision->merge == 2, "vision patch/merge");

    maya::vision::model_shape shape{};
    shape.n_embd = 64;
    shape.patch = mod->vision->patch;
    shape.merge = mod->vision->merge;
    shape.bytes_per_row = 512;

    maya::vision::lend_config lcfg{};
    lcfg.device_index = 0;
    lcfg.device_free_bytes = 65536;
    lcfg.engine_reserve_bytes = 8192;
    lcfg.max_lend_bytes = 16384;

    maya::vision::VisionRuntime vrt(0, shape, lcfg);
    const uint32_t W = shape.patch * shape.merge * 3;  // 84 -> 3x3 = 9 rows
    const uint32_t H = shape.patch * shape.merge * 3;
    std::vector<uint8_t> rgb(static_cast<size_t>(W) * H * 3);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>((i * 53u + 19u) & 0xffu);
    maya::vision::image_view img{W, H, W * 3, rgb.data()};

    // State 0: before VLEND, encode must refuse cleanly (rc == 1).
    maya::vision::vision_rows rows_full, rows_tiled;
    std::string err;
    require(vrt.lender().lent_bytes() == 0 && vrt.generation() == 0, "initial VLEND state zero");
    require(vrt.encode(img, 4, rows_full, &err) == 1, "encode refused before VLEND");

    // State 1: VLEND full budget -> single-chunk encode succeeds.
    const uint64_t full_need = vrt.bytes_needed(W, H);
    require(vrt.vlend(full_need) == full_need, "VLEND full budget");
    require(vrt.generation() == 1 && vrt.lender().total_lends() == 1, "VLEND increments generation");
    require(vrt.encode(img, 4, rows_full, &err) == 0, "full encode after VLEND: " + err);
    require(vrt.encode_chunks() == 1 && vrt.cached_bytes() > 0, "1-chunk encode populates cache");
    require(rows_full.nx == 3 && rows_full.ny == 3 && rows_full.embd.size() == 9u * 64u, "full vision shape");

    // State 2: partial VRECLAIM invalidates cache, forces tiled multi-chunk encode with identical bits.
    const uint64_t keep_budget = 2 * shape.bytes_per_row;
    const uint64_t take_back = full_need - keep_budget;
    require(vrt.vreclaim(take_back) == take_back, "partial VRECLAIM");
    require(vrt.generation() == 2 && vrt.cached_bytes() == 0, "VRECLAIM bumps generation and invalidates cache");
    require(vrt.encode(img, 4, rows_tiled, &err) == 0, "tiled encode under reduced lend budget: " + err);
    require(vrt.encode_chunks() > 1 && vrt.peak_bytes() <= keep_budget, "tiled encode honors reduced budget");
    require(std::memcmp(rows_full.embd.data(), rows_tiled.embd.data(), rows_full.embd.size() * sizeof(float)) == 0,
            "tiled encode bit-identical to full encode");
    require(rows_full.pos == rows_tiled.pos, "M-RoPE positions identical across tiling");

    // State 3: full VRECLAIM(0) returns all VRAM to text engine.
    require(vrt.vreclaim(0) == keep_budget, "full VRECLAIM");
    require(vrt.lender().lent_bytes() == 0 && vrt.cached_bytes() == 0 && vrt.generation() == 3,
            "post-VRECLAIM zero lent");
    require(vrt.lender().check().empty(), "lender invariants: " + vrt.lender().check());
}

void check_post_silu_clamp_epilogue() {
    const float a[4] = {-20.0f, 0.5f, 15.0f, 100.0f};
    const float b[4] = {2.0f, 3.0f, 2.0f, -1.5f};
    float out[4] = {};
    maya_epilogue_desc ed{};
    ed.struct_size = sizeof ed;
    ed.rows = 1;
    ed.cols = 4;
    ed.variant = MAYA_EPI_SWIGLU_CLAMP;
    ed.clamp_lo = -7.0f;
    ed.clamp_hi = 7.0f;
    ed.a = a;
    ed.b = b;
    ed.out = out;
    require(maya_core_ref_epilogue(&ed) == 0, "MAYA_EPI_SWIGLU_CLAMP ref");
    // silu(15) ~ 15.0 -> clamped to 7.0 -> 7.0 * 2.0 = 14.0
    // silu(100) ~ 100.0 -> clamped to 7.0 -> 7.0 * -1.5 = -10.5
    require(std::fabs(out[2] - 14.0f) < 1e-5f, "clamp upper bound applied");
    require(std::fabs(out[3] - (-10.5f)) < 1e-5f, "clamp upper bound negative b");
}

void write_ling_fixture(const std::string &path, float clamp_limit, double ffn_gain) {
    constexpr uint32_t kLayers = 6;
    constexpr uint32_t kE = 64;
    constexpr uint32_t kH = 2;
    constexpr uint32_t kKVH = 1;
    constexpr uint32_t kHD = 32;
    constexpr uint32_t kKvRank = 24;  // compressed MLA latent rank != head_dim
    constexpr uint32_t kROT = 8;
    constexpr uint32_t kNE = 16;
    constexpr uint32_t kNEU = 4;
    constexpr uint32_t kFFDense = 32;
    constexpr uint32_t kFFExp = 32;
    constexpr uint32_t kShared = 32;
    constexpr uint32_t kVocab = 48;
    const std::vector<uint8_t> is_recr = {1, 1, 0, 1, 1, 0};  // 4 KDA + 2 MLA
    const std::vector<uint8_t> is_side(kLayers, 0);

    // Distinct mixed gate/up quant type pairs across MoE layers (layers 1..5).
    const uint32_t gate_types[kLayers] = {q4::T_F32, q4::T_Q8_0, q4::T_Q4_0, q4::T_F16, q4::T_F8_E4M3, q4::T_Q5_0};
    const uint32_t up_types[kLayers] = {q4::T_F32, q4::T_F16, q4::T_BF16, q4::T_Q8_0, q4::T_F32, q4::T_Q8_0};

    KvWriter kv;
    kv.str("general.architecture", "ling3_2");
    kv.str("maya.meta_prefix", "ling");
    kv.str("maya.tensor_layout", "real_gguf");
    kv.str("tokenizer.ggml.pre", "bailing");
    kv.u32("ling.vocab_size", kVocab);
    kv.u32("ling.block_count", kLayers);
    kv.u32("ling.embedding_length", kE);
    kv.u32("ling.attention.head_count", kH);
    kv.u32("ling.attention.head_count_kv", kKVH);
    kv.u32("ling.attention.key_length", kHD);
    kv.u32("ling.attention.kv_lora_rank", kKvRank);
    kv.u32("ling.expert_count", kNE);
    kv.u32("ling.expert_used_count", kNEU);
    kv.u32("ling.feed_forward_length", kFFDense);
    kv.u32("ling.expert_feed_forward_length", kFFExp);
    kv.u32("ling.expert_shared_feed_forward_length", kShared);
    kv.u32("ling.leading_dense_block_count", 1);
    kv.u32("ling.hyper_connection.count", 0);
    kv.u32("ling.rope.dimension_count", kROT);
    kv.u32("ling.attention.sliding_window", 64);
    kv.f32("ling.swiglu_limit", clamp_limit);
    kv.str("ling.kv_format", "f16");
    kv.bool_array("maya.layer_is_recurrent", is_recr);
    kv.bool_array("maya.layer_is_side", is_side);

    std::vector<TensorDef> tensors;
    tensors.push_back(make_tensor("token_embd.weight", {kE, kVocab}, q4::T_F32, 1.0));
    tensors.push_back(make_tensor("output_norm.weight", {kE}, q4::T_F32));
    tensors.push_back(make_tensor("output.weight", {kE, kVocab}, q4::T_F16));

    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        tensors.push_back(make_tensor(p + "attn_norm.weight", {kE}, q4::T_F32));
        tensors.push_back(make_tensor(p + "ffn_norm.weight", {kE}, q4::T_F32));
        if (is_recr[il]) {
            tensors.push_back(make_tensor(p + "attn_q.weight", {kE, kE}, q4::T_F16));
            tensors.push_back(make_tensor(p + "attn_k.weight", {kE, kE}, q4::T_F16));
            tensors.push_back(make_tensor(p + "attn_v.weight", {kE, kE}, q4::T_F16));
            tensors.push_back(make_tensor(p + "ssm_alpha.weight", {kE, kH}, q4::T_F32));
            tensors.push_back(make_tensor(p + "ssm_beta.weight", {kE, kH}, q4::T_F32));
            tensors.push_back(make_tensor(p + "ssm_conv1d.weight", {3 * kE, 4}, q4::T_F32));
            tensors.push_back(make_tensor(p + "ssm_norm.weight", {kHD}, q4::T_F32));
            tensors.push_back(make_tensor(p + "attn_gate.weight", {kE, kE}, q4::T_BF16));
            tensors.push_back(make_tensor(p + "attn_output.weight", {kE, kE}, q4::T_F16));
        } else {
            tensors.push_back(make_tensor(p + "attn_q_a.weight", {kE, static_cast<int64_t>(kH) * kHD}, q4::T_F16));
            tensors.push_back(make_tensor(p + "attn_q_a_norm.weight", {kHD}, q4::T_F32));
            tensors.push_back(make_tensor(p + "attn_q_b.weight", {kE, static_cast<int64_t>(kH) * kROT}, q4::T_F16));
            tensors.push_back(make_tensor(p + "attn_kv_a_mqa.weight", {kE, kKvRank}, q4::T_F16));
            tensors.push_back(make_tensor(p + "attn_kv_a_norm.weight", {kKvRank}, q4::T_F32));
            tensors.push_back(make_tensor(p + "attn_kv_b.weight", {kE, kROT}, q4::T_F16));
            tensors.push_back(make_tensor(p + "attn_output.weight", {kE, kE}, q4::T_F16));
        }
        if (il == 0) {
            tensors.push_back(make_tensor(p + "ffn_gate.weight", {kE, kFFDense}, q4::T_Q8_0, ffn_gain));
            tensors.push_back(make_tensor(p + "ffn_up.weight", {kE, kFFDense}, q4::T_F16, ffn_gain));
            tensors.push_back(make_tensor(p + "ffn_down.weight", {kFFDense, kE}, q4::T_F16));
        } else {
            tensors.push_back(make_tensor(p + "ffn_gate_inp.weight", {kE, kNE}, q4::T_F32));
            tensors.push_back(make_tensor(p + "exp_probs_b.bias", {kNE}, q4::T_F32));
            tensors.push_back(make_tensor(p + "ffn_gate_exps.weight", {kE, kFFExp, kNE}, gate_types[il], ffn_gain));
            tensors.push_back(make_tensor(p + "ffn_up_exps.weight", {kE, kFFExp, kNE}, up_types[il], ffn_gain));
            tensors.push_back(make_tensor(p + "ffn_down_exps.weight", {kFFExp, kE, kNE}, q4::T_Q8_0));
            tensors.push_back(make_tensor(p + "ffn_gate_shexp.weight", {kE, kShared}, q4::T_F16));
            tensors.push_back(make_tensor(p + "ffn_up_shexp.weight", {kE, kShared}, q4::T_BF16));
            tensors.push_back(make_tensor(p + "ffn_down_shexp.weight", {kShared, kE}, q4::T_F16));
        }
    }

    write_bytes(path, make_gguf(kv, tensors));
}

}  // namespace

int main() {
    try {
        TempDir dir;
        // Exercise the archived model in isolation from the production catalogue.
        maya::loader::Registry registry;
        registry.builtin(
            R"({"schema":1,"id":"ling","display_name":"Ling-3.2-air","module_abi":{"major":1,"minor":0},"formats":["gguf","fitq"],"gguf_architecture":["ling3_2"],"module_version":"1.0"})",
            q4_test_fixture_ling_entry);

        // Verify real architecture probe aliases (bailingmoe3, bailing_moe_v3_vl, ling3_2).
        auto mod_direct = registry.open("ling");
        require(mod_direct != nullptr, "open ling module");
        for (const char *arch : {"ling3_2", "bailingmoe3", "bailing_moe_v3_vl"}) {
            maya_file_view v{sizeof v, "gguf", arch, nullptr, nullptr};
            maya_probe_result pr{sizeof pr, 0, nullptr};
            require(mod_direct->probe(&v, &pr) == 0 && pr.score == 10, std::string("probe accepts ") + arch);
        }

        check_post_silu_clamp_epilogue();
        check_vlend_vreclaim_transitions(mod_direct);

        // Build real-GGUF Ling fixture (default clamp 7.0 vs tight clamp 0.05 to prove clamp executes).
        const std::string path_default = dir.file("ling_w2_default.gguf");
        const std::string path_tight = dir.file("ling_w2_tight_clamp.gguf");
        write_ling_fixture(path_default, 7.0f, 3.0);
        write_ling_fixture(path_tight, 0.05f, 3.0);

        auto run_fixture = [&](const std::string &path, std::vector<float> &out_d2,
                               std::vector<float> &out_full, std::map<std::string, std::string> &info_out) {
            auto source = maya::loader::gguf_source::open(path);
            auto files = maya::loader::make_model_files(*source);
            maya_file_view view{sizeof view, "gguf", source->architecture().c_str(), nullptr, nullptr};
            auto mod = registry.select(view);
            require(mod && std::strcmp(mod->id, "ling") == 0, "selected ling");
            auto inst = maya::loader::create(mod, nullptr, &files->files);
            auto geom = maya::loader::read_geometry(*source);
            maya::loader::role_binder binder(*source, 6);
            require(binder.bind(mod, inst.get(), geom) == 0, "ling real-GGUF bind: " + binder.error());

            // Verify mixed gate/up tensor types really differ on layers 1..5.
            for (uint32_t il = 1; il < 6; ++il) {
                const auto *gt = binder.find(il, maya::recipe::role_moe_gate);
                const auto *ut = binder.find(il, maya::recipe::role_moe_up);
                require(gt != nullptr && ut != nullptr && gt->type != ut->type,
                        "mixed gate/up quant types on layer " + std::to_string(il));
            }

            maya_kv_sink sink{};
            sink.struct_size = sizeof sink;
            sink.context = &info_out;
            sink.emit = [](void *ctx, const char *k, const char *v) -> int {
                (*static_cast<std::map<std::string, std::string> *>(ctx))[k] = v;
                return 0;
            };
            require(mod->info && mod->info(inst.get(), &sink) == 0, "ling info");

            maya_plan_req preq{sizeof preq, 1, 16384, MAYA_KV_F16, 0, 0, 0};
            maya_cost_model cm{};
            cm.struct_size = sizeof cm;
            require(mod->cost_override && mod->cost_override(inst.get(), &preq, &cm) == 0, "ling cost_override");
            require(cm.mixed_gate_up == 1 && cm.kv_bytes_per_token > 0, "ling cost model fields");

            maya::e2e::cpu_model model(mod, inst.get(), *source, binder, 6, geom);
            const uint32_t pf[4] = {2, 5, 9, 14};
            const uint32_t d1 = 19, d2 = 25;
            model.forward(pf, 4);
            model.forward(&d1, 1);
            out_d2 = model.forward(&d2, 1);
            require(out_d2.size() == 48 && model.position() == 6 && model.steps() == 3, "ling decode state");
            for (float v : out_d2) require(std::isfinite(v), "finite ling logits");

            model.reset();
            const uint32_t all6[6] = {2, 5, 9, 14, 19, 25};
            out_full = model.forward(all6, 6);
            float max_diff = 0.0f;
            for (size_t i = 0; i < out_full.size(); ++i)
                max_diff = std::max(max_diff, std::fabs(out_full[i] - out_d2[i]));
            require(max_diff < 1e-4f, "KDA+MLA prefill+decode consistency: " + std::to_string(max_diff));

            // Determinism check.
            model.reset();
            std::vector<float> rep = model.forward(all6, 6);
            require(std::memcmp(out_full.data(), rep.data(), out_full.size() * sizeof(float)) == 0,
                    "ling repeatability");
        };

        std::vector<float> d2_def, full_def, d2_tight, full_tight;
        std::map<std::string, std::string> info_def, info_tight;
        run_fixture(path_default, d2_def, full_def, info_def);
        run_fixture(path_tight, d2_tight, full_tight, info_tight);

        require(info_def["mixed_gate_up"] == "1" && info_def["vision_lending"] == "vlend_vreclaim" &&
                    info_def["tensor_map"] == "real_gguf_v1",
                "ling info keys");
        require(info_def["post_silu_clamp"] == "7.00" && info_tight["post_silu_clamp"] == "0.05",
                "clamp metadata propagated");

        float clamp_delta = 0.0f;
        for (size_t i = 0; i < full_def.size(); ++i)
            clamp_delta = std::max(clamp_delta, std::fabs(full_def[i] - full_tight[i]));
        require(clamp_delta > 1e-3f, "post-SiLU clamp must alter large pre-activations (" + std::to_string(clamp_delta) + ")");

        std::cout << "PASS W2 ling (6L KDA+MLA, 5 mixed gate/up pairs, clamp_delta=" << clamp_delta
                  << ", VLEND/VRECLAIM verified)\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
