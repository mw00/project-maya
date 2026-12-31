// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
//
// Wave W1 (Qwen-3.8-Flash-Next) CPU end-to-end multi-layer reference test:
// - Real GGUF tensor-name map with 512-expert routing (top-10 active)
// - Bounded direct-I/O PLE side-table reads from disk (never full table in RAM)
// - Prefill + decode numerical consistency and cache-clear bit identity
// - Vision tower hook (module->vision + VisionRuntime) and cost_override R2 check

#include "include/maya/model_recipe.h"
#include "include/maya/module_hooks.h"
#include "include/maya/side_table.h"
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

extern "C" const maya_module_v1 *q4_test_fixture_qwen38_entry(uint32_t);

namespace {

void require(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("W1 qwen38 CPU test failed: " + what);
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
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x51a7123ull);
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
        if (ne.size() == 1) {
            vals[static_cast<size_t>(i)] =
                name.find("norm") != std::string::npos ? static_cast<float>(1.0 + 0.04 * u)
                                                       : static_cast<float>(0.08 * u);
        } else {
            vals[static_cast<size_t>(i)] = static_cast<float>(0.4 / std::sqrt(in) * u);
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
    void u32(const std::string &k, uint32_t v) { key(k); put_u32(4); put_u32(v); ++count; }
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
        path = std::filesystem::temp_directory_path() / ("maya_w1_qwen38_" + std::to_string(salt));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string file(const std::string &name) const { return (path / name).string(); }
};

void write_ple_table(const std::string &path, uint32_t rows, uint32_t values, float scale, float amplitude,
                     maya::side::row_type rtype) {
    const uint64_t rb = maya::side::row_bytes(rtype, values);
    require(rb > 0, "valid PLE row bytes");
    std::vector<uint8_t> raw(static_cast<size_t>(rows) * static_cast<size_t>(rb), 0);
    std::vector<float> row_vals(values);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint64_t seed = fnv1a("ple_row_" + std::to_string(r));
        for (uint32_t i = 0; i < values; ++i)
            row_vals[i] = static_cast<float>(amplitude * unit_of(seed, i));
        maya::side::encode_row(rtype, values, row_vals.data(), scale, raw.data() + static_cast<size_t>(r) * rb);
    }
    write_bytes(path, raw);
}

void check_probe_discrimination(const maya::loader::Registry &registry) {
    auto mod = registry.open("qwen38");
    require(mod != nullptr, "open qwen38 module");

    auto meta_512 = [](const void *, const char *key) -> const char * {
        return std::strcmp(key, "qwen4exp.expert_count") == 0 ? "512" : nullptr;
    };
    auto meta_256 = [](const void *, const char *key) -> const char * {
        return std::strcmp(key, "qwen4exp.expert_count") == 0 ? "256" : nullptr;
    };

    maya_file_view v512{sizeof v512, "gguf", "qwen4exp", nullptr, meta_512};
    maya_probe_result pr{sizeof pr, 0, nullptr};
    require(mod->probe(&v512, &pr) == 0 && pr.score == 20, "qwen38 accepts 512-expert qwen4exp with score 20");

    maya_file_view v256{sizeof v256, "gguf", "qwen4exp", nullptr, meta_256};
    pr = {sizeof pr, -1, nullptr};
    require(mod->probe(&v256, &pr) == 0 && pr.score == 0, "qwen38 declines 256-expert qwen4exp");
}

void check_vision_hook(const maya::loader::Module &mod) {
    require(mod->vision != nullptr && mod->vision->struct_size >= sizeof(maya_vision_hooks_v1), "vision hooks present");
    require(mod->vision->patch == 14 && mod->vision->merge == 2, "qwen38 vision patch/merge geometry");
    require(mod->vision->lending_mode == 0, "W1 CPU-first vision runtime");

    maya::vision::model_shape shape{};
    shape.n_embd = 64;
    shape.patch = mod->vision->patch;
    shape.merge = mod->vision->merge;
    shape.bytes_per_row = 256;

    maya::vision::lend_config lcfg{};
    lcfg.device_index = 0;
    lcfg.device_free_bytes = 65536;
    lcfg.engine_reserve_bytes = 4096;
    lcfg.max_lend_bytes = 16384;

    maya::vision::VisionRuntime vrt(0, shape, lcfg);
    require(vrt.vlend(4096) == 4096, "vision runtime lend");

    const uint32_t W = shape.patch * shape.merge * 2;  // 56
    const uint32_t H = shape.patch * shape.merge * 2;  // 56
    std::vector<uint8_t> rgb(static_cast<size_t>(W) * H * 3);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xffu);
    maya::vision::image_view img{W, H, W * 3, rgb.data()};

    maya::vision::vision_rows r1, r2;
    std::string err;
    require(vrt.encode(img, 10, r1, &err) == 0, "vision encode 1: " + err);
    require(r1.nx == 2 && r1.ny == 2 && r1.n_embd == 64 && r1.embd.size() == 4u * 64u, "vision output shape");
    require(r1.pos.size() == 4u * 4u && r1.p0 == 10, "vision M-RoPE positions");
    for (float v : r1.embd) require(std::isfinite(v), "vision embedding finite");

    require(vrt.encode(img, 10, r2, &err) == 0, "vision encode 2");
    require(std::memcmp(r1.embd.data(), r2.embd.data(), r1.embd.size() * sizeof(float)) == 0, "vision deterministic");
    require(vrt.vreclaim(0) == 4096 && vrt.lender().lent_bytes() == 0, "vision reclaim clean");
}

}  // namespace

int main() {
    try {
        TempDir dir;
        // Exercise the archived model in isolation from the production catalogue.
        maya::loader::Registry registry;
        registry.builtin(
            R"({"schema":1,"id":"qwen38","display_name":"Qwen-3.8-Flash-Next","module_abi":{"major":1,"minor":0},"formats":["gguf","fitq"],"gguf_architecture":["qwen38"],"module_version":"1.0"})",
            q4_test_fixture_qwen38_entry);
        check_probe_discrimination(registry);

        // Multi-layer (6 layers) real-GGUF Qwen-3.8-Flash-Next fixture with 512 routed experts (top-10).
        constexpr uint32_t kLayers = 6;
        constexpr uint32_t kE = 64;
        constexpr uint32_t kH = 4;
        constexpr uint32_t kKVH = 2;
        constexpr uint32_t kHD = 16;
        constexpr uint32_t kROT = 8;
        constexpr uint32_t kNE = 512;
        constexpr uint32_t kNEU = 10;
        constexpr uint32_t kFFExp = 8;
        constexpr uint32_t kShared = 8;
        constexpr uint32_t kVocab = 48;
        const std::vector<uint8_t> is_recr = {1, 1, 0, 1, 1, 0};
        const std::vector<uint8_t> is_ple = {0, 1, 0, 0, 1, 0};

        KvWriter kv;
        kv.str("general.architecture", "qwen38");
        kv.str("maya.meta_prefix", "qwen38");
        kv.str("maya.tensor_layout", "real_gguf");
        kv.str("tokenizer.ggml.pre", "qwen4");
        kv.u32("qwen38.vocab_size", kVocab);
        kv.u32("qwen38.block_count", kLayers);
        kv.u32("qwen38.embedding_length", kE);
        kv.u32("qwen38.attention.head_count", kH);
        kv.u32("qwen38.attention.head_count_kv", kKVH);
        kv.u32("qwen38.attention.key_length", kHD);
        kv.u32("qwen38.expert_count", kNE);
        kv.u32("qwen38.expert_used_count", kNEU);
        kv.u32("qwen38.feed_forward_length", kFFExp);
        kv.u32("qwen38.expert_feed_forward_length", kFFExp);
        kv.u32("qwen38.expert_shared_feed_forward_length", kShared);
        kv.u32("qwen38.hyper_connection.count", 0);
        kv.u32("qwen38.rope.dimension_count", kROT);
        kv.u32("qwen38.attention.sliding_window", 32);
        kv.str("qwen38.kv_format", "q8");
        kv.bool_array("maya.layer_is_recurrent", is_recr);
        kv.bool_array("maya.layer_is_side", is_ple);

        std::vector<TensorDef> tensors;
        tensors.push_back(make_tensor("token_embd.weight", {kE, kVocab}, q4::T_F32));
        tensors.push_back(make_tensor("output_norm.weight", {kE}, q4::T_F32));
        tensors.push_back(make_tensor("output.weight", {kE, kVocab}, q4::T_F16));

        for (uint32_t il = 0; il < kLayers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            tensors.push_back(make_tensor(p + "attn_norm.weight", {kE}, q4::T_F32));
            tensors.push_back(make_tensor(p + "ffn_norm.weight", {kE}, q4::T_F32));
            if (is_ple[il]) {
                tensors.push_back(make_tensor(p + "ple_key.weight", {kE, kE}, q4::T_F32));
                tensors.push_back(make_tensor(p + "ple_value.weight", {kE, kE}, q4::T_F32));
                tensors.push_back(make_tensor(p + "side_table.scale", {1}, q4::T_F32));
            }
            if (is_recr[il]) {
                tensors.push_back(make_tensor(p + "attn_q.weight", {kE, kE}, q4::T_F16));
                tensors.push_back(make_tensor(p + "attn_k.weight", {kE, kE}, q4::T_F16));
                tensors.push_back(make_tensor(p + "attn_v.weight", {kE, kE}, q4::T_F16));
                tensors.push_back(make_tensor(p + "ssm_alpha.weight", {kE, kH}, q4::T_F32));
                tensors.push_back(make_tensor(p + "ssm_beta.weight", {kE, kH}, q4::T_F32));
                tensors.push_back(make_tensor(p + "ssm_conv1d.weight", {3 * kE, 4}, q4::T_F32));
                tensors.push_back(make_tensor(p + "ssm_norm.weight", {kHD}, q4::T_F32));
                tensors.push_back(make_tensor(p + "ssm_out.weight", {kE, kE}, q4::T_F16));
            } else {
                tensors.push_back(make_tensor(p + "attn_q.weight", {kE, kE}, q4::T_F16));
                tensors.push_back(make_tensor(p + "attn_k.weight", {kE, kE}, q4::T_F16));
                tensors.push_back(make_tensor(p + "attn_v.weight", {kE, kE}, q4::T_F16));
                tensors.push_back(make_tensor(p + "attn_output.weight", {kE, kE}, q4::T_F16));
                tensors.push_back(make_tensor(p + "attn_q_norm.weight", {kHD}, q4::T_F32));
                tensors.push_back(make_tensor(p + "attn_k_norm.weight", {kHD}, q4::T_F32));
            }
            // 512 routed experts (Q8_0 gate/up + Q5_0 or F16 down) + 3-tensor shared expert.
            tensors.push_back(make_tensor(p + "ffn_gate_inp.weight", {kE, kNE}, q4::T_F32));
            tensors.push_back(make_tensor(p + "ffn_gate_exps.weight", {kE, kFFExp, kNE}, q4::T_Q8_0));
            tensors.push_back(make_tensor(p + "ffn_up_exps.weight", {kE, kFFExp, kNE}, q4::T_Q8_0));
            tensors.push_back(make_tensor(p + "ffn_down_exps.weight", {kFFExp, kE, kNE}, q4::T_F16));
            tensors.push_back(make_tensor(p + "ffn_gate_shexp.weight", {kE, kShared}, q4::T_F16));
            tensors.push_back(make_tensor(p + "ffn_up_shexp.weight", {kE, kShared}, q4::T_F16));
            tensors.push_back(make_tensor(p + "ffn_down_shexp.weight", {kShared, kE}, q4::T_F16));
            tensors.push_back(make_tensor(p + "ffn_gate_inp_shexp.weight", {kE}, q4::T_F32));
        }

        const std::string gguf_path = dir.file("qwen38_512exp.gguf");
        write_bytes(gguf_path, make_gguf(kv, tensors));

        auto source = maya::loader::gguf_source::open(gguf_path);
        auto files = maya::loader::make_model_files(*source);
        maya_file_view view{sizeof view, "gguf", source->architecture().c_str(), nullptr, nullptr};
        auto mod = registry.select(view);
        require(mod && std::strcmp(mod->id, "qwen38") == 0, "selected qwen38");
        auto inst = maya::loader::create(mod, nullptr, &files->files);
        auto geom = maya::loader::read_geometry(*source);
        require(geom.n_expert == 512, "512 experts read from GGUF metadata");

        maya::loader::role_binder binder(*source, kLayers);
        require(binder.bind(mod, inst.get(), geom) == 0, "real-GGUF bind: " + binder.error());

        // Verify INFO and cost_override hooks (R2: side_table_ram_bytes == 0).
        std::map<std::string, std::string> info_map;
        maya_kv_sink sink{};
        sink.struct_size = sizeof sink;
        sink.context = &info_map;
        sink.emit = [](void *ctx, const char *k, const char *v) -> int {
            (*static_cast<std::map<std::string, std::string> *>(ctx))[k] = v;
            return 0;
        };
        require(mod->info && mod->info(inst.get(), &sink) == 0, "module info callback");
        require(info_map["max_experts"] == "512" && info_map["ple_direct_io"] == "1" &&
                    info_map["tensor_map"] == "real_gguf_v1",
                "qwen38 info keys");

        maya_plan_req preq{sizeof preq, 1, 8192, MAYA_KV_Q8, 1, 0, 0};
        maya_cost_model cm{};
        cm.struct_size = sizeof cm;
        require(mod->cost_override && mod->cost_override(inst.get(), &preq, &cm) == 0, "cost_override");
        require(cm.side_table_ram_bytes == 0 && cm.side_table_storage_bytes > 0, "PLE never in RAM (R2)");
        require(cm.kv_bytes_per_token > 0 && cm.drafter_extra_bytes == 0, "KV and drafter room");

        check_vision_hook(mod);

        // Write on-disk PLE side table (64 rows x 32 values, Q8_0) and open with direct I/O + tiny cache (4 rows).
        constexpr uint32_t kPleRows = 64;
        const std::string ple_path = dir.file("qwen38_ple_q8.bin");
        write_ple_table(ple_path, kPleRows, kE, 1.0f, 1.5f, maya::side::row_q8_0);
        const uint64_t row_b = maya::side::row_bytes(maya::side::row_q8_0, kE);
        maya::side::table_desc td{};
        td.struct_size = sizeof td;
        td.kind = 1;
        td.type = maya::side::row_q8_0;
        td.rows = kPleRows;
        td.values = kE;
        td.encoded = static_cast<uint32_t>(row_b);
        td.scale = 1.0f;
        td.flags = 1u;  // request direct I/O

        std::string ple_err;
        auto reader = maya::side::open_file(ple_path.c_str(), td, 4 * row_b, /*direct=*/true, &ple_err);
        require(reader != nullptr, "open PLE side table: " + ple_err);
        require(reader->capacity() == 4, "bounded PLE cache capacity");

        maya::e2e::cpu_model model(mod, inst.get(), *source, binder, kLayers, geom);
        model.attach_side_table(reader.get());

        // Prefill (4 tokens) + decode (1 token) + decode (1 token).
        const uint32_t prefill[4] = {1, 7, 13, 21};
        const uint32_t dec1 = 29;
        const uint32_t dec2 = 35;
        std::vector<float> l_pf = model.forward(prefill, 4);
        std::vector<float> l_d1 = model.forward(&dec1, 1);
        std::vector<float> l_d2 = model.forward(&dec2, 1);
        require(l_d2.size() == kVocab && model.position() == 6 && model.steps() == 3, "step counts");
        for (float v : l_d2) require(std::isfinite(v), "finite W1 logits");

        const auto st = reader->stats();
        require(st.lookups >= 12 && st.rows_read > 0 && st.bytes_read > 0, "PLE direct-I/O reads executed");
        require(reader->resident_bytes() <= reader->budget_bytes(), "PLE cache strictly bounded");
        require(reader->check().empty(), "PLE reader invariants: " + reader->check());

        // Prefill + decode must match single full prefill of all 6 tokens.
        model.reset();
        reader->clear_cache();
        const uint32_t all6[6] = {1, 7, 13, 21, 29, 35};
        std::vector<float> l_full = model.forward(all6, 6);
        float max_chunk_diff = 0.0f;
        for (size_t i = 0; i < kVocab; ++i)
            max_chunk_diff = std::max(max_chunk_diff, std::fabs(l_full[i] - l_d2[i]));
        require(max_chunk_diff < 1e-4f, "W1 prefill+decode consistency: " + std::to_string(max_chunk_diff));

        // Repeatability across cache clear must be bit-identical.
        model.reset();
        reader->clear_cache();
        std::vector<float> l_full_rep = model.forward(all6, 6);
        require(std::memcmp(l_full.data(), l_full_rep.data(), l_full.size() * sizeof(float)) == 0,
                "W1 PLE cache-clear bit identity");

        // Verify PLE side-table values measurably drive output logits (compare against zeroed PLE table).
        const std::string ple_zero_path = dir.file("qwen38_ple_zero.bin");
        write_ple_table(ple_zero_path, kPleRows, kE, 1.0f, 0.0f, maya::side::row_q8_0);
        auto zero_reader = maya::side::open_file(ple_zero_path.c_str(), td, 4 * row_b, /*direct=*/true, &ple_err);
        require(zero_reader != nullptr, "open zero PLE table");
        model.reset();
        model.attach_side_table(zero_reader.get());
        std::vector<float> l_zero = model.forward(all6, 6);
        float ple_delta = 0.0f;
        for (size_t i = 0; i < kVocab; ++i) ple_delta = std::max(ple_delta, std::fabs(l_full[i] - l_zero[i]));
        require(ple_delta > 1e-4f, "PLE side table must affect logits (" + std::to_string(ple_delta) + ")");

        std::cout << "PASS W1 qwen38 (6L, 512-expert top-10, PLE direct-I/O rows_read=" << st.rows_read
                  << ", chunk_diff=" << max_chunk_diff << ", ple_delta=" << ple_delta << ")\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
