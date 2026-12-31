// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
//
// Unit and dispatch checks for Wave 3.0: --inspect JSON shape, Registry lookup,
// in-scope vs unknown/out-of-scope fail-closed errors, and q4::backend CLI/serve
// execution across all 6 in-scope model architectures.

#include "include/maya/model_recipe.h"
#include "q4_fitq.h"
#include "q4_gguf.h"
#include "q4_modes.h"
#include "q4_serve.h"
#include "q4_fake_backend.h"
#include "src/backend/backend_abi.h"
#include "src/exec/inspect.h"
#include "src/exec/module_backend.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"
#include "test_prod_gguf_helper.h"

extern "C" const maya_module_v1 *q4_test_fixture_ik2_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_glm53_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_ds4_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_hy4_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_nemochonk_entry(uint32_t);

#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("test_cli_dispatch FAILED: " + msg);
}

struct MiniTensor {
    std::string name;
    std::vector<int64_t> ne;
    std::vector<uint8_t> bytes;
};

MiniTensor make_f32_tensor(const std::string &name, const std::vector<int64_t> &ne) {
    MiniTensor t;
    t.name = name;
    t.ne = ne;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    t.bytes.resize(static_cast<size_t>(n) * 4u);
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : name) h = (h ^ c) * 1099511628211ull;
    const bool is_norm = name.find("norm") != std::string::npos;
    const double scale = ne.size() >= 2 && ne[0] > 0 ? (0.35 / std::sqrt(static_cast<double>(ne[0]))) : 0.05;
    for (int64_t i = 0; i < n; ++i) {
        uint64_t x = h ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 13u);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        const double u = static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
        const float v = is_norm ? static_cast<float>(1.0 + 0.02 * u) : static_cast<float>(scale * u);
        std::memcpy(t.bytes.data() + static_cast<size_t>(i) * 4u, &v, 4u);
    }
    return t;
}

class MiniKv {
public:
    std::vector<uint8_t> buf;
    uint64_t count = 0;

    void put_u32(uint32_t v) {
        for (int b = 0; b < 4; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    }
    void put_u64(uint64_t v) {
        for (int b = 0; b < 8; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    }
    void put_str(const std::string &s) {
        put_u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4u); put_u32(v); ++count; }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8u); put_str(v); ++count; }
    void bool_arr(const std::string &k, const std::vector<uint8_t> &vals) {
        put_str(k);
        put_u32(9u);
        put_u32(7u);
        put_u64(vals.size());
        for (uint8_t v : vals) buf.push_back(v ? 1u : 0u);
        ++count;
    }
};

void write_mini_gguf(const std::string &path, MiniKv kv, const std::vector<MiniTensor> &tensors) {
    constexpr uint64_t kAlign = 32;
    kv.u32("general.alignment", static_cast<uint32_t>(kAlign));
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) {
        for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    };
    auto push_u64 = [&](uint64_t v) {
        for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    };
    push_u32(0x46554747u);  // "GGUF"
    push_u32(3u);
    push_u64(tensors.size());
    push_u64(kv.count);
    out.insert(out.end(), kv.buf.begin(), kv.buf.end());

    uint64_t offset = 0;
    for (const auto &t : tensors) {
        push_u64(t.name.size());
        out.insert(out.end(), t.name.begin(), t.name.end());
        push_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) push_u64(static_cast<uint64_t>(d));
        push_u32(q4::T_F32);
        push_u64(offset);
        offset += (t.bytes.size() + kAlign - 1) / kAlign * kAlign;
    }
    while (out.size() % kAlign) out.push_back(0u);
    for (const auto &t : tensors) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % kAlign) out.push_back(0u);
    }

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "open for write: " + path);
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
    require(static_cast<bool>(f), "write bytes: " + path);
}

struct RecipeCase {
    const char *id;
    const char *arch;
    const char *prefix;
    uint32_t caps;
    maya::recipe::layer_recipe layers[4];
};

constexpr uint32_t kE = 64, kH = 2, kKVH = 1, kHD = 32, kROT = 8, kWin = 8, kNE = 4, kNEU = 2, kNFF = 32, kNS = 16,
                   kVocab = 64;

const RecipeCase kPluginCases[] = {
    {"ik2", "inkling2", "ik2",
     maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias |
                            maya::recipe::flag_l2_clip)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks)}}},
    {"nemochonk", "nemochonk", "nemochonk",
     maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc | maya::recipe::flag_drafter_tap)}}},
    {"glm53", "glm53", "glm53",
     maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc | maya::recipe::flag_drafter_tap)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc | maya::recipe::flag_drafter_tap)}}},
    {"ds4", "deepseek4", "ds4",
     maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)}}},
    {"hy4", "hy4_flash", "hy4",
     maya::recipe::cap_parallel,
     {{maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram | maya::recipe::flag_hc |
                            maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram | maya::recipe::flag_hc |
                            maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias | maya::recipe::flag_l2_clip)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc | maya::recipe::flag_drafter_tap)}}},
};

const RecipeCase kOutOfScopeMm3 = {
    "mm3", "minimax_m3", "mm3",
    maya::recipe::cap_vision | maya::recipe::cap_parallel,
    {{maya::recipe::mixer_msa, MAYA_NORM_GEMMA_RMS, MAYA_EPI_SWIGLU_OAI, MAYA_KV_FP4_HADAMARD,
      static_cast<uint8_t>(maya::recipe::flag_moe)},
     {maya::recipe::mixer_msa, MAYA_NORM_GEMMA_RMS, MAYA_EPI_SWIGLU_OAI, MAYA_KV_FP4_HADAMARD,
      static_cast<uint8_t>(maya::recipe::flag_moe)},
     {maya::recipe::mixer_msa, MAYA_NORM_GEMMA_RMS, MAYA_EPI_SWIGLU_OAI, MAYA_KV_FP4_HADAMARD,
      static_cast<uint8_t>(maya::recipe::flag_moe)},
     {maya::recipe::mixer_gqa, MAYA_NORM_GEMMA_RMS, MAYA_EPI_SWIGLU_OAI, MAYA_KV_FP4_HADAMARD,
      static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)}}};

void write_recipe_fixture(const std::string &path, const RecipeCase &rc) {
    uint32_t hc = 0;
    for (int i = 0; i < 4; ++i) {
        if ((rc.layers[i].flags & maya::recipe::flag_hc) != 0) hc = 4;
    }
    maya::recipe::model_config_view v{};
    v.n_layer = 4;
    v.n_embd = kE;
    v.n_head = kH;
    v.n_kv_head = kKVH;
    v.head_dim = kHD;
    v.n_expert = kNE;
    v.n_expert_used = kNEU;
    v.n_ff = kNFF;
    v.n_shared = kNS;
    v.hc_mult = hc;
    v.n_rot = kROT;
    v.n_vocab = kVocab;
    v.window = kWin;
    v.capabilities = rc.caps;
    v.layers = rc.layers;

    const std::string p = std::string(rc.prefix) + ".";
    MiniKv kv;
    kv.str("general.architecture", rc.arch);
    kv.str("general.name", std::string("tiny-") + rc.id);
    kv.str("maya.meta_prefix", rc.prefix);
    kv.str("tokenizer.ggml.pre", "qwen4");
    kv.str("tokenizer.chat_template", "{{ prompt }}");
    kv.u32(p + "vocab_size", kVocab);
    kv.u32(p + "block_count", 4u);
    kv.u32(p + "context_length", 256u);
    kv.u32(p + "embedding_length", kE);
    kv.u32(p + "attention.head_count", kH);
    kv.u32(p + "attention.head_count_kv", kKVH);
    kv.u32(p + "attention.key_length", kHD);
    kv.u32(p + "expert_count", kNE);
    kv.u32(p + "expert_used_count", kNEU);
    kv.u32(p + "feed_forward_length", kNFF);
    kv.u32(p + "expert_shared_feed_forward_length", kNS);
    kv.u32(p + "hyper_connection.count", hc);
    kv.u32(p + "rope.dimension_count", kROT);
    kv.u32(p + "attention.sliding_window", kWin);
    kv.str(p + "kv_format", maya::recipe::kv_format_name(rc.layers[0].kv_format));
    std::vector<uint8_t> recr(4, 0), side(4, 0);
    for (int i = 0; i < 4; ++i) {
        recr[static_cast<size_t>(i)] = rc.layers[i].mixer == maya::recipe::mixer_kda ? 1u : 0u;
        side[static_cast<size_t>(i)] =
            (rc.layers[i].flags & (maya::recipe::flag_ple | maya::recipe::flag_engram)) != 0 ? 1u : 0u;
    }
    kv.bool_arr("maya.layer_is_recurrent", recr);
    kv.bool_arr("maya.layer_is_side", side);

    std::vector<MiniTensor> tensors;
    for (uint32_t il = 0; il < 4; ++il) {
        maya::recipe::role_binding list[48];
        const uint32_t n = maya::recipe::collect_layer_bindings(v, il, list, 48);
        require(n > 0, "collect_layer_bindings");
        for (uint32_t i = 0; i < n; ++i) {
            std::vector<int64_t> dims;
            for (uint32_t d = 0; d < list[i].rank; ++d) dims.push_back(list[i].dims[d]);
            tensors.push_back(make_f32_tensor(list[i].name, dims));
        }
    }
    maya::recipe::role_binding globals[3];
    const uint32_t g = maya::recipe::collect_global_bindings(v, globals, 3);
    require(g == 3, "collect_global_bindings");
    for (uint32_t i = 0; i < g; ++i) {
        std::vector<int64_t> dims;
        for (uint32_t d = 0; d < globals[i].rank; ++d) dims.push_back(globals[i].dims[d]);
        tensors.push_back(make_f32_tensor(globals[i].name, dims));
    }
    write_mini_gguf(path, std::move(kv), tensors);
}

struct ScopedTempDir {
    std::filesystem::path dir;
    ScopedTempDir() {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x30c11d01ull;
        dir = std::filesystem::temp_directory_path() / ("maya_w30_cli_" + std::to_string(salt));
        std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string file(const std::string &name) const { return (dir / name).string(); }
};

void check_inspect_json(const std::string &path, const std::string &want_arch, const std::string &want_module,
                        bool want_in_scope, bool want_tmap_ok) {
    const auto rep = maya::exec::inspect_model(path, "", {"cpu", "hip"});
    const std::string json_text = maya::exec::inspect_to_json(rep);
    const auto parsed = q4::fitq_parse_json(json_text.data(), json_text.size(), "inspect");
    require(parsed.is_obj(), "inspect JSON must be an object");
    require(parsed.get("format") && parsed.get("format")->s == "gguf", "inspect format == gguf");
    require(parsed.get("architecture") && parsed.get("architecture")->s == want_arch, "inspect arch match");
    require(parsed.get("tensor_types") && parsed.get("tensor_types")->is_obj(), "inspect tensor_types obj");
    require(parsed.get("files") && parsed.get("files")->is_arr() && !parsed.get("files")->arr.empty(),
            "inspect files non-empty");
    require(parsed.get("backends") && parsed.get("backends")->is_obj(), "inspect backends obj");

    const auto *mod = parsed.get("module");
    require(mod != nullptr, "inspect module field present");
    if (want_module.empty()) {
        require(mod->is_null(), "unknown arch must have module=null");
        require(parsed.get("module_error") && parsed.get("module_error")->is_str(), "unknown arch module_error");
    } else {
        require(mod->is_obj(), "matched arch must have module object");
        require(mod->get("id") && mod->get("id")->s == want_module, "module id mismatch");
        require(mod->get("in_scope") && mod->get("in_scope")->b == want_in_scope, "module in_scope mismatch");
        require(mod->get("backends") && mod->get("backends")->is_arr() && !mod->get("backends")->arr.empty(),
                "module backends list");
    }
    const auto *tm = parsed.get("tensor_map");
    require(tm && tm->is_obj(), "tensor_map object");
    require(tm->get("ok") && tm->get("ok")->b == want_tmap_ok, "tensor_map.ok mismatch");
    if (want_tmap_ok) {
        require(tm->get("bound_unique_tensors") && tm->get("bound_unique_tensors")->i > 0, "bound tensors > 0");
    }
}

// Minimal blocking pipe streambuf so serve_session's reader thread receives QUIT
// only after DONE is emitted (QUIT cancels any in-flight GEN per PROTOCOL.md).
class SyncOutBuf final : public std::streambuf {
public:
    bool wait_line(std::string &out, const std::string &prefix) {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            while (!lines_.empty()) {
                std::string l = std::move(lines_.front());
                lines_.pop_front();
                all_ += l + "\n";
                if (l.rfind(prefix, 0) == 0) {
                    out = l;
                    return true;
                }
            }
            if (closed_) return false;
            cv_.wait(lk);
        }
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        cv_.notify_all();
    }
    std::string full_text() {
        std::lock_guard<std::mutex> lk(mu_);
        while (!lines_.empty()) {
            all_ += lines_.front() + "\n";
            lines_.pop_front();
        }
        return all_;
    }

protected:
    int_type overflow(int_type c) override {
        if (c == traits_type::eof()) return traits_type::not_eof(c);
        const char ch = static_cast<char>(c);
        std::lock_guard<std::mutex> lk(mu_);
        if (ch == '\n') {
            lines_.push_back(std::move(cur_));
            cur_.clear();
            cv_.notify_all();
        } else {
            cur_.push_back(ch);
        }
        return c;
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::string cur_;
    std::deque<std::string> lines_;
    std::string all_;
    bool closed_ = false;
};

void check_plugin_cli_and_serve(const std::string &path, const std::string &expected_id,
                                const std::string &expected_arch, uint32_t vocab_size) {
    maya::exec::module_backend_options opt;
    opt.model_path = path;
    opt.backend_name = "cpu";
    opt.n_ctx = 128;
    opt.n_threads = 2;
    opt.repeatable = true;

    maya::exec::loaded_module_info info;
    auto be = maya::exec::make_module_backend(opt, &info);
    require(be != nullptr, expected_id + ": backend created");
    require(info.module_id == expected_id, expected_id + ": info.module_id");
    require(info.architecture == expected_arch, expected_id + ": info.architecture");
    require(info.unmapped_tensors == 0, expected_id + ": all tensors mapped");

    // 1. Greedy --ids execution via q4::run_ids.
    q4::ids_run_options io;
    io.ids = {1, 2, 3};
    io.n_predict = 4;
    io.chunk = 8;
    const auto res = q4::run_ids(*be, io);
    require(res.out.size() == 4u, expected_id + ": 4 greedy tokens generated");
    for (int32_t tok : res.out) {
        require(tok >= 0 && static_cast<uint32_t>(tok) < vocab_size, expected_id + ": token in vocab");
    }

    // 2. --serve protocol smoke via q4::serve_session: must match greedy tokens bit-for-bit.
    q4::serve_options so;
    so.engine_kind = info.module_id;
    so.arch = info.architecture;
    so.kv = be->info().kv_type;
    so.spec = "off";
    so.path = "module";
    so.n_ctx = be->info().n_ctx;
    so.prefill_chunk = 8;
    so.snapshots_max = 0;
    so.snapshot_bytes = 0;
    so.snapshot_every = 0;
    so.snapshot_written = 0;
    so.keep_max = 0;
    so.no_reuse = true;
    so.info_extra.push_back("module=" + info.module_id);

    q4test::pipe_in in_buf;
    SyncOutBuf out_buf;
    std::istream in(&in_buf);
    std::ostream out(&out_buf);
    std::ostringstream log;
    int serve_rc = -1;
    std::thread worker([&] {
        q4::serve_session sess(*be, so, in, out, log);
        serve_rc = sess.run();
        out_buf.close();
    });

    std::string line_match;
    require(out_buf.wait_line(line_match, "READY "), expected_id + ": READY line");
    in_buf.write("GEN 4 temperature=0 1,2,3\n");
    require(out_buf.wait_line(line_match, "DONE "), expected_id + ": DONE line");
    in_buf.write("QUIT\n");
    in_buf.close();
    worker.join();
    require(serve_rc == 0, expected_id + ": serve_session exit 0");

    const std::string proto = out_buf.full_text();
    require(proto.find("engine_kind=" + expected_id) != std::string::npos,
            expected_id + ": INFO engine_kind");
    require(proto.find("arch=" + expected_arch) != std::string::npos,
            expected_id + ": INFO arch");
    require(proto.find("READY 128 stop pause") != std::string::npos, expected_id + ": READY line");
    require(proto.find("DONE 4 3 ") != std::string::npos, expected_id + ": DONE 4 3 line");

    std::vector<int32_t> served_toks;
    std::istringstream lines(proto);
    std::string line;
    while (std::getline(lines, line)) {
        if (line.size() > 2 && line[0] == 'T' && line[1] == ' ') {
            served_toks.push_back(std::stoi(line.substr(2)));
        }
    }
    require(served_toks == res.out, expected_id + ": serve greedy tokens match --ids");
}

}  // namespace

int main() {
    try {
        ScopedTempDir tmp;

        // 1. P0-02: ALL 5 plug-in production modules MUST strictly reject bare 4-layer synthetic recipe
        //    fixtures in BOTH inspect_model (module=null, tensor_map.ok=false) and make_module_backend!
        //    Recipe execution is verified explicitly via the isolated Q4_UNIT_TEST_FIXTURE_MODULE registry.
        maya::loader::Registry fixture_reg;
        fixture_reg.builtin(
            R"({"schema":1,"id":"ik2","display_name":"Inkling 2 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["inkling2","inkling2_loop"]})",
            q4_test_fixture_ik2_entry);
        fixture_reg.builtin(
            R"({"schema":1,"id":"glm53","display_name":"GLM-5.3 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["glm53","glm5-next","glm5next"]})",
            q4_test_fixture_glm53_entry);
        fixture_reg.builtin(
            R"({"schema":1,"id":"ds4","display_name":"DS4 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["deepseek4","deepseek41"]})",
            q4_test_fixture_ds4_entry);
        fixture_reg.builtin(
            R"({"schema":1,"id":"hy4","display_name":"Hy4 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["hy4_flash","hy_v4_flash","hy4"]})",
            q4_test_fixture_hy4_entry);
        fixture_reg.builtin(
            R"({"schema":1,"id":"nemochonk","display_name":"NemoChonk Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["nemochonk"]})",
            q4_test_fixture_nemochonk_entry);

        for (const auto &rc : kPluginCases) {
            const std::string path = tmp.file(std::string(rc.id) + ".gguf");
            write_recipe_fixture(path, rc);
            const std::string rid(rc.id);

            // Production inspect and module_backend MUST fail closed on bare 4-layer recipe fixtures!
            check_inspect_json(path, rc.arch, "", /*in_scope=*/false, /*tmap_ok=*/false);
            bool prod_rejected = false;
            try {
                maya::exec::module_backend_options mopt;
                mopt.model_path = path;
                mopt.backend_name = "cpu";
                (void) maya::exec::make_module_backend(mopt);
            } catch (const std::exception &) {
                prod_rejected = true;
            }
            require(prod_rejected, rid + ": synthetic 4-layer fixture must be rejected by production backend");

            // Explicit fixture mode (Q4_UNIT_TEST_FIXTURE_MODULE) binds the 4-layer recipe cleanly!
            auto src = maya::loader::gguf_source::open(path);
            auto files = maya::loader::make_model_files(*src);
            auto fmod = fixture_reg.open(rid);
            auto finst = maya::loader::create(fmod, nullptr, &files->files);
            const auto fgeom = maya::loader::read_geometry(*src);
            maya::loader::role_binder fbinder(*src, files->files.n_layer);
            require(fbinder.bind(fmod, finst.get(), fgeom) == 0,
                    rid + ": explicit fixture module failed to bind 4-layer recipe: " + fbinder.error());
            require(fbinder.bound_slot_count() > 0, rid + ": explicit fixture bound slots > 0");
            std::cout << "  PASS  cli_dispatch/" << rc.id
                      << " (production fail-closed on recipe + explicit fixture bind ok)\n";

            // P2-02: Positive production greedy --ids vs --serve bit-exact comparison on an accepted
            // compact production-valid model!
            const std::string prod_path = tmp.file(std::string(rc.id) + "_prod.gguf");
            const auto pdims = maya_test_prod::write_compact_prod_model_gguf(prod_path, rid, kVocab, /*with_tokenizer=*/true);
            check_inspect_json(prod_path, pdims.arch, rid, /*in_scope=*/true, /*tmap_ok=*/true);
            check_plugin_cli_and_serve(prod_path, rid, pdims.arch, pdims.n_vocab);
            std::cout << "  PASS  cli_dispatch/" << rc.id
                      << " (production inspect + greedy --ids == --serve bit-exact)\n";
        }

        // 2. Qwen4 MoE (6th in-scope model): verify --inspect on q4tiny-full.gguf if present.
        const std::string q4_tiny = "bench/qwen4moe/q4tiny-full.gguf";
        if (std::filesystem::is_regular_file(q4_tiny)) {
            check_inspect_json(q4_tiny, "qwen4exp", "qwen4moe", /*in_scope=*/true, /*tmap_ok=*/true);
            std::cout << "  PASS  cli_dispatch/qwen4moe (inspect on q4tiny-full.gguf)\n";
        } else {
            // Minimal header fixture with missing tensors: P0-02 requires module=null whenever tensor_map fails.
            const std::string q4_hdr = tmp.file("qwen4_hdr.gguf");
            MiniKv kv;
            kv.str("general.architecture", "qwen4exp");
            kv.str("tokenizer.ggml.pre", "qwen4");
            kv.u32("qwen4exp.block_count", 2u);
            kv.u32("qwen4exp.expert_count", 4u);
            kv.u32("qwen4exp.embedding_length", 64u);
            write_mini_gguf(q4_hdr, std::move(kv), {make_f32_tensor("token_embd.weight", {64, 64})});
            check_inspect_json(q4_hdr, "qwen4exp", "", /*in_scope=*/false, /*tmap_ok=*/false);
            std::cout << "  PASS  cli_dispatch/qwen4moe (incomplete header fail-closed module=null)\n";
        }

        // 3. Unknown architecture: --inspect fails closed with module=null; dispatch fails closed.
        {
            const std::string unk = tmp.file("unknown.gguf");
            MiniKv kv;
            kv.str("general.architecture", "future_unknown_arch");
            kv.u32("future_unknown_arch.block_count", 2u);
            write_mini_gguf(unk, std::move(kv), {make_f32_tensor("token_embd.weight", {64, 64})});
            check_inspect_json(unk, "future_unknown_arch", "", /*in_scope=*/false, /*tmap_ok=*/false);

            bool threw = false;
            try {
                (void) maya::exec::probe_module_info(unk);
            } catch (const q4::error &e) {
                threw = std::string(e.what()).find("unsupported architecture") != std::string::npos;
            }
            require(threw, "unknown arch must fail closed with unsupported architecture");
            std::cout << "  PASS  cli_dispatch/unknown_arch (inspect null + fail-closed)\n";
        }

        // 4. Out-of-scope retired architecture (mm3): --inspect emits module=null + retired error; dispatch fails closed.
        {
            const std::string mm3 = tmp.file("mm3.gguf");
            write_recipe_fixture(mm3, kOutOfScopeMm3);
            check_inspect_json(mm3, "minimax_m3", "", /*in_scope=*/false, /*tmap_ok=*/false);

            bool threw = false;
            try {
                (void) maya::exec::probe_module_info(mm3);
            } catch (const q4::error &e) {
                const std::string msg = e.what();
                threw = msg.find("out of scope") != std::string::npos ||
                        msg.find("retired") != std::string::npos ||
                        msg.find("unsupported architecture") != std::string::npos;
            }
            require(threw, "out-of-scope arch must fail closed");
            std::cout << "  PASS  cli_dispatch/out_of_scope_mm3 (inspect module=null + fail-closed)\n";
        }

        // 5. Missing GPU ext ops fail closed cleanly on a real-layout production Hy4 GGUF.
        {
            const std::string hy4 = tmp.file("hy4_real.gguf");
            MiniKv kv;
            kv.str("general.architecture", "hy_v4_flash");
            kv.u32("hy_v4_flash.block_count", 1u);
            kv.u32("hy_v4_flash.embedding_length", 32u);
            kv.u32("hy_v4_flash.feed_forward_length", 32u);
            kv.u32("hy_v4_flash.expert_count", 4u);
            kv.u32("hy_v4_flash.expert_used_count", 2u);
            kv.u32("hy_v4_flash.expert_feed_forward_length", 16u);
            kv.u32("hy_v4_flash.expert_latent_length", 32u);
            kv.u32("hy_v4_flash.leading_dense_block_count", 1u);
            kv.u32("hy_v4_flash.attention.head_count", 2u);
            kv.u32("hy_v4_flash.attention.head_count_kv", 1u);
            kv.u32("hy_v4_flash.attention.q_lora_rank", 16u);
            kv.u32("hy_v4_flash.attention.kv_lora_rank", 16u);
            kv.u32("hy_v4_flash.attention.key_length_mla", 16u);
            kv.u32("hy_v4_flash.attention.value_length_mla", 16u);
            kv.u32("hy_v4_flash.rope.dimension_count", 8u);
            kv.u32("hy_v4_flash.hyper_connection.count", 1u);
            kv.u32("hy_v4_flash.vocab_size", 32u);
            std::vector<MiniTensor> ts = {
                make_f32_tensor("token_embd.weight", {32, 32}),
                make_f32_tensor("output.weight", {32, 32}),
                make_f32_tensor("output_norm.weight", {32}),
                make_f32_tensor("output_hc_fn.weight", {32, 1}),
                make_f32_tensor("output_hc_base.weight", {1}),
                make_f32_tensor("output_hc_scale.weight", {1}),
                make_f32_tensor("blk.0.hc_attn_fn.weight", {32, 2}),
                make_f32_tensor("blk.0.hc_attn_base.weight", {2}),
                make_f32_tensor("blk.0.hc_attn_scale.weight", {2}),
                make_f32_tensor("blk.0.hc_ffn_fn.weight", {32, 2}),
                make_f32_tensor("blk.0.hc_ffn_base.weight", {2}),
                make_f32_tensor("blk.0.hc_ffn_scale.weight", {2}),
                make_f32_tensor("blk.0.attn_norm.weight", {32}),
                make_f32_tensor("blk.0.post_attention_norm.weight", {32}),
                make_f32_tensor("blk.0.ffn_norm.weight", {32}),
                make_f32_tensor("blk.0.post_ffw_norm.weight", {32}),
                make_f32_tensor("blk.0.attn_q_a.weight", {32, 16}),
                make_f32_tensor("blk.0.attn_q_a_norm.weight", {16}),
                make_f32_tensor("blk.0.attn_q_b.weight", {16, 32}),
                make_f32_tensor("blk.0.attn_kv_a_mqa.weight", {32, 24}),
                make_f32_tensor("blk.0.attn_kv_a_norm.weight", {16}),
                make_f32_tensor("blk.0.attn_k_b.weight", {8, 16, 2}),
                make_f32_tensor("blk.0.attn_v_b.weight", {16, 16, 2}),
                make_f32_tensor("blk.0.attn_gate.weight", {32, 32}),
                make_f32_tensor("blk.0.attn_output.weight", {32, 32}),
                make_f32_tensor("blk.0.ffn_gate.weight", {32, 32}),
                make_f32_tensor("blk.0.ffn_up.weight", {32, 32}),
                make_f32_tensor("blk.0.ffn_down.weight", {32, 32}),
            };
            write_mini_gguf(hy4, std::move(kv), ts);
            maya_backend_ops_v1 fake_ops{};
            fake_ops.abi_major = MAYA_BACKEND_ABI_MAJOR;
            fake_ops.struct_size = sizeof fake_ops;
            maya::exec::module_backend_options opt;
            opt.model_path = hy4;
            opt.backend_name = "sycl";
            opt.gpu_ops = &fake_ops;
            bool threw = false;
            try {
                (void) maya::exec::make_module_backend(opt);
            } catch (const q4::error &e) {
                threw = std::string(e.what()).find("not implemented") != std::string::npos;
            }
            require(threw, "null GPU ext ops must fail closed");
            std::cout << "  PASS  cli_dispatch/missing_gpu_ext_ops (fail-closed)\n";
        }

        std::cout << "q4_cli_dispatch_test: ALL PASS\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
