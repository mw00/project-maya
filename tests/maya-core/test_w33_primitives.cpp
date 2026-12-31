// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
//
// Wave 3.3 verification suite:
// 1. Multi-sequence --parallel 2 / --parallel 4 bit-exact parity vs --parallel 1
//    across all 5 plug-in in-scope architectures (ik2, nemochonk, glm53, ds4, hy4).
// 2. Q4RS (seq_write / seq_read) and Q4RF (rp_take / seq_restore / rp_write / rp_read /
//    snap_at) bit-exact round-trip + strict fail-closed validation on corrupted/truncated bytes.
// 3. Multi-slot q4::serve_session (rid= tagging, READY multi=N, PAUSE keep, prefix reuse,
//    and Q4CV keep-file persistence across sessions).

#include "include/maya/model_recipe.h"
#include "q4_convo.h"
#include "q4_gguf.h"
#include "q4_modes.h"
#include "q4_serve.h"
#include "q4_fake_backend.h"
#include "src/exec/module_backend.h"
#include "test_prod_gguf_helper.h"

#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("test_w33_primitives FAILED: " + msg);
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
    push_u32(0x46554747u);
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

const RecipeCase kCases[] = {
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
    kv.str("general.name", std::string("tiny-w33-") + rc.id);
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
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x33c11d01ull;
        dir = std::filesystem::temp_directory_path() / ("maya_w33_prim_" + std::to_string(salt));
        std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string file(const std::string &name) const { return (dir / name).string(); }
};

class SyncOutBuf final : public std::streambuf {
public:
    bool wait_lines(size_t count, const std::string &prefix) {
        std::unique_lock<std::mutex> lk(mu_);
        size_t seen = 0;
        for (;;) {
            while (!lines_.empty()) {
                std::string l = std::move(lines_.front());
                lines_.pop_front();
                all_ += l + "\n";
                if (l.rfind(prefix, 0) == 0 && ++seen >= count) return true;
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

void check_parallel_and_state(const std::string &path, const RecipeCase &rc, const std::string &keep_file) {
    const std::vector<std::vector<int32_t>> prompts = {
        {1, 2, 3, 4},
        {5, 6, 7, 8, 9},
        {1, 2, 10, 11},
        {12, 13, 14}
    };
    const int n_gen = 6;

    // 1. Reference single-sequence (--parallel 1) greedy outputs for all 4 prompts.
    std::vector<std::vector<int32_t>> ref_toks(prompts.size());
    {
        maya::exec::module_backend_options opt;
        opt.model_path = path;
        opt.backend_name = "cpu";
        opt.n_ctx = 128;
        opt.n_seq_max = 1;
        opt.repeatable = true;
        auto be = maya::exec::make_module_backend(opt);
        require(be->state_io(), std::string(rc.id) + ": state_io enabled");
        for (size_t i = 0; i < prompts.size(); ++i) {
            q4::ids_run_options io;
            io.ids = prompts[i];
            io.n_predict = n_gen;
            io.chunk = 8;
            ref_toks[i] = q4::run_ids(*be, io).out;
            require(ref_toks[i].size() == static_cast<size_t>(n_gen), std::string(rc.id) + ": ref token count");
        }
    }

    // 2. Interleaved --parallel 4 via q4::backend::step_batch + seq_copy + Q4RS/Q4RF round-trip.
    {
        maya::exec::module_backend_options opt;
        opt.model_path = path;
        opt.backend_name = "cpu";
        opt.n_ctx = 128;
        opt.n_seq_max = 4;
        opt.repeatable = true;
        auto be = maya::exec::make_module_backend(opt);
        require(be->info().n_seq_max == 4, std::string(rc.id) + ": n_seq_max == 4");

        std::vector<int32_t> seqs(4, -1);
        std::vector<std::vector<float>> logits(4);
        std::vector<std::vector<int32_t>> par_toks(4);
        for (int i = 0; i < 4; ++i) {
            seqs[static_cast<size_t>(i)] = be->seq_new();
            q4::seq_input in;
            in.n = static_cast<int64_t>(prompts[static_cast<size_t>(i)].size());
            in.tokens = prompts[static_cast<size_t>(i)].data();
            q4::append_options ao;
            ao.logits = q4::logits_mode::last;
            ao.logits_out = &logits[static_cast<size_t>(i)];
            ao.snap_at = {static_cast<int64_t>(prompts[static_cast<size_t>(i)].size())};
            auto ar = be->append(seqs[static_cast<size_t>(i)], in, ao);
            require(ar.snaps.size() == 1u, std::string(rc.id) + ": snap_at took 1 restore point");
            be->rp_free(ar.snaps[0].id);
            par_toks[static_cast<size_t>(i)].push_back(q4::greedy_pick(logits[static_cast<size_t>(i)].data(), kVocab));
        }

        // Interleave all 4 slots using step_batch for remaining tokens.
        for (int step = 1; step < n_gen; ++step) {
            std::vector<q4::step_input> batch(4);
            for (int i = 0; i < 4; ++i) {
                batch[static_cast<size_t>(i)].seq = seqs[static_cast<size_t>(i)];
                batch[static_cast<size_t>(i)].token = par_toks[static_cast<size_t>(i)].back();
                batch[static_cast<size_t>(i)].logits_out = &logits[static_cast<size_t>(i)];
            }
            be->step_batch(batch);
            for (int i = 0; i < 4; ++i) {
                par_toks[static_cast<size_t>(i)].push_back(
                    q4::greedy_pick(logits[static_cast<size_t>(i)].data(), kVocab));
            }
        }
        for (int i = 0; i < 4; ++i) {
            require(par_toks[static_cast<size_t>(i)] == ref_toks[static_cast<size_t>(i)],
                    std::string(rc.id) + ": --parallel 4 slot " + std::to_string(i) + " bit-exact vs --parallel 1");
        }

        // Q4RS seq_write / seq_read round-trip + Q4RF rp_take / rp_write / rp_read / seq_restore.
        const int32_t s0 = seqs[0];
        const int32_t s1 = seqs[1];
        be->seq_clear(s0);
        be->seq_clear(s1);

        std::vector<float> l_prompt;
        {
            q4::seq_input in{static_cast<int64_t>(prompts[0].size()), prompts[0].data(), nullptr, nullptr};
            q4::append_options ao;
            ao.logits = q4::logits_mode::last;
            ao.logits_out = &l_prompt;
            be->append(s0, in, ao);
        }
        std::vector<uint8_t> q4rs;
        be->seq_write(s0, q4rs);
        require(q4rs.size() > 32u && std::memcmp(q4rs.data(), "Q4RS", 4) == 0,
                std::string(rc.id) + ": Q4RS magic");

        const q4::restore_point rp0 = be->rp_take(s0);
        std::vector<uint8_t> q4rf;
        be->rp_write(rp0.id, q4rf);
        require(q4rf.size() > 32u && std::memcmp(q4rf.data(), "Q4RF", 4) == 0,
                std::string(rc.id) + ": Q4RF magic");

        // Advance s0 with 3 junk tokens, then restore back via rp_read + seq_restore.
        std::vector<int32_t> junk = {20, 21, 22};
        {
            q4::seq_input in{3, junk.data(), nullptr, nullptr};
            q4::append_options ao;
            ao.logits = q4::logits_mode::none;
            be->append(s0, in, ao);
        }
        const q4::restore_point rp_loaded = be->rp_read(q4rf.data(), q4rf.size());
        be->seq_restore(s0, rp_loaded.id);
        require(be->seq_len(s0) == static_cast<int64_t>(prompts[0].size()),
                std::string(rc.id) + ": seq_restore length");

        // Load Q4RS into s1 and step both s0 (restored via Q4RF) and s1 (loaded via Q4RS).
        be->seq_read(s1, q4rs.data(), q4rs.size());
        require(be->seq_len(s1) == static_cast<int64_t>(prompts[0].size()),
                std::string(rc.id) + ": seq_read length");

        std::vector<int32_t> g_rf = {ref_toks[0][0]};
        std::vector<int32_t> g_rs = {ref_toks[0][0]};
        for (int step = 1; step < n_gen; ++step) {
            std::vector<float> l0, l1;
            q4::step_input b0{s0, g_rf.back(), &l0, false, false};
            q4::step_input b1{s1, g_rs.back(), &l1, false, false};
            be->step_batch({b0, b1});
            require(l0 == l1, std::string(rc.id) + ": Q4RF and Q4RS logits bit-exact");
            g_rf.push_back(q4::greedy_pick(l0.data(), kVocab));
            g_rs.push_back(q4::greedy_pick(l1.data(), kVocab));
        }
        require(g_rf == ref_toks[0], std::string(rc.id) + ": Q4RF restored tokens match reference");
        require(g_rs == ref_toks[0], std::string(rc.id) + ": Q4RS loaded tokens match reference");

        // Strict fail-closed validation on truncated / corrupted Q4RS & Q4RF bytes.
        bool refused_trunc = false;
        try {
            be->seq_read(s1, q4rs.data(), q4rs.size() / 2u);
        } catch (const q4::error &) {
            refused_trunc = true;
        }
        require(refused_trunc, std::string(rc.id) + ": truncated Q4RS refused");

        std::vector<uint8_t> bad_magic = q4rf;
        bad_magic[0] ^= 0xffu;
        bool refused_magic = false;
        try {
            (void) be->rp_read(bad_magic.data(), bad_magic.size());
        } catch (const q4::error &) {
            refused_magic = true;
        }
        require(refused_magic, std::string(rc.id) + ": bad Q4RF magic refused");

        be->rp_free(rp0.id);
        be->rp_free(rp_loaded.id);
        for (int32_t s : seqs) be->seq_free(s);
    }

    // 3. Multi-slot q4::serve_session (--parallel 2) with rid= tagging + prefix reuse + Q4CV keep-file.
    {
        maya::exec::module_backend_options opt;
        opt.model_path = path;
        opt.backend_name = "cpu";
        opt.n_ctx = 128;
        opt.n_seq_max = 2;
        opt.repeatable = true;
        auto be = maya::exec::make_module_backend(opt);

        q4::serve_options so;
        so.engine_kind = rc.id;
        so.arch = rc.arch;
        so.kv = be->info().kv_type;
        so.spec = "off";
        so.path = "module";
        so.n_ctx = 128;
        so.parallel = 2;
        so.prefill_chunk = 8;
        so.snapshots_max = 8;
        so.snapshot_bytes = 64ull << 20;
        so.snapshot_every = 4;
        so.keep_max = 2;
        so.keep_min = 2;
        so.keep_file = keep_file;
        so.keep_key = std::string("w33-test|") + rc.id;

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

        require(out_buf.wait_lines(1, "READY "), std::string(rc.id) + ": READY multi=2");
        in_buf.write("GEN 6 rid=1 temperature=0 1,2,3,4\n");
        in_buf.write("GEN 6 rid=2 temperature=0 5,6,7,8,9\n");
        require(out_buf.wait_lines(2, "DONE "), std::string(rc.id) + ": both parallel GEN DONE");
        // Prefix reuse check on slot 0 (extending prompt 0 by 1 token).
        in_buf.write("GEN 4 rid=3 temperature=0 1,2,3,4,15\n");
        require(out_buf.wait_lines(1, "DONE "), std::string(rc.id) + ": prefix-reuse GEN DONE");
        in_buf.write("QUIT\n");
        in_buf.close();
        worker.join();
        require(serve_rc == 0, std::string(rc.id) + ": serve_session parallel exit 0");

        const std::string proto = out_buf.full_text();
        require(proto.find("READY 128 stop pause multi=2") != std::string::npos,
                std::string(rc.id) + ": READY multi=2 line");
        std::map<std::string, std::vector<int32_t>> rid_toks;
        std::istringstream iss(proto);
        std::string line;
        bool saw_reused = false;
        while (std::getline(iss, line)) {
            if (line.rfind("T ", 0) == 0) {
                std::istringstream ls(line);
                std::string tag, rid;
                int32_t tok = -1;
                ls >> tag >> rid >> tok;
                rid_toks[rid].push_back(tok);
            } else if (line.rfind("DONE 3 ", 0) == 0) {
                // DONE <rid> <gen> <prompt> <pms> <dms> <finish> 0 0 <reused> ...
                std::istringstream ls(line);
                std::string tag, rid, fin;
                int64_t gen = 0, pr = 0, z1 = 0, z2 = 0, reused = 0;
                double pms = 0, dms = 0;
                ls >> tag >> rid >> gen >> pr >> pms >> dms >> fin >> z1 >> z2 >> reused;
                if (reused >= 3) saw_reused = true;
            }
        }
        require(rid_toks["1"] == ref_toks[0], std::string(rc.id) + ": serve --parallel 2 rid=1 matches ref");
        require(rid_toks["2"] == ref_toks[1], std::string(rc.id) + ": serve --parallel 2 rid=2 matches ref");
        require(saw_reused, std::string(rc.id) + ": serve prefix cache reused >= 3 tokens");
        require(std::filesystem::is_regular_file(keep_file), std::string(rc.id) + ": Q4CV keep file written at QUIT");
    }
}

void write_mini_mmproj(const std::string &path, uint32_t proj_dim, uint32_t patch, uint32_t merge) {
    MiniKv kv;
    kv.str("general.architecture", "clip");
    kv.str("general.name", "tiny-mmproj");
    kv.str("clip.vision.projector_type", "inkling2v");
    kv.u32("clip.vision.projection_dim", proj_dim);
    kv.u32("clip.vision.patch_size", patch);
    kv.u32("clip.vision.spatial_merge_size", merge);
    kv.u32("clip.vision.image_size", patch * merge * 4u);
    // clip.has_vision_encoder = true (type 7 = bool)
    kv.put_str("clip.has_vision_encoder");
    kv.put_u32(7u);
    kv.buf.push_back(1u);
    ++kv.count;
    write_mini_gguf(path, std::move(kv), {make_f32_tensor("v.patch_embd.weight", {static_cast<int64_t>(proj_dim)})});
}

void check_vision_vlend(const std::string &path, const RecipeCase &rc, const std::string &mmproj_ok,
                        const std::string &mmproj_bad_dim) {
    const bool expect_vision = (std::string(rc.id) != "hy4");

    // 1. --mmproj loading: accepted on vision-capable models, refused on text-only hy4 and mismatched projection_dim.
    {
        maya::exec::module_backend_options opt;
        opt.model_path = path;
        opt.backend_name = "cpu";
        opt.n_ctx = 128;
        opt.mmproj_path = mmproj_ok;
        if (!expect_vision) {
            bool refused = false;
            try {
                (void) maya::exec::make_module_backend(opt);
            } catch (const q4::error &e) {
                refused = std::string(e.what()).find("text-only") != std::string::npos;
            }
            require(refused, "hy4 must cleanly refuse --mmproj as text-only");
        } else {
            maya::exec::loaded_module_info info;
            auto be = maya::exec::make_module_backend(opt, &info);
            require(info.vision_supported && info.mmproj_loaded, std::string(rc.id) + ": mmproj loaded");
            require(info.vision_patch == 14 && info.vision_merge == 2, std::string(rc.id) + ": mmproj patch/merge");
            require(be->vision_lend_cap() > 0, std::string(rc.id) + ": vision_lend_cap > 0");
            require(be->info().embd_input, std::string(rc.id) + ": embd_input enabled");

            // Mismatched projection_dim must fail closed.
            opt.mmproj_path = mmproj_bad_dim;
            bool bad_refused = false;
            try {
                (void) maya::exec::make_module_backend(opt);
            } catch (const q4::error &) {
                bad_refused = true;
            }
            require(bad_refused, std::string(rc.id) + ": mismatched projection_dim refused");
        }
    }

    // 2. serve_session VLEND / VRECLAIM protocol behavior.
    {
        maya::exec::module_backend_options opt;
        opt.model_path = path;
        opt.backend_name = "cpu";
        opt.n_ctx = 128;
        if (expect_vision) opt.mmproj_path = mmproj_ok;
        maya::exec::loaded_module_info info;
        auto be = maya::exec::make_module_backend(opt, &info);

        q4::serve_options so;
        so.engine_kind = rc.id;
        so.arch = rc.arch;
        so.kv = be->info().kv_type;
        so.spec = "off";
        so.path = "module";
        so.n_ctx = 128;
        so.vision_enabled = info.mmproj_loaded;
        so.vision_patch = info.vision_patch;
        so.vision_merge = info.vision_merge;
        so.vision_min_pixels = info.vision_min_pixels;
        so.vision_max_pixels = info.vision_max_pixels;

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

        require(out_buf.wait_lines(1, "READY "), std::string(rc.id) + ": READY for VLEND check");
        in_buf.write("VLEND 4096\n");
        if (expect_vision) {
            require(out_buf.wait_lines(1, "VLENT "), std::string(rc.id) + ": VLENT reply");
            in_buf.write("VRECLAIM 0\n");
            require(out_buf.wait_lines(1, "VRECLAIMED "), std::string(rc.id) + ": VRECLAIMED reply");
            // Lend again and verify GEN auto-reclaims cleanly and runs normally.
            in_buf.write("VLEND 4096\n");
            require(out_buf.wait_lines(1, "VLENT "), std::string(rc.id) + ": second VLENT reply");
        } else {
            require(out_buf.wait_lines(1, "ERR "), "hy4 VLEND refused with ERR");
            in_buf.write("VRECLAIM\n");
            require(out_buf.wait_lines(1, "ERR "), "hy4 VRECLAIM refused with ERR");
        }
        in_buf.write("GEN 3 temperature=0 1,2,3\n");
        require(out_buf.wait_lines(1, "DONE "), std::string(rc.id) + ": GEN after VLEND/VRECLAIM");
        in_buf.write("QUIT\n");
        in_buf.close();
        worker.join();
        require(serve_rc == 0, std::string(rc.id) + ": VLEND serve exit 0");

        const std::string proto = out_buf.full_text();
        if (expect_vision) {
            require(proto.find("vision_lend=") != std::string::npos, std::string(rc.id) + ": INFO vision_lend");
            require(proto.find("VLENT 4096") != std::string::npos, std::string(rc.id) + ": VLENT 4096");
            require(proto.find("VRECLAIMED 4096") != std::string::npos, std::string(rc.id) + ": VRECLAIMED 4096");
            // Verify embd_input works on vision-capable models.
            const int32_t seq = be->seq_new();
            std::vector<float> fake_emb(2u * static_cast<size_t>(info.n_embd), 0.1f);
            std::vector<float> logits;
            q4::seq_input si{2, nullptr, fake_emb.data(), nullptr};
            q4::append_options ao;
            ao.logits = q4::logits_mode::last;
            ao.logits_out = &logits;
            be->append(seq, si, ao);
            require(logits.size() == kVocab, std::string(rc.id) + ": embd_input produced logits");
            be->seq_free(seq);
        } else {
            require(proto.find("vision_lend=") == std::string::npos, "hy4 must omit INFO vision_lend");
            require(proto.find("vision=none") != std::string::npos, "hy4 must emit vision=none");
        }
    }
}

// Thin proxy backend that exercises MTP draft/verify/rollback through q4::run_ids and q4::serve_session
// against real plug-in module states (including recurrent KDA/GDP/HC layers).
class ProxyMtpBackend final : public q4::backend {
public:
    explicit ProxyMtpBackend(q4::backend &inner) : inner_(inner), info_(inner.info()) {
        info_.mtp = true;
    }

    const q4::backend_info &info() const override { return info_; }
    q4::backend_memory memory() const override { return inner_.memory(); }
    q4::backend_counters counters() const override { return inner_.counters(); }
    int32_t seq_new() override { return inner_.seq_new(); }
    void seq_free(int32_t seq) override { inner_.seq_free(seq); }
    void seq_clear(int32_t seq) override { inner_.seq_clear(seq); }
    void seq_copy(int32_t src, int32_t dst) override { inner_.seq_copy(src, dst); }
    int64_t seq_len(int32_t seq) const override { return inner_.seq_len(seq); }
    q4::append_result append(int32_t seq, const q4::seq_input &in, const q4::append_options &opt) override {
        return inner_.append(seq, in, opt);
    }
    void step_batch(const std::vector<q4::step_input> &in) override { inner_.step_batch(in); }
    bool grouped_verify() const override { return inner_.grouped_verify(); }
    void append_batch(const std::vector<q4::append_entry> &entries) override { inner_.append_batch(entries); }
    void window_keep(int32_t seq, int64_t len) override { inner_.window_keep(seq, len); }
    q4::restore_point rp_take(int32_t seq) override { return inner_.rp_take(seq); }
    void rp_free(int32_t rp) override { inner_.rp_free(rp); }
    void seq_restore(int32_t seq, int32_t rp) override { inner_.seq_restore(seq, rp); }
    bool state_io() const override { return inner_.state_io(); }
    void seq_write(int32_t seq, std::vector<uint8_t> &out) const override { inner_.seq_write(seq, out); }
    void seq_read(int32_t seq, const uint8_t *data, size_t n) override { inner_.seq_read(seq, data, n); }
    void rp_write(int32_t rp, std::vector<uint8_t> &out) const override { inner_.rp_write(rp, out); }
    q4::restore_point rp_read(const uint8_t *data, size_t n) override { return inner_.rp_read(data, n); }

    int32_t draft(int32_t /*seq*/, int32_t last, int32_t n_max, float /*p_min*/,
                  std::vector<int32_t> &out) override {
        out.clear();
        const int32_t n = std::min<int32_t>(n_max, 3);
        const int32_t nv = static_cast<int32_t>(info_.n_vocab);
        for (int32_t i = 0; i < n; ++i) {
            out.push_back((last + i + 1) % nv);
        }
        return n;
    }

private:
    q4::backend &inner_;
    q4::backend_info info_;
};

void check_spec_draft_parity(const std::string &path, const RecipeCase &rc) {
    maya::exec::module_backend_options opt;
    opt.model_path = path;
    opt.backend_name = "cpu";
    opt.n_ctx = 128;
    opt.n_seq_max = 2;
    opt.repeatable = true;
    auto be = maya::exec::make_module_backend(opt);

    const std::vector<int32_t> prompt = {1, 2, 3, 4, 1, 2, 3, 4, 1, 2};
    q4::ids_run_options off_o;
    off_o.ids = prompt;
    off_o.n_predict = 8;
    off_o.chunk = 8;
    const auto ref = q4::run_ids(*be, off_o);
    require(ref.out.size() == 8u, std::string(rc.id) + ": spec ref token count");

    // 1. Lookup drafting bit-exact vs off.
    q4::ids_run_options lk_o = off_o;
    lk_o.draft.lookup = true;
    lk_o.draft.window = 4;
    const auto lk_res = q4::run_ids(*be, lk_o);
    require(lk_res.out == ref.out, std::string(rc.id) + ": lookup drafting bit-exact vs off");

    // 2. MTP speculative draft + verify + rollback bit-exact vs off via run_ids and serve_session.
    ProxyMtpBackend mtp_be(*be);
    q4::ids_run_options mtp_o = off_o;
    mtp_o.draft.mtp = true;
    mtp_o.draft.window = 4;
    mtp_o.draft.min_p = 0.0f;
    const auto mtp_res = q4::run_ids(mtp_be, mtp_o);
    require(mtp_res.out == ref.out, std::string(rc.id) + ": MTP draft/verify/rollback bit-exact vs off");
    require(mtp_res.draft_stats.find("offered=") != std::string::npos,
            std::string(rc.id) + ": MTP draft_stats reported");

    q4::serve_options so;
    so.engine_kind = rc.id;
    so.arch = rc.arch;
    so.kv = mtp_be.info().kv_type;
    so.spec = "mtp";
    so.mtp = true;
    so.path = "module";
    so.n_ctx = 128;
    so.prefill_chunk = 8;
    so.draft.mtp = true;
    so.draft.window = 4;
    so.draft.min_p = 0.0f;

    q4test::pipe_in in_buf;
    SyncOutBuf out_buf;
    std::istream in(&in_buf);
    std::ostream out(&out_buf);
    std::ostringstream log;
    int serve_rc = -1;
    std::thread worker([&] {
        q4::serve_session sess(mtp_be, so, in, out, log);
        serve_rc = sess.run();
        out_buf.close();
    });

    require(out_buf.wait_lines(1, "READY "), std::string(rc.id) + ": READY for MTP serve");
    in_buf.write("GEN 8 temperature=0 1,2,3,4,1,2,3,4,1,2\n");
    require(out_buf.wait_lines(1, "DONE "), std::string(rc.id) + ": MTP serve DONE");
    in_buf.write("QUIT\n");
    in_buf.close();
    worker.join();
    require(serve_rc == 0, std::string(rc.id) + ": MTP serve exit 0");

    const std::string proto = out_buf.full_text();
    require(proto.find("spec=mtp") != std::string::npos, std::string(rc.id) + ": INFO spec=mtp");
    require(proto.find("mtp=1") != std::string::npos, std::string(rc.id) + ": INFO mtp=1");
    std::vector<int32_t> serve_toks;
    std::istringstream iss(proto);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.rfind("T ", 0) == 0) {
            std::istringstream ls(line);
            std::string tag;
            int32_t tok = -1;
            ls >> tag >> tok;
            serve_toks.push_back(tok);
        }
    }
    require(serve_toks == ref.out, std::string(rc.id) + ": MTP serve tokens bit-exact vs off");
}

}  // namespace

int main() {
    try {
        ScopedTempDir tmp;
        const std::string mmproj_ok = tmp.file("mmproj-ok.gguf");
        const std::string mmproj_bad = tmp.file("mmproj-bad.gguf");
        write_mini_mmproj(mmproj_ok, kE, 14, 2);
        write_mini_mmproj(mmproj_bad, kE * 2u, 14, 2);

        for (const auto &rc : kCases) {
            const std::string path = tmp.file(std::string(rc.id) + ".gguf");
            const std::string keep = tmp.file(std::string(rc.id) + ".q4cv");
            const auto pdims = maya_test_prod::write_compact_prod_model_gguf(
                path, rc.id, kVocab, /*with_tokenizer=*/true, /*tp_divisible=*/false,
                /*hy4_arch=*/"hy4_flash");
            const std::string mm_ok  = tmp.file(std::string("mmproj-ok-") + rc.id + ".gguf");
            const std::string mm_bad = tmp.file(std::string("mmproj-bad-") + rc.id + ".gguf");
            write_mini_mmproj(mm_ok, pdims.n_embd, 14, 2);
            write_mini_mmproj(mm_bad, pdims.n_embd * 2u, 14, 2);
            check_parallel_and_state(path, rc, keep);
            check_vision_vlend(path, rc, mm_ok, mm_bad);
            check_spec_draft_parity(path, rc);
            std::cout << "  PASS  w33_primitives/" << rc.id
                      << " (--parallel 4 + Q4RS + Q4RF + serve rid= + Q4CV + VLEND/VRECLAIM + MTP/lookup spec)\n";
        }
        (void) &write_recipe_fixture;
        (void) mmproj_ok;
        (void) mmproj_bad;
        std::cout << "q4_w33_primitives_test: ALL PASS\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
