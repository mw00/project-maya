// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
//
// Deterministic multi-slot parallel-MTP isolation and exact-parity test (#1692):
//   1. Policy gates for parallel > 1 auto-MTP and per-slot verify (qwen4moe, glm53, nemochonk).
//   2. CPU backend multi-slot (--parallel 3) MTP serve_session exact token parity vs solo runs.
//   3. Real q4_dev_backend (via emulated GPU provider on Unix) per-slot draft_buf_ and
//      mtp_pool_save_ non-aliasing proof + interleaved draft_p bit-exact parity + live
//      --parallel 3 grouped_verify MTP serve_session exact parity vs solo single-slot decode.



#include "q4_backend.h"
#include "gpu/q4a_head.h"
#include "q4_dev.h"
#include "q4_draft.h"
#include "q4_draft_cal.h"
#include "q4_model.h"
#include "q4_modes.h"
#include "q4_serve.h"
#include "src/exec/runtime_policy.h"
#include "src/exec/state_tx_guards.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <streambuf>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

int g_ok   = 0;
int g_fail = 0;

void expect_true(bool ok, const char *what, int line) {
    if (ok) {
        ++g_ok;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [p3e_1692:%d] %s\n", line, what);
    }
}

#define VERIFY(cond) expect_true((cond), #cond, __LINE__)

// Compact self-contained GGUF v3 binary serializer for deterministic synthetic MTP tests.
class TinyGgufBuilder {
  public:
    void add_str(const std::string &key, const std::string &val) {
        push_str(kv_, key);
        push_u32(kv_, 8u);
        push_str(kv_, val);
        ++n_kv_;
    }
    void add_u32(const std::string &key, uint32_t val) {
        push_str(kv_, key);
        push_u32(kv_, 4u);
        push_u32(kv_, val);
        ++n_kv_;
    }
    void add_f32(const std::string &key, float val) {
        push_str(kv_, key);
        push_u32(kv_, 6u);
        push_f32(kv_, val);
        ++n_kv_;
    }
    void add_u32_vec(const std::string &key, const std::vector<uint32_t> &vals) {
        push_str(kv_, key);
        push_u32(kv_, 9u);
        push_u32(kv_, 4u);
        push_u64(kv_, static_cast<uint64_t>(vals.size()));
        for (uint32_t v : vals) push_u32(kv_, v);
        ++n_kv_;
    }
    void add_i32_vec(const std::string &key, const std::vector<int32_t> &vals) {
        push_str(kv_, key);
        push_u32(kv_, 9u);
        push_u32(kv_, 5u);
        push_u64(kv_, static_cast<uint64_t>(vals.size()));
        for (int32_t v : vals) push_u32(kv_, static_cast<uint32_t>(v));
        ++n_kv_;
    }
    void add_str_vec(const std::string &key, const std::vector<std::string> &vals) {
        push_str(kv_, key);
        push_u32(kv_, 9u);
        push_u32(kv_, 8u);
        push_u64(kv_, static_cast<uint64_t>(vals.size()));
        for (const std::string &s : vals) push_str(kv_, s);
        ++n_kv_;
    }
    void add_tensor_f32(const std::string &name, const std::vector<uint64_t> &dims, uint64_t salt, bool neg_only = false) {
        uint64_t count = 1u;
        for (uint64_t d : dims) count *= d;
        TensorSpec t;
        t.name = name;
        t.dims = dims;
        t.data.resize(static_cast<size_t>(count));
        uint64_t st = 0x9e3779b97f4a7c15ull ^ salt;
        for (size_t i = 0; i < t.data.size(); ++i) {
            st = st * 6364136223846793005ull + 1442695040888963407ull;
            const double unit = static_cast<double>((st >> 11) & ((1ull << 53) - 1ull)) / static_cast<double>(1ull << 53);
            const float val = neg_only ? static_cast<float>(-0.20 - 0.15 * unit) : static_cast<float>((unit - 0.5) * 0.24);
            t.data[i] = val;
        }
        tensors_.push_back(std::move(t));
    }

    void write_file(const std::string &path) const {
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        push_u32(hdr, 3u);
        push_u64(hdr, static_cast<uint64_t>(tensors_.size()));
        push_u64(hdr, n_kv_);
        hdr.insert(hdr.end(), kv_.begin(), kv_.end());

        uint64_t offset = 0u;
        for (const TensorSpec &t : tensors_) {
            push_str(hdr, t.name);
            push_u32(hdr, static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) push_u64(hdr, d);
            push_u32(hdr, 0u);  // F32
            push_u64(hdr, offset);
            const uint64_t raw_bytes = static_cast<uint64_t>(t.data.size()) * sizeof(float);
            offset = (offset + raw_bytes + 31u) & ~uint64_t(31u);
        }
        while ((hdr.size() & 31u) != 0u) hdr.push_back(0u);

        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        for (const TensorSpec &t : tensors_) {
            const size_t raw_bytes = t.data.size() * sizeof(float);
            out.write(reinterpret_cast<const char *>(t.data.data()), static_cast<std::streamsize>(raw_bytes));
            const size_t pad = ((raw_bytes + 31u) & ~size_t(31u)) - raw_bytes;
            static const char kZeros[32] = {};
            if (pad > 0u) out.write(kZeros, static_cast<std::streamsize>(pad));
        }
        out.flush();
    }

  private:
    struct TensorSpec {
        std::string           name;
        std::vector<uint64_t> dims;
        std::vector<float>    data;
    };

    static void push_u32(std::vector<uint8_t> &b, uint32_t v) {
        for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
    }
    static void push_u64(std::vector<uint8_t> &b, uint64_t v) {
        for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
    }
    static void push_f32(std::vector<uint8_t> &b, float v) {
        uint32_t bits = 0u;
        std::memcpy(&bits, &v, sizeof(bits));
        push_u32(b, bits);
    }
    static void push_str(std::vector<uint8_t> &b, const std::string &s) {
        push_u64(b, static_cast<uint64_t>(s.size()));
        b.insert(b.end(), s.begin(), s.end());
    }

    std::vector<uint8_t>    kv_;
    uint64_t                n_kv_ = 0u;
    std::vector<TensorSpec> tensors_;
};

void build_tiny_mtp_model(const std::string &path) {
    constexpr uint32_t kE = 64u, kH = 4u, kKVH = 2u, kHD = 32u, kHC = 2u, kHCLR = 4u;
    constexpr uint32_t kNE = 4u, kNEU = 2u, kFFExp = 32u, kFFSh = 32u, kNFF = 64u;
    constexpr uint32_t kConv = 4u, kState = 16u, kGroups = 2u, kDtRank = 4u;
    constexpr uint32_t kIdxH = 2u, kIdxD = 32u, kRatio = 4u, kV = 64u;
    constexpr uint32_t kTrunk = 2u, kMtp = 1u;
    const uint64_t hc_dim   = kE * kHC;
    const uint64_t nq       = kHD * kH;
    const uint64_t nkv      = kHD * kKVH;
    const uint64_t val_dim  = kState * kDtRank;
    const uint64_t conv_dim = 2u * kGroups * kState + val_dim;

    TinyGgufBuilder g;
    g.add_str("general.architecture", "qwen4exp");
    g.add_str("general.name", "p3e-1692-tiny-mtp");
    g.add_u32("qwen4exp.context_length", 256u);
    g.add_u32("qwen4exp.embedding_length", kE);
    g.add_u32("qwen4exp.block_count", kTrunk + kMtp);
    g.add_u32("qwen4exp.nextn_predict_layers", kMtp);
    g.add_u32("qwen4exp.feed_forward_length", kNFF);
    g.add_u32("qwen4exp.attention.head_count", kH);
    g.add_u32("qwen4exp.attention.head_count_kv", kKVH);
    g.add_u32("qwen4exp.attention.key_length", kHD);
    g.add_u32("qwen4exp.attention.value_length", kHD);
    g.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    g.add_u32("qwen4exp.rope.dimension_count", 16u);
    g.add_f32("qwen4exp.rope.freq_base", 1000000.0f);
    g.add_i32_vec("qwen4exp.rope.dimension_sections", {3, 3, 2, 0});
    g.add_u32("qwen4exp.full_attention_interval", 2u);
    g.add_u32_vec("qwen4exp.attention.recurrent_layers", {1u, 0u, 0u});
    g.add_u32_vec("qwen4exp.attention.compress_ratios", {0u, kRatio, kRatio});
    g.add_u32("qwen4exp.expert_count", kNE);
    g.add_u32("qwen4exp.expert_used_count", kNEU);
    g.add_u32("qwen4exp.expert_feed_forward_length", kFFExp);
    g.add_u32("qwen4exp.expert_shared_feed_forward_length", kFFSh);
    g.add_u32("qwen4exp.ssm.conv_kernel", kConv);
    g.add_u32("qwen4exp.ssm.state_size", kState);
    g.add_u32("qwen4exp.ssm.group_count", kGroups);
    g.add_u32("qwen4exp.ssm.time_step_rank", kDtRank);
    g.add_u32("qwen4exp.ssm.inner_size", static_cast<uint32_t>(val_dim));
    g.add_u32("qwen4exp.hyper_connection.count", kHC);
    g.add_u32("qwen4exp.hyper_connection.low_rank", kHCLR);
    g.add_u32("qwen4exp.attention.indexer.head_count", kIdxH);
    g.add_u32("qwen4exp.attention.indexer.key_length", kIdxD);
    g.add_u32("qwen4exp.attention.indexer.top_k", 32u);
    std::vector<std::string> vocab(kV);
    for (uint32_t i = 0; i < kV; ++i) vocab[i] = "tok_" + std::to_string(i);
    g.add_str("tokenizer.ggml.model", "gpt2");
    g.add_str("tokenizer.ggml.pre", "qwen4");
    g.add_str_vec("tokenizer.ggml.tokens", vocab);

    uint64_t salt = 101u;
    g.add_tensor_f32("token_embd.weight", {kE, kV}, salt++);
    g.add_tensor_f32("output.weight", {kE, kV}, salt++);
    g.add_tensor_f32("output_hc_norm.weight", {kE, kHC}, salt++);
    g.add_tensor_f32("output_hc_down.weight", {hc_dim, kHCLR}, salt++);
    g.add_tensor_f32("output_hc_up.weight", {kHCLR, hc_dim}, salt++);

    for (uint32_t il = 0; il < kTrunk + kMtp; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        g.add_tensor_f32(p + "hc_attn_norm.weight", {kE, kHC}, salt++);
        g.add_tensor_f32(p + "hc_attn_up.weight", {kHCLR, hc_dim}, salt++);
        g.add_tensor_f32(p + "hc_attn_down_inject.weight", {hc_dim, kHCLR + kHC}, salt++);
        g.add_tensor_f32(p + "hc_ffn_norm.weight", {kE, kHC}, salt++);
        g.add_tensor_f32(p + "hc_ffn_up.weight", {kHCLR, hc_dim}, salt++);
        g.add_tensor_f32(p + "hc_ffn_down_inject.weight", {hc_dim, kHCLR + kHC}, salt++);
        if (il == 0u) {
            g.add_tensor_f32(p + "attn_qkv_gate.weight", {kE, conv_dim + val_dim}, salt++);
            g.add_tensor_f32(p + "ssm_conv1d.weight", {kConv, conv_dim}, salt++);
            g.add_tensor_f32(p + "ssm_dt.bias", {kDtRank}, salt++);
            g.add_tensor_f32(p + "ssm_a", {kDtRank}, salt++, true);
            g.add_tensor_f32(p + "ssm_beta_alpha.weight", {kE, 2u * kDtRank}, salt++);
            g.add_tensor_f32(p + "ssm_norm.weight", {kState}, salt++);
            g.add_tensor_f32(p + "ssm_out.weight", {val_dim, kE}, salt++);
        } else {
            g.add_tensor_f32(p + "attn_q.weight", {kE, 2u * nq}, salt++);
            g.add_tensor_f32(p + "attn_k.weight", {kE, nkv}, salt++);
            g.add_tensor_f32(p + "attn_v.weight", {kE, nkv}, salt++);
            g.add_tensor_f32(p + "attn_output.weight", {nq, kE}, salt++);
            g.add_tensor_f32(p + "attn_q_norm.weight", {kHD}, salt++);
            g.add_tensor_f32(p + "attn_k_norm.weight", {kHD}, salt++);
            g.add_tensor_f32(p + "indexer.q_proj.weight", {kE, kIdxH * kIdxD}, salt++);
            g.add_tensor_f32(p + "indexer.k_proj.weight", {kE, kIdxD}, salt++);
            g.add_tensor_f32(p + "indexer.q_norm.weight", {kIdxD}, salt++);
            g.add_tensor_f32(p + "indexer.k_norm.weight", {kIdxD}, salt++);
        }
        g.add_tensor_f32(p + "ffn_gate_inp.weight", {kE, kNE}, salt++);
        g.add_tensor_f32(p + "ffn_down_exps.weight", {kFFExp, kE, kNE}, salt++);
        g.add_tensor_f32(p + "ffn_gate_up_exps.weight", {kE, 2u * kFFExp, kNE}, salt++);
        g.add_tensor_f32(p + "ffn_gate_inp_shexp.weight", {kE}, salt++);
        g.add_tensor_f32(p + "ffn_gate_shexp.weight", {kE, kFFSh}, salt++);
        g.add_tensor_f32(p + "ffn_up_shexp.weight", {kE, kFFSh}, salt++);
        g.add_tensor_f32(p + "ffn_down_shexp.weight", {kFFSh, kE}, salt++);
        if (il >= kTrunk) {
            g.add_tensor_f32(p + "nextn.eh_proj.weight", {2u * kE, kE}, salt++);
            g.add_tensor_f32(p + "nextn.enorm.weight", {kE}, salt++);
            g.add_tensor_f32(p + "nextn.hnorm.weight", {kE, kHC}, salt++);
            g.add_tensor_f32(p + "nextn.hc_head_norm.weight", {kE, kHC}, salt++);
            g.add_tensor_f32(p + "nextn.hc_head_down.weight", {hc_dim, kHCLR}, salt++);
            g.add_tensor_f32(p + "nextn.hc_head_up.weight", {kHCLR, hc_dim}, salt++);
        }
    }
    g.write_file(path);
}

// Minimal blocking line pipe for deterministic serve_session testing.
class LineQueueBuf : public maya::exec::InterruptibleStreamBuf {
  public:
    void feed(const std::string &s) {
        std::lock_guard<std::mutex> lk(mu_);
        pending_.append(s);
        cv_.notify_all();
    }
    void finish() {
        std::lock_guard<std::mutex> lk(mu_);
        eof_ = true;
        cv_.notify_all();
    }
    void interrupt_read() noexcept override {
        try { finish(); } catch (...) {}
    }

  protected:
    int_type underflow() override {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !pending_.empty() || eof_; });
        if (pending_.empty()) return traits_type::eof();
        chunk_.swap(pending_);
        pending_.clear();
        setg(chunk_.data(), chunk_.data(), chunk_.data() + chunk_.size());
        return traits_type::to_int_type(*gptr());
    }

  private:
    std::mutex              mu_;
    std::condition_variable cv_;
    std::string             pending_;
    std::string             chunk_;
    bool                    eof_ = false;
};

class LineCaptureBuf : public std::streambuf {
  public:
    bool wait_prefix_count(size_t need, const std::string &prefix) {
        std::unique_lock<std::mutex> lk(mu_);
        return cv_.wait_for(lk, std::chrono::seconds(30), [&] {
            size_t cnt = 0u;
            for (const std::string &ln : lines_) {
                if (ln.rfind(prefix, 0) == 0) ++cnt;
            }
            return cnt >= need || closed_;
        });
    }
    std::vector<std::string> snapshot() {
        std::lock_guard<std::mutex> lk(mu_);
        return lines_;
    }
    void mark_closed() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        cv_.notify_all();
    }

  protected:
    int_type overflow(int_type ch) override {
        if (ch == traits_type::eof()) return traits_type::not_eof(ch);
        const char c = static_cast<char>(ch);
        std::lock_guard<std::mutex> lk(mu_);
        if (c == '\n') {
            lines_.push_back(std::move(cur_));
            cur_.clear();
            cv_.notify_all();
        } else {
            cur_.push_back(c);
        }
        return ch;
    }

  private:
    std::mutex               mu_;
    std::condition_variable  cv_;
    std::string              cur_;
    std::vector<std::string> lines_;
    bool                     closed_ = false;
};

std::string format_ids(const std::vector<int32_t> &ids) {
    std::string s;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) s.push_back(',');
        s += std::to_string(ids[i]);
    }
    return s;
}

std::map<int, std::vector<int32_t>> extract_rid_tokens(const std::vector<std::string> &lines, uint64_t &total_offered,
                                                       bool &saw_mtp_info, bool &saw_multi) {
    std::map<int, std::vector<int32_t>> out;
    total_offered = 0u;
    saw_mtp_info  = false;
    saw_multi     = false;
    for (const std::string &ln : lines) {
        if (ln.find("INFO ") == 0 && ln.find("spec=mtp") != std::string::npos &&
            ln.find("mtp=1") != std::string::npos) {
            saw_mtp_info = true;
        }
        if (ln.find("READY ") == 0 && ln.find("multi=3") != std::string::npos) {
            saw_multi = true;
        }
        std::istringstream iss(ln);
        std::string kind;
        int rid = 0;
        if (!(iss >> kind >> rid)) continue;
        if (kind == "T") {
            int32_t tok = -1;
            if (iss >> tok) out[rid].push_back(tok);
        } else if (kind == "DONE") {
            int64_t gen = 0, pr = 0, kept = 0, off = 0;
            double pms = 0.0, dms = 0.0;
            std::string fin;
            if (iss >> gen >> pr >> pms >> dms >> fin >> kept >> off) {
                if (off > 0) total_offered += static_cast<uint64_t>(off);
            }
        }
    }
    return out;
}

void test_1692_policy_gates() {
    // 1. Parallel auto-MTP policy helper across parallel = 1, 2, 4.
    VERIFY(maya::policy::parallel_auto_mtp_allowed("auto", true, false, 1));
    VERIFY(maya::policy::parallel_auto_mtp_allowed("auto", true, false, 2));
    VERIFY(maya::policy::parallel_auto_mtp_allowed("auto", true, false, 4));
    VERIFY(!maya::policy::parallel_auto_mtp_allowed("off", true, false, 2));
    VERIFY(!maya::policy::parallel_auto_mtp_allowed("auto", true, true, 2));
    VERIFY(!maya::policy::parallel_auto_mtp_allowed("auto", false, false, 2));
    VERIFY(!maya::policy::parallel_auto_mtp_allowed("auto", true, false, 0));

    // 2. Per-slot verify policy must be enabled for --drafting auto with --parallel > 1 on multi-GPU.
    VERIFY(maya::policy::per_slot_verify_enabled(true, 2, true, "auto", 2));
    VERIFY(maya::policy::per_slot_verify_enabled(true, 4, true, "mtp", 3));
    VERIFY(!maya::policy::per_slot_verify_enabled(true, 2, true, "off", 2));
    VERIFY(!maya::policy::per_slot_verify_enabled(true, 2, false, "auto", 2));
    VERIFY(!maya::policy::per_slot_verify_enabled(true, 1, true, "auto", 2));
    VERIFY(!maya::policy::per_slot_verify_enabled(true, 2, true, "auto", 1));

    // 3. choose_drafting auto enables MTP on GPU backends when model has MTP and stays off on --drafting off.
    for (const char *be_name : {"cuda", "hip", "sycl"}) {
        q4::drafting_request rq;
        rq.mode         = "auto";
        rq.has_mtp      = true;
        rq.backend_name = be_name;
        std::ostringstream log;
        const q4::drafting_choice dc = q4::choose_drafting(rq, {}, log);
        VERIFY(dc.mtp);
        VERIFY(!dc.lookup);
        VERIFY(dc.window >= 2);
    }
    {
        q4::drafting_request rq;
        rq.mode         = "off";
        rq.has_mtp      = true;
        rq.backend_name = "cuda";
        std::ostringstream log;
        const q4::drafting_choice dc = q4::choose_drafting(rq, {}, log);
        VERIFY(!dc.mtp && !dc.lookup);
    }
    {
        q4::drafting_request rq;
        rq.mode         = "auto";
        rq.has_mtp      = true;
        rq.backend_name = "cpu";
        std::ostringstream log;
        const q4::drafting_choice dc = q4::choose_drafting(rq, {}, log);
        VERIFY(!dc.mtp && !dc.lookup);
    }
}

void run_parallel_serve_parity(q4::backend &be, const std::vector<std::vector<int32_t>> &prompts,
                               const std::vector<std::vector<int32_t>> &solo_expected, int n_gen, const char *label) {
    q4::serve_options so;
    so.engine_kind   = "qwen4moe";
    so.arch          = "qwen4exp";
    so.kv            = "f32";
    so.spec          = "mtp";
    so.mtp           = true;
    so.n_ctx         = 128;
    so.parallel      = 3;
    so.prefill_chunk = 64;
    so.draft.mtp     = true;
    so.draft.window  = 4;
    so.draft.n_min   = 2;
    so.draft.min_p   = 0.0f;

    LineQueueBuf in_buf;
    LineCaptureBuf out_buf;
    std::istream in(&in_buf);
    std::ostream out(&out_buf);
    std::ostringstream log;
    int rc = -1;
    std::thread worker([&] {
        q4::serve_session sess(be, so, in, out, log);
        rc = sess.run();
        out_buf.mark_closed();
    });

    VERIFY(out_buf.wait_prefix_count(1u, "READY "));
    for (size_t i = 0; i < prompts.size(); ++i) {
        in_buf.feed("GEN " + std::to_string(n_gen) + " rid=" + std::to_string(i + 1u) +
                    " temperature=0 spec=4 spec_n_min=2 spec_min_p=0 " + format_ids(prompts[i]) + "\n");
    }
    VERIFY(out_buf.wait_prefix_count(prompts.size(), "DONE "));
    in_buf.feed("QUIT\n");
    in_buf.finish();
    worker.join();

    VERIFY(rc == 0);
    uint64_t total_offered = 0u;
    bool saw_mtp_info      = false;
    bool saw_multi         = false;
    const auto got         = extract_rid_tokens(out_buf.snapshot(), total_offered, saw_mtp_info, saw_multi);
    VERIFY(saw_mtp_info);
    VERIFY(saw_multi);
    VERIFY(total_offered > 0u);
    for (size_t i = 0; i < prompts.size(); ++i) {
        const auto it = got.find(static_cast<int>(i + 1u));
        const bool match = (it != got.end() && it->second == solo_expected[i]);
        if (!match) {
            std::fprintf(stderr, "FAIL [%s] rid=%zu token mismatch\n", label, i + 1u);
        }
        VERIFY(match);
    }
}

#if defined(Q4_TEST_HAS_EMU)
// Delegating wrapper over emulated q4_dev_ops that records per-slot draft_buf_ and
// mtp_pool_save_ addresses to prove strict per-slot memory isolation in q4_dev_backend.cpp.
class AuditDevOps final : public q4_dev_ops {
  public:
    explicit AuditDevOps(std::unique_ptr<q4_dev_ops> inner) : inner_(std::move(inner)) {}

    struct Trace {
        std::vector<uintptr_t> draft_stop_addrs;
        std::vector<uintptr_t> draft_tok_addrs;
        std::vector<uintptr_t> draft_scratch_addrs;
        std::vector<uintptr_t> pool_copy_dsts;
        std::vector<uintptr_t> pool_copy_srcs;
    };

    Trace &trace() { return trace_; }
    void clear_trace() { trace_ = Trace{}; }

    const maya_backend_ops_v1 *table() const override { return inner_->table(); }
    std::string fast_entries(int d) const override { return inner_->fast_entries(d); }
    void fb(const q4_launch &l, const q4a_fb &a) override { inner_->fb(l, a); }
    void mm_multi(const q4_launch &l, const q4a_mm *a, int n) override { inner_->mm_multi(l, a, n); }
    void hc_combine_norm(const q4_launch &l, const q4a_hc_combine &c, const q4a_norm &n) override {
        inner_->hc_combine_norm(l, c, n);
    }
    bool window_commit(const q4_launch &l, const q4a_win_commit &a) override { return inner_->window_commit(l, a); }
    bool argmax_rows(const q4_launch &l, const float *logits, int32_t n_rows, int32_t n_vocab, void *scratch,
                     int32_t *out_dev) override {
        return inner_->argmax_rows(l, logits, n_rows, n_vocab, scratch, out_dev);
    }
    int n_devices() const override { return inner_->n_devices(); }
    q4_dev_info info(int dev) const override { return inner_->info(dev); }
    void *alloc(int dev, size_t bytes, q4_mem kind) override { return inner_->alloc(dev, bytes, kind); }
    void release(int dev, void *p, q4_mem kind) override { inner_->release(dev, p, kind); }
    q4_release_outcome release_checked(int dev, void *p, q4_mem kind, std::string *err_out = nullptr) noexcept override {
        return inner_->release_checked(dev, p, kind, err_out);
    }
    bool adopt_deferred_release(int dev, void *p, q4_mem kind, maya_reclaim_cb_v1 on_reclaimed, void *user) noexcept override {
        return inner_->adopt_deferred_release(dev, p, kind, on_reclaimed, user);
    }
    void reserve_retained_release_slots(size_t extra_slots) override {
        inner_->reserve_retained_release_slots(extra_slots);
    }
    void release_retained_release_slots(size_t count = 1u) noexcept override {
        inner_->release_retained_release_slots(count);
    }
    uint64_t fitq_scratch_generation(int dev) const override { return inner_->fitq_scratch_generation(dev); }
    uint64_t graph_scratch_generation(int dev) const override { return inner_->graph_scratch_generation(dev); }
    void *mapped_host_base(void *m) const override { return inner_->mapped_host_base(m); }
    void *device_ptr(void *m) const override { return inner_->device_ptr(m); }
    void copy(const q4_launch &l, void *dst, const void *src, size_t n) override {
        if (n >= 64u && n <= 65536u) {
            trace_.pool_copy_dsts.push_back(reinterpret_cast<uintptr_t>(dst));
            trace_.pool_copy_srcs.push_back(reinterpret_cast<uintptr_t>(src));
        }
        inner_->copy(l, dst, src, n);
    }
    void copy_peer(int dst_dev, void *dst, int src_dev, const void *src, size_t n) override {
        inner_->copy_peer(dst_dev, dst, src_dev, src, n);
    }
    void fill(const q4_launch &l, void *dst, int byte, size_t n) override { inner_->fill(l, dst, byte, n); }
    int event_record(const q4_launch &l) override { return inner_->event_record(l); }
    void event_wait(const q4_launch &l, int ev) override { inner_->event_wait(l, ev); }
    bool event_done(int ev) override { return inner_->event_done(ev); }
    void event_free(int ev) override { inner_->event_free(ev); }
    void sync(const q4_launch &l) override { inner_->sync(l); }
    void graph_begin(const q4_launch &l) override { inner_->graph_begin(l); }
    int graph_end(const q4_launch &l) override { return inner_->graph_end(l); }
    void graph_launch(const q4_launch &l, int graph) override { inner_->graph_launch(l, graph); }
    void graph_free(int graph) override { inner_->graph_free(graph); }
    void mm(const q4_launch &l, const q4a_mm &a) override { inner_->mm(l, a); }
    void quant_q8(const q4_launch &l, const q4a_mm &a) override { inner_->quant_q8(l, a); }
    void norm(const q4_launch &l, const q4a_norm &a) override { inner_->norm(l, a); }
    void rope(const q4_launch &l, const q4a_rope &a) override { inner_->rope(l, a); }
    void elem(const q4_launch &l, const q4a_elem &a) override { inner_->elem(l, a); }
    void steer(const q4_launch &l, const q4a_steer &a) override { inner_->steer(l, a); }
    void hc_up_mix(const q4_launch &l, const q4a_hc &a) override { inner_->hc_up_mix(l, a); }
    void hc_combine(const q4_launch &l, const q4a_hc &a) override { inner_->hc_combine(l, a); }
    void router(const q4_launch &l, const q4a_router &a) override { inner_->router(l, a); }
    void moe_count(const q4_launch &l, const q4a_moe &a) override { inner_->moe_count(l, a); }
    void moe_scan(const q4_launch &l, const q4a_moe &a) override { inner_->moe_scan(l, a); }
    void moe_fill(const q4_launch &l, const q4a_moe &a) override { inner_->moe_fill(l, a); }
    void moe_up(const q4_launch &l, const q4a_moe &a) override { inner_->moe_up(l, a); }
    void moe_down(const q4_launch &l, const q4a_moe &a) override { inner_->moe_down(l, a); }
    void attn_prep(const q4_launch &l, const q4a_attn_prep &a) override { inner_->attn_prep(l, a); }
    void qsa_pool(const q4_launch &l, const q4a_qsa &a) override { inner_->qsa_pool(l, a); }
    void qsa_score(const q4_launch &l, const q4a_qsa &a) override { inner_->qsa_score(l, a); }
    void qsa_topk(const q4_launch &l, const q4a_qsa &a) override { inner_->qsa_topk(l, a); }
    void attn(const q4_launch &l, const q4a_attn &a) override { inner_->attn(l, a); }
    void attn_merge(const q4_launch &l, const q4a_attn &a) override { inner_->attn_merge(l, a); }
    void gdn_conv(const q4_launch &l, const q4a_gdn &a) override { inner_->gdn_conv(l, a); }
    void gdn_prep(const q4_launch &l, const q4a_gdn &a) override { inner_->gdn_prep(l, a); }
    void gdn_scan(const q4_launch &l, const q4a_gdn &a) override { inner_->gdn_scan(l, a); }
    void gdn_wy(const q4_launch &l, const q4a_gdn &a) override { inner_->gdn_wy(l, a); }
    void gdn_out(const q4_launch &l, const q4a_gdn &a) override { inner_->gdn_out(l, a); }
    void ple_gate(const q4_launch &l, const q4a_ple &a) override { inner_->ple_gate(l, a); }
    void ple_conv(const q4_launch &l, const q4a_ple &a) override { inner_->ple_conv(l, a); }
    void embed(const q4_launch &l, const q4a_head &a) override { inner_->embed(l, a); }
    void mtp_in(const q4_launch &l, const q4a_head &a) override { inner_->mtp_in(l, a); }
    void draft_pick(const q4_launch &l, const q4a_head &a) override {
        trace_.draft_stop_addrs.push_back(reinterpret_cast<uintptr_t>(a.stop));
        trace_.draft_tok_addrs.push_back(reinterpret_cast<uintptr_t>(a.tokens));
        trace_.draft_scratch_addrs.push_back(reinterpret_cast<uintptr_t>(a.scratch));
        inner_->draft_pick(l, a);
    }
    void decode_rows(const q4_launch &l, const q4a_mm &a) override { inner_->decode_rows(l, a); }
    void selftest(const q4_launch &l, const q4a_selftest &a) override { inner_->selftest(l, a); }
    void reserve_fast(int d, uint64_t b) override { inner_->reserve_fast(d, b); }
    void reserve_fitq(int d, uint64_t b) override { inner_->reserve_fitq(d, b); }
    void reserve_tc(int d, const q4_tc_budget &b) override { inner_->reserve_tc(d, b); }
    bool top_rows(const q4_launch &l, const float *logits, int32_t n_rows, int32_t n_vocab, int32_t k,
                  void *scratch, void *out_dev) override {
        return inner_->top_rows(l, logits, n_rows, n_vocab, k, scratch, out_dev);
    }

  private:
    std::unique_ptr<q4_dev_ops> inner_;
    Trace                       trace_;
};

void test_dev_backend_parallel_mtp(const q4::model &model, const std::vector<std::vector<int32_t>> &prompts,
                                   int n_gen) {
    // 1. Solo single-slot baseline on emulated dev_backend (plain decode + solo draft_p).
    std::vector<std::vector<int32_t>> solo_toks(prompts.size());
    std::vector<std::vector<int32_t>> solo_drafts(prompts.size());
    std::vector<std::vector<float>>   solo_probs(prompts.size());
    std::vector<int32_t>              solo_first_tok(prompts.size(), 0);
    {
        q4::gpu_backend_options go;
        go.devices       = {0};
        go.n_ctx         = 128;
        go.n_seq_max     = 1;
        go.n_ubatch      = 64;
        go.kv_type       = "f32";
        go.repeatable    = true;
        go.mtp           = true;
        go.verify_window = 6;
        auto ops = q4::make_gpu_native_test_ops(go);
        auto be  = q4::make_dev_backend(model, go, std::move(ops));
        VERIFY(be->info().mtp);

        for (size_t i = 0; i < prompts.size(); ++i) {
            const int32_t seq = be->seq_new();
            std::vector<float> logits;
            q4::append_options ao;
            ao.logits     = q4::logits_mode::last;
            ao.logits_out = &logits;
            q4::seq_input in;
            in.tokens = prompts[i].data();
            in.n      = static_cast<int64_t>(prompts[i].size());
            be->append(seq, in, ao);
            const int32_t best = static_cast<int32_t>(
                std::max_element(logits.begin(), logits.end()) - logits.begin());
            solo_first_tok[i] = best;
            be->draft_p(seq, best, 3, 0.0f, solo_drafts[i], solo_probs[i]);
            VERIFY(solo_drafts[i].size() == 3u);
            be->seq_free(seq);

            q4::ids_run_options io;
            io.ids       = prompts[i];
            io.n_predict = n_gen;
            solo_toks[i] = q4::run_ids(*be, io).out;
        }
    }

    // 2. Multi-slot (--parallel 3) emulated dev_backend with AuditDevOps:
    //    Prove per-slot draft_buf_ and mtp_pool_save_ addresses are strictly disjoint across slots
    //    and interleaved draft_p() matches solo bit-for-bit, followed by live serve_session parity.
    for (int n_devs : {1, 2}) {
        q4::gpu_backend_options go;
        go.devices         = (n_devs == 2) ? std::vector<int>{0, 1} : std::vector<int>{0};
        go.n_ctx           = 128;
        go.n_seq_max       = 3;
        go.n_ubatch        = 64;
        go.kv_type         = "f32";
        go.repeatable      = true;
        go.mtp             = true;
        go.verify_window   = 6;
        go.per_slot_verify = true;

        auto raw_ops   = q4::make_gpu_native_test_ops(go);
        auto audit_ptr = std::make_unique<AuditDevOps>(std::move(raw_ops));
        AuditDevOps *audit = audit_ptr.get();
        auto be = q4::make_dev_backend(model, go, std::move(audit_ptr));
        VERIFY(be->info().mtp);
        VERIFY(be->grouped_verify());

        // Allocate all 3 slots concurrently and prefill distinct prompt lengths.
        std::vector<int32_t> seqs(prompts.size(), -1);
        for (size_t i = 0; i < prompts.size(); ++i) {
            seqs[i] = be->seq_new();
            std::vector<float> logits;
            q4::append_options ao;
            ao.logits     = q4::logits_mode::last;
            ao.logits_out = &logits;
            q4::seq_input in;
            in.tokens = prompts[i].data();
            in.n      = static_cast<int64_t>(prompts[i].size());
            be->append(seqs[i], in, ao);
        }

        // Interleave draft_p() across slots 0, 1, 2 and verify distinct per-slot scratch + exact parity.
        std::set<uintptr_t> seen_stop_addrs;
        std::set<uintptr_t> seen_scratch_addrs;
        std::set<uintptr_t> seen_pool_save_addrs;
        for (size_t i = 0; i < prompts.size(); ++i) {
            audit->clear_trace();
            std::vector<int32_t> d_got;
            std::vector<float>   p_got;
            be->draft_p(seqs[i], solo_first_tok[i], 3, 0.0f, d_got, p_got);
            VERIFY(d_got == solo_drafts[i]);
            VERIFY(p_got.size() == solo_probs[i].size());
            if (!p_got.empty()) {
                VERIFY(std::memcmp(p_got.data(), solo_probs[i].data(), p_got.size() * sizeof(float)) == 0);
            }
            const auto &tr = audit->trace();
            VERIFY(!tr.draft_stop_addrs.empty());
            VERIFY(!tr.draft_scratch_addrs.empty());
            // Every step within slot i uses the exact same per-slot draft_buf_ address.
            const uintptr_t stop_a    = tr.draft_stop_addrs.front();
            const uintptr_t scratch_a = tr.draft_scratch_addrs.front();
            for (uintptr_t a : tr.draft_stop_addrs) VERIFY(a == stop_a);
            for (uintptr_t a : tr.draft_scratch_addrs) VERIFY(a == scratch_a);
            seen_stop_addrs.insert(stop_a);
            seen_scratch_addrs.insert(scratch_a);
            // First medium-sized device copy in draft_p is slot -> mtp_pool_save_for(seq);
            // last copy in put_back is mtp_pool_save_for(seq) -> slot.
            if (!tr.pool_copy_dsts.empty() && !tr.pool_copy_srcs.empty()) {
                seen_pool_save_addrs.insert(tr.pool_copy_dsts.front());
            }
        }
        // All 3 slots MUST have strictly distinct non-aliasing draft_buf_ addresses!
        VERIFY(seen_stop_addrs.size() == prompts.size());
        VERIFY(seen_scratch_addrs.size() == prompts.size());
        if (seen_pool_save_addrs.size() > 0u) {
            VERIFY(seen_pool_save_addrs.size() == prompts.size());
        }
        // Check minimum spacing (>= 256 B) between adjacent slot draft buffers.
        std::vector<uintptr_t> sorted_stops(seen_stop_addrs.begin(), seen_stop_addrs.end());
        for (size_t i = 1; i < sorted_stops.size(); ++i) {
            VERIFY(sorted_stops[i] - sorted_stops[i - 1] >= 256u);
        }

        for (int32_t s : seqs) be->seq_free(s);

        // Live serve_session --parallel 3 with MTP + grouped_verify() on real q4_dev_backend!
        run_parallel_serve_parity(*be, prompts, solo_toks, n_gen,
                                  n_devs == 2 ? "dev_backend_2gpu_emu" : "dev_backend_1gpu_emu");
    }
}
#endif

}  // namespace

int main() {
#if defined(Q4_TEST_HAS_EMU) && !defined(_WIN32)
    setenv("Q4_EMU_DEVICES", "2", 1);
#endif
    test_1692_policy_gates();

    const std::string tmp_dir = (std::filesystem::temp_directory_path() /
                                 ("maya_p3e_1692_" + std::to_string(
#if defined(_WIN32)
                                                         _getpid()
#else
                                                         getpid()
#endif
                                                             )))
                                    .string();
    std::filesystem::create_directories(tmp_dir);
    const std::string gguf_path = tmp_dir + "/tiny_qwen4_mtp.gguf";
    build_tiny_mtp_model(gguf_path);

    auto model = q4::model::load(gguf_path);
    VERIFY(model && model->has_mtp());

    // Distinct prompts with distinct lengths (10, 12, 14 tokens) to stress asymmetric slot states.
    const std::vector<std::vector<int32_t>> prompts = {
        {1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
        {1, 2, 3, 4, 5, 6, 17, 18, 19, 20, 21, 22},
        {1, 2, 3, 4, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38},
    };
    constexpr int kGen = 8;

    // CPU backend baseline & --parallel 3 MTP exact parity.
    std::vector<std::vector<int32_t>> cpu_solo(prompts.size());
    {
        q4::cpu_backend_options bo;
        bo.n_ctx     = 128;
        bo.n_seq_max = 1;
        bo.n_threads = 2;
        bo.mtp       = false;
        auto be = q4::make_cpu_backend(*model, bo);
        for (size_t i = 0; i < prompts.size(); ++i) {
            q4::ids_run_options io;
            io.ids       = prompts[i];
            io.n_predict = kGen;
            cpu_solo[i]  = q4::run_ids(*be, io).out;
        }
    }
    {
        q4::cpu_backend_options bo;
        bo.n_ctx           = 128;
        bo.n_seq_max       = 3;
        bo.n_threads       = 2;
        bo.mtp             = true;
        bo.verify_window   = 6;
        bo.per_slot_verify = true;
        auto be = q4::make_cpu_backend(*model, bo);
        VERIFY(be->info().mtp);
        VERIFY(be->grouped_verify());
        run_parallel_serve_parity(*be, prompts, cpu_solo, kGen, "cpu_backend_par3");
    }

#if defined(Q4_TEST_HAS_EMU)
    test_dev_backend_parallel_mtp(*model, prompts, kGen);
#endif

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    std::printf("p3e_1692_parallel_mtp_test: %d checks passed, %d failed\n", g_ok, g_fail);
    return g_fail == 0 ? 0 : 1;
}
