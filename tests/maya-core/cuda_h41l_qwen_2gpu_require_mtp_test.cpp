// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cuda_h41l_qwen_2gpu_require_mtp_test.cpp - #2074 live 2-GPU Qwen4MoE --require-mtp regression test.
//
// Runs on 2 live CUDA GPUs (e.g. CUDA_VISIBLE_DEVICES=1,2; skips with exit 77 if < 2 GPUs visible)
// and verifies BOTH:
//   (a) --require-mtp fails closed cleanly with an informative error when a 2-GPU Qwen4MoE synthetic
//       GGUF has NO MTP tensors (checked via q4::model::load(require_mtp=true), 2-GPU
//       q4::make_gpu_backend(mtp=true), AND maya-core CLI when binary is available).
//   (b) --require-mtp succeeds on 2 GPUs (layer-split across GPU 0 and GPU 1) when MTP tensors are
//       present, produces finite logits matching 1-GPU / CPU reference, and generates valid
//       in-vocabulary MTP draft proposals via backend::draft().

#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_ref.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string & msg) {
    if (!cond) {
        throw std::runtime_error("q4_test_h41l_qwen_2gpu_require_mtp FAIL: " + msg);
    }
}

// Deterministic tiny GGUF v3 writer for synthetic Qwen4MoE (qwen4exp) models.
class MiniGgufWriter {
  public:
    void kv_str(const std::string & k, const std::string & v) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 8u);
        append_str(kv_buf_, v);
        ++n_kv_;
    }
    void kv_u32(const std::string & k, uint32_t v) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 4u);
        append_u32(kv_buf_, v);
        ++n_kv_;
    }
    void kv_f32(const std::string & k, float v) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 6u);
        append_raw(kv_buf_, &v, 4);
        ++n_kv_;
    }
    void kv_bool_arr(const std::string & k, const std::vector<uint8_t> & v) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 9u);
        append_u32(kv_buf_, 7u);
        append_u64(kv_buf_, v.size());
        for (uint8_t b : v) {
            kv_buf_.push_back(b ? 1u : 0u);
        }
        ++n_kv_;
    }
    void kv_i32_arr(const std::string & k, const std::vector<int32_t> & v) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 9u);
        append_u32(kv_buf_, 5u);
        append_u64(kv_buf_, v.size());
        for (int32_t x : v) {
            append_raw(kv_buf_, &x, 4);
        }
        ++n_kv_;
    }
    void kv_str_arr(const std::string & k, const std::vector<std::string> & v) {
        append_str(kv_buf_, k);
        append_u32(kv_buf_, 9u);
        append_u32(kv_buf_, 8u);
        append_u64(kv_buf_, v.size());
        for (const auto & s : v) {
            append_str(kv_buf_, s);
        }
        ++n_kv_;
    }

    void add_f32(const std::string & name, const std::vector<uint64_t> & dims, const std::vector<float> & data) {
        uint64_t nel = 1;
        for (uint64_t d : dims) nel *= d;
        require(nel == data.size(), "tensor element count mismatch for " + name);
        const uint64_t off = align_up(data_buf_.size(), 32u);
        data_buf_.resize(static_cast<size_t>(off), 0u);
        append_str(ti_buf_, name);
        append_u32(ti_buf_, static_cast<uint32_t>(dims.size()));
        for (uint64_t d : dims) append_u64(ti_buf_, d);
        append_u32(ti_buf_, q4::T_F32);
        append_u64(ti_buf_, off);
        const size_t nbytes = data.size() * sizeof(float);
        const size_t cur    = data_buf_.size();
        data_buf_.resize(cur + nbytes);
        std::memcpy(data_buf_.data() + cur, data.data(), nbytes);
        ++n_tensors_;
    }

    void write(const std::filesystem::path & path) const {
        std::vector<uint8_t> head;
        head.insert(head.end(), {'G', 'G', 'U', 'F'});
        append_u32(head, 3u);
        append_u64(head, n_tensors_);
        append_u64(head, n_kv_);
        head.insert(head.end(), kv_buf_.begin(), kv_buf_.end());
        head.insert(head.end(), ti_buf_.begin(), ti_buf_.end());
        const size_t aligned = static_cast<size_t>(align_up(head.size(), 32u));
        head.resize(aligned, 0u);

        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        require(static_cast<bool>(os), "failed to open synthetic GGUF for writing: " + path.string());
        os.write(reinterpret_cast<const char *>(head.data()), static_cast<std::streamsize>(head.size()));
        if (!data_buf_.empty()) {
            os.write(reinterpret_cast<const char *>(data_buf_.data()), static_cast<std::streamsize>(data_buf_.size()));
        }
        os.flush();
        require(static_cast<bool>(os), "failed writing synthetic GGUF: " + path.string());
    }

  private:
    static uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1u) / a * a; }
    static void append_raw(std::vector<uint8_t> & b, const void * p, size_t n) {
        const auto * u = static_cast<const uint8_t *>(p);
        b.insert(b.end(), u, u + n);
    }
    static void append_u32(std::vector<uint8_t> & b, uint32_t v) { append_raw(b, &v, 4); }
    static void append_u64(std::vector<uint8_t> & b, uint64_t v) { append_raw(b, &v, 8); }
    static void append_str(std::vector<uint8_t> & b, const std::string & s) {
        append_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }

    uint64_t             n_kv_      = 0;
    uint64_t             n_tensors_ = 0;
    std::vector<uint8_t> kv_buf_;
    std::vector<uint8_t> ti_buf_;
    std::vector<uint8_t> data_buf_;
};

std::vector<float> fill_weights(uint64_t seed, size_t n, float scale, float bias = 0.0f) {
    std::vector<float> out(n);
    uint64_t           s = seed ^ 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < n; ++i) {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31);
        const float u = static_cast<float>((z >> 40) * (1.0 / 16777216.0)) * 2.0f - 1.0f;
        out[i]        = bias + u * scale;
    }
    return out;
}

void write_synthetic_qwen4moe_gguf(const std::filesystem::path & path, bool with_mtp) {
    constexpr uint32_t n_layer       = 4;
    const uint32_t     n_mtp         = with_mtp ? 1u : 0u;
    const uint32_t     n_all         = n_layer + n_mtp;
    constexpr uint32_t n_vocab       = 64;
    constexpr uint32_t n_ctx         = 512;
    constexpr uint32_t D             = 64;
    constexpr uint32_t nh            = 4;
    constexpr uint32_t nkv           = 2;
    constexpr uint32_t hd            = 32;
    constexpr uint32_t n_rot         = 16;
    constexpr uint32_t hc            = 4;
    constexpr uint32_t hc_lr         = 8;
    constexpr uint32_t hc_dim        = hc * D;
    constexpr uint32_t n_expert      = 4;
    constexpr uint32_t n_expert_used = 2;
    constexpr uint32_t ff_exp        = 32;
    constexpr uint32_t ff_shexp      = 32;
    constexpr uint32_t conv          = 4;
    constexpr uint32_t state         = 16;
    constexpr uint32_t groups        = 2;
    constexpr uint32_t dt_rank       = 4;
    constexpr uint32_t key_dim       = state * groups;
    constexpr uint32_t value_dim     = state * dt_rank;
    constexpr uint32_t conv_dim      = 2 * key_dim + value_dim;
    constexpr uint32_t idx_heads     = 2;
    constexpr uint32_t idx_dim       = 32;
    constexpr uint32_t top_k         = 131072;
    constexpr uint32_t ratio         = 4;

    // Layer 3 is full attention; layers 0,1,2 are recurrent; MTP layer 4 (when present) is full attention.
    std::vector<uint8_t> rec(n_all, 0u);
    std::vector<int32_t> cratios(n_all, 0);
    for (uint32_t il = 0; il < n_all; ++il) {
        const bool is_rec = (il < n_layer) && (il != 3u);
        rec[il]           = is_rec ? 1u : 0u;
        cratios[il]       = is_rec ? 0 : static_cast<int32_t>(ratio);
    }

    MiniGgufWriter w;
    const std::string a = "qwen4exp.";
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_str("general.type", "model");
    w.kv_str("general.name", with_mtp ? "q4-h41l-2gpu-with-mtp" : "q4-h41l-2gpu-no-mtp");
    w.kv_u32("general.file_type", 0u);
    w.kv_u32("general.quantization_version", 2u);
    w.kv_u32(a + "block_count", n_all);
    w.kv_u32(a + "context_length", n_ctx);
    w.kv_u32(a + "embedding_length", D);
    w.kv_u32(a + "attention.head_count", nh);
    w.kv_u32(a + "attention.head_count_kv", nkv);
    w.kv_i32_arr(a + "rope.dimension_sections", {3, 3, 2, 0});
    w.kv_f32(a + "rope.freq_base", 10000000.0f);
    w.kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_u32(a + "expert_count", n_expert);
    w.kv_u32(a + "expert_used_count", n_expert_used);
    w.kv_u32(a + "attention.key_length", hd);
    w.kv_u32(a + "attention.value_length", hd);
    w.kv_u32(a + "expert_feed_forward_length", ff_exp);
    w.kv_u32(a + "expert_shared_feed_forward_length", ff_shexp);
    if (with_mtp) {
        w.kv_u32(a + "nextn_predict_layers", 1u);
    }
    w.kv_u32(a + "ssm.conv_kernel", conv);
    w.kv_u32(a + "ssm.state_size", state);
    w.kv_u32(a + "ssm.group_count", groups);
    w.kv_u32(a + "ssm.time_step_rank", dt_rank);
    w.kv_u32(a + "ssm.inner_size", value_dim);
    w.kv_bool_arr(a + "attention.recurrent_layers", rec);
    w.kv_u32(a + "full_attention_interval", 4u);
    w.kv_u32(a + "rope.dimension_count", n_rot);
    w.kv_u32(a + "hyper_connection.count", hc);
    w.kv_u32(a + "hyper_connection.low_rank", hc_lr);
    w.kv_u32(a + "attention.indexer.head_count", idx_heads);
    w.kv_u32(a + "attention.indexer.key_length", idx_dim);
    w.kv_u32(a + "attention.indexer.top_k", top_k);
    w.kv_i32_arr(a + "attention.compress_ratios", cratios);

    std::vector<std::string> toks(n_vocab);
    std::vector<int32_t>     ttypes(n_vocab, 1);
    for (uint32_t i = 0; i < n_vocab; ++i) toks[i] = "t" + std::to_string(i);
    toks[0] = "<|endoftext|>";
    toks[1] = "<|im_end|>";
    ttypes[0] = 3;
    ttypes[1] = 3;
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "qwen4");
    w.kv_str_arr("tokenizer.ggml.tokens", toks);
    w.kv_i32_arr("tokenizer.ggml.token_type", ttypes);
    w.kv_str_arr("tokenizer.ggml.merges", {});
    w.kv_u32("tokenizer.ggml.eos_token_id", 1u);
    w.kv_u32("tokenizer.ggml.padding_token_id", 0u);

    uint64_t seed = 2074001ULL;
    auto add_lin = [&](const std::string & nm, const std::vector<uint64_t> & dims, float sc = 0.08f) {
        uint64_t nel = 1;
        for (uint64_t d : dims) nel *= d;
        w.add_f32(nm, dims, fill_weights(seed++, static_cast<size_t>(nel), sc));
    };
    auto add_norm = [&](const std::string & nm, uint64_t len) {
        w.add_f32(nm, {len}, fill_weights(seed++, static_cast<size_t>(len), 0.02f, 1.0f));
    };
    auto add_hc = [&](const std::string & p, const std::string & mod) {
        add_norm(p + "hc_" + mod + "_norm.weight", hc_dim);
        add_lin(p + "hc_" + mod + "_down_inject.weight", {hc_dim, hc_lr + hc}, 0.04f);
        add_lin(p + "hc_" + mod + "_up.weight", {hc_lr, hc_dim}, 0.04f);
    };

    add_lin("token_embd.weight", {D, n_vocab}, 0.15f);
    for (uint32_t il = 0; il < n_all; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_hc(p, "attn");
        if (rec[il]) {
            add_lin(p + "attn_qkv_gate.weight", {D, conv_dim + value_dim}, 0.05f);
            add_lin(p + "ssm_conv1d.weight", {conv, conv_dim}, 0.1f);
            add_lin(p + "ssm_dt.bias", {dt_rank}, 0.1f);
            w.add_f32(p + "ssm_a", {dt_rank}, fill_weights(seed++, dt_rank, 0.2f, -1.0f));
            add_lin(p + "ssm_beta_alpha.weight", {D, 2 * dt_rank}, 0.05f);
            add_norm(p + "ssm_norm.weight", state);
            add_lin(p + "ssm_out.weight", {value_dim, D}, 0.05f);
        } else {
            add_lin(p + "attn_q.weight", {D, 2 * hd * nh}, 0.05f);
            add_lin(p + "attn_k.weight", {D, hd * nkv}, 0.05f);
            add_lin(p + "attn_v.weight", {D, hd * nkv}, 0.05f);
            add_lin(p + "attn_output.weight", {hd * nh, D}, 0.05f);
            add_norm(p + "attn_q_norm.weight", hd);
            add_norm(p + "attn_k_norm.weight", hd);
            add_lin(p + "indexer.q_proj.weight", {D, idx_heads * idx_dim}, 0.05f);
            add_lin(p + "indexer.k_proj.weight", {D, idx_dim}, 0.05f);
            add_norm(p + "indexer.q_norm.weight", idx_dim);
            add_norm(p + "indexer.k_norm.weight", idx_dim);
        }
        add_hc(p, "ffn");
        add_lin(p + "ffn_gate_inp.weight", {D, n_expert}, 0.12f);
        add_lin(p + "ffn_gate_up_exps.weight", {D, 2 * ff_exp, n_expert}, 0.05f);
        add_lin(p + "ffn_down_exps.weight", {ff_exp, D, n_expert}, 0.05f);
        add_lin(p + "ffn_gate_inp_shexp.weight", {D, 1}, 0.05f);
        add_lin(p + "ffn_gate_shexp.weight", {D, ff_shexp}, 0.05f);
        add_lin(p + "ffn_up_shexp.weight", {D, ff_shexp}, 0.05f);
        add_lin(p + "ffn_down_shexp.weight", {ff_shexp, D}, 0.05f);
        if (il >= n_layer) {
            add_lin(p + "nextn.eh_proj.weight", {2 * D, D}, 0.05f);
            add_norm(p + "nextn.enorm.weight", D);
            add_norm(p + "nextn.hnorm.weight", hc_dim);
            add_norm(p + "nextn.hc_head_norm.weight", hc_dim);
            add_lin(p + "nextn.hc_head_down.weight", {hc_dim, hc_lr}, 0.04f);
            add_lin(p + "nextn.hc_head_up.weight", {hc_lr, hc_dim}, 0.04f);
        }
    }
    add_norm("output_hc_norm.weight", hc_dim);
    add_lin("output_hc_down.weight", {hc_dim, hc_lr}, 0.04f);
    add_lin("output_hc_up.weight", {hc_lr, hc_dim}, 0.04f);
    add_lin("output.weight", {D, n_vocab}, 0.12f);

    w.write(path);
}

int32_t argmax_f32(const std::vector<float> & v) {
    int32_t best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[static_cast<size_t>(best)]) best = static_cast<int32_t>(i);
    }
    return best;
}

}  // namespace

int main() {
    const maya_backend_ops_v1 * gpu_ops = maya_gpu_ops_v1();
    if (gpu_ops == nullptr) {
        std::cout << "SKIP: no GPU backend ops compiled in\n";
        return 77;
    }
    const auto devs = q4::probe_backend(gpu_ops);
    if (devs.size() < 2u) {
        std::cout << "SKIP: need at least 2 visible GPUs (found " << devs.size() << ")\n";
        return 77;
    }

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / ("maya_h41l_2gpu_mtp_" + std::to_string(stamp));
    std::filesystem::create_directories(tmp_dir);
    struct DirCleanup {
        std::filesystem::path dir;
        ~DirCleanup() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{tmp_dir};

    try {
        const auto no_mtp_path   = tmp_dir / "qwen4moe_no_mtp.gguf";
        const auto with_mtp_path = tmp_dir / "qwen4moe_with_mtp.gguf";
        write_synthetic_qwen4moe_gguf(no_mtp_path, false);
        write_synthetic_qwen4moe_gguf(with_mtp_path, true);

        std::cout << "=== H41l #2074 Live 2-GPU Qwen4MoE --require-mtp Regression ===\n";
        std::cout << "  GPU[0]: " << devs[0].name << " (" << devs[0].arch << ")\n";
        std::cout << "  GPU[1]: " << devs[1].name << " (" << devs[1].arch << ")\n";

        // (a) Fail closed cleanly when Qwen4MoE GGUF has NO MTP tensors.
        {
            bool threw_load = false;
            std::string msg_load;
            try {
                q4::load_options lopt;
                lopt.require_mtp = true;
                (void) q4::model::load(no_mtp_path.string(), lopt);
            } catch (const std::exception & e) {
                threw_load = true;
                msg_load   = e.what();
            }
            require(threw_load, "model::load(require_mtp=true) must fail closed on no-MTP Qwen4MoE GGUF");
            require(msg_load.find("MTP") != std::string::npos || msg_load.find("mtp") != std::string::npos,
                    "no-MTP error message must mention MTP: " + msg_load);
            std::cout << "  PASS (a1) model::load(require_mtp=true) failed closed: " << msg_load << "\n";

            // Also verify 2-GPU backend creation with opt.mtp=true fails closed on no-MTP model.
            auto m_nomtp = q4::model::load(no_mtp_path.string());
            require(!m_nomtp->has_mtp(), "no-MTP model unexpectedly reported has_mtp()=true");
            bool threw_2gpu = false;
            std::string msg_2gpu;
            try {
                q4::gpu_backend_options gopt;
                gopt.devices      = {0, 1};
                gopt.layer_counts = {2, 2};
                gopt.n_ctx        = 128;
                gopt.mtp          = true;
                gopt.repeatable   = true;
                (void) q4::make_gpu_backend(*m_nomtp, gopt);
            } catch (const std::exception & e) {
                threw_2gpu = true;
                msg_2gpu   = e.what();
            }
            require(threw_2gpu, "2-GPU make_gpu_backend(mtp=true) must fail closed on no-MTP Qwen4MoE GGUF");
            require(msg_2gpu.find("MTP") != std::string::npos || msg_2gpu.find("mtp") != std::string::npos,
                    "2-GPU no-MTP error message must mention MTP: " + msg_2gpu);
            std::cout << "  PASS (a2) 2-GPU make_gpu_backend(mtp=true) failed closed: " << msg_2gpu << "\n";
        }

        // (b) Succeeds on 2 GPUs with --require-mtp when MTP tensors are present and produces valid draft proposals.
        {
            q4::load_options lopt;
            lopt.require_mtp = true;
            auto m = q4::model::load(with_mtp_path.string(), lopt);
            require(m->has_mtp(), "with-MTP Qwen4MoE GGUF must report has_mtp()=true");

            q4::gpu_backend_options gopt2;
            gopt2.devices      = {0, 1};
            gopt2.layer_counts = {2, 2};
            gopt2.n_ctx        = 128;
            gopt2.n_seq_max    = 1;
            gopt2.mtp          = true;
            gopt2.repeatable   = true;
            auto be2 = q4::make_gpu_backend(*m, gopt2);
            const auto bi2 = be2->info();
            require(bi2.gpus == 2, "expected 2 GPUs active, got " + std::to_string(bi2.gpus));
            require(bi2.mtp, "expected 2-GPU backend info().mtp == true");

            // Single-GPU reference for parity comparison.
            q4::gpu_backend_options gopt1 = gopt2;
            gopt1.devices      = {0};
            gopt1.layer_counts = {};
            auto be1 = q4::make_gpu_backend(*m, gopt1);
            require(be1->info().gpus == 1 && be1->info().mtp, "1-GPU reference backend must enable MTP");

            const std::vector<int32_t> prompt = {2, 5, 9, 13, 17, 21};
            const uint32_t             V      = m->hp().n_vocab;
            std::vector<float>         logits2(V, 0.0f), logits1(V, 0.0f);

            q4::seq_input in{};
            in.n      = static_cast<int64_t>(prompt.size());
            in.tokens = prompt.data();

            q4::append_options ao2{};
            ao2.logits     = q4::logits_mode::last;
            ao2.logits_out = &logits2;
            q4::append_options ao1{};
            ao1.logits     = q4::logits_mode::last;
            ao1.logits_out = &logits1;

            const int32_t seq2 = be2->seq_new();
            const int32_t seq1 = be1->seq_new();
            be2->append(seq2, in, ao2);
            be1->append(seq1, in, ao1);

            float max_diff = 0.0f;
            for (uint32_t i = 0; i < V; ++i) {
                require(std::isfinite(logits2[i]), "2-GPU logit non-finite");
                max_diff = std::max(max_diff, std::fabs(logits2[i] - logits1[i]));
            }
            const int32_t next2 = argmax_f32(logits2);
            const int32_t next1 = argmax_f32(logits1);
            require(max_diff < 1e-4f && next2 == next1,
                    "2-GPU vs 1-GPU logits diverged: max_diff=" + std::to_string(max_diff));

            // Produce live MTP draft proposals on 2 GPUs and verify parity with 1-GPU MTP drafts!
            std::vector<int32_t> drafts2, drafts1;
            const int32_t nd2 = be2->draft(seq2, next2, /*n_max=*/3, /*p_min=*/0.0f, drafts2);
            const int32_t nd1 = be1->draft(seq1, next1, /*n_max=*/3, /*p_min=*/0.0f, drafts1);
            require(nd2 == 3 && drafts2.size() == 3u,
                    "expected 3 MTP draft proposals on 2 GPUs, got " + std::to_string(nd2));
            for (int32_t tok : drafts2) {
                require(tok >= 0 && tok < static_cast<int32_t>(V),
                        "2-GPU MTP draft token out of vocabulary range: " + std::to_string(tok));
            }
            require(nd2 == nd1 && drafts2 == drafts1, "2-GPU MTP draft proposals did not match 1-GPU MTP proposals");

            std::cout << "  PASS (b) 2-GPU --require-mtp active (gpus=" << bi2.gpus
                      << ", max_logit_diff=" << max_diff << ", drafts=[" << drafts2[0] << "," << drafts2[1] << ","
                      << drafts2[2] << "])\n";
        }

#if defined(Q4_CORE_BIN)
        // (c) End-to-end CLI check: maya-core --require-mtp on 2 GPUs fails closed without MTP and succeeds with MTP.
        {
            const std::string bin      = Q4_CORE_BIN;
            const auto        fail_log = tmp_dir / "cli_fail.log";
            const auto        ok_log   = tmp_dir / "cli_ok.log";
#if defined(Q4_WITH_HIP)
            const std::string backend_flag = "hip";
#else
            const std::string backend_flag = "cuda";
#endif
            const std::string cmd_fail = "\"" + bin + "\" --model \"" + no_mtp_path.string() +
                                         "\" --backend " + backend_flag + " --gpus 0,1 --layer-split 2,2 --require-mtp "
                                         "--ids 2,5,9 -n 2 --repeatable >\"" + fail_log.string() + "\" 2>&1";
            const int rc_fail = std::system(cmd_fail.c_str());
            std::ifstream f_in(fail_log);
            const std::string fail_txt((std::istreambuf_iterator<char>(f_in)), std::istreambuf_iterator<char>());
            require(rc_fail != 0, "CLI --require-mtp on 2 GPUs must exit non-zero when MTP tensors are missing");
            require(fail_txt.find("MTP") != std::string::npos || fail_txt.find("mtp") != std::string::npos,
                    "CLI fail-closed output must mention MTP, got: " + fail_txt);

            const std::string cmd_ok = "\"" + bin + "\" --model \"" + with_mtp_path.string() +
                                       "\" --backend " + backend_flag + " --gpus 0,1 --layer-split 2,2 --require-mtp "
                                       "--ids 2,5,9 -n 2 --repeatable >\"" + ok_log.string() + "\" 2>&1";
            const int rc_ok = std::system(cmd_ok.c_str());
            std::ifstream o_in(ok_log);
            const std::string ok_txt((std::istreambuf_iterator<char>(o_in)), std::istreambuf_iterator<char>());
            require(rc_ok == 0, "CLI --require-mtp on 2 GPUs must exit 0 when MTP tensors are present, got: " + ok_txt);
            std::cout << "  PASS (c) CLI maya-core --require-mtp on 2 GPUs (fail-closed without MTP, exit 0 with MTP)\n";
        }
#endif

        std::cout << "ALL H41l #2074 2-GPU QWEN --require-mtp CHECKS PASSED\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
