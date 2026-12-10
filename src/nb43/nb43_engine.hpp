// src/nb43/nb43_engine.hpp - Nanbeige4.3-3B Looped Transformer CUDA engine for Project Maya.
#pragma once

#include "nb43_kernels.cuh"
#include "maya/artifact/gguf_reader.hpp"
#include "maya/core/glm_dflash.hpp"
#include "maya/core/glm_model.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace maya::nb43 {

struct Nb43Config {
    int n_embd = 3072;
    int n_ff = 10752;
    int n_head = 48;
    int n_kv = 8;
    int head_dim = 128;
    int n_layer_phys = 22;
    int num_loops = 2;
    int n_layer = 44;  // n_layer_phys * num_loops
    int n_vocab = 166144;
    int max_pos_trained = 524288;
    bool skip_loop_final_norm = false;
    float rms_eps = 1e-5f;
    float rope_theta = 120000000.0f;
    int bos_id = 166100;
    int eos_id = 166101;
    int pad_id = 0;
};

struct Nb43Options {
    int dev = 0;
    int max_ctx = 8192;
    KvMode kv_mode = KvMode::F16;
    bool use_graph = true;
    bool use_mma = true;            // enable sm_80+ / sm_120a Tensor Core MMA on multi-col verify/prefill
    bool use_bw_kernels = true;     // enable Blackwell sm_120a streaming GEMV, aligned Q6_K, balanced MMA, native TC GEMM
    bool use_cublas_prefill = true; // enable Tensor Core FP16 prefill (native sm_120a MMA GEMM when use_bw_kernels, else cuBLAS)
    int prefill_chunk = 512;
    std::string dflash_path;        // optional Nanbeige4.3-3B-Dflash2 GGUF
    float dflash_pmin = 0.0f;       // selector confidence cutoff (0 = always propose full block-1 = 7)
    int dflash_nmax = 7;            // max draft tokens per step (block_size - 1 = 7)
    int vram_reserve_mib = 384;     // NVML free VRAM reserve (prevents WDDM paging)
};

struct Nb43GenStats {
    int prompt_tokens = 0;
    int gen_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double inject_ms = 0.0;
    int verify_steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    double prefill_tps() const { return prefill_ms > 0.0 ? prompt_tokens * 1000.0 / prefill_ms : 0.0; }
    double decode_tps() const { return decode_ms > 0.0 ? gen_tokens * 1000.0 / decode_ms : 0.0; }
    double accept_len() const { return verify_steps > 0 ? (double) gen_tokens / (double) verify_steps : 1.0; }
};

struct Nb43Mat {
    const void* w = nullptr;       // raw ggml quantized weights (used by glmf::mv B=1 & exact fallback)
    const void* w_fast = nullptr;  // optional 16-byte aligned BlkQ6K_Fast repack (used by bw MMA B=5..8 & dequant)
    int type = 0;                  // raw ggml type (12=Q4_K, 13=Q5_K, 14=Q6_K, 8=Q8_0, ...)
    int n_in = 0;
    int n_out = 0;
};

struct Nb43Layer {
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    Nb43Mat wq, wk, wv, wo;
    Nb43Mat wgate, wup, wdown;
};

// Simple GGUF tokenizer (SentencePiece / BPE piece table for standalone decode & greedy encode).
struct Nb43Tokenizer {
    std::vector<std::string> pieces;
    std::vector<float> scores;
    std::vector<int32_t> types;
    std::string chat_template;
    int bos_id = 166100;
    int eos_id = 166101;
    bool add_bos = true;

    bool load_from_gguf(const maya::GgufFile& g, const std::string& gguf_path, std::string& err);
    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::vector<int32_t> encode(const std::string& text, bool add_bos_tok = true) const;
};

class Nb43Engine {
public:
    Nb43Engine();
    ~Nb43Engine();
    Nb43Engine(const Nb43Engine&) = delete;
    Nb43Engine& operator=(const Nb43Engine&) = delete;

    bool load(const std::string& gguf_path, const Nb43Options& opt, std::string& err);

    const Nb43Config& cfg() const { return cfg_; }
    const Nb43Options& opt() const { return opt_; }
    const Nb43Tokenizer& tok() const { return tok_; }
    bool has_dflash() const { return dflash_ != nullptr; }
    bool has_cublas() const { return cublas_ok_; }
    size_t weight_bytes() const { return arena_bytes_; }
    size_t kv_bytes() const { return kv_bytes_; }
    size_t scratch_bytes() const { return scratch_bytes_; }
    size_t dflash_bytes() const { return dflash_ ? dflash_->bytes() : 0; }
    int n_past() const { return n_past_; }

    void reset_kv();

    // Prefill prompt tokens starting at position n_past_ (returns last position's greedy next token + optional logits).
    bool prefill(const std::vector<int32_t>& tokens, int32_t& next_tok, std::vector<float>* last_logits,
                 double* elapsed_ms, std::string& err);

    // Single-token decode step at n_past_ (CUDA-graphed when opt_.use_graph).
    bool decode_one(int32_t tok, int32_t& next_tok, std::vector<float>* logits_out, std::string& err);

    // Batched B-token verify step (B = 1..8) at n_past_ (CUDA-graphed when opt_.use_graph).
    // Writes argmax next tokens for all B rows into next_toks[0..B-1].
    bool decode_block(const int32_t* toks, int B, int32_t* next_toks, bool stage_for_dflash,
                      std::vector<float>* all_logits, std::string& err);

    // End-to-end generation (greedy or top-k/top-p/temp; uses DFlash2 when loaded and use_spec=true).
    bool generate(const std::vector<int32_t>& prompt, int max_new_tokens, float temp, float top_p, int top_k,
                  bool use_spec, std::vector<int32_t>& out_tokens, Nb43GenStats& stats, std::string& err,
                  const std::function<void(int32_t)>& on_token = nullptr);

    // Dump first-step logits and top-k for exact parity comparison against llama.cpp.
    bool parity_probe(const std::vector<int32_t>& prompt, int n_gen, std::vector<int32_t>& gen_ids,
                      std::vector<std::pair<int32_t, float>>& top10_first, std::string& err);

    // CUDA-event micro-profiler: prints exact per-kernel ms breakdown for B=1, B=8, and PP512.
    bool profile_breakdown(std::string& err);

private:
    bool dispatch_mv(const Nb43Mat* mats, float* const* ys, int n_jobs,
                     const void* xq, const float* xf, int64_t xqs, int B, bool allow_mma,
                     cudaStream_t s) const;
    bool emit_decode_pass(int B, int pos0, int splits, int per_split, const StepDyn* dyn,
                          bool stage_taps, bool allow_mma, bool direct_attn, cudaStream_t s, std::string& err);
    bool prefill_chunk_cublas(const int32_t* toks, int T, int pos0, bool stage_taps, std::string& err);
    bool prefill_chunk_mv(const int32_t* toks, int T, int pos0, bool stage_taps, std::string& err);
    void compute_splits(int kv_len, int B, int& splits, int& per_split) const;
    int32_t sample_from_logits(const float* logits_h, float temp, float top_p, int top_k, uint64_t& rng) const;

    Nb43Config cfg_;
    Nb43Options opt_;
    Nb43Tokenizer tok_;
    cudaStream_t stream_ = nullptr;

    // Weights arena
    void* arena_ = nullptr;
    size_t arena_bytes_ = 0;
    void* q6k_fast_arena_ = nullptr;
    size_t q6k_fast_bytes_ = 0;
    Nb43Mat tok_embd_;
    Nb43Mat lm_head_;
    Nb43Mat lm_head_raw_;  // raw Q6_K head kept for GlmDflash when DFlash2 is active
    const float* output_norm_ = nullptr;
    std::vector<Nb43Layer> layers_;

    // KV cache (44 logical layers)
    void* kv_k_ = nullptr;
    void* kv_v_ = nullptr;
    size_t kv_layer_stride_bytes_ = 0;
    size_t kv_bytes_ = 0;
    int n_past_ = 0;

    // Activation scratch (supports up to max(kMaxBlock, prefill_chunk))
    void* scratch_ = nullptr;
    size_t scratch_bytes_ = 0;
    int max_batch_ = 128;
    float* h_ = nullptr;       // [max_batch, E]
    float* x_ = nullptr;       // [max_batch, E]
    float* q_ = nullptr;       // [max_batch, qd]
    float* k_ = nullptr;       // [max_batch, kvd]
    float* v_ = nullptr;       // [max_batch, kvd]
    float* a_ = nullptr;       // [max_batch, qd]
    float* o_ = nullptr;       // [max_batch, E]
    float* gate_ = nullptr;    // [max_batch, F]
    float* up_ = nullptr;      // [max_batch, F]
    float* act_ = nullptr;     // [max_batch, F]
    float* logits_ = nullptr;  // [kMaxBlock, V]
    float* attn_part_ = nullptr; // [kMaxSplits, kMaxBlock, H, kAttnPartStride]
    void* xq_ = nullptr;       // [max_batch, E/32 * 36]
    void* aq_ = nullptr;       // [max_batch, qd/32 * 36]
    void* actq_ = nullptr;     // [max_batch, F/32 * 36]
    int* tok_ids_d_ = nullptr; // [max_batch]
    int* argmax_d_ = nullptr;  // [kMaxBlock]
    StepDyn* dyn_d_ = nullptr;
    StepDyn* dyn_h_ = nullptr;
    int* argmax_h_ = nullptr;

    // Optional cuBLAS FP16 Tensor Core prefill staging
    bool cublas_ok_ = false;
    void* cublas_dll_ = nullptr;
    void* cublas_handle_ = nullptr;
    __half* w_f16_ = nullptr;  // max weight matrix [10752 * 3072] ~ 66 MB
    __half* x_f16_ = nullptr;  // [max_batch * max(qd, F)]
    __half* y_f16_ = nullptr;  // [max_batch * max(qd, F)]
    size_t cublas_buf_bytes_ = 0;

    // Captured CUDA Graphs per batch size B in [1..kMaxBlock] (index B, tap flag 0/1, direct_attn flag 0/1)
    cudaGraphExec_t graphs_[kMaxBlock + 1][2][2] = {};

    // Optional DFlash2 speculative drafter
    std::unique_ptr<maya::core::GlmDflash> dflash_;
    maya::core::WSlot head_slot_{};
    int tap_map_[64];          // tap_map_[il] = k (0..K-1) if logical layer il is tapped, else -1
    int tap_K_ = 0;
    int tap_ring_ = 0;
    float* tap_stage_ = nullptr;
};

}  // namespace maya::nb43
