#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_cpu_kernels.hpp
//
// Multi-ISA (`AVX-512BW/VNNI`, `AVX2 + AVXVNNI`, `ARM64 NEON`, portable scalar)
// quantized MoE CPU kernels, hybrid P-core / E-core topology auto-tuner, and
// zero-lock `JoinWord`-coupled asynchronous host expert thread pool.
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"
#include "strata/nemochonk/nemochonk_codecs.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::nemochonk {

// Runtime/compile-time active CPU SIMD tier descriptor string
const char* active_cpu_simd_isa() noexcept;

// Multi-token (`M = 1..8+`) quantized matrix multiplication:
// `y_out[m, n] = dot(W[n, :], x_in[m, :])`, where `W` has shape `[N_out, K_in]`
// encoded under `code_id` (`CODEC_MXFP4`, `CODEC_S2_E8P`, `CODEC_S2_K..CODEC_S8_K`,
// `CODEC_BF16`, `CODEC_F32`).
bool cpu_gemm_quant(
    const uint8_t* weight_bytes,
    uint8_t        code_id,
    const float*   x_in,
    float*         y_out,
    uint32_t       M,
    uint32_t       N_out,
    uint32_t       K_in,
    const uint8_t  e8p_tab[256][8] = nullptr
) noexcept;

// Executes one routed ShortcutMoE expert over `n_assigned_rows` tokens:
//   1. Gathers `z_in_batch[token_rows[i]]` (`[latent_dim]`)
//   2. `h = w1 @ z` (optional `w1_fwht128`), `a = max(0, c * tanh(h / c))^2`
//   3. Conditional `fwht128_inplace(a)` when `entry.w2_fwht128()` is set
//   4. Skips identically-zero 128-wide post-ReLU^2 tiles before `w2`
//   5. Accumulates `z_out_accum[token_rows[i]] += gate_weights[i] * (w2 @ a)`
bool cpu_moe_expert_forward(
    const uint8_t*              slab_ptr,
    const StrataExpertEntryV11& entry,
    const float*                z_in_batch,
    const uint32_t*             token_rows,
    const float*                gate_weights,
    uint32_t                    n_assigned_rows,
    uint32_t                    latent_dim,
    uint32_t                    expert_hidden_dim,
    float                       clamp_scale,
    float*                      z_out_accum,
    const uint8_t               e8p_tab[256][8] = nullptr
) noexcept;

// Hybrid P-core / E-core CPU worker count probe & micro-benchmark result
struct HybridCpuTuningResult {
    int              p_cores             = 0;
    int              e_cores             = 0;
    int              recommended_threads = 1;
    int              cand_all_e_threads  = 1;
    int              cand_half_e_threads = 1;
    double           all_e_ms            = 0.0;
    double           half_e_ms           = 0.0;
    bool             is_hybrid_topology  = false;
    bool             kept_all_e_cores    = true;
    std::vector<int> worker_core_ids;
};

// Benchmarks `(P_cores - 1 + all E_cores)` vs `(P_cores - 1 + half E_cores)` on a
// synthetic `MXFP4` 4-token micro-kernel, keeping all E-cores unless fewer win by > 2.0%.
HybridCpuTuningResult auto_tune_hybrid_cpu_workers();

struct CpuExpertTask {
    const uint8_t*        slab_ptr = nullptr;
    StrataExpertEntryV11  entry{};
    const float*          z_in = nullptr;
    std::vector<uint32_t> token_rows;
    std::vector<float>    gate_weights;
    float*                partial_out = nullptr;
};

class CpuExpertThreadPool {
public:
    CpuExpertThreadPool() = default;
    ~CpuExpertThreadPool();

    CpuExpertThreadPool(const CpuExpertThreadPool&) = delete;
    CpuExpertThreadPool& operator=(const CpuExpertThreadPool&) = delete;

    void start(int num_threads = 0);
    void stop() noexcept;
    void wait_idle() noexcept;

    int num_threads() const noexcept { return static_cast<int>(workers_.size()); }
    bool is_started() const noexcept { return !workers_.empty(); }

    // Executes all host-resident expert miss tasks in parallel, deterministically
    // reduces per-task partial buffers in task order into `host_combined_out`
    // `[batch_rows, latent_dim]`, and calls `join_word->complete_one(target_epoch)`.
    void dispatch_host_misses_async(
        const std::vector<CpuExpertTask>& tasks,
        uint32_t                          batch_rows,
        uint32_t                          latent_dim,
        uint32_t                          expert_hidden_dim,
        float                             clamp_scale,
        const uint8_t                     e8p_tab[256][8],
        float*                            host_combined_out,
        JoinWord*                         join_word,
        uint64_t                          target_epoch
    );

private:
    void worker_loop(int tid);

    std::vector<std::thread> workers_;
    std::vector<int>         worker_cores_;
    std::mutex               mu_;
    std::condition_variable  cv_;
    std::condition_variable  done_cv_;

    std::atomic<uint64_t> epoch_seq_{0};
    std::atomic<bool>     in_flight_{false};
    std::atomic<bool>     stop_{false};
    std::atomic<size_t>   next_task_{0};
    std::atomic<uint32_t> remaining_workers_{0};

    std::vector<CpuExpertTask>      cur_tasks_;
    std::vector<std::vector<float>> task_partials_;
    uint32_t                        cur_batch_rows_        = 0u;
    uint32_t                        cur_latent_dim_        = 0u;
    uint32_t                        cur_hidden_dim_        = 0u;
    float                           cur_clamp_scale_       = 16.0f;
    const uint8_t (*cur_e8p_tab_)[8]                       = nullptr;
    float*                          cur_host_combined_out_ = nullptr;
    JoinWord*                       cur_join_word_         = nullptr;
    uint64_t                        cur_target_epoch_      = 0ull;
};

} // namespace strata::nemochonk
