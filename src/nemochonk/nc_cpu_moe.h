// Project Maya - nemochonk
// Hybrid CPU+GPU MoE lane: runtime-dispatched AVX-512VNNI / AVX-512BW / AVX-VNNI / AVX2 / scalar INT8 MXFP4
// kernels supporting both single-socket (n_pools == 1, single-batch flow pipeline) and multi-socket NUMA
// row-split (n_pools >= 2).
#pragma once

#include "nc_threads.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace nc {

static constexpr int kMaxNumaPools = 4;

struct CpuMoeScratch {
    std::vector<uint8_t> xq;         // quantized latent activations [T, x_act_bytes]
    std::vector<uint8_t> hq;         // quantized hidden activations [n_pairs, h_act_bytes]
    std::vector<float>   slot_out;   // [n_pairs, L]
    std::vector<int32_t> exp_ord;    // LPT-sorted expert order [n_uniq]
    std::vector<int32_t> tok_cnt;    // [T]
    std::vector<int32_t> tok_off;    // [T + 1]
    std::vector<int32_t> tok_slots;  // [n_pairs]
};

// Returns human-readable name of the active runtime-selected CPU MXFP4 SIMD tier.
const char * mxfp4_cpu_tier_name();

// Returns a short diagnostic report of the tier selection / micro-benchmark timings.
const char * mxfp4_cpu_tier_report();

// Returns true if the named tier ("scalar", "avx2", "avxvnni", "avx512", "avx512vnni") is runnable on this CPU.
bool mxfp4_cpu_tier_supported(const char * tier_name);

// Wave-balanced row-block sizing for small CPU-lane expert counts (from ds4_lane_wave.hpp):
// minimizes ceil(ne * ceil(rows / r) / pool_threads) * r for r in [unit, max_r] (multiples of unit).
int mxfp4_lane_wave_rows(int rows_per_node, int ne, int pool_threads, int unit, int max_r);

// Measures real cold-RAM streaming MXFP4 expert throughput (GB/s) on the given worker pool(s) (~3-6 ms).
double mxfp4_cpu_probe_gbps(thread_pool * const * pools, int n_pools, int L, int Fx);

// Hardware-calibrated cost model for T >= 128 hybrid prefill staging (measured once at load
// time and frozen for the entire session so repeated uncached prefills and plain/MTP runs
// always select the exact same GPU/CPU expert split):
//   Legacy serial model (gpu_wmma_us_per_exp <= 0):
//     t_gpu(k)        = k * gpu_us_per_exp
//   Deep-ring overlap model (gpu_wmma_us_per_exp > 0):
//     hs_u            = prefill_early ? (T * head_us_per_tok) : 0
//     dma_wall(k)     = (k <= ring_experts) ? k * t_dma
//                                           : max(hs_u, ring_experts * t_dma) + (k - ring_experts) * t_dma
//     t_gpu(k)        = max(hs_u + k * t_wmma, dma_wall(k) + min(k, batch_experts) * t_wmma)
//   CPU side:
//     t_cpu(rem_e, p) = rem_e * cpu_us_per_exp + p * cpu_us_per_pair
struct PrefillStageCost {
    double gpu_us_per_exp      = 0.0;
    double cpu_us_per_exp      = 0.0;
    double cpu_us_per_pair     = 0.0;
    double gpu_wmma_us_per_exp = 0.0;
    double head_us_per_tok     = 0.0;
    int    ring_experts        = 0;
    int    batch_experts       = 8;
    int    wmma_probe_pairs    = 0;  // 0: legacy constant cost; otherwise scale above the measured density
};

// Fits two-term CPU prefill cost (per-expert weight streaming + per-pair compute) from two
// measured load-time probe batches over n_exp distinct RAM experts with c_lo < c_hi pairs.
// Falls back cleanly to a pure per-pair rate if probe timing is flat or noisy.
inline void fit_prefill_cpu_cost(int n_exp, int c_lo, double t_lo_us, int c_hi, double t_hi_us,
                                 double & out_cpu_us_per_exp, double & out_cpu_us_per_pair) {
    out_cpu_us_per_exp  = 0.0;
    out_cpu_us_per_pair = 0.5;
    if (n_exp <= 0 || c_hi <= 0 || t_hi_us <= 0.0) { return; }
    if (c_lo > 0 && c_hi > c_lo && t_lo_us > 0.0 && t_hi_us > t_lo_us) {
        const double slope = (t_hi_us - t_lo_us) / (double) (c_hi - c_lo);
        const double intercept_per_exp = (t_lo_us - (double) c_lo * slope) / (double) n_exp;
        if (intercept_per_exp >= 0.0) {
            out_cpu_us_per_exp  = intercept_per_exp;
            out_cpu_us_per_pair = std::max(0.25, slope);
            return;
        }
    }
    out_cpu_us_per_exp  = 0.0;
    out_cpu_us_per_pair = std::max(0.25, t_hi_us / (double) c_hi);
}

// Pure deterministic split solver: given active RAM expert pair counts sorted descending
// (desc_counts[0..n_ram-1]), returns how many heaviest RAM experts k to stage to GPU WMMA
// to minimize max(t_gpu(k), t_cpu(n_ram - k, total_pairs - staged_pairs)).
// Returns 0 if staging fewer than min_batch experts is optimal.
inline int pick_prefill_stage_count(const int32_t * desc_counts, int n_ram, int min_batch,
                                    const PrefillStageCost & cost,
                                    bool prefill_early = false, int T = 0) {
    if (!desc_counts || n_ram < min_batch || min_batch <= 0) { return 0; }
    int64_t total_pairs = 0;
    for (int i = 0; i < n_ram; ++i) { total_pairs += desc_counts[i]; }
    if (total_pairs <= 0) { return 0; }
    const double gpu_u  = std::max(50.0, cost.gpu_us_per_exp);
    const double cpu_e  = std::max(0.0,  cost.cpu_us_per_exp);
    const double cpu_p  = std::max(0.25, cost.cpu_us_per_pair);
    const bool use_ring = (cost.gpu_wmma_us_per_exp > 0.0);
    const double t_wmma = use_ring ? std::max(30.0, cost.gpu_wmma_us_per_exp) : 0.0;
    const double hs_u   = (use_ring && prefill_early && T > 0 && cost.head_us_per_tok > 0.0)
                              ? ((double) T * cost.head_us_per_tok)
                              : 0.0;
    const int ring_e    = std::max(1, cost.ring_experts);
    const int bat_e     = std::max(1, cost.batch_experts);
    int best_k = 0;
    double best_t = std::max(hs_u, (double) n_ram * cpu_e + (double) total_pairs * cpu_p);
    int64_t staged_p = 0;
    double batch_w = 0.0, completed_gpu = hs_u;
    for (int idx = 0; idx < n_ram; ++idx) {
        staged_p += desc_counts[idx];
        const int k = idx + 1;
        const int rem_e = n_ram - k;
        double t_gpu = 0.0;
        if (use_ring) {
            const double dma_wall = (k <= ring_e)
                ? ((double) k * gpu_u)
                : (std::max(hs_u, (double) ring_e * gpu_u) + (double) (k - ring_e) * gpu_u);
            if (cost.wmma_probe_pairs > 0) {
                // FIFO batches wait for both their DMA and the preceding GPU batch.
                // Below the probe density, fixed weight decoding still costs a tile.
                batch_w += t_wmma * std::max(1.0, (double) desc_counts[idx] / cost.wmma_probe_pairs);
                t_gpu = std::max(completed_gpu, dma_wall) + batch_w;
                if (k % bat_e == 0) { completed_gpu = t_gpu; batch_w = 0.0; }
            } else {
                const double tail_w = (double) std::min(k, bat_e) * t_wmma;
                t_gpu = std::max(hs_u + (double) k * t_wmma, dma_wall + tail_w);
            }
        } else {
            t_gpu = (double) k * gpu_u;
        }
        const double t_cpu = (double) rem_e * cpu_e + (double) (total_pairs - staged_p) * cpu_p;
        const double t_mx  = std::max(t_gpu, t_cpu);
        if (t_mx < best_t) {
            best_t = t_mx;
            best_k = k;
        }
        if (t_gpu > t_cpu) { break; }
    }
    return (best_k >= min_batch) ? best_k : 0;
}

// Runs a batch of RAM-resident MXFP4 routed experts on CPU:
//   out_routed[t, :] = sum_{(u, p) with pair_toks[p] == t}
//                      pair_wts[p] * W_dn[u] * clamped_relu2(W_up[u] * latent[t, :])
//
// NUMA / single-socket layout:
// - Single socket (n_pools == 1): up_ptrs[0][u] has all Fx rows, dn_ptrs[0][u] has all L rows.
// - Multi-socket (n_pools == NH > 1): up_ptrs[X][u] has rows [X*(Fx/NH), (X+1)*(Fx/NH)) allocated on node X,
//   and dn_ptrs[X][u] has rows [X*(L/NH), (X+1)*(L/NH)) allocated on node X.
void mxfp4_moe_cpu_batch(thread_pool * const * pools, int n_pools, CpuMoeScratch & scratch,
                         int n_uniq,
                         const uint8_t * const * const * up_ptrs,
                         const uint8_t * const * const * dn_ptrs,
                         const int32_t * exp_off, const int32_t * pair_toks, const float * pair_wts,
                         const float * latent, float * out_routed,
                         int T, int L, int Fx);

// Same as mxfp4_moe_cpu_batch, forcing a specific SIMD tier (for unit/parity testing; nullptr = default tier).
void mxfp4_moe_cpu_batch_tier(const char * tier_name,
                              thread_pool * const * pools, int n_pools, CpuMoeScratch & scratch,
                              int n_uniq,
                              const uint8_t * const * const * up_ptrs,
                              const uint8_t * const * const * dn_ptrs,
                              const int32_t * exp_off, const int32_t * pair_toks, const float * pair_wts,
                              const float * latent, float * out_routed,
                              int T, int L, int Fx);

}  // namespace nc
