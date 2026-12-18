// Project Maya - nemochonk
// Hybrid CPU+GPU MoE lane: runtime-dispatched AVX-512VNNI / AVX-512BW / AVX-VNNI / AVX2 / scalar INT8 MXFP4
// kernels supporting both single-socket (n_pools == 1, single-batch flow pipeline) and multi-socket NUMA
// row-split (n_pools >= 2).
#pragma once

#include "nc_threads.h"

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
