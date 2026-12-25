// Project Maya - nemochonk
//
// Runtime-dispatched CPU MoE lane for IQ and K-quant routed experts (IQ2_XXS, IQ2_XS, IQ2_S,
// IQ3_XXS, IQ3_S, IQ4_XS, Q2_K, Q3_K, Q4_K, Q6_K, plus MXFP4 for mixed-type layers).
// Used in RAM-offload modes (discrete GPU + RAM offload) so IQ experts compute in place on CPU
// rather than crossing PCIe. Supports both single-socket (n_pools == 1) and multi-socket NUMA
// row-split (n_pools >= 2).
#pragma once

#include "nc_threads.h"

#include <cstdint>
#include <vector>

namespace nc {

struct CpuIqMoeScratch {
    std::vector<uint8_t> xq;         // quantized latent activations [T, x_act_bytes]
    std::vector<uint8_t> hq;         // quantized hidden activations [n_pairs, h_act_bytes]
    std::vector<float>   up_f;       // split-band up activations [n_pairs, Fx] when RB < 256 for q8_K
    std::vector<float>   slot_out;   // [n_pairs, L]
    std::vector<int32_t> exp_ord;    // LPT-sorted expert order [n_uniq]
    std::vector<int32_t> tok_cnt;    // [T]
    std::vector<int32_t> tok_off;    // [T + 1]
    std::vector<int32_t> tok_slots;  // [n_pairs]
};

// Returns human-readable name of the active runtime-selected CPU IQ SIMD tier ("AVX2+FMA" or "scalar").
const char * iq_cpu_tier_name();

// Compares every IQ3_S CPU tier this machine supports (AVX-512 BW+VNNI, AVX-512 VBMI) bit for bit against the
// AVX2 tier on synthetic blocks (1-4 tokens, zero-block skipping on and off, odd row ranges). Returns the number of
// mismatching outputs (0 = identical), or -1 when no AVX-512 tier is available. Prints details when verbose.
int iq_cpu_tier_selftest(bool verbose);

// True when `type` is supported by iq_moe_cpu_batch (all IQ/K expert types + MXFP4).
bool iq_cpu_expert_supported(uint32_t type);

// Runs a batch of RAM-resident routed experts (possibly different up_type and dn_type) on CPU:
//   out_routed[t, :] = sum_{(u, p) with pair_toks[p] == t}
//                      pair_wts[p] * W_dn[u] * clamped_relu2(W_up[u] * latent[t, :])
//
// NUMA / single-socket layout matches nc_cpu_moe.h:
// - Single socket (n_pools == 1): up_ptrs[0][u] has all Fx rows, dn_ptrs[0][u] has all L rows.
// - Multi-socket (n_pools == NH > 1): up_ptrs[X][u] has rows [X*(Fx/NH), (X+1)*(Fx/NH)) on node X,
//   and dn_ptrs[X][u] has rows [X*(L/NH), (X+1)*(L/NH)) on node X.
void iq_moe_cpu_batch(thread_pool * const * pools, int n_pools, CpuIqMoeScratch & scratch,
                      uint32_t up_type, uint32_t dn_type, int n_uniq,
                      const uint8_t * const * const * up_ptrs,
                      const uint8_t * const * const * dn_ptrs,
                      const int32_t * exp_off, const int32_t * pair_toks, const float * pair_wts,
                      const float * latent, float * out_routed,
                      int T, int L, int Fx);

}  // namespace nc
