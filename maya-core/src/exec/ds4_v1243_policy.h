// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// ds4_v1243_policy.h - Standalone v1.2.43 DeepSeek-V4.1-Flash policies & guards:
//   - #2229 / #2239: hc_pre_norm4_vec8 & hc_post_inplace4_inv_vec8 T > 16 small-T parity guard
//   - #2233: NE=2 grouped MoE dispatch bucket & mx_down_rows2_kernel<2> gate
//   - #2237: gfx906 + gfx1030 (RDNA2) int8 sdot4 DSA indexer capability gate
//   - #2236: DS4_STREAM_PRIO opt-in TP stream priority switch
//   - #2199: ParLookupGate (unbiased continuation tracking & pure-extension gating for parallel lookup)
//   - #2048: MAYA_DS4_RHELPER_TP cold remote helper beside TP lead placement/sync rules
//   - #2162: discrete HIP low --reserve-mib cold-start late floor & post-load headroom risk
//   - v1.2.42 P2: exact per-member TP slot trimming & DSpark auto-yield VRAM policy
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace maya::ds4 {

// ---- #2229 / #2239: small-T HC vec8 parity guards -------------------------------------------------
bool allow_hc_pre_norm4_vec8(int hc, int dim, int T, uintptr_t h_ptr, uintptr_t x_ptr, uintptr_t w_ptr,
                             uintptr_t x16_ptr);
bool allow_hc_post_inplace4_inv_vec8(int hc, int dim, int T, uintptr_t y16_ptr, uintptr_t h_ptr,
                                     bool has_next_norm, uintptr_t next_x_ptr, uintptr_t next_w_ptr,
                                     uintptr_t next_x16_ptr);

// ---- #2233: NE=2 grouped MoE dispatch & mx_down_rows2 ---------------------------------------------
int  select_moe_group_ne(int ne_max);
bool allow_mx_down_rows2(int ne_bucket, int n_embd, uint32_t grid_x);

// ---- #2237: int8 sdot4 DSA indexer capability (gfx906 + gfx1030 RDNA2 + CUDA cc >= 61) ------------
bool arch_supports_sdot4_indexer(const std::string &arch, int cuda_cc = 0);

// ---- #2236: opt-in high-priority TP all-reduce streams (DS4_STREAM_PRIO / MAYA_DS4_STREAM_PRIO) ---
bool stream_prio_enabled();

// ---- #2199: ParLookupGate -------------------------------------------------------------------------
bool parallel_lookup_enabled();

class ParLookupGate {
public:
    static constexpr int    kBuckets               = 4;
    static constexpr double kPriorQ[kBuckets]      = {0.40, 0.65, 0.80, 0.88};
    static constexpr double kPriorN                = 2.0;
    static constexpr double kDecay                 = 0.95;
    static constexpr double kFade                  = 0.995;
    static constexpr double kMinQ                  = 0.35;
    static constexpr double kTauFloor              = 0.25;
    static constexpr double kMargin                = 0.03;

    static int    bucket(int match);
    static double unit_prob(float c);
    static void   conf_chain(const float *conf, int n, double *out);

    double rate(int match) const;
    void   observe(int match, int cont_off, int cont_acc);
    bool   fade_if_below_prior(int match);
    int    extend(const double *q_ds, int n_ds, int cand_k, int match, double tau_eff,
                  std::vector<double> &out_q, bool *faded = nullptr);

private:
    std::array<double, kBuckets> ok_{}, bad_{};
};

// ---- #2048: MAYA_DS4_RHELPER_TP remote cold helper beside TP lead ---------------------------------
struct RemoteHelperTpConfig {
    bool enabled                 = false;
    bool exclude_helper_from_lru = true;   // prevent duplicate summing across TP lead VRAM & remote helper
    bool keep_moe_late_part      = true;   // fold remote helper sums before publishing TP seq
};
RemoteHelperTpConfig resolve_rhelper_tp_config(bool has_remote_helper, int tp_world_size);

// ---- #2162: discrete HIP low --reserve-mib late-allocation OOM guards -----------------------------
size_t hip_cold_late_floor_bytes(size_t reserve_b, bool is_hip, bool is_integrated, bool has_explicit_late_mb);
// Returns 0 = ok, 1 = warn (< 384 MiB free), 2 = critical/refuse (< 192 MiB free).
int    hip_post_load_headroom_risk(size_t free_b, size_t reserve_b, bool is_hip, bool is_integrated);
// Tightened shortfall tolerance for small explicit reserves (< 512 MiB -> min(64 MiB, reserve/16)).
size_t vram_late_shortfall_tolerance(size_t reserve_b);

// ---- v1.2.42 P2: exact per-member TP slot trimming & DSpark auto-yield ----------------------------
struct TpTrimLayer {
    int                 n_vram = 0;
    bool                split  = true;
    std::vector<double> member_bytes;
};
bool trim_tp_member_slots(std::vector<TpTrimLayer> &layers,
                          const std::vector<double> &own,
                          std::vector<int> *trimmed_per_member = nullptr,
                          int *fail_member = nullptr);

struct DsparkAutoYieldInput {
    bool   enabled      = false;
    bool   explicit_cap = false;
    double main_budget  = 0.0;
    double main_want    = 0.0;
    double threshold    = 0.60;
};
double dspark_main_fit(double main_budget, double main_want);
bool   dspark_auto_yield(const DsparkAutoYieldInput &in);
int    dspark_auto_yield_keep(int hot, int n_exp, double member_room, double ucount);

}  // namespace maya::ds4
