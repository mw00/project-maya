// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// multi_gpu_plan.h - reusable heterogeneous and homogeneous multi-GPU layer-split
// and asymmetric Lead+Helper planner built on maya::multigpu::tp_plan /
// plan_uneven_tp (works across mixed discrete CUDA GPUs, mixed APU + discrete
// GPU HIP, and 3x homogeneous discrete CUDA GPUs without per-model duplication).
#pragma once

#include "include/maya/multi_gpu.h"
#include "q4_dev.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace maya::exec {

struct DeviceBudget {
    int         device_index = 0;
    uint64_t    usable_vram  = 0;
    double      speed_score  = 1.0;
    double      bw_gbps      = 0.0;
    bool        integrated   = false;
    int         n_cu         = 0;
    std::string arch         = {};
    std::string name         = {};
    // True when usable_vram represents a known capacity (even if exhausted to 0).
    // False with usable_vram == 0 denotes unknown/unbounded capacity.
    bool        vram_known   = false;
};

inline bool has_known_vram(const DeviceBudget &d) noexcept {
    return d.vram_known || d.usable_vram > 0ull;
}

struct LayerSplitInput {
    uint32_t              n_layer = 0;
    std::vector<uint64_t> layer_bytes;       // per-layer dense + routed-expert weight bytes
    uint64_t              embed_bytes = 0;   // stage 0 embedding weight bytes
    uint64_t              head_bytes  = 0;   // output head weight bytes (Lead in LeadHelper, else last stage)
    // Non-zero when layer il must remain on the same device as layer il-1 (e.g., paired MoE slots).
    std::vector<uint8_t>  atomic_with_prev;
    // Optional manual --layer-split counts (or single cut boundary for 2 GPUs).
    std::vector<int>      manual_counts;
    // P0-09: optional repeated-core schedule metadata and max_layers cap (0 = uncapped).
    uint32_t              max_layers           = 0;
    uint32_t              loop_count           = 1;
    uint32_t              loop_core_start      = 0;
    uint32_t              loop_core_end        = 0;
    uint32_t              total_logical_visits = 0;
};

struct LayerSplitPlan {
    maya::multigpu::tp_plan tp;
    std::vector<int>        stage_ranks;     // ordinal into caller's devs[] for each shard 0..S-1
    std::vector<uint64_t>   stage_bytes;
    std::vector<bool>       fits_vram;
    std::string             summary;
};

// DS4 MAYA_DS4_RHELPER_TP routing plan (0=off, 1=auto on >=2 homogeneous helpers, 2..8=explicit).
struct Ds4HelperTpPlan {
    int              requested_mode = 0;
    uint32_t         tp_degree      = 0;  // 0 when off or fail-closed fallback; 2..8 when active
    std::vector<int> helper_tp_ranks;     // indices into devs (excluding lead_rank)
    bool             fallback       = false;
    std::string      reason;
};

// Live asymmetric Lead+Helper stage plan (Lead holds embeddings + LM head + hot attention/KV
// at stage 0; helpers execute offloaded tail stages or a homogeneous helper TP subgroup for ds4).
struct LeadHelperPlan {
    bool             active          = false;
    int              lead_rank       = 0;  // index into devs
    std::vector<int> helper_ranks;         // non-lead indices into devs
    std::vector<int> stage_order;          // index into devs for each stage 0..S-1
    bool             lm_head_on_lead = false;
    LayerSplitPlan   layer_plan;           // shards ordered by stage_order
    Ds4HelperTpPlan  ds4_rhelper_tp;
    std::string      summary;              // accurate split_summary_
};

enum class MultiGpuTopology : uint32_t {
    Single         = 0,
    Pipeline       = 1,
    TensorParallel = 2,
    LeadHelper     = 3,
};

const char *topology_name(MultiGpuTopology t);

struct TopologyInput {
    LayerSplitInput layer_in;
    std::string     module_id;                    // in-scope: qwen4moe, ik2, nemochonk, glm53, ds4, hy4
    std::string     architecture;                 // e.g. "glm5-next" (in-scope) vs "glm-dsa" (744B out-of-scope)
    uint32_t        n_head                  = 0;
    uint32_t        n_kv_head               = 0;
    uint32_t        n_expert                = 0;
    uint32_t        n_vocab                 = 0;
    uint32_t        n_ff                    = 0;  // MoE expert intermediate width (e.g. 1536 for glm53 Flash)
    uint64_t        expert_bytes_per_layer  = 0;  // total routed expert bytes in one MoE layer (all experts)
    uint64_t        dense_bytes_total       = 0;  // all non-routed dense + embed + head bytes across model
    bool            has_shared_experts      = false;
    bool            allow_head_tp           = true;   // allow homogeneous LM head sharding (guarded by DFly2.1)
    bool            dfly2_active            = false;  // DFly2 / DFly2.1 external drafter active (e.g. hy4)
    bool            dfly2_own_lm_head       = false;  // true only if drafter owns its own lm_head
    std::string     preferred_mode;               // "", "auto", "tp", "lead-helper", "pipeline"
    int             ds4_rhelper_tp_override = -1; // -1 = read MAYA_DS4_RHELPER_TP env
    bool            allow_lm_head_on_lead   = true;
    bool            repeatable              = false;  // disable helper expert split when repeatable order is required
    bool            ik2_has_attn_res        = false; // true when real IK2 has attn_res_query / output_res_query cuts
    // Optional pre-allocation TP eligibility predicate (R1): returns true iff the model can
    // execute live intra-layer TP at degree `tp_degree`. When set and returning false, the
    // planner vetoes TensorParallel / tp_stage_groups cleanly before any communicator allocation.
    std::function<bool(uint32_t)> tp_can_shard;
    // P1-02: optional explicit active worker set supplied by live runtime callers.
    std::vector<int> active_worker_ranks;
    // #2533: optional extra head-stage VRAM bytes (e.g. DSpark external drafter weights)
    // included in the head stage fixed VRAM charge during DS4 TP stage group weighting.
    uint64_t head_extra_bytes = 0ull;
};

struct HeadTpDecision {
    bool                    enabled          = false;
    bool                    guarded_by_dfly2 = false;
    std::string             status;  // "on(v0+v1+...)", "off(dfly2.1-guard)", "off(heterogeneous)", ...
    maya::multigpu::tp_plan vocab_plan;
};

struct TpStageGroup {
    uint32_t         stage_idx   = 0;
    uint32_t         layer_begin = 0;
    uint32_t         layer_end   = 0;
    std::vector<int> ranks;            // indices into devs (size 1 = single GPU, size >= 2 = TP group)
    bool             is_lead     = false;
    bool             holds_head  = false;
    uint64_t         stage_bytes = 0;
    uint64_t         vram_bytes  = 0;
    double           bw_gbps     = 0.0;
};

struct MultiGpuPlan {
    MultiGpuTopology          topology                 = MultiGpuTopology::Single;
    LayerSplitPlan            layer_plan;
    LeadHelperPlan            lead_helper;
    maya::multigpu::tp_plan   head_tp;                  // attention head TP shard plan
    maya::multigpu::tp_plan   kv_tp;                    // KV head TP shard plan
    maya::multigpu::ep_plan   expert_ep;                // routed expert EP/TP shard plan
    maya::multigpu::tp_plan   vocab_head_tp;            // homogeneous LM-head vocab shard plan (when head_tp_enabled)
    bool                      is_homogeneous           = false;
    bool                      replicate_shared_experts = false;  // shared experts, norms, routers replicated in TP
    bool                      head_tp_enabled          = false;
    bool                      head_tp_guarded_by_dfly2 = false;
    std::string               head_tp_status           = "off(single)";
    int                       lead_rank                = 0;
    std::vector<int>          helper_ranks;
    uint32_t                  lead_experts             = 0;
    uint32_t                  ep_spill_experts         = 0;   // experts exceeding aggregate VRAM (no over-cap EP map)
    std::vector<int>          tp_worker_ranks;          // non-empty: homogeneous intra-layer TP worker subgroup
    int                       tp_head_helper_rank      = -1;  // >=0: separate Lead GPU holding LM head + DFly2.1
    std::vector<TpStageGroup> tp_stage_groups;          // non-empty: multi-stage TP groups (e.g. Lead + 2x TP4 on ds4)
    bool                      hy4_expert_helper        = false; // true: Lead holds all dense+KV+hot experts, Helper holds cold routed experts
    LeadHelperPlan            hy4_predecessor_lead_helper;      // preserved ordinary Lead+Helper plan before helper override
    LayerSplitPlan            hy4_predecessor_layer_plan;       // preserved ordinary LayerSplit plan before helper override
    uint32_t                  ep_degree                = 0;   // >0 when EP=N shards whole experts (e.g. glm53 n_ff=1536)
    bool                      use_expert_parallel      = false;
    bool                      tp_vetoed                = false;  // R1: pre-allocation eligibility vetoed TP cleanly
    std::string               tp_veto_reason;
    bool                      asymmetric_tp            = false;  // capability-derived BW-weighted asymmetric TP/EP
    std::string               weighted_tp_disabled_reason;       // P1-01: explicit reason when weighted TP is disabled
    bool                      is_incomplete_geometry_estimate = false;  // P1-02: standalone estimate pending exec checks
    bool                      execution_verified              = false;  // P1-02: true only when complete geometry supplied
    std::string               incomplete_geometry_reason;               // P1-02: missing geometry fields
    std::vector<double>       bw_weights;                        // normalized per-device BW weights (sum == 1.0)
    std::vector<uint32_t>     bw_ratio_parts;                    // integer BW ratio parts (e.g. {2, 1} for 936 vs 448 GB/s)
    std::string               summary;
};

// P0-09: Rejects max_layers caps that would truncate a repeated-core schedule (where
// loop_count > 1 and total logical visits exceed max_layers).
void validate_repeated_core_max_layers(const LayerSplitInput &in);

// P1-01: Returns true only when `module_id` supports weighted asymmetric TP ownership across
// the full Q/KV/expert operator chain (currently false for all plug-in routes).
bool supports_weighted_asymmetric_tp(const std::string &module_id);

// P1-02: Returns true only when `plan` was produced with complete execution geometry and
// is certified execution-verified (not an incomplete standalone estimate).
bool is_plan_execution_verified(const MultiGpuPlan &plan) noexcept;

// Returns true ONLY for the 6 in-scope models (qwen4moe, ik2, nemochonk, glm53 Flash, ds4, hy4).
// Explicitly excludes mm3, ling, qwen38, GLM-5.3-744B ("glm-dsa"), and Inkling-2-Small.
bool is_tp_in_scope_model(const std::string &module_id, const std::string &architecture = "");

// Returns true only when glm53 Flash can execute whole-expert EP=8 (currently false because
// glm53_tp_can_shard requires 256-block FFN width sharding with n_ff >= tp_degree * 256).
bool is_glm53_ep8_eligible(const TopologyInput &in, uint32_t tp_degree);

// Returns true only when ik2 has a live intra-layer TP executor at `tp_degree` (currently false).
bool is_ik2_tp_eligible(const TopologyInput &in, uint32_t tp_degree);

// Derive normalized integer memory-bandwidth ratio parts purely from DeviceBudget::bw_gbps
// (e.g. {936, 448} -> {2, 1}; homogeneous devices -> {1, 1, ...}). Never inspects GPU names.
std::vector<uint32_t> compute_bw_ratio_parts(const std::vector<DeviceBudget> &devs);

// Plan contiguous TP shards across `devs` weighted by DeviceBudget::bw_gbps, respecting `align`
// element block boundaries (e.g. 32/64/128) and covering [0, total) exactly.
maya::multigpu::tp_plan plan_bw_weighted_tp(const std::vector<DeviceBudget> &devs, uint64_t total,
                                            uint64_t align = 1u);

// Plan asymmetric routed expert ownership weighted by DeviceBudget::bw_gbps while respecting
// per-device usable_vram caps (assigning hottest experts [0..lead_count) to lead_rank).
maya::multigpu::ep_plan plan_bw_weighted_ep(const std::vector<DeviceBudget> &devs, uint32_t n_expert,
                                            uint64_t per_exp_bytes, uint64_t lead_dense_bytes, int lead_rank);

// Evaluate homogeneous LM-head TP sharding (head_tp) with the mandatory DFly2.1 guard (012242b5):
// when a shared-head DFly2.1 external drafter is active (dfly2_active && !dfly2_own_lm_head),
// head_tp is forced off so df.snap and drafter verification agree on replicated head weights.
HeadTpDecision evaluate_head_tp_policy(bool homogeneous_tp, uint32_t tp_degree, uint32_t n_vocab,
                                       bool allow_head_tp, bool dfly2_active, bool dfly2_own_lm_head);

// Format canonical split_summary_ string reporting TP degree, device IDs, AllReduce transport,
// replicated shared experts, head_tp status (including DFly2.1 guard), and per-rank layer/VRAM split.
std::string format_tp_split_summary(const MultiGpuPlan &plan, const std::vector<int> &device_ids,
                                    const std::string &allreduce_transport);

// Build a DeviceBudget from q4_dev_info and requested reserve headroom.
DeviceBudget make_device_budget(const q4_dev_info &di, uint64_t vram_reserve);

// Parse MAYA_DS4_RHELPER_TP environment value: 0=off, 1=auto, 2..8=explicit degree.
// Invalid values fail closed to 0 and set *invalid_out = true when provided.
int parse_ds4_rhelper_tp_env(const char *val, bool *invalid_out = nullptr);

// Resolve DS4 homogeneous helper TP subgroup for a given device list and lead_rank.
// Fails closed deterministically when fewer homogeneous helpers exist than required.
Ds4HelperTpPlan plan_ds4_rhelper_tp(const std::vector<DeviceBudget> &devs, int lead_rank,
                                    int env_mode_override = -1);

// Plan contiguous multi-GPU layer ranges respecting VRAM residency caps, speed
// weights (heterogeneous APU + discrete GPU), homogeneous balance (3x V100),
// and atomic layer pairing.
LayerSplitPlan plan_layer_split(const std::vector<DeviceBudget> &devs, const LayerSplitInput &in);

// Plan live asymmetric Lead+Helper split weighting layer counts by usable VRAM and
// memory bandwidth (measured_bw_gbps / n_cu), placing embeddings + LM head + hot
// attention/KV on Lead when headroom permits, and routing ds4 MAYA_DS4_RHELPER_TP.
LeadHelperPlan plan_lead_helper_split(const std::vector<DeviceBudget> &devs, const LayerSplitInput &in,
                                      const std::string &module_id = {}, int ds4_rhelper_tp_override = -1,
                                      bool allow_lm_head_on_lead = true);

// Plan generalized multi-stage TP groups for ds4 (e.g. Lead GPU 0 + 2x TP4 on 9 heterogeneous GPUs,
// 1x TP4 on 4 homogeneous GPUs, 2x TP4 on 8 homogeneous GPUs, or Lead + 1x TP4 on 5 GPUs).
// Returns empty vector when ineligible or disabled (fail-closed to standard pipeline/lead-helper).
std::vector<TpStageGroup> plan_ds4_tp_stage_groups(const std::vector<DeviceBudget> &devs, const TopologyInput &in);

// Choose multi-GPU topology (TensorParallel for homogeneous rigs, LeadHelper for
// asymmetric rigs where Lead holds dense + hot experts, or Pipeline when required).
MultiGpuPlan plan_multi_gpu_topology(const std::vector<DeviceBudget> &devs, const TopologyInput &in);

}  // namespace maya::exec
