// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// q4::backend adapter over maya::loader::Registry + maya::e2e::{gpu_model,cpu_model}
// for all registered in-scope plug-in model modules (ik2, nemochonk, glm53, ds4, hy4).
#pragma once

#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_mmproj.h"
#include "src/backend/backend_abi.h"
#include "src/exec/runtime_policy.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace maya::loader {
class Registry;
}

namespace maya::exec {

struct module_backend_options {
    std::string model_path;
    std::string backend_name = "cpu";  // "cpu", "cuda", "hip", "sycl"
    const maya_backend_ops_v1 *gpu_ops = nullptr;
    int device_index = 0;
    std::vector<int> devices;          // non-empty: multi-GPU device list (e.g. {0, 1})
    std::vector<int> layer_counts;     // optional --layer-split manual counts / boundary
    uint64_t vram_reserve = 512ull << 20;
    std::vector<uint64_t> vram_reserves; // optional per-GPU --reserve-gb bytes
    bool has_ram_cap = false;          // true when --ram-gb was explicitly supplied
    uint64_t ram_cap_bytes = 0;        // explicit --ram-gb budget for offloaded experts (bytes)
    uint32_t kv_resident = 0;          // >0: GpuStore VRAM residency cap (spills to host_mapped)
    std::string kv_cold_dir;           // optional NVMe dir for L4 Direct-I/O cold KV spill (refuses HDDs)
    size_t kv_warm_cache_bytes = 0;    // optional Warm Pinned-RAM LRU block cache cap for L4 spill
    bool indexer_quant = false;
    bool engram_ram = false;           // opt-in pinned Engram table RAM residency (--engram-ram / MAYA_ENGRAM_RAM=1)        // opt-in symmetric int8 + FP16-scale indexer keys (ds4/glm53)
    bool prefix_sharing = false;       // opt-in cross-slot PrefixBlockPool + Q4RF checkpoint sharing (Phase 3)
    uint32_t prefix_block_tokens = 16; // immutable prefix block size (16 default, 16/64 supported)
    std::string prefix_cold_dir;       // optional NVMe dir for cold prefix block L4 spill (refuses HDDs)
    size_t prefix_warm_bytes = 0;      // optional Warm RAM cap for PrefixBlockPool
    int64_t n_ctx = 0;      // 0: min(32768, trained context)
    int64_t prefill_chunk = 512; // --prefill-chunk hint for upfront TP comm and ledger headroom sizing
    int n_seq_max = 1;      // --parallel N live sequence slots
    int n_threads = 0;
    bool repeatable = true;
    uint32_t max_layers = 0;  // 0: all layers
    std::string kv_type;      // "", "auto", "f16", "f32", "fp8", "q8", "q4_0", "nvfp4", "rq4", "seal4", "kvarn*"
    std::string kv_k_type;    // optional typed K precision (when distinct from kv_type)
    std::string kv_v_type;    // optional typed V precision (when distinct from kv_type)
    int32_t kv_tail_tokens = 0; // optional FP16 tail window for quantized KV
    bool kv_is_default = false; // true when kv_type came from CLI default (preserves ds4 mla_fp4 auto-promotion)
    std::string profile_path; // optional --profile path for ExpertPool
    std::string mmproj_path;  // optional --mmproj vision projector GGUF (refused on text-only hy4)
    bool enable_vision_lend = true; // enable VLEND/VRECLAIM on vision-capable modules
    bool mtp = false;         // enable built-in / attached GPU MTP drafting
    bool dflash2 = false;     // enable external DFlash2 drafter (reserves head-GPU budget)
    uint64_t dflash2_bytes = 0; // exact external DFlash2 drafter VRAM estimate (weights + pad)
    bool require_mtp = false; // #2074: fail closed if no usable MTP block is available
    std::string mtp_path;     // optional external --mtp / --dfly2 / --dspark / --draft-model GGUF or .json/.bin
    std::string dspark_vram_policy;  // optional DS4_DSPARK_VRAM override ("0", "auto", "512M", etc.)
    uint32_t mtp_draft_vocab = 0;    // optional MAYA_NC_MTP_DRAFT_VOCAB short-vocab cap override
    // Live multi-GPU TP=2/3/4/8 options (H21).
    std::string multi_gpu_mode;     // "", "auto", "tp", "lead-helper", "pipeline"
    std::string tp_allreduce_mode;  // "", "auto", "direct", "copy", "host"
    bool head_tp = true;            // enable homogeneous LM head sharding (guarded by DFly2.1)
    bool dfly2_active = false;      // DFly2 / DFly2.1 external drafter active (auto-detected from mtp_path)
    bool dfly2_own_lm_head = false; // true only if DFly2 pack owns its own lm_head
    const maya::loader::Registry *test_registry = nullptr; // unit-test fixture registry override (nullptr = strict production)
};

struct loaded_module_info {
    std::string module_id;
    std::string display_name;
    std::string architecture;
    uint32_t n_layer = 0;
    uint32_t n_embd = 0;
    uint32_t n_vocab = 0;
    uint32_t n_ctx_train = 0;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint64_t total_tensors = 0;
    uint64_t bound_slots = 0;
    uint64_t bound_unique_tensors = 0;
    uint64_t unmapped_tensors = 0;
    uint64_t file_bytes = 0;
    uint64_t data_bytes = 0;
    size_t n_parts = 0;
    uint32_t gguf_version = 0;
    std::string type_summary;
    bool vision_supported = false;
    bool mmproj_loaded = false;
    std::shared_ptr<const q4::mmproj> mmproj;
    std::string mmproj_error;
    std::string mmproj_projector;
    int32_t vision_patch = 0;
    int32_t vision_merge = 2;
    int32_t vision_min_pixels = 0;
    int32_t vision_max_pixels = 0;
    uint64_t vision_lend_cap = 0;
    bool mtp_available = false;
    bool dfly2_active = false;
    bool dfly2_shares_q6k_head = false;
    uint64_t dfly2_shared_head_bytes_saved = 0;
    bool head_tp_guarded = false;
    bool dspark_xs2_active = false;
    bool dspark_auto_yielded = false;
    std::string dspark_yield_reason;
    // Live multi-GPU TP=2/3/4/8 telemetry & split_summary_ (H21 / H41f truthful execution mode).
    uint32_t tp_degree = 1;
    uint32_t ep_degree = 0;
    bool tp_live_allreduce = false;
    bool tp_vetoed = false;
    bool asymmetric_tp = false;
    std::string execution_mode;
    std::string tp_transport;
    bool head_tp = false;
    bool head_tp_dfly2_guard = false;
    bool shared_experts_replicated = false;
    std::string split_summary;
};

// Production union of per-rank TP expert placement ranges across TP ranks.
struct tp_expert_aggregate {
    uint64_t distinct_sharded_experts = 0;
    uint64_t shard_bytes              = 0;
    uint64_t replica_bytes            = 0;
};
tp_expert_aggregate aggregate_tp_expert_placements(
    const std::vector<maya::policy::TpExpertPlacement> &ranks);

// Opens, selects via maya::loader::Registry, binds, and creates a q4::backend
// wrapping cpu_model or gpu_model. Throws q4::error on unsupported/unknown
// architectures, binding failures, or missing GPU backend ops.
std::unique_ptr<q4::backend> make_module_backend(const module_backend_options &opt,
                                                 loaded_module_info *info_out = nullptr);

// Opens and binds a plug-in module without uploading weights (for --info).
loaded_module_info probe_module_info(const std::string &model_path);

// Eagerly preloads GPU weights and finalizes ExpertPool placement so backend_info()
// reports real vram_slots / ram_slots / disk_gb before INFO / READY are emitted.
void module_preload_weights(q4::backend &be);

// DFlash2 integration helpers for plug-in module backends (glm53).
struct module_dflash_gpu_ctx {
    q4_dev_ops *ops = nullptr;
    int         dev = 0;
    q4_launch   launch{};
};
bool configure_module_dflash_taps(q4::backend &be, const std::vector<int32_t> &target_layers);
void module_decode_tok_embd(const q4::backend &be, uint32_t token_id, float *dst);
void module_project_lm_head(q4::backend &be, const float *hidden_rows, uint32_t count, float *logits_out);
bool module_get_dflash_gpu_ctx(q4::backend &be, module_dflash_gpu_ctx &out);
void module_project_lm_head_dev(q4::backend &be, const float *d_hidden_rows, uint32_t count, float *logits_out,
                                int32_t *argmax_out = nullptr);
bool module_project_lm_head_top_dev(q4::backend &be, const float *d_hidden_rows, uint32_t count, uint32_t k,
                                    std::vector<int32_t> &ids_out, std::vector<float> &vals_out);

}  // namespace maya::exec
