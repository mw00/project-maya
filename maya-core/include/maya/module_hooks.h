// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/modules.md
#ifndef MAYA_MODULE_HOOKS_H
#define MAYA_MODULE_HOOKS_H

#include "module_abi.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Optional extension payloads referenced by maya_module_v1 (ABI major 1).
   All structs carry struct_size for forward-compatible minor extensions and
   use plain C types so modules built by any compiler interoperate with core. */

typedef struct maya_kv_sink {
    uint32_t struct_size;
    void *context;
    int (*emit)(void *context, const char *key, const char *value);
} maya_kv_sink;

/* Vision tower hook exposed via maya_module_v1::vision.
   lending_mode: 0 = CPU reference only, 1 = on-demand GPU VLEND/VRECLAIM. */
typedef struct maya_vision_hooks_v1 {
    uint32_t struct_size;
    uint32_t n_embd;
    uint32_t patch;
    uint32_t merge;
    uint32_t min_pixels;
    uint32_t max_pixels;
    uint32_t lending_mode;
    uint64_t bytes_per_row;
    const char *mmproj_arch;
    const char *tensor_prefix;
} maya_vision_hooks_v1;

/* Drafter hook exposed via maya_module_v1::drafter.
   family matches maya::draft::family (1=mtp, 2=lookup, 3=dfly2, 4=dspark, 5=dflash2).
   room_invariant != 0 certifies that loading the drafter never shrinks the trunk
   expert or KV memory plan (checklist 4.2). */
typedef struct maya_drafter_hooks_v1 {
    uint32_t struct_size;
    uint32_t family;
    uint32_t max_drafts;
    uint32_t room_invariant;
    uint32_t n_taps;
    const uint32_t *tap_layers;
    uint64_t weight_bytes_hint;
    uint64_t kv_bytes_per_token;
    const char *tensor_prefix;
} maya_drafter_hooks_v1;

/* Planning request and cost override passed to maya_module_v1::cost_override.
   Allows a module to declare uneven tensor-parallel sharding capability, exact
   host all-reduce requirements, KV ring/spill bytes per token, and zero-RAM
   side-table accounting (side tables stay on direct-I/O storage, never RAM). */
typedef struct maya_plan_req {
    uint32_t struct_size;
    uint32_t devices;
    uint32_t context_tokens;
    uint32_t kv_format;
    uint32_t drafter_enabled;
    uint32_t kv_ring_cells;
    uint32_t kv_spill_enabled;
} maya_plan_req;

typedef struct maya_cost_model {
    uint32_t struct_size;
    uint64_t kv_bytes_per_token;
    uint64_t kv_resident_bytes;
    uint64_t kv_spill_bytes;
    uint64_t side_table_ram_bytes;      /* must be 0 when direct-I/O side table is active */
    uint64_t side_table_storage_bytes;  /* on-disk side table size */
    uint64_t drafter_extra_bytes;       /* 0 when room_invariant holds for trunk budget */
    uint32_t tp_supported;              /* non-zero when uneven TP + host AR is supported */
    uint32_t tp_units;                  /* shardable units (heads or projections) */
    uint32_t host_ar_exact;             /* non-zero: exact fixed-order double host all-reduce */
    uint32_t mixed_gate_up;             /* non-zero: gate and up expert tensors may differ in type */
} maya_cost_model;

#ifdef __cplusplus
}
#endif
#endif
