// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/modules.md
#ifndef MAYA_OPS_H
#define MAYA_OPS_H

#include <stdint.h>
#include "core_blocks.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MAYA_OPS_ABI_MAJOR 1u
#define MAYA_OPS_ABI_MINOR 2u

/* All arguments are borrowed. Layers are half-open ranges of the trunk.
   A block runs over all the rows in this step on host-owned tensor slots. */
typedef enum maya_block_kind {
    MAYA_LAYER_BEGIN, MAYA_PLE, MAYA_HC_MIX, MAYA_ATTENTION, MAYA_GDN,
    MAYA_RESIDUAL_STEER_TAP, MAYA_MOE, MAYA_MM_MULTI,
    MAYA_NORM_ROPE, MAYA_EPILOGUE, MAYA_KDA, MAYA_MLA, MAYA_MSA, MAYA_SWA,
    MAYA_HC_STREAM, MAYA_KV_STEP
} maya_block_kind;
typedef enum maya_combine { MAYA_NO_COMBINE, MAYA_ADD, MAYA_HC_COMBINE } maya_combine;
typedef enum maya_next_norm { MAYA_NO_NORM, MAYA_FFN_NORM, MAYA_NEXT_LAYER_NORM } maya_next_norm;
/* A weight role identifies both a bound matrix and its output slot. */
typedef enum maya_input { MAYA_SIDE_EMBEDDING } maya_input;
typedef struct maya_mm_multi {
    uint32_t layer, input, projections;
    const uint32_t *weights;
} maya_mm_multi;
typedef struct maya_block_desc {
    uint32_t layer, kind, ffn;
    uint32_t combine, next_norm;
} maya_block_desc;
typedef struct maya_step {
    uint32_t struct_size, first, end, rows;
    void *context;
} maya_step;
typedef struct maya_ops_v1 {
    uint32_t abi_major, abi_minor, struct_size;
    int (*block)(maya_step *, const maya_block_desc *);
    int (*mm_multi)(maya_step *, const maya_mm_multi *);
    /* Extended structural blocks. A null callback refuses the call; the host
       supplies CPU reference callbacks for every engine build. */
    int (*norm_rope)(maya_step *, const maya_block_desc *, const struct maya_norm_rope_desc *);
    int (*epilogue)(maya_step *, const maya_block_desc *, const struct maya_epilogue_desc *);
    int (*kda)(maya_step *, const maya_block_desc *, const struct maya_kda_desc *);
    int (*mla)(maya_step *, const maya_block_desc *, const struct maya_mla_desc *);
    int (*msa)(maya_step *, const maya_block_desc *, const struct maya_msa_desc *);
    int (*swa)(maya_step *, const maya_block_desc *, const struct maya_swa_desc *);
    int (*hc_stream)(maya_step *, const maya_block_desc *, const struct maya_hc_stream_desc *);
    int (*kv_step)(maya_step *, const maya_block_desc *, const struct maya_kv_step_desc *);
} maya_ops_v1;

#ifdef __cplusplus
}
#endif
#endif
