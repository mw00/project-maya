/* SPDX-License-Identifier: MIT */
/* internal DFlash2/DSpark core helpers shared by hip_dflash_core.c and hip_dflash_mem.c */
#pragma once

#include "dflash_core.h"
#include "q4x_ops.h"

#define DF_F sizeof(float)
#define DF_RING_F16_STEP 16u   /* attn_df16::kStep minimum ring slots */
#define DF_RING_F16_MAX_GQA 16 /* maximum GQA group ratio supported by attn_df16 */
#define DF_ATTN_BATCH_MAX 16u  /* attn_core_run_many batch cap */

/* DSpark (GQA-16) and DFlash2 (G <= 16, causal or non-causal) HD=Q4X_DF_HEAD rings store f16 directly when
   ring >= DF_RING_F16_STEP (attn_df16::kStep) on both HIP and CUDA builds */
static inline bool df_ring_f16(const Q4xDflashGeometry *g, uint32_t ring)
{
  if (!g || g->head_dim != Q4X_DF_HEAD || g->n_kv_heads < 1 || g->n_heads % g->n_kv_heads != 0 ||
      ring < DF_RING_F16_STEP || g->window < 1)
    return false;
  const int gr = g->n_heads / g->n_kv_heads;
  return (g->confidence && !g->conv_group && gr == DF_RING_F16_MAX_GQA) ||
         (!g->confidence && gr >= 1 && gr <= DF_RING_F16_MAX_GQA);
}
