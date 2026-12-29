/* SPDX-License-Identifier: MIT */
#ifndef GL_GPU_ATTN_CORE_H
#define GL_GPU_ATTN_CORE_H

/* the attention core (docs/attention-core.md): one attention for every family. a query's keys in units of
   ATTN_UNIT at absolute positions (a list's: ATTN_UNIT of its entries), each unit's online softmax from nothing,
   folded in order from the sink; ATTN_TILE keys a tile, ascending; f16 operands on the matrix cores, F32 sums - so a
   token's bits are its own whatever its step, its batch or its decode. a family supplies its rows' format, its logit
   term, its sink and its gate; rope, clips and norms come before it */

#include <stdbool.h>
#include <stdint.h>

#include "err.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ATTN_UNIT 256       /* a unit's keys (Inkling's, every family's default) */
#define ATTN_UNIT_HEADS 128u /* split-unit keys for GQA head-block families (Q4x, LFM3, MC5, MG) */
#define ATTN_UNIT_MLA 32u    /* split-unit keys for MLA latent attention (Hy4) */
#define ATTN_TILE 16         /* a tile's keys (WMMA's) */
#define ATTN_HEAD 128 /* Inkling's head (its records' rows); C1: 256 too (Qwen's) */
#define ATTN_HEAD_MAX 256
#define ATTN_GROUP_MAX 8 /* query heads a KV head at most (a prompt block's waves) */
#define ATTN_REL 16      /* ATTN_TERM_REL's states a head (its sum unrolled) */
#define ATTN_EXTENT_MAX 1024
/* Inkling's records (ink2_to_kv8, ink2_to_kv5): a head's row of ATTN_HEAD values */
#define ATTN_KV8_BLOCK 32 /* values a scale */
#define ATTN_KV8_RECORD (ATTN_HEAD + ATTN_HEAD / ATTN_KV8_BLOCK * 2) /* int8s, then f16 scales */
#define ATTN_KV5_RECORD (ATTN_HEAD / 2 + ATTN_HEAD / 8 + ATTN_HEAD / ATTN_KV8_BLOCK * 2) /* nibbles, fifth bits, scales */

/* a cache row's format, keys and values each their own */
typedef enum AttnRows
{
  ATTN_ROWS_F32,
  ATTN_ROWS_F16,  /* IEEE half bits (ink2_to_f16's) */
  ATTN_ROWS_KV8,  /* Inkling's Q8 records (ink2_to_kv8's): a head's int8s, then a f16 scale a 32 */
  ATTN_ROWS_KV5,  /* Inkling's Q5 records (ink2_to_kv5's), values alone */
  ATTN_ROWS_Q8_0, /* ggml's Q8_0 blocks (q4x_kv_put's) */
  ATTN_ROWS_Q4_1, /* ggml's Q4_1 blocks (20 B / 32 vals: f16 d, f16 m, 16 B nibbles; Muse-Glimmer global KV) */
  ATTN_ROWS_MLA_F32, /* an MLA row (hy4_mla_kv's): the latent then the rope part, F32 - keys the whole row (dk), values
                        its latent (dv); keys and values the same rows */
  ATTN_ROWS_MLA_Q8,  /* an MLA row, its latent Q8_0 blocks then its rope part F32 */
  ATTN_ROWS_FP8,     /* DeepSeek's window (kvfmt.h's KV_FP8): E4M3 codes, a power-of-two scale a 32 - a latent row, its
                        key and its value for every head */
  ATTN_ROWS_FP4,     /* DeepSeek's compressed rows (KV_FP4_E4M3): E2M1 codes, an E4M3 scale a 16 */
} AttnRows;

/* a sink logit (no value): none, a (token, head)'s (Inkling's), or a head's (Hy4's, DeepSeek's) */
typedef enum AttnSink
{
  ATTN_SINK_NONE,
  ATTN_SINK_TOKEN,
  ATTN_SINK_HEAD,
} AttnSink;

/* a logit's term past q . k scaling */
typedef enum AttnTerm
{
  ATTN_TERM_NONE,
  ATTN_TERM_REL, /* Inkling's relative bias: rel[t][h] . rel_proj[:, d] at distance d < extent, else 0 */
} AttnTerm;

/* a prompt block's rows: tokens of one query head (Inkling's: 16 tokens a tile, their keys shared), or one token's
   query heads (Qwen's: its picks its own - a tile's rows must read the same keys, the matrix cores not blind to a key
   its weight zeroes) */
typedef enum AttnBlock
{
  ATTN_BLOCK_TOKENS,
  ATTN_BLOCK_HEADS,
  ATTN_BLOCK_DRAFT, /* a drafter's block: its queries against the ring's context (from keys.key0 to the block, a
                       position's row position % slots) and the block's own keys (keys.own_k / own_v, F32), not causal;
                       the ring's rows its family's kernel: f16 Inkling's MTP, F32 Qwen's DFlash; a group of
                       ATTN_DRAFT_G16 over an unpaged ring of either, DSpark's */
} AttnBlock;

/* a drafter block's query heads a KV head that takes DSpark's GQA-16 kernel (heads of 128, an unpaged ring, f16 or F32)
   whatever the ring's rows: a family's other drafters (Inkling's MTP) refuse this group */
#define ATTN_DRAFT_G16 16

/* what one gate value scales: none, a head's values, a value */
typedef enum AttnGate
{
  ATTN_GATE_NONE,
  ATTN_GATE_HEAD,
  ATTN_GATE_VALUE,
} AttnGate;

/* a layer kind's attention, checked whole at attn_core_create */
typedef struct AttnCoreDesc
{
  uint32_t heads, kv_heads; /* GQA: heads / kv_heads query heads a key head, consecutive */
  uint32_t dk, dv;          /* a key's and a value's dims */
  AttnRows k_rows, v_rows;
  uint32_t window;          /* the keys a token sees, itself the last (0: every one before it) */
  float scaling;            /* q . k's */
  AttnTerm term;
  uint32_t d_rel, extent;   /* ATTN_TERM_REL's */
  AttnSink sink;
  AttnGate gate;            /* sigmoid(gate) times the output */
  AttnBlock block;
  uint32_t ratio;           /* picks' blocks of keys (0: no picks; ATTN_BLOCK_HEADS alone) - MLA's: its groups' */
  uint32_t unit;            /* a unit's keys, a multiple of ATTN_TILE (0: ATTN_UNIT); a family's, fixed with its bits */
  uint32_t slots;           /* the cache's rows: 0 a row a position, else a ring (a position's row position % slots: at
                               least the window and a step's tokens past it) */
  bool apart;               /* a family whose prompt and decode read apart (glimmer1.7b's, q35's): the step's read picks
                               the prompt's kernel or the decode's, each its own bits; else one kernel for both */
  AttnRows s_rows;          /* the selected rows' (a latent's: AttnKeys' rows, FP4 or F32) */
  uint32_t max_sel;         /* a latent's selected rows a query at most (0: its window alone) */
  uint32_t max_tokens;      /* a step's queries at most */
  uint32_t max_keys;        /* a query's keys at most (positions: the context; lists: their stride) */
  uint32_t page_size;       /* 0: contiguous (or ring when slots != 0); else a power of two (rows per physical page
                               in the shared KV pool: logical row r -> block_table[r / page_size] * page_size +
                               r % page_size). For ATTN_ROWS_FP8 (latent), applies to keys.rows (ckv) while slots
                               remains the FP8 window ring */
  bool causal;              /* ATTN_BLOCK_DRAFT's DFlash/DSpark ring (not Inkling's MTP): a block place's own keys
                               the block's places up to itself (Qwen4's DFlash2; the context as before); false: all */
  bool df16;                /* ATTN_BLOCK_DRAFT's DFlash2 F16 ring (not Inkling's MTP): selects attn_df16 over
                               attn_mtp for non-causal G <= 16 rings (e.g. LFM3's G=4) */
} AttnCoreDesc;

typedef struct AttnCore AttnCore;

/* the device scratch a core for d borrows (a split decode's units' partials): its bytes */
uint64_t attn_core_scratch(const AttnCoreDesc *d);
/* the core for d over scratch (the device's, attn_core_scratch(d) bytes at least; borrowed - its owner frees it, and
   may use it between steps: a step's alone); NULL with err naming what it does not take - a dim, a group, a format,
   a term, a bound, the scratch short */
AttnCore *attn_core_create(const AttnCoreDesc *d, void *scratch, uint64_t scratch_bytes, char err[GL_ERR_CAP]);
void attn_core_destroy(AttnCore *c);

/* a step's keys: the cache's rows from key0's position (row r the key at position key0 + r), n_keys of them; picks
   given (the desc's ratio), each query's keys its picked blocks (sel[t stride ..] ascending, npick[t] of them - npick
   equal to its visible blocks, (pos + 1) / ratio: every one, none read) then its tail (its visible blocks' end to
   itself); lists given, each query's own counts[t] positions (lists[t stride ..], any order) of the same rows. MLA's
   rows (the ring's or a row a position, read at a query's positions; key0 and n_keys unread): its groups given, each
   query's keys its npick[t] groups' of ratio positions (sel[t stride ..], ascending), the last its own to itself */
typedef struct AttnKeys
{
  const void *k, *v;
  uint32_t key0, n_keys;  /* key0 a multiple of ATTN_TILE */
  const int32_t *sel, *npick; /* NULL: every key */
  const uint32_t *lists;  /* NULL: positions */
  const int32_t *counts;
  uint32_t stride;        /* sel's or lists' entries a query */
  /* a latent's (FP8 rows): its window's ring k (= v; position % slots), then each query's npick[t] selected rows
     (sel[t stride ..]: rows of `rows`, in order); no window key below floor. k_wide / rows_wide: those rows given
     unpacked to F32 (ops_kv_unpack's: the same bits) */
  const void *rows;
  int32_t floor;
  bool k_wide, rows_wide;
  const float *own_k, *own_v; /* a draft block's own keys and values: [n_tok][kv_heads][dk] */
  const int32_t *block_table; /* NULL when page_size == 0 (or latent without paged rows); else device page table
                                 [ceil(max_rows / page_size)] mapping logical page -> physical page id */
} AttnKeys;

/* a step: n_tok queries at positions pos0 .. pos0 + n_tok - 1 (with positions: each a key, pos0 + t - key0 < n_keys) */
typedef struct AttnStep
{
  const float *q; /* [n_tok][heads][dk] */
  uint32_t n_tok, pos0;
  const int32_t *pos;          /* [n_tok]: each query's position, on the device (MLA's; NULL elsewhere: pos0 + t) */
  AttnKeys keys;
  const float *rel, *rel_proj; /* ATTN_TERM_REL's: [n_tok][heads][d_rel], [d_rel][extent] */
  const float *sink;           /* [n_tok][heads] (ATTN_SINK_TOKEN) or [heads] (ATTN_SINK_HEAD) */
  const float *gate;           /* [n_tok][heads][dv] or [n_tok][heads] (the desc's gate) */
  float *out;                  /* [n_tok][heads][dv] */
  void *x16;                   /* out also as mm_x16 lays it (NULL: not): its rows x16_row0 .. */
  int32_t *overflow;           /* x16's flag (mm_x16's) */
  uint32_t x16_row0;           /* the step's first row in x16 (a sequence's among a step's) */
  bool read;                   /* a prompt's step (the desc's apart: its kernel; else unread) */
  const void *q16;             /* MLA's reads (attn_core_f16): q's values f16, its shape (q unread) */
  void *out16;                 /* MLA's reads (attn_core_f16): out's values f16, a head's rows together: [heads]
                                  [out16_rows][dv], the step's from x16_row0 (out unwritten); past f16's range the
                                  flag overflow set */
  uint32_t out16_rows;
} AttnStep;

/* the core's reads take q16 and out16: q's values rounded to f16 (as the read rounds q), out's rounded to f16 */
bool attn_core_f16(const AttnCore *c);

/* the step on stream; false (nothing written) when it is past the core's desc: more tokens or keys, a list with
   positions' term, a key0 off a tile */
bool attn_core_run(const AttnCore *c, const AttnStep *s, void *stream);

#define ATTN_MAX_STEPS 16 /* attn_core_run_many's most steps in one launch (chunked past it) */
/* n_steps independent sequences' steps on the same core, bit-for-bit the same outputs as attn_core_run on each */
bool attn_core_run_many(const AttnCore *c, const AttnStep *steps, uint32_t n_steps, void *stream);

/* Device-control-table Muse-Glimmer GQA-16 dispatch for CUDA Graph capture/replay (0-ULP identical to run_many). */
typedef struct AttnMg16Ctrl
{
  const float *q, *gate;
  float *out;
  void *x16;
  int32_t *overflow;
  const void *global_kc, *global_vc;
  const int32_t *pos0;
  const uint32_t *off, *len, *run_of;
  const int32_t *const *pages;
  uint8_t *const *swa_k_slab;
  uint8_t *const *swa_v_slab;
  const uint64_t *swa_layer_bytes;
  uint32_t layer_idx;
  uint32_t n_runs, n_tok, max_len, max_ch;
} AttnMg16Ctrl;

bool attn_core_run_mg16_ctrl(const AttnCore *c, const AttnMg16Ctrl *ctrl, void *stream);

/* Device-control-table Qwen4 ATTN_BLOCK_HEADS (HD=256) dispatch for CUDA Graph capture/replay (0-ULP identical). */
typedef struct AttnQ4xCtrl
{
  const float *q, *gate;
  float *out;
  void *x16;
  int32_t *overflow;
  const void *kc, *vc;
  const int32_t *sel, *npick;  /* NULL when dense */
  const int32_t *pos0;         /* device [n_runs] */
  const uint32_t *run_of;      /* device [n_tok] */
  const uint32_t *tok_in;      /* device [n_tok] */
  const int32_t *const *pages; /* device [n_runs] */
  uint32_t blocks;             /* sel stride when sparse, else 0 */
  uint32_t n_tok;              /* total flat tokens */
  uint32_t max_chunks;         /* chunk count for grid.z */
} AttnQ4xCtrl;

bool attn_core_run_q4x_ctrl(const AttnCore *c, const AttnQ4xCtrl *ctrl, void *stream);

#ifdef __cplusplus
}
#endif

#endif
