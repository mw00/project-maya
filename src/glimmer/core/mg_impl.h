/* SPDX-License-Identifier: MIT */
/* Muse-Glimmer-1.5 forward & sequence internals:
   hip_mg_make.c: weight upload, GPU uniform-Q4_K check & FQ4 repack, identity, destroy
   hip_mg_bufs.c: global paged KV pool, phase-aliased scratch arena, Fq4Act & mapped controls
   hip_mg_mat.c:  FQ4 W4A8 + W4A16 fallback dispatch & probe hook
   hip_mg_layer.c: 52-layer hybrid SWA-2048 / Global-NoPE forward
   hip_mg_step.c: embedding + vision spans + weightless embd_norm + layers + head + softcap
   hip_mg_seq.c:  sequence lifecycle, SWA F16 rings + global KV pages, rollback & reset
   hip_mg_state.c: full state save/load & SWA-window prefix marks */
#pragma once
#include <stdbool.h>
#include <stdint.h>

#include "dflash_core.h"
#include "attn_core.h"
#include "bufs.h"
#include "fq4.h"
#include "gl_rt_c.h"
#include "mat_dispatch.h"
#include "overflow.h"
#include "step_common.h"
#include "upload.h"
#include "w4a4.h"
#include "kv_pool_gpu.h"
#include "ledger.h"
#include "mg_forward.h"
#include "qtype.h"
#include "dflash_types.h"
#include "gpu_util.h"

#define MG_F sizeof(float)
#define MG_X16_ROWS_MAX 4096u
#define MG_PARTS 8
#define MG_GRAPH_MAX_TOK 256u
#define MG_GRAPH_CAP 64u
#define MG_GRAPH_WARM_CAP 32u
#define MG_GRAPH_WARM_DEC 2u
#define MG_GRAPH_WARM_VER 4u

/* Compact per-step control block synced once before CUDA Graph replay (~4.8 KB H2D). */
typedef struct MgStepCtrl
{
  int32_t tok[MG_GRAPH_MAX_TOK];
  int32_t pos0[MG_MAX_RUNS];
  uint32_t off[MG_MAX_RUNS];
  uint32_t len[MG_MAX_RUNS];
  uint32_t run_of[MG_GRAPH_MAX_TOK];
  const int32_t *pages[MG_MAX_RUNS];
  uint8_t *swa_k_slab[MG_MAX_RUNS];
  uint8_t *swa_v_slab[MG_MAX_RUNS];
  uint64_t swa_layer_bytes[MG_MAX_RUNS];
} MgStepCtrl;

typedef struct MgGraphShape
{
  uint32_t runs, n, len_bucket, swa_ch, glob_ch;
} MgGraphShape;

typedef struct MgGraphEntry
{
  uint32_t runs, n, len_bucket, swa_ch, glob_ch;
  void *exec; /* hipGraphExec_t */
} MgGraphEntry;

typedef struct MgGraphWarm
{
  MgGraphShape shape;
  uint32_t hits;
} MgGraphWarm;

struct MgForward
{
  GlLedger *ledger; /* borrowed (MgOptions') */
  const MgWeights *w;  /* borrowed (outlives MgForward) */
  uint32_t max_tokens, max_ctx, logit_rows;
  uint32_t swa_ring; /* SWA ring slots per sequence: window + max(max_tokens, MG_MAX_BACK) */
  MgKvType kv_type;  /* Global NoPE KV storage format (Q4_1 / Q8_0 / F16) */
  bool w4a8;         /* true when uniform Q4_K weights are repacked into FQ4 for W4A8 */
  bool all_ffn_fq4;  /* true when every layer's ffn_gate/up/down is repacked to FQ4 */
  bool int4;         /* true when layer weights are repacked into W4H32 for opt-in W4A4 */
  bool all_ffn_w4a4; /* true when every layer's ffn_gate/up/down is repacked to W4H32 */
  bool vision;
  uint64_t identity;


  void **dev;  /* raw GGUF tensors on GPU (index in w->model->tensors); NULL for repacked tensors */
  Fq4Mat *fq4; /* repacked FQ4 matrices (owned in f->bufs); w NULL if tensor stays in dev or w4a4 */
  void **w4a4; /* repacked W4H32 buffers (owned in f->bufs); NULL if tensor stays in dev or fq4 */
  bool *in_fq4;

  void *st;     /* primary HIP stream */
  bool st_busy; /* true while async drafter seed may be in flight on f->st */
  void *wait_ev;

  AttnCore *attn_swa;  /* SWA-2048 F16 ring GQA-16 attention (NULL if n_swa == 0) */
  AttnCore *attn_glob; /* Global NoPE paged GQA-16 attention (NULL if n_global == 0) */
  float *attn_scratch;
  uint64_t attn_scratch_bytes;

  /* Hybrid layer index maps: -1 when layer is of the other kind */
  int swa_of[MG_MAX_LAYERS];
  int glob_of[MG_MAX_LAYERS];

  /* Global paged KV pool (n_global layers only) */
  KvPool *kv_pool;
  uint64_t kv_bytes;
  bool kv_full;
  void *gkc[MG_MAX_LAYERS], *gvc[MG_MAX_LAYERS];

  uint64_t fixed_bytes;

  /* Persistent step buffers */
  float *h, *xn;
  Fq4Act act_d; /* [max_tokens, D] quantized activation for W4A8 attention & FFN inputs */
  W4a4Act w4_d; /* [max_tokens, D] quantized RHT32+i4 activation for W4A4 attention & FFN inputs */
  void *x16;
  uint32_t x16_rows;
  uint64_t x16_bytes;
  int32_t *overflow, *pin_flags; /* coherent mapped [2] */
  OverflowFlag ovf;
  int32_t *tok, *pin_tok; /* coherent mapped [max_tokens] */
  MgStepCtrl *pin_ctrl, *dev_ctrl; /* GPU Graph per-step control table (VRAM mirror on discrete GPU) */
  MgGraphEntry graphs[MG_GRAPH_CAP];
  MgGraphWarm graph_warm[MG_GRAPH_WARM_CAP];
  uint32_t n_graphs, n_graph_warm;
  bool graphs_off;
  float *logits, *pin_logits;
  int32_t *slot, *ids, *pin_ids;
  void *argmax;
  uint32_t rows;

  /* Phase-aliased device scratch arena */
  uint8_t *scratch;
  uint64_t scratch_bytes;
  float *y;                       /* offset 0: sublayer output before post-norm + residual */
  float *q, *gate, *k, *v, *att;  /* Phase A (attention) */
  Fq4Act act_q;                   /* Phase A: quantized att [n, q_dim] for FQ4 W_o */
  W4a4Act w4_q;                   /* Phase A: quantized att [n, q_dim] for W4A4 W_o */
  float *ga, *up, *act;           /* Phase B (FFN fallback when !all_ffn_fq4 && !all_ffn_w4a4) */
  Fq4Act act_ff;                  /* Phase B: quantized SwiGLU [n, FF] for FQ4 W_down */
  W4a4Act w4_ff;                  /* Phase B: quantized SwiGLU [n, FF] for W4A4 W_down */
  float *hk, *xf;                 /* Phase C (head) */

  mg_tap_fn tap;
  void *tap_arg;

  /* Optional DFlash-2 drafter */
  const Q4xDflash *df;
  void **df_dev;
  Fq4Mat *df_fq4; /* repacked uniform-Q4_K drafter weights (owned in f->bufs) */
  bool *df_in_joint;
  void *df_joints[2 * Q4X_DFLASH_MAX_LAYERS];
  bool df_all_mm;
  bool df_w4a8; /* every drafter matrix FQ4 (df_fq4), or none */
  float *taps;
  int tap_of[MG_MAX_LAYERS];
  uint32_t df_ring, df_window;
  uint64_t df_bytes;
  int32_t *df_overflow, *df_pin_overflow;
  OverflowFlag df_ovf;
  DfOvfTracker df_ovf_trk;
  uint64_t df_gen;
  uint64_t steps;
  DfBuf d;

  struct
  {
    int on;
    uint64_t dec_steps, read_steps, seed_calls, draft_calls;
    double dec_wall_s, read_wall_s, seed_wall_s, draft_wall_s;
    double part_s[MG_PARTS];
  } pf;

  GpuBufs bufs;
};

struct MgSeq
{
  GpuBufs bufs;
  MgForward *f;
  KvSeqPages kv;            /* global paged KV page table (n_global layers) */
  uint8_t *swa_k_slab;      /* contiguous [n_swa][swa_ring][kv_heads * head_dim] F16 K rings */
  uint8_t *swa_v_slab;      /* contiguous [n_swa][swa_ring][kv_heads * head_dim] F16 V rings */
  void *skc[MG_MAX_LAYERS]; /* per-SWA-layer K ring pointer (indexed by swa_of[l]) */
  void *svc[MG_MAX_LAYERS]; /* per-SWA-layer V ring pointer (indexed by swa_of[l]) */
  uint64_t swa_layer_bytes; /* aligned bytes per SWA layer ring */
  int32_t pos;
  uint32_t back, prompt_end;
  bool broken;

  /* Drafter tap window & rings (Step 5) */
  int32_t step_pos0;
  uint32_t step_n, step_t0;
  uint64_t step_id;
  float *dk[Q4X_DFLASH_MAX_LAYERS], *dv[Q4X_DFLASH_MAX_LAYERS];
  DfCursor df;
};

typedef struct MgRun
{
  MgSeq *s;
  uint32_t off, len;
} MgRun;

static inline const void *mg_dev(const MgForward *f, const GgufTensor *t)
{
  return f->dev[t - f->w->model->tensors];
}
static inline const float *mg_fv(const MgForward *f, const GgufTensor *t) { return (const float *)mg_dev(f, t); }
static inline const Fq4Mat *mg_fq4(const MgForward *f, const GgufTensor *t)
{
  const Fq4Mat *m = f->fq4 ? &f->fq4[t - f->w->model->tensors] : NULL;
  return m && m->w ? m : NULL;
}
static inline const void *mg_w4a4(const MgForward *f, const GgufTensor *t)
{
  return f->w4a4 ? f->w4a4[t - f->w->model->tensors] : NULL;
}
static inline const Fq4Mat *mg_df_fq4(const MgForward *f, const GgufTensor *t)
{
  const Fq4Mat *m = (f->df && f->df_fq4 && t) ? &f->df_fq4[t - f->df->model->tensors] : NULL;
  return m && m->w ? m : NULL;
}
static inline uint32_t mg_type(const MgForward *f, const GgufTensor *t) { (void)f; return t ? t->type : 0; }

static inline AttnRows mg_attn_rows(MgKvType t)
{
  return t == MG_KV_Q4_1 ? ATTN_ROWS_Q4_1 : t == MG_KV_Q8_0 ? ATTN_ROWS_Q8_0 : ATTN_ROWS_F16;
}

static inline uint64_t mg_kv_row_bytes(uint32_t kv_dim, MgKvType t)
{
  if (t == MG_KV_Q4_1)
    return (uint64_t)(kv_dim / QTYPE_Q4_1_VALUES) * QTYPE_Q4_1_BYTES;
  if (t == MG_KV_Q8_0)
    return (uint64_t)(kv_dim / QTYPE_Q8_0_VALUES) * QTYPE_Q8_0_BYTES;
  return (uint64_t)kv_dim * 2u;
}

static inline uint64_t mg_swa_row_bytes(const MgGeometry *g)
{
  return (uint64_t)g->n_kv_heads * (uint64_t)g->head_dim * 2u;
}

static inline bool mg_part(MgForward *f, int k, double *t)
{
  if (f->pf.on < 2)
    return true;
  const bool ok = gpu_stream_drain(f->st);
  const double now = gl_now_s();
  f->pf.part_s[k] += now - *t;
  *t = now;
  return ok;
}

/* hip_mg_bufs.c */
bool mg_alloc(GpuBufs *b, void *p, uint64_t bytes);

/* hip_mg_fq4.c: a Q4_K matrix asked into FQ4, and what its scan answered */
typedef struct MgFq4Want
{
  const GgufTensor *t;
  const void *src; /* its Q4_K blocks on the GPU; NULL: not asked */
  uint32_t rows, cols;
  bool with_next; /* shares a fused launch with the next one: one layout for both */
  bool uniform;
  uint32_t base; /* Fq4Mat's */
} MgFq4Want;

bool mg_fq4_scan(MgForward *f, MgFq4Want *want, uint32_t n, char *err);
bool mg_fq4_repack(MgForward *f, const MgFq4Want *w, Fq4Mat *dst, char *err);
bool mg_pinned(GpuBufs *b, void *p, uint64_t bytes);
bool mg_mapped(GpuBufs *b, void *host_p, void *dev_p, uint64_t bytes);
AttnCoreDesc mg_swa_desc(const MgForward *f);
AttnCoreDesc mg_glob_desc(const MgForward *f);
bool mg_kv_make(MgForward *f, uint32_t kv_tokens, uint64_t kv_bytes, char *err);
bool mg_bufs_make(MgForward *f, const Q4xDflashGeometry *df_gw, uint64_t df_scratch, char *err);

/* hip_mg_mat.c */
bool mg_mm_takes(const MgForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols);
bool mg_mat_fq4_or_fb(MgForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x,
                      const Fq4Act *act, const W4a4Act *w4, uint32_t n, float *y, bool *x16_ready);
bool mg_mat_pair_or_fb(MgForward *f, const GgufTensor *t0, uint32_t r0, float *y0, const GgufTensor *t1, uint32_t r1,
                       float *y1, uint32_t cols, const float *x, const Fq4Act *act, const W4a4Act *w4, uint32_t n,
                       bool *x16_ready);


/* hip_mg_layer.c */
bool mg_layer(MgForward *f, const MgRun *run, uint32_t runs, uint32_t n, int l, bool fuse_out, bool head_x16,
              const MgGraphShape *gs, bool *tap_done);

/* hip_mg_seq.c */
bool mg_drain_if_busy(MgForward *f);

/* hip_mg_draft_make.c */
bool mg_df_validate(MgForward *f, const Q4xDflash *df, uint32_t window, Q4xDflashGeometry *gw_out,
                    uint64_t *scratch_out, char *err);
bool mg_df_make(MgForward *f, const Q4xDflash *df, const Q4xDflashGeometry *gw, bool want_w4a8, char *err);
