/* SPDX-License-Identifier: MIT */
/* Muse-Glimmer-1.5 sequence full state save/load and SWA-window prefix-cache marks */
#include <string.h>

#include "mg_impl.h"
#include "err.h"
#include "state_seq.h"
#include "gpu_util.h"

#define MG_STATE_MAGIC 0x53474d4fu /* "OMGS" */
#define MG_MARK_MAGIC 0x4b474d4fu  /* "OMGK" */
#define MG_STATE_VER 1u

typedef struct MgStateHeader
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos;
  uint32_t pad;
} MgStateHeader;

/* Collect live SWA ring window [lo, pos) in 1 or 2 exact ring-aligned slices per SWA layer (constant <= 82 MiB!) */
static int swa_parts(const MgSeq *s, int32_t pos, StatePart *p, int cap)
{
  if (pos <= 0)
    return 0;
  const MgForward *f = s->f;
  const MgGeometry *g = &f->w->geo;
  if (!g->n_swa)
    return 0;
  const uint32_t R = f->swa_ring;
  const uint32_t lo = (uint32_t)pos > (uint32_t)g->window ? (uint32_t)pos - (uint32_t)g->window : 0u;
  const uint32_t cnt = (uint32_t)pos - lo;
  const uint32_t s0 = lo % R;
  const uint32_t n1 = cnt <= R - s0 ? cnt : R - s0;
  const uint32_t n2 = cnt - n1;
  const uint64_t row = mg_swa_row_bytes(g);
  const int per_layer = n2 ? 4 : 2;
  if (g->n_swa * per_layer > cap)
    return -1;
  int n = 0;
  for (int si = 0; si < g->n_swa; si++)
  {
    uint8_t *kc = (uint8_t *)s->skc[si], *vc = (uint8_t *)s->svc[si];
    p[n++] = state_part(kc + (uint64_t)s0 * row, (uint64_t)n1 * row);
    if (n2)
      p[n++] = state_part(kc, (uint64_t)n2 * row);
    p[n++] = state_part(vc + (uint64_t)s0 * row, (uint64_t)n1 * row);
    if (n2)
      p[n++] = state_part(vc, (uint64_t)n2 * row);
  }
  return n;
}

static bool mg_s_broken(const void *seq) { return ((const MgSeq *)seq)->broken; }
static void mg_s_mark_broken(void *seq) { ((MgSeq *)seq)->broken = true; }
static bool mg_s_drain(const void *seq) { return mg_drain_if_busy(((const MgSeq *)seq)->f); }
static void mg_s_reset(void *seq) { (void)mg_seq_reset((MgSeq *)seq, NULL); }
static KvSeqPages *mg_s_kv(void *seq) { return &((MgSeq *)seq)->kv; }

static int32_t mg_s_pos(const void *head, bool is_mark)
{
  (void)is_mark;
  return ((const MgStateHeader *)head)->pos;
}

static void mg_s_post_save(const void *seq, bool is_mark)
{
  (void)is_mark;
  ((MgForward *)((const MgSeq *)seq)->f)->st_busy = false;
}

static void mg_s_fill(const void *seq, void *head, bool is_mark)
{
  const MgSeq *s = seq;
  *(MgStateHeader *)head =
      (MgStateHeader){is_mark ? MG_MARK_MAGIC : MG_STATE_MAGIC, MG_STATE_VER, mg_identity(s->f), s->pos, 0};
}

static const char *mg_s_check(const void *seq, const void *head, bool is_mark)
{
  const MgSeq *s = seq;
  const MgStateHeader *h = head;
  const char *bad = state_head_check(h->magic, is_mark ? MG_MARK_MAGIC : MG_STATE_MAGIC, h->version, MG_STATE_VER,
                                     h->identity, mg_identity(s->f));
  if (!bad && h->pad != 0)
    bad = is_mark ? "mg: mark header pad is nonzero" : "mg: state header pad is nonzero";
  return bad ? bad : state_pos_check(h->pos, is_mark ? (uint32_t)s->pos : s->f->max_ctx);
}

static int mg_s_parts(const void *seq, const void *head, bool is_mark, bool for_load, StatePart *p, int cap)
{
  (void)for_load;
  const MgSeq *s = seq;
  const MgStateHeader *h = head;
  int n = swa_parts(s, h->pos, p, cap);
  if (n < 0 || is_mark)
    return n;
  const MgForward *f = s->f;
  const MgGeometry *g = &f->w->geo;
  if (h->pos > 0 && g->n_global > 0)
  {
    if (n + 2 * g->n_global > cap)
      return -1;
    const uint64_t row = mg_kv_row_bytes((uint32_t)(g->n_kv_heads * g->head_dim), f->kv_type);
    const uint64_t page_b = KV_PAGE_TOKENS * row;
    for (int gi = 0; gi < g->n_global; gi++)
    {
      p[n++] = state_part_paged(f->gkc[gi], (uint64_t)h->pos * row, s->kv.h_pages, page_b);
      p[n++] = state_part_paged(f->gvc[gi], (uint64_t)h->pos * row, s->kv.h_pages, page_b);
    }
  }
  return n;
}

static void mg_s_commit(void *seq, const void *head, bool is_mark)
{
  (void)is_mark;
  MgSeq *s = seq;
  const MgStateHeader *h = head;
  s->f->st_busy = false;
  s->pos = h->pos, s->back = 0, s->prompt_end = 0, s->broken = false, s->step_n = 0;
  if (s->f->df)
    df_cursor_reset(&s->df, s->pos, ++s->f->df_gen);
}

static StateSeqOps mg_s_ops(const MgSeq *s)
{
  MgForward *f = s ? s->f : NULL;
  return (StateSeqOps){.state_head_bytes = sizeof(MgStateHeader),
                       .mark_head_bytes = sizeof(MgStateHeader),
                       .stream = f ? f->st : NULL,
                       .ledger = f ? f->ledger : NULL,
                       .kv_pool = f ? f->kv_pool : NULL,
                       .kv_full = f ? &f->kv_full : NULL,
                       .is_broken = mg_s_broken,
                       .mark_broken = mg_s_mark_broken,
                       .drain = mg_s_drain,
                       .reset = mg_s_reset,
                       .post_save = mg_s_post_save,
                       .fill_head = mg_s_fill,
                       .check_head = mg_s_check,
                       .head_pos = mg_s_pos,
                       .parts = mg_s_parts,
                       .seq_kv = mg_s_kv,
                       .commit = mg_s_commit};
}

uint64_t mg_seq_state_bytes(const MgSeq *s)
{
  const StateSeqOps ops = mg_s_ops(s);
  return state_seq_bytes(&ops, s, false);
}

bool mg_seq_save_to(const MgSeq *s, StateSink sink, void *ctx, char err[GL_ERR_CAP])
{
  const StateSeqOps ops = mg_s_ops(s);
  return state_seq_save(&ops, s, sink, ctx, err);
}

bool mg_seq_load_from(MgSeq *s, uint64_t bytes, StateSource src, void *ctx, char err[GL_ERR_CAP])
{
  const StateSeqOps ops = mg_s_ops(s);
  return state_seq_load(&ops, s, bytes, src, ctx, err);
}

uint64_t mg_seq_mark_bytes(const MgSeq *s)
{
  const StateSeqOps ops = mg_s_ops(s);
  return state_seq_bytes(&ops, s, true);
}

bool mg_seq_mark_save(const MgSeq *s, void *out, uint64_t bytes, char err[GL_ERR_CAP])
{
  const StateSeqOps ops = mg_s_ops(s);
  return state_seq_mark_save(&ops, s, out, bytes, err);
}

bool mg_seq_mark_load(MgSeq *s, const void *in, uint64_t bytes, char err[GL_ERR_CAP])
{
  const StateSeqOps ops = mg_s_ops(s);
  return state_seq_mark_load(&ops, s, in, bytes, err);
}
