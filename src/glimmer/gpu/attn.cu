/* SPDX-License-Identifier: MIT */
/* Muse Glimmer & DFlash-2 GPU attention dispatcher (SWA-2048 F16 ring, Global Q4_1/Q8_0/F16 paged, DFlash2 ring). */
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>

#include "attn_dec16.h"
#include "attn_draft.h"
#include "attn_draft_g16.h"
#include "attn_mg16.h"
#include "paged.h"

struct AttnCore
{
  AttnCoreDesc d;
  float *part;
  uint64_t scratch_bytes;
};

namespace
{

bool refuse(char *err, const char *what) { return gl_fail(err, "glimmer attn: %s", what); }
inline bool pow2(uint32_t x) { return paged::is_pow2(x); }

bool is_df16(const AttnCoreDesc &d)
{
  const uint32_t g = d.kv_heads && !(d.heads % d.kv_heads) ? d.heads / d.kv_heads : 0u;
  return d.block == ATTN_BLOCK_DRAFT && d.dk == Q4X_DF_HEAD && d.dv == Q4X_DF_HEAD && d.v_rows == d.k_rows &&
         d.slots >= attn_df16::kStep && !d.page_size &&
         ((g == (uint32_t)ATTN_DRAFT_G16 && (d.k_rows == ATTN_ROWS_F32 || d.k_rows == ATTN_ROWS_F16)) ||
          (d.k_rows == ATTN_ROWS_F16 && d.window >= d.max_tokens &&
           (g == 8u || ((d.causal || d.df16) && g >= 1u && g <= (uint32_t)ATTN_DRAFT_G16))));
}

bool is_mg16(const AttnCoreDesc &d)
{
  return d.block == ATTN_BLOCK_HEADS && d.dk == Q4X_QK_HEAD_NARROW && d.dv == Q4X_QK_HEAD_NARROW && d.kv_heads &&
         !(d.heads % d.kv_heads) && d.heads / d.kv_heads == (uint32_t)attn_mg16::kTile && d.v_rows == d.k_rows &&
         (d.k_rows == ATTN_ROWS_F16 || d.k_rows == ATTN_ROWS_Q4_1) && d.gate != ATTN_GATE_NONE &&
         d.term == ATTN_TERM_NONE && d.sink == ATTN_SINK_NONE && !d.apart && !d.ratio;
}

bool is_dec16_desc(const AttnCoreDesc &d)
{
  return d.block == ATTN_BLOCK_HEADS && d.dk == Q4X_QK_HEAD_NARROW && d.dv == Q4X_QK_HEAD_NARROW && d.kv_heads &&
         !(d.heads % d.kv_heads) && d.heads / d.kv_heads == (uint32_t)attn_dec16::kTile &&
         d.k_rows == ATTN_ROWS_Q8_0 && d.v_rows == ATTN_ROWS_Q8_0 && d.gate != ATTN_GATE_NONE &&
         d.term == ATTN_TERM_NONE && d.sink == ATTN_SINK_NONE && !d.apart && !d.slots &&
         (!d.window || d.window >= d.max_keys);
}

const char *draft_bad(const AttnCoreDesc &d)
{
  const bool df16 = is_df16(d);
  const uint32_t G = d.kv_heads && !(d.heads % d.kv_heads) ? d.heads / d.kv_heads : 0;
  return d.dk != d.dv || d.dk != Q4X_DF_HEAD ? "dk / dv: drafter heads must be 128"
         : !G                                ? "kv_heads: must divide heads"
         : (d.k_rows != ATTN_ROWS_F16 && d.k_rows != ATTN_ROWS_F32) || d.v_rows != d.k_rows
             ? "k_rows / v_rows: drafter ring must be F16 or F32"
         : !d.max_tokens ? "max_tokens: 0"
         : d.page_size   ? "page_size: drafter ring is unpaged"
         : !d.slots      ? "slots: ring rows required"
         : !d.window || d.window < d.max_tokens ? "window: must be >= max_tokens"
         : !df16 && d.k_rows == ATTN_ROWS_F16   ? "df16: F16 draft ring requires slots>=16, G<=16"
         : !df16 && ((uint64_t)d.slots + d.max_tokens) * sizeof(float) + attn_df::kPlainStaticLds >
                        attn_df::kPlainMaxLds
             ? "slots: past DFlash LDS bound"
         : d.term != ATTN_TERM_NONE || d.sink != ATTN_SINK_NONE || d.gate != ATTN_GATE_NONE
             ? "term/sink/gate: unsupported on drafter"
             : nullptr;
}

const char *mg16_bad(const AttnCoreDesc &d)
{
  return d.slots && (!d.window || (uint64_t)d.slots < (uint64_t)d.window + d.max_tokens - 1u)
             ? "slots: ring must cover window + max_tokens - 1"
         : d.page_size && (!pow2(d.page_size) || d.page_size < attn_mg16::kSmallChunk)
             ? "page_size: power of two >= 128"
         : d.page_size && d.slots          ? "page_size: incompatible with ring slots"
         : d.unit != attn_mg16::kSmallChunk ? "unit: must be 128"
         : d.max_keys > OPS_ATTN_MAX_KEYS  ? "max_keys: past OPS_ATTN_MAX_KEYS"
                                           : nullptr;
}

const char *dec16_bad(const AttnCoreDesc &d)
{
  return d.page_size && (!pow2(d.page_size) || d.page_size < attn_dec16::kSmallChunk)
             ? "page_size: power of two >= 128"
         : d.unit != attn_dec16::kSmallChunk ? "unit: must be 128"
         : d.max_keys > OPS_ATTN_MAX_KEYS    ? "max_keys: past OPS_ATTN_MAX_KEYS"
                                             : nullptr;
}

bool step_valid(const AttnCore &c, const AttnStep &s)
{
  const AttnCoreDesc &d = c.d;
  const AttnKeys &k = s.keys;
  if (!s.q || !k.k || !k.v || (!s.out && !s.x16))
    return false;
  if (d.block == ATTN_BLOCK_DRAFT)
    return k.own_k && k.own_v && s.n_tok && s.n_tok <= d.max_tokens && k.key0 <= s.pos0 && !k.lists && !k.sel &&
           (!s.x16 || (is_df16(d) && s.overflow)) && s.pos0 <= (uint32_t)INT32_MAX && !k.block_table;
  return s.n_tok && s.n_tok <= d.max_tokens && !k.key0 && k.n_keys <= d.max_keys && s.gate &&
         (k.block_table != nullptr) == (d.page_size != 0) && !k.lists && !k.sel &&
         (uint64_t)s.pos0 + s.n_tok <= UINT32_MAX && (d.slots || (uint64_t)s.pos0 + s.n_tok <= k.n_keys) &&
         (!s.x16 || s.overflow);
}

} // namespace

extern "C" uint64_t attn_core_scratch(const AttnCoreDesc *d)
{
  if (!d)
    return 0;
  if (d->block == ATTN_BLOCK_DRAFT)
    return is_df16(*d) ? attn_df16::scratch_bytes(d->max_tokens, d->heads, d->max_keys) : 0;
  if (is_mg16(*d))
    return attn_mg16::scratch_bytes(d->max_tokens, d->heads, d->max_keys, d->window);
  if (is_dec16_desc(*d))
    return attn_dec16::scratch_bytes(d->max_tokens, d->heads, d->max_keys);
  return 0;
}

extern "C" AttnCore *attn_core_create(const AttnCoreDesc *d, void *scratch, uint64_t scratch_bytes,
                                      char err[GL_ERR_CAP])
{
  if (!d)
    return refuse(err, "no desc"), nullptr;
  if (!std::isfinite(d->scaling) || !(d->scaling > 0.0f))
    return refuse(err, "scaling: must be finite and > 0"), nullptr;

  const char *bad = nullptr;
  if (d->block == ATTN_BLOCK_DRAFT)
    bad = draft_bad(*d);
  else if (is_mg16(*d))
    bad = mg16_bad(*d);
  else if (is_dec16_desc(*d))
    bad = dec16_bad(*d);
  else
    bad = "unsupported attention descriptor";

  if (!bad && !d->max_tokens)
    bad = "max_tokens: 0";
  if (!bad && d->block != ATTN_BLOCK_DRAFT && !d->max_keys)
    bad = "max_keys: 0";
  const uint64_t need = bad ? 0 : attn_core_scratch(d);
  if (!bad && need && (!scratch || scratch_bytes < need))
    bad = "scratch buffer too small";
  if (bad)
    return refuse(err, bad), nullptr;

  AttnCore *c = (AttnCore *)std::calloc(1, sizeof *c);
  if (!c)
    return refuse(err, "out of memory"), nullptr;
  c->d = *d;
  c->part = (float *)scratch;
  c->scratch_bytes = scratch_bytes;
  return c;
}

extern "C" void attn_core_destroy(AttnCore *c) { std::free(c); }

extern "C" bool attn_core_run(const AttnCore *c, const AttnStep *s, void *stream)
{
  if (!c || !s || !step_valid(*c, *s))
    return false;
  const AttnCoreDesc &d = c->d;
  cudaStream_t st = (cudaStream_t)stream;
  if (d.block == ATTN_BLOCK_DRAFT)
  {
    if (is_df16(d))
      return attn_df16::run_many(d, s, 1, c->part, c->scratch_bytes, st);
    return attn_df::run(s->q, s->n_tok, (int32_t)s->pos0, s->keys.own_k, s->keys.own_v, (const float *)s->keys.k,
                        (const float *)s->keys.v, d.slots, (int32_t)s->keys.key0, d.heads, d.kv_heads, d.window,
                        d.scaling, s->out, st, d.causal);
  }
  if (is_mg16(d))
    return attn_mg16::run_many(d, s, 1, c->part, c->scratch_bytes, st);
  if (is_dec16_desc(d))
    return attn_dec16::run_many(d, s, 1, c->part, c->scratch_bytes, st);
  return false;
}

extern "C" bool attn_core_run_many(const AttnCore *c, const AttnStep *steps, uint32_t n_steps, void *stream)
{
  if (!c || !steps || !n_steps)
    return false;
  if (n_steps == 1)
    return attn_core_run(c, &steps[0], stream);
  for (uint32_t i = 0; i < n_steps; i++)
    if (!step_valid(*c, steps[i]))
      return false;
  const AttnCoreDesc &d = c->d;
  cudaStream_t st = (cudaStream_t)stream;
  if (d.block == ATTN_BLOCK_DRAFT)
  {
    if (is_df16(d))
      return attn_df16::run_many(d, steps, n_steps, c->part, c->scratch_bytes, st);
    return attn_df::run_many(d, steps, n_steps, st);
  }
  if (is_mg16(d))
    return attn_mg16::run_many(d, steps, n_steps, c->part, c->scratch_bytes, st);
  if (is_dec16_desc(d))
    return attn_dec16::run_many(d, steps, n_steps, c->part, c->scratch_bytes, st);
  return false;
}

extern "C" bool attn_core_run_mg16_ctrl(const AttnCore *c, const AttnMg16Ctrl *ctrl, void *stream)
{
  if (!c || !ctrl || !is_mg16(c->d))
    return false;
  return attn_mg16::run_ctrl(c->d, *ctrl, c->part, c->scratch_bytes, (cudaStream_t)stream);
}
