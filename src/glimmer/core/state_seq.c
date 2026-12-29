/* SPDX-License-Identifier: MIT */
/* glimmer/gpu/state_seq.h: shared sequence state & lightweight mark orchestrator */
#include <stddef.h>
#include <string.h>

#include "state_seq.h"
#include "kv_pool_gpu.h"

uint64_t state_seq_bytes(const StateSeqOps *ops, const void *seq, bool is_mark)
{
  if (!ops || !seq || !ops->fill_head || !ops->parts)
    return 0;
  const size_t hb = is_mark ? ops->mark_head_bytes : ops->state_head_bytes;
  if (!hb || hb > STATE_SEQ_MAX_HEAD)
    return 0;
  _Alignas(max_align_t) uint8_t head[STATE_SEQ_MAX_HEAD];
  memset(head, 0, hb);
  ops->fill_head(seq, head, is_mark);
  StatePart p[STATE_SEQ_MAX_PARTS];
  const int n = ops->parts(seq, head, is_mark, false, p, STATE_SEQ_MAX_PARTS);
  if (n < 0 || n > STATE_SEQ_MAX_PARTS)
    return 0;
  return state_parts_bytes(hb, p, n);
}

bool state_seq_save(const StateSeqOps *ops, const void *seq, StateSink sink, void *ctx, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!ops || !seq || !sink)
    return gl_fail(err, "no sequence or sink");
  if (!ops->state_head_bytes || ops->state_head_bytes > STATE_SEQ_MAX_HEAD)
    return gl_fail(err, "invalid state header size");
  if (ops->pre_save && !ops->pre_save(seq, false, err))
    return false;
  if (ops->is_broken && ops->is_broken(seq))
    return gl_fail(err, "a sequence after a failed step (its state part written): load it, or make another");
  if (ops->drain && !ops->drain(seq))
    return gl_fail(err, "a GPU call failed (before the state's save)");
  _Alignas(max_align_t) uint8_t head[STATE_SEQ_MAX_HEAD];
  memset(head, 0, ops->state_head_bytes);
  ops->fill_head(seq, head, false);
  StatePart p[STATE_SEQ_MAX_PARTS];
  const int n = ops->parts(seq, head, false, false, p, STATE_SEQ_MAX_PARTS);
  if (n < 0 || n > STATE_SEQ_MAX_PARTS)
    return gl_fail(err, "state parts exceeded capacity");
  const char *why = state_parts_save(head, ops->state_head_bytes, p, n, sink, ctx, ops->stream, ops->ledger);
  if (!why && ops->post_save)
    ops->post_save(seq, false);
  return !why || gl_fail(err, "%s", why);
}

static bool fail_reset(const StateSeqOps *ops, void *seq, char err[GL_ERR_CAP], const char *why)
{
  if (ops->reset)
    ops->reset(seq);
  return gl_fail(err, "%s", why);
}

bool state_seq_load(const StateSeqOps *ops, void *seq, uint64_t bytes, StateSource src, void *ctx, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (ops && ops->kv_full)
    *ops->kv_full = false;
  if (!ops || !seq)
    return gl_fail(err, "no sequence");
  if (!src)
    return fail_reset(ops, seq, err, "no source");
  if (!ops->state_head_bytes || ops->state_head_bytes > STATE_SEQ_MAX_HEAD)
    return gl_fail(err, "invalid state header size");
  if (ops->pre_load && !ops->pre_load(seq, false, err))
    return false;
  _Alignas(max_align_t) uint8_t head[STATE_SEQ_MAX_HEAD];
  if (bytes < ops->state_head_bytes + sizeof(uint64_t) || !src(ctx, head, ops->state_head_bytes))
    return fail_reset(ops, seq, err, "a state shorter than its header, or its source failed");
  const char *bad = ops->check_head(seq, head, false);
  if (bad)
    return fail_reset(ops, seq, err, bad);
  StatePart p[STATE_SEQ_MAX_PARTS];
  const int n = ops->parts(seq, head, false, true, p, STATE_SEQ_MAX_PARTS);
  if (n < 0 || n > STATE_SEQ_MAX_PARTS || bytes != state_parts_bytes(ops->state_head_bytes, p, n))
    return fail_reset(ops, seq, err, "a state whose size does not agree with its position");
  if (ops->drain && !ops->drain(seq))
  {
    if (ops->mark_broken)
      ops->mark_broken(seq);
    else if (ops->reset)
      ops->reset(seq);
    return gl_fail(err, "a GPU call failed (before the state's load)");
  }
  if (ops->before_kv)
    ops->before_kv(seq);
  if (ops->kv_pool && ops->seq_kv && ops->head_pos)
  {
    KvSeqPages *kv = ops->seq_kv(seq);
    const int32_t pos = ops->head_pos(head, false);
    kv_pool_trim(ops->kv_pool, kv, (uint64_t)pos);
    if (!kv_pool_reserve_one_gpu(ops->kv_pool, kv, (uint64_t)pos, ops->stream, ops->kv_full, err))
    {
      if (ops->reset)
        ops->reset(seq);
      return false;
    }
  }
  /* re-gather paged parts now that kv->h_pages reflects newly reserved pages */
  const int m = ops->parts(seq, head, false, true, p, STATE_SEQ_MAX_PARTS);
  if (m < 0 || m > STATE_SEQ_MAX_PARTS)
    return fail_reset(ops, seq, err, "state parts exceeded capacity");
  const char *why = state_parts_load(head, ops->state_head_bytes, p, m, src, ctx, ops->stream, ops->ledger);
  if (why)
    return fail_reset(ops, seq, err, why);
  if (ops->commit)
    ops->commit(seq, head, false);
  return true;
}

bool state_seq_mark_save(const StateSeqOps *ops, const void *seq, void *out, uint64_t bytes, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!ops || !seq || !out)
    return gl_fail(err, "no sequence, or no mark buffer");
  if (!ops->mark_head_bytes || ops->mark_head_bytes > STATE_SEQ_MAX_HEAD)
    return gl_fail(err, "invalid mark header size");
  if (ops->pre_save && !ops->pre_save(seq, true, err))
    return false;
  if (ops->is_broken && ops->is_broken(seq))
    return gl_fail(err, "a sequence after a failed step (its state part written): no mark of it");
  _Alignas(max_align_t) uint8_t head[STATE_SEQ_MAX_HEAD];
  memset(head, 0, ops->mark_head_bytes);
  ops->fill_head(seq, head, true);
  StatePart p[STATE_SEQ_MAX_PARTS];
  const int n = ops->parts(seq, head, true, false, p, STATE_SEQ_MAX_PARTS);
  if (n < 0 || n > STATE_SEQ_MAX_PARTS || bytes != state_parts_bytes(ops->mark_head_bytes, p, n))
    return gl_fail(err, "a mark's room not its size");
  if (ops->drain && !ops->drain(seq))
    return gl_fail(err, "a GPU call failed (before the mark's save)");
  const char *why = state_parts_mark_save(head, ops->mark_head_bytes, p, n, out, bytes, ops->stream);
  if (!why && ops->post_save)
    ops->post_save(seq, true);
  return !why || gl_fail(err, "%s", why);
}

bool state_seq_mark_load(const StateSeqOps *ops, void *seq, const void *in, uint64_t bytes, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!ops || !seq || !in)
    return gl_fail(err, "no sequence, or no mark buffer");
  if (!ops->mark_head_bytes || ops->mark_head_bytes > STATE_SEQ_MAX_HEAD)
    return gl_fail(err, "invalid mark header size");
  if (bytes < ops->mark_head_bytes + sizeof(uint64_t))
    return gl_fail(err, "a mark shorter than its header");
  if (ops->pre_load && !ops->pre_load(seq, true, err))
    return false;
  if (ops->is_broken && ops->is_broken(seq))
    return gl_fail(err, "a sequence after a failed step: its rows below the mark not known (load a state)");
  _Alignas(max_align_t) uint8_t head[STATE_SEQ_MAX_HEAD];
  memcpy(head, in, ops->mark_head_bytes);
  const char *bad = ops->check_head(seq, head, true);
  if (bad)
    return gl_fail(err, "%s", bad);
  StatePart p[STATE_SEQ_MAX_PARTS];
  const int n = ops->parts(seq, head, true, true, p, STATE_SEQ_MAX_PARTS);
  if (n < 0 || n > STATE_SEQ_MAX_PARTS || bytes != state_parts_bytes(ops->mark_head_bytes, p, n))
    return gl_fail(err, "a damaged mark (its size)");
  if (ops->drain && !ops->drain(seq))
  {
    if (ops->mark_broken)
      ops->mark_broken(seq);
    return gl_fail(err, "a GPU call failed (before the mark's load)");
  }
  bool wrote = false;
  const char *why = state_parts_mark_load_ex(head, ops->mark_head_bytes, p, n, in, bytes, ops->stream, &wrote);
  if (why)
  {
    if (wrote)
    {
      if (ops->on_partial_mark)
        ops->on_partial_mark(seq);
      else if (ops->reset)
        ops->reset(seq);
    }
    return gl_fail(err, "%s", why);
  }
  if (ops->kv_pool && ops->seq_kv && ops->head_pos)
    kv_pool_trim(ops->kv_pool, ops->seq_kv(seq), (uint64_t)ops->head_pos(head, true));
  if (ops->commit)
    ops->commit(seq, head, true);
  return true;
}
