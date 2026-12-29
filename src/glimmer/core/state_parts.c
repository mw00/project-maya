/* SPDX-License-Identifier: MIT */
#include "gl_rt_c.h"
/* glimmer/gpu/state_parts.h: a state's parts moved between the device and a sink or source via pinned async DMA */
#include <stdlib.h>
#include <string.h>

#include "state_parts.h"
#include "ledger.h"
#include "gpu_util.h"

uint64_t state_parts_bytes(uint64_t head_bytes, const StatePart *p, int n)
{
  if (n < 0 || (n > 0 && !p) || head_bytes > UINT64_MAX - sizeof(uint64_t))
    return 0;
  uint64_t b = head_bytes + sizeof(uint64_t);
  for (int i = 0; i < n; i++)
  {
    if (p[i].bytes > UINT64_MAX - b)
      return 0;
    b += p[i].bytes;
  }
  return b;
}

static bool validate_parts(const StatePart *p, int n, uint64_t *total_out)
{
  if (n < 0 || (n > 0 && !p))
    return false;
  uint64_t total = 0;
  for (int i = 0; i < n; i++)
  {
    if (!p[i].bytes)
      continue;
    if (!p[i].dev)
      return false;
    if (p[i].pages)
    {
      if (!p[i].page_bytes)
        return false;
      for (uint64_t done = 0, pg = 0; done < p[i].bytes; pg++)
      {
        if (p[i].pages[pg] < 0)
          return false;
        const uint64_t take = p[i].bytes - done < p[i].page_bytes ? p[i].bytes - done : p[i].page_bytes;
        done += take;
      }
    }
    if (p[i].bytes > UINT64_MAX - total)
      return false;
    total += p[i].bytes;
  }
  if (total_out)
    *total_out = total;
  return true;
}

typedef struct DevSwitch
{
  int orig, cur;
  void *orig_stream;
} DevSwitch;

static void dev_switch_init(DevSwitch *ds, void *stream) { ds->orig = ds->cur = 0; ds->orig_stream = stream; }
static void *dev_switch_stream(const DevSwitch *ds) { return ds->orig_stream; }
static bool dev_switch_to(DevSwitch *ds, int device_id) { (void)ds; (void)device_id; return true; }
static void dev_switch_restore(DevSwitch *ds) { (void)ds; }

/* the STATE_CHUNK host bounce: pinned (portable across GPUs) on host RAM when room allows, else pageable - avoids a
   settle() stall and keeps ledger_why clean on benign tight-budget fallback */
static uint8_t *alloc_bounce(GlLedger *ledger, bool *pinned)
{
  void *buf = NULL;
  if ((!ledger || ledger_ram_left(ledger) >= STATE_CHUNK) &&
      ledger_host_malloc(ledger, &buf, STATE_CHUNK, GL_HOST_PORTABLE) && buf)
  {
    *pinned = true;
    return (uint8_t *)buf;
  }
  *pinned = false;
  return (uint8_t *)malloc(STATE_CHUNK);
}

static void free_bounce(GlLedger *ledger, uint8_t *buf, bool pinned)
{
  if (!buf)
    return;
  if (pinned)
    (void)ledger_host_free(ledger, buf);
  else
    free(buf);
}

/* Flush queued D2H bytes in bounce[0..filled) to hash and sink after a single stream drain */
static bool flush_save_chunk(uint8_t *bounce, uint64_t *filled, bool *drained_once, void *stream, StatePartsHash *hash,
                             StateSink sink, void *ctx)
{
  if (!*filled)
    return true;
  if (!gpu_stream_drain(stream))
    return false;
  *drained_once = true;
  state_parts_hash_update(hash, bounce, *filled);
  const bool ok = sink(ctx, bounce, *filled);
  *filled = 0;
  return ok;
}

/* Queue one contiguous device span [dev, dev + bytes) into pinned bounce, draining only on STATE_CHUNK boundaries */
static bool save_span(const uint8_t *dev, uint64_t bytes, uint8_t *bounce, uint64_t *filled, bool *drained_once,
                      void *stream, StatePartsHash *hash, StateSink sink, void *ctx)
{
  const GlStream st = (GlStream)stream;
  for (uint64_t done = 0; done < bytes;)
  {
    const uint64_t room = STATE_CHUNK - *filled;
    const uint64_t n = bytes - done < room ? bytes - done : room;
    if (!gl_rt_memcpy_async(bounce + *filled, dev + done, n, GL_MEMCPY_D2H, st))
      return false;
    *filled += n, done += n;
    if (*filled == STATE_CHUNK && !flush_save_chunk(bounce, filled, drained_once, stream, hash, sink, ctx))
      return false;
  }
  return true;
}

const char *state_parts_save(const void *head, uint64_t head_bytes, const StatePart *p, int n, StateSink sink,
                             void *ctx, void *stream, GlLedger *ledger)
{
  if (!validate_parts(p, n, NULL))
    return "a GPU copy or the sink failed (the state's save)";
  bool pinned = false;
  uint8_t *bounce = alloc_bounce(ledger, &pinned);
  if (!bounce)
    return "out of memory (the save)";
  DevSwitch ds;
  dev_switch_init(&ds, stream);
  StatePartsHash hash;
  state_parts_hash_init(&hash);
  state_parts_hash_update(&hash, head, head_bytes);
  bool ok = sink(ctx, head, head_bytes);
  uint64_t filled = 0;
  bool drained_once = false;
  for (int i = 0; ok && i < n; i++)
  {
    if (!p[i].bytes)
      continue;
    const int want = p[i].device_id >= 0 ? p[i].device_id : ds.orig;
    if (want != ds.cur)
    {
      if (filled > 0 && !flush_save_chunk(bounce, &filled, &drained_once, dev_switch_stream(&ds), &hash, sink, ctx))
      {
        ok = false;
        break;
      }
      if (!dev_switch_to(&ds, want))
      {
        ok = false;
        break;
      }
    }
    void *cur_st = dev_switch_stream(&ds);
    if (!p[i].pages)
    {
      ok = save_span((const uint8_t *)p[i].dev, p[i].bytes, bounce, &filled, &drained_once, cur_st, &hash, sink, ctx);
      continue;
    }
    for (uint64_t done = 0, pg = 0; ok && done < p[i].bytes; pg++)
    {
      const uint64_t take = p[i].bytes - done < p[i].page_bytes ? p[i].bytes - done : p[i].page_bytes;
      const uint8_t *dev = (const uint8_t *)p[i].dev + (uint64_t)p[i].pages[pg] * p[i].page_bytes;
      ok = save_span(dev, take, bounce, &filled, &drained_once, cur_st, &hash, sink, ctx);
      done += take;
    }
  }
  if (ok)
  {
    if (filled > 0)
      ok = flush_save_chunk(bounce, &filled, &drained_once, dev_switch_stream(&ds), &hash, sink, ctx);
    else if (!drained_once)
      ok = gpu_stream_drain(dev_switch_stream(&ds));
  }
  else
    (void)gpu_stream_drain(dev_switch_stream(&ds)); /* ensure no in-flight async D2H reads/writes bounce before free */
  dev_switch_restore(&ds);
  const uint64_t sum = state_parts_hash_final(&hash);
  ok = ok && sink(ctx, &sum, sizeof sum);
  free_bounce(ledger, bounce, pinned);
  return ok ? NULL : "a GPU copy or the sink failed (the state's save)";
}

/* Cursor over parts/pages for coalesced STATE_CHUNK H2D uploads in state_parts_load */
typedef struct PartCur
{
  int i;
  uint64_t done;
  uint64_t pg;
  uint64_t pg_off;
} PartCur;

static bool load_batch_to_dev(const StatePart *p, int n, PartCur *c, const uint8_t *bounce, uint64_t batch,
                              DevSwitch *ds)
{
  uint64_t off = 0;
  while (off < batch && c->i < n)
  {
    const StatePart *pt = &p[c->i];
    if (c->done >= pt->bytes)
    {
      c->i++, c->done = 0, c->pg = 0, c->pg_off = 0;
      continue;
    }
    if (!dev_switch_to(ds, pt->device_id))
      return false;
    const GlStream st = (GlStream)dev_switch_stream(ds);
    const uint64_t batch_rem = batch - off;
    const uint64_t part_rem = pt->bytes - c->done;
    if (!pt->pages)
    {
      const uint64_t take = batch_rem < part_rem ? batch_rem : part_rem;
      if (!gl_rt_memcpy_async((uint8_t *)pt->dev + c->done, bounce + off, take, GL_MEMCPY_H2D, st))
        return false;
      c->done += take, off += take;
    }
    else
    {
      const uint64_t pg_rem = pt->page_bytes - c->pg_off;
      uint64_t take = batch_rem < part_rem ? batch_rem : part_rem;
      if (pg_rem < take)
        take = pg_rem;
      uint8_t *dev = (uint8_t *)pt->dev + (uint64_t)pt->pages[c->pg] * pt->page_bytes + c->pg_off;
      if (!gl_rt_memcpy_async(dev, bounce + off, take, GL_MEMCPY_H2D, st))
        return false;
      c->done += take, c->pg_off += take, off += take;
      if (c->pg_off == pt->page_bytes)
        c->pg++, c->pg_off = 0;
    }
  }
  return off == batch;
}

const char *state_parts_load(const void *head, uint64_t head_bytes, const StatePart *p, int n, StateSource src,
                             void *ctx, void *stream, GlLedger *ledger)
{
  uint64_t total = 0;
  if (!validate_parts(p, n, &total))
    return "a GPU copy or the source failed (the state's load)";
  bool pinned = false;
  uint8_t *bounce = alloc_bounce(ledger, &pinned);
  if (!bounce)
    return "out of memory (the state's load)";
  DevSwitch ds;
  dev_switch_init(&ds, stream);
  StatePartsHash hash;
  state_parts_hash_init(&hash);
  state_parts_hash_update(&hash, head, head_bytes);
  PartCur cur = {0, 0, 0, 0};
  bool ok = true;
  uint64_t rem = total;
  while (ok && rem > 0)
  {
    const uint64_t batch = rem < STATE_CHUNK ? rem : STATE_CHUNK;
    if (!src(ctx, bounce, batch))
    {
      ok = false;
      break;
    }
    state_parts_hash_update(&hash, bounce, batch);
    ok = load_batch_to_dev(p, n, &cur, bounce, batch, &ds);
    /* Drain after each chunk so bounce can be safely reused (and any async error is caught) */
    if (!gpu_stream_drain(dev_switch_stream(&ds)))
      ok = false;
    rem -= batch;
  }
  if (ok && total == 0)
    ok = gpu_stream_drain(dev_switch_stream(&ds));
  dev_switch_restore(&ds);
  free_bounce(ledger, bounce, pinned);
  uint64_t sum = 0;
  if (!ok || !src(ctx, &sum, sizeof sum))
    return "a GPU copy or the source failed (the state's load)";
  return state_parts_hash_final(&hash) == sum ? NULL : "a damaged state (its checksum)";
}

const char *state_head_check(uint64_t magic, uint64_t want_magic, uint32_t version, uint32_t want_version,
                             uint64_t identity, uint64_t want_identity)
{
  if (magic != want_magic || version != want_version)
    return "a state of another format, or another version's";
  return identity == want_identity ? NULL : "a state of another model or build (its identity)";
}

const char *state_pos_check(int64_t pos, uint32_t max_ctx)
{
  return pos >= 0 && pos <= (int64_t)max_ctx ? NULL : "a state past this context";
}

const char *state_tokens_check(const int32_t *t, int64_t n, uint32_t vocab)
{
  if (n < 0 || (n && !t))
    return "a state whose last tokens are outside the vocabulary";
  for (int64_t i = 0; i < n; i++)
    if (t[i] < 0 || (uint32_t)t[i] >= vocab)
      return "a state whose last tokens are outside the vocabulary";
  return NULL;
}

static const char *move_host_stream(const StatePart *p, int n, uint8_t *host, bool to_host, void *stream,
                                    bool *wrote_device)
{
  if (wrote_device)
    *wrote_device = false;
  const char *fail = to_host ? "a GPU copy failed (the mark's save)" : "a GPU copy failed (the mark's load)";
  const GlMemcpyKind kind = to_host ? GL_MEMCPY_D2H : GL_MEMCPY_H2D;
  /* every part checked before the first copy: a load refused here wrote nothing (the caller's sequence untouched) */
  if (!validate_parts(p, n, NULL))
    return "a paged state part without page_bytes, or a page unmapped (nothing moved)";
  DevSwitch ds;
  dev_switch_init(&ds, stream);
  const char *why = NULL;
  for (int i = 0; !why && i < n; i++)
  {
    if (!p[i].bytes)
      continue;
    if (!dev_switch_to(&ds, p[i].device_id))
    {
      why = fail;
      break;
    }
    const GlStream st = (GlStream)dev_switch_stream(&ds);
    if (!p[i].pages)
    {
      if (!to_host && wrote_device)
        *wrote_device = true;
      const bool ok = to_host ? gl_rt_memcpy_async(host, p[i].dev, p[i].bytes, kind, st)
                              : gl_rt_memcpy_async(p[i].dev, host, p[i].bytes, kind, st);
      if (!ok)
      {
        why = fail;
        break;
      }
      host += p[i].bytes;
      continue;
    }
    for (uint64_t done = 0, pg = 0; done < p[i].bytes; pg++)
    {
      const int32_t phys = p[i].pages[pg];
      const uint64_t m = p[i].bytes - done < p[i].page_bytes ? p[i].bytes - done : p[i].page_bytes;
      uint8_t *dev = (uint8_t *)p[i].dev + (uint64_t)phys * p[i].page_bytes;
      if (!to_host && wrote_device)
        *wrote_device = true;
      const bool ok = to_host ? gl_rt_memcpy_async(host, dev, m, kind, st) : gl_rt_memcpy_async(dev, host, m, kind, st);
      if (!ok)
      {
        why = fail;
        break;
      }
      host += m, done += m;
    }
  }
  if (!gpu_stream_drain(dev_switch_stream(&ds)) && !why)
    why = fail;
  dev_switch_restore(&ds);
  return why;
}

const char *state_parts_to_host(const StatePart *p, int n, uint8_t *out)
{
  return move_host_stream(p, n, out, true, NULL, NULL);
}

const char *state_parts_from_host(const StatePart *p, int n, const uint8_t *in)
{
  return move_host_stream(p, n, (uint8_t *)in, false, NULL, NULL);
}

const char *state_parts_mark_save(const void *head, uint64_t head_bytes, const StatePart *p, int n, void *out,
                                  uint64_t bytes, void *stream)
{
  const uint64_t need = state_parts_bytes(head_bytes, p, n);
  if (!need || !out || bytes < need)
    return "the mark buffer is too small";
  uint8_t *b = out;
  if (head_bytes)
    memcpy(b, head, head_bytes);
  const char *why = move_host_stream(p, n, b + head_bytes, true, stream, NULL);
  if (why)
    return why;
  const uint64_t sum = state_parts_hash(b, need - sizeof sum);
  memcpy(b + need - sizeof sum, &sum, sizeof sum);
  return NULL;
}

const char *state_parts_mark_load_ex(const void *head, uint64_t head_bytes, const StatePart *p, int n, const void *in,
                                     uint64_t bytes, void *stream, bool *wrote_device)
{
  (void)head;
  if (wrote_device)
    *wrote_device = false;
  const uint64_t need = state_parts_bytes(head_bytes, p, n);
  if (!need || !in || bytes != need)
    return "a damaged mark (its size)";
  const uint8_t *b = in;
  uint64_t want = 0;
  memcpy(&want, b + need - sizeof want, sizeof want);
  if (state_parts_hash(b, need - sizeof want) != want)
    return "a damaged mark (its checksum)";
  return move_host_stream(p, n, (uint8_t *)(b + head_bytes), false, stream, wrote_device);
}

const char *state_parts_mark_load(const void *head, uint64_t head_bytes, const StatePart *p, int n, const void *in,
                                  uint64_t bytes, void *stream)
{
  return state_parts_mark_load_ex(head, head_bytes, p, n, in, bytes, stream, NULL);
}
