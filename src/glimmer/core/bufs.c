/* SPDX-License-Identifier: MIT */
#include "bufs.h"
#include "gl_rt_c.h"
#include "ledger.h"

#include <stdlib.h>
#include <string.h>

static bool room(GpuBufs *b)
{
  if (b->n < b->cap)
    return true;
  const uint32_t cap = b->cap ? 2u * b->cap : 64u;
  GpuBuf *s = realloc(b->slot, cap * sizeof *s);
  if (!s)
    return false;
  b->slot = s, b->cap = cap;
  return true;
}

static bool one(GpuBufs *b, GlLedger *l, void *p, uint64_t bytes, bool host, unsigned flags)
{
  b->ledger = l;
  if (bytes > SIZE_MAX - GPU_BUFS_PAD || !room(b))
    return *(void **)p = NULL, false;
  const size_t n = (size_t)bytes + GPU_BUFS_PAD;
  if (!(host ? ledger_host_malloc(l, (void **)p, n, flags) : ledger_malloc(l, (void **)p, n)))
    return *(void **)p = NULL, false;
  if (host)
    memset(*(void **)p, 0, n);
  else if (!gl_rt_memset(*(void **)p, 0, n))
    return ledger_free(l, *(void **)p), *(void **)p = NULL, false;
  b->slot[b->n++] = (GpuBuf){(void **)p, host};
  b->bytes += n;
  return true;
}

bool gpu_bufs_alloc(GpuBufs *b, GlLedger *l, const GpuWant *want, size_t n)
{
  for (size_t i = 0; i < n; i++)
    if (!one(b, l, want[i].p, want[i].bytes, false, 0u))
      return false;
  return true;
}

bool gpu_bufs_one(GpuBufs *b, GlLedger *l, void *p, uint64_t bytes) { return one(b, l, p, bytes, false, 0u); }
bool gpu_bufs_host(GpuBufs *b, GlLedger *l, void *p, uint64_t bytes) { return one(b, l, p, bytes, true, 0u); }

bool gpu_bufs_host_portable(GpuBufs *b, GlLedger *l, void *p, uint64_t bytes)
{
  return one(b, l, p, bytes, true, GL_HOST_PORTABLE);
}

bool gpu_bufs_mapped(GpuBufs *b, GlLedger *l, void *p, uint64_t bytes)
{
  return one(b, l, p, bytes, true, GL_HOST_MAPPED_COHERENT);
}

bool gpu_bufs_mapped_ptr(GpuBufs *b, GlLedger *l, void *host_p, void *dev_p, uint64_t bytes)
{
  *(void **)dev_p = NULL;
  if (!gpu_bufs_mapped(b, l, host_p, bytes))
    return false;
  if (!gl_rt_host_dev_ptr((void **)dev_p, *(void **)host_p))
    return *(void **)dev_p = NULL, false;
  return true;
}

bool gpu_bufs_adopt(GpuBufs *b, GlLedger *l, void *p, uint64_t bytes)
{
  b->ledger = l;
  if (!room(b))
    return false;
  b->slot[b->n++] = (GpuBuf){(void **)p, false};
  b->bytes += bytes;
  return true;
}

void gpu_bufs_free(GpuBufs *b)
{
  for (uint32_t i = b->n; i-- > 0;)
  {
    void **p = b->slot[i].p;
    if (*p)
    {
      if (b->slot[i].host)
        ledger_host_free(b->ledger, *p);
      else
        ledger_free(b->ledger, *p);
    }
    *p = NULL;
  }
  free(b->slot);
  b->slot = NULL, b->n = b->cap = 0, b->bytes = 0;
}

bool gpu_fail_alloc(const GlLedger *l, char err[GL_ERR_CAP], const char *fallback)
{
  const char *why = ledger_why(l);
  return gl_fail(err, "%s", why && why[0] ? why : (fallback ? fallback : "GPU memory refused"));
}
