/* SPDX-License-Identifier: MIT */
#include "gl_rt_c.h"
/* Muse-Glimmer-1.5 uniform Q4_K -> FQ4: which matrices take it, in which layout, and the repack */

#include "mg_impl.h"
#include "err.h"
#include "gpu_util.h"

static bool scan_one(MgForward *f, MgFq4Want *w, Fq4Scan *host, Fq4Scan *dev, char *err)
{
  w->uniform = false, w->base = 0u;
  if (!w->t || !w->src || w->t->type != QTYPE_Q4_K || !w->rows || !w->cols || (w->rows % FQ4_TILE_ROWS) ||
      (w->cols % FQ4_GROUP))
    return true;
  *host = FQ4_SCAN_INIT;
  if (!fq4_scan_q4k(w->src, w->rows, w->cols, dev, f->st) || !gpu_stream_drain(f->st))
    return gl_fail(err, "mg: FQ4 scan failed on %s", w->t->name);
  w->uniform = host->uniform != 0;
  w->base = fq4_pack_base(host, w->cols);
  return true;
}

bool mg_fq4_scan(MgForward *f, MgFq4Want *want, uint32_t n, char *err)
{
  Fq4Scan *host = NULL, *dev = NULL;
  if (!ledger_host_malloc(f->ledger, (void **)&host, sizeof *host, GL_HOST_MAPPED_COHERENT) ||
      !gl_rt_host_dev_ptr((void **)&dev, host))
  {
    if (host)
      ledger_host_free(f->ledger, host);
    return gpu_fail_alloc(f->ledger, err, "mapped host memory refused (FQ4 scan)");
  }
  bool ok = true;
  for (uint32_t i = 0; ok && i < n; i++)
    ok = scan_one(f, &want[i], host, dev, err);
  ledger_host_free(f->ledger, host);
  for (uint32_t i = 0; ok && i + 1u < n; i++)
    if (want[i].with_next && (!want[i].base || !want[i + 1u].base))
      want[i].base = want[i + 1u].base = 0u;
  return ok;
}

bool mg_fq4_repack(MgForward *f, const MgFq4Want *w, Fq4Mat *dst, char *err)
{
  dst->base = w->base;
  if (!mg_alloc(&f->bufs, &dst->w, fq4_mat_bytes(w->base, w->rows, w->cols)))
    return gpu_fail_alloc(f->ledger, err, "GPU memory refused (FQ4 repack)");
  if (!fq4_repack_q4k(w->src, w->rows, w->cols, dst, f->st) || !gpu_stream_drain(f->st))
    return gl_fail(err, "mg: FQ4 repack failed on %s", w->t->name);
  return true;
}
