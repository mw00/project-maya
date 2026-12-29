/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_MEM_KV_POOL_HIP_H
#define GLIMMER_MEM_KV_POOL_HIP_H

/* GPU-side page-table helpers for KvPool (glimmer/mem/kv_pool.h): device page-table allocation via GlLedger and
   all-or-nothing batch reservation with incremental hipMemcpyAsync upload of newly allocated page IDs */

#include <stdbool.h>
#include <stdint.h>

#include "err.h"
#include "kv_pool.h"
#include "ledger.h"

#ifdef __cplusplus
extern "C" {
#endif

/* allocate host h_pages[cap_pages] and device d_pages[cap_pages] (counted in l; zero-initialized / -1 host) */
bool kv_seq_pages_alloc(KvSeqPages *s, GlLedger *l, uint32_t cap_pages);
/* return all held pages to p, free device d_pages from l and host h_pages */
void kv_seq_pages_free(KvPool *p, KvSeqPages *s, GlLedger *l);

/* all-or-nothing batch page reservation + incremental H2D sync of newly appended page IDs on stream.
   on failure (pool full or H2D error), every sequence is rolled back to its prior n_pages and left unbroken. */
bool kv_pool_reserve_gpu(KvPool *p, KvSeqPages *const *seqs, const uint64_t *target_tokens, uint32_t n, void *stream,
                         bool *kv_full, char err[GL_ERR_CAP]);
bool kv_pool_reserve_one_gpu(KvPool *p, KvSeqPages *s, uint64_t target_tokens, void *stream, bool *kv_full,
                             char err[GL_ERR_CAP]);

#ifdef __cplusplus
}
#endif

#endif
