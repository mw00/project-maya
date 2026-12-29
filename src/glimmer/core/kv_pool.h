/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_MEM_KV_POOL_H
#define GLIMMER_MEM_KV_POOL_H

/* shared physical KV page-ID pool (docs/unified-kv.md): pure host C, zero GPU dependency.
   a family Forward owns one KvPool (capacity total_pages, each covering page_tokens logical tokens) and its physical
   GPU slabs [total_pages][page_rows][row_bytes]; each sequence owns one KvSeqPages mapping logical page p = pos / B
   to physical page ID phys in [0, total_pages). every O(max_ctx) array of the sequence shares the same phys ID. */

#include <stdbool.h>
#include <stdint.h>

#include "err.h"

#ifdef __cplusplus
extern "C" {
#endif

#define KV_PAGE_TOKENS 512u
#define KV_PAGE_SHIFT 9u

typedef struct KvPool KvPool;

typedef struct KvSeqPages
{
  int32_t *h_pages;   /* host mirror [cap_pages], unused slots = -1 */
  int32_t *d_pages;   /* device mirror [cap_pages] (managed by kv_pool_hip.h; NULL in host-only tests) */
  uint32_t cap_pages; /* ceil(max_ctx / page_tokens) */
  uint32_t n_pages;   /* pages currently owned in [0, cap_pages] */
  bool h_pinned;      /* true when h_pages is pinned via ledger_host_malloc (kv_pool_hip.h) */
} KvSeqPages;

/* logical pages required to cover `tokens` positions (0 for tokens == 0) */
static inline uint32_t kv_pages_for(uint64_t tokens, uint32_t page_tokens)
{
  if (!tokens || !page_tokens)
    return 0;
  const uint64_t q = (tokens - 1) / page_tokens + 1;
  return q > UINT32_MAX ? UINT32_MAX : (uint32_t)q;
}

/* convert an optional kv_bytes cap to kv_tokens (0 leaves *out unchanged); refuses caps smaller than one page */
static inline bool kv_tokens_from_bytes(uint64_t kv_bytes, uint64_t page_bytes, uint32_t *out, char err[GL_ERR_CAP])
{
  if (!kv_bytes)
    return true;
  if (!page_bytes || kv_bytes < page_bytes)
    return gl_fail(err, "kv_bytes (%.2f MiB) smaller than one KV page (%.2f MiB)",
                      (double)kv_bytes / (1024.0 * 1024.0), (double)page_bytes / (1024.0 * 1024.0));
  const uint64_t pages = kv_bytes / page_bytes;
  const uint64_t max_pages = (uint64_t)UINT32_MAX / KV_PAGE_TOKENS;
  *out = (uint32_t)((pages < max_pages ? pages : max_pages) * KV_PAGE_TOKENS);
  return true;
}

/* the pool's tokens when none are given: a whole context for every lane, so lanes that fill theirs never take each
   other's pages; less where that is past half of spare_bytes (what the weights leave: the steps' buffers need the
   rest), never less than one context */
static inline uint32_t kv_tokens_auto(uint32_t ctx, uint32_t lanes, uint64_t page_bytes, uint64_t spare_bytes)
{
  const uint64_t one = kv_pages_for(ctx, KV_PAGE_TOKENS), all = one * (lanes ? lanes : 1u);
  const uint64_t max_pages = (uint64_t)UINT32_MAX / KV_PAGE_TOKENS;
  const uint64_t fit = page_bytes ? spare_bytes / 2u / page_bytes : 0u;
  uint64_t pages = all < fit ? all : fit;
  pages = pages > one ? pages : one;
  return (uint32_t)((pages < max_pages ? pages : max_pages) * KV_PAGE_TOKENS);
}

/* a pool's size as a person writes it (maya-glimmer's and maya-glimmer's --kv-tokens): "auto" (*out 0) or N, Nk (x 1,024),
   Nm (x 1,048,576) tokens from one page (KV_PAGE_TOKENS) to UINT32_MAX; false (*out untouched) when it is not one */
bool kv_tokens_parse(const char *s, uint32_t *out);

/* page_tokens must be a power of two >= 1; total_pages in [1, INT32_MAX] */
KvPool *kv_pool_create(uint32_t total_pages, uint32_t page_tokens, char err[GL_ERR_CAP]);
void kv_pool_destroy(KvPool *p);

/* deterministically shuffle the free page stack (for adversarial non-contiguous page tests) */
void kv_pool_shuffle(KvPool *p, uint32_t seed);

uint32_t kv_pool_total(const KvPool *p);
uint32_t kv_pool_used(const KvPool *p);
uint32_t kv_pool_free(const KvPool *p);
uint32_t kv_pool_page_tokens(const KvPool *p);

bool kv_seq_pages_init(KvSeqPages *s, uint32_t cap_pages);
void kv_seq_pages_fini(KvPool *p, KvSeqPages *s);

/* additional pages needed for `s` to cover `target_tokens` (UINT32_MAX if past s->cap_pages) */
uint32_t kv_pool_need(const KvPool *p, const KvSeqPages *s, uint64_t target_tokens);

/* pre-flight check across n distinct sequences: true iff every sequence fits within cap_pages and pool has room */
bool kv_pool_can_reserve(const KvPool *p, KvSeqPages *const *seqs, const uint64_t *target_tokens, uint32_t n);

/* all-or-nothing host page reservation across n sequences: on failure (pool full or past cap_pages), zero pages are
   allocated and no sequence is mutated. when old_pages_out != NULL, stores each sequence's prior n_pages.
   when kv_full != NULL, sets *kv_full = true iff refusal was strictly due to insufficient free pages. */
bool kv_pool_reserve_host(KvPool *p, KvSeqPages *const *seqs, const uint64_t *target_tokens, uint32_t n,
                          uint32_t *old_pages_out, bool *kv_full, char err[GL_ERR_CAP]);

/* immediately return tail pages past keep_tokens back to the pool (keep_tokens == 0 releases all pages) */
void kv_pool_trim(KvPool *p, KvSeqPages *s, uint64_t keep_tokens);
void kv_pool_release(KvPool *p, KvSeqPages *s);

/* trim sequence back to an exact page count (used for error rollback after a failed async H2D copy) */
void kv_pool_trim_pages(KvPool *p, KvSeqPages *s, uint32_t keep_pages);

#ifdef __cplusplus
}
#endif

#endif
