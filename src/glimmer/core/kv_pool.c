/* SPDX-License-Identifier: MIT */
/* glimmer/mem/kv_pool.h: shared physical KV page-ID allocator (pure host C, zero GPU dependency) */
#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#include "kv_pool.h"

struct KvPool
{
  uint32_t total_pages;
  uint32_t page_tokens;
  uint32_t free_top;   /* count of free physical pages on free_stack[0 .. free_top - 1] */
  int32_t *free_stack; /* LIFO stack; initialized descending so initial pops yield 0, 1, 2, ... */
  uint8_t *live;       /* 1 if physical page is currently allocated, 0 if free (guards double-free) */
};

bool kv_tokens_parse(const char *s, uint32_t *out)
{
  if (!s || !out)
    return false;
  if (!strcmp(s, "auto"))
    return *out = 0, true;
  if (*s < '0' || *s > '9')
    return false;
  errno = 0;
  char *end = NULL;
  const unsigned long long v = strtoull(s, &end, 10);
  const unsigned long long m = !*end ? 1 : (*end == 'k' || *end == 'K') && !end[1] ? 1024
                               : (*end == 'm' || *end == 'M') && !end[1] ? 1048576 : 0;
  if (errno || end == s || !m || v > UINT32_MAX / m || v * m < KV_PAGE_TOKENS)
    return false;
  *out = (uint32_t)(v * m);
  return true;
}

KvPool *kv_pool_create(uint32_t total_pages, uint32_t page_tokens, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!total_pages || total_pages > (uint32_t)INT32_MAX || !page_tokens || (page_tokens & (page_tokens - 1)) != 0)
    return gl_fail(err, "kv pool: invalid total_pages (%u) or page_tokens (%u)", total_pages, page_tokens), NULL;
  KvPool *p = calloc(1, sizeof *p);
  if (!p)
    return gl_fail(err, "kv pool: out of memory"), NULL;
  p->free_stack = malloc((size_t)total_pages * sizeof *p->free_stack);
  p->live = calloc(total_pages, sizeof *p->live);
  if (!p->free_stack || !p->live)
  {
    kv_pool_destroy(p);
    return gl_fail(err, "kv pool: out of memory"), NULL;
  }
  p->total_pages = total_pages;
  p->page_tokens = page_tokens;
  p->free_top = total_pages;
  for (uint32_t i = 0; i < total_pages; i++)
    p->free_stack[i] = (int32_t)(total_pages - 1 - i);
  return p;
}

void kv_pool_destroy(KvPool *p)
{
  if (!p)
    return;
  free(p->free_stack);
  free(p->live);
  free(p);
}

void kv_pool_shuffle(KvPool *p, uint32_t seed)
{
  if (!p || p->free_top < 2)
    return;
  uint32_t st = seed ? seed : 0x9e3779b9u;
  for (uint32_t i = p->free_top - 1; i > 0; i--)
  {
    st = st * 1664525u + 1013904223u;
    const uint32_t j = st % (i + 1);
    const int32_t tmp = p->free_stack[i];
    p->free_stack[i] = p->free_stack[j];
    p->free_stack[j] = tmp;
  }
}

uint32_t kv_pool_total(const KvPool *p) { return p ? p->total_pages : 0; }
uint32_t kv_pool_used(const KvPool *p) { return p ? p->total_pages - p->free_top : 0; }
uint32_t kv_pool_free(const KvPool *p) { return p ? p->free_top : 0; }
uint32_t kv_pool_page_tokens(const KvPool *p) { return p ? p->page_tokens : 0; }

bool kv_seq_pages_init(KvSeqPages *s, uint32_t cap_pages)
{
  if (!s || !cap_pages)
    return false;
  memset(s, 0, sizeof *s);
  s->h_pages = malloc((size_t)cap_pages * sizeof *s->h_pages);
  if (!s->h_pages)
    return false;
  for (uint32_t i = 0; i < cap_pages; i++)
    s->h_pages[i] = -1;
  s->cap_pages = cap_pages;
  s->n_pages = 0;
  return true;
}

void kv_seq_pages_fini(KvPool *p, KvSeqPages *s)
{
  if (!s)
    return;
  if (p)
    kv_pool_release(p, s);
  free(s->h_pages);
  s->h_pages = NULL;
  s->cap_pages = 0;
  s->n_pages = 0;
}

uint32_t kv_pool_need(const KvPool *p, const KvSeqPages *s, uint64_t target_tokens)
{
  if (!p || !s)
    return UINT32_MAX;
  const uint32_t want = kv_pages_for(target_tokens, p->page_tokens);
  if (want > s->cap_pages)
    return UINT32_MAX;
  return want > s->n_pages ? want - s->n_pages : 0;
}

static bool plan_reserve(const KvPool *p, KvSeqPages *const *seqs, const uint64_t *target_tokens, uint32_t n,
                         uint32_t *total_need_out, bool *kv_full, char err[GL_ERR_CAP])
{
  if (kv_full)
    *kv_full = false;
  if (!p || (n && (!seqs || !target_tokens)))
    return gl_fail(err, "kv pool: invalid reservation arguments");
  uint64_t total_need = 0;
  for (uint32_t i = 0; i < n; i++)
  {
    const KvSeqPages *s = seqs[i];
    if (!s || !s->h_pages)
      return gl_fail(err, "kv pool: uninitialized sequence page table");
    const uint32_t need = kv_pool_need(p, s, target_tokens[i]);
    if (need == UINT32_MAX)
      return gl_fail(err, "kv pool: target tokens (%llu) past sequence capacity (%u pages)",
                        (unsigned long long)target_tokens[i], s->cap_pages);
    total_need += need;
  }
  if (total_need > p->free_top)
  {
    if (kv_full)
      *kv_full = true;
    return gl_fail(err, "KV cache pool full (need %llu pages, %u free of %u)", (unsigned long long)total_need,
                      p->free_top, p->total_pages);
  }
  if (total_need_out)
    *total_need_out = (uint32_t)total_need;
  return true;
}

bool kv_pool_can_reserve(const KvPool *p, KvSeqPages *const *seqs, const uint64_t *target_tokens, uint32_t n)
{
  return plan_reserve(p, seqs, target_tokens, n, NULL, NULL, NULL);
}

bool kv_pool_reserve_host(KvPool *p, KvSeqPages *const *seqs, const uint64_t *target_tokens, uint32_t n,
                          uint32_t *old_pages_out, bool *kv_full, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!plan_reserve(p, seqs, target_tokens, n, NULL, kv_full, err))
    return false;
  for (uint32_t i = 0; i < n; i++)
  {
    KvSeqPages *s = seqs[i];
    if (old_pages_out)
      old_pages_out[i] = s->n_pages;
    const uint32_t want = kv_pages_for(target_tokens[i], p->page_tokens);
    while (s->n_pages < want)
    {
      const int32_t phys = p->free_stack[--p->free_top];
      p->live[phys] = 1;
      s->h_pages[s->n_pages++] = phys;
    }
  }
  return true;
}

void kv_pool_trim_pages(KvPool *p, KvSeqPages *s, uint32_t keep_pages)
{
  if (!p || !s || !s->h_pages || keep_pages >= s->n_pages)
    return;
  while (s->n_pages > keep_pages)
  {
    const int32_t phys = s->h_pages[--s->n_pages];
    s->h_pages[s->n_pages] = -1;
    if (phys >= 0 && (uint32_t)phys < p->total_pages && p->live[phys])
    {
      p->live[phys] = 0;
      p->free_stack[p->free_top++] = phys;
    }
  }
}

void kv_pool_trim(KvPool *p, KvSeqPages *s, uint64_t keep_tokens)
{
  if (!p || !s)
    return;
  kv_pool_trim_pages(p, s, kv_pages_for(keep_tokens, p->page_tokens));
}

void kv_pool_release(KvPool *p, KvSeqPages *s) { kv_pool_trim_pages(p, s, 0); }
