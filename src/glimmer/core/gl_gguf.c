/* SPDX-License-Identifier: MIT */
#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "gl_gguf.h"
#include "qtype.h"
#include "gguf_read.h"
#include "err.h"

static char *dup_str(const char *s)
{
  const size_t n = strlen(s) + 1u;
  char *p = malloc(n);
  if (p)
    memcpy(p, s, n);
  return p;
}

#define GGUF_MAGIC 0x46554747u
#define GGUF_VERSION 3
#define GGUF_ALIGN 32
#define GGUF_MAX_TENSORS (1u << 20)
#define GGUF_MAX_KV (1u << 20)

static bool gguf_signed(GgufValueType t)
{
  return t == GGUF_INT8 || t == GGUF_INT16 || t == GGUF_INT32 || t == GGUF_INT64;
}

static bool gguf_unsigned(GgufValueType t)
{
  return t == GGUF_UINT8 || t == GGUF_UINT16 || t == GGUF_UINT32 || t == GGUF_UINT64;
}

bool gguf_int(const GgufKv *kv, size_t i, int64_t *out)
{
  if (!kv || !out)
    return false;
  if (kv->type != GGUF_ARRAY)
  {
    if (gguf_signed(kv->type))
      return *out = kv->v.i, true;
    if (gguf_unsigned(kv->type) && kv->v.u <= (uint64_t)INT64_MAX)
      return *out = (int64_t)kv->v.u, true;
    return false;
  }
  if (i >= kv->n || !kv->v.items)
    return false;
  const void *p = kv->v.items;
  switch (kv->item)
  {
  case GGUF_UINT8: *out = ((const uint8_t *)p)[i]; return true;
  case GGUF_INT8: *out = ((const int8_t *)p)[i]; return true;
  case GGUF_UINT16: *out = ((const uint16_t *)p)[i]; return true;
  case GGUF_INT16: *out = ((const int16_t *)p)[i]; return true;
  case GGUF_UINT32: *out = ((const uint32_t *)p)[i]; return true;
  case GGUF_INT32: *out = ((const int32_t *)p)[i]; return true;
  case GGUF_INT64: *out = ((const int64_t *)p)[i]; return true;
  case GGUF_UINT64:
    if (((const uint64_t *)p)[i] > INT64_MAX)
      return false;
    *out = (int64_t)((const uint64_t *)p)[i];
    return true;
  default: return false;
  }
}

uint64_t gguf_bytes(uint32_t type, uint64_t values)
{
  const QTypeInfo *t = qtype_info(type); /* the types a file may hold (qtype.h); anything else is refused */
  if (!t || !(t->paths & QTYPE_FILE) || values % t->values)
    return 0;
  const uint64_t blocks = values / t->values;
  if (blocks > UINT64_MAX / t->bytes)
    return 0;
  return blocks * t->bytes;
}

#if defined(_WIN32)
#define GL_CMP_SIG(name) static int name(void *arg, const void *a, const void *b)
#define GL_QSORT_CTX(base, n, sz, cmp, ctx) qsort_s((base), (n), (sz), (cmp), (ctx))
#elif defined(__APPLE__) || defined(__FreeBSD__)
#define GL_CMP_SIG(name) static int name(void *arg, const void *a, const void *b)
#define GL_QSORT_CTX(base, n, sz, cmp, ctx) qsort_r((base), (n), (sz), (ctx), (cmp))
#else
#define GL_CMP_SIG(name) static int name(const void *a, const void *b, void *arg)
#define GL_QSORT_CTX(base, n, sz, cmp, ctx) qsort_r((base), (n), (sz), (cmp), (ctx))
#endif

GL_CMP_SIG(cmp_offset)
{
  const GgufTensor *t = arg;
  const uint64_t oa = t[*(const size_t *)a].offset, ob = t[*(const size_t *)b].offset;
  return (oa > ob) - (oa < ob);
}

GL_CMP_SIG(cmp_name)
{
  const GgufTensor *t = arg;
  return strcmp(t[*(const size_t *)a].name, t[*(const size_t *)b].name);
}

GL_CMP_SIG(cmp_kv_key)
{
  const GgufKv *kv = arg;
  return strcmp(kv[*(const size_t *)a].key, kv[*(const size_t *)b].key);
}

/* one file's header into g: its kv (kept for the first file only) and its tensors (appended) */
static bool read_file(Gguf *g, int file, Reader *r, uint64_t *split_count, uint64_t *split_no)
{
  uint32_t magic = 0, version = 0;
  uint64_t n_tensors = 0, n_kv = 0;
  if (!gguf_u32(r, &magic) || !gguf_u32(r, &version) || !gguf_u64(r, &n_tensors) || !gguf_u64(r, &n_kv))
    return false;
  if (magic != GGUF_MAGIC)
    return gguf_fail(r, "not a GGUF file");
  if (version != GGUF_VERSION)
    return gguf_fail(r, "not GGUF version 3");
  if (n_kv > GGUF_MAX_KV)
    return gguf_fail(r, "too many metadata entries");
  if (n_tensors > GGUF_MAX_TENSORS || n_tensors > GGUF_MAX_TENSORS - g->n_tensors)
    return gguf_fail(r, "too many tensors");
  if (n_kv > (r->size - r->pos) / 12 || n_tensors > (r->size - r->pos) / 24)
    return gguf_fail(r, "more entries than the file holds");
  uint64_t align = GGUF_ALIGN;
  GgufKv *kv = calloc(n_kv ? (size_t)n_kv : 1, sizeof *kv);
  if (!kv)
    return gguf_fail(r, "out of memory");
  size_t got = 0;
  bool ok = true;
  while (got < n_kv)
  {
    GgufKv *k = &kv[got++];
    if (!(k->key = gguf_string(r)) || !gguf_value(r, k))
    {
      ok = false;
      break;
    }
    if (strcmp(k->key, "general.alignment") == 0)
      align = k->type == GGUF_UINT32 ? k->v.u : 0;
    else if (strcmp(k->key, "split.count") == 0 || strcmp(k->key, "split.no") == 0)
    { /* an unsigned integer (gguf-split's u16): another type refused by name, never read as one */
      if (k->type != GGUF_UINT16 && k->type != GGUF_UINT32 && k->type != GGUF_UINT64)
      {
        ok = gguf_fail(r, "split.count or split.no not an unsigned integer");
        break;
      }
      *(strcmp(k->key, "split.count") == 0 ? split_count : split_no) = k->v.u;
    }
  }
  if (ok && got > 1)
  {
    size_t *kord = malloc(got * sizeof *kord);
    if (!kord)
      ok = gguf_fail(r, "out of memory");
    else
    {
      for (size_t i = 0; i < got; i++)
        kord[i] = i;
      GL_QSORT_CTX(kord, got, sizeof *kord, cmp_kv_key, kv);
      for (size_t k = 1; k < got; k++)
        if (strcmp(kv[kord[k - 1]].key, kv[kord[k]].key) == 0)
        {
          ok = gguf_fail(r, "duplicate metadata key");
          break;
        }
      free(kord);
    }
  }
  if (ok && (align == 0 || (align & (align - 1))))
    ok = gguf_fail(r, "an alignment that is not a power of two");
  if (ok && file == 0)
  {
    g->kv = kv;
    g->n_kv = got;
    kv = NULL;
  }
  for (size_t i = 0; kv && i < got; i++)
    gguf_kv_free(&kv[i]);
  free(kv);
  if (!ok)
    return false;
  const size_t need_t = g->n_tensors + (size_t)n_tensors + 1;
  if (need_t > SIZE_MAX / sizeof *g->tensors)
    return gguf_fail(r, "out of memory");
  GgufTensor *t = realloc(g->tensors, need_t * sizeof *t);
  if (!t)
    return gguf_fail(r, "out of memory");
  g->tensors = t;
  const size_t first = g->n_tensors;
  for (uint64_t i = 0; i < n_tensors; i++)
  {
    GgufTensor *x = &g->tensors[g->n_tensors];
    memset(x, 0, sizeof *x);
    if (!(x->name = gguf_string(r)))
      return false;
    g->n_tensors++;
    if (!gguf_u32(r, &x->n_dims))
      return false;
    if (x->n_dims < 1 || x->n_dims > GGUF_MAX_DIMS)
      return gguf_fail(r, "a tensor of more than 4 dims or none");
    uint64_t values = 1;
    for (uint32_t d = 0; d < x->n_dims; d++)
    {
      if (!gguf_u64(r, &x->dims[d]))
        return false;
      if (x->dims[d] == 0 || values > UINT64_MAX / x->dims[d])
        return gguf_fail(r, "a tensor's dims are 0 or overflow");
      values *= x->dims[d];
    }
    if (!gguf_u32(r, &x->type) || !gguf_u64(r, &x->offset))
      return false;
    const QTypeInfo *ts = qtype_info(x->type);
    if (!ts || !(ts->paths & QTYPE_FILE) || x->type >= 0x100) /* (0x100 | id: glimmer's own, no file's) */
      return gguf_fail(r, "a tensor type this build does not know");
    if (x->dims[0] % ts->values || !(x->bytes = gguf_bytes(x->type, values)))
      return gguf_fail(r, "a tensor's rows are not whole blocks");
    if (x->offset % align)
      return gguf_fail(r, "a tensor's offset is not aligned");
    x->file = file;
  }
  const uint64_t data = (r->pos + align - 1) / align * align;
  const size_t count_f = g->n_tensors - first;
  size_t *ord = count_f ? malloc(count_f * sizeof *ord) : NULL;
  if (count_f && !ord)
    return gguf_fail(r, "out of memory");
  for (size_t i = 0; i < count_f; i++)
    ord[i] = first + i;
  if (count_f > 1)
    GL_QSORT_CTX(ord, count_f, sizeof *ord, cmp_offset, g->tensors);
  /* a 43 (MXFP8) whose bytes run past its room - the next tensor's offset, else the file's end - and whose values fit
     it a byte each is upstream's F8_E4M3 (qtype.h; MXFP8's 33 bytes a 32 values are always more) */
  for (size_t k = 0; k < count_f && data <= r->size; k++)
  {
    GgufTensor *x = &g->tensors[ord[k]];
    if (x->type != QTYPE_MXFP8)
      continue;
    uint64_t room = x->offset <= r->size - data ? r->size - data - x->offset : 0;
    for (size_t m = k + 1; m < count_f; m++)
      if (g->tensors[ord[m]].offset > x->offset)
      {
        if (g->tensors[ord[m]].offset - x->offset < room)
          room = g->tensors[ord[m]].offset - x->offset;
        break;
      }
    const uint64_t f8 = gguf_bytes(QTYPE_F8_E4M3, x->bytes / QTYPE_MXFP8_BYTES * QTYPE_MXFP8_VALUES);
    if (x->bytes > room && f8 && f8 <= room)
      x->type = QTYPE_F8_E4M3, x->bytes = f8;
  }
  for (size_t i = first; i < g->n_tensors; i++)
  {
    GgufTensor *x = &g->tensors[i];
    if (x->offset > r->size || data > r->size - x->offset || x->bytes > r->size - data - x->offset)
    {
      free(ord);
      r->pos = data;
      return gguf_fail(r, "a tensor's bytes leave the file");
    }
    x->offset += data;
  }
  /* no two tensors' bytes overlap (a type read as more bytes than the file gives it runs into the next: upstream's
     43, F8_E4M3, taken for unsloth's MXFP8) */
  for (size_t k = 1; k < count_f; k++)
  {
    const GgufTensor *a = &g->tensors[ord[k - 1]], *b = &g->tensors[ord[k]];
    if (b->offset < a->offset + a->bytes)
    {
      free(ord);
      return gguf_fail(r, "two tensors' bytes overlap");
    }
  }
  free(ord);
  return true;
}

/* a split model's shard `no` (1-based) of `count`: the first shard's path with its -00001-of-NNNNN replaced (NNNNN the
   header's count, as llama.cpp's gguf-split writes it); NULL for a first shard named otherwise (a count spelt otherwise
   would open siblings of another name) */
static char *shard_path(const char *first, int no, int count)
{
  char want[32], num[32];
  snprintf(want, sizeof want, "-00001-of-%05d", count);
  snprintf(num, sizeof num, "-%05d-of-%05d", no, count);
  const char *slash = strrchr(first, '/');
  const char *bslash = strrchr(first, '\\');
  if (bslash && (!slash || bslash > slash))
    slash = bslash;
  const char *base = slash ? slash + 1 : first;
  const char *at = strstr(base, want);
  if (!at || strlen(num) != strlen(want))
    return NULL;
  char *p = dup_str(first);
  if (p)
    memcpy(p + (at - first), num, strlen(num));
  return p;
}

static bool open_file(Gguf *g, int file, const char *path, char *err, uint64_t *split_count, uint64_t *split_no)
{
  Reader r = {0};
  r.path = path;
  r.err = err;
  r.f = fopen(path, "rb");
  if (!r.f)
    return gguf_fail(&r, "cannot open");
#if defined(_WIN32)
  struct __stat64 st;
  if (_fstat64(_fileno(r.f), &st) != 0 || (st.st_mode & _S_IFMT) != _S_IFREG || st.st_size < 0)
#else
  struct stat st;
  if (fstat(fileno(r.f), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0)
#endif
  {
    fclose(r.f);
    return gguf_fail(&r, "cannot open");
  }
  r.size = (uint64_t)st.st_size;
  g->sizes[file] = r.size;
  const bool ok = read_file(g, file, &r, split_count, split_no);
  fclose(r.f);
  return ok;
}

static Gguf *create(const char *path, bool siblings, bool skip_missing_last, char err[GL_ERR_CAP])
{
  gl_clear(err);
  if (!path)
    return gl_fail(err, "no model path"), NULL;
  Gguf *g = calloc(1, sizeof *g);
  if (!g)
    return gl_fail(err, "out of memory"), NULL;
  uint64_t count = 0, no = 0;
  g->paths = calloc(1, sizeof *g->paths);
  g->sizes = calloc(1, sizeof *g->sizes);
  if (!g->paths || !g->sizes || !(g->paths[0] = dup_str(path)))
  {
    gl_fail(err, "out of memory");
    gguf_destroy(g);
    return NULL;
  }
  g->n_files = 1;
  if (!open_file(g, 0, path, err, &count, &no))
  {
    gguf_destroy(g);
    return NULL;
  }
  if (no > 0 && (count <= 1 || no >= count))
  {
    Reader r = {NULL, path, 0, 0, err};
    gguf_fail(&r, "split.no past split.count (not a first shard)");
    gguf_destroy(g);
    return NULL;
  }
  if (count > 1 && siblings)
  {
    Reader r = {NULL, path, 0, 0, err};
    if (no != 0 || count > 999 || !strstr(path, "-00001-of-"))
    {
      gguf_fail(&r, "a split model is opened by its first shard (-00001-of-)");
      gguf_destroy(g);
      return NULL;
    }
    char **paths = realloc(g->paths, (size_t)count * sizeof *paths);
    uint64_t *sizes = paths ? realloc(g->sizes, (size_t)count * sizeof *sizes) : NULL;
    if (paths)
      g->paths = paths;
    if (sizes)
      g->sizes = sizes;
    if (!paths || !sizes)
    {
      gl_fail(err, "out of memory");
      gguf_destroy(g);
      return NULL;
    }
    for (int i = 1; i < (int)count; i++)
    {
      uint64_t c = 0, n = 0;
      char *sp = shard_path(path, i + 1, (int)count);
      if (!sp)
      {
        if (err)
          gl_fail(err, "%s: a split model's first shard is named -00001-of-%05d", path, (int)count);
        gguf_destroy(g);
        return NULL;
      }
      if (skip_missing_last && i == (int)count - 1)
      {
#if defined(_WIN32)
        struct __stat64 st;
        if (_stat64(sp, &st) != 0 && errno == ENOENT)
#else
        struct stat st;
        if (stat(sp, &st) != 0 && errno == ENOENT)
#endif
        {
          free(sp);
          break;
        }
      }
      g->paths[i] = sp;
      g->n_files = i + 1;
      bool ok = open_file(g, i, g->paths[i], err, &c, &n);
      if (ok && (c != count || n != (uint64_t)i))
      {
        Reader rr = {NULL, g->paths[i], 0, 0, err};
        ok = gguf_fail(&rr, "a shard of another split");
      }
      if (!ok)
      {
        gguf_destroy(g);
        return NULL;
      }
    }
  }
  if (g->n_tensors > 1)
  {
    size_t *ord = malloc(g->n_tensors * sizeof *ord);
    if (!ord)
    {
      gl_fail(err, "out of memory");
      gguf_destroy(g);
      return NULL;
    }
    for (size_t i = 0; i < g->n_tensors; i++)
      ord[i] = i;
    GL_QSORT_CTX(ord, g->n_tensors, sizeof *ord, cmp_name, g->tensors);
    for (size_t k = 1; k < g->n_tensors; k++)
      if (strcmp(g->tensors[ord[k - 1]].name, g->tensors[ord[k]].name) == 0)
      {
        const size_t j = ord[k] > ord[k - 1] ? ord[k] : ord[k - 1];
        Reader r = {NULL, g->paths[g->tensors[j].file], 0, 0, err};
        gguf_fail(&r, "a tensor name twice");
        free(ord);
        gguf_destroy(g);
        return NULL;
      }
    free(ord);
  }
  return g;
}

Gguf *gguf_create(const char *path, char err[GL_ERR_CAP])
{
  return create(path, true, false, err);
}

Gguf *gguf_open_model(const char *path, bool skip_missing_last, char err[GL_ERR_CAP])
{
  return create(path, true, skip_missing_last, err);
}

Gguf *gguf_header(const char *path, char err[GL_ERR_CAP])
{
  return create(path, false, false, err);
}

void gguf_destroy(Gguf *g)
{
  if (!g)
    return;
  for (size_t i = 0; i < g->n_kv; i++)
    gguf_kv_free(&g->kv[i]);
  free(g->kv);
  for (size_t i = 0; i < g->n_tensors; i++)
    free(g->tensors[i].name);
  free(g->tensors);
  for (int i = 0; g->paths && i < g->n_files; i++)
    free(g->paths[i]);
  free(g->paths);
  free(g->sizes);
  free(g);
}

const GgufTensor *gguf_tensor(const Gguf *g, const char *name)
{
  for (size_t i = 0; g && name && i < g->n_tensors; i++)
    if (strcmp(g->tensors[i].name, name) == 0)
      return &g->tensors[i];
  return NULL;
}

const GgufKv *gguf_kv(const Gguf *g, const char *key)
{
  for (size_t i = 0; g && key && i < g->n_kv; i++)
    if (strcmp(g->kv[i].key, key) == 0)
      return &g->kv[i];
  return NULL;
}

const char *gguf_arch(const Gguf *g)
{
  const GgufKv *a = gguf_kv(g, "general.architecture");
  return a && a->type == GGUF_STRING ? a->v.s : NULL;
}

uint64_t gguf_values(const GgufTensor *t)
{
  uint64_t v = 1;
  for (uint32_t d = 0; d < t->n_dims; d++)
    v *= t->dims[d];
  return v;
}

bool gguf_overlay_fits(const Gguf *model, const Gguf *overlay, char err[GL_ERR_CAP])
{
  for (size_t i = 0; overlay && i < overlay->n_tensors; i++)
  {
    const GgufTensor *t = &overlay->tensors[i], *mt = gguf_tensor(model, t->name);
    if (!mt)
      return gl_fail(err, "%s: an overlay tensor the model does not have", t->name);
    if (mt->n_dims != t->n_dims || memcmp(mt->dims, t->dims, t->n_dims * sizeof *t->dims) != 0)
      return gl_fail(err, "%s: an overlay tensor of other dims than the model's", t->name);
  }
  return true;
}
