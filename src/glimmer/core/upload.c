/* SPDX-License-Identifier: MIT */
#include "upload.h"
#include "bufs.h"
#include "gl_rt_c.h"
#include "gpu_util.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef HANDLE GlFile;
#define GL_FILE_INVALID INVALID_HANDLE_VALUE
static GlFile gl_file_open_ro(const char *path)
{
  return CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
                     FILE_ATTRIBUTE_NORMAL, NULL);
}
static void gl_file_close(GlFile f)
{
  if (f != GL_FILE_INVALID)
    CloseHandle(f);
}
static bool pread_all(GlFile fd, void *buf, uint64_t n, uint64_t off)
{
  uint8_t *p = (uint8_t *)buf;
  uint64_t done = 0;
  while (done < n)
  {
    const uint64_t rem = n - done;
    const DWORD want = rem > 0x40000000ull ? 0x40000000u : (DWORD)rem;
    const uint64_t pos = off + done;
    OVERLAPPED ov;
    memset(&ov, 0, sizeof ov);
    ov.Offset = (DWORD)(pos & 0xFFFFFFFFull);
    ov.OffsetHigh = (DWORD)(pos >> 32);
    DWORD got = 0;
    if (!ReadFile(fd, p + done, want, &got, &ov) || got == 0)
      return false;
    done += (uint64_t)got;
  }
  return true;
}
#else
#include <fcntl.h>
#include <unistd.h>
typedef int GlFile;
#define GL_FILE_INVALID (-1)
static GlFile gl_file_open_ro(const char *path) { return open(path, O_RDONLY); }
static void gl_file_close(GlFile f)
{
  if (f >= 0)
    close(f);
}
static bool pread_all(GlFile fd, void *buf, uint64_t n, uint64_t off)
{
  uint8_t *p = (uint8_t *)buf;
  uint64_t done = 0;
  while (done < n)
  {
    const ssize_t r = pread(fd, p + done, (size_t)(n - done), (off_t)(off + done));
    if (r < 0)
    {
      if (errno == EINTR)
        continue;
      return false;
    }
    if (r == 0)
      return false;
    done += (uint64_t)r;
  }
  return true;
}
#endif

static const char *upload_one(GlLedger *l, GlFile fd, const GgufTensor *t, void *pin, uint64_t piece, void **dev)
{
  *dev = NULL;
  const uint64_t sz = t->bytes ? t->bytes : 1u;
  if (!ledger_malloc(l, dev, sz))
    return ledger_why(l)[0] ? ledger_why(l) : "GPU memory refused";
  uint64_t done = 0;
  while (done < t->bytes)
  {
    const uint64_t chunk = t->bytes - done < piece ? t->bytes - done : piece;
    if (!pread_all(fd, pin, chunk, t->offset + done))
      return "file read failed";
    if (!gl_rt_memcpy((uint8_t *)*dev + done, pin, chunk, GL_MEMCPY_H2D))
      return gl_rt_last_err()[0] ? gl_rt_last_err() : "H2D copy failed";
    done += chunk;
  }
  return NULL;
}

bool gpu_upload_table(GlLedger *l, const Gguf *g, uint64_t piece, gpu_upload_skip skip, void *arg, void ***dev,
                      char *err)
{
  *dev = NULL;
  if (!g || !piece)
    return gl_fail(err, "gpu_upload_table: invalid arguments");
  const size_t nt = g->n_tensors ? g->n_tensors : 1;
  void **tab = calloc(nt, sizeof *tab);
  if (!tab)
    return gl_fail(err, "out of memory (tensor table)");
  *dev = tab;
  void *pin = NULL;
  bool pin_gpu = ledger_host_malloc(l, &pin, piece, GL_HOST_DEFAULT);
  if (!pin_gpu && !(pin = malloc(piece)))
    return gl_fail(err, "out of memory (upload staging buffer)");

  int cur_file = -1;
  GlFile fd = GL_FILE_INVALID;
  bool ok = true;
  for (size_t i = 0; ok && i < g->n_tensors; i++)
  {
    const GgufTensor *t = &g->tensors[i];
    if (skip && skip(t, arg))
      continue;
    if (t->file != cur_file)
    {
      gl_file_close(fd);
      cur_file = t->file;
      fd = gl_file_open_ro(g->paths[cur_file]);
      if (fd == GL_FILE_INVALID)
      {
#if defined(_WIN32)
        ok = gl_fail(err, "%s: could not open (win32 error %lu)", g->paths[cur_file], (unsigned long)GetLastError());
#else
        ok = gl_fail(err, "%s: could not open (%s)", g->paths[cur_file], strerror(errno));
#endif
        break;
      }
    }
    const char *why = upload_one(l, fd, t, pin, piece, &tab[i]);
    if (why)
      ok = gl_fail(err, "%s: not read into GPU memory (%s)", t->name, why);
  }
  gl_file_close(fd);
  if (pin_gpu)
    ledger_host_free(l, pin);
  else
    free(pin);
  if (ok && !gl_rt_device_sync())
    ok = gl_rt_fail(err, "GPU sync after upload");
  return ok;
}

void gpu_free_table(GlLedger *l, const Gguf *g, void **dev, const bool *shared)
{
  if (!dev)
    return;
  if (g)
  {
    for (size_t i = 0; i < g->n_tensors; i++)
      if (dev[i] && (!shared || !shared[i]))
        ledger_free(l, dev[i]);
  }
  free(dev);
}

uint64_t gpu_table_bytes(const Gguf *g, void *const *dev, const bool *shared)
{
  if (!g || !dev)
    return 0;
  uint64_t sum = 0;
  for (size_t i = 0; i < g->n_tensors; i++)
    if (dev[i] && (!shared || !shared[i]))
      sum += g->tensors[i].bytes;
  return sum;
}

void *gpu_joint_concat(GpuBufs *bufs, GlLedger *l, const Gguf *g, void **dev, bool *in_joint,
                       const GgufTensor *const *t, int k, void **slot_out)
{
  if (!bufs || !g || !dev || !in_joint || !t || k <= 0 || !slot_out)
    return NULL;
  uint64_t bytes = 0;
  for (int j = 0; j < k; j++)
  {
    const size_t idx = (size_t)(t[j] - g->tensors);
    if (!dev[idx] || in_joint[idx])
      return NULL;
    bytes += t[j]->bytes;
  }
  if (!gpu_bufs_one(bufs, l, slot_out, bytes))
    return NULL;
  uint8_t *buf = (uint8_t *)*slot_out;
  uint64_t at = 0;
  for (int j = 0; j < k; j++)
  {
    const size_t idx = (size_t)(t[j] - g->tensors);
    if (!gl_rt_memcpy(buf + at, dev[idx], t[j]->bytes, GL_MEMCPY_D2D))
      return NULL;
    at += t[j]->bytes;
  }
  at = 0;
  for (int j = 0; j < k; j++)
  {
    const size_t idx = (size_t)(t[j] - g->tensors);
    ledger_free(l, dev[idx]);
    dev[idx] = buf + at;
    in_joint[idx] = true;
    at += t[j]->bytes;
  }
  return buf;
}
