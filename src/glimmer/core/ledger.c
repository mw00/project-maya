/* SPDX-License-Identifier: MIT */
#include "ledger.h"
#include "fit.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#endif

#define LEDGER_NAP_MS 10
#define LEDGER_STILL (64ull << 20)
#define LEDGER_WAIT_NAPS 45

typedef struct
{
  void *p;
  uint64_t bytes;
  bool host;
} Entry;

struct GlLedger
{
  uint64_t room, taken, kept;
  uint64_t ram_room, ram_taken;
  uint64_t budget_cap;
  bool read;
  bool discrete;
  uint32_t n, cap;
  Entry *e;
  char why[192];
};

static uint64_t vram_now(void)
{
  uint64_t f = 0, t = 0;
  return gl_rt_mem_info(&f, &t) ? f : 0;
}

static uint64_t ram_now(uint64_t kept)
{
  const uint64_t a = fit_ram_available();
  if (!a)
    return 0;
  /* Match fit_room(): add FIT_HEADROOM so pool_left() leaves exactly ram_available - kept (no double headroom). */
  const uint64_t ap = a > UINT64_MAX - FIT_HEADROOM ? UINT64_MAX : a + FIT_HEADROOM;
  return ap > kept ? ap - kept : 0;
}

static uint64_t room_now(uint64_t kept)
{
  uint64_t f = 0, t = 0;
  if (!gl_rt_mem_info(&f, &t))
    return 0;
  return fit_room(f, fit_ram_available(), kept);
}

static void nap(long ms)
{
#if defined(_WIN32)
  Sleep((DWORD)ms);
#else
  struct timespec ts = {0, ms * 1000000L};
  nanosleep(&ts, NULL);
#endif
}

static uint64_t room_settled(uint64_t kept)
{
  uint64_t a = room_now(kept);
  for (int i = 0; i < LEDGER_WAIT_NAPS; i++)
  {
    nap(LEDGER_NAP_MS);
    const uint64_t b = room_now(kept);
    if ((b > a ? b - a : a - b) < LEDGER_STILL)
      return b < a ? b : a;
    a = b;
  }
  return a;
}

static uint64_t ram_settled(uint64_t kept)
{
  uint64_t a = ram_now(kept);
  for (int i = 0; i < LEDGER_WAIT_NAPS; i++)
  {
    nap(LEDGER_NAP_MS);
    const uint64_t b = ram_now(kept);
    if ((b > a ? b - a : a - b) < LEDGER_STILL)
      return b < a ? b : a;
    a = b;
  }
  return a;
}

GlLedger *ledger_create(uint64_t ram_kept, char err[GL_ERR_CAP])
{
  uint64_t f = 0, t = 0;
  if (!gl_rt_mem_info(&f, &t))
    return gl_rt_fail(err, "ledger (GPU memory info)"), NULL;
  GlLedger *l = calloc(1, sizeof *l);
  if (!l)
    return gl_fail(err, "out of memory (ledger)"), NULL;
  l->kept = ram_kept, l->read = true;
  int dev = 0;
  GlDeviceInfo info;
  if (gl_rt_get_device(&dev) && gl_rt_device_info(dev, &info) && !info.integrated)
  {
    l->discrete = true;
    l->room = f;
    l->ram_room = ram_now(ram_kept);
  }
  else
  {
    l->discrete = false;
    l->room = fit_room(f, fit_ram_available(), ram_kept);
  }
  return l;
}

void ledger_cap(GlLedger *l, uint64_t budget_bytes)
{
  if (l)
    l->budget_cap = budget_bytes;
}

void ledger_destroy(GlLedger *l)
{
  if (!l)
    return;
  free(l->e);
  free(l);
}

bool ledger_is_discrete(const GlLedger *l) { return l && l->discrete; }
uint64_t ledger_ram_kept(const GlLedger *l) { return l ? l->kept : FIT_RAM_FREE; }

void ledger_read(GlLedger *l)
{
  if (!l || !l->read)
    return;
  if (l->discrete)
  {
    l->room = vram_now() + l->taken;
    l->ram_room = ram_now(l->kept) + l->ram_taken;
  }
  else
    l->room = room_now(l->kept) + l->taken;
}

static void settle_vram(GlLedger *l)
{
  if (!l || !l->read)
    return;
  l->room = (l->discrete ? vram_now() : room_settled(l->kept)) + l->taken;
}

static void settle_ram(GlLedger *l)
{
  if (!l || !l->read)
    return;
  if (!l->discrete)
    l->room = room_settled(l->kept) + l->taken;
  else
    l->ram_room = ram_settled(l->kept) + l->ram_taken;
}

static uint64_t pool_left(uint64_t room, uint64_t taken)
{
  if (taken > UINT64_MAX - FIT_HEADROOM)
    return 0;
  const uint64_t used = taken + FIT_HEADROOM;
  return room > used ? room - used : 0;
}

uint64_t ledger_vram_left(const GlLedger *l)
{
  if (!l)
    return UINT64_MAX;
  uint64_t left = pool_left(l->room, l->taken);
  if (l->budget_cap)
  {
    const uint64_t bud = l->budget_cap > l->taken ? l->budget_cap - l->taken : 0;
    if (bud < left)
      left = bud;
  }
  return left;
}
uint64_t ledger_ram_left(const GlLedger *l)
{
  return !l ? UINT64_MAX : (l->discrete ? pool_left(l->ram_room, l->ram_taken) : pool_left(l->room, l->taken));
}
uint64_t ledger_left(const GlLedger *l) { return ledger_vram_left(l); }
uint64_t ledger_vram_taken(const GlLedger *l) { return l ? l->taken : 0; }
uint64_t ledger_ram_taken(const GlLedger *l) { return !l ? 0 : (l->discrete ? l->ram_taken : l->taken); }
uint64_t ledger_taken(const GlLedger *l) { return !l ? 0 : (l->discrete ? l->taken + l->ram_taken : l->taken); }
const char *ledger_why(const GlLedger *l) { return l ? l->why : ""; }
void ledger_clear_why(GlLedger *l)
{
  if (l)
    l->why[0] = 0;
}

static uint32_t slot(const void *p, uint32_t cap)
{
  const uint64_t h = (uint64_t)(uintptr_t)p * 0x9e3779b97f4a7c15ull;
  return (uint32_t)(h >> 32) & (cap - 1u);
}

static void place(Entry *e, uint32_t cap, Entry x)
{
  uint32_t i = slot(x.p, cap);
  while (e[i].p)
    i = (i + 1u) & (cap - 1u);
  e[i] = x;
}

static bool grow(GlLedger *l)
{
  const uint32_t cap = l->cap ? 2u * l->cap : 64u;
  Entry *e = calloc(cap, sizeof *e);
  if (!e)
    return false;
  for (uint32_t i = 0; i < l->cap; i++)
    if (l->e[i].p)
      place(e, cap, l->e[i]);
  free(l->e), l->e = e, l->cap = cap;
  return true;
}

static const char *size_of(char out[24], uint64_t b)
{
  if (b >= (1ull << 30))
    snprintf(out, 24, "%.2f GiB", (double)b / (1ull << 30));
  else
    snprintf(out, 24, "%.1f MiB", (double)b / (1ull << 20));
  return out;
}

static bool take_pool(GlLedger *l, size_t bytes, bool host)
{
  if (!l)
    return true;
  const bool use_ram = l->discrete && host;
  uint64_t left = use_ram ? ledger_ram_left(l) : ledger_vram_left(l);
  if ((uint64_t)bytes > left)
  {
    if (use_ram)
      settle_ram(l);
    else
      settle_vram(l);
    left = use_ram ? ledger_ram_left(l) : ledger_vram_left(l);
  }
  if ((uint64_t)bytes > left)
  {
    char asked[24], lefts[24];
    if (l->discrete)
      snprintf(l->why, sizeof l->why, "%s asked, %s %s left", size_of(asked, bytes), size_of(lefts, left),
               use_ram ? "host RAM" : "VRAM");
    else
      snprintf(l->why, sizeof l->why, "%s asked, %s left (past %.1f GiB RAM kept)", size_of(asked, bytes),
               size_of(lefts, left), (double)l->kept / (1ull << 30));
    return false;
  }
  if (use_ram)
    l->ram_taken += bytes;
  else
    l->taken += bytes;
  l->why[0] = 0;
  return true;
}

static void note_pool(GlLedger *l, void *p, size_t bytes, bool host)
{
  if (!l || !p || (2u * (l->n + 1u) > l->cap && !grow(l)))
    return;
  place(l->e, l->cap, (Entry){p, bytes, l->discrete && host});
  l->n++;
}

static void give_back(GlLedger *l, void *p)
{
  if (!l || !p || !l->n)
    return;
  const uint32_t m = l->cap - 1u;
  for (uint32_t i = slot(p, l->cap); l->e[i].p; i = (i + 1u) & m)
    if (l->e[i].p == p)
    {
      if (l->discrete && l->e[i].host)
        l->ram_taken -= l->e[i].bytes <= l->ram_taken ? l->e[i].bytes : l->ram_taken;
      else
        l->taken -= l->e[i].bytes <= l->taken ? l->e[i].bytes : l->taken;
      l->n--;
      uint32_t j = i;
      for (;;)
      {
        l->e[j] = (Entry){NULL, 0, false};
        uint32_t k = j;
        for (;;)
        {
          k = (k + 1u) & m;
          if (!l->e[k].p)
            return;
          const uint32_t h = slot(l->e[k].p, l->cap);
          if (j <= k ? (h <= j || h > k) : (h <= j && h > k))
            break;
        }
        l->e[j] = l->e[k];
        j = k;
      }
    }
}

bool ledger_malloc(GlLedger *l, void **p, size_t bytes)
{
  if (!p)
    return false;
  *p = NULL;
  if (!take_pool(l, bytes, false))
    return false;
  if (!gl_rt_malloc(p, bytes))
  {
    if (l)
      l->taken -= bytes <= l->taken ? bytes : l->taken;
    *p = NULL;
    return false;
  }
  note_pool(l, *p, bytes, false);
  return true;
}

bool ledger_host_malloc(GlLedger *l, void **p, size_t bytes, unsigned int flags)
{
  if (!p)
    return false;
  *p = NULL;
  if (!take_pool(l, bytes, true))
    return false;
  if (!gl_rt_host_alloc(p, bytes, (flags & GL_HOST_MAPPED_COHERENT) != 0u))
  {
    if (l)
    {
      if (l->discrete)
        l->ram_taken -= bytes <= l->ram_taken ? bytes : l->ram_taken;
      else
        l->taken -= bytes <= l->taken ? bytes : l->taken;
    }
    *p = NULL;
    return false;
  }
  note_pool(l, *p, bytes, true);
  return true;
}

void ledger_free(GlLedger *l, void *p)
{
  give_back(l, p);
  gl_rt_free(p);
}

void ledger_host_free(GlLedger *l, void *p)
{
  give_back(l, p);
  gl_rt_host_free(p);
}
