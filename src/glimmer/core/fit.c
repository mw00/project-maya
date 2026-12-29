/* SPDX-License-Identifier: MIT */
#include "fit.h"

#include <math.h>
#include <stdio.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#define FIT_BUDGET_CAP (FIT_BUDGET_NOW - 1ull) /* strictly below FIT_BUDGET_NOW sentinel */

uint64_t fit_room(uint64_t gpu_free, uint64_t ram_available, uint64_t ram_kept)
{
  if (!ram_available)
    return 0;
  const uint64_t ram_plus = ram_available > UINT64_MAX - FIT_HEADROOM ? UINT64_MAX : ram_available + FIT_HEADROOM;
  const uint64_t ram = ram_plus > ram_kept ? ram_plus - ram_kept : 0;
  return ram < gpu_free ? ram : gpu_free;
}

uint64_t fit_ram_available(void)
{
#if defined(_WIN32)
  MEMORYSTATUSEX ms;
  ms.dwLength = sizeof ms;
  return GlobalMemoryStatusEx(&ms) ? (uint64_t)ms.ullAvailPhys : 0;
#else
  FILE *f = fopen("/proc/meminfo", "re");
  unsigned long long kb = 0;
  char line[256];
  while (f && fgets(line, sizeof line, f))
    if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1)
      break;
  if (f)
    fclose(f);
  return kb > (UINT64_MAX >> 10) ? UINT64_MAX : (uint64_t)kb << 10;
#endif
}

uint64_t fit_budget(uint64_t built, uint64_t free_after, uint64_t headroom)
{
  if (free_after >= headroom)
  {
    const uint64_t add = free_after - headroom;
    return built > FIT_BUDGET_CAP - add ? FIT_BUDGET_CAP : built + add;
  }
  return headroom - free_after < built ? built - (headroom - free_after) : 0;
}

static uint64_t add_clamped(uint64_t base, double step)
{
  if (!isfinite(step) || step <= 0.0)
    return base;
  const uint64_t room = base < FIT_BUDGET_CAP ? FIT_BUDGET_CAP - base : 0;
  if (step >= (double)room)
    return FIT_BUDGET_CAP;
  return base + (uint64_t)step;
}

/* the next budget: the room past (or short of) the target, over what a byte of budget has cost so far - two builds'
   room against their budgets (the pool's shrink and the units' padding both in it); 1 until there are two */
static uint64_t next(uint64_t built, uint64_t room, uint64_t target, double cost)
{
  const double step = ((double)room - (double)target) / cost;
  if (step >= 0.0)
    return add_clamped(built, step);
  return -step < (double)built ? built - (uint64_t)-step : 0;
}

bool fit_sized(FitBuild build, FitUnbuild unbuild, void *ctx, uint64_t headroom, uint64_t *budget, char err[GL_ERR_CAP])
{
  return fit_sized_hint(build, unbuild, ctx, headroom, 0, NULL, budget, err);
}

/* a hint's budget moved by a room against the hint's: down by all of a room that shrank, up by a grown one over the
   first step's cost - either way short of the memory, not past it (a cost measured between close builds is the
   room's wobble) */
static uint64_t hinted(uint64_t budget, uint64_t then, uint64_t now, uint64_t floor)
{
  if (budget < floor)
    budget = floor;
  const double d = (double)now - (double)then;
  const double moved = d < 0.0 ? d : d / FIT_FIRST_COST;
  if (moved >= 0.0)
    return add_clamped(budget, moved);
  return -moved < (double)(budget - floor) ? budget - (uint64_t)-moved : floor;
}

static bool sized(FitBuild build, FitUnbuild unbuild, void *ctx, uint64_t headroom, FitHint *hint, uint64_t *budget,
                  char err[GL_ERR_CAP]);

bool fit_sized_hint(FitBuild build, FitUnbuild unbuild, void *ctx, uint64_t headroom, uint64_t start_room,
                    FitHint *hint, uint64_t *budget, char err[GL_ERR_CAP])
{
  if (!build || !unbuild || !budget)
    return gl_fail(err, "fit: missing build/unbuild callback or budget output"), false;
  bool fast_failed = false;
  if (hint && hint->budget && hint->start_room && start_room) /* the hint's build alone first: no dense build */
  {
    /* aimed at the middle of what it keeps (the window: the headroom to a slack past it), from the room the hint's build
       left: the room's wobble between starts either side stays in it */
    const uint64_t aim = headroom + FIT_SLACK / 2;
    uint64_t want = hinted(hint->budget, hint->start_room, start_room, 0);
    if (hint->room && !hint->capped)
      want = hinted(want, aim, hint->room, 0);
    if (want > 0) /* if room shrank so far want clamped to 0, skip straight to cold dense sizing */
    {
      uint64_t built = 0, room = 0;
      char herr[GL_ERR_CAP] = "";
      for (int t = 0; t < 2; t++) /* the aimed build, and one step from it when it lands outside */
      {
        if (!want || !build(ctx, want, &built, &room, herr))
          break; /* refused: sized as from cold, the dense build first */
        const bool capped = room >= headroom && want > FIT_SLACK && built < want - FIT_SLACK;
        if (capped || (room >= headroom && room - headroom <= FIT_SLACK))
        {
          *budget = built;
          /* this start's own: its build (a capped one's: what it was given) at its room, the dense room moved alike
             (what the dense build takes is the build's, not the machine's) */
          if (start_room >= hint->start_room)
          {
            const uint64_t up = start_room - hint->start_room;
            hint->dense_room = hint->dense_room > UINT64_MAX - up ? UINT64_MAX : hint->dense_room + up;
          }
          else
          {
            const uint64_t dn = hint->start_room - start_room;
            hint->dense_room = hint->dense_room > dn ? hint->dense_room - dn : 0;
          }
          *hint = (FitHint){hint->dense_room, capped ? want : built, start_room, room, capped};
          return true;
        }
        unbuild(ctx);
        want = hinted(built, aim, room, 0); /* down by all of a shortfall, up by a surplus over the first cost */
      }
      fast_failed = true;
    }
    else
      fast_failed = true;
  }
  FitHint cold = {0, 0, 0, 0, false};
  FitHint *use_hint = fast_failed ? &cold : hint;
  const bool ok = sized(build, unbuild, ctx, headroom, use_hint, budget, err);
  if (ok && hint)
  {
    if (fast_failed)
      *hint = cold;
    hint->start_room = start_room;
  }
  return ok;
}

static bool sized(FitBuild build, FitUnbuild unbuild, void *ctx, uint64_t headroom, FitHint *hint, uint64_t *budget,
                  char err[GL_ERR_CAP])
{
  const uint64_t target = headroom + FIT_SLACK / 2; /* the window's middle: a step's error either side stays in it */
  uint64_t built = 0, room = 0;
  if (!build(ctx, 0, &built, &room, err))
    return false; /* the dense build itself: nothing smaller to try */
  const uint64_t dense = built;           /* the floor: the dense weights alone */
  uint64_t ok = dense, over = UINT64_MAX; /* the largest budget that left the headroom (or the floor), the smallest
                                             that did not or was refused */
  uint64_t last = built, last_room = room;
  uint64_t prev = built, prev_room = room; /* the build before last: two budgets, one room - a flat */
  /* GPU memory a byte of budget takes: measured from two builds, at least 1 - until then FIT_FIRST_COST, the most the
     units' padding has been, so the first step, the longest, lands short of the target, not past it into the RAM
     kept free */
  double cost = FIT_FIRST_COST;
  const bool hinted_first = hint && hint->dense_room > 0 && hint->budget > dense;
  const uint64_t dense_room = room;
  uint64_t asked = 0; /* a capped build's budget (every expert resident in less): the hint's, so the next start's
                         first step is capped again, not taken as all it may hold */
  bool live = true;
  for (int i = 1; i < FIT_BUILDS; i++)
  {
    if (live && room >= headroom &&
        (room - headroom <= FIT_SLACK || (over != UINT64_MAX && over > built && over - built <= FIT_SLACK)))
      break; /* in the window, or as close as the memory's steps allow */
    if (live && room < headroom && built <= dense)
      break; /* short at the floor: nothing smaller */
    uint64_t want = next(last, last_room, target, cost);
    if (i == 1 && hinted_first) /* the last start's budget, moved by this machine's room against that start's */
    {
      const uint64_t hw = hinted(hint->budget, hint->dense_room, dense_room, dense);
      if (hw > dense)
        want = hw;
    }
    /* on a flat short of the headroom - two budgets, the room moved less than half as far (a byte of budget costs at
       least a byte off a flat: only the streamed pool's drift moves it there) - the room moves in steps, not with the
       budget, so the shortfall says nothing of how far: stepped below the flat by one step, not crept across it a
       fraction at a time */
    const uint64_t moved = prev_room > last_room ? prev_room - last_room : last_room - prev_room;
    const uint64_t apart = prev > last ? prev - last : last - prev;
    if (live && last_room < headroom && prev_room < headroom && apart && moved < apart / 2)
    {
      const uint64_t low = prev < last ? prev : last;
      want = low > dense + FIT_CHUNK ? low - FIT_CHUNK : dense;
    }
    if (over != UINT64_MAX && over > ok)
    {
      if (want >= over || want <= ok)
        want = ok + (over - ok) / 2; /* outside the bracket: its middle */
      if (over - ok <= FIT_SLACK)
        want = ok; /* the bracket closed: the largest that left the headroom */
    }
    else if (over != UINT64_MAX) /* MemAvailable wobble inverted the bracket (over <= ok): step below over */
      want = over > dense + FIT_SLACK ? over - FIT_SLACK : dense;
    if (live)
      unbuild(ctx);
    char perr[GL_ERR_CAP] = "";
    live = build(ctx, want, &built, &room, perr);
    if (!live)
    {
      over = want < over ? want : over; /* refused: past what fits (it cleaned up after itself) */
      continue;
    }
    if (built != last && room != last_room)
    {
      /* a byte of budget takes at least a byte of the room (both its bounds: the GPU's and the RAM's; the units'
         padding past it): a measure under 1 is the room's own wobble (MemAvailable's), and a step over it would go
         past the target by the wobble over the cost */
      const double c = ((double)last_room - (double)room) / ((double)built - (double)last);
      cost = c >= 1.0 ? c : 1.0;
    }
    prev = last, prev_room = last_room;
    last = built, last_room = room;
    if (room >= headroom)
      ok = built > ok ? built : ok;
    else
      over = built < over ? built : over;
    if (room >= headroom && want > FIT_SLACK && built < want - FIT_SLACK)
    {
      asked = want; /* took less than it was given, the headroom left: every expert resident, nothing more to take
                       (Hy4, Mini: four or five more whole builds at the same size) */
      break;
    }
    if (i == 1 && hinted_first && room >= headroom && room - headroom <= FIT_SLACK)
      break; /* the hint's step a little past the window (the room's wobble between starts): kept, not one more
                whole build for a few experts */
  }
  if (!live || (room < headroom && built != ok)) /* never kept short of the headroom when a build that left it is known */
  {
    if (live)
      unbuild(ctx);
    if (!build(ctx, ok, &built, &room, err))
      return false;
  }
  *budget = built;
  if (hint)
    *hint = (FitHint){dense_room, asked && built == ok ? asked : built, 0, room, asked && built == ok};
  return true;
}
