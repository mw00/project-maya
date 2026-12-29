/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_RUN_DRAFT_H
#define GLIMMER_RUN_DRAFT_H
/* shared speculative-drafting helpers (one shape across every drafter family: DS4, Hy4, Ink2, Q4x/LFM3 DFlash,
   Q4x MTP) */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>

#define DRAFT_RANK_MAX_LANES 64

/* confidence gate for the next draft token: updates *cum and returns true iff p in [conf_min, 1] and
   (*cum * p) >= cum_min. negated bounds fail closed on NaN, +Inf, or invalid probabilities (> 1) */
static inline bool draft_accept(float p, float conf_min, float cum_min, float *cum)
{
  const float next = *cum * p;
  if (!(p >= conf_min && p <= 1.0f && next >= cum_min))
    return false;
  *cum = next;
  return true;
}

/* a round's depth by its expected tokens per unit of time (Talus's cost-table depth: nsbradley88/talus-public, MIT,
   talus-spec's costdepth.rs): a round of k drafts from h head steps costs c = 1 + row * k + step * h (a one-token step
   the unit; each verified draft's row `row` more, each head step `step`) and emits e = 1 + P_1 + ... + P_k tokens on
   average, P_j the product of the first j drafts' confidences, each raised to gamma (the head's calibration). a draft is
   kept while it raises e / c, its head step already paid (draft_depth_keep); the head steps again while one more draft
   as confident as the last would raise it, its row and its step paid (draft_depth_more). a confidence outside [0, 1]
   or NaN fails closed: the draft refused. a pure function of the confidences: the same drafts every run */
typedef struct DraftDepth
{
  float row, step, gamma;
} DraftDepth;

typedef struct DraftRound
{
  float e, p, c; /* the expected tokens, the last kept draft's P_j, the round's cost */
} DraftRound;

static inline DraftRound draft_round_start(void) { return (DraftRound){1.0f, 1.0f, 1.0f}; }

static inline DraftRound draft_round_start_at(float base_cost)
{
  return (DraftRound){1.0f, 1.0f, base_cost > 0.0f ? base_cost : 1.0f};
}

/* calibrated single-token draft acceptance probability combining raw confidence logit `cval` and top1-top2 logit gap
   `margin` (STBLarge Eq. 5.2, fitted on DeepSeek-V4.1-Flash DSpark): p = sigmoid(wc * cval + wm * min(margin, 12) +
   bias). fails closed (NAN) on NaN inputs or negative margin; +Inf margin clamps cleanly to 12. */
#define DRAFT_DS4_WC 0.6607f
#define DRAFT_DS4_WM 0.4208f
#define DRAFT_DS4_BIAS (-0.8429f)
#define DRAFT_MARGIN_CLAMP 12.0f

static inline float draft_margin_prob(float cval, float margin, float wc, float wm, float bias)
{
  if (!(cval == cval && margin >= 0.0f && wc == wc && wm == wm && bias == bias))
    return NAN;
  const float m = margin > DRAFT_MARGIN_CLAMP ? DRAFT_MARGIN_CLAMP : margin;
  return 1.0f / (1.0f + expf(-(wc * cval + wm * m + bias)));
}

/* deterministic DS4 DSpark cost-table parameters (base_cost = 1 + T_draft / T_1, row = marginal verify cost / T_1)
   as a pure function of expert cache residency (zero wall-clock or SSD timing dependence):
   - returns false when whole or near-resident (resident_frac >= 0.65 or invalid <=0 / NaN): in-batch extra draft
     verification is nearly free in VRAM, so fast-skip floor-only drafting maximizes tok/s without extra verify rounds.
   - returns true under heavy NVMe streaming (resident_frac < 0.65, e.g. ud-q2_k_xl-1214 ~0.50, 502 GB lossless ~0.34):
     interpolates row from 0.25 (@ 0.65) to 0.55 (@ <= 0.35) and base_cost from 1.12 to 1.06. */
#define DRAFT_DS4_DEPTH_MAX_FRAC 0.65f

static inline bool draft_ds4_depth(bool whole, float resident_frac, float *base_cost, DraftDepth *out)
{
  if (whole || !(resident_frac > 0.0f && resident_frac < DRAFT_DS4_DEPTH_MAX_FRAC))
    return false;
  float t = (DRAFT_DS4_DEPTH_MAX_FRAC - resident_frac) / (DRAFT_DS4_DEPTH_MAX_FRAC - 0.35f);
  if (t > 1.0f)
    t = 1.0f;
  if (base_cost)
    *base_cost = 1.12f - t * (1.12f - 1.06f);
  if (out)
    *out = (DraftDepth){0.25f + t * (0.55f - 0.25f), 0.0f, 1.0f};
  return true;
}

static inline bool draft_depth_keep(const DraftDepth *d, float conf, DraftRound *r)
{
  r->c += d->step;
  if (!(conf >= 0.0f && conf <= 1.0f))
    return false;
  const float p = r->p * powf(conf, d->gamma);
  if (!((r->e + p) * r->c > r->e * (r->c + d->row)))
    return false;
  r->e += p, r->p = p, r->c += d->row;
  return true;
}

static inline bool draft_depth_more(const DraftDepth *d, float conf, const DraftRound *r)
{
  if (!(conf >= 0.0f && conf <= 1.0f))
    return false;
  const float p = r->p * powf(conf, d->gamma);
  return (r->e + p) * r->c > r->e * (r->c + d->row + d->step);
}

/* a family's verify time by its rows, a staircase (its kernels compute rows by the tile): measured once, declared by the
   family (glimmerStats), so a round's width is a pure function of the confidences. n 0: none declared */
#define DRAFT_WIDTHS_MAX 4
typedef struct DraftWidths
{
  uint32_t n;
  struct
  {
    uint32_t rows, us; /* up to rows of them, us */
  } w[DRAFT_WIDTHS_MAX]; /* ascending */
  uint32_t step, step_us;    /* past the last: each step rows more, step_us more */
  uint32_t base_us, lane_us; /* the round's drafting: its pass, and each lane's share */
} DraftWidths;

static inline uint32_t draft_width_us(const DraftWidths *w, uint32_t rows)
{
  for (uint32_t i = 0; i < w->n; i++)
    if (rows <= w->w[i].rows)
      return w->w[i].us;
  return w->w[w->n - 1u].us + (rows - w->w[w->n - 1u].rows + w->step - 1u) / w->step * w->step_us;
}

/* draft_rank_alloc's walk. with w, *best is the drafts at which rows + the expected ones over the time was greatest */
static inline uint32_t draft_rank_walk(uint32_t n, const int *avail, const int *cap, const float *conf, uint32_t stride,
                                       uint32_t budget, int *out, const DraftWidths *w, uint32_t rows, uint32_t *best_n)
{
  if (!n || !out || n > DRAFT_RANK_MAX_LANES)
    return 0;
  for (uint32_t j = 0; j < n; j++)
    out[j] = 0;
  if (!budget || !avail || !cap || !conf)
    return 0;
  int lim[DRAFT_RANK_MAX_LANES];
  float cum[DRAFT_RANK_MAX_LANES];
  for (uint32_t j = 0; j < n; j++)
  {
    int l = avail[j] < cap[j] ? avail[j] : cap[j];
    if (l < 0)
      l = 0;
    if ((uint32_t)l > stride)
      l = (int)stride;
    lim[j] = l;
    cum[j] = 1.0f;
  }
  uint32_t total = 0;
  double e = rows, best_e = rows;
  uint32_t best_us = w ? draft_width_us(w, rows) + w->base_us + n * w->lane_us : 0;
  while (total < budget)
  {
    int best = -1;
    float best_cum = -1.0f;
    for (uint32_t j = 0; j < n; j++)
    {
      const int d = out[j];
      if (d >= lim[j])
        continue;
      const float p = conf[(uint64_t)j * stride + (uint32_t)d];
      const float c = cum[j] * p;
      if (!(p >= 0.0f && p <= 1.0f && c >= 0.0f))
      {
        lim[j] = d; /* fail closed on NaN or out-of-range probability */
        continue;
      }
      if (best < 0 || c > best_cum || (c == best_cum && d < out[best]))
        best = (int)j, best_cum = c;
    }
    if (best < 0)
      break;
    cum[best] = best_cum;
    out[best]++;
    total++;
    if (!w)
      continue;
    e += best_cum;
    const uint32_t us = draft_width_us(w, rows + total) + w->base_us + n * w->lane_us;
    if (e * best_us > best_e * us)
      best_e = e, best_us = us, *best_n = total;
  }
  return total;
}

/* deterministic confidence-ranked multi-lane draft budget allocation:
   selects up to `budget` total drafts across n lanes (<= DRAFT_RANK_MAX_LANES), each with avail[j] candidate drafts
   capped at cap[j] and per-token confidences conf[j * stride + d]. repeatedly picks the next prefix token (j, out[j])
   with highest cumulative confidence prod_{t<=d} conf[j * stride + t]; ties break deterministically by smaller depth,
   then smaller lane index. NaN or out-of-[0,1] confidences fail closed for that lane's suffix. */
static inline uint32_t draft_rank_alloc(uint32_t n, const int *avail, const int *cap, const float *conf,
                                        uint32_t stride, uint32_t budget, int *out)
{
  return draft_rank_walk(n, avail, cap, conf, stride, budget, out, NULL, 0, NULL);
}

/* the budget, at most the one given, whose drafts raise the round's expected tokens per unit of time the most: rows are
   the round's before its drafts (each lane's own token, and forced ones), each a token. equal: the fewer rows */
static inline uint32_t draft_width_budget(const DraftWidths *w, uint32_t n, uint32_t rows, const int *avail,
                                          const int *cap, const float *conf, uint32_t stride, uint32_t budget)
{
  if (!w || !w->n || w->n > DRAFT_WIDTHS_MAX || !w->step || !n || n > DRAFT_RANK_MAX_LANES)
    return budget;
  int out[DRAFT_RANK_MAX_LANES];
  uint32_t best = 0;
  (void)draft_rank_walk(n, avail, cap, conf, stride, budget, out, w, rows, &best);
  return best;
}

/* deterministic cumulative confidence floor by lane count & expert cache residency (zero timing dependence):
   - S=1: untouched (base) when whole or near-resident (resident_frac >= 0.50: whole models, evo-1214-s, evo-1214);
     under heavy NVMe streaming (resident_frac < 0.50, e.g. 502 GB lossless DeepSeek-1214 at ~0.34 residency),
     rejected drafts trigger cold SSD expert reads (18.8 MB/expert); measured peak on real lossless coding session
     is 0.45 (+11.9%: 10.81 vs 9.66 t/s at 0.10, 10.28 at 0.35, 10.29 at 0.55). <=0 or NaN fails safe to base.
   - S>=2: as active lanes grow, baseline throughput R rises so marginal break-even probability p* = R * dT rises.
     measured peaks (real A1 prompts, seed 1):
     - whole (resident MoE): Q4x S=8 peaks at 0.30 (110.8 vs 108.9 at 0.10, 108.8 at 0.40); Hy4 (0.45) and
       Ink2 Mini (0.50) family floors already sit above 0.30.
     - streamed (!whole, 7 GB/s SSD): rejected drafts trigger cold SSD expert reads; DS4 S=2 peaks at 0.55
       (35.8 vs 33.9 at 0.10, 35.3 at 0.70), DS4 S=8 peaks at 0.70 (56.9 vs 48.8 at 0.10, 56.4 at 0.60),
       Ink2 Small S=4 improves through 0.70 (21.8 vs 21.4 at 0.50). */
#define DRAFT_HEAVY_STREAM_FRAC 0.50f
#define DRAFT_HEAVY_STREAM_CUM_MIN 0.45f
/* B=16 whole-resident drafters (Muse-Glimmer DFlash-2): S=1 (16 rows) and S=2 (~14 rows at 1e-3) fit inside a single
   16-row WMMA tile; on unified APUs (!discrete), S=3..4 fill a single BN=32 tile at 1e-3 (+6.0% S=4 steady), whereas
   discrete GPUs (CUDA / RTX 5090) peak at 0.30 for S=3..8 (avoids doubling verify rows past cheap width at S=4);
   S>=9 peak at 0.15 on both (+10.4% Strix Halo, +5.6% steady / +6.5% clean Blackwell) */
#define DRAFT_WMMA_BLOCK_MIN 15u
#define DRAFT_WMMA_S4_CUM_MIN 0.001f
#define DRAFT_WMMA_S16_CUM_MIN 0.15f

static inline float draft_lane_cum_min(uint32_t lanes, bool whole, float resident_frac, float base)
{
  float floor_ = base;
  if (lanes <= 1)
  {
    if (!whole && resident_frac > 0.0f && resident_frac < DRAFT_HEAVY_STREAM_FRAC)
      floor_ = DRAFT_HEAVY_STREAM_CUM_MIN;
  }
  else
    floor_ = whole ? 0.30f : (lanes < 4 ? 0.55f : 0.70f);
  return floor_ > base ? floor_ : base;
}

static inline float draft_lane_cum_min_for(uint32_t lanes, uint32_t block, bool whole, bool discrete,
                                           float resident_frac, float base)
{
  if (block >= DRAFT_WMMA_BLOCK_MIN && whole)
  {
    if (lanes <= 1)
      return 0.0f;
    if (lanes <= (discrete ? 2u : 4u))
      return DRAFT_WMMA_S4_CUM_MIN;
    if (lanes >= 9)
      return DRAFT_WMMA_S16_CUM_MIN;
  }
  return draft_lane_cum_min(lanes, whole, resident_frac, base);
}

#endif
