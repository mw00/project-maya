/* SPDX-License-Identifier: MIT */
/* the KV pool's scheduler (ported from osmos's kv_sched.c / round_plan.c): who is admitted, how much of a prompt is
   read, who gives pages back when answers need them. pure host arithmetic over what the serve loop holds. */
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace glimmer
{

/* times a shorter waiting request goes ahead of one the pool has no room for yet */
constexpr uint32_t kBackfillStreakMax = 4;

struct KvLane
{
  bool reading;    /* its prompt not all read yet; else answering */
  uint32_t pos;    /* positions held */
  uint32_t prompt; /* its whole prompt's tokens */
  uint32_t pages;  /* pages held */
  uint64_t age;    /* its admission's number: the youngest has the most */
};

struct KvPlan
{
  uint32_t total;       /* the pool's pages (0: no pool, everything fits) */
  uint32_t page_tokens;
  std::vector<KvLane> lanes;

  uint32_t free_pages() const;
  uint32_t answering() const;
};

/* whether a prompt can ever be held: its tokens and its answer's first */
bool kv_prompt_fits_pool(const KvPlan &p, uint32_t prompt);

/* the waiting request to admit next (their prompts, in arrival order), -1 none: the first, or while it does not fit a
   later one that does, at most kBackfillStreakMax in a row. room is kept for the prompts being read and one page for
   every answering lane */
int kv_pick_waiting(const KvPlan &p, const std::vector<uint32_t> &prompts, uint32_t &streak);

/* tokens of a reading lane's next piece, at most `want`, that fit beside `taken` pages already promised to this step
   and the answering lanes' reserve; 0: it waits */
uint32_t kv_piece(const KvPlan &p, const KvLane &l, uint32_t want, uint32_t taken);

/* pages a lane takes to hold `tokens` more */
uint32_t kv_need(const KvPlan &p, const KvLane &l, uint32_t tokens);

/* before a round (one token an answering lane), or a step no reading lane can take: the lane that gives its pages
   back, -1 when there is room. a reading lane goes back to the queue and loses nothing; an answering one is refused,
   only when no lane reads. the youngest first */
int kv_pick_victim(const KvPlan &p);

/* drafts a lane (take[i] beside lanes[i]) cut to the free pages past every answering lane's own token, the least
   likely first; conf: take's confidences, `stride` a lane */
void kv_trim_drafts(const KvPlan &p, const float *conf, uint32_t stride, uint32_t *take);

} // namespace glimmer
