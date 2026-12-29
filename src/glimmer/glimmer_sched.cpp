/* SPDX-License-Identifier: MIT */
#include "glimmer_sched.h"

#include <algorithm>

#include "core/kv_pool.h"

namespace glimmer
{

namespace
{

/* pages the prompts being read still take, each with its answer's first token */
uint32_t promised(const KvPlan &p)
{
  uint32_t sum = 0;
  for (const KvLane &l : p.lanes)
    if (l.reading)
      sum += kv_need(p, l, l.prompt - l.pos + 1u);
  return sum;
}

bool admits(const KvPlan &p, uint32_t prompt)
{
  if (!p.total)
    return true;
  const uint64_t want = (uint64_t)kv_pages_for((uint64_t)prompt + 1u, p.page_tokens) + promised(p) + p.answering();
  return want <= p.free_pages();
}

} // namespace

uint32_t KvPlan::free_pages() const
{
  uint32_t used = 0;
  for (const KvLane &l : lanes)
    used += l.pages;
  return total > used ? total - used : 0u;
}

uint32_t KvPlan::answering() const
{
  uint32_t n = 0;
  for (const KvLane &l : lanes)
    n += !l.reading;
  return n;
}

uint32_t kv_need(const KvPlan &p, const KvLane &l, uint32_t tokens)
{
  const uint32_t want = kv_pages_for((uint64_t)l.pos + tokens, p.page_tokens);
  return want > l.pages ? want - l.pages : 0u;
}

bool kv_prompt_fits_pool(const KvPlan &p, uint32_t prompt)
{
  return !p.total || kv_pages_for((uint64_t)prompt + 1u, p.page_tokens) <= p.total;
}

int kv_pick_waiting(const KvPlan &p, const std::vector<uint32_t> &prompts, uint32_t &streak)
{
  if (prompts.empty())
    return -1;
  if (admits(p, prompts[0]))
    return streak = 0, 0;
  if (streak >= kBackfillStreakMax)
    return -1;
  for (size_t i = 1; i < prompts.size(); i++)
    if (admits(p, prompts[i]))
      return streak++, (int)i;
  return -1;
}

uint32_t kv_piece(const KvPlan &p, const KvLane &l, uint32_t want, uint32_t taken)
{
  if (!p.total)
    return want;
  const uint32_t kept = p.answering() + taken, room = p.free_pages();
  const uint64_t end = (uint64_t)(l.pages + (room > kept ? room - kept : 0u)) * p.page_tokens;
  return end > l.pos ? (uint32_t)std::min<uint64_t>(want, end - l.pos) : 0u;
}

int kv_pick_victim(const KvPlan &p)
{
  if (!p.total)
    return -1;
  uint32_t need = 0;
  bool reads = false, moves = false, reader_pages = false;
  for (const KvLane &l : p.lanes)
  {
    if (!l.reading)
      need += kv_need(p, l, 1u);
    else
      reads = true, moves |= kv_piece(p, l, 1u, 0u) > 0u, reader_pages |= l.pages > 0u;
  }
  if (need <= p.free_pages() && (p.answering() || !reads || moves))
    return -1;
  int v = -1;
  for (size_t i = 0; i < p.lanes.size(); i++)
    if (p.lanes[i].reading == reader_pages && p.lanes[i].pages &&
        (v < 0 || p.lanes[i].age > p.lanes[(size_t)v].age))
      v = (int)i;
  return v;
}

void kv_trim_drafts(const KvPlan &p, const float *conf, uint32_t stride, uint32_t *take)
{
  if (!p.total)
    return;
  uint32_t own = 0, all = 0;
  for (size_t i = 0; i < p.lanes.size(); i++)
    if (!p.lanes[i].reading)
      own += kv_need(p, p.lanes[i], 1u), all += kv_need(p, p.lanes[i], 1u + take[i]);
  const uint32_t room = p.free_pages();
  while (all > room && all > own)
  {
    int worst = -1;
    float least = 2.0f;
    for (size_t i = 0; i < p.lanes.size(); i++)
    {
      if (p.lanes[i].reading || kv_need(p, p.lanes[i], 1u + take[i]) == kv_need(p, p.lanes[i], 1u))
        continue;
      float c = 1.0f;
      for (uint32_t d = 0; d < take[i]; d++)
      {
        const float q = conf[i * stride + d];
        c = q >= 0.0f && q <= 1.0f ? c * q : 0.0f;
      }
      if (c <= least)
        worst = (int)i, least = c;
    }
    if (worst < 0)
      break;
    const KvLane &l = p.lanes[(size_t)worst];
    const uint64_t end = (uint64_t)(l.pages + kv_need(p, l, 1u + take[worst]) - 1u) * p.page_tokens;
    take[worst] = end > (uint64_t)l.pos + 1u ? (uint32_t)(end - l.pos - 1u) : 0u;
    all--;
  }
}

} // namespace glimmer
