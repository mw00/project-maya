/* SPDX-License-Identifier: MIT */
#include "gl_rt_c.h"
/* glimmer/gpu/step_common.h: shared step validation, KV reservation, kept-logits/greedy helpers, and monotonic clock */
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#endif

#include "step_common.h"
#include "kv_pool_gpu.h"

double gl_now_s(void)
{
#if defined(_WIN32)
  LARGE_INTEGER freq, now;
  QueryPerformanceFrequency(&freq);
  QueryPerformanceCounter(&now);
  return freq.QuadPart > 0 ? (double)now.QuadPart / (double)freq.QuadPart : 0.0;
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
}

bool step_validate_and_reserve(const StepRunIn *in, uint32_t runs, uint32_t max_runs, const void *expected_owner,
                               const int32_t *tokens, int32_t vocab, uint32_t max_tokens, uint32_t max_ctx,
                               uint32_t logit_rows, uint32_t keep_from, bool honor_prompt, StepExtraCheck extra_check,
                               void *extra_ctx, KvPool *kv_pool, void *stream, bool *kv_full, int32_t *slot_out,
                               StepPlan *plan_out, char err[GL_ERR_CAP])
{
  if (kv_full)
    *kv_full = false;
  if (!in || !tokens || !runs || runs > max_runs || runs > STEP_COMMON_MAX_RUNS || !plan_out)
    return gl_fail(err, "no forward, sequences or tokens, or runs out of range");
  uint32_t n = 0, kept = 0;
  for (uint32_t r = 0; r < runs; r++)
  {
    if (!in[r].seq || in[r].owner != expected_owner || !in[r].len)
      return gl_fail(err, "a run of no sequence, of another forward, or of no tokens");
    if (in[r].broken)
      return gl_fail(err, "a sequence after a failed step: load it, or make another");
    for (uint32_t k = 0; k < r; k++)
      if (in[k].seq == in[r].seq)
        return gl_fail(err, "a sequence twice in one step");
    if ((uint64_t)n + in[r].len > max_tokens || (uint64_t)in[r].pos + in[r].len > max_ctx)
      return gl_fail(err, "the tokens past the forward's step, or a sequence past its context");
    plan_out->off[r] = n;
    for (uint32_t t = 0; t < in[r].len; t++)
    {
      const bool keep =
          n + t >= keep_from && (!honor_prompt || !in[r].prompt_end || (uint64_t)in[r].pos + t + 1u >= in[r].prompt_end);
      kept += keep;
    }
    n += in[r].len;
  }
  if (kept > logit_rows)
    return gl_fail(err, "a step's kept rows past the logits' (logit_rows)");
  if (extra_check && !extra_check(extra_ctx, n, kept, err))
    return false;
  for (uint32_t i = 0; i < n; i++)
    if (tokens[i] < 0 || tokens[i] >= vocab)
      return gl_fail(err, "a token outside the vocabulary");
  if (kv_pool)
  {
    KvSeqPages *sp[STEP_COMMON_MAX_RUNS];
    uint64_t need[STEP_COMMON_MAX_RUNS];
    bool need_reserve = false;
    for (uint32_t r = 0; r < runs; r++)
    {
      sp[r] = in[r].kv;
      need[r] = (uint64_t)in[r].pos + in[r].len;
      if (kv_pages_for(need[r], KV_PAGE_TOKENS) > sp[r]->n_pages)
        need_reserve = true;
    }
    if (need_reserve && !kv_pool_reserve_gpu(kv_pool, sp, need, runs, stream, kv_full, err))
      return false;
  }
  if (slot_out)
  {
    uint32_t kslot = 0;
    for (uint32_t r = 0; r < runs; r++)
      for (uint32_t t = 0; t < in[r].len; t++)
      {
        const uint32_t row = plan_out->off[r] + t;
        const bool keep = row >= keep_from &&
                          (!honor_prompt || !in[r].prompt_end || (uint64_t)in[r].pos + t + 1u >= in[r].prompt_end);
        slot_out[row] = keep ? (int32_t)(kslot++) : -1;
      }
  }
  plan_out->n_tokens = n;
  plan_out->kept = kept;
  return true;
}

bool kept_greedy_err(const KeptView *k, uint32_t row0, uint32_t rows, int32_t *ids, char err[GL_ERR_CAP])
{
  gl_clear(err);
  const char *why = kept_greedy(k, row0, rows, ids);
  return !why || gl_fail(err, "%s", why);
}

bool kept_ensure_pin_logits(GpuBufs *bufs, GlLedger *l, float **pin_logits, uint64_t *fixed_bytes,
                            uint32_t logit_rows, uint32_t vocab, char err[GL_ERR_CAP])
{
  if (*pin_logits)
    return true;
  const uint64_t before = bufs->bytes;
  if (!gpu_bufs_host(bufs, l, pin_logits, (uint64_t)logit_rows * (uint64_t)vocab * sizeof(float)))
    return gpu_fail_alloc(l, err, "out of memory (the logits' pinned buffer)");
  if (fixed_bytes)
    *fixed_bytes += bufs->bytes - before;
  return true;
}

bool kept_copy_host_logits(float *pin_logits, const float *dev_logits, uint32_t rows, uint32_t vocab,
                           char err[GL_ERR_CAP])
{
  return gl_rt_memcpy(pin_logits, dev_logits, (uint64_t)rows * (uint64_t)vocab * sizeof(float), GL_MEMCPY_D2H) ||
         gl_fail(err, "a GPU call failed (the logits' copy)");
}
