/* SPDX-License-Identifier: MIT */
// a row's greatest logit and its softmax probability by one block of NT threads (q4x_mtp.hip, bands.hip): a thread's
// logits strided, the greatest (the lowest index among equals), then exp(x - max) summed a thread and by the block's tree
#pragma once
#include <climits>
#include <cmath>

#include "block.h"

namespace top {

// the index (-1: no logit above -inf); *p the probability when `with_p`, every thread's
template <int NT>
__device__ inline int row(const float* l, uint32_t n, bool with_p, float* p, float* lds, int* ldi) {
  float bv = -INFINITY;
  int bi = INT_MAX;
  for (uint32_t i = threadIdx.x; i < n; i += NT)
    if (l[i] > bv) bv = l[i], bi = (int) i;
  const int best = block_argmax<NT>(&bv, bi, lds, ldi);
  const int out = best == INT_MAX ? -1 : best;
  if (!with_p) return out;
  float sum = 0;
  for (uint32_t i = threadIdx.x; i < n; i += NT) {
    const float li = l[i];
    sum += li == -INFINITY ? 0.0f : expf(li - bv);
  }
  sum = block_sum<NT>(sum, lds);
  *p = (out < 0 && sum == 0.0f) ? 0.0f : 1.0f / sum;
  return out;
}

}  // namespace top
