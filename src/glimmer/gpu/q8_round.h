/* SPDX-License-Identifier: MIT */
// Unified NaN-safe Q8_0 block-32 rounding (kernels/lane.h's contract) shared across q8.h, route.hip, ops.hip,
// ops_hc.hip, and q4x_moe.hip. Finite/Inf inputs match lane_q8_round/scale 0-ULP; any NaN in a 32-value block sets
// d = NaN and zeroes q[0..31] so NaNs propagate loudly instead of being swallowed by fmaxf.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "lane.h"

namespace q8r {

static_assert(LANE_Q8_VALUES == 32, "one 32-lane wave per Q8_0 block");

// Round one 32-value block across a full 32-lane wave (lane i holds value i) into q_blk[0..31] and *d_blk.
__device__ inline void wave_round(float v, int lane, int8_t* q_blk, float* d_blk) {
  const bool has_nan = gl_any(isnan(v));
  if (has_nan) {
    q_blk[lane] = 0;
    if (lane == 0) *d_blk = __builtin_nanf("");
    return;
  }
  float a = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, gl_shfl_xor(a, o, 32));
  q_blk[lane] = (int8_t) lane_q8_round(v, lane_q8_inv(a));
  if (lane == 0) *d_blk = lane_q8_scale(a);
}

// Round four 32-value blocks across a full 32-lane wave where 8 consecutive lanes hold 8 * float4 = 32 contiguous floats.
// All 32 lanes must enter unconditionally (CUDA warp-sync safe); inactive lanes pass active == false and ov == 0.
__device__ inline void vec4_round(float4 ov, bool active, int lane, uint32_t* xq_at, float* xqd_at) {
  const uint32_t group = (uint32_t) (lane >> 3);
  const bool lane_nan = active && (isnan(ov.x) || isnan(ov.y) || isnan(ov.z) || isnan(ov.w));
  const uint32_t nan_mask = (uint32_t) gl_ballot(lane_nan);
  const bool has_nan = ((nan_mask >> (group * 8u)) & 0xFFu) != 0u;
  float a = active ? fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w))) : 0.0f;
  a = fmaxf(a, gl_shfl_xor(a, 4, 8));
  a = fmaxf(a, gl_shfl_xor(a, 2, 8));
  a = fmaxf(a, gl_shfl_xor(a, 1, 8));
  if (!active) return;
  if (has_nan) {
    *xq_at = 0u;
    if ((lane & 7) == 0) *xqd_at = __builtin_nanf("");
    return;
  }
  const float inv = lane_q8_inv(a);
  *xq_at = ((uint32_t) (uint8_t) (int8_t) lane_q8_round(ov.x, inv)) |
           ((uint32_t) (uint8_t) (int8_t) lane_q8_round(ov.y, inv) << 8) |
           ((uint32_t) (uint8_t) (int8_t) lane_q8_round(ov.z, inv) << 16) |
           ((uint32_t) (uint8_t) (int8_t) lane_q8_round(ov.w, inv) << 24);
  if ((lane & 7) == 0) *xqd_at = lane_q8_scale(a);
}

}  // namespace q8r
