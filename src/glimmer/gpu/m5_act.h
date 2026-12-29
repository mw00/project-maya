/* SPDX-License-Identifier: MIT */
// Shared Mistral 5 Clamped Squared-ReLU helper (included by m5_ops.hip and mm_group.h for 0-ULP CPU/GPU consistency)
#pragma once
#include "lane.h"

namespace m5act {

__device__ inline float clamped_relu2(float x, float clamp_scale, float inv_clamp) {
  return lane_clamped_relu2(x, clamp_scale, inv_clamp);
}

}  // namespace m5act
