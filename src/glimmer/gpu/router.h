/* SPDX-License-Identifier: MIT */
#pragma once
#include "port.h"
// a token's routed picks (ops_router_scored, and ink2's moe_prep): its scores over the block's threads, then the k
// greatest of score + bias by the block's first wave alone (block.h's wave_pick: the larger, ties to the lower
// expert - the serial scan's picks), their weights - shared by every caller, so a token's picks the same bits however
// it is launched. every thread of the block calls it (its barrier); sc and keys the block's LDS (n_exp floats each)
#include <cstdint>

#include "block.h"
extern "C" {
#include "ops.h"
}

namespace router {
constexpr float kRouteEps = 1e-20f;  // upstream DeepSeek/Inkling router denominator floor (sum + 1e-20f)
constexpr uint32_t kLane = OPS_MAX_EXPERTS / 32;  // a lane's experts at most
template <int Score, int R = (int) kLane>
__device__ inline void token(const float* logits, const float* bias, uint32_t n_exp, uint32_t k, float scale,
                             uint32_t t, uint32_t threads, float* sc, float* keys, int32_t* idx, float* w,
                             int32_t* idx_lds) {
  for (uint32_t e = threadIdx.x; e < n_exp; e += threads) {
    const float l = logits[(uint64_t) t * n_exp + e];
    if constexpr (Score == OPS_SCORE_SIGMOID_LOGIT_BIAS) {
      keys[e] = pick_key(l + bias[e]);
    } else {
      const float sv = (Score == OPS_SCORE_SIGMOID) ? sigmoid(l) : sqrtf(softplus(l));
      sc[e] = sv;
      keys[e] = pick_key(sv + bias[e]);
    }
  }
  __syncthreads();
  if (threadIdx.x < 32u) {
    const uint32_t lane = threadIdx.x;
    float key[R];
#pragma unroll
    for (int r = 0; r < R; r++) key[r] = lane + 32u * (uint32_t) r < n_exp ? keys[lane + 32u * (uint32_t) r] : 0.0f;
    uint32_t taken = 0;
    float sum = 0.0f;
    for (uint32_t s = 0; s < k; s++) {
      float best;
      const int32_t ps = wave_pick<R>(key, n_exp, &taken, &best);
      if (!lane) {
        if (idx) idx[t * k + s] = ps;
        if (idx_lds) idx_lds[t * k + s] = ps;
        if (w) {
          float wv = 0.0f;
          if ((uint32_t) ps < n_exp) {
            if constexpr (Score == OPS_SCORE_SIGMOID_LOGIT_BIAS)
              wv = sigmoid(logits[(uint64_t) t * n_exp + (uint32_t) ps]);
            else
              wv = sc[(uint32_t) ps];
          }
          w[t * k + s] = wv;
          sum += wv;
        }
      }
    }
    if (!lane && w) {
      const float denom = sum + kRouteEps;
      for (uint32_t s = 0; s < k; s++) w[t * k + s] = w[t * k + s] / denom * scale;
    }
  }
}

// the same picks by one wave alone, its token's: a lane's experts' keys in registers (lane + 32 r - the layout
// wave_pick reads); winner scores are evaluated directly from logits[t * n_exp + ps] in lane 0 (eliminating the sc[R]
// array and 16-reg stack spills while staying 0-ULP bit-identical to token()).
template <int Score, int R>
__device__ inline void token_wave(const float* logits, const float* bias, uint32_t n_exp, uint32_t k, float scale,
                                  uint32_t t, int32_t* idx, float* w, int32_t* idx_lds, float* w_lds = nullptr) {
  const uint32_t lane = threadIdx.x % 32;
  float* w_dst = w_lds ? w_lds : w;
#if defined(__CUDACC__)
  if constexpr (R > 16) {
    uint32_t taken = 0;
    float sum = 0.0f;
    for (uint32_t s = 0; s < k; s++) {
      float bv = -INFINITY;
      int bi = kPickNone;
      for (int r = 0; r < R; r++) {
        const uint32_t e = lane + 32u * (uint32_t) r;
        if (e < n_exp && !((taken >> r) & 1u)) {
          const float l = logits[(uint64_t) t * n_exp + e];
          float kv;
          if constexpr (Score == OPS_SCORE_SIGMOID_LOGIT_BIAS)
            kv = pick_key(l + bias[e]);
          else {
            const float sv = (Score == OPS_SCORE_SIGMOID) ? sigmoid(l) : sqrtf(softplus(l));
            kv = pick_key(sv + bias[e]);
          }
          if (bi == kPickNone || kv > bv) bv = kv, bi = (int) e;
        }
      }
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = gl_shfl_xor(bv, o, 32);
        const int oi = gl_shfl_xor(bi, o, 32);
        if (oi != kPickNone && (bi == kPickNone || ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi;
      }
      if (bi != kPickNone && (uint32_t) bi % 32 == lane) taken |= 1u << ((uint32_t) bi / 32);
      const int32_t ps = bi;
      if (!lane) {
        if (idx) idx[t * k + s] = ps;
        if (idx_lds) idx_lds[t * k + s] = ps;
        if (w_dst) {
          float wv = 0.0f;
          if ((uint32_t) ps < n_exp) {
            const float lw = logits[(uint64_t) t * n_exp + (uint32_t) ps];
            wv = (Score == OPS_SCORE_SIGMOID || Score == OPS_SCORE_SIGMOID_LOGIT_BIAS) ? sigmoid(lw)
                                                                                       : sqrtf(softplus(lw));
          }
          w_dst[t * k + s] = wv;
          sum += wv;
        }
      }
    }
    if (lane || !w_dst) return;
    const float denom = sum + kRouteEps;
    for (uint32_t s = 0; s < k; s++) {
      const float ws = w_dst[t * k + s] / denom * scale;
      if (w) w[t * k + s] = ws;
      if (w_lds) w_lds[t * k + s] = ws;
    }
    return;
  }
#endif
  float key[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    const uint32_t e = lane + 32u * (uint32_t) r;
    const float l = e < n_exp ? logits[(uint64_t) t * n_exp + e] : 0.0f;
    if constexpr (Score == OPS_SCORE_SIGMOID_LOGIT_BIAS) {
      key[r] = e < n_exp ? pick_key(l + bias[e]) : 0.0f;
    } else {
      const float sv = (Score == OPS_SCORE_SIGMOID) ? sigmoid(l) : sqrtf(softplus(l));
      key[r] = e < n_exp ? pick_key(sv + bias[e]) : 0.0f;
    }
  }
  uint32_t taken = 0;
  float sum = 0.0f;
  for (uint32_t s = 0; s < k; s++) {
    float best;
    const int32_t ps = wave_pick<R>(key, n_exp, &taken, &best);
    if (!lane) {
      if (idx) idx[t * k + s] = ps;
      if (idx_lds) idx_lds[t * k + s] = ps;
      if (w_dst) {
        float wv = 0.0f;
        if ((uint32_t) ps < n_exp) {
          const float lw = logits[(uint64_t) t * n_exp + (uint32_t) ps];
          wv = (Score == OPS_SCORE_SIGMOID || Score == OPS_SCORE_SIGMOID_LOGIT_BIAS) ? sigmoid(lw) : sqrtf(softplus(lw));
        }
        w_dst[t * k + s] = wv;
        sum += wv;
      }
    }
  }
  if (lane || !w_dst) return;
  const float denom = sum + kRouteEps;
  for (uint32_t s = 0; s < k; s++) {
    const float ws = w_dst[t * k + s] / denom * scale;
    if (w) w[t * k + s] = ws;
    if (w_lds) w_lds[t * k + s] = ws;
  }
}

// Block-parallel small-batch (n * n_exp <= cap, e.g. 4096) scored routing over 1024 threads (0-ULP identical to
// token_wave): all 1024 threads evaluate sigmoid()/sqrt(softplus()) in parallel (1..4/thread instead of 16..32 in a
// single wave), then wave t picks top-k from keys_s[t * n_exp ..].
template <int Score, int R>
__device__ inline void tokens_parallel(const float* logits, const float* bias, uint32_t n, uint32_t n_exp, uint32_t k,
                                       float scale, float* keys_s, int32_t* idx, float* w, int32_t* idx_lds,
                                       float* w_lds) {
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t tot = n * n_exp;
  for (uint32_t i = tid; i < tot; i += 1024u) {
    const uint32_t e = i % n_exp;
    const float l = logits[i];
    const float sv = (Score == OPS_SCORE_SIGMOID) ? sigmoid(l) : sqrtf(softplus(l));
    keys_s[i] = pick_key(sv + bias[e]);
  }
  __syncthreads();
  if (wave < n) {
    const uint32_t t = wave;
    float* w_dst = w_lds ? w_lds : w;
    const float* kt = keys_s + (uint64_t) t * n_exp;
#if defined(__CUDACC__)
    if constexpr (R > 16) {
      uint32_t taken = 0;
      float sum = 0.0f;
      for (uint32_t s = 0; s < k; s++) {
        float bv = -INFINITY;
        int bi = kPickNone;
        for (int r = 0; r < R; r++) {
          const uint32_t e = lane + 32u * (uint32_t) r;
          if (e < n_exp && !((taken >> r) & 1u)) {
            const float kv = kt[e];
            if (bi == kPickNone || kv > bv) bv = kv, bi = (int) e;
          }
        }
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = gl_shfl_xor(bv, o, 32);
          const int oi = gl_shfl_xor(bi, o, 32);
          if (oi != kPickNone && (bi == kPickNone || ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi;
        }
        if (bi != kPickNone && (uint32_t) bi % 32 == lane) taken |= 1u << ((uint32_t) bi / 32);
        const int32_t ps = bi;
        if (!lane) {
          if (idx) idx[t * k + s] = ps;
          if (idx_lds) idx_lds[t * k + s] = ps;
          if (w_dst) {
            float wv = 0.0f;
            if ((uint32_t) ps < n_exp) {
              const float lw = logits[(uint64_t) t * n_exp + (uint32_t) ps];
              wv = (Score == OPS_SCORE_SIGMOID) ? sigmoid(lw) : sqrtf(softplus(lw));
            }
            w_dst[t * k + s] = wv;
            sum += wv;
          }
        }
      }
      if (!lane && w_dst) {
        const float denom = sum + kRouteEps;
        for (uint32_t s = 0; s < k; s++) {
          const float ws = w_dst[t * k + s] / denom * scale;
          if (w) w[t * k + s] = ws;
          if (w_lds) w_lds[t * k + s] = ws;
        }
      }
      return;
    }
#endif
    float key[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      const uint32_t e = lane + 32u * (uint32_t) r;
      key[r] = e < n_exp ? kt[e] : 0.0f;
    }
    uint32_t taken = 0;
    float sum = 0.0f;
    for (uint32_t s = 0; s < k; s++) {
      float best;
      const int32_t ps = wave_pick<R>(key, n_exp, &taken, &best);
      if (!lane) {
        if (idx) idx[t * k + s] = ps;
        if (idx_lds) idx_lds[t * k + s] = ps;
        if (w_dst) {
          float wv = 0.0f;
          if ((uint32_t) ps < n_exp) {
            const float lw = logits[(uint64_t) t * n_exp + (uint32_t) ps];
            wv = (Score == OPS_SCORE_SIGMOID) ? sigmoid(lw) : sqrtf(softplus(lw));
          }
          w_dst[t * k + s] = wv;
          sum += wv;
        }
      }
    }
    if (!lane && w_dst) {
      const float denom = sum + kRouteEps;
      for (uint32_t s = 0; s < k; s++) {
        const float ws = w_dst[t * k + s] / denom * scale;
        if (w) w[t * k + s] = ws;
        if (w_lds) w_lds[t * k + s] = ws;
      }
    }
  }
}
}  // namespace router
