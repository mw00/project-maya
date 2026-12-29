/* SPDX-License-Identifier: MIT */
// Argmax and deterministic sampling ops (src/glimmer/gpu/ops.h): split from ops.hip.
#include <cmath>
#include "port.h"

#include "block.h"
#include "launch.h"

extern "C" {
#include "ops.h"
}

namespace {

using launches::ok;
using launches::st;

// a row's greatest value's index, the lowest among equals (an order-free choice: any reduction the same), -1 for a
// row with a NaN - the row split in kArgSplit slices, a block each (a vocabulary in one block waits on one block's
// loads): a thread's values strided, the first of its own kept among equals; a thread that met
// a NaN offers (+inf, -1), which block_argmax's rule - the greater, the lower index among equals - carries to the top
constexpr int kArgSplit = 64, kArgThreads = 256;
constexpr int kArgNone = INT32_MAX;  // a thread, or a slice, with no value: after every index among equals
__global__ __launch_bounds__(kArgThreads) void argmax_part_kernel(const float* x, uint32_t stride, uint32_t n,
                                                                  float* pv, int* pi) {
  __shared__ float lds[kArgThreads];
  __shared__ int ldi[kArgThreads];
  const float* row = x + (uint64_t) blockIdx.x * stride;
  const uint32_t per = (n + kArgSplit - 1) / kArgSplit, lo = blockIdx.y * per, hi = lo + per < n ? lo + per : n;
  float bv = -INFINITY;
  int bi = kArgNone;
  bool nan = false;
  for (uint32_t i = lo + threadIdx.x; i < hi; i += kArgThreads) {
    const float c = row[i];
    if (c != c) nan = true;
    else if (bi == kArgNone || c > bv) bv = c, bi = (int) i;  // (i ascends a thread: equals keep the lower)
  }
  if (nan) bv = INFINITY, bi = -1;
  const int best = block_argmax<kArgThreads>(&bv, bi, lds, ldi);
  if (!threadIdx.x) pv[blockIdx.x * kArgSplit + blockIdx.y] = bv, pi[blockIdx.x * kArgSplit + blockIdx.y] = best;
}

// a row's slices' bests merged by the same rule: its index (a slice's -1 the row's)
__global__ __launch_bounds__(kArgSplit) void argmax_merge_kernel(const float* pv, const int* pi, int32_t* out) {
  __shared__ float lds[kArgSplit];
  __shared__ int ldi[kArgSplit];
  float v = pv[blockIdx.x * kArgSplit + threadIdx.x];
  const int best = block_argmax<kArgSplit>(&v, pi[blockIdx.x * kArgSplit + threadIdx.x], lds, ldi);
  if (!threadIdx.x) out[blockIdx.x] = best;
}

__device__ inline void merge_top2(float& v1, int& i1, float& s1, float v2, int i2, float s2) {
  if (i1 == -1 || i2 == -1) {
    v1 = INFINITY, i1 = -1, s1 = -INFINITY;
    return;
  }
  if (i2 == kArgNone) return;
  if (i1 == kArgNone) {
    v1 = v2, i1 = i2, s1 = s2;
    return;
  }
  if (v2 > v1 || (v2 == v1 && i2 < i1)) {
    s1 = fmaxf(s2, v1);
    v1 = v2, i1 = i2;
  } else {
    s1 = fmaxf(s1, v2);
  }
}

template <int NT>
__device__ inline int block_argmax_top2(float* v, int i, float* s, float* ldv, int* ldi, float* lds) {
  ldv[threadIdx.x] = *v, ldi[threadIdx.x] = i, lds[threadIdx.x] = *s;
  __syncthreads();
  for (int step = NT / 2; step > 0; step >>= 1) {
    if (threadIdx.x < (uint32_t) step) {
      float av = ldv[threadIdx.x], as = lds[threadIdx.x];
      int ai = ldi[threadIdx.x];
      merge_top2(av, ai, as, ldv[threadIdx.x + step], ldi[threadIdx.x + step], lds[threadIdx.x + step]);
      ldv[threadIdx.x] = av, ldi[threadIdx.x] = ai, lds[threadIdx.x] = as;
    }
    __syncthreads();
  }
  *v = ldv[0], *s = lds[0];
  const int r = ldi[0];
  __syncthreads();
  return r;
}

__global__ __launch_bounds__(kArgThreads) void argmax_add_margin_part_kernel(const float* x, uint32_t stride,
                                                                             const float* a, uint32_t a_stride,
                                                                             uint32_t n, float* pv, int* pi,
                                                                             float* ps) {
  __shared__ float ldv[kArgThreads], lds[kArgThreads];
  __shared__ int ldi[kArgThreads];
  const float* row = x + (uint64_t) blockIdx.x * stride;
  const float* add_row = a + (uint64_t) blockIdx.x * a_stride;
  const uint32_t per = (n + kArgSplit - 1) / kArgSplit, lo = blockIdx.y * per, hi = lo + per < n ? lo + per : n;
  float bv = -INFINITY, sv = -INFINITY;
  int bi = kArgNone;
  bool nan = false;
  for (uint32_t i = lo + threadIdx.x; i < hi; i += kArgThreads) {
    const float c = row[i] + add_row[i];
    if (c != c) nan = true;
    else if (bi == kArgNone || c > bv) sv = bv, bv = c, bi = (int) i;
    else if (c > sv) sv = c;
  }
  if (nan) bv = INFINITY, bi = -1, sv = -INFINITY;
  const int best = block_argmax_top2<kArgThreads>(&bv, bi, &sv, ldv, ldi, lds);
  if (!threadIdx.x) {
    const uint32_t idx = blockIdx.x * kArgSplit + blockIdx.y;
    pv[idx] = bv, pi[idx] = best, ps[idx] = sv;
  }
}

__global__ __launch_bounds__(kArgSplit) void argmax_margin_merge_kernel(const float* pv, const int* pi, const float* ps,
                                                                        int32_t* out, float* margin) {
  __shared__ float ldv[kArgSplit], lds[kArgSplit];
  __shared__ int ldi[kArgSplit];
  const uint32_t idx = blockIdx.x * kArgSplit + threadIdx.x;
  float v = pv[idx], s = ps[idx];
  const int best = block_argmax_top2<kArgSplit>(&v, pi[idx], &s, ldv, ldi, lds);
  if (!threadIdx.x) {
    out[blockIdx.x] = best;
    if (margin) {
      if (best < 0) margin[blockIdx.x] = NAN;
      else if (v == s) margin[blockIdx.x] = 0.0f;
      else if (s == -INFINITY) margin[blockIdx.x] = v == -INFINITY ? 0.0f : INFINITY;
      else margin[blockIdx.x] = v - s;
    }
  }
}

// single-block sampling helper (shared by ops_sample and small-vocab ops_sample_batch): one block per row,
// each thread a contiguous slice in id order, every sum in one fixed order - exact 1024-slice determinism
constexpr int kSampThreads = 1024;
__device__ float samp_sum(float v, float* lds) {
  const int t = threadIdx.x;
  lds[t] = v;
  __syncthreads();
  for (int h = kSampThreads / 2; h > 0; h >>= 1) {
    if (t < h) lds[t] += lds[t + h];
    __syncthreads();
  }
  const float r = lds[0];
  __syncthreads();
  return r;
}

// multi-block + multi-row sampling (ops_sample_batch): exact 1024-slice sum order of sample_kernel (16 slices per
// block x 64 blocks = 1024 slices) spread across all CUs, 3-pass 11+11+10 bit radix select for top_k (canonicalizing
// -0.0f to +0.0f to match x[i] >= tau), and 3-pass 10+10+10 bit uint64 fixed-point mass histogram for top_p < 1.0
constexpr int kSampBlocks = 64;
constexpr int kSampSlices = kSampThreads / kSampBlocks;  // 16 slices per block
constexpr int kSampBlockThreads = 256;
constexpr int kSampBatchMax = 32;
constexpr int kSampLdsMax = 4096;  // 16 KB LDS for coalesced expf (covers vocab <= 262,144)

constexpr uint32_t kHistBins = 2048u;        // 11-bit top-k radix histogram (passes 1 & 2)
constexpr uint32_t kMassHistBins = 1024u;    // 10-bit top-k pass-3 and top-p mass histogram
constexpr uint32_t kPass1Shift = 21u;        // bits [31:21] (11 bits)
constexpr uint32_t kPass2Shift = 10u;        // bits [20:10] (11 bits)
constexpr uint32_t kPass1Mask = 0xFFE00000u; // top 11 bits matched before pass 2
constexpr uint32_t kPass2Mask = 0xFFFFFC00u; // top 22 bits matched before pass 3
constexpr uint32_t kToppPass1Shift = 20u;    // bits [29:20] (10 bits)

struct alignas(16) SampState {
  float m;
  int bad;
  uint32_t prefix;
  uint32_t need;
  uint32_t kb;
  uint32_t tb;
  uint64_t total_mass;
  uint64_t need_mass;
  float block_max[kSampBlocks];
  int block_bad[kSampBlocks];
  float slice_sum[kSampThreads];
  union {
    uint32_t hist[kHistBins];
    unsigned long long mass_hist[kMassHistBins];
  };
};

struct SampU {
  float v[kSampBatchMax];
};

__device__ inline uint32_t samp_to_ord(float v) {
  const float cv = (v == 0.0f) ? 0.0f : v;
  const uint32_t u = __float_as_uint(cv);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ inline float samp_from_ord(uint32_t ord) {
  const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
  return __uint_as_float(u);
}

__device__ inline uint32_t samp_sum_u32(uint32_t v, uint32_t* lds) {
  lds[threadIdx.x] = v;
  __syncthreads();
  for (int h = kSampThreads / 2; h > 0; h >>= 1) {
    if ((int) threadIdx.x < h) lds[threadIdx.x] += lds[threadIdx.x + h];
    __syncthreads();
  }
  const uint32_t r = lds[0];
  __syncthreads();
  return r;
}

__global__ __launch_bounds__(kSampThreads) void sample_batch_small_kernel(const float* x, uint32_t n, uint32_t stride,
                                                                          float temp, float top_p, uint32_t top_k,
                                                                          float min_p, SampU su, int32_t* out) {
  __shared__ union {
    float f[kSampThreads];
    uint32_t u[kSampThreads];
  } lds_u;
  float* lds = lds_u.f;
  __shared__ float pre[kSampThreads + 1];
  __shared__ int bad;
  const uint32_t row_id = blockIdx.x;
  const float* row = x + (uint64_t) row_id * stride;
  const float u = su.v[row_id];
  const int t = threadIdx.x;
  const uint32_t per = (n + kSampThreads - 1) / kSampThreads;
  const uint32_t lo = (uint64_t) t * per < n ? t * per : n, hi = lo + per < n ? lo + per : n;
  if (!t) bad = 0;
  __syncthreads();
  float m = -INFINITY;
  for (uint32_t i = lo; i < hi; i++) {
    const float c = row[i];
    if (!(c < INFINITY)) bad = 1;
    else m = fmaxf(m, c);
  }
  lds[t] = m;
  __syncthreads();
  for (int h = kSampThreads / 2; h > 0; h >>= 1) {
    if (t < h) lds[t] = fmaxf(lds[t], lds[t + h]);
    __syncthreads();
  }
  m = lds[0];
  __syncthreads();
  if (bad || m == -INFINITY) {
    if (!t) out[row_id] = -1;
    return;
  }
  uint32_t kb = min_p > 0.0f ? __float_as_uint(min_p) : 0u;
  if (top_k && top_k < n) {
    uint32_t a = 0x007FFFFFu, b = samp_to_ord(m) + 1u;
    while (b - a > 1) {
      const uint32_t mid = a + (b - a) / 2;
      const float tau = samp_from_ord(mid);
      uint32_t c = 0;
      for (uint32_t i = lo; i < hi; i++) c += row[i] >= tau ? 1u : 0u;
      if (samp_sum_u32(c, lds_u.u) >= top_k) a = mid;
      else b = mid;
    }
    const uint32_t kcut = __float_as_uint(expf((samp_from_ord(a) - m) / temp));
    if (kcut > kb) kb = kcut;
  }
  uint32_t tb = kb;
  if (top_p < 1.0f) {
    const float tk = __uint_as_float(kb);
    float s = 0;
    for (uint32_t i = lo; i < hi; i++) {
      const float v = expf((row[i] - m) / temp);
      if (v >= tk) s += v;
    }
    const float target = top_p * samp_sum(s, lds);
    uint32_t a = kb, b = 0x3F800001u;
    while (b - a > 1) {
      const uint32_t mid = a + (b - a) / 2;
      const float tau = __uint_as_float(mid);
      float k = 0;
      for (uint32_t i = lo; i < hi; i++) {
        const float v = expf((row[i] - m) / temp);
        if (v >= tau) k += v;
      }
      if (samp_sum(k, lds) >= target) a = mid;
      else b = mid;
    }
    tb = a;
  }
  const float tau = __uint_as_float(tb);
  float s = 0;
  for (uint32_t i = lo; i < hi; i++) {
    const float v = expf((row[i] - m) / temp);
    if (v >= tau) s += v;
  }
  lds[t] = s;
  __syncthreads();
  if (!t) {
    float acc = 0;
    pre[0] = 0;
    for (int k = 0; k < kSampThreads; k++) pre[k + 1] = acc += lds[k];
  }
  __syncthreads();
  const float kept = pre[kSampThreads];
  float r = u * kept;
  if (r >= kept) r = nextafterf(kept, 0.0f);
  if (!(pre[t] <= r && r < pre[t + 1])) return;
  float c = pre[t];
  int32_t last = -1;
  for (uint32_t i = lo; i < hi; i++) {
    const float v = expf((row[i] - m) / temp);
    if (v >= tau && v > 0) {
      last = (int32_t) i;
      if ((c += v) > r) {
        out[row_id] = (int32_t) i;
        return;
      }
    }
  }
  out[row_id] = last;
}

__global__ __launch_bounds__(kSampBlockThreads) void samp_max_kernel(const float* x, uint32_t n, uint32_t stride,
                                                                     SampState* st) {
  __shared__ float lm[kSampBlockThreads];
  __shared__ int lb[kSampBlockThreads];
  const uint32_t b = blockIdx.x, r = blockIdx.y;
  const uint32_t per = (n + kSampThreads - 1) / kSampThreads;
  const uint64_t blo64 = (uint64_t) b * kSampSlices * per;
  const uint64_t bhi64 = (uint64_t) (b + 1) * kSampSlices * per;
  const uint32_t blo = blo64 < n ? (uint32_t) blo64 : n;
  const uint32_t bhi = bhi64 < n ? (uint32_t) bhi64 : n;
  const float* row = x + (uint64_t) r * stride;
  float m = -INFINITY;
  int bad = 0;
  for (uint32_t i = blo + threadIdx.x; i < bhi; i += kSampBlockThreads) {
    const float c = row[i];
    if (!(c < INFINITY)) bad = 1;
    else m = fmaxf(m, c);
  }
  const int t = threadIdx.x;
  lm[t] = m, lb[t] = bad;
  __syncthreads();
  for (int h = kSampBlockThreads / 2; h > 0; h >>= 1) {
    if (t < h) lm[t] = fmaxf(lm[t], lm[t + h]), lb[t] |= lb[t + h];
    __syncthreads();
  }
  if (!t) st[r].block_max[b] = lm[0], st[r].block_bad[b] = lb[0];
}

__global__ __launch_bounds__(kSampBlocks) void samp_max_merge_kernel(uint32_t n, uint32_t top_k, float top_p,
                                                                     float min_p, SampState* st) {
  __shared__ float lm[kSampBlocks];
  __shared__ int lb[kSampBlocks];
  const uint32_t r = blockIdx.x;
  const int t = threadIdx.x;
  lm[t] = st[r].block_max[t], lb[t] = st[r].block_bad[t];
  __syncthreads();
  for (int h = kSampBlocks / 2; h > 0; h >>= 1) {
    if (t < h) lm[t] = fmaxf(lm[t], lm[t + h]), lb[t] |= lb[t + h];
    __syncthreads();
  }
  if (!t) {
    const uint32_t mb = min_p > 0.0f ? __float_as_uint(min_p) : 0u;
    st[r].m = lm[0];
    st[r].bad = lb[0] || lm[0] == -INFINITY;
    st[r].prefix = 0;
    st[r].need = top_k;
    st[r].kb = mb;
    st[r].tb = mb;
    st[r].total_mass = 0;
    st[r].need_mass = 0;
  }
  if (top_k && top_k < n) {
    for (uint32_t i = t; i < kHistBins; i += kSampBlocks) st[r].hist[i] = 0;
  } else if (top_p < 1.0f) {
    for (uint32_t i = t; i < kMassHistBins; i += kSampBlocks) st[r].mass_hist[i] = 0;
  }
}

__global__ __launch_bounds__(kSampBlockThreads) void samp_topk_hist_kernel(const float* x, uint32_t n, uint32_t stride,
                                                                           uint32_t shift, uint32_t bins,
                                                                           uint32_t pref_mask, SampState* st) {
  __shared__ uint32_t lh[kHistBins];
  const uint32_t b = blockIdx.x, r = blockIdx.y;
  if (st[r].bad) return;
  for (uint32_t i = threadIdx.x; i < bins; i += kSampBlockThreads) lh[i] = 0;
  __syncthreads();
  const uint32_t per = (n + kSampThreads - 1) / kSampThreads;
  const uint64_t blo64 = (uint64_t) b * kSampSlices * per;
  const uint64_t bhi64 = (uint64_t) (b + 1) * kSampSlices * per;
  const uint32_t blo = blo64 < n ? (uint32_t) blo64 : n;
  const uint32_t bhi = bhi64 < n ? (uint32_t) bhi64 : n;
  const float* row = x + (uint64_t) r * stride;
  const uint32_t prefix = st[r].prefix;
  const uint32_t bin_mask = bins - 1u;
  for (uint32_t i = blo + threadIdx.x; i < bhi; i += kSampBlockThreads) {
    const uint32_t ord = samp_to_ord(row[i]);
    if ((ord & pref_mask) == prefix) atomicAdd(&lh[(ord >> shift) & bin_mask], 1u);
  }
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < bins; i += kSampBlockThreads)
    if (lh[i]) atomicAdd(&st[r].hist[i], lh[i]);
}

__global__ __launch_bounds__(kSampBlockThreads) void samp_topk_pick_kernel(uint32_t shift, uint32_t bins, float temp,
                                                                           float top_p, SampState* st) {
  __shared__ uint32_t gsum[kSampBlockThreads];
  const uint32_t r = blockIdx.x;
  if (st[r].bad) return;
  const uint32_t t = threadIdx.x;
  const uint32_t per_t = bins / kSampBlockThreads;
  uint32_t s = 0;
  for (uint32_t j = 0; j < per_t; j++) s += st[r].hist[t * per_t + j];
  gsum[t] = s;
  __syncthreads();
  if (!t) {
    const uint32_t need = st[r].need;
    uint32_t above = 0;
    int g = kSampBlockThreads - 1;
    for (; g > 0; g--) {
      if (above + gsum[g] >= need) break;
      above += gsum[g];
    }
    uint32_t best = (uint32_t) g * per_t;
    for (int j = (int) per_t - 1; j >= 0; j--) {
      const uint32_t bin = (uint32_t) g * per_t + (uint32_t) j;
      const uint32_t c = st[r].hist[bin];
      if (above + c >= need) {
        best = bin;
        break;
      }
      above += c;
    }
    st[r].prefix |= (best << shift);
    st[r].need = need - above;
    if (shift == 0) {
      const float au = samp_from_ord(st[r].prefix);
      const uint32_t kcut = __float_as_uint(expf((au - st[r].m) / temp));
      if (kcut > st[r].kb) st[r].kb = kcut;
      st[r].tb = st[r].kb;
      st[r].prefix = 0;
    }
  }
  __syncthreads();
  if (shift > 0) {
    for (uint32_t i = t; i < kHistBins; i += kSampBlockThreads) st[r].hist[i] = 0;
  } else if (top_p < 1.0f) {
    for (uint32_t i = t; i < kMassHistBins; i += kSampBlockThreads) st[r].mass_hist[i] = 0;
  }
}

__global__ __launch_bounds__(kSampBlockThreads) void samp_topp_hist_kernel(const float* x, uint32_t n, uint32_t stride,
                                                                           float temp, uint32_t shift,
                                                                           uint32_t pref_mask, double mass_scale,
                                                                           SampState* st) {
  __shared__ unsigned long long lh[kMassHistBins];
  const uint32_t b = blockIdx.x, r = blockIdx.y;
  if (st[r].bad) return;
  for (uint32_t i = threadIdx.x; i < kMassHistBins; i += kSampBlockThreads) lh[i] = 0;
  __syncthreads();
  const uint32_t per = (n + kSampThreads - 1) / kSampThreads;
  const uint64_t blo64 = (uint64_t) b * kSampSlices * per;
  const uint64_t bhi64 = (uint64_t) (b + 1) * kSampSlices * per;
  const uint32_t blo = blo64 < n ? (uint32_t) blo64 : n;
  const uint32_t bhi = bhi64 < n ? (uint32_t) bhi64 : n;
  const float* row = x + (uint64_t) r * stride;
  const float m = st[r].m;
  const uint32_t kb = st[r].kb;
  const uint32_t prefix = st[r].prefix;
  for (uint32_t i = blo + threadIdx.x; i < bhi; i += kSampBlockThreads) {
    const float v = expf((row[i] - m) / temp);
    const uint32_t vb = __float_as_uint(v);
    if (vb >= kb && (vb & pref_mask) == prefix) {
      const unsigned long long qv = (unsigned long long) llrint((double) v * mass_scale);
      if (qv) atomicAdd(&lh[(vb >> shift) & 1023u], qv);
    }
  }
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < 1024; i += kSampBlockThreads)
    if (lh[i]) atomicAdd(&st[r].mass_hist[i], lh[i]);
}

__global__ __launch_bounds__(kSampBlockThreads) void samp_topp_pick_kernel(uint32_t shift, float top_p, SampState* st) {
  __shared__ uint64_t gsum[kSampBlockThreads];
  const uint32_t r = blockIdx.x;
  if (st[r].bad) return;
  const uint32_t t = threadIdx.x;
  uint64_t s = 0;
  for (uint32_t j = 0; j < 4; j++) s += (uint64_t) st[r].mass_hist[t * 4 + j];
  gsum[t] = s;
  __syncthreads();
  if (!t) {
    uint64_t need = st[r].need_mass;
    if (shift == 20) {
      uint64_t tot = 0;
      for (int g = 0; g < kSampBlockThreads; g++) tot += gsum[g];
      st[r].total_mass = tot;
      uint64_t target = (uint64_t) ceil((double) top_p * (double) tot);
      if (target > tot) target = tot;
      if (target == 0) target = 1;
      need = target;
      st[r].prefix = 0;
    }
    uint64_t above = 0;
    int g = kSampBlockThreads - 1;
    for (; g > 0; g--) {
      if (above + gsum[g] >= need) break;
      above += gsum[g];
    }
    uint32_t best = (uint32_t) g * 4u;
    for (int j = 3; j >= 0; j--) {
      const uint32_t bin = (uint32_t) g * 4u + (uint32_t) j;
      const uint64_t c = (uint64_t) st[r].mass_hist[bin];
      if (above + c >= need) {
        best = bin;
        break;
      }
      above += c;
    }
    st[r].prefix |= (best << shift);
    st[r].need_mass = need - above;
    if (shift == 0) st[r].tb = st[r].prefix < st[r].kb ? st[r].kb : st[r].prefix;
  }
  __syncthreads();
  if (shift > 0)
    for (uint32_t i = t; i < 1024; i += kSampBlockThreads) st[r].mass_hist[i] = 0;
}

__global__ __launch_bounds__(kSampBlockThreads) void samp_sum_kernel(const float* x, uint32_t n, uint32_t stride,
                                                                     float temp, SampState* st) {
  __shared__ float p_lds[kSampLdsMax];
  const uint32_t b = blockIdx.x, r = blockIdx.y;
  if (st[r].bad) return;
  const uint32_t per = (n + kSampThreads - 1) / kSampThreads;
  const uint64_t blo64 = (uint64_t) b * kSampSlices * per;
  const uint64_t bhi64 = (uint64_t) (b + 1) * kSampSlices * per;
  const uint32_t blo = blo64 < n ? (uint32_t) blo64 : n;
  const uint32_t bhi = bhi64 < n ? (uint32_t) bhi64 : n;
  const uint32_t blen = bhi - blo;
  const float* row = x + (uint64_t) r * stride;
  const float m = st[r].m;
  const float tau = __uint_as_float(st[r].tb);
  if (blen <= kSampLdsMax) {
    for (uint32_t j = threadIdx.x; j < blen; j += kSampBlockThreads) {
      const float v = expf((row[blo + j] - m) / temp);
      p_lds[j] = v >= tau ? v : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < kSampSlices) {
      const uint32_t s = threadIdx.x;
      const uint32_t slo = s * per;
      const uint32_t shi = slo + per < blen ? slo + per : blen;
      float acc = 0.0f;
      for (uint32_t j = slo; j < shi; j++) acc += p_lds[j];
      st[r].slice_sum[b * kSampSlices + s] = acc;
    }
  } else if (threadIdx.x < kSampSlices) {
    const uint32_t s = threadIdx.x;
    const uint32_t sl_lo = blo + s * per;
    const uint32_t lo = sl_lo < bhi ? sl_lo : bhi;
    const uint32_t hi = lo + per < bhi ? lo + per : bhi;
    float acc = 0.0f;
    for (uint32_t i = lo; i < hi; i++) {
      const float v = expf((row[i] - m) / temp);
      if (v >= tau) acc += v;
    }
    st[r].slice_sum[b * kSampSlices + s] = acc;
  }
}

__global__ __launch_bounds__(1) void samp_pick_kernel(const float* x, uint32_t n, uint32_t stride, float temp,
                                                      SampU su, const SampState* st, int32_t* out) {
  if (threadIdx.x != 0) return;
  const uint32_t r = blockIdx.x;
  if (st[r].bad) {
    out[r] = -1;
    return;
  }
  const float* row = x + (uint64_t) r * stride;
  const float m = st[r].m;
  const float tau = __uint_as_float(st[r].tb);
  const float u = su.v[r];
  float acc = 0.0f;
  float kept = 0.0f;
  for (int k = 0; k < kSampThreads; k++) kept += st[r].slice_sum[k];
  float target = u * kept;
  if (target >= kept) target = nextafterf(kept, 0.0f);
  int win = kSampThreads - 1;
  float pre = 0.0f;
  for (int k = 0; k < kSampThreads; k++) {
    const float next = acc + st[r].slice_sum[k];
    if (acc <= target && target < next) {
      win = k;
      pre = acc;
      break;
    }
    acc = next;
  }
  const uint32_t per = (n + kSampThreads - 1) / kSampThreads;
  const uint32_t lo = (uint64_t) win * per < n ? (uint32_t) ((uint64_t) win * per) : n;
  const uint32_t hi = lo + per < n ? lo + per : n;
  float c = pre;
  int32_t last = -1;
  for (uint32_t i = lo; i < hi; i++) {
    const float v = expf((row[i] - m) / temp);
    if (v >= tau && v > 0) {
      last = (int32_t) i;
      if ((c += v) > target) {
        out[r] = (int32_t) i;
        return;
      }
    }
  }
  out[r] = last;
}

}  // namespace

extern "C" uint64_t ops_argmax_scratch(uint32_t rows) {
  return (uint64_t) rows * kArgSplit * (sizeof(float) + sizeof(int));
}

extern "C" uint64_t ops_argmax_margin_scratch(uint32_t rows) {
  return (uint64_t) rows * kArgSplit * (2 * sizeof(float) + sizeof(int));
}

extern "C" bool ops_argmax(const float* x, uint32_t n, uint32_t rows, uint32_t stride, int32_t* out, void* scratch,
                           void* stream) {
  if (!x || !out || !scratch || !n || n >= (uint32_t) kArgNone || !rows || stride < n) return false;
  float* pv = (float*) scratch;
  int* pi = (int*) (pv + (uint64_t) rows * kArgSplit);
  argmax_part_kernel<<<dim3(rows, kArgSplit), kArgThreads, 0, st(stream)>>>(x, stride, n, pv, pi);
  if (!ok()) return false;
  argmax_merge_kernel<<<rows, kArgSplit, 0, st(stream)>>>(pv, pi, out);
  return ok();
}

extern "C" bool ops_argmax_add_margin(const float* x, uint32_t x_stride, const float* a, uint32_t a_stride, uint32_t n,
                                      uint32_t rows, int32_t* out, float* margin, void* scratch, void* stream) {
  if (!x || !a || !out || !scratch || !n || n >= (uint32_t) kArgNone || !rows || x_stride < n || a_stride < n)
    return false;
  const uint64_t seg = (uint64_t) rows * kArgSplit;
  float* pv = (float*) scratch;
  float* ps = pv + seg;
  int* pi = (int*) (ps + seg);
  argmax_add_margin_part_kernel<<<dim3(rows, kArgSplit), kArgThreads, 0, st(stream)>>>(x, x_stride, a, a_stride, n, pv,
                                                                                       pi, ps);
  if (!ok()) return false;
  argmax_margin_merge_kernel<<<rows, kArgSplit, 0, st(stream)>>>(pv, pi, ps, out, margin);
  return ok();
}

extern "C" float ops_draw_uniform(uint64_t seed, uint64_t position) {
  auto mix = [](uint64_t z) {  // splitmix64's finalizer
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  };
  return (float) (mix(seed ^ mix(position)) >> 40) * 0x1p-24f;
}

extern "C" uint64_t ops_sample_scratch(uint32_t rows) {
  const uint32_t cap = rows < (uint32_t) kSampBatchMax ? rows : (uint32_t) kSampBatchMax;
  return (uint64_t) (cap ? cap : 1u) * (uint64_t) sizeof(SampState);
}

extern "C" bool ops_sample(const float* x, uint32_t n, float temperature, float top_p, uint32_t top_k, float min_p,
                           float u, int32_t* out, void* stream) {
  if (!x || !out || !n || n >= (uint32_t) INT32_MAX || !(temperature > 0) || !std::isfinite(temperature) ||
      !(top_p > 0 && top_p <= 1) || !(min_p >= 0.0f && min_p <= 1.0f) || !(u >= 0 && u < 1))
    return false;
  SampU su{};
  su.v[0] = u;
  sample_batch_small_kernel<<<1, kSampThreads, 0, st(stream)>>>(x, n, n, temperature, top_p, top_k, min_p, su, out);
  return ok();
}

extern "C" bool ops_sample_batch(const float* x, uint32_t n, uint32_t rows, uint32_t stride, float temperature,
                                 float top_p, uint32_t top_k, float min_p, const float* u, int32_t* out, void* scratch,
                                 void* stream) {
  if (!x || !out || !u || !scratch || !n || n >= (uint32_t) INT32_MAX || !rows || stride < n || !(temperature > 0) ||
      !std::isfinite(temperature) || !(top_p > 0 && top_p <= 1) || !(min_p >= 0.0f && min_p <= 1.0f))
    return false;
  for (uint32_t r = 0; r < rows; r++)
    if (!(u[r] >= 0.0f && u[r] < 1.0f)) return false;
  const cudaStream_t s = st(stream);
  SampState* sst = (SampState*) scratch;
  const double mass_scale = n <= (1u << 22) ? (double) (1ull << 40) : (double) (1ull << 32);
  for (uint32_t off = 0; off < rows; off += (uint32_t) kSampBatchMax) {
    const uint32_t nr = rows - off < (uint32_t) kSampBatchMax ? rows - off : (uint32_t) kSampBatchMax;
    SampU su{};
    for (uint32_t r = 0; r < nr; r++) su.v[r] = u[off + r];
    const float* xr = x + (uint64_t) off * stride;
    int32_t* orow = out + off;
    if (n <= 4096u) {
      sample_batch_small_kernel<<<nr, kSampThreads, 0, s>>>(xr, n, stride, temperature, top_p, top_k, min_p, su, orow);
      if (!ok()) return false;
      continue;
    }
    const dim3 grid_b(kSampBlocks, nr);
    samp_max_kernel<<<grid_b, kSampBlockThreads, 0, s>>>(xr, n, stride, sst);
    if (!ok()) return false;
    samp_max_merge_kernel<<<nr, kSampBlocks, 0, s>>>(n, top_k, top_p, min_p, sst);
    if (!ok()) return false;
    if (top_k && top_k < n) {
      samp_topk_hist_kernel<<<grid_b, kSampBlockThreads, 0, s>>>(xr, n, stride, kPass1Shift, kHistBins, 0u, sst);
      if (!ok()) return false;
      samp_topk_pick_kernel<<<nr, kSampBlockThreads, 0, s>>>(kPass1Shift, kHistBins, temperature, top_p, sst);
      if (!ok()) return false;
      samp_topk_hist_kernel<<<grid_b, kSampBlockThreads, 0, s>>>(xr, n, stride, kPass2Shift, kHistBins, kPass1Mask, sst);
      if (!ok()) return false;
      samp_topk_pick_kernel<<<nr, kSampBlockThreads, 0, s>>>(kPass2Shift, kHistBins, temperature, top_p, sst);
      if (!ok()) return false;
      samp_topk_hist_kernel<<<grid_b, kSampBlockThreads, 0, s>>>(xr, n, stride, 0u, kMassHistBins, kPass2Mask, sst);
      if (!ok()) return false;
      samp_topk_pick_kernel<<<nr, kSampBlockThreads, 0, s>>>(0u, kMassHistBins, temperature, top_p, sst);
      if (!ok()) return false;
    }
    if (top_p < 1.0f) {
      samp_topp_hist_kernel<<<grid_b, kSampBlockThreads, 0, s>>>(xr, n, stride, temperature, kToppPass1Shift, 0u, mass_scale, sst);
      if (!ok()) return false;
      samp_topp_pick_kernel<<<nr, kSampBlockThreads, 0, s>>>(kToppPass1Shift, top_p, sst);
      if (!ok()) return false;
      samp_topp_hist_kernel<<<grid_b, kSampBlockThreads, 0, s>>>(xr, n, stride, temperature, kPass2Shift, ~0u << kToppPass1Shift, mass_scale,
                                                                 sst);
      if (!ok()) return false;
      samp_topp_pick_kernel<<<nr, kSampBlockThreads, 0, s>>>(kPass2Shift, top_p, sst);
      if (!ok()) return false;
      samp_topp_hist_kernel<<<grid_b, kSampBlockThreads, 0, s>>>(xr, n, stride, temperature, 0u, ~0u << kPass2Shift, mass_scale,
                                                                 sst);
      if (!ok()) return false;
      samp_topp_pick_kernel<<<nr, kSampBlockThreads, 0, s>>>(0u, top_p, sst);
      if (!ok()) return false;
    }
    samp_sum_kernel<<<grid_b, kSampBlockThreads, 0, s>>>(xr, n, stride, temperature, sst);
    if (!ok()) return false;
    samp_pick_kernel<<<nr, 1, 0, s>>>(xr, n, stride, temperature, su, sst, orow);
    if (!ok()) return false;
  }
  return true;
}
