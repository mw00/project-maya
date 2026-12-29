/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_KVFMT_H
#define GLIMMER_KVFMT_H

#include <stdint.h>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define KVFMT_FN __host__ __device__ static inline
#else
#define KVFMT_FN static inline
#endif

typedef enum KvFmt
{
  KV_F32 = 0,
  KV_FP8 = 1,
  KV_FP4_E4M3 = 2,
  KV_FP4_POW2 = 3,
} KvFmt;

#define KV_FP8_BLOCK 32
#define KV_FP4_E4M3_BLOCK 16
#define KV_FP4_POW2_BLOCK 32
#define KV_UE8M0_BIAS 127

KVFMT_FN uint64_t kv_row_bytes(KvFmt f, uint32_t dim)
{
  switch (f)
  {
  case KV_F32: return (uint64_t)dim * 4;
  case KV_FP8: return (uint64_t)dim + dim / KV_FP8_BLOCK;
  case KV_FP4_E4M3: return (uint64_t)dim / 2 + dim / KV_FP4_E4M3_BLOCK;
  case KV_FP4_POW2: return (uint64_t)dim / 2 + dim / KV_FP4_POW2_BLOCK;
  }
  return 0;
}

KVFMT_FN uint32_t kv_block(KvFmt f)
{
  return f == KV_FP8 ? KV_FP8_BLOCK : f == KV_FP4_E4M3 ? KV_FP4_E4M3_BLOCK : f == KV_FP4_POW2 ? KV_FP4_POW2_BLOCK : 1;
}

#endif
