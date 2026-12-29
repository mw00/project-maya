/* SPDX-License-Identifier: MIT */
#include <cstdlib>
#include <type_traits>
// mv_run (src/glimmer/gpu/mv.h): the kernel is mv.h's, its shape picked here
#include "mv_kern.h"

extern "C" {

#include "mv.h"
}

namespace {

// rows a wave (R) and chunks in flight a lane (U), by type and tokens, tuned on gfx1151; 3 tokens take 2's, 5-7 take
// 8's. neither changes a bit (mv.h)
struct Tune {
  int r, u;
};

constexpr int band(int nt) { return nt == 1 ? 0 : nt <= 2 ? 1 : nt <= 4 ? 2 : 3; }

constexpr Tune tune(quant::Type t, int nt) {
  switch (t) {
    case quant::kIQ1_M:
    case quant::kIQ1_S:  // IQ1_S and IQ2_S: their sibling's (IQ1_M's, IQ2_XS's), not measured
    case quant::kIQ2_XXS:
    case quant::kIQ2_XS:
    case quant::kIQ2_S: {
      constexpr Tune kIq[4] = {{1, 4}, {1, 2}, {2, 2}, {2, 2}};
      return kIq[band(nt)];
    }
    case quant::kQ6_K: {
      constexpr Tune kQ6[4] = {{1, 4}, {1, 2}, {1, 1}, {2, 1}};
      return kQ6[band(nt)];
    }
    case quant::kQ5_K:
    case quant::kQ5_KR: return {2, 1};
    case quant::kQ8_0: return nt > 4 ? Tune{2, 1} : Tune{1, 1};
    // an F32 router and its guess's BF16 copy: one token 4 chunks in flight a lane, 2 to 4 tokens 2; BF16 past 4
    // tokens drops to U=1 (mv_sweep_ru: -8% to -25% on gfx1151, halved x/w live set with mv::step's split load)
    case quant::kF32: return nt == 1 ? Tune{1, 4} : (!gl_cuda && nt > 4) ? Tune{1, 1} : Tune{1, 2};
    case quant::kBF16: return nt == 1 ? Tune{1, 4} : nt <= 4 ? Tune{1, 2} : Tune{1, 1};
    // Qwen3.8's expert types read for several tokens (an expert two or more of a step's tokens picked). one token:
    // tune_group1's
    case quant::kIQ4_NL:
    case quant::kQ4_0:  // not measured: IQ4_NL's (its layout, its block)
    case quant::kQ4_128:
    case quant::kQ4_1:
    case quant::kQ2_0:
    case quant::kQ2_K:  // not measured: Q2_0's
    case quant::kNVFP4:  // not measured: Q2_0's (a 64-value block too)
    case quant::kIQ3_XXS:
    case quant::kIQ3_S:
    case quant::kIQ4_XS: return {2, 2}; /* 4 for IQ3_XXS and IQ4_XS at 4 tokens, but a group shares one R */
    default: return {1, 1};
  }
}

// the wide tile: R rows a wave, NW tokens a block (gfx1151 sweep: t-outer 3x12 (92 VGPR) & 3x16 (116 VGPR) stay
// under 120 VGPRs with zero spills and 1 LDS load per token; pick 3x16 where ceil(n/16) < ceil(n/12), else 3x12)
struct Wide {
  int r, nw;
};
constexpr Wide kWide12 = {3, 12}, kWide16 = {3, 16};
// Multi-token wide tiles tuned on gfx1151 (0-ULP exact, 0 spills):
// Q8_0: {4,16}/{5,20}/{3,24}/{3,28}/{3,32}; FP8_128: {4,16}/{3,24}/{3,28}/{3,32};
// BF16 (batched xl load): {4,16}/{2,28}/{2,32} -> single DRAM pass up to M=32 for multi-lane verify.
constexpr Wide kWideQ8_16 = {4, 16}, kWideQ8_20 = {5, 20}, kWideQ8_24 = {3, 24};
constexpr Wide kWideBf_20 = {3, 20};
#if !defined(__CUDACC__)
constexpr Wide kWideOpt_28 = {3, 28}, kWideOpt_32 = {3, 32};
constexpr Wide kWideBf_16 = {4, 16}, kWideBf_28 = {2, 28}, kWideBf_32 = {2, 32};
constexpr Wide kWideBfPrompt = {4, 32};
constexpr uint32_t kBfPromptTokens = 64;
// a prompt's tokens (RDNA3): more rows a wave, so x (read whole for each block's rows) read fewer times - BF16 (Engram's
// projection, 15360 x 1536) +22%, F32 (the routers, 512 x 3072, 256 x 4096) +14-20%; below the counts no gain
constexpr Wide kWideF32Prompt = {4, 16};
constexpr uint32_t kF32PromptTokens = 256;
#endif
// F32's own; and at most kNarrow.r rows (the mixers' inject, the shared expert's gate) mv.h's narrow tile, a wave all
// the rows of its own tokens. a tile's sums are its rows' and tokens' own: any of them the same bits
constexpr Wide kWideF32 = {3, 12}, kNarrow = {4, 1};
constexpr bool use_wide16(uint32_t n_tok) { return (n_tok + 15) / 16 < (n_tok + 11) / 12; }
constexpr int pick_wide_opt(uint32_t n_tok) {
  if (n_tok <= 12) return 12;
  if (n_tok <= 16) return 16;
  if (n_tok <= 20) return 20;
  if (n_tok <= 24) return 24;
  const uint32_t p16 = (n_tok + 15) / 16, p20 = (n_tok + 19) / 20, p24 = (n_tok + 23) / 24;
  if (p16 <= p20 && p16 <= p24) return 16;
  return p20 <= p24 ? 20 : 24;
}
#if !defined(__CUDACC__)
constexpr int pick_wide_hip32(uint32_t n_tok) {
  if (n_tok <= 12) return 12;
  if (n_tok <= 16) return 16;
  if (n_tok <= 20) return 20;
  if (n_tok <= 24) return 24;
  if (n_tok <= 28) return 28;
  if (n_tok <= 32) return 32;
  const uint32_t p24 = (n_tok + 23) / 24, p28 = (n_tok + 27) / 28, p32 = (n_tok + 31) / 32;
  if (p24 <= p28 && p24 <= p32) return 24;
  return p28 <= p32 ? 28 : 32;
}
#endif

constexpr uint64_t kQ8Wide = 4u << 20;      // Q8_0 / BF16 matrix size threshold for wider in-flight loads
constexpr uint64_t kQ8Nt8Elems = 8u << 20;  // Q8_0 NT=8 tall matrix threshold
constexpr uint64_t kBf16LargeElems = 16u << 20;  // BF16 NT=3..4 large matrix threshold
constexpr uint32_t kWideCols = 2048u;       // column threshold for U=8 / wider loads (BF16/Q8_0/CUDA)
constexpr uint32_t kMidCols = 4096u;        // column threshold separating mid vs wide matrices (BF16/Q8_0/Q4_0)
constexpr uint32_t kQ8Nt8MaxRows = 16384u;  // Q8_0 NT=8 tall row cap
constexpr uint32_t kCudaRowsSmall = 512u, kCudaRowsMed = 1536u, kCudaRowsTall = 2048u;
constexpr uint32_t kCudaRowsWide = 3072u, kCudaRowsFp8 = 4096u, kCudaRowsHuge = 32768u;
constexpr uint32_t kCudaColAlignMask = 1023u;  // 1024-column multiple check for packed IQ/Q2 CUDA fast path

// the device's CUs (0: not read)
static uint32_t cus() {
  static const uint32_t n = [] {
    int dev = 0, c = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || c < 0)
      return 0u;
    return (uint32_t) c;
  }();
  return n;
}

struct SingleOut {
  float* y;
  uint32_t ys;
};

template <quant::Type T, int NT, int R, int U, int W = mv::kWavesPerBlock>
bool call_nt(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, const SingleOut& o,
             cudaStream_t s) {
  return mv::launch<T, NT, R, U, W>(w, rows, cols, x, xs, o.y, o.ys, s);
}

template <quant::Type T, int NT, int R, int U, int W = mv::kWavesPerBlock>
bool call_nt(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, const mv::JointOut& o,
             cudaStream_t s) {
  return mv::joint_launch<T, NT, R, U, W>(w, rows, cols, x, xs, o, s);
}

template <quant::Type T, int R, int NW>
bool call_wide(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok,
               const SingleOut& o, cudaStream_t s) {
  return mv::wide_launch<T, R, NW>(w, rows, cols, x, xs, n_tok, o.y, o.ys, s);
}

template <quant::Type T, int R, int NW>
bool call_wide(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok,
               const mv::JointOut& o, cudaStream_t s) {
  return mv::wide_joint_launch<T, R, NW>(w, rows, cols, x, xs, n_tok, o, s);
}

#if defined(__CUDACC__)
template <quant::Type T, int SUB_NT, int S, int R, int WPB>
bool call_split_nt(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok,
                   const SingleOut& o, cudaStream_t s) {
  return mv::split_nt_launch<T, SUB_NT, S, R, WPB>(w, rows, cols, x, xs, n_tok, mv::PlainOut{o.y, o.ys}, s);
}

template <quant::Type T, int SUB_NT, int S, int R, int WPB>
bool call_split_nt(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok,
                   const mv::JointOut& o, cudaStream_t s) {
  return mv::split_nt_launch<T, SUB_NT, S, R, WPB>(w, rows, cols, x, xs, n_tok, o, s);
}

template <quant::Type T, int R, int NW, int WPB>
bool call_wide_dbl(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok,
                   const SingleOut& o, cudaStream_t s) {
  return mv::wide_dbl_launch<T, R, NW, WPB>(w, rows, cols, x, xs, n_tok, mv::PlainOut{o.y, o.ys}, s);
}

template <quant::Type T, int R, int NW, int WPB>
bool call_wide_dbl(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok,
                   const mv::JointOut& o, cudaStream_t s) {
  return mv::wide_dbl_launch<T, R, NW, WPB>(w, rows, cols, x, xs, n_tok, o, s);
}
#endif

// an F32 matrix too short for a block of 8 waves on every CU (Inkling's sink, 48 x 6144, 6 blocks on 40 CUs): a wave
// a block, its waves over the CUs - each row's sums rows_of's whatever its block, so the same bits
template <quant::Type T, int NT, typename Out>
bool launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, const Out& out, cudaStream_t s) {
  constexpr Tune k = tune(T, NT);
  if constexpr (T == quant::kF32)
    if (rows < (uint64_t) cus() * mv::kWavesPerBlock * k.r) return call_nt<T, NT, k.r, k.u, 1>(w, rows, cols, x, xs, out, s);
  // BF16 on CUDA (sm_120, 170 SMs): 128-bit coalesced BF16 loads with U=4; WPB=1 on short rows (<=512) spreads
  // narrow projections across SMs; NT=3..4 uses R=2 WPB=4 on compact matrices; NT=5..8 uses interleaved 2x4 R=4
  // split_nt_launch (0-ULP exact, STACK:0: +78% on 1536x3072, +40% on 3072x13824, +16% on 120832x3072).
  if constexpr (gl_cuda && T == quant::kBF16) {
    if constexpr (NT == 1) {
      if (rows <= kCudaRowsSmall) return call_nt<T, NT, 1, 4, 1>(w, rows, cols, x, xs, out, s);
      if (rows <= kCudaRowsTall) return call_nt<T, NT, 1, 4, 4>(w, rows, cols, x, xs, out, s);
      return call_nt<T, NT, 1, 4, 8>(w, rows, cols, x, xs, out, s);
    } else if (rows <= kCudaRowsSmall) {
      return call_nt<T, NT, k.r, k.u, 1>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT >= 5) {
#if defined(__CUDACC__)
      return call_split_nt<T, 4, 2, 4, 2>(w, rows, cols, x, xs, NT, out, s);
#endif
    } else if constexpr (NT >= 3) {
      if (rows <= kCudaRowsWide) return call_nt<T, NT, 2, 1, 4>(w, rows, cols, x, xs, out, s);
    }
  }
  // BF16 on gfx1151 (cold-DRAM sweep across 1536..18432-col shapes, 0-ULP exact):
  // NT=1 U=8 (>=1536 cols, >=4M elems); NT=2..4 U=4; NT=5..7 U=2 for cols <= 4096 (else wide_launch >= 16M);
  // NT=8 U=2 for cols <= 4096 && rows <= 16384, wide_launch for cols > 4096 && >= 16M, else U=1.
  if constexpr (T == quant::kBF16) {
    if (rows <= 128u) return call_nt<T, NT, 1, k.u, 1>(w, rows, cols, x, xs, out, s);
    if constexpr (!gl_cuda) {
      const uint64_t elems = (uint64_t) rows * cols;
      if constexpr (NT == 1) {
        if (cols == kWideCols || (cols >= 1536u && elems >= kQ8Wide))
          return call_nt<T, NT, 1, 8>(w, rows, cols, x, xs, out, s);
      } else if constexpr (NT >= 2 && NT <= 4) {
        if (cols >= 1536u && elems >= kQ8Wide) return call_nt<T, NT, 1, 4>(w, rows, cols, x, xs, out, s);
      } else if constexpr (NT >= 5 && NT <= 7) {
        if (cols <= kMidCols && elems >= kQ8Wide) return call_nt<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
        if (elems >= kBf16LargeElems) return call_wide<T, 3, NT>(w, rows, cols, x, xs, NT, out, s);
      } else if constexpr (NT == 8) {
        if (cols <= kMidCols && rows <= 16384u && elems >= kQ8Wide)
          return call_nt<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
        if (cols > kMidCols && elems >= kBf16LargeElems)
          return call_wide<T, 3, NT>(w, rows, cols, x, xs, NT, out, s);
      }
    } else {
      if constexpr (NT == 1) {
        if (cols == kWideCols || (cols >= kWideCols && (uint64_t) rows * cols >= kQ8Wide))
          return call_nt<T, NT, 1, 8>(w, rows, cols, x, xs, out, s);
      } else if constexpr (NT == 3 || NT == 4) {
        if ((uint64_t) rows * cols >= kBf16LargeElems) {
          if (cols <= kMidCols) return call_nt<T, NT, 1, 4>(w, rows, cols, x, xs, out, s);
          if (rows >= cols) return call_nt<T, NT, 2, 1>(w, rows, cols, x, xs, out, s);
        }
      }
    }
  }
  if constexpr (T == quant::kQ8_0 && std::is_same_v<Out, SingleOut>)
    if (cols == 128u && rows >= 1024u) return mv::q8_cols128_launch<NT>(w, rows, x, xs, out.y, out.ys, s);
  // a large Q8_0 matrix, one token: 8 chunks in flight on >= 2048-col rows (-2% to -7% across Nano/Flash shapes,
  // 232-235 GB/s on gfx1151), else 4 chunks in flight. same bits
  if constexpr (T == quant::kQ8_0 && NT == 1)
    if ((uint64_t) rows * cols >= kQ8Wide) {
      if (cols >= kWideCols) return call_nt<T, NT, 1, 8>(w, rows, cols, x, xs, out, s);
      return call_nt<T, NT, 1, 4>(w, rows, cols, x, xs, out, s);
    }
  // a verify's few tokens on a large Q8_0 matrix: on gfx1151 NT=5..8 uses LDS wide_kernel (shares x across 8 waves,
  // overlaps Q8_0 DRAM loads with __syncthreads(), VOPD j-outer q-inner -> 0-ULP identical to NT=1).
  if constexpr (T == quant::kQ8_0 && NT > 1)
    if ((uint64_t) rows * cols >= kQ8Wide) {
      if constexpr (!gl_cuda && NT >= 5) {
        if (rows >= 4096u) return call_wide<T, 4, NT>(w, rows, cols, x, xs, NT, out, s);
        return call_wide<T, 2, NT>(w, rows, cols, x, xs, NT, out, s);
      }
#if defined(__CUDACC__)
      if constexpr (NT >= 5) {
        if (rows > kCudaRowsFp8) return call_nt<T, NT, 4, 1, 2>(w, rows, cols, x, xs, out, s);
        return call_split_nt<T, 4, 2, 4, 2>(w, rows, cols, x, xs, NT, out, s);
      }
      if (rows < cols) return call_nt<T, NT, 1, 2, 8>(w, rows, cols, x, xs, out, s);
#endif
      if (rows >= cols) {
        if constexpr (NT == 4)
          if (cols > kMidCols) return call_nt<T, NT, 2, 1>(w, rows, cols, x, xs, out, s);
        if constexpr (NT <= 4) return call_nt<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
        if constexpr (NT == 8)
          if ((uint64_t) rows * cols >= kQ8Nt8Elems && rows <= kQ8Nt8MaxRows) return call_nt<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
      } else if constexpr (NT <= 4) return call_nt<T, NT, 4, 1>(w, rows, cols, x, xs, out, s);
      else if constexpr (NT == 5) return call_nt<T, NT, 1, 1>(w, rows, cols, x, xs, out, s);
      else if constexpr (NT == 6) return call_nt<T, NT, 2, 2>(w, rows, cols, x, xs, out, s);
    }
  // Q4_0 dense & verify shapes tuned on gfx1151 (cold-DRAM sweep, 0-ULP exact):
  // NT=1 wide -> {1, 8}, else {1, 2}; NT=2 wide -> {2, 1}, square -> {2, 2}, tall -> {1, 2};
  // NT=3..6 -> {2, 1} (uses VOPD j-outer q-inner in mv::step at NT=5..6);
  // NT=7..8 tall -> LDS wide {4, NT} (avoids {2, 2} register cliff: -42% at NT=7, -10% at NT=8), else {2, 1}.
  if constexpr (T == quant::kQ4_0) {
#if defined(__CUDACC__)
    if constexpr (NT == 1) {
      if (cols >= kWideCols && rows >= kCudaRowsFp8) return call_nt<T, NT, 1, 4, 8>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT >= 5) {
      if (rows >= kCudaRowsFp8) return call_wide_dbl<T, 4, 8, 8>(w, rows, cols, x, xs, NT, out, s);
    } else if constexpr (NT >= 3) {
      if (rows >= kCudaRowsFp8) return call_split_nt<T, 4, 1, 4, 2>(w, rows, cols, x, xs, NT, out, s);
    } else if constexpr (NT == 2) {
      if (rows >= kCudaRowsFp8) return call_split_nt<T, 2, 1, 4, 2>(w, rows, cols, x, xs, NT, out, s);
    }
#endif
    if constexpr (NT == 1) {
      if (cols >= kMidCols && rows < cols) return call_nt<T, NT, 1, 8>(w, rows, cols, x, xs, out, s);
      return call_nt<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT == 2) {
      if (rows < cols) return call_nt<T, NT, 2, 1>(w, rows, cols, x, xs, out, s);
      if (rows == cols) return call_nt<T, NT, 2, 2>(w, rows, cols, x, xs, out, s);
      return call_nt<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT <= 6) {
      return call_nt<T, NT, 2, 1>(w, rows, cols, x, xs, out, s);
    } else {
      if (rows > cols) return call_wide<T, 4, NT>(w, rows, cols, x, xs, NT, out, s);
      return call_nt<T, NT, 2, 1>(w, rows, cols, x, xs, out, s);
    }
  }
  // CUDA (170-SM sm_120): saturate SMs on short-row matrices and hide GDDR7 latency with compact load-then-decode (0-ULP).
  if constexpr (gl_cuda && T == quant::kQ5_KR) {
    if constexpr (NT == 1) {
      if (rows <= kCudaRowsMed) return call_nt<T, NT, 1, 6, 4>(w, rows, cols, x, xs, out, s);
      if (rows <= kCudaRowsWide) return call_nt<T, NT, 1, 4, 4>(w, rows, cols, x, xs, out, s);
      if (cols >= kWideCols) return call_nt<T, NT, 2, 4>(w, rows, cols, x, xs, out, s);
      return call_nt<T, NT, 2, 2>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT <= 4) {
      if (rows <= kCudaRowsWide) return call_nt<T, NT, 1, 4, 4>(w, rows, cols, x, xs, out, s);
      if (cols >= kWideCols) return call_nt<T, NT, 2, 4>(w, rows, cols, x, xs, out, s);
      return call_nt<T, NT, 2, 2>(w, rows, cols, x, xs, out, s);
    }
  }
  if constexpr (gl_cuda && (T == quant::kQ5_K || T == quant::kQ4_K)) {
    if constexpr (NT == 1) {
      if (rows <= kCudaRowsMed) return call_nt<T, NT, 1, 4, 2>(w, rows, cols, x, xs, out, s);
      if (rows <= kCudaRowsWide) return call_nt<T, NT, 1, 4, 4>(w, rows, cols, x, xs, out, s);
      return call_nt<T, NT, 1, 4, 8>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT <= 4) {
      if (rows <= kCudaRowsTall) return call_nt<T, NT, 1, 4, 4>(w, rows, cols, x, xs, out, s);
      return call_nt<T, NT, 1, 4, 8>(w, rows, cols, x, xs, out, s);
    }
  }
  if constexpr (gl_cuda && (T == quant::kIQ1_M || T == quant::kIQ1_S || T == quant::kIQ2_XXS ||
                               T == quant::kIQ2_XS || T == quant::kIQ2_S || T == quant::kQ2_0 || T == quant::kQ2_K ||
                               T == quant::kIQ3_XXS || T == quant::kIQ3_S || T == quant::kQ3_K ||
                               T == quant::kIQ4_NL || T == quant::kIQ4_XS || T == quant::kMXFP4)) {
    if constexpr (NT == 1) {
      if constexpr (T == quant::kQ2_0 || T == quant::kIQ4_NL || T == quant::kIQ1_S) {
        if (rows <= kCudaRowsHuge && (cols & kCudaColAlignMask) == 0u) return call_nt<T, NT, 1, 4, 8>(w, rows, cols, x, xs, out, s);
      }
      if constexpr (T == quant::kIQ2_S || T == quant::kIQ1_M) {
        if (rows <= kCudaRowsTall) return call_nt<T, NT, 2, 2, 4>(w, rows, cols, x, xs, out, s);
        return call_nt<T, NT, 2, 2, 8>(w, rows, cols, x, xs, out, s);
      } else {
        if (rows <= kCudaRowsHuge) return call_nt<T, NT, 2, 2, 4>(w, rows, cols, x, xs, out, s);
        return call_nt<T, NT, 2, 2, 8>(w, rows, cols, x, xs, out, s);
      }
    } else if constexpr (NT <= 4) {
      if constexpr (T == quant::kIQ2_S) {
        if (rows <= kCudaRowsTall) return call_nt<T, NT, 2, 2, 4>(w, rows, cols, x, xs, out, s);
        return call_nt<T, NT, 2, 2, 8>(w, rows, cols, x, xs, out, s);
      } else {
        if (rows <= kCudaRowsHuge) return call_nt<T, NT, 2, 2, 4>(w, rows, cols, x, xs, out, s);
        return call_nt<T, NT, 2, 2, 8>(w, rows, cols, x, xs, out, s);
      }
    }
  }
  if constexpr (gl_cuda && T == quant::kMXFP8 && NT == 1) {
    if (rows <= kCudaRowsFp8) return call_nt<T, NT, 1, 4, 4>(w, rows, cols, x, xs, out, s);
    if (cols >= kWideCols) return call_nt<T, NT, 1, 4>(w, rows, cols, x, xs, out, s);
  }
  if constexpr (gl_cuda && T == quant::kQ8_0) {
    if constexpr (NT == 1) {
      if (rows <= kCudaRowsSmall) return call_nt<T, NT, 1, 4, 1>(w, rows, cols, x, xs, out, s);
      if (rows <= kCudaRowsTall) return call_nt<T, NT, 1, 4, 4>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT == 2) {
      if (rows <= kCudaRowsSmall) return call_nt<T, NT, 1, 2, 1>(w, rows, cols, x, xs, out, s);
      if (rows <= kCudaRowsTall) return call_nt<T, NT, 1, 2, 4>(w, rows, cols, x, xs, out, s);
    }
  }
  // MXFP8 matrices on gfx1151 (cold-DRAM sweep, 0-ULP exact): NT=1 U=2 (+22%), NT=2 U=4 (+12%), NT=3 U=2 (+8%),
  // NT=4 U=1, NT=5..7 U=2 (+15-30%), tall NT=8 U=2 (+18%). Same lane fmaf order.
  if constexpr (T == quant::kMXFP8) {
    if constexpr (NT == 1 || NT == 3 || (NT >= 5 && NT <= 7)) return call_nt<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
    if constexpr (NT == 2) return call_nt<T, NT, 1, 4>(w, rows, cols, x, xs, out, s);
    if constexpr (NT == 8)
      if (rows >= cols) return call_nt<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
  }
  // FP8_128 matrices on CUDA (sm_120 cold-DRAM sweep on Hy4.1-flash-INT4 shapes, 0-ULP exact, STACK:0):
  // NT=1 U=2/4 (1456-1513 GB/s); NT=2 U=4 tall; NT=3..4 R=2 U=1 WPB=2 (1102-1490 GB/s);
  // NT=5..8 split_nt_launch: 2x4 R=4 WPB=2 for rows <= 4096 (+59% on 3072x16384), 1xNT R=4 WPB=2 for tall (+95%).
#if defined(__CUDACC__)
  if constexpr (T == quant::kFP8_128) {
    if constexpr (NT == 1) {
      if (cols >= 8192u) return call_nt<T, NT, 1, 4, 8>(w, rows, cols, x, xs, out, s);
      return call_nt<T, NT, 1, 2, 8>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT == 2) {
      if (rows >= 8192u) return call_nt<T, NT, 1, 4, 8>(w, rows, cols, x, xs, out, s);
      return call_nt<T, NT, 1, 1, 8>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT <= 4) {
      return call_nt<T, NT, 2, 1, 2>(w, rows, cols, x, xs, out, s);
    } else {
      if (rows <= kCudaRowsFp8) return call_split_nt<T, 4, 2, 4, 2>(w, rows, cols, x, xs, NT, out, s);
      return call_split_nt<T, NT, 1, 4, 2>(w, rows, cols, x, xs, NT, out, s);
    }
  }
#endif
  // FP8_128 matrices on gfx1151 (cold-DRAM sweep on Hy4.1-flash-INT4 shapes, 0-ULP exact):
  // NT=1 U=8 tall (>=8192 rows, >=2048 cols) else U=4 (>=1024 cols), NT=2 U=4 (>=2048 cols),
  // NT=3..4 U=2 tall >=2048 cols, NT=5..7 wide R=3 for >=1024 cols else U=2, NT=8 wide R=3 for >=1024 cols else R=2 U=1.
  if constexpr (!gl_cuda && T == quant::kFP8_128) {
    if constexpr (NT == 1) {
      if (rows >= 8192u && cols >= kWideCols) return call_nt<T, NT, 1, 8>(w, rows, cols, x, xs, out, s);
      if (cols >= 1024u && cols <= 8192u) return call_nt<T, NT, 1, 4>(w, rows, cols, x, xs, out, s);
      if (cols >= kWideCols) return call_nt<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT == 2) {
      if (cols >= kWideCols) return call_nt<T, NT, 1, 4>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT == 3 || NT == 4) {
      if (rows > cols && cols >= kWideCols) return call_nt<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT >= 5 && NT <= 7) {
      if (cols >= 1024u) return call_wide<T, 3, NT>(w, rows, cols, x, xs, NT, out, s);
      return call_nt<T, NT, 1, 2>(w, rows, cols, x, xs, out, s);
    } else if constexpr (NT == 8) {
      if (cols >= 1024u) return call_wide<T, 3, NT>(w, rows, cols, x, xs, NT, out, s);
      return call_nt<T, NT, 2, 1>(w, rows, cols, x, xs, out, s);
    }
  }
  return call_nt<T, NT, k.r, k.u>(w, rows, cols, x, xs, out, s);
}

template <quant::Type T, typename Out>
bool by_tokens(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok,
               const Out& out, cudaStream_t s) {
  if (!w || !x || !rows || !cols || !n_tok || (uintptr_t) x % 16) return false;
  if constexpr (std::is_same_v<Out, SingleOut>)
    if (!out.y || (n_tok > 1 && out.ys < rows)) return false;
  if (cols % quant::Block<T>::values || cols % quant::kChunk) return false;
  if ((n_tok > 1 && xs < cols) || xs % quant::kChunk) return false;  // tokens apart; x's float4s whole
  if (n_tok > MV_MAX_TOKENS) {  // a prompt's or multi-lane verify's: mv.h's wide tiles, each token's sums its own alone
    if constexpr (std::is_same_v<Out, SingleOut> && (T == quant::kF32 || T == quant::kQ8_0 || T == quant::kBF16)) {
      if (rows == 1u) return mv::narrow_launch<T, 1, 1, 4>(w, rows, cols, x, xs, n_tok, out.y, out.ys, s);
      if (rows <= (uint32_t) kNarrow.r) return mv::narrow_launch<T, kNarrow.r, 1, 4>(w, rows, cols, x, xs, n_tok, out.y, out.ys, s);
    }
    if constexpr (T == quant::kF32) {
#if !defined(__CUDACC__)
      if (n_tok >= kF32PromptTokens)
        return call_wide<T, kWideF32Prompt.r, kWideF32Prompt.nw>(w, rows, cols, x, xs, n_tok, out, s);
      switch (pick_wide_hip32(n_tok)) {
        case 32: return call_wide<T, 2, 32>(w, rows, cols, x, xs, n_tok, out, s);
        case 28: return call_wide<T, 2, 28>(w, rows, cols, x, xs, n_tok, out, s);
        case 24: return call_wide<T, 2, 24>(w, rows, cols, x, xs, n_tok, out, s);
        case 20: return call_wide<T, 2, 20>(w, rows, cols, x, xs, n_tok, out, s);
        case 16: return call_wide<T, 3, 16>(w, rows, cols, x, xs, n_tok, out, s);
        default: return call_wide<T, kWideF32.r, kWideF32.nw>(w, rows, cols, x, xs, n_tok, out, s);
      }
#else
      if (n_tok >= 16u) return call_wide<T, 3, 16>(w, rows, cols, x, xs, n_tok, out, s);
      return call_wide<T, kWideF32.r, kWideF32.nw>(w, rows, cols, x, xs, n_tok, out, s);
#endif
    }
#if defined(__CUDACC__)
    if constexpr (T == quant::kBF16) {
      if (rows >= 32u) return call_wide_dbl<T, 4, 16, 8>(w, rows, cols, x, xs, n_tok, out, s);
    }
#endif
#if !defined(__CUDACC__)
    if constexpr (T == quant::kBF16) {
      if (n_tok <= 12u) return call_wide<T, kWide12.r, kWide12.nw>(w, rows, cols, x, xs, n_tok, out, s);
      if (n_tok <= 16u) return call_wide<T, kWideBf_16.r, kWideBf_16.nw>(w, rows, cols, x, xs, n_tok, out, s);
      if (n_tok <= 20u) return call_wide<T, kWideBf_20.r, kWideBf_20.nw>(w, rows, cols, x, xs, n_tok, out, s);
      if (n_tok <= 24u) return call_wide<T, kWideQ8_24.r, kWideQ8_24.nw>(w, rows, cols, x, xs, n_tok, out, s);
      if (n_tok <= 28u) return call_wide<T, kWideBf_28.r, kWideBf_28.nw>(w, rows, cols, x, xs, n_tok, out, s);
      if (n_tok <= 32u) return call_wide<T, kWideBf_32.r, kWideBf_32.nw>(w, rows, cols, x, xs, n_tok, out, s);
      if (n_tok >= kBfPromptTokens)
        return call_wide<T, kWideBfPrompt.r, kWideBfPrompt.nw>(w, rows, cols, x, xs, n_tok, out, s);
      const uint32_t p28 = (n_tok + 27u) / 28u, p32 = (n_tok + 31u) / 32u;
      return p28 <= p32 ? call_wide<T, kWideBf_28.r, kWideBf_28.nw>(w, rows, cols, x, xs, n_tok, out, s)
                        : call_wide<T, kWideBf_32.r, kWideBf_32.nw>(w, rows, cols, x, xs, n_tok, out, s);
    }
    if constexpr (T == quant::kFP8_128 || T == quant::kQ8_0) {
      switch (pick_wide_hip32(n_tok)) {
        case 32: return call_wide<T, kWideOpt_32.r, kWideOpt_32.nw>(w, rows, cols, x, xs, n_tok, out, s);
        case 28: return call_wide<T, kWideOpt_28.r, kWideOpt_28.nw>(w, rows, cols, x, xs, n_tok, out, s);
        case 24: return call_wide<T, kWideQ8_24.r, kWideQ8_24.nw>(w, rows, cols, x, xs, n_tok, out, s);
        case 20:
          if constexpr (T == quant::kFP8_128)
            return call_wide<T, kWideBf_20.r, kWideBf_20.nw>(w, rows, cols, x, xs, n_tok, out, s);
          else
            return call_wide<T, kWideQ8_20.r, kWideQ8_20.nw>(w, rows, cols, x, xs, n_tok, out, s);
        case 16:
          if constexpr (T == quant::kFP8_128)
            return rows < cols ? call_wide<T, kWideQ8_16.r, kWideQ8_16.nw>(w, rows, cols, x, xs, n_tok, out, s)
                               : call_wide<T, kWide16.r, kWide16.nw>(w, rows, cols, x, xs, n_tok, out, s);
          else
            return call_wide<T, kWideQ8_16.r, kWideQ8_16.nw>(w, rows, cols, x, xs, n_tok, out, s);
        default: return call_wide<T, kWide12.r, kWide12.nw>(w, rows, cols, x, xs, n_tok, out, s);
      }
    }
#endif
    if constexpr (T == quant::kMXFP8 || (gl_cuda && (T == quant::kQ8_0 || T == quant::kBF16 || T == quant::kFP8_128))) {
      switch (pick_wide_opt(n_tok)) {
        case 24:
          return call_wide<T, kWideQ8_24.r, kWideQ8_24.nw>(w, rows, cols, x, xs, n_tok, out, s);
        case 20:
          if constexpr (T == quant::kQ8_0)
            return call_wide<T, kWideQ8_20.r, kWideQ8_20.nw>(w, rows, cols, x, xs, n_tok, out, s);
          else
            return call_wide<T, kWideBf_20.r, kWideBf_20.nw>(w, rows, cols, x, xs, n_tok, out, s);
        case 16:
          if constexpr (T == quant::kQ8_0)
            return call_wide<T, kWideQ8_16.r, kWideQ8_16.nw>(w, rows, cols, x, xs, n_tok, out, s);
          else
            return call_wide<T, kWide16.r, kWide16.nw>(w, rows, cols, x, xs, n_tok, out, s);
        default: return call_wide<T, kWide12.r, kWide12.nw>(w, rows, cols, x, xs, n_tok, out, s);
      }
    }
    if constexpr (T == quant::kQ4_0) {
      switch (pick_wide_opt(n_tok)) {
        case 24: return call_wide<T, kWideQ8_24.r, kWideQ8_24.nw>(w, rows, cols, x, xs, n_tok, out, s);
        case 20: return call_wide<T, kWideBf_20.r, kWideBf_20.nw>(w, rows, cols, x, xs, n_tok, out, s);
        case 16: return call_wide<T, kWideQ8_16.r, kWideQ8_16.nw>(w, rows, cols, x, xs, n_tok, out, s);
        default: return call_wide<T, kWide12.r, kWide12.nw>(w, rows, cols, x, xs, n_tok, out, s);
      }
    }
    if (use_wide16(n_tok)) return call_wide<T, kWide16.r, kWide16.nw>(w, rows, cols, x, xs, n_tok, out, s);
    return call_wide<T, kWide12.r, kWide12.nw>(w, rows, cols, x, xs, n_tok, out, s);
  }
  switch (n_tok) {
    case 1: return launch<T, 1>(w, rows, cols, x, xs, out, s);
    case 2: return launch<T, 2>(w, rows, cols, x, xs, out, s);
    case 3: return launch<T, 3>(w, rows, cols, x, xs, out, s);
    case 4: return launch<T, 4>(w, rows, cols, x, xs, out, s);
    case 5: return launch<T, 5>(w, rows, cols, x, xs, out, s);
    case 6: return launch<T, 6>(w, rows, cols, x, xs, out, s);
    case 7: return launch<T, 7>(w, rows, cols, x, xs, out, s);
    case 8: return launch<T, 8>(w, rows, cols, x, xs, out, s);
    default: return false;
  }
}

}  // namespace

static_assert(MV_MAX_TOKENS == 8, "by_tokens instantiates 1 .. 8");
static_assert(mv::kJointMax == MV_JOINT_MAX, "JointOut capacity matches MV_JOINT_MAX");

template <quant::Type T>
bool group(const void* const* w, uint32_t n, uint32_t rows, uint32_t cols, const float* x, uint32_t x_mat,
           uint32_t x_div, float* y, cudaStream_t s) {
  if (!w || !x || !y || !rows || !cols || (uintptr_t) x % 16 || cols % quant::Block<T>::values ||
      cols % quant::kChunk || x_mat % quant::kChunk || !x_div)
    return false;
  if constexpr (gl_cuda && (T == quant::kIQ1_M || T == quant::kIQ1_S || T == quant::kIQ2_XXS ||
                               T == quant::kIQ2_XS || T == quant::kIQ2_S || T == quant::kQ2_0 || T == quant::kQ2_K ||
                               T == quant::kIQ3_XXS || T == quant::kIQ3_S || T == quant::kQ3_K ||
                               T == quant::kIQ4_NL || T == quant::kIQ4_XS || T == quant::kMXFP4)) {
    if constexpr (T == quant::kIQ2_S || T == quant::kIQ1_M)
      return mv::group_launch<T, 2, 2, 8>(w, n, rows, cols, x, x_mat, x_div, y, s);
    if constexpr (T == quant::kMXFP4) {
      if ((cols & 1023u) == 0u) return mv::group_launch<T, 1, 4, 8>(w, n, rows, cols, x, x_mat, x_div, y, s);
      return mv::group_launch<T, 1, 2, 8>(w, n, rows, cols, x, x_mat, x_div, y, s);
    }
    return mv::group_launch<T, 2, 2, 4>(w, n, rows, cols, x, x_mat, x_div, y, s);
  }
  constexpr Tune k = tune(T, 1);
  return mv::group_launch<T, k.r, k.u>(w, n, rows, cols, x, x_mat, x_div, y, s);
}

// the lane's one-token launches, several experts at once (mv_group_tok): the IQ2s 2 rows a wave, 4 chunks in flight;
// IQ1_M its short rows at 2 and 2, its long as tune's. no bit changes
constexpr uint32_t kShortCols = 4096;  // fewer than 16 chunks a lane
constexpr Tune tune_group1(quant::Type t, bool short_row) {
  switch (t) {
    case quant::kIQ2_XXS:
    case quant::kIQ2_XS:
    case quant::kIQ2_S: return {2, 4};
    // Hy4-flash's experts (mvsweep hy4)
    case quant::kQ3_K: return {2, 2};
    case quant::kQ4_K: return {1, 2};
    case quant::kIQ1_M:
    case quant::kIQ1_S: return short_row ? Tune{2, 2} : tune(t, 1);
    // Qwen3.8's expert types (tools/bench/mvsweep)
    case quant::kIQ4_NL:
    case quant::kQ4_0:  // not measured: IQ4_NL's
    case quant::kQ4_128:
    case quant::kIQ3_XXS:
    case quant::kIQ3_S:
    case quant::kIQ4_XS:
    case quant::kQ2_0:
    case quant::kNVFP4:
    case quant::kQ2_K: return {2, 2};  // (Q2_K and NVFP4 not measured: Q2_0's)
    default: return tune(t, 1);
  }
}

template <quant::Type T, int NT, int R, int U, bool EXACT, int WPB = mv::kWavesPerBlock>
bool group_tok_k(const void* const* w, const int32_t* cnt, const int32_t* xrow, uint32_t n, uint32_t rows,
                 uint32_t cols, const float* x, uint32_t xs, float* y, uint32_t ys, cudaStream_t s) {
  const uint32_t per_block = WPB * R;
  const dim3 grid((rows + per_block - 1) / per_block, n);
  if constexpr (EXACT)
    mv::group_tok_exact_kernel<T, NT, R, U, WPB><<<grid, mv::kWave * WPB, 0, s>>>(
        (const uint8_t* const*) w, cnt, xrow, rows, cols, x, xs, y, ys);
  else
    mv::group_tok_kernel<T, NT, R, U, WPB><<<grid, mv::kWave * WPB, 0, s>>>(
        (const uint8_t* const*) w, cnt, xrow, rows, cols, x, xs, y, ys);
  return cudaGetLastError() == cudaSuccess;
}

template <quant::Type T, int NT, bool EXACT>
bool group_tok_nt(const void* const* w, const int32_t* cnt, const int32_t* xrow, uint32_t n, uint32_t rows,
                  uint32_t cols, const float* x, uint32_t xs, float* y, uint32_t ys, cudaStream_t s) {
  if constexpr (gl_cuda && (T == quant::kIQ1_M || T == quant::kIQ1_S || T == quant::kIQ2_XXS ||
                               T == quant::kIQ2_XS || T == quant::kIQ2_S || T == quant::kQ2_0 || T == quant::kQ2_K ||
                               T == quant::kIQ3_XXS || T == quant::kIQ3_S || T == quant::kQ3_K ||
                               T == quant::kIQ4_NL || T == quant::kIQ4_XS || T == quant::kMXFP4)) {
    if constexpr (NT == 1) {
      if constexpr (T == quant::kIQ2_S || T == quant::kIQ1_M)
        return group_tok_k<T, 1, 2, 2, EXACT, 8>(w, cnt, xrow, n, rows, cols, x, xs, y, ys, s);
      if constexpr (T == quant::kMXFP4) {
        if ((cols & 1023u) == 0u) return group_tok_k<T, 1, 1, 4, EXACT, 8>(w, cnt, xrow, n, rows, cols, x, xs, y, ys, s);
        return group_tok_k<T, 1, 1, 2, EXACT, 8>(w, cnt, xrow, n, rows, cols, x, xs, y, ys, s);
      }
      if constexpr (T == quant::kIQ4_XS) {
        if (cols >= kShortCols && (cols & 1023u) == 0u)
          return group_tok_k<T, 1, 1, 4, EXACT, 8>(w, cnt, xrow, n, rows, cols, x, xs, y, ys, s);
      }
      return group_tok_k<T, 1, 2, 2, EXACT, 4>(w, cnt, xrow, n, rows, cols, x, xs, y, ys, s);
    } else if constexpr (NT <= 4) {
      if constexpr (T == quant::kIQ2_S)
        return group_tok_k<T, NT, 2, 2, EXACT, 8>(w, cnt, xrow, n, rows, cols, x, xs, y, ys, s);
      return group_tok_k<T, NT, 2, 2, EXACT, 4>(w, cnt, xrow, n, rows, cols, x, xs, y, ys, s);
    }
  }
  if constexpr (NT == 1) {
    constexpr Tune a = tune_group1(T, true), b = tune_group1(T, false);
    if (cols < kShortCols) return group_tok_k<T, 1, a.r, a.u, EXACT>(w, cnt, xrow, n, rows, cols, x, xs, y, ys, s);
    return group_tok_k<T, 1, b.r, b.u, EXACT>(w, cnt, xrow, n, rows, cols, x, xs, y, ys, s);
  }
  constexpr Tune k = tune(T, NT);
  return group_tok_k<T, NT, k.r, k.u, EXACT>(w, cnt, xrow, n, rows, cols, x, xs, y, ys, s);
}

// a table of at most max_cnt tokens a matrix: one launch a count (1 .. max_cnt), each its matrices of exactly that many
// - a verify's experts mostly one token each, not each at the table's most (16 one-token Q3_K experts: 122.7 us at a
// count of 1, 224.2 at 6). a token's sums its own at any count (rows_of's): the same bits
template <quant::Type T>
bool group_tok(const void* const* w, const int32_t* cnt, const int32_t* xrow, uint32_t n, uint32_t max_cnt,
               uint32_t rows, uint32_t cols, const float* x, uint32_t xs, float* y, uint32_t ys, cudaStream_t s) {
  if (!w || !cnt || !xrow || !x || !y || !rows || !cols || (uintptr_t) x % 16 || cols % quant::Block<T>::values ||
      cols % quant::kChunk || xs < cols || xs % quant::kChunk || ys < rows)
    return false;
  if (max_cnt == 1) return group_tok_nt<T, 1, false>(w, cnt, xrow, n, rows, cols, x, xs, y, ys, s);
  if (max_cnt > MV_MAX_TOKENS) return false;
  bool ok = true;
#define TOK(nt) \
  if (ok && max_cnt >= nt) ok = group_tok_nt<T, nt, true>(w, cnt, xrow, n, rows, cols, x, xs, y, ys, s);
  TOK(1) TOK(2) TOK(3) TOK(4) TOK(5) TOK(6) TOK(7) TOK(8)
#undef TOK
  return ok;
}

#define MV_QUANT_TYPES(F)                                                                                   \
  F(kQ8_0) F(kIQ2_XXS) F(kIQ2_XS) F(kIQ1_M) F(kIQ1_S) F(kIQ2_S) F(kMXFP4) F(kMXFP8) F(kFP8_128) F(kQ4_128) \
  F(kIQ4_NL) F(kQ4_0) F(kQ4_1) F(kIQ3_XXS) F(kIQ3_S) F(kQ3_K) F(kQ2_K) F(kIQ4_XS) F(kQ4_K) F(kQ5_K) F(kQ6_K) \
  F(kQ5_1) F(kQ2_0) F(kNVFP4)

#define MV_JOINT_TYPES(F) \
  F(kF32) F(kBF16) F(kQ8_0) F(kQ6_K) F(kQ5_K) F(kQ4_K) F(kQ4_0) F(kQ4_1) F(kQ3_K) F(kQ5_1) F(kMXFP8) F(kFP8_128) \
  F(kQ4_128) F(kIQ4_NL)

extern "C" bool mv_group_tok(uint32_t type, const void* const* w, const int32_t* cnt, const int32_t* xrow, uint32_t n,
                             uint32_t max_cnt, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, float* y,
                             uint32_t ys, void* stream) {
  if (!w || !cnt || !xrow || !x || !y || !n || n > MV_MAX_GROUP || !rows || !cols || !max_cnt ||
      max_cnt > MV_MAX_TOKENS)
    return false;
  const cudaStream_t s = (cudaStream_t) stream;
  switch (type) {
#define CASE(T) case quant::T: return group_tok<quant::T>(w, cnt, xrow, n, max_cnt, rows, cols, x, xs, y, ys, s);
    MV_QUANT_TYPES(CASE)
#undef CASE
    default: return false;
  }
}

extern "C" bool mv_group(uint32_t type, const void* const* w, uint32_t n, uint32_t rows, uint32_t cols, const float* x,
                         uint32_t x_mat, uint32_t x_div, float* y, void* stream) {
  if (!w || !x || !y || !n || n > MV_MAX_GROUP || !rows || !cols) return false;
  const cudaStream_t s = (cudaStream_t) stream;
  switch (type) {
#define CASE(T) case quant::T: return group<quant::T>(w, n, rows, cols, x, x_mat, x_div, y, s);
    CASE(kF32) CASE(kBF16) MV_QUANT_TYPES(CASE)
#undef CASE
    default: return false;
  }
}

extern "C" bool mv_run(uint32_t type, const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t n_tok,
                       float* y, void* stream) {
  if (n_tok > MV_MAX_TOKENS) return false;  // the decode's: a step and its drafts
  return mv_strided(type, w, rows, cols, x, cols, n_tok, y, rows, stream);
}

extern "C" bool mv_strided(uint32_t type, const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs,
                           uint32_t n_tok, float* y, uint32_t ys, void* stream) {
  if (!w || !x || !y || !rows || !cols || !n_tok) return false;
    const SingleOut out{y, ys};
  const cudaStream_t s = (cudaStream_t) stream;
  switch (type) {
#define CASE(T) case quant::T: return by_tokens<quant::T>(w, rows, cols, x, xs, n_tok, out, s);
    CASE(kF32) CASE(kBF16)  MV_QUANT_TYPES(CASE)
#undef CASE
    default: return false;
  }
}

extern "C" bool mv_joint(uint32_t type, const void* w, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok,
                         const MvOut* out, uint32_t n_out, void* stream) {
  if (!w || !cols || !x || !n_tok || !out || !n_out || n_out > MV_JOINT_MAX) return false;
  mv::JointOut jo{};
  uint64_t total = 0;
  for (uint32_t i = 0; i < n_out; i++) {
    if (!out[i].y || !out[i].rows || out[i].ys < out[i].rows || total + out[i].rows > UINT32_MAX) return false;
    jo.y[i] = out[i].y;
    jo.off[i] = (uint32_t) total;
    total += out[i].rows;
    jo.end[i] = (uint32_t) total;
    jo.ys[i] = out[i].ys;
  }
  jo.n = n_out;
  const uint32_t rows = (uint32_t) total;
  const cudaStream_t s = (cudaStream_t) stream;
  switch (type) {
#define CASE(T) \
  case quant::T: return by_tokens<quant::T>(w, rows, cols, x, xs, n_tok, jo, s);
    MV_JOINT_TYPES(CASE)
#undef CASE
    default: break;
  }
  const QTypeInfo* qi = qtype_info(type);
  if (!qi || !qi->values || !qi->bytes || cols % qi->values || cols % quant::kChunk || xs % quant::kChunk ||
      (n_tok > 1 && xs < cols))
    return false;
  const uint64_t rb = (uint64_t) (cols / qi->values) * qi->bytes;
  const uint8_t* wp = (const uint8_t*) w;
  for (uint32_t i = 0; i < n_out; i++) {
    if (!mv_strided(type, wp, out[i].rows, cols, x, xs, n_tok, out[i].y, out[i].ys, stream)) return false;
    wp += (uint64_t) out[i].rows * rb;
  }
  return true;
}

namespace {

template <quant::Type T, int NT, bool AddBias = false>
bool swiglu_nt(const void* wg, const void* wu, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, float* y,
               uint32_t ys, cudaStream_t s, const float* zg = nullptr, const float* zu = nullptr, uint32_t zs = 0u,
               const uint32_t* live_mask = nullptr) {
  if constexpr (T == quant::kQ8_0) {
    if constexpr (NT == 1) return mv::gate_up_swiglu_launch<T, NT, 4, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
    else if constexpr (NT <= 4) return mv::gate_up_swiglu_launch<T, NT, 2, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
    else return mv::gate_up_swiglu_launch<T, NT, 1, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
  } else if constexpr (T == quant::kQ4_0) {
    if constexpr (NT <= 2) return mv::gate_up_swiglu_launch<T, NT, 2, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
    else if constexpr (NT <= 6) return mv::gate_up_swiglu_launch<T, NT, 1, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
    else return mv::wide_gate_up_swiglu_launch<T, 2, NT, AddBias>(wg, wu, rows, cols, x, xs, NT, y, ys, s, zg, zu, zs, live_mask);
  } else if constexpr (T == quant::kBF16) {
    if constexpr (NT == 1) return mv::gate_up_swiglu_launch<T, NT, 4, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
    else if constexpr (NT <= 4) return mv::gate_up_swiglu_launch<T, NT, 2, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
    else return mv::gate_up_swiglu_launch<T, NT, 1, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
  } else {
    if constexpr (NT == 1) return mv::gate_up_swiglu_launch<T, NT, 2, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
    else return mv::gate_up_swiglu_launch<T, NT, 1, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
  }
}

template <quant::Type T, bool AddBias = false>
bool swiglu_by_tokens(const void* wg, const void* wu, uint32_t rows, uint32_t cols, const float* x, uint32_t xs,
                      uint32_t n_tok, float* y, uint32_t ys, cudaStream_t s, const float* zg = nullptr,
                      const float* zu = nullptr, uint32_t zs = 0u, const uint32_t* live_mask = nullptr) {
  if (!wg || !wu || !x || !y || !rows || !cols || !n_tok || (uintptr_t) x % 16) return false;
  if (n_tok > 1 && ys < rows) return false;
  if constexpr (AddBias) {
    if (!zg || !zu || (n_tok > 1 && zs < rows)) return false;
  }
  if (cols % quant::Block<T>::values || cols % quant::kChunk) return false;
  if ((n_tok > 1 && xs < cols) || xs % quant::kChunk) return false;
  if (n_tok > MV_MAX_TOKENS) {
    if constexpr (T == quant::kQ8_0 || T == quant::kQ4_0) {
      if (n_tok <= 12) return mv::wide_gate_up_swiglu_launch<T, 2, 12, AddBias>(wg, wu, rows, cols, x, xs, n_tok, y, ys, s, zg, zu, zs, live_mask);
      return mv::wide_gate_up_swiglu_launch<T, 2, 16, AddBias>(wg, wu, rows, cols, x, xs, n_tok, y, ys, s, zg, zu, zs, live_mask);
    }
    if (use_wide16(n_tok)) return mv::wide_gate_up_swiglu_launch<T, 1, 16, AddBias>(wg, wu, rows, cols, x, xs, n_tok, y, ys, s, zg, zu, zs, live_mask);
    return mv::wide_gate_up_swiglu_launch<T, 1, 12, AddBias>(wg, wu, rows, cols, x, xs, n_tok, y, ys, s, zg, zu, zs, live_mask);
  }
  switch (n_tok) {
    case 1: return swiglu_nt<T, 1, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
    case 2: return swiglu_nt<T, 2, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
    case 3: return swiglu_nt<T, 3, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
    case 4: return swiglu_nt<T, 4, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
    case 5: return swiglu_nt<T, 5, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
    case 6: return swiglu_nt<T, 6, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
    case 7: return swiglu_nt<T, 7, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
    case 8: return swiglu_nt<T, 8, AddBias>(wg, wu, rows, cols, x, xs, y, ys, s, zg, zu, zs, live_mask);
    default: return false;
  }
}

}  // namespace

extern "C" bool mv_joint_ok(uint32_t type) {
  switch (type) {
#define CASE(T) case quant::T: return true;
    MV_JOINT_TYPES(CASE)
#undef CASE
    default: return false;
  }
}

extern "C" bool mv_gate_up_swiglu_ok(uint32_t type) { return mv_joint_ok(type); }

extern "C" bool mv_gate_up_swiglu(uint32_t type, const void* wg, const void* wu, uint32_t rows, uint32_t cols,
                                  const float* x, uint32_t xs, uint32_t n_tok, float* y, uint32_t ys, void* stream) {
  if (!wg || !wu || !x || !y || !rows || !cols || !n_tok) return false;
    const cudaStream_t s = (cudaStream_t) stream;
  switch (type) {
#define CASE(T) case quant::T: return swiglu_by_tokens<quant::T>(wg, wu, rows, cols, x, xs, n_tok, y, ys, s);
    MV_JOINT_TYPES(CASE)
#undef CASE
    default: return false;
  }
}

extern "C" bool mv_gate_up_add_swiglu(uint32_t type, const void* wg, const void* wu, uint32_t rows, uint32_t cols,
                                      const float* x, uint32_t xs, uint32_t n_tok, const float* zg, const float* zu,
                                      uint32_t zs, float* y, uint32_t ys, const uint32_t* live_mask, void* stream) {
  if (!wg || !wu || !x || !zg || !zu || !y || !rows || !cols || !n_tok) return false;
  const cudaStream_t s = (cudaStream_t) stream;
  switch (type) {
    case quant::kQ4_0: return swiglu_by_tokens<quant::kQ4_0, true>(wg, wu, rows, cols, x, xs, n_tok, y, ys, s, zg, zu, zs, live_mask);
    case quant::kQ8_0: return swiglu_by_tokens<quant::kQ8_0, true>(wg, wu, rows, cols, x, xs, n_tok, y, ys, s, zg, zu, zs, live_mask);
    case quant::kBF16: return swiglu_by_tokens<quant::kBF16, true>(wg, wu, rows, cols, x, xs, n_tok, y, ys, s, zg, zu, zs, live_mask);
    default: return false;
  }
}
