/* SPDX-License-Identifier: MIT */
// mm (src/glimmer/gpu/mm.h): dense kernels live in mm.h, MoE grouped kernels in mm_group.h
#include <cmath>
#if defined(__CUDACC__)
#include <atomic>
#include <mutex>
#endif

#include "mm_kern.h"
#include "round.h"

extern "C" {

#include "mm.h"
}

namespace {

constexpr int kThreads = 256;
constexpr uint32_t kLowGridBlocks = 40;  // launch_gemm's PipeB bound: gfx1151's CU count

// a type's tile (mm.h's Shape) and its most column tiles, tuned on gfx1151. a shape is a type's for every token count
// - its K split is the sums' order, so a token's bits would otherwise depend on its batch. Q5_K's decode is the
// heaviest: small slabs, so more waves hide it. the IQ experts: 4 waves of 128-value slabs, each wave a long run of
// slabs and a 4-way sum at the end
template <quant::Type T> struct Tuned { using S = mm::Shape<128, 8, 8>; static constexpr int kMaxCt = 8; };
// a short row's shape (fewer than kShortCols columns): a type's own where measured, else S. a matrix's shape is its
// type's and its columns' alone, never its tokens' - the same sums at every count. Q6_K's: 8 waves of 64-value slabs,
// not 4 of 128 (a wave's longer run, a larger error)
constexpr uint32_t kShortCols = 2048;
template <quant::Type T> struct Short { using S = typename Tuned<T>::S; };
template <> struct Short<quant::kQ6_K> { using S = mm::Shape<64, 8, 4>; };
template <> struct Short<quant::kQ3_K> { using S = mm::Shape<64, 8, 4>; };
// BF16's short rows (Mini's loop gains and forgets: 64 columns, one slab - its one wave the row's sum)
#ifndef MM_BF16_SHORT
#define MM_BF16_SHORT 64, 1, 4
#endif
template <> struct Short<quant::kBF16> { using S = mm::Shape<MM_BF16_SHORT>; };
// a width the type's slab does not divide (Qwen3.8's mixers' up: 320 columns of Q8_0): 64-value slabs - a shape only
// such a width takes, so no matrix that tiled before changes
template <quant::Type T> struct Odd { using S = typename Short<T>::S; };
template <> struct Odd<quant::kQ8_0> { using S = mm::Shape<64, 2, 4>; };
template <> struct Odd<quant::kQ4_0> { using S = mm::Shape<64, 4, 4>; };
template <> struct Odd<quant::kQ4_1> { using S = mm::Shape<64, 4, 4>; };
template <quant::Type T>
constexpr bool odd(uint32_t cols) {
  return cols % (cols < kShortCols ? Short<T>::S::kSlab : Tuned<T>::S::kSlab) != 0;
}
template <> struct Tuned<quant::kQ8_0> { using S = mm::Shape<128, 8, 8>; static constexpr int kMaxCt = 4; };
template <> struct Tuned<quant::kQ5_K> { using S = mm::Shape<32, 8, 2>; static constexpr int kMaxCt = 8; };
template <> struct Tuned<quant::kQ5_KR> : Tuned<quant::kQ5_K> {};
template <> struct Tuned<quant::kIQ1_M> { using S = mm::Shape<128, 4, 8>; static constexpr int kMaxCt = 8; };
template <> struct Tuned<quant::kIQ2_XXS> { using S = mm::Shape<128, 4, 8>; static constexpr int kMaxCt = 8; };
template <> struct Tuned<quant::kIQ2_XS> { using S = mm::Shape<128, 4, 8>; static constexpr int kMaxCt = 8; };
template <> struct Tuned<quant::kIQ1_S> : Tuned<quant::kIQ1_M> {};   // not measured: the sibling's
template <> struct Tuned<quant::kIQ2_S> : Tuned<quant::kIQ2_XS> {};  // not measured: the sibling's
// Qwen3.8's expert types (tools/bench/mmsweep)
template <> struct Tuned<quant::kIQ3_XXS> { using S = mm::Shape<128, 8, 8>; static constexpr int kMaxCt = 8; };
// GSQ-RCO's Qwen4 experts (tools/bench/mmsweep: 512 x 2048 gate / up 118 GB/s, 2048 x 512 down 117; IQ3_XXS's 128 x 8 x 8
// reads the down at 82)
template <> struct Tuned<quant::kIQ3_S> { using S = mm::Shape<128, 4, 8>; static constexpr int kMaxCt = 8; };
template <> struct Tuned<quant::kIQ4_NL> { using S = mm::Shape<64, 4, 4>; static constexpr int kMaxCt = 8; };
template <> struct Tuned<quant::kIQ4_XS> { using S = mm::Shape<64, 4, 4>; static constexpr int kMaxCt = 8; };
// Q4_0 tuned on gfx1151 (glimmer1.7b-q4 + DFlash2-Q4_0-QAT): 128-val slabs (4 blocks, NR=4 decode_hn) + GEMM
template <> struct Tuned<quant::kQ4_0> { using S = mm::Shape<128, 4, 8>; static constexpr int kMaxCt = 4; };
template <> struct Tuned<quant::kQ4_1> { using S = mm::Shape<64, 4, 4>; static constexpr int kMaxCt = 8; };
template <> struct Tuned<quant::kQ2_0> { using S = mm::Shape<64, 8, 4>; static constexpr int kMaxCt = 8; };
template <> struct Tuned<quant::kQ2_K> : Tuned<quant::kQ2_0> {};
// Q3_K tuned on gfx1151 (Muse-Glimmer GSQ-RCO): 128 x 8 x 8 (+41% on 6656x19968 decode, +13-20% prefill vs 64 x 8 x 4;
// Short<kQ3_K> keeps 64 x 8 x 4 below 2048 cols)
template <> struct Tuned<quant::kQ3_K> { using S = mm::Shape<128, 8, 8>; static constexpr int kMaxCt = 8; };
// Wide dense IQ4_XS (cols >= 4096, e.g. Muse-Glimmer output.weight 202048x6656 & FFN): 128 x 4 x 8 (+12% decode,
// +8-13% prefill); leaves Qwen3.8/Qwen4 (cols <= 2560) on Tuned<kIQ4_XS> (64 x 4 x 4) bit-identical.
struct Iq4xsWide { using S = mm::Shape<128, 4, 8>; };
constexpr bool iq4xs_wide(uint32_t cols) { return cols >= 4096u && cols % 128u == 0u; }
// NVFP4 (Inkling-2's experts: 4,608 and 2,304 columns, whole 64-value slabs) not measured: Q2_0's, a 64-value block too.
// its values exact in f16 (6 significant bits, 2^-10 .. 2,688: decode_h rounds none); a tensor's own scale its role's
template <> struct Tuned<quant::kNVFP4> : Tuned<quant::kQ2_0> {};
// MXFP8 (Inkling-2's experts: Small's layers 40-47, Mini's 20-23; first unsloth's Engram tables, decode alone). its
// values exact in f16 where e4m3 x 2^(e - 127) is one: Inkling's (e -15 .. -10, |w| 2^-22 .. 0.375) all are -
// ink2_ref_gguf.py checks every expert's
template <> struct Tuned<quant::kMXFP8> { using S = mm::Shape<64, 4, 4>; static constexpr int kMaxCt = 8; };
// FP8_128 (Qwen4-35B-A3B-FP8 lossless 1x128 experts): 128-value slab = one FP8_128 block; 8 waves for cols >= 2048
// (gate/up: 2 passes, ~190-206 GB/s) and 4 waves for Short<kFP8_128> (down 512 cols: 1 pass, zero idle waves)
template <> struct Short<quant::kFP8_128> { using S = mm::Shape<128, 4, 8>; };
template <> struct Tuned<quant::kFP8_128> { using S = mm::Shape<128, 8, 8>; static constexpr int kMaxCt = 8; };
// Q4_128 (Hy4.1-flash-INT4 lossless gs=128 routed experts: 1536 cols = 12 slabs = 3 passes x 4 waves, zero idle waves)
template <> struct Tuned<quant::kQ4_128> { using S = mm::Shape<128, 4, 8>; static constexpr int kMaxCt = 8; };
// BF16 (Inkling-2-Mini's dense weights, as released): a value f16's where it is one - all but those below f16's
// normal range (each within 2^-25 of its own); not in mm_known's table (QTYPE_MM): a family takes it by name (ink2's
// mm_takes), the others' BF16 matrices their matvec's
#ifndef MM_BF16_SHAPE
#define MM_BF16_SHAPE 128, 8, 8
#endif
template <> struct Tuned<quant::kBF16> { using S = mm::Shape<MM_BF16_SHAPE>; static constexpr int kMaxCt = 8; };
template <> struct Tuned<quant::kBF16R> : Tuned<quant::kBF16> {};
// a long BF16 row whose 128-value slabs 9 waves divide evenly (Mini's 2,304 columns: q, gate, k, v, rel, the router,
// the head; the loop controls' down 4,608): 9 waves, each 2 slabs (4 for down); 3,072 columns (24 slabs: the output)
// keep 128 x 8 x 8. by its columns alone, so a matrix's every count
struct Bf16Nine { using S = mm::Shape<128, 9, 8>; };
constexpr bool bf16_nine(uint32_t cols) { return cols >= kShortCols && cols % (128 * 9) == 0; }
// glimmer1.7b v-r15's BF16 (2,048 columns: q, k, v, the gate, out, the convolution's in / out, the FFN's gate / up;
// 7,680: its down): 128 x 4 x 8 on the tile, never the gemm - the gemm reads a block's x again for every 64 rows, the
// tile its rows again for every 128 tokens: 2,048-token step's matrices 393 -> 269 ms (DESIGN.md, "0.17.1"). by its
// columns alone (Mini's BF16 has none of them: its shapes, its bits as they were)
struct Bf16Four { using S = mm::Shape<128, 4, 8>; };
constexpr uint32_t kBf16FourColsA = 2048u, kBf16FourColsB = 7680u;  // glimmer1.7b v-r15 BF16 matmul column sizes
constexpr bool bf16_four(uint32_t cols) { return cols == kBf16FourColsA || cols == kBf16FourColsB; }
// Qwen4-FP8's narrow BF16 matrices (hc_up: 256 cols, sh_down: 512 cols): multi-wave 64-slab shapes (leaving Mini's
// 64-col Short<kBF16> and glimmer1.7b's Bf16Four untouched)
struct Bf16256 { using S = mm::Shape<64, 4, 4>; };
struct Bf16512 { using S = mm::Shape<64, 8, 4>; };
// MM_BF16_SPLIT's (Hy4's: q_b 1,024 columns, the shared expert's down and routed_up 1,536): a row's sum in 8 or 4
// waves' parts. asked for, never by columns alone - Mistral 5's gdp_out is 1,536 x 3,072 too, its bits Short<kBF16>'s
struct Bf161024 { using S = mm::Shape<128, 8, 8>; };
struct Bf161536 { using S = mm::Shape<128, 4, 8>; };
constexpr bool bf16_256(uint32_t cols) { return cols == 256; }
constexpr bool bf16_512(uint32_t cols) { return cols == 512; }
// UD-Q4_K_XL's expert types, on the register-A path (mm.h's kRegA): Q4_K 32 x 16 x 2 (its 2,560-column rows' 80
// slabs for 16 waves to share: the decode's latency hidden; a 32-value slab's lane holds 2 chunks, so U 2 at most),
// Q5_1 32 x 8 x 2 (its 640-column down: 20 slabs too few for 16). the 64-value slabs through LDS were not taken: they
// moved the perplexity up (DESIGN.md, "UD-Q4_K_XL")
template <> struct Tuned<quant::kQ4_K> { using S = mm::Shape<32, 16, 2>; static constexpr int kMaxCt = 8; };
template <> struct Tuned<quant::kQ5_1> { using S = mm::Shape<32, 8, 2>; static constexpr int kMaxCt = 8; };
using mm::kF16Max;

// a thread a value: to f16 (the rows past n zero)
__global__ void x16_kernel(const float* x, uint32_t xs, uint32_t n, uint32_t cols, gl_f16* x16, int32_t* overflow) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  const uint32_t t = (uint32_t) (i / cols), c = (uint32_t) (i % cols);
  if (t >= (n + mm::kTile - 1) / mm::kTile * mm::kTile) return;
  mm::x16_put(x16, t, c, cols, t < n ? x[(uint64_t) t * xs + c] : 0.0f, overflow);  // past f16: refused at the end
}

// the same values 8 a thread (x 16-byte aligned, xs a whole float4s): two float4 loads, the 8 halves one 16-byte
// store (a fragment row's half: contiguous in the tiled layout), 32-bit indices, the overflow flag once - each value
// x16_put's conversion: the same bits
constexpr uint32_t kX16Vec = 8;
__global__ void x16_vec_kernel(const float* x, uint32_t xs, uint32_t n, uint32_t cols, gl_f16* x16, int32_t* overflow) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  const uint32_t per = cols / kX16Vec, t = (uint32_t) (i / per), c = (uint32_t) (i % per) * kX16Vec;
  if (t >= (n + mm::kTile - 1) / mm::kTile * mm::kTile) return;
  float4 a = make_float4(0, 0, 0, 0), b = a;
  if (t < n) {
    const float4* p = (const float4*) (x + (uint64_t) t * xs + c);
    a = p[0], b = p[1];
  }
  const float v[kX16Vec] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  __attribute__((aligned(16))) gl_f16 h[kX16Vec];
  bool bad = false;
#pragma unroll
  for (uint32_t e = 0; e < kX16Vec; e++) bad |= !(fabsf(v[e]) <= mm::kF16Max), h[e] = (gl_f16) v[e];
  if (bad) atomicOr(overflow, 1);
  *(uint4*) (x16 + mm::x16_at(t, c, cols)) = *(const uint4*) h;
}

// the attention's output to f16 on the way to wo_a: a wave an FP8 block of a token's row, a lane a value - each
// head's last rope_dim values rotated back (a pair's lanes trading theirs), the block rounded to FP8, then to f16.
// caches rope_dim/2 (cos, -sin) pairs in LDS per block (128x fewer trig calls on prefill, 8x fewer on decode).
// ops_rope's, ops_fp8_round's and x16_kernel's expressions in their order, so the same bits as the three
constexpr uint32_t kAttnMaxRopeHalf = 256;
__global__ void x16_attn_kernel(const float* x, uint32_t xs, uint32_t n, uint32_t cols, uint32_t head_dim,
                                uint32_t rope_dim, const float* freqs, const int32_t* pos, gl_f16* x16,
                                int32_t* overflow) {
  static_assert(kThreads % rnd::kFp8Block == 0, "whole waves");
  constexpr uint32_t kWaves = kThreads / rnd::kFp8Block;
  __shared__ float s_cs[kAttnMaxRopeHalf], s_sn[kAttnMaxRopeHalf];
  const uint32_t t = blockIdx.y, tid = threadIdx.x;
  const uint32_t half_rd = rope_dim / 2u, r0 = head_dim - rope_dim;
  const bool cached = t < n && half_rd > 0u && half_rd <= kAttnMaxRopeHalf;
  if (cached) {
    const float p_tok = (float) pos[t];
    for (uint32_t p = tid; p < half_rd; p += kThreads) {
      const float ang = p_tok * freqs[p];
      s_cs[p] = cosf(ang), s_sn[p] = -sinf(ang);
    }
  }
  __syncthreads();
  const uint32_t lane = tid % rnd::kFp8Block, wave = tid / rnd::kFp8Block, per_row = cols / rnd::kFp8Block;
  bool over = false;
  for (uint32_t blk = blockIdx.x * kWaves + wave; blk < per_row; blk += gridDim.x * kWaves) {
    const uint32_t c = blk * rnd::kFp8Block + lane;
    float v = 0.0f;
    if (t < n) {
      v = x[(uint64_t) t * xs + c];
      const uint32_t d = c % head_dim;
      if (d >= r0) {  // the whole block in the rope's part (r0 a multiple of the block: the launch checks)
        const float other = gl_shfl_xor(v, 1, rnd::kFp8Block);
        const uint32_t idx = (d - r0) / 2u;
        float cs, sn;
        if (cached) {
          cs = s_cs[idx], sn = s_sn[idx];
        } else {
          const float ang = (float) pos[t] * freqs[idx];
          cs = cosf(ang), sn = -sinf(ang);
        }
        const float a = lane & 1 ? other : v, b = lane & 1 ? v : other;
        v = lane & 1 ? a * sn + b * cs : a * cs - b * sn;
      }
      v = rnd::fp8_block(v);
    }
    over |= !(fabsf(v) <= kF16Max);
    gl_keep(v);
    x16[mm::x16_at(t, c, cols)] = (gl_f16) v;
  }
  if (over) atomicOr(overflow, 1);
}

// slot s: row idx[s] of x (-1: zero), to f16 - a thread 8 adjacent columns of a slot (half a fragment's row: 16
// bytes, x16_at's contiguous run), threads in the tiled order so a wave's stores fill whole lines; each value
// x16_put's rounding and flag, so the same bytes as a value a thread (whose 2-byte stores scatter)
constexpr uint32_t kRun = 8;
__global__ void x16_rows_kernel(const float* x, uint32_t xs, const int32_t* idx, uint32_t slots, uint32_t cols,
                                gl_f16* x16, int32_t* overflow) {
  const uint64_t o = ((uint64_t) blockIdx.x * kThreads + threadIdx.x) * kRun;  // the run's first half, tiled
  const uint64_t tile = (uint64_t) mm::kTile * cols;
  const uint32_t in = (uint32_t) (o % tile), frag = in % mm::kFrag;
  const uint32_t t = (uint32_t) (o / tile) * mm::kTile + frag / mm::kTile;
  if (t >= slots) return;
  const uint32_t c = in / mm::kFrag * mm::kTile + frag % mm::kTile;
  const int32_t r = idx[t];
  float v[kRun] = {};
  if (r >= 0) {
    const float4* p = (const float4*) (x + (uint64_t) r * xs + c);
    const float4 a = p[0], b = p[1];
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
  }
  bool over = false;
  gl_f16 h[kRun];
  for (uint32_t j = 0; j < kRun; j++) over |= !(fabsf(v[j]) <= mm::kF16Max), h[j] = (gl_f16) v[j];
  if (over) atomicOr(overflow, 1);
  __builtin_memcpy(x16 + o, h, sizeof h);
}

// the column tiles a block takes (a weight slab decoded once for CT WMMAs): as many as the tokens need, up to the
// type's most
template <quant::Type T>
uint32_t col_tiles(uint32_t n) {
  const uint32_t want = n <= mm::kTile ? 1 : n <= 2 * mm::kTile ? 2 : n <= 4 * mm::kTile ? 4 : 8;
  return want < (uint32_t) Tuned<T>::kMaxCt ? want : (uint32_t) Tuned<T>::kMaxCt;
}

/* one matrix (w[1] NULL) or a pair on the same x16 */
struct Mats {
  const void* w[2];
  uint32_t rows[2];
  float* y[2];
  uint32_t ys[2];
};

template <quant::Type T>
constexpr bool kGemm =
    T == quant::kQ6_K || T == quant::kQ8_0 || T == quant::kQ4_0 || T == quant::kQ4_1 || T == quant::kNVFP4 ||
    T == quant::kBF16 || T == quant::kBF16R || T == quant::kMXFP8 || T == quant::kFP8_128 || T == quant::kQ4_128 ||
    T == quant::kQ5_K || T == quant::kQ5_KR || T == quant::kQ4_K || T == quant::kIQ4_XS || T == quant::kIQ1_M ||
    T == quant::kIQ1_S || T == quant::kIQ2_XXS || T == quant::kIQ2_XS || T == quant::kIQ2_S || T == quant::kQ2_0 ||
    T == quant::kQ2_K || T == quant::kIQ3_XXS || T == quant::kIQ3_S || T == quant::kQ3_K || T == quant::kIQ4_NL ||
    T == quant::kMXFP4;
#if defined(__CUDACC__)
constexpr int kGemmRm = 2, kGemmRn = 2, kGemmWr = 2, kGemmWc = 4;
#else
constexpr int kGemmRm = 2, kGemmRn = 4, kGemmWr = 2, kGemmWc = 4;
#endif
template <quant::Type T>
struct GemmPlan {
  static constexpr int Rm = kGemmRm, Rn = kGemmRn, Wr = kGemmWr, Wc = kGemmWc;
  static constexpr bool Pipe = false;
};
#if defined(__CUDACC__)
template <> struct GemmPlan<quant::kBF16> { static constexpr int Rm = 2, Rn = 1, Wr = 2, Wc = 4; static constexpr bool Pipe = true; };
template <> struct GemmPlan<quant::kBF16R> { static constexpr int Rm = 2, Rn = 1, Wr = 2, Wc = 4; static constexpr bool Pipe = true; };
template <> struct GemmPlan<quant::kFP8_128> { static constexpr int Rm = 2, Rn = 1, Wr = 2, Wc = 4; static constexpr bool Pipe = true; };
template <> struct GemmPlan<quant::kQ8_0> { static constexpr int Rm = 2, Rn = 1, Wr = 2, Wc = 4; static constexpr bool Pipe = true; };
template <> struct GemmPlan<quant::kQ4_0> { static constexpr int Rm = 2, Rn = 1, Wr = 2, Wc = 4; static constexpr bool Pipe = false; };
#else
struct GemmRowsPlan { static constexpr int Rm = 4, Rn = 2, Wr = 1, Wc = 8; static constexpr bool Pipe = true; };
template <> struct GemmPlan<quant::kFP8_128> : GemmRowsPlan {};
template <> struct GemmPlan<quant::kBF16> : GemmRowsPlan {};
#endif
constexpr uint32_t kGemmMinTokens = 4 * mm::kTile;

template <quant::Type T, bool Split = false, typename Fn>
bool with_shape(uint32_t cols, Fn&& fn) {
  if constexpr (Split) {
    static_assert(T == quant::kBF16, "MM_BF16_SPLIT's type");
    if (cols == 1024) return fn(Bf161024{}, std::true_type{});
    if (cols == 1536) return fn(Bf161536{}, std::true_type{});
  }
  if constexpr (T == quant::kBF16R)
    if (cols < 2048 || cols > 16384 || (cols & (cols - 1))) return false;
  if constexpr (T == quant::kBF16) {
    if (bf16_four(cols)) return fn(Bf16Four{}, std::false_type{});
    if (bf16_nine(cols)) return fn(Bf16Nine{}, std::true_type{});
    if (bf16_256(cols)) return fn(Bf16256{}, std::true_type{});
    if (bf16_512(cols)) return fn(Bf16512{}, std::true_type{});
  }
  if constexpr (T == quant::kIQ4_XS) {
    if (iq4xs_wide(cols)) return fn(Iq4xsWide{}, std::bool_constant<kGemm<T>>{});
  }
  if constexpr (Odd<T>::S::kSlab < Tuned<T>::S::kSlab) {
    if (odd<T>(cols)) return fn(Odd<T>{}, std::false_type{});
  }
  if constexpr (!std::is_same_v<typename Short<T>::S, typename Tuned<T>::S>) {
    if (cols < kShortCols) return fn(Short<T>{}, std::bool_constant<kGemm<T>>{});
  }
  return fn(Tuned<T>{}, std::bool_constant<kGemm<T>>{});
}

#if defined(__CUDACC__)
// Per-device scratch ring for CUDA CT==1 small-row split-wave matmuls (kernel_split / kernel_silu_split).
// 16 slots * 64 tiles * 8 waves * 256 floats = 8 MiB per device (lazily allocated once; race-free across streams).
constexpr int kSplitMaxDevs = 16;
constexpr uint32_t kSplitSlots = 16;
constexpr uint32_t kSplitMaxTiles = 64;
constexpr uint32_t kSplitMaxWaves = 8;
constexpr size_t kSplitPartStride = (size_t) kSplitMaxTiles * kSplitMaxWaves * (4u * mm::kWave);

struct SplitRing {
  std::mutex mu;
  float* part = nullptr;
  uint32_t* done = nullptr;
  std::atomic<uint32_t> next{0};
  bool failed = false;
};
static SplitRing g_split_ring[kSplitMaxDevs];

static bool split_slot_get(cudaStream_t s, float** part_out, uint32_t** done_out) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kSplitMaxDevs) return false;
  SplitRing& r = g_split_ring[dev];
  if (!r.part) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return false;
    std::lock_guard<std::mutex> lk(r.mu);
    if (!r.part && !r.failed) {
      float* p = nullptr;
      uint32_t* d = nullptr;
      const size_t pbytes = (size_t) kSplitSlots * kSplitPartStride * sizeof(float);
      const size_t dbytes = (size_t) kSplitSlots * kSplitMaxTiles * sizeof(uint32_t);
      if (cudaMalloc((void**) &p, pbytes) == cudaSuccess && cudaMalloc((void**) &d, dbytes) == cudaSuccess &&
          cudaMemset(d, 0, dbytes) == cudaSuccess) {
        r.part = p;
        r.done = d;
      } else {
        if (p) (void) cudaFree(p);
        if (d) (void) cudaFree(d);
        r.failed = true;
      }
    }
    if (!r.part) return false;
  }
  const uint32_t slot = r.next.fetch_add(1u, std::memory_order_relaxed) & (kSplitSlots - 1u);
  *part_out = r.part + (size_t) slot * kSplitPartStride;
  *done_out = r.done + (size_t) slot * kSplitMaxTiles;
  return true;
}

template <quant::Type T>
constexpr bool kSplitType = T == quant::kQ8_0 || T == quant::kBF16 || T == quant::kBF16R || T == quant::kFP8_128;
#endif

template <quant::Type T, int CT, typename S>
bool launch_shape(const Mats& m, uint32_t cols, const void* x16, uint32_t n, cudaStream_t s) {
  const uint32_t z = (n + mm::kTile * CT - 1) / (mm::kTile * CT), rows = m.rows[0] > m.rows[1] ? m.rows[0] : m.rows[1];
  const uint32_t rt = rows / mm::kTile, nm = m.w[1] ? 2u : 1u;
#if defined(__CUDACC__)
  if constexpr (CT == 1 && kSplitType<T> && S::kWaves >= 4 && S::kWaves <= (int) kSplitMaxWaves) {
    if (z == 1u && n <= 8u && rt <= 32u && rt * nm <= kSplitMaxTiles && cols >= (uint32_t) S::kSlab * (uint32_t) S::kWaves) {
      float* part = nullptr;
      uint32_t* done = nullptr;
      if (split_slot_get(s, &part, &done)) {
        mm::kernel_split<T, S><<<dim3(rt, (uint32_t) S::kWaves, nm), mm::kWave, 0, s>>>(
            (const uint8_t*) m.w[0], (const uint8_t*) m.w[1], m.rows[0], m.rows[1], cols, (const gl_f16*) x16, n,
            m.y[0], m.y[1], m.ys[0], m.ys[1], part, done);
        return cudaGetLastError() == cudaSuccess;
      }
    }
  }
  if constexpr (CT == 1 && (((T == quant::kQ8_0 || T == quant::kQ4_0 || T == quant::kFP8_128) && S::kSlab == 128) ||
                            ((T == quant::kBF16 || T == quant::kBF16R) && (S::kSlab == 64 || S::kSlab == 128)))) {
    const uint32_t rt_max = (T == quant::kBF16 || T == quant::kBF16R) ? 256u : 512u;
    if (z == 1u && n <= 8u && (T == quant::kQ4_0 || rt <= rt_max)) {
      mm::kernel_n8<T, S><<<dim3(rt, nm, 1u), mm::kWave * S::kWaves, 0, s>>>(
          (const uint8_t*) m.w[0], (const uint8_t*) m.w[1], m.rows[0], m.rows[1], cols, (const gl_f16*) x16, n,
          m.y[0], m.y[1], m.ys[0], m.ys[1]);
      return cudaGetLastError() == cudaSuccess;
    }
  }
#endif
  mm::kernel<T, S, CT><<<dim3(rt, nm, z), mm::kWave * S::kWaves, 0, s>>>(
      (const uint8_t*) m.w[0], (const uint8_t*) m.w[1], m.rows[0], m.rows[1], cols, (const gl_f16*) x16, n, m.y[0],
      m.y[1], m.ys[0], m.ys[1]);
  return cudaGetLastError() == cudaSuccess;
}

template <quant::Type T, class S = typename Tuned<T>::S>
bool launch_gemm(const Mats& m, uint32_t cols, const void* x16, uint32_t n, cudaStream_t s) {
  using P = GemmPlan<T>;
  constexpr uint32_t BM = mm::kTile * P::Rm * P::Wr, BN = mm::kTile * P::Rn * P::Wc;
  const uint32_t rows = m.rows[0] > m.rows[1] ? m.rows[0] : m.rows[1];
  const uint32_t gx = (rows + BM - 1) / BM, gy = m.w[1] ? 2u : 1u, gz = (n + BN - 1) / BN;
  // a grid of at most kLowGridBlocks (e.g. hc_down 256x8192) leaves CUs idle whatever its registers: its x16 loads
  // double-buffered (PipeB) to hide their latency; wider grids keep the single-buffered loop and its occupancy
  if constexpr (!gl_cuda && T != quant::kBF16 && T != quant::kBF16R) {
    if (gx * gy * gz <= kLowGridBlocks) {
      mm::gemm_kernel<T, S, P::Rm, P::Rn, P::Wr, P::Wc, true>
          <<<dim3(gx, gy, gz), 256, 0, s>>>(
              (const uint8_t*) m.w[0], (const uint8_t*) m.w[1], m.rows[0], m.rows[1], cols, (const gl_f16*) x16, n,
              m.y[0], m.y[1], m.ys[0], m.ys[1]);
      return cudaGetLastError() == cudaSuccess;
    }
  }
  mm::gemm_kernel<T, S, P::Rm, P::Rn, P::Wr, P::Wc, P::Pipe>
      <<<dim3(gx, gy, gz), 256, 0, s>>>(
          (const uint8_t*) m.w[0], (const uint8_t*) m.w[1], m.rows[0], m.rows[1], cols, (const gl_f16*) x16, n,
          m.y[0], m.y[1], m.ys[0], m.ys[1]);
  return cudaGetLastError() == cudaSuccess;
}

template <quant::Type T, bool Split = false>
bool launch(const Mats& m, uint32_t cols, const void* x16, uint32_t n, cudaStream_t s) {
  for (int i = 0; i < (m.w[1] ? 2 : 1); i++)
    if (m.rows[i] % mm::kTile || (n > 1 && m.ys[i] < m.rows[i])) return false;
  if (cols % quant::Block<T>::values) return false;
  return with_shape<T, Split>(cols, [&](auto tag, auto allow_gemm) {
    using S = typename decltype(tag)::S;
    if (cols % S::kSlab) return false;
    if constexpr (decltype(allow_gemm)::value) {
      if (n > kGemmMinTokens) {
#if defined(__CUDACC__)
        using P = GemmPlan<T>;
        constexpr uint32_t BM = mm::kTile * P::Rm * P::Wr, BN = mm::kTile * P::Rn * P::Wc;
        const uint32_t rows = m.rows[0] > m.rows[1] ? m.rows[0] : m.rows[1];
        const uint32_t gblks = ((rows + BM - 1u) / BM) * (m.w[1] ? 2u : 1u) * ((n + BN - 1u) / BN);
        if (gblks < 96u && n <= 256u) return launch_shape<T, 4, S>(m, cols, x16, n, s);
#else
        if (n <= 128u) {
          if constexpr (T == quant::kBF16 || T == quant::kBF16R) {
            const uint32_t rows = m.rows[0] > m.rows[1] ? m.rows[0] : m.rows[1];
            const uint32_t gx = (rows + 63u) / 64u, gy = m.w[1] ? 2u : 1u;
            if (gx * gy >= 20u) {
              mm::gemm_kernel<T, S, 2, 2, 2, 4, false><<<dim3(gx, gy, 1u), 256, 0, s>>>(
                  (const uint8_t*) m.w[0], (const uint8_t*) m.w[1], m.rows[0], m.rows[1], cols, (const gl_f16*) x16,
                  n, m.y[0], m.y[1], m.ys[0], m.ys[1]);
              return cudaGetLastError() == cudaSuccess;
            }
          }
          return launch_shape<T, 4, S>(m, cols, x16, n, s);
        }
#endif
        return launch_gemm<T, S>(m, cols, x16, n, s);
      }
      // Tall Q4_0 matrices (e.g. DFly2.1 layers + lm_head 120832x3072) at multi-stream N=17..64: gemm_kernel beats
      // tile<CT=2/4> (+18% at N=32, +34% at N=64, 0 spills, 0-ULP identical). On HIP, BN=64 (2,1,2,4,PipeB) avoids
      // launch_gemm's BN=256 (75% dead column waves at N=33..64).
      if constexpr (T == quant::kQ4_0) {
        const uint32_t rows = m.rows[0] > m.rows[1] ? m.rows[0] : m.rows[1];
        if (n > 2u * mm::kTile) {
#if !defined(__CUDACC__)
          if (rows >= 3072u) {
            const uint32_t gx = (rows + 63u) / 64u, gy = m.w[1] ? 2u : 1u, gz = (n + 63u) / 64u;
            mm::gemm_kernel<T, S, 2, 1, 2, 4, true><<<dim3(gx, gy, gz), 256, 0, s>>>(
                (const uint8_t*) m.w[0], (const uint8_t*) m.w[1], m.rows[0], m.rows[1], cols, (const gl_f16*) x16, n,
                m.y[0], m.y[1], m.ys[0], m.ys[1]);
            return cudaGetLastError() == cudaSuccess;
          }
#else
          if (rows >= 8192u) return launch_gemm<T, S>(m, cols, x16, n, s);
#endif
        } else if (rows >= 8192u && n > mm::kTile) {
          const uint32_t gx = (rows + 63u) / 64u, gy = m.w[1] ? 2u : 1u, gz = (n + 31u) / 32u;
          mm::gemm_kernel<T, S, 1, 1, 4, 2, true><<<dim3(gx, gy, gz), 256, 0, s>>>(
              (const uint8_t*) m.w[0], (const uint8_t*) m.w[1], m.rows[0], m.rows[1], cols, (const gl_f16*) x16, n,
              m.y[0], m.y[1], m.ys[0], m.ys[1]);
          return cudaGetLastError() == cudaSuccess;
        }
      }
    }
    switch (col_tiles<T>(n)) {
      case 1: return launch_shape<T, 1, S>(m, cols, x16, n, s);
      case 2: return launch_shape<T, 2, S>(m, cols, x16, n, s);
      case 4: return launch_shape<T, 4, S>(m, cols, x16, n, s);
      default:
        if constexpr (!decltype(allow_gemm)::value) return launch_shape<T, Tuned<T>::kMaxCt, S>(m, cols, x16, n, s);
        else return false;
    }
  });
}

template <quant::Type T, int CT, typename S>
bool silu_shape(const void* w, uint32_t rows, uint32_t cols, const void* x16, uint32_t n, float* y, uint32_t ys,
                mm::Silu ep, cudaStream_t s) {
  const uint32_t z = (n + mm::kTile * CT - 1) / (mm::kTile * CT), rt = rows / mm::kTile;
#if defined(__CUDACC__)
  if constexpr (CT == 1 && kSplitType<T> && S::kWaves >= 4 && S::kWaves <= (int) kSplitMaxWaves) {
    if (z == 1u && n <= 8u && rt <= kSplitMaxTiles && cols >= (uint32_t) S::kSlab * (uint32_t) S::kWaves) {
      float* part = nullptr;
      uint32_t* done = nullptr;
      if (split_slot_get(s, &part, &done)) {
        mm::kernel_silu_split<T, S><<<dim3(rt, (uint32_t) S::kWaves, 1u), mm::kWave, 0, s>>>(
            (const uint8_t*) w, rows, cols, (const gl_f16*) x16, n, y, ys, ep, part, done);
        return cudaGetLastError() == cudaSuccess;
      }
    }
  }
#endif
  mm::kernel_silu<T, S, CT><<<dim3(rt, 1, z), mm::kWave * S::kWaves, 0, s>>>(
      (const uint8_t*) w, rows, cols, (const gl_f16*) x16, n, y, ys, ep);
  return cudaGetLastError() == cudaSuccess;
}

template <quant::Type T>
bool silu_launch(const void* w, uint32_t rows, uint32_t cols, const void* x16, uint32_t n, float* y, uint32_t ys,
                 mm::Silu ep, cudaStream_t s) {
  if (rows % mm::kTile || (n > 1 && ys < rows) || cols % quant::Block<T>::values) return false;
  return with_shape<T>(cols, [&](auto tag, auto allow_gemm) {
    using S = typename decltype(tag)::S;
    if (cols % S::kSlab) return false;
    if constexpr (decltype(allow_gemm)::value)
      if (n > kGemmMinTokens) return false;
    switch (col_tiles<T>(n)) {
      case 1: return silu_shape<T, 1, S>(w, rows, cols, x16, n, y, ys, ep, s);
      case 2: return silu_shape<T, 2, S>(w, rows, cols, x16, n, y, ys, ep, s);
      case 4: return silu_shape<T, 4, S>(w, rows, cols, x16, n, y, ys, ep, s);
      default: return false;  // mm_run_silu / mm_run_x16 reject n > MM_SILU_MAX_TOKENS (64)
    }
  });
}

// mm_batch's launch: the shape with_shape takes at its counts (n <= kGemmMinTokens: the tile's, never the gemm)
template <quant::Type T, int CT, typename S>
bool batch_shape(const mm::Parts& p, uint32_t count, uint32_t total_tiles, uint32_t cols, uint32_t n, cudaStream_t s) {
  const uint32_t z = (n + mm::kTile * CT - 1) / (mm::kTile * CT);
#if defined(__CUDACC__)
  if constexpr (CT == 1 && (((T == quant::kQ8_0 || T == quant::kQ4_0 || T == quant::kFP8_128) && S::kSlab == 128) ||
                            ((T == quant::kBF16 || T == quant::kBF16R) && (S::kSlab == 64 || S::kSlab == 128)))) {
    const uint32_t rt_max = (T == quant::kBF16 || T == quant::kBF16R) ? 256u : 512u;
    if (z == 1u && n <= 8u && (T == quant::kQ4_0 || total_tiles <= rt_max)) {
      mm::batch_n8_kernel<T, S><<<dim3(total_tiles, 1, 1), mm::kWave * S::kWaves, 0, s>>>(p, count, cols, n);
      return cudaGetLastError() == cudaSuccess;
    }
  }
#endif
  mm::batch_kernel<T, S, CT><<<dim3(total_tiles, 1, z), mm::kWave * S::kWaves, 0, s>>>(p, count, cols, n);
  return cudaGetLastError() == cudaSuccess;
}

template <quant::Type T>
bool batch(mm::Parts p, uint32_t count, uint32_t cols, uint32_t n, cudaStream_t s) {
  uint32_t total_tiles = 0;
  for (uint32_t i = 0; i < count; i++) {  // launch()'s refusals, each part
    if (!p.rows[i] || p.rows[i] % mm::kTile || (n > 1 && p.ys[i] < p.rows[i]) || !p.w[i] || !p.x16[i] || !p.y[i])
      return false;
    total_tiles += p.rows[i] / mm::kTile;
    p.tile_end[i] = total_tiles;
  }
  if (cols % quant::Block<T>::values) return false;
  return with_shape<T>(cols, [&](auto tag, auto) {
    using S = typename decltype(tag)::S;
    if (cols % S::kSlab) return false;
    switch (col_tiles<T>(n)) {
      case 1: return batch_shape<T, 1, S>(p, count, total_tiles, cols, n, s);
      case 2: return batch_shape<T, 2, S>(p, count, total_tiles, cols, n, s);
      case 4: return batch_shape<T, 4, S>(p, count, total_tiles, cols, n, s);
      default: return false;  // mm_batch routes n > MM_BATCH_TOKENS (64) to run()
    }
  });
}

template <quant::Type T, int CT, typename S>
bool batch_x16_shape(const mm::PartsX16& px, uint32_t count, uint32_t total_tiles, uint32_t cols, uint32_t n,
                     cudaStream_t s) {
  const uint32_t z = (n + mm::kTile * CT - 1) / (mm::kTile * CT);
  mm::batch_x16_kernel<T, S, CT><<<dim3(total_tiles, 1, z), mm::kWave * S::kWaves, 0, s>>>(px, count, cols, n);
  return cudaGetLastError() == cudaSuccess;
}

template <quant::Type T>
bool batch_x16(mm::PartsX16 px, uint32_t count, uint32_t cols, uint32_t n, cudaStream_t s) {
  uint32_t total_tiles = 0;
  for (uint32_t i = 0; i < count; i++) {
    if (!px.p.rows[i] || px.p.rows[i] % mm::kTile || (px.p.y[i] && n > 1 && px.p.ys[i] < px.p.rows[i]) || !px.p.w[i] ||
        !px.p.x16[i] || !px.x16_out[i] || px.x16_out[i] == px.p.x16[i])
      return false;
    total_tiles += px.p.rows[i] / mm::kTile;
    px.p.tile_end[i] = total_tiles;
  }
  if (cols % quant::Block<T>::values) return false;
  return with_shape<T>(cols, [&](auto tag, auto) {
    using S = typename decltype(tag)::S;
    if (cols % S::kSlab) return false;
    switch (col_tiles<T>(n)) {
      case 1: return batch_x16_shape<T, 1, S>(px, count, total_tiles, cols, n, s);
      case 2: return batch_x16_shape<T, 2, S>(px, count, total_tiles, cols, n, s);
      case 4: return batch_x16_shape<T, 4, S>(px, count, total_tiles, cols, n, s);
      default: return false;
    }
  });
}

#define MM_GROUP_TYPES(X)                                                                                    \
  X(kQ8_0) X(kQ5_K) X(kQ5_KR) X(kQ6_K) X(kIQ1_M) X(kIQ2_XXS) X(kIQ2_XS) X(kIQ1_S) X(kIQ2_S) X(kIQ3_XXS)      \
      X(kIQ3_S) X(kIQ4_NL) X(kQ4_0) X(kQ4_1) X(kIQ4_XS) X(kQ2_0) X(kQ2_K) X(kQ3_K) X(kQ4_K) X(kQ5_1) X(kMXFP4)        \
      X(kMXFP8) X(kFP8_128) X(kQ4_128) X(kNVFP4)
#define MM_TYPES(X) X(kQ4_0) X(kQ4_1) X(kQ8_0) X(kQ4_K) X(kQ5_K) X(kQ6_K) X(kBF16)

bool run(uint32_t type, const Mats& m, uint32_t cols, const void* x16, uint32_t n, cudaStream_t s,
         uint32_t max_n = MM_MAX_TOKENS) {
  if (!m.w[0] || !m.y[0] || !x16 || !cols || !n || n > max_n || !m.rows[0] || (m.w[1] && (!m.rows[1] || !m.y[1])))
    return false;
    switch (type) {
#define RUN(t) \
  case quant::t: return launch<quant::t>(m, cols, x16, n, s);
    MM_TYPES(RUN)
#undef RUN
    case MM_BF16_SPLIT: return launch<quant::kBF16, true>(m, cols, x16, n, s);
    default: return false;
  }
}

}  // namespace

// the table's types, and the repacked types the forward makes at load (no file's type: no row)
extern "C" bool mm_known(uint32_t type) {
  return type == quant::kQ4_0 || type == quant::kQ4_1 || type == quant::kQ8_0 || type == quant::kQ4_K || type == quant::kQ5_K || type == quant::kQ6_K || type == quant::kBF16;
}

template <quant::Type T>
bool fits(uint32_t rows, uint32_t cols) {
  if (!rows || !cols || (rows % mm::kTile) || (cols % quant::Block<T>::values)) return false;
  return with_shape<T>(cols, [&](auto tag, auto) { return cols % decltype(tag)::S::kSlab == 0; });
}

extern "C" bool mm_fits(uint32_t type, uint32_t rows, uint32_t cols) {
  switch (type) {
#define FITS(t) \
  case quant::t: return fits<quant::t>(rows, cols);
    MM_TYPES(FITS)
#undef FITS
    default: return false;
  }
}

extern "C" bool mm_split(uint32_t type, uint32_t cols, uint32_t* slab, uint32_t* waves) {
  if (!slab || !waves) return false;
  const auto put = [&](auto tag, auto) {
    using S = typename decltype(tag)::S;
    *slab = S::kSlab, *waves = S::kWaves;
    return cols % S::kSlab == 0;
  };
  switch (type) {
#define SPLIT(t) \
  case quant::t: return cols && cols % quant::Block<quant::t>::values == 0 && with_shape<quant::t>(cols, put);
    MM_TYPES(SPLIT)
#undef SPLIT
    default: return false;
  }
}

template <quant::Type T>
bool gemm_runs(uint32_t rows, uint32_t cols, uint32_t n) {
  if (!fits<T>(rows, cols) || n <= kGemmMinTokens || n > MM_MAX_TOKENS) return false;
  return with_shape<T>(cols, [&](auto tag, auto allow_gemm) {
    return decltype(allow_gemm)::value && cols >= (uint32_t) decltype(tag)::S::kSlab;
  });
}

extern "C" bool mm_gemm(uint32_t type, uint32_t rows, uint32_t cols, uint32_t n) {
  switch (type) {
#define GEMM(t) \
  case quant::t: return gemm_runs<quant::t>(rows, cols, n);
    MM_TYPES(GEMM)
#undef GEMM
    default: return false;
  }
}

extern "C" uint32_t mm_col_tiles(uint32_t type, uint32_t n) {
  switch (type) {
#define TILES(t) \
  case quant::t: return col_tiles<quant::t>(n);
    MM_TYPES(TILES)
#undef TILES
    default: return 0;
  }
}

extern "C" bool mm_x16(const float* x, uint32_t xs, uint32_t n, uint32_t cols, void* x16, int32_t* overflow,
                       void* stream) {
  if (!x || !x16 || !overflow || !n || n > MM_MAX_TOKENS || !cols || cols % mm::kTile || (n > 1 && xs < cols))
    return false;
  const uint64_t work = (uint64_t) (n + mm::kTile - 1) / mm::kTile * mm::kTile * cols;  // whole tiles: past n, zero
  if ((uintptr_t) x % 16 == 0 && xs % 4 == 0 && (uintptr_t) x16 % 16 == 0) {
    const uint64_t blocks = (work / kX16Vec + kThreads - 1) / kThreads;
    if (blocks > 0xffffffffu) return false;
    x16_vec_kernel<<<(unsigned) blocks, kThreads, 0, (cudaStream_t) stream>>>(
        x, xs, n, cols, (gl_f16*) x16, overflow);
  } else {
    const uint64_t blocks = (work + kThreads - 1) / kThreads;
    if (blocks > 0xffffffffu) return false;
    x16_kernel<<<(unsigned) blocks, kThreads, 0, (cudaStream_t) stream>>>(
        x, xs, n, cols, (gl_f16*) x16, overflow);
  }
  return cudaGetLastError() == cudaSuccess;
}

extern "C" bool mm_x16_attn(const float* x, uint32_t xs, uint32_t n, uint32_t cols, uint32_t head_dim,
                            uint32_t rope_dim, const float* freqs, const int32_t* pos, void* x16, int32_t* overflow,
                            void* stream) {
  const uint32_t blk = rnd::kFp8Block;
  if (!x || !x16 || !overflow || (rope_dim && (!freqs || !pos)) || !n || n > MM_MAX_TOKENS || !cols ||
      cols % mm::kTile || (n > 1 && xs < cols) || !head_dim || cols % head_dim || head_dim % blk ||
      rope_dim > head_dim || rope_dim % 2 || (head_dim - rope_dim) % blk)
    return false;
  const uint32_t padded_n = (n + mm::kTile - 1) / mm::kTile * mm::kTile;
  const uint32_t per_row = cols / blk, kWaves = kThreads / blk;
  const uint32_t gx = n >= 16u ? 1u : (per_row + kWaves - 1u) / kWaves;
  x16_attn_kernel<<<dim3(gx, padded_n), kThreads, 0, (cudaStream_t) stream>>>(
      x, xs, n, cols, head_dim, rope_dim, freqs, pos, (gl_f16*) x16, overflow);
  return cudaGetLastError() == cudaSuccess;
}

extern "C" bool mm_run_x16(uint32_t type, const void* w, uint32_t rows, uint32_t cols, const void* x16, uint32_t n,
                           float* y, uint32_t ys, void* x16_out, int32_t* overflow, void* stream) {
  if (!w || !x16 || !y || !x16_out || x16_out == x16 || !overflow || !n || n > MM_SILU_MAX_TOKENS || !rows || !cols)
    return false;
  if (type != quant::kBF16 && type != quant::kBF16R && type != quant::kQ8_0)
    return false; /* Inkling's control downs' types, so far */
    const mm::Silu ep = {1.0f, (gl_f16*) x16_out, overflow, rows, true};
  switch (type) {
    case quant::kBF16: return silu_launch<quant::kBF16>(w, rows, cols, x16, n, y, ys, ep, (cudaStream_t) stream);
    case quant::kBF16R: return silu_launch<quant::kBF16R>(w, rows, cols, x16, n, y, ys, ep, (cudaStream_t) stream);
    case quant::kQ8_0: return silu_launch<quant::kQ8_0>(w, rows, cols, x16, n, y, ys, ep, (cudaStream_t) stream);
    default: return false;
  }
}

extern "C" bool mm_run_silu(uint32_t type, const void* w, uint32_t rows, uint32_t cols, const void* x16, uint32_t n,
                            float* y, uint32_t ys, float scale, void* x16_out, int32_t* overflow, void* stream) {
  if (!w || !x16 || !y || !x16_out || x16_out == x16 || !overflow || !n || n > MM_SILU_MAX_TOKENS || !rows || !cols)
    return false;
  if (type != quant::kQ8_0 && type != quant::kBF16 && type != quant::kBF16R)
    return false; /* the mixers' down's types */
    const mm::Silu ep = {scale, (gl_f16*) x16_out, overflow, rows, false};
  switch (type) {
    case quant::kQ8_0: return silu_launch<quant::kQ8_0>(w, rows, cols, x16, n, y, ys, ep, (cudaStream_t) stream);
    case quant::kBF16: return silu_launch<quant::kBF16>(w, rows, cols, x16, n, y, ys, ep, (cudaStream_t) stream);
    case quant::kBF16R: return silu_launch<quant::kBF16R>(w, rows, cols, x16, n, y, ys, ep, (cudaStream_t) stream);
    default: return false;
  }
}

// mm_run_gated_mean's launch: the shape with_shape takes for the up's rows (the same sums), using gemm_gated_mean_kernel
// past kGemmMinTokens so up's F32 output is never written or read back
#if defined(__CUDACC__)
constexpr int kGmGemmRm = 1, kGmGemmRn = 1, kGmGemmWr = 4, kGmGemmWc = 2;
#else
constexpr int kGmGemmRm = 2, kGmGemmRn = 2, kGmGemmWr = 2, kGmGemmWc = 4;
#endif

template <quant::Type T, typename S>
bool gm_gemm(const void* w, uint32_t cols, const void* x16, uint32_t n, const mm::GatedMean& gm, cudaStream_t s) {
  constexpr uint32_t BM = mm::kTile * kGmGemmRm * kGmGemmWr, BN = mm::kTile * kGmGemmRn * kGmGemmWc;
  mm::gemm_gated_mean_kernel<T, S, kGmGemmRm, kGmGemmRn, kGmGemmWr, kGmGemmWc>
      <<<dim3((gm.dim + BM - 1) / BM, 1, (n + BN - 1) / BN), 256, 0, s>>>((const uint8_t*) w, cols,
                                                                          (const gl_f16*) x16, n, gm);
  return cudaGetLastError() == cudaSuccess;
}

template <quant::Type T, int CT, typename S>
bool gm_shape(const void* w, uint32_t cols, const void* x16, uint32_t n, const mm::GatedMean& gm, cudaStream_t s) {
  const uint32_t z = (n + mm::kTile * CT - 1) / (mm::kTile * CT);
#if defined(__CUDACC__)
  if constexpr (CT == 1 && ((T == quant::kQ8_0 && S::kSlab == 128) ||
                            ((T == quant::kBF16 || T == quant::kBF16R) && (S::kSlab == 64 || S::kSlab == 128)))) {
    if (z == 1u && n <= 8u) {
      mm::kernel_gated_mean_n8<T, S><<<dim3(gm.dim / mm::kTile, 1, 1), mm::kWave * S::kWaves, 0, s>>>(
          (const uint8_t*) w, cols, (const gl_f16*) x16, n, gm);
      return cudaGetLastError() == cudaSuccess;
    }
  }
#endif
  mm::kernel_gated_mean<T, S, CT><<<dim3(gm.dim / mm::kTile, 1, z), mm::kWave * S::kWaves, 0, s>>>(
      (const uint8_t*) w, cols, (const gl_f16*) x16, n, gm);
  return cudaGetLastError() == cudaSuccess;
}

template <quant::Type T>
bool gm_launch(const void* w, uint32_t cols, const void* x16, uint32_t n, const mm::GatedMean& gm, cudaStream_t s) {
  if (cols % quant::Block<T>::values) return false;
  return with_shape<T>(cols, [&](auto tag, auto allow_gemm) {
    using S = typename decltype(tag)::S;
    if (cols % S::kSlab) return false;
    if constexpr (decltype(allow_gemm)::value)
      if (n > kGemmMinTokens) return gm_gemm<T, S>(w, cols, x16, n, gm, s);
    switch (col_tiles<T>(n)) {
      case 1: return gm_shape<T, 1, S>(w, cols, x16, n, gm, s);
      case 2: return gm_shape<T, 2, S>(w, cols, x16, n, gm, s);
      case 4: return gm_shape<T, 4, S>(w, cols, x16, n, gm, s);
      default:
        if constexpr (!decltype(allow_gemm)::value) return gm_shape<T, Tuned<T>::kMaxCt, S>(w, cols, x16, n, gm, s);
        else return false;
    }
  });
}

extern "C" bool mm_run_gated_mean(uint32_t type, const void* w, uint32_t hc, uint32_t dim, uint32_t cols,
                                  const void* x16, uint32_t n, const float* xn, float* out, void* out16, uint32_t row0,
                                  int32_t* overflow, void* stream) {
  if (!w || !x16 || !xn || !out || out16 == x16 || (out16 && !overflow) || !n || n > MM_MAX_TOKENS || !hc ||
      hc > MM_GATED_MEAN_MAX_HC || !dim || dim % mm::kTile || !cols)
    return false;
  if (type != quant::kQ8_0 && type != quant::kBF16 && type != quant::kBF16R)
    return false; /* the mixers' up's types */
    const mm::GatedMean gm = {xn, out, (gl_f16*) out16, overflow, row0, hc, dim};
  switch (type) {
    case quant::kQ8_0: return gm_launch<quant::kQ8_0>(w, cols, x16, n, gm, (cudaStream_t) stream);
    case quant::kBF16: return gm_launch<quant::kBF16>(w, cols, x16, n, gm, (cudaStream_t) stream);
    case quant::kBF16R: return gm_launch<quant::kBF16R>(w, cols, x16, n, gm, (cudaStream_t) stream);
    default: return false;
  }
}

extern "C" bool mm_run(uint32_t type, const void* w, uint32_t rows, uint32_t cols, const void* x16, uint32_t n,
                       float* y, uint32_t ys, void* stream) {
  return run(type, Mats{{w, nullptr}, {rows, 0}, {y, nullptr}, {ys, 0}}, cols, x16, n, (cudaStream_t) stream);
}

extern "C" bool mm_batch(uint32_t type, uint32_t cols, const MmPart* parts, uint32_t count, uint32_t n,
                         void* stream) {
  static_assert(MM_BATCH_MAX == mm::kBatch && MM_BATCH_TOKENS == kGemmMinTokens, "mm.h's batch: its parts, its counts");
  if (!parts || !count || count > MM_BATCH_MAX || !cols || !n || n > MM_MAX_TOKENS) return false;
  const cudaStream_t s = (cudaStream_t) stream;
  if (n > kGemmMinTokens) {  // (the gemm's counts: each part its own launch, the gemm where it takes it)
    bool ok = true;
    for (uint32_t i = 0; ok && i < count; i++)
      ok = run(type, Mats{{parts[i].w, nullptr}, {parts[i].rows, 0}, {parts[i].y, nullptr}, {parts[i].ys, 0}}, cols,
               parts[i].x16, n, s);
    return ok;
  }
  mm::Parts p = {};
  for (uint32_t i = 0; i < count; i++)
    p.w[i] = (const uint8_t*) parts[i].w, p.x16[i] = (const gl_f16*) parts[i].x16, p.y[i] = parts[i].y,
    p.rows[i] = parts[i].rows, p.ys[i] = parts[i].ys;
  switch (type) {
#define BATCH(t) \
  case quant::t: return batch<quant::t>(p, count, cols, n, s);
    MM_TYPES(BATCH)
#undef BATCH
    default: return false;
  }
}

extern "C" bool mm_batch_x16(uint32_t type, uint32_t cols, const MmPart* parts, void* const* x16_out, uint32_t count,
                             uint32_t n, int32_t* overflow, void* stream) {
  if (!parts || !x16_out || !overflow || !count || count > MM_BATCH_MAX || !cols || !n || n > MM_BATCH_TOKENS)
    return false;
  if (type != quant::kQ8_0 && type != quant::kBF16 && type != quant::kBF16R)
    return false;
  mm::PartsX16 px = {};
  px.overflow = overflow;
  for (uint32_t i = 0; i < count; i++) {
    px.p.w[i] = (const uint8_t*) parts[i].w, px.p.x16[i] = (const gl_f16*) parts[i].x16;
    px.p.y[i] = parts[i].y, px.p.rows[i] = parts[i].rows, px.p.ys[i] = parts[i].ys;
    px.x16_out[i] = (gl_f16*) x16_out[i];
  }
  const cudaStream_t s = (cudaStream_t) stream;
  switch (type) {
    case quant::kQ8_0: return batch_x16<quant::kQ8_0>(px, count, cols, n, s);
    case quant::kBF16: return batch_x16<quant::kBF16>(px, count, cols, n, s);
    case quant::kBF16R: return batch_x16<quant::kBF16R>(px, count, cols, n, s);
    default: return false;
  }
}

extern "C" bool mm_run2(uint32_t type, const void* w0, uint32_t rows0, float* y0, uint32_t ys0, const void* w1,
                        uint32_t rows1, float* y1, uint32_t ys1, uint32_t cols, const void* x16, uint32_t n,
                        void* stream) {
  return w0 && w1 &&
         run(type, Mats{{w0, w1}, {rows0, rows1}, {y0, y1}, {ys0, ys1}}, cols, x16, n, (cudaStream_t) stream);
}

extern "C" bool mm_x16_whole(const float* x, uint32_t xs, uint32_t n, uint32_t cols, void* x16, int32_t* overflow,
                             void* stream) {
  if (!x || !x16 || !overflow || !n || n > MM_X16_ROWS_MAX || !cols || cols % mm::kTile || (n > 1 && xs < cols))
    return false;
  const uint64_t work = (uint64_t) (n + mm::kTile - 1) / mm::kTile * mm::kTile * cols;
  if ((uintptr_t) x % 16 == 0 && xs % 4 == 0 && (uintptr_t) x16 % 16 == 0) {
    const uint64_t blocks = (work / kX16Vec + kThreads - 1) / kThreads;
    if (blocks > 0xffffffffu) return false;
    x16_vec_kernel<<<(unsigned) blocks, kThreads, 0, (cudaStream_t) stream>>>(
        x, xs, n, cols, (gl_f16*) x16, overflow);
  } else {
    const uint64_t blocks = (work + kThreads - 1) / kThreads;
    if (blocks > 0xffffffffu) return false;
    x16_kernel<<<(unsigned) blocks, kThreads, 0, (cudaStream_t) stream>>>(
        x, xs, n, cols, (gl_f16*) x16, overflow);
  }
  return cudaGetLastError() == cudaSuccess;
}

extern "C" bool mm_tokens_x16(uint32_t type, const void* w0, uint32_t rows0, float* y0, uint32_t ys0, const void* w1,
                              uint32_t rows1, float* y1, uint32_t ys1, uint32_t cols, const void* x16, uint32_t n,
                              void* stream) {
  if (!w0 || !y0 || (w1 && !y1) || !x16 || !n || n > MM_X16_ROWS_MAX || !cols || cols % mm::kTile) return false;
  const Mats ms{{w0, w1}, {rows0, w1 ? rows1 : 0}, {y0, w1 ? y1 : nullptr}, {ys0, w1 ? ys1 : 0}};
  return run(type, ms, cols, x16, n, (cudaStream_t) stream, MM_X16_ROWS_MAX);
}

extern "C" bool mm_tokens(uint32_t type, const void* w0, uint32_t rows0, float* y0, uint32_t ys0, const void* w1,
                          uint32_t rows1, float* y1, uint32_t ys1, uint32_t cols, const float* x, uint32_t xs,
                          uint32_t n, void* x16, int32_t* overflow, bool ready, void* stream) {
  if (!w0 || !y0 || (w1 && !y1) || !n || !cols || !x16 || ((!ready || n > MM_MAX_TOKENS) && (!x || !overflow)))
    return false;
  bool ok = true;
  for (uint32_t k0 = 0; ok && k0 < n; k0 += MM_MAX_TOKENS) {
    const uint32_t m = n - k0 < MM_MAX_TOKENS ? n - k0 : MM_MAX_TOKENS;
    Mats ms{{w0, w1}, {rows0, w1 ? rows1 : 0}, {y0 + (uint64_t) k0 * ys0, w1 ? y1 + (uint64_t) k0 * ys1 : nullptr},
            {ys0, w1 ? ys1 : 0}};
    ok = ((ready && n <= MM_MAX_TOKENS) || mm_x16(x + (uint64_t) k0 * xs, xs, m, cols, x16, overflow, stream)) &&
         run(type, ms, cols, x16, m, (cudaStream_t) stream);
  }
  return ok;
}

// every head's slice of x's rows to its own tiled x16 in one pass (x read along its rows: a head's slice converted
// alone reads 2,048 rows 64 KB apart, a page each): token t's head h, column c (c < cols, at h hs + c of
// its row) to x16 + h n16 cols at x16_at(t, c, cols), n16 n in whole tiles (the rows past n zero). x16_put's
// conversion: the same bits as mm_x16 a head at a time
__global__ void x16_heads_kernel(const float* x, uint32_t xs, uint32_t n, uint32_t heads, uint32_t hs, uint32_t cols,
                                 gl_f16* x16, int32_t* overflow) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  const uint32_t per = cols / kX16Vec;
  const uint64_t hper = (uint64_t) heads * per;
  const uint32_t t = (uint32_t) (i / hper), h = (uint32_t) (i / per % heads), c = (uint32_t) (i % per) * kX16Vec;
  const uint32_t n16 = (n + mm::kTile - 1) / mm::kTile * mm::kTile;
  if (t >= n16) return;
  float4 a = make_float4(0, 0, 0, 0), b = a;
  if (t < n) {
    const float4* p = (const float4*) (x + (uint64_t) t * xs + (uint64_t) h * hs + c);
    a = p[0], b = p[1];
  }
  const float v[kX16Vec] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  __attribute__((aligned(16))) gl_f16 o[kX16Vec];
  bool bad = false;
#pragma unroll
  for (uint32_t e = 0; e < kX16Vec; e++) bad |= !(fabsf(v[e]) <= mm::kF16Max), o[e] = (gl_f16) v[e];
  if (bad) atomicOr(overflow, 1);
  *(uint4*) (x16 + (uint64_t) h * n16 * cols + mm::x16_at(t, c, cols)) = *(const uint4*) o;
}


namespace {
#define MM_DENSE_SWIGLU_TYPES(F) F(kQ8_0) F(kBF16) F(kQ4_0) F(kQ6_K)
constexpr int kSwiRm = 2, kSwiRn = 2, kSwiWr = 2, kSwiWc = 4;

template <quant::Type T>
bool dense_swiglu_ok(uint32_t rows, uint32_t cols) {
  constexpr uint32_t BM = mm::kTile * kSwiRm * kSwiWr;
  if (!rows || rows % BM || !cols || cols % quant::Block<T>::values) return false;
  return with_shape<T>(cols, [&](auto tag, auto) {
    using S = typename decltype(tag)::S;
    return cols % S::kSlab == 0 && (S::kSlab == 128 || S::kSlab == 64 || S::kSlab == 32);
  });
}

template <quant::Type T>
bool dense_swiglu_launch(const void* wg, const void* wu, uint32_t rows, uint32_t cols, const void* x16, uint32_t n,
                         float lim, void* xe16, int32_t* overflow, cudaStream_t s) {
  return with_shape<T>(cols, [&](auto tag, auto) {
    using S = typename decltype(tag)::S;
    if (cols % S::kSlab) return false;
#if defined(__CUDACC__)
    // On CUDA, BF16/BF16R/FP8_128/Q8_0 <2,2,2,4> takes 230-246 regs (1 CTA/SM); <1,1,2,4> (BM=32, BN=64, ~90-108 regs,
    // 10 KB SMEM, STACK:0) raises occupancy to 2-3 CTAs/SM (+21% on shared experts, +5.5% on dense L0).
    if constexpr (T == quant::kBF16 || T == quant::kBF16R || T == quant::kFP8_128 || T == quant::kQ8_0) {
      constexpr uint32_t BM = mm::kTile * 1 * 2, BN = mm::kTile * 1 * 4;
      mm::gemm_swiglu_kernel<T, S, 1, 1, 2, 4>
          <<<dim3(rows / BM, (n + BN - 1) / BN), 256, 0, s>>>((const uint8_t*) wg, (const uint8_t*) wu, rows, cols,
                                                              (const gl_f16*) x16, n, lim, (gl_f16*) xe16, overflow);
      return cudaGetLastError() == cudaSuccess;
    }
#else
    // On HIP, BF16/BF16R/FP8_128 <2,2,2,4> spills at 256 VGPRs (6 w/SIMD); <1,2,2,4> (BM=32, BN=128) keeps 1x weight
    // reads while halving acc VGPRs and LDS (16 KB, 0 spills, 10 w/SIMD -> 4 CTAs/WGP).
    if constexpr (T == quant::kBF16 || T == quant::kBF16R || T == quant::kFP8_128) {
      constexpr uint32_t BM = mm::kTile * 1 * 2, BN = mm::kTile * 2 * 4;
      mm::gemm_swiglu_kernel<T, S, 1, 2, 2, 4>
          <<<dim3(rows / BM, (n + BN - 1) / BN), 256, 0, s>>>((const uint8_t*) wg, (const uint8_t*) wu, rows, cols,
                                                              (const gl_f16*) x16, n, lim, (gl_f16*) xe16, overflow);
      return cudaGetLastError() == cudaSuccess;
    }
#endif
    constexpr uint32_t BM = mm::kTile * kSwiRm * kSwiWr, BN = mm::kTile * kSwiRn * kSwiWc;
    mm::gemm_swiglu_kernel<T, S, kSwiRm, kSwiRn, kSwiWr, kSwiWc>
        <<<dim3(rows / BM, (n + BN - 1) / BN), 256, 0, s>>>((const uint8_t*) wg, (const uint8_t*) wu, rows, cols,
                                                            (const gl_f16*) x16, n, lim, (gl_f16*) xe16, overflow);
    return cudaGetLastError() == cudaSuccess;
  });
}

}  // namespace

extern "C" bool mm_swiglu_x16_ok(uint32_t type, uint32_t rows, uint32_t cols) {
  switch (type) {
#define DSWOK(t) case quant::t: return dense_swiglu_ok<quant::t>(rows, cols);
    MM_DENSE_SWIGLU_TYPES(DSWOK)
#undef DSWOK
    default: return false;
  }
}

extern "C" bool mm_tokens_swiglu_x16(uint32_t type, const void* wg, const void* wu, uint32_t rows, uint32_t cols,
                                     const void* x16, uint32_t n, float lim, void* xe16, int32_t* overflow,
                                     void* stream) {
  if (!wg || !wu || !x16 || !xe16 || x16 == xe16 || !overflow || !n || n > MM_X16_ROWS_MAX ||
      !mm_swiglu_x16_ok(type, rows, cols))
    return false;
    const cudaStream_t s = (cudaStream_t) stream;
  switch (type) {
#define DSWRUN(t)                                                                                                      \
  case quant::t: return dense_swiglu_launch<quant::t>(wg, wu, rows, cols, x16, n, lim, xe16, overflow, s);
    MM_DENSE_SWIGLU_TYPES(DSWRUN)
#undef DSWRUN
    default: return false;
  }
}

