/* SPDX-License-Identifier: MIT */
// the matmul for the quantized weights, every step's however many tokens (1 .. 16): a wave a tile of 16 rows x 16
// tokens, K in steps of 16 - the rows' 16 weights at that step decoded to f16 (quant_f16.h's decode_h), one WMMA
// (f32 <- f16, 16 x 16 x 16) accumulating against the tokens' f16 activations. a column's results are the same bits
// whatever the other columns hold, so a token's are whatever it is batched with.
// (MoE grouped kernels live in mm_group.h.)
#pragma once
#include <type_traits>

#include "block.h"
#include "m5_act.h"
#include "port.h"
#include "quant_f16.h"
#include "x16.h"

namespace mm {

using h16 = gl_h16;
using quant::h8;
using f8 = gl_f8;

constexpr int kPad = 8;  // f16s past a row in LDS: rows 2 banks apart, so the reads do not collide

// a type's tile: SL values a slab, W waves a block (K split W ways), U chunks in flight a lane - the decode's latency
// is what a single token's matmul waits on, and LDS bounds the waves that hide it, so each type takes the slab and
// waves that fit it (mm.hip's table)
template <int SL, int W, int U>
struct Shape {
  static constexpr int kSlab = SL, kWaves = W, kUnroll = U;
  static constexpr int kRowLds = SL + kPad;
  static constexpr int kChunks = kTile * SL / quant::kChunk;  // a slab's 8-value chunks
  static constexpr int kLane = kChunks / kWave;               // a lane's of them
  static_assert(kLane % U == 0, "a lane's chunks a whole number of U");
  static constexpr int kSlabHalves = W * kTile * kRowLds, kPartHalves = W * 8 * kWave * 2;
  static constexpr int kLdsHalves = kSlabHalves > kPartHalves ? kSlabHalves : kPartHalves;
};

// one column tile (a decode's 1-16 tokens): each lane decodes its row of WMMA's A operand itself (lane l: row l % 16;
// lanes 0-15 a step's even chunk, 16-31 its odd, the halves traded across the lane halves), no LDS between the
// decode and the WMMA - the same f16 in the same places, so the same sums. the types where it beat the slab through
// LDS; Q6_K's short rows (64-value slabs) and the rest keep the LDS's
template <quant::Type T>
constexpr bool kRegA = !gl_cuda && (T == quant::kQ5_K || T == quant::kQ5_KR || T == quant::kQ6_K || T == quant::kQ8_0 ||
                       T == quant::kIQ4_NL || T == quant::kIQ4_XS || T == quant::kQ4_K || T == quant::kQ5_1);
template <quant::Type T, class S>
constexpr bool kRegAShape = kRegA<T> && !(T == quant::kQ6_K && S::kSlab < 128);

template <quant::Type T>
constexpr bool kBf16RegA = !gl_cuda && T == quant::kBF16R;

template <quant::Type T, class S, int CT>
__host__ __device__ constexpr int tile_sub_slab() {
  return (gl_cuda && CT == 1 && S::kSlab == 128 && T != quant::kFP8_128) ? 64 : S::kSlab;
}

template <quant::Type T, class S, int CT>
__host__ __device__ constexpr int tile_lds_halves() {
  // kRegAShape (and Q8_0 / Q4_0 CT==1 streaming) keeps the full slab LDS at CT == 1: sized to the partial sums alone,
  // oversubscribing CTAs/CU thrashes LPDDR5X/MALL on gfx1151 (measured slower on Qwen4, MiniCPM5, and Hy4.1 DFly2.1).
  if constexpr (CT == 1 && (kBf16RegA<T> ||
                            (gl_cuda && T == quant::kQ4_0 && S::kSlab == 128) ||
                            (!gl_cuda && T == quant::kNVFP4 && S::kSlab == quant::Block<T>::values)))
    return S::kPartHalves;
  constexpr int sl = tile_sub_slab<T, S, CT>();
  constexpr int sh = S::kWaves * kTile * (sl + kPad);
  return sh > S::kPartHalves ? sh : S::kPartHalves;
}

// the tiles' x double-buffered (each tile's fragments loaded under the one before's WMMAs) for a slab of few
// fragments: a tile's G fragments are 8 G VGPRs, so a second set is cheap at G 2 and ruinous at 8. the order of the
// sums is the same either way: the same bits
template <int G, int CT>
constexpr bool kPipe = CT > 1 && G <= 2;
__device__ inline h8 lane_other_half(h8 v) {  // lane l ^ 16's 8 halves
  using u4 = gl_u4;
  const u4 w = gl_bit_cast<u4>(v);
  u4 o;
  for (int i = 0; i < 4; i++) o[i] = (uint32_t) gl_shfl_xor((int) w[i], kTile, kWave);
  return gl_bit_cast<h8>(o);
}

// a block's 16-row tile (row0 ..) x CT tiles of 16 token columns, tokens c0 .. c0 + 16 CT (the tiled x16 above, xts
// its row length) into y (token t's row r at y[t * ys + r], the first n tokens). K split over the block's waves: wave
// w the slabs w, w + W, ... - each decoded as the matvec decodes (lanes along a row: the loads coalesced) into the
// wave's LDS as f16 once, read in WMMA's layout (lane l: row l % 16) a step of 16 at a time; then a column tile at a
// time its steps' x loaded together and its WMMAs in step order. the waves' tiles summed in w's order, through the
// same LDS. the split is the shape's and a column's sums are its own: a token's bits are the same whatever the batch,
// its place in it, or CT
// an epilogue's: y = silu(y scale) - q4x_scale_silu's expression - and its f16 into x16 (cols wide), for the next
// matmul (the mixers' down, then up: one launch fewer a mixer)
struct Silu {
  float scale;
  gl_f16* x16;
  int32_t* overflow;
  uint32_t cols;
  bool plain;  // no silu: y as the tile stores it and its f16 (mm_run_x16: mm_run then mm_x16's bytes)
};

// the chunks a lane decodes together (quant::decode_hn, a group's scales or codes once) for the kRuns types: RUN_MAX of
// a group where a slab's row (CPR chunks) and a lane's share (CH) hold whole runs of it, else 2, else 1 (the prompt
// gemm's own choice: group_gemm_kernel's NR)
#ifndef RUN_MAX
#define RUN_MAX 4
#endif
template <quant::Type T>
constexpr bool kRuns = T == quant::kQ4_K || T == quant::kQ5_K || T == quant::kQ5_KR || T == quant::kQ6_K || T == quant::kQ2_K ||
                       T == quant::kQ3_K || T == quant::kIQ3_XXS || T == quant::kIQ3_S ||
                       T == quant::kIQ2_S || T == quant::kIQ2_XXS || T == quant::kIQ2_XS || T == quant::kIQ1_M ||
                       T == quant::kIQ1_S || T == quant::kIQ4_NL || T == quant::kIQ4_XS || T == quant::kMXFP4 ||
                       T == quant::kMXFP8 || T == quant::kFP8_128 || T == quant::kQ4_128 || T == quant::kQ8_0 ||
                       T == quant::kQ4_0 || T == quant::kQ2_0;
template <quant::Type T, int CPR, int CH>
__host__ __device__ constexpr int run_chunks() {
  return !kRuns<T> ? 1 : CPR % RUN_MAX == 0 && CH % RUN_MAX == 0 ? RUN_MAX : CPR % 2 == 0 && CH % 2 == 0 ? 2 : 1;
}

// the store tile ends with (y's row r of token t); an epilogue's own instead: take(ct, j, t, s) for each of the
// sums - its tile ct, its rows 2 j + half, token t (t >= n among them: the epilogue's to skip) - by the thread
// of wave j % waves (a thread's own j every call, so it may keep state for them)
struct StoreY {};
template <quant::Type T, class S, int CT, bool E = false, class Take = StoreY>
__device__ __attribute__((always_inline)) inline void tile(const uint8_t* __restrict__ w, uint32_t row0,
                                                           uint32_t cols, const gl_f16* __restrict__ x16,
                                                           uint32_t xts, uint32_t c0, uint32_t n,
                                                           float* __restrict__ y, uint32_t ys, gl_f16* lds_all,
                                                           Silu ep = {}, Take take = {}) {
  constexpr int SL = S::kSlab, G = SL / kTile;
  // an epilogue with work of its own (the silu, a take): each wave its share of the sums' rows (wave v: rows j = v,
  // v + waves ..), not wave 0 all eight while the others wait - every sum the same waves' parts in the same order
  constexpr bool kSpread = E || !__is_same(Take, StoreY);
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave, half = lane / kTile, col = lane % kTile;
  gl_f16* lds = lds_all + wave * kTile * S::kRowLds;
  const int tiles = (int) ((n - c0 + kTile - 1) / kTile) < CT ? (int) ((n - c0 + kTile - 1) / kTile) : CT;
  const gl_f16* xb[CT];  // each tile's fragments: a step kFrag on (the lane's column gl_load_b's)
  for (int ct = 0; ct < CT; ct++) xb[ct] = x16 + x16_at(c0 + ct * kTile, 0, xts);
  f8 acc[CT] = {};
  if constexpr (!gl_cuda && CT == 1 && T == quant::kNVFP4 && SL == quant::Block<T>::values) {
    // NVFP4 at one tile: a slab one block a row - a lane its row's 36 bytes whole (9 words, lanes l and l + 16 the
    // same), the next slab's in flight under this one's WMMAs, both of a step's chunks decoded where they are
    // (quant::nvfp4_h: decode_h's bits) - A's f16 in kRegA's places, the same sums. a chunk's loads apart (decode_h:
    // a byte and two words each) waited at every step
    constexpr int NW = quant::Block<T>::bytes / 4;
    static_assert(quant::Block<T>::bytes % 4 == 0, "a block whole words");
    uint32_t cw[NW], nw[NW];
    auto fetch = [&](uint32_t k0, uint32_t* v) {
      int kk;
      const uint32_t* b = (const uint32_t*) quant::at<T>(w, row0 + col, cols, k0 / quant::kChunk, &kk);
#pragma unroll
      for (int i = 0; i < NW; i++) v[i] = b[i];
    };
    // long rows' waves in step (a barrier without the fence a slab step in kLockstep: the loads in flight across it) -
    // a line's 3.5 blocks are 3 or 4 waves', and drifting apart over a long row a line is evicted before its last
    // wave reads it. shorter rows lose more to the barriers than they gain: past kLockstepSlabs alone in step
    constexpr uint32_t kLockstep = 4, kLockstepSlabs = 16;
    const uint32_t slabs = cols / SL;
    // the loop compiled twice: a runtime barrier's branch in the one loop slows the others
    auto run = [&](auto in_step) {
      uint32_t k0 = wave * SL, it = 0;
      if (k0 < cols) fetch(k0, cw);
      for (; k0 < cols; k0 += S::kWaves * SL, it++) {
        const uint32_t k1 = k0 + S::kWaves * SL;
        if constexpr (decltype(in_step)::value)
          if (it % kLockstep == 0) gl_s_barrier();
        if (k1 < cols) fetch(k1, nw);
        gl_fb bx[G];
        for (int g = 0; g < G; g++) bx[g] = gl_load_b(xb[0] + (uint64_t) (k0 / kTile + g) * kFrag);
#pragma unroll
        for (int g = 0; g < G; g++) {
          const uint32_t sb = cw[0] >> (8 * g) & 0xFF, q0 = cw[1 + 2 * g], q1 = cw[2 + 2 * g];
          const h8 lo = quant::nvfp4_h(quant::Nvfp4Raw{sb, q0, q1, 2 * g}),
                   hi = quant::nvfp4_h(quant::Nvfp4Raw{sb, q0, q1, 2 * g + 1});
          h16 a;
          for (int j = 0; j < quant::kChunk; j++) a[j] = lo[j], a[quant::kChunk + j] = hi[j];
          acc[0] = gl_mma(a, bx[g], acc[0]);
        }
        for (int i = 0; i < NW; i++) cw[i] = nw[i];
      }
    };
    if (slabs % S::kWaves == 0 && slabs / S::kWaves > kLockstepSlabs)
      run(std::true_type{});
    else
      run(std::false_type{});
  } else if constexpr (!gl_cuda && CT == 1 && T == quant::kMXFP8 && SL == 64) {
    // Software-pipelined MXFP8 slab loop: prefetch next slab's 33-byte block while running LDS loads + 4 WMMAs
    // (reuses e/qw in place for zero extra VGPRs; exact same LDS layout and MMA order as generic path -> 0-ULP).
    const int r = lane / 2, c = (lane & 1) * 4;
    const uint8_t* p = nullptr;
    uint32_t e = 0;
    uint64_t qw[4] = {};
    auto fetch = [&](uint32_t kk0) {
      int kk;
      p = quant::at<quant::kMXFP8>(w, row0 + r, cols, kk0 / quant::kChunk + c, &kk);
      e = p[0];
      __builtin_memcpy(qw, p + 1, sizeof qw);
    };
    uint32_t k0 = wave * SL;
    if (k0 < cols) fetch(k0);
    for (; k0 < cols; k0 += S::kWaves * SL) {
      h8 hv[4];
      quant::mxfp8_decode_raw<4>(p, 0, e, qw, hv);
      for (int u = 0; u < 4; u++) *(h8*) (lds + r * S::kRowLds + (c + u) * quant::kChunk) = hv[u];
      const uint32_t k1 = k0 + S::kWaves * SL;
      if (k1 < cols) fetch(k1);
      gl_wave_barrier();
#pragma unroll
      for (int g = 0; g < G; g++) {
        const gl_fa ag = gl_load_a_lds(lds + g * kTile, S::kRowLds);
        const gl_fb bg = gl_load_b(xb[0] + (uint64_t) (k0 / kTile + g) * kFrag);
        acc[0] = gl_mma(ag, bg, acc[0]);
      }
      gl_wave_barrier();
    }
  } else if constexpr (CT == 1 && kBf16RegA<T>) {
    // Register-direct streaming BF16/BF16R on HIP CT==1: issues all G 128-bit weight loads per slab in flight (256 B
    // contiguous per row across lanes col & col+16), streams decode -> lane_other_half -> WMMA with zero weight LDS
    // (2 KB reduction LDS vs 34.8 KB -> 3-4x CTA occupancy, 0 spills, 0-ULP identical to tile).
    for (uint32_t k0 = wave * SL; k0 < cols; k0 += S::kWaves * SL) {
      int kk;
      const uint4* base = (const uint4*) quant::at<T>(w, row0 + col, cols, k0 / quant::kChunk, &kk);
      uint4 raw[G];
#pragma unroll
      for (int g = 0; g < G; g++) raw[g] = base[2 * g + half];
#pragma unroll
      for (int g = 0; g < G; g++) {
        const uint32_t u[4] = {raw[g].x, raw[g].y, raw[g].z, raw[g].w};
        h8 mine;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float f0 = __uint_as_float((u[i] & 0xFFFFu) << 16);
          float f1 = __uint_as_float(u[i] & 0xFFFF0000u);
          gl_keep(f0);
          gl_keep(f1);
          mine[2 * i] = (gl_f16) f0;
          mine[2 * i + 1] = (gl_f16) f1;
        }
        const h8 theirs = lane_other_half(mine);
        h16 ag;
#pragma unroll
        for (int j = 0; j < quant::kChunk; j++)
          ag[j] = half ? theirs[j] : mine[j], ag[quant::kChunk + j] = half ? mine[j] : theirs[j];
        const gl_fb bg = gl_load_b(xb[0] + (uint64_t) (k0 / kTile + g) * kFrag);
        acc[0] = gl_mma(ag, bg, acc[0]);
      }
    }
  } else if constexpr (!gl_cuda && CT == 1 && T == quant::kQ8_0 && SL == 128) {
    // Register-direct streaming Q8_0 on HIP CT==1: preloads all 4 compact 34-byte blocks (18 VGPRs vs 128 VGPRs for
    // a[8]+bx[8]), reads each block's f16 scale once, streams gl_q8_dequant4_u32 -> lane_other_half -> WMMA with
    // zero weight LDS (2 KB reduction LDS vs 34.8 KB -> 4x CTA occupancy, 0 spills, 0-ULP identical to tile).
    const size_t rb = (size_t) (cols >> 5) * 34u;
    const uint8_t* rp = w + (size_t) (row0 + (uint32_t) col) * rb;
    const uint32_t qoff0 = 2u + (uint32_t) half * 8u, qoff1 = qoff0 + 16u;
    for (uint32_t k0 = wave * SL; k0 < cols; k0 += S::kWaves * SL) {
      const uint8_t* bp = rp + (size_t) (k0 >> 5) * 34u;
      uint16_t ds[4];
      uint64_t q0[4], q1[4];
#pragma unroll
      for (int blk = 0; blk < 4; blk++) {
        const uint8_t* p = bp + blk * 34;
        ds[blk] = (uint16_t) quant::ld16(p);
        __builtin_memcpy(&q0[blk], p + qoff0, sizeof q0[blk]);
        __builtin_memcpy(&q1[blk], p + qoff1, sizeof q1[blk]);
      }
      using u4v = gl_u4;
#pragma unroll
      for (int blk = 0; blk < 4; blk++) {
        const uint32_t d2 = gl_f16_splat(ds[blk]);
        const uint64_t qq[2] = {q0[blk], q1[blk]};
#pragma unroll
        for (int sub = 0; sub < 2; sub++) {
          uint32_t lo0, hi0, lo1, hi1;
          gl_q8_dequant4_u32((uint32_t) qq[sub], d2, lo0, hi0);
          gl_q8_dequant4_u32((uint32_t) (qq[sub] >> 32), d2, lo1, hi1);
          const h8 mine = gl_bit_cast<h8>(u4v{lo0, hi0, lo1, hi1});
          const h8 theirs = lane_other_half(mine);
          h16 ag;
#pragma unroll
          for (int j = 0; j < quant::kChunk; j++)
            ag[j] = half ? theirs[j] : mine[j], ag[quant::kChunk + j] = half ? mine[j] : theirs[j];
          const gl_fb bg = gl_load_b(xb[0] + (uint64_t) (k0 / kTile + 2 * blk + sub) * kFrag);
          acc[0] = gl_mma(ag, bg, acc[0]);
        }
      }
    }
  } else if constexpr (!gl_cuda && CT == 1 && T == quant::kQ4_0 && SL == 128) {
    // Register-direct streaming Q4_0 on HIP CT==1: preloads 4 compact 18-byte blocks (10 VGPRs; each lane reads its
    // 8-byte nibble half once for both low & high WMMA steps), zero weight LDS (1 KB vs 17.4 KB), 0-ULP identical.
    const size_t rb = (size_t) (cols >> 5) * 18u;
    const uint8_t* rp = w + (size_t) (row0 + (uint32_t) col) * rb;
    const uint32_t qoff = 2u + (uint32_t) half * 8u;
    for (uint32_t k0 = wave * SL; k0 < cols; k0 += S::kWaves * SL) {
      const uint8_t* bp = rp + (size_t) (k0 >> 5) * 18u;
      uint16_t ds[4];
      uint64_t qs[4];
#pragma unroll
      for (int blk = 0; blk < 4; blk++) {
        const uint8_t* p = bp + blk * 18;
        ds[blk] = (uint16_t) quant::ld16(p);
        __builtin_memcpy(&qs[blk], p + qoff, sizeof qs[blk]);
      }
#pragma unroll
      for (int blk = 0; blk < 4; blk++) {
        const uint32_t d2 = gl_f16_splat(ds[blk]);
        const uint32_t w0 = (uint32_t) qs[blk], w1 = (uint32_t) (qs[blk] >> 32);
#pragma unroll
        for (int sub = 0; sub < 2; sub++) {
          const uint32_t sh = (uint32_t) (4 * sub);
          const h8 mine = quant::q4_0_pair_h((w0 >> sh) & 0x0F0F0F0Fu, (w1 >> sh) & 0x0F0F0F0Fu, d2);
          const h8 theirs = lane_other_half(mine);
          h16 ag;
#pragma unroll
          for (int j = 0; j < quant::kChunk; j++)
            ag[j] = half ? theirs[j] : mine[j], ag[quant::kChunk + j] = half ? mine[j] : theirs[j];
          const gl_fb bg = gl_load_b(xb[0] + (uint64_t) (k0 / kTile + 2 * blk + sub) * kFrag);
          acc[0] = gl_mma(ag, bg, acc[0]);
        }
      }
    }
  } else if constexpr (gl_cuda && CT == 1 && T == quant::kQ4_0 && SL == 128) {
#if defined(__CUDACC__)
    // Register-direct 4-lane quad coalesced Q4_0 on CUDA CT==1 (n = 9..16): zero weight LDS, zero ldmatrix (0-ULP).
    const int g = lane >> 2, q = lane & 3, base = lane & ~3;
    const size_t rb = (size_t) (cols >> 5) * 18u;
    const uint8_t* p0 = w + (size_t) (row0 + (uint32_t) g) * rb;
    const uint8_t* p1 = w + (size_t) (row0 + (uint32_t) g + 8u) * rb;
    for (uint32_t k0 = (uint32_t) wave * 128u; k0 < cols; k0 += (uint32_t) S::kWaves * 128u) {
      const size_t blk_off = (size_t) ((k0 >> 5) + (uint32_t) q) * 18u;
      uint16_t d0, d1;
      uint32_t w0[4], w1[4];
      quant::ldg_q4_0_block(p0 + blk_off, d0, w0);
      quant::ldg_q4_0_block(p1 + blk_off, d1, w1);
      const gl_f16* xb0 = xb[0] + (uint64_t) (k0 / kTile) * kFrag;
#pragma unroll
      for (int blk = 0; blk < 4; blk++) {
        const int src = base + blk;
        const uint32_t sc0 = gl_f16_splat((uint16_t) __shfl_sync(0xffffffffu, (uint32_t) d0, src));
        const uint32_t sc1 = gl_f16_splat((uint16_t) __shfl_sync(0xffffffffu, (uint32_t) d1, src));
        const uint32_t a0_0 = __shfl_sync(0xffffffffu, w0[0], src);
        const uint32_t a0_1 = __shfl_sync(0xffffffffu, w0[1], src);
        const uint32_t a0_2 = __shfl_sync(0xffffffffu, w0[2], src);
        const uint32_t a0_3 = __shfl_sync(0xffffffffu, w0[3], src);
        const uint32_t a1_0 = __shfl_sync(0xffffffffu, w1[0], src);
        const uint32_t a1_1 = __shfl_sync(0xffffffffu, w1[1], src);
        const uint32_t a1_2 = __shfl_sync(0xffffffffu, w1[2], src);
        const uint32_t a1_3 = __shfl_sync(0xffffffffu, w1[3], src);
        const uint32_t lo0 = (q < 2) ? a0_0 : a0_1, hi0 = (q < 2) ? a0_2 : a0_3;
        const uint32_t lo1 = (q < 2) ? a1_0 : a1_1, hi1 = (q < 2) ? a1_2 : a1_3;
        const uint32_t b0_raw = (q & 1) ? ((lo0 >> 16) | (hi0 & 0xFFFF0000u)) : ((lo0 & 0xFFFFu) | (hi0 << 16));
        const uint32_t b1_raw = (q & 1) ? ((lo1 >> 16) | (hi1 & 0xFFFF0000u)) : ((lo1 & 0xFFFFu) | (hi1 << 16));
        gl_fa a;
        gl_q4_dequant4_u32(b0_raw & 0x0F0F0F0Fu, sc0, a.r[0], a.r[2]);
        gl_q4_dequant4_u32(b1_raw & 0x0F0F0F0Fu, sc1, a.r[1], a.r[3]);
        acc[0] = gl_mma(a, gl_load_b(xb0 + (uint64_t) (2 * blk) * kFrag), acc[0]);
        gl_q4_dequant4_u32((b0_raw >> 4) & 0x0F0F0F0Fu, sc0, a.r[0], a.r[2]);
        gl_q4_dequant4_u32((b1_raw >> 4) & 0x0F0F0F0Fu, sc1, a.r[1], a.r[3]);
        acc[0] = gl_mma(a, gl_load_b(xb0 + (uint64_t) (2 * blk + 1) * kFrag), acc[0]);
      }
    }
#endif
  } else if constexpr (CT == 1 && kRegAShape<T, S>) {  // the A operand straight from the decode (kRegA)
    for (uint32_t k0 = wave * SL; k0 < cols; k0 += S::kWaves * SL) {
      h16 a[G];
      gl_fb bx[G];
#pragma unroll
      for (int g = 0; g < G; g++) {
        const uint32_t k = k0 / quant::kChunk + 2 * g + half;  // this lane's chunk of the step: the even, or the odd
        int kk;
        const uint8_t* p = quant::at<T>(w, row0 + col, cols, k, &kk);
        const h8 mine = quant::decode_h<T>(p, kk), theirs = lane_other_half(mine);
        for (int j = 0; j < quant::kChunk; j++)
          a[g][j] = half ? theirs[j] : mine[j], a[g][quant::kChunk + j] = half ? mine[j] : theirs[j];
      }
      for (int g = 0; g < G; g++) bx[g] = gl_load_b(xb[0] + (uint64_t) (k0 / kTile + g) * kFrag);
      for (int g = 0; g < G; g++) acc[0] = gl_mma(a[g], bx[g], acc[0]);
    }
  } else if constexpr (CT == 1 && T == quant::kFP8_128 && SL == 128) {
    // Full 128-col preloaded 2-row burst for FP8_128 CT==1: issues all 18 loads across rows r0 & r1 before any
    // branch (eliminates 2x serialized loads, 17.4 KB LDS for 4-wave down -> 0-ULP).
    for (uint32_t k0 = wave * SL; k0 < cols; k0 += S::kWaves * SL) {
      quant::fp8_128_slab_to_lds(w, row0, cols, k0, lane, lds, S::kRowLds);
      gl_wave_barrier();
#pragma unroll
      for (int g = 0; g < G; g++) {
        const gl_fa ag = gl_load_a_lds(lds + g * kTile, S::kRowLds);
        const gl_fb bg = gl_load_b(xb[0] + (uint64_t) (k0 / kTile + g) * kFrag);
        acc[0] = gl_mma(ag, bg, acc[0]);
      }
      gl_wave_barrier();
    }
  } else if constexpr (tile_sub_slab<T, S, CT>() == 64 && SL == 128) {
    // Stream 128-col slabs as two 64-col sub-slabs on CT==1: cuts LDS 34.8 KB -> 18.4 KB (2-3x CTA occupancy on
    // gfx1151/sm_120), keeps NR=4 full-block runs & coalesced 128B bursts, and eliminates a[8]+bx[8] pressure (0-ULP).
    constexpr int kSub = 64, kSubRowLds = kSub + kPad, kSubCpr = kSub / quant::kChunk;
    gl_f16* slds = lds_all + wave * kTile * kSubRowLds;
    for (uint32_t k0 = wave * SL; k0 < cols; k0 += S::kWaves * SL) {
#pragma unroll 1
      for (int sub = 0; sub < SL; sub += kSub) {
        const uint32_t ks = k0 + (uint32_t) sub;
        if constexpr (kRuns<T>) {
          const int r = lane >> 1, c = (lane & 1) * 4;
          int kk;
          h8 hv[4];
          quant::decode_hn<T, 4>(quant::at<T>(w, row0 + r, cols, ks / quant::kChunk + c, &kk), kk, hv);
#pragma unroll
          for (int u = 0; u < 4; u++) *(h8*) (slds + r * kSubRowLds + (c + u) * quant::kChunk) = hv[u];
        } else {
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const int d = lane + kWave * i, r = d / kSubCpr, c = d % kSubCpr;
            int kk;
            const h8 hv = quant::decode_h<T>(quant::at<T>(w, row0 + r, cols, ks / quant::kChunk + c, &kk), kk);
            *(h8*) (slds + r * kSubRowLds + c * quant::kChunk) = hv;
          }
        }
        gl_wave_barrier();
#pragma unroll
        for (int g = 0; g < 4; g++) {
          const gl_fa ag = gl_load_a_lds(slds + g * kTile, kSubRowLds);
          const gl_fb bg = gl_load_b(xb[0] + (uint64_t) (ks / kTile + g) * kFrag);
          acc[0] = gl_mma(ag, bg, acc[0]);
        }
        gl_wave_barrier();
      }
    }
  } else
  for (uint32_t k0 = wave * SL; k0 < cols; k0 += S::kWaves * SL) {
    constexpr int CPR = SL / quant::kChunk, NR = run_chunks<T, CPR, S::kLane>();
    if constexpr (NR > 1) {  // a lane NR of a row's chunks a run (decode_hn: a group's scales once), U chunks in flight
      static_assert(S::kUnroll % NR == 0 || NR % S::kUnroll == 0, "runs whole in the unroll");
      constexpr int RU = S::kUnroll > NR ? S::kUnroll / NR : 1;
#pragma unroll 1
      for (int i0 = 0; i0 < S::kLane / NR; i0 += RU) {
#pragma unroll
        for (int i = i0; i < i0 + RU; i++) {
          const int d = lane + kWave * i, r = d / (CPR / NR), c = (d % (CPR / NR)) * NR;
          int kk;
          h8 hv[NR];
          quant::decode_hn<T, NR>(quant::at<T>(w, row0 + r, cols, k0 / quant::kChunk + c, &kk), kk, hv);
          for (int u = 0; u < NR; u++) *(h8*) (lds + r * S::kRowLds + (c + u) * quant::kChunk) = hv[u];
        }
      }
    } else
#pragma unroll 1
    for (int i0 = 0; i0 < S::kLane; i0 += S::kUnroll) {
#pragma unroll
      for (int i = i0; i < i0 + S::kUnroll; i++) {
        const int d = lane + kWave * i, r = d / (SL / quant::kChunk), c = d % (SL / quant::kChunk);
        const uint32_t k = k0 / quant::kChunk + c;  // the chunk of the row
        int kk;
        const h8 hv = quant::decode_h<T>(quant::at<T>(w, row0 + r, cols, k, &kk), kk);
        *(h8*) (lds + r * S::kRowLds + c * quant::kChunk) = hv;  // 16 bytes, aligned: kRowLds * 2 a multiple of 16
      }
    }
    gl_wave_barrier();  // the wave's LDS in order: its writes, then its reads
    if constexpr (CT == 1 && (gl_cuda || T == quant::kBF16R || T == quant::kFP8_128 || T == quant::kMXFP8)) {
      // Stream one 16x16 fragment at a time at CT==1: cuts ~100 VGPRs (a[G]+bx[G]) for higher wave occupancy while
      // running the exact same gl_mma chain in g = 0..G-1 order (0-ULP identical)
#pragma unroll
      for (int g = 0; g < G; g++) {
        const gl_fa ag = gl_load_a_lds(lds + g * kTile, S::kRowLds);
        const gl_fb bg = gl_load_b(xb[0] + (uint64_t) (k0 / kTile + g) * kFrag);
        acc[0] = gl_mma(ag, bg, acc[0]);
      }
      gl_wave_barrier();
    } else if constexpr (gl_cuda) {
      // Stream g = 0..G-1 directly from LDS on CUDA CT>1: eliminates 256 B a[G]+bx[G] local-stack spills while
      // preserving exact per-(ct, g) MMA order (0-ULP identical).
#pragma unroll
      for (int g = 0; g < G; g++) {
        const gl_fa ag = gl_load_a_lds(lds + g * kTile, S::kRowLds);
        const uint64_t goff = (uint64_t) (k0 / kTile + g) * kFrag;
#pragma unroll
        for (int ct = 0; ct < CT; ct++)
          if (ct < tiles) {
            const gl_fb bg = gl_load_b(xb[ct] + goff);
            acc[ct] = gl_mma(ag, bg, acc[ct]);
          }
      }
      gl_wave_barrier();
    } else {
      gl_fa a[G];
      for (int g = 0; g < G; g++) a[g] = gl_load_a_lds(lds + g * kTile, S::kRowLds);
      gl_wave_barrier();
      if (kPipe<G, CT> && tiles == CT) {  // every tile real: the next tile's x loaded under this one's WMMAs
        gl_fb bc[G], bn[G];
        for (int g = 0; g < G; g++) bc[g] = gl_load_b(xb[0] + (uint64_t) (k0 / kTile + g) * kFrag);
#pragma unroll
        for (int ct = 0; ct < CT; ct++) {
          if (ct + 1 < CT)
            for (int g = 0; g < G; g++) bn[g] = gl_load_b(xb[ct + 1] + (uint64_t) (k0 / kTile + g) * kFrag);
          for (int g = 0; g < G; g++) acc[ct] = gl_mma(a[g], bc[g], acc[ct]);
          if (ct + 1 < CT)
            for (int g = 0; g < G; g++) bc[g] = bn[g];
        }
      } else
#pragma unroll
        for (int ct = 0; ct < CT; ct++)
          if (CT == 1 || ct < tiles) {  // the whole wave: past the tokens, nothing
            gl_fb bx[G];
            for (int g = 0; g < G; g++) bx[g] = gl_load_b(xb[ct] + (uint64_t) (k0 / kTile + g) * kFrag);
            for (int g = 0; g < G; g++) acc[ct] = gl_mma(a[g], bx[g], acc[ct]);
          }
    }
  }
  float* part = (float*) lds_all;
#pragma unroll
  for (int ct = 0; ct < CT; ct++) {
    if (CT > 1 && ct >= tiles) break;  // the block's: every wave the same tiles
    __syncthreads();  // the LDS free: the slabs done, or the tile before summed
    for (int j = 0; j < 8; j++) part[(wave * 8 + j) * kWave + lane] = acc[ct][j];
    __syncthreads();
    if (CT == 1 && wave != 0 && !kSpread) return;
    if (wave == 0 || kSpread) {
      constexpr int kPer = kSpread ? (8 + S::kWaves - 1) / S::kWaves : 8;
      GL_CUDA_UNROLL
      for (int u = 0; u < kPer; u++) {
        const int j = kSpread ? wave + u * S::kWaves : u;
        if constexpr (kSpread)
          if (j >= 8) break;
        const uint32_t t = c0 + ct * kTile + gl_acc_col(j);
        float s = part[j * kWave + lane];
        GL_CUDA_UNROLL
        for (int v = 1; v < S::kWaves; v++) s += part[(v * 8 + j) * kWave + lane];
        if constexpr (E) {
          if (!ep.plain) {
            const float u_s = s * ep.scale;
            s = silu(u_s);
          }
          if (t < n) x16_put(ep.x16, t, row0 + gl_acc_row(j), ep.cols, s, ep.overflow);
          else if (ep.plain) ep.x16[x16_at(t, row0 + gl_acc_row(j), ep.cols)] = (gl_f16) 0.0f;  // mm_x16's tile
                                                                                                 // past n: zero
        }
        if constexpr (__is_same(Take, StoreY)) {
          if (y && t < n) y[(uint64_t) t * ys + row0 + gl_acc_row(j)] = s;
        } else {
          take(ct, u, j, t, s);
        }
      }
    }
  }
}

// Shared prompt-GEMM K-partition body for gemm_kernel and gemm_gated_mean_kernel: double-buffered LDS, exact
// tile()-order partition schedule (slabs p, p + W, ... summed into run[RM][RN]). For SL < 64, stages SP slabs of
// the same partition per barrier (Q5_K / Q5_KR: SP = 4 -> 128 K-vals/barrier & NR = 4 decode_hn; Q4_K: SP = 2).
template <quant::Type T, class S>
__host__ __device__ constexpr int gemm_stage_slabs() {
  return S::kSlab >= 64 ? 1 : (T == quant::kQ5_KR || T == quant::kQ5_K) ? 128 / S::kSlab : 64 / S::kSlab;
}
template <quant::Type T, class S, int RM, int RN, int WR, int WC, bool AllowRun4, bool PipeB = false>
__device__ __attribute__((always_inline)) inline void gemm_body(
    const uint8_t* __restrict__ w, uint32_t row0, uint32_t row_end, uint32_t cols, const gl_f16* const (&xb)[RN],
    const bool (&live)[RN], int wr, gl_f16 (*lds2)[gemm_stage_slabs<T, S>() * kTile * RM * WR * (S::kSlab + kPad)],
    f8 (&run)[RM][RN]) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, G = SL / kTile, W = S::kWaves, BM = kTile * RM * WR;
  constexpr int SP = gemm_stage_slabs<T, S>();
  static_assert(SP == 1 || SP == 2 || SP == 4, "1, 2 or 4 slabs per stage");
  constexpr int RL = SL + kPad, CPR = SL / quant::kChunk, CH = BM * CPR / 256;
  static_assert((BM * CPR) % 256 == 0, "a slab's chunks whole");
  constexpr int NR = (AllowRun4 && kRuns<T> && CPR % 4 == 0 && (BM * CPR * SP / 4) % 256 == 0 && T != quant::kQ4_K) ? 4
                   : (AllowRun4 && kRuns<T> && CPR % 2 == 0 && (BM * CPR * SP / 2) % 256 == 0) ? 2 : 1;
  constexpr int RUNS = (BM * CPR * SP / NR) / 256;
  constexpr int R_SLAB = BM * CPR / NR;  // runs per single slab
  const uint32_t slabs = cols / SL;
  const int nparts = slabs < (uint32_t) W ? (int) slabs : W;  // (slabs < W: waves nparts..W-1 add +0 in tile)
  auto stage_len = [&](uint32_t s) -> int {
    if constexpr (SP == 1) return 1;
    const uint32_t rem = (slabs - 1u - s) / (uint32_t) W + 1u;
    return rem < (uint32_t) SP ? (int) rem : SP;
  };
  constexpr bool kRawSplit = (gl_cuda || !PipeB) && (NR > 1) && quant::RawRun<T, NR>::kSplit;
  auto load_raw_runs = [&](uint32_t s0, int step, quant::RawRun<T, NR>* out) gl_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int idx = threadIdx.x + 256 * c;
      const int sp = SP == 1 ? 0 : idx / R_SLAB;
      if (SP > 1 && sp >= step) continue;
      const int u = SP == 1 ? idx : idx % R_SLAB;
      const int r = u / (CPR / NR), ck = (u % (CPR / NR)) * NR;
      const uint32_t row = row0 + r < row_end ? row0 + r : row_end - 1;
      const uint32_t k0 = (s0 + (uint32_t) sp * W) * SL;
      int kk;
      out[c].load(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk);
    }
  };
  auto decode_raw_runs = [&](int step, const quant::RawRun<T, NR>* in, h8 (*out)[NR]) gl_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int idx = threadIdx.x + 256 * c;
      const int sp = SP == 1 ? 0 : idx / R_SLAB;
      if (SP > 1 && sp >= step) continue;
      in[c].decode(out[c]);
    }
  };
  auto decode_runs = [&](uint32_t s0, int step, h8 (*out)[NR]) gl_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int idx = threadIdx.x + 256 * c;
      const int sp = SP == 1 ? 0 : idx / R_SLAB;
      if (SP > 1 && sp >= step) continue;
      const int u = SP == 1 ? idx : idx % R_SLAB;
      const int r = u / (CPR / NR), ck = (u % (CPR / NR)) * NR;
      const uint32_t row = row0 + r < row_end ? row0 + r : row_end - 1;
      const uint32_t k0 = (s0 + (uint32_t) sp * W) * SL;
      int kk;
      quant::decode_hn<T, NR>(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk, out[c]);
    }
  };
  auto put_runs = [&](gl_f16* buf, int step, h8 (*v)[NR]) gl_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int idx = threadIdx.x + 256 * c;
      const int sp = SP == 1 ? 0 : idx / R_SLAB;
      if (SP > 1 && sp >= step) continue;
      const int u = SP == 1 ? idx : idx % R_SLAB;
      const int r = u / (CPR / NR), ck = (u % (CPR / NR)) * NR;
      gl_f16* dst = buf + sp * BM * RL;
#pragma unroll
      for (int x = 0; x < NR; x++) *(h8*) (dst + r * RL + (ck + x) * quant::kChunk) = v[c][x];
    }
  };
  auto decode = [&](uint32_t s0, int step, h8 (*out)[CH]) gl_cuda_inline {
#pragma unroll
    for (int sp = 0; sp < SP; sp++) {
      if (sp >= step) break;
      const uint32_t k0 = (s0 + (uint32_t) sp * W) * SL;
#pragma unroll
      for (int c = 0; c < CH; c++) {
        const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
        const uint32_t row = row0 + r < row_end ? row0 + r : row_end - 1;
        int kk;
        out[sp][c] = quant::decode_h<T>(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk);
      }
    }
  };
  auto put = [&](gl_f16* buf, int step, const h8 (*v)[CH]) gl_cuda_inline {
#pragma unroll
    for (int sp = 0; sp < SP; sp++) {
      if (sp >= step) break;
      gl_f16* dst = buf + sp * BM * RL;
#pragma unroll
      for (int c = 0; c < CH; c++) {
        const int d = threadIdx.x + 256 * c, r = d / CPR, ck = d % CPR;
        *(h8*) (dst + r * RL + ck * quant::kChunk) = v[sp][c];
      }
    }
  };
  f8 acc[RM][RN];
#pragma unroll
  for (int i = 0; i < RM; i++)
#pragma unroll
    for (int j = 0; j < RN; j++) acc[i][j] = f8{};
  int cur_step = stage_len(0);
  if constexpr (kRawSplit) {
    quant::RawRun<T, NR> rv[RUNS];
    load_raw_runs(0, cur_step, rv);
    h8 v[RUNS][NR];
    decode_raw_runs(cur_step, rv, v);
    put_runs(lds2[0], cur_step, v);
  } else if constexpr (NR > 1) {
    h8 v[RUNS][NR];
    decode_runs(0, cur_step, v);
    put_runs(lds2[0], cur_step, v);
  } else {
    h8 v[SP][CH];
    decode(0, cur_step, v);
    put(lds2[0], cur_step, v);
  }
  __syncthreads();
  int p = 0, cur = 0;
  uint32_t sl = 0;
  for (;;) {
    const uint32_t next_in_p = sl + (uint32_t) cur_step * W;
    const bool more_p = next_in_p < slabs;
    const int np = more_p ? p : p + 1;
    const uint32_t nsl = more_p ? next_in_p : (uint32_t) np;
    const bool next = np < nparts;
    const int nxt_step = next ? stage_len(nsl) : 0;
    quant::RawRun<T, NR> rv[kRawSplit ? RUNS : 1];
    h8 v_run[(NR > 1 && !kRawSplit) ? RUNS : 1][(NR > 1 && !kRawSplit) ? NR : 1];
    h8 v_one[NR > 1 ? 1 : SP][NR > 1 ? 1 : CH];
    if (next) {
      if constexpr (kRawSplit) load_raw_runs(nsl, nxt_step, rv);
      else if constexpr (NR > 1) decode_runs(nsl, nxt_step, v_run);
      else decode(nsl, nxt_step, v_one);
    }
#pragma unroll
    for (int sp = 0; sp < SP; sp++) {
      if (sp >= cur_step) break;
      const uint32_t k0 = (sl + (uint32_t) sp * W) * SL;
      const gl_f16* lds = lds2[cur] + sp * BM * RL;
      const uint64_t g_base = (uint64_t) (k0 / kTile) * kFrag;
      if constexpr (PipeB) {
        gl_fb bc[RN];
#pragma unroll
        for (int j = 0; j < RN; j++) bc[j] = gl_load_b(xb[j] + g_base);
#pragma unroll
        for (int g = 0; g < G; g++) {
          gl_fa a[RM];
          gl_fb bn[RN];
#pragma unroll
          for (int i = 0; i < RM; i++) a[i] = gl_load_a_lds(lds + (wr * RM + i) * kTile * RL + g * kTile, RL);
          if (g + 1 < G) {
            const uint64_t gn_off = g_base + (uint64_t) (g + 1) * kFrag;
#pragma unroll
            for (int j = 0; j < RN; j++) bn[j] = gl_load_b(xb[j] + gn_off);
          }
#pragma unroll
          for (int j = 0; j < RN; j++)
            if (live[j])
#pragma unroll
              for (int i = 0; i < RM; i++) acc[i][j] = gl_mma(a[i], bc[j], acc[i][j]);
          if (g + 1 < G)
#pragma unroll
            for (int j = 0; j < RN; j++) bc[j] = bn[j];
        }
      } else {
#pragma unroll
        for (int g = 0; g < G; g++) {
          gl_fa a[RM];
          gl_fb b[RN];
#pragma unroll
          for (int i = 0; i < RM; i++) a[i] = gl_load_a_lds(lds + (wr * RM + i) * kTile * RL + g * kTile, RL);
          const uint64_t g_off = g_base + (uint64_t) g * kFrag;
#pragma unroll
          for (int j = 0; j < RN; j++) b[j] = gl_load_b(xb[j] + g_off);
          // Guarded WMMA keeps per-j vmcnt waits overlapped with b[j+1..RN-1] loads and prevents LLVM from hoisting
          // all G iterations' global loads at once.
#pragma unroll
          for (int j = 0; j < RN; j++)
            if (live[j])
#pragma unroll
              for (int i = 0; i < RM; i++) acc[i][j] = gl_mma(a[i], b[j], acc[i][j]);
        }
      }
    }
    if (!more_p) {  // the partition's sum done: into the running sum, the next from zero
#pragma unroll
      for (int i = 0; i < RM; i++)
#pragma unroll
        for (int j = 0; j < RN; j++) {
          if (p == 0) run[i][j] = acc[i][j];
          else
#pragma unroll
            for (int e = 0; e < 8; e++) run[i][j][e] += acc[i][j][e];
          acc[i][j] = f8{};
        }
    }
    if (!next) break;
    if constexpr (kRawSplit) {
      h8 v[RUNS][NR];
      decode_raw_runs(nxt_step, rv, v);
      put_runs(lds2[cur ^ 1], nxt_step, v);
    } else if constexpr (NR > 1) {
      put_runs(lds2[cur ^ 1], nxt_step, v_run);
    } else {
      put(lds2[cur ^ 1], nxt_step, v_one);  // the other buffer: read last before the barrier ending the slab before
    }
    __syncthreads();
    cur ^= 1, p = np, sl = nsl, cur_step = nxt_step;
  }
}

// a prompt's GEMM (cols >= the shape's W slabs, many tokens): a block BM = 16 RM WR rows x BN = 16 RN WC tokens
template <quant::Type T, class S, int RM, int RN, int WR, int WC, bool PipeB = false>
__global__ __launch_bounds__(256) void gemm_kernel(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                                                   uint32_t rows0, uint32_t rows1, uint32_t cols,
                                                   const gl_f16* __restrict__ x16, uint32_t n,
                                                   float* __restrict__ y0, float* __restrict__ y1, uint32_t ys0,
                                                   uint32_t ys1) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, W = S::kWaves, BM = kTile * RM * WR, BN = kTile * RN * WC, RL = SL + kPad;
  alignas(32) __shared__ gl_f16 lds2[2][gemm_stage_slabs<T, S>() * BM * RL];
  const uint8_t* w = blockIdx.y ? w1 : w0;
  const uint32_t rows = blockIdx.y ? rows1 : rows0, ys = blockIdx.y ? ys1 : ys0;
  float* y = blockIdx.y ? y1 : y0;
  // 2D L2 tile swizzle: sweep z across groups of 8 row-blocks so concurrent token-blocks share w in L2 (0-ULP).
  uint32_t bx = blockIdx.x, bz = blockIdx.z;
  if (gridDim.z > 1u && gridDim.x > 8u) {
    constexpr uint32_t kGM = 8u;
    const uint32_t lin = bz * gridDim.x + bx;
    const uint32_t group_sz = kGM * gridDim.z;
    const uint32_t grp = lin / group_sz;
    const uint32_t r0 = grp * kGM;
    const uint32_t gm = gridDim.x - r0 < kGM ? gridDim.x - r0 : kGM;
    const uint32_t rem = lin - grp * group_sz;
    bx = r0 + rem % gm;
    bz = rem / gm;
  }
  const uint32_t row0 = bx * BM, c0 = bz * BN;
  if (row0 >= rows) return;  // the whole block
  const int wave = threadIdx.x / kWave, wr = wave / WC, wc = wave % WC;
  const gl_f16* xb[RN];
  bool live[RN];
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n, xb[j] = x16 + x16_at(t0 < n ? t0 : c0, 0, cols);
  }
  f8 run[RM][RN];
  gemm_body<T, S, RM, RN, WR, WC, true, PipeB>(w, row0, rows, cols, xb, live, wr, lds2, run);
  const uint32_t slabs = cols / SL;
  if constexpr (!PipeB || gl_cuda || T == quant::kBF16 || T == quant::kBF16R || T == quant::kFP8_128) {
    constexpr int kEpiStride = kTile + 1;
    static_assert(8 * kTile * kEpiStride * sizeof(float) <= sizeof(lds2), "lds2 fits per-wave 16x17 float tile");
    __syncthreads();
    float (*epi)[kEpiStride] = (float (*)[kEpiStride]) ((uint8_t*) lds2 + wave * kTile * kEpiStride * sizeof(float));
    const int lane = threadIdx.x & 31, half_w = lane >> 4, dr = lane & 15;
#pragma unroll
    for (int j = 0; j < RN; j++) {
      const uint32_t t_tile = c0 + (wc * RN + j) * kTile;
      if (t_tile >= n) continue;
#pragma unroll
      for (int i = 0; i < RM; i++) {
        const uint32_t r = row0 + (wr * RM + i) * kTile;
        if (r >= rows) continue;
#pragma unroll
        for (int e = 0; e < 8; e++)
          epi[gl_acc_col(e)][gl_acc_row(e)] = slabs < (uint32_t) W ? run[i][j][e] + 0.0f : run[i][j][e];
        gl_wave_barrier();
        if (r + (uint32_t) dr < rows) {
#pragma unroll
          for (int tk = 0; tk < kTile; tk += 2) {
            const uint32_t t = t_tile + (uint32_t) (tk + half_w);
            if (t < n) y[(uint64_t) t * ys + r + (uint32_t) dr] = epi[tk + half_w][dr];
          }
        }
        gl_wave_barrier();
      }
    }
    return;
  }
#pragma unroll
  for (int j = 0; j < RN; j++)
#pragma unroll
    for (int i = 0; i < RM; i++) {
      const uint32_t r = row0 + (wr * RM + i) * kTile;
      if (r >= rows) continue;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const uint32_t t = c0 + (wc * RN + j) * kTile + gl_acc_col(e);
        if (t < n) y[(uint64_t) t * ys + r + gl_acc_row(e)] = slabs < (uint32_t) W ? run[i][j][e] + 0.0f : run[i][j][e];
      }
    }
}

// a prompt's GEMM whose rows are heads of hk values, each head's first nk the f16 keys part (k16 [head][token][nk], past
// f16's range the overflow flag) and its rest F32 (rest [token][head][hk - nk]): gemm_kernel's sums, no row written twice
// or converted after. a wave's row tiles in twos, a two on one side
// (nk, hk whole blocks of 32): a 64-byte line a token at least
template <quant::Type T, class S, int RM, int RN, int WR, int WC, bool PipeB>
__global__ __launch_bounds__(256) void gemm_heads_kernel(const uint8_t* __restrict__ w, uint32_t rows, uint32_t cols,
                                                         const gl_f16* __restrict__ x16, uint32_t n, uint32_t hk,
                                                         uint32_t nk, gl_f16* __restrict__ k16,
                                                         float* __restrict__ rest, int32_t* overflow) {
  static_assert(WR * WC * kWave == 256 && RM % 2 == 0, "8 waves, row tiles in twos");
  constexpr int SL = S::kSlab, W = S::kWaves, BM = kTile * RM * WR, BN = kTile * RN * WC, RL = SL + kPad;
  alignas(32) __shared__ gl_f16 lds2[2][gemm_stage_slabs<T, S>() * BM * RL];
  uint32_t bx = blockIdx.x, bz = blockIdx.z;
  if (gridDim.z > 1u && gridDim.x > 8u) {
    constexpr uint32_t kGM = 8u;
    const uint32_t lin = bz * gridDim.x + bx;
    const uint32_t group_sz = kGM * gridDim.z;
    const uint32_t grp = lin / group_sz;
    const uint32_t r0 = grp * kGM;
    const uint32_t gm = gridDim.x - r0 < kGM ? gridDim.x - r0 : kGM;
    const uint32_t rem = lin - grp * group_sz;
    bx = r0 + rem % gm;
    bz = rem / gm;
  }
  const uint32_t row0 = bx * BM, c0 = bz * BN;
  if (row0 >= rows) return;  // the whole block
  const int wave = threadIdx.x / kWave, wr = wave / WC, wc = wave % WC;
  const gl_f16* xb[RN];
  bool live[RN];
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n, xb[j] = x16 + x16_at(t0 < n ? t0 : c0, 0, cols);
  }
  f8 run[RM][RN];
  gemm_body<T, S, RM, RN, WR, WC, true, PipeB>(w, row0, rows, cols, xb, live, wr, lds2, run);
  const bool few = cols / SL < (uint32_t) W;
  constexpr int kE = 2 * kTile + 1;  // a token's 32 rows, off the banks' stride
  static_assert(8 * kTile * kE * sizeof(float) <= sizeof(lds2), "lds2 fits a wave's 16 x 33 floats");
  __syncthreads();
  float (*e)[kE] = (float (*)[kE]) ((float*) lds2 + wave * kTile * kE);
  const uint32_t lane = threadIdx.x % kWave;
  bool over = false;
#pragma unroll
  for (int j = 0; j < RN; j++)
#pragma unroll
    for (int i2 = 0; i2 < RM; i2 += 2) {
      const uint32_t t0 = c0 + (wc * RN + j) * kTile, r0 = row0 + (wr * RM + i2) * kTile, h = r0 / hk, in = r0 % hk;
      if (!live[j] || r0 >= rows) continue;
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int k = 0; k < 8; k++)
          e[gl_acc_col(k)][i * kTile + gl_acc_row(k)] = few ? run[i2 + i][j][k] + 0.0f : run[i2 + i][j][k];
      gl_wave_barrier();
#pragma unroll
      for (uint32_t q = 0; q < 2; q++) {  // a lane 8 of a token's 32 rows, in two tokens
        const uint32_t r = lane / 4 + 8 * q, c = lane % 4 * 8, t = t0 + r;
        if (t >= n) continue;
        const float* v = e[r] + c;
        if (in < nk) {
          __attribute__((aligned(16))) gl_f16 o[8];
#pragma unroll
          for (int k = 0; k < 8; k++) {
            float x = v[k];
            gl_keep(x);
            over |= !(fabsf(x) <= kF16Max);
            o[k] = (gl_f16) x;
          }
          *(uint4*) (k16 + ((uint64_t) h * n + t) * nk + in + c) = *(const uint4*) o;
        } else {
          float4* o = (float4*) (rest + ((uint64_t) t * (rows / hk) + h) * (hk - nk) + (in - nk) + c);
          o[0] = make_float4(v[0], v[1], v[2], v[3]), o[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
      }
      gl_wave_barrier();
    }
  if (over) atomicOr(overflow, 1);
}

// Fused dense up + clamped_relu2 -> tiled f16 xe16 prompt GEMM (Mistral 5 dense FFN & shared expert):
// runs gemm_body's exact K-partition sums (0-ULP identical to gemm_kernel + m5_clamped_relu2) and writes coalesced
// 512-byte bursts directly into xe16, eliminating the F32 intermediate write+read and activation launch.
template <quant::Type T, class S, int RM, int RN, int WR, int WC, bool PipeB = false>
__global__ __launch_bounds__(256) void gemm_crelu2_kernel(const uint8_t* __restrict__ w, uint32_t rows, uint32_t cols,
                                                          const gl_f16* __restrict__ x16, uint32_t n,
                                                          float clamp_scale, float inv_clamp,
                                                          gl_f16* __restrict__ xe16, int32_t* __restrict__ overflow) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, W = S::kWaves, BM = kTile * RM * WR, BN = kTile * RN * WC, RL = SL + kPad;
  alignas(32) __shared__ gl_f16 lds2[2][gemm_stage_slabs<T, S>() * BM * RL];
  uint32_t bx = blockIdx.x, bz = blockIdx.z;
  if (gridDim.z > 1u && gridDim.x > 8u) {
    constexpr uint32_t kGM = 8u;
    const uint32_t lin = bz * gridDim.x + bx;
    const uint32_t group_sz = kGM * gridDim.z;
    const uint32_t grp = lin / group_sz;
    const uint32_t r0 = grp * kGM;
    const uint32_t gm = gridDim.x - r0 < kGM ? gridDim.x - r0 : kGM;
    const uint32_t rem = lin - grp * group_sz;
    bx = r0 + rem % gm;
    bz = rem / gm;
  }
  const uint32_t row0 = bx * BM, c0 = bz * BN;
  if (row0 >= rows) return;
  const int wave = threadIdx.x / kWave, lane = threadIdx.x & 31;
  const int wr = wave / WC, wc = wave % WC;
  const gl_f16* xb[RN];
  bool live[RN];
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n, xb[j] = x16 + x16_at(t0 < n ? t0 : c0, 0, cols);
  }
  f8 run[RM][RN];
  gemm_body<T, S, RM, RN, WR, WC, true, PipeB>(w, row0, rows, cols, xb, live, wr, lds2, run);
  const uint32_t slabs = cols / SL;
  const uint32_t n16 = (n + kTile - 1) / kTile * kTile;
  constexpr int kHStride = kTile + 2;
  static_assert(8 * kTile * kHStride * sizeof(gl_f16) <= sizeof(lds2), "lds2 fits per-wave 16x18 f16 tile");
  const bool fast_store = (((uintptr_t) xe16 & 15u) == 0u);
  if (fast_store) __syncthreads();
  gl_f16 (*hepi)[kHStride] = (gl_f16 (*)[kHStride]) ((uint8_t*) lds2 + wave * kTile * kHStride * sizeof(gl_f16));
  bool over = false;
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t_tile = c0 + (wc * RN + j) * kTile;
    if (t_tile >= n16) continue;
#pragma unroll
    for (int i = 0; i < RM; i++) {
      const uint32_t r0 = row0 + (wr * RM + i) * kTile;
      if (r0 >= rows) continue;
      if (fast_store) {
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const uint32_t ce = (uint32_t) gl_acc_col(e);
          const uint32_t t = t_tile + ce;
          gl_f16 hv = (gl_f16) 0.0f;
          if (t < n) {
            const float uv = slabs < (uint32_t) W ? run[i][j][e] + 0.0f : run[i][j][e];
            float val = m5act::clamped_relu2(uv, clamp_scale, inv_clamp);
            over |= !(fabsf(val) <= kF16Max);
            gl_keep(val);
            hv = (gl_f16) val;
          }
          hepi[ce][gl_acc_row(e)] = hv;
        }
        gl_wave_barrier();
        const int tk = lane >> 1, c_off = (lane & 1) * 8;
        const uint32_t* p4 = (const uint32_t*) &hepi[tk][c_off];
        *(uint4*) (xe16 + x16_at(t_tile, r0, rows) + (uint64_t) lane * 8u) = uint4{p4[0], p4[1], p4[2], p4[3]};
        gl_wave_barrier();
      } else {
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const uint32_t t = t_tile + (uint32_t) gl_acc_col(e);
          const uint32_t r = r0 + (uint32_t) gl_acc_row(e);
          float val = 0.0f;
          if (t < n) {
            const float uv = slabs < (uint32_t) W ? run[i][j][e] + 0.0f : run[i][j][e];
            val = m5act::clamped_relu2(uv, clamp_scale, inv_clamp);
            over |= !(fabsf(val) <= kF16Max);
            gl_keep(val);
          }
          if (t < n16) xe16[x16_at(t, r, rows)] = (gl_f16) val;
        }
      }
    }
  }
  if (over) atomicOr(overflow, 1);
}

// Fused dense gate + up + SwiGLU prompt GEMM (BM = 64, BN = 128): holds both gate and up slabs in XOR-swizzled
// (HIP, SL >= 64) or padded LDS so x16 is loaded once for both WMMAs, then writes tiled f16 xe16 directly (0-ULP
// identical to gemm_kernel / tile + ops_swiglu_x16; pads rows [n .. n16) with 0.0f).
template <quant::Type T, class S, int RM, int RN, int WR, int WC>
__global__ __launch_bounds__(256) void gemm_swiglu_kernel(const uint8_t* __restrict__ wg,
                                                          const uint8_t* __restrict__ wu, uint32_t rows, uint32_t cols,
                                                          const gl_f16* __restrict__ x16, uint32_t n, float lim,
                                                          gl_f16* __restrict__ xe16, int32_t* __restrict__ overflow) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, G = SL / kTile, W = S::kWaves, BM = kTile * RM * WR, BN = kTile * RN * WC;
  constexpr int SP = (SL == 32 && kRuns<T>) ? 4 : 1;
  constexpr bool kSwiz = !gl_cuda && SL >= 64;
  constexpr int RL = kSwiz ? SL : SL + kPad, CPR = SL / quant::kChunk;
  constexpr int NR = !kRuns<T> ? 1 : CPR % 4 == 0 && (BM * CPR * SP / 4) % 256 == 0 && T != quant::kQ4_K ? 4
                    : CPR % 2 == 0 && (BM * CPR * SP / 2) % 256 == 0 ? 2 : 1;
  constexpr int RUNS = (BM * CPR * SP / NR) / 256;
  constexpr int R_SLAB = BM * CPR / NR;
  constexpr bool kDbl = !gl_cuda && (2 * 2 * SP * BM * RL * (int) sizeof(gl_f16)) <= 32768 && (RM * RN <= 2);
  static_assert((SL == 128 || SL == 64 || SL == 32) && (BM * CPR * SP) % (256 * NR) == 0, "swizzled/padded slabs");
  alignas(32) __shared__ gl_f16 lds2[kDbl ? 2 : 1][2][SP * BM * RL];
  // 2D L2/MALL tile swizzle: sweep token-blocks across groups of 8 row-blocks so wg/wu stay hot in cache (0-ULP).
  uint32_t bx = blockIdx.x, by = blockIdx.y;
  if (gridDim.y > 1u && gridDim.x > 8u) {
    constexpr uint32_t kGM = 8u;
    const uint32_t lin = by * gridDim.x + bx;
    const uint32_t group_sz = kGM * gridDim.y;
    const uint32_t grp = lin / group_sz;
    const uint32_t r0 = grp * kGM;
    const uint32_t gm = gridDim.x - r0 < kGM ? gridDim.x - r0 : kGM;
    const uint32_t rem = lin - grp * group_sz;
    bx = r0 + rem % gm;
    by = rem / gm;
  }
  const uint32_t row0 = bx * BM, c0 = by * BN;
  if (row0 >= rows || c0 >= n) return;
  const int wave = threadIdx.x / kWave;
  const int wr = wave / WC, wc = wave % WC;
  const gl_f16* xb[RN];
  bool live[RN];
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n, xb[j] = x16 + x16_at(t0 < n ? t0 : c0, 0, cols);
  }
  f8 run_g[RM][RN], acc_g[RM][RN], run_u[RM][RN], acc_u[RM][RN];
  const uint32_t slabs = cols / SL;
  const int nparts = slabs < (uint32_t) W ? (int) slabs : W;
  auto stage_len = [&](uint32_t s) -> int {
    if constexpr (SP == 1) return 1;
    const uint32_t rem = (slabs - 1u - s) / (uint32_t) W + 1u;
    return rem < (uint32_t) SP ? (int) rem : SP;
  };
  auto decode_w = [&](const uint8_t* w, uint32_t s0, int step, h8 (*out)[NR]) gl_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int idx = threadIdx.x + 256 * c;
      const int sp = SP == 1 ? 0 : idx / R_SLAB;
      if (SP > 1 && sp >= step) continue;
      const int u = SP == 1 ? idx : idx % R_SLAB;
      const int r = u / (CPR / NR), ck = (u % (CPR / NR)) * NR;
      const uint32_t row = row0 + r < rows ? row0 + r : rows - 1;
      const uint32_t k0 = (s0 + (uint32_t) sp * W) * SL;
      int kk;
      if constexpr (NR > 1)
        quant::decode_hn<T, NR>(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk, out[c]);
      else
        out[c][0] = quant::decode_h<T>(quant::at<T>(w, row, cols, k0 / quant::kChunk + ck, &kk), kk);
    }
  };
  auto put_w = [&](gl_f16* buf, int step, h8 (*v)[NR]) gl_cuda_inline {
#pragma unroll
    for (int c = 0; c < RUNS; c++) {
      const int idx = threadIdx.x + 256 * c;
      const int sp = SP == 1 ? 0 : idx / R_SLAB;
      if (SP > 1 && sp >= step) continue;
      const int u = SP == 1 ? idx : idx % R_SLAB;
      const int r = u / (CPR / NR), ck = (u % (CPR / NR)) * NR;
      gl_f16* dst = buf + sp * BM * RL;
#pragma unroll
      for (int x = 0; x < NR; x++) {
        if constexpr (kSwiz) {
          const int g_tile = ((ck + x) >> 1) ^ (r & (G - 1));
          const int sub = (ck + x) & 1;
          *(h8*) (dst + r * RL + g_tile * 16 + sub * 8) = v[c][x];
        } else {
          *(h8*) (dst + r * RL + (ck + x) * quant::kChunk) = v[c][x];
        }
      }
    }
  };
#pragma unroll
  for (int i = 0; i < RM; i++)
#pragma unroll
    for (int j = 0; j < RN; j++) acc_g[i][j] = f8{}, acc_u[i][j] = f8{};
  int p = 0, cur = 0;
  uint32_t sl = 0;
  if constexpr (kDbl) {
    const int step0 = stage_len(0);
    h8 vg[RUNS][NR], vu[RUNS][NR];
    decode_w(wg, 0, step0, vg);
    decode_w(wu, 0, step0, vu);
    put_w(lds2[0][0], step0, vg);
    put_w(lds2[0][1], step0, vu);
    __syncthreads();
  }
  for (;;) {
    const int step = stage_len(sl);
    const uint32_t next_in_p = sl + (uint32_t) step * W;
    const bool more_p = next_in_p < slabs;
    const int np = more_p ? p : p + 1;
    const uint32_t nsl = more_p ? next_in_p : (uint32_t) np;
    const bool next = np < nparts;
    const int nstep = next ? stage_len(nsl) : 0;
    h8 vg_p[kDbl ? RUNS : 1][kDbl ? NR : 1], vu_p[kDbl ? RUNS : 1][kDbl ? NR : 1];
    if constexpr (kDbl) {
      if (next) {
        decode_w(wg, nsl, nstep, vg_p);
        decode_w(wu, nsl, nstep, vu_p);
      }
    } else if constexpr (gl_cuda || (RM * RN >= 4)) {
      h8 v[RUNS][NR];
      decode_w(wg, sl, step, v);
      put_w(lds2[0][0], step, v);
      decode_w(wu, sl, step, v);
      put_w(lds2[0][1], step, v);
      __syncthreads();
    } else {
      h8 vg[RUNS][NR], vu[RUNS][NR];
      decode_w(wg, sl, step, vg);
      decode_w(wu, sl, step, vu);
      put_w(lds2[0][0], step, vg);
      put_w(lds2[0][1], step, vu);
      __syncthreads();
    }
#pragma unroll
    for (int sp = 0; sp < SP; sp++) {
      if (sp >= step) break;
      const uint32_t k0 = (sl + (uint32_t) sp * W) * SL;
      const gl_f16* lg = lds2[kDbl ? cur : 0][0] + sp * BM * RL;
      const gl_f16* lu = lds2[kDbl ? cur : 0][1] + sp * BM * RL;
      const uint64_t g_base = (uint64_t) (k0 / kTile) * kFrag;
      gl_fb bc[RN];
#pragma unroll
      for (int j = 0; j < RN; j++) bc[j] = gl_load_b(xb[j] + g_base);
#pragma unroll
      for (int g = 0; g < G; g++) {
        gl_fb bn[RN];
        if (g + 1 < G) {
          const uint64_t gn_off = g_base + (uint64_t) (g + 1) * kFrag;
#pragma unroll
          for (int j = 0; j < RN; j++) bn[j] = gl_load_b(xb[j] + gn_off);
        }
        if constexpr (gl_cuda) {
          gl_fa a[RM];
#pragma unroll
          for (int i = 0; i < RM; i++) a[i] = gl_load_a_lds(lg + (wr * RM + i) * kTile * RL + g * kTile, RL);
#pragma unroll
          for (int j = 0; j < RN; j++)
            if (live[j])
#pragma unroll
              for (int i = 0; i < RM; i++) acc_g[i][j] = gl_mma(a[i], bc[j], acc_g[i][j]);
#pragma unroll
          for (int i = 0; i < RM; i++) a[i] = gl_load_a_lds(lu + (wr * RM + i) * kTile * RL + g * kTile, RL);
#pragma unroll
          for (int j = 0; j < RN; j++)
            if (live[j])
#pragma unroll
              for (int i = 0; i < RM; i++) acc_u[i][j] = gl_mma(a[i], bc[j], acc_u[i][j]);
        } else {
          gl_fa ag[RM], au[RM];
#pragma unroll
          for (int i = 0; i < RM; i++) {
            if constexpr (kSwiz) {
              const int lr = (wr * RM + i) * kTile + (threadIdx.x & 15);
              const int gs = g ^ (lr & (G - 1));
              ag[i] = *(const gl_h16*) (lg + lr * RL + gs * 16);
              au[i] = *(const gl_h16*) (lu + lr * RL + gs * 16);
            } else {
              ag[i] = gl_load_a_lds(lg + (wr * RM + i) * kTile * RL + g * kTile, RL);
              au[i] = gl_load_a_lds(lu + (wr * RM + i) * kTile * RL + g * kTile, RL);
            }
          }
#pragma unroll
          for (int j = 0; j < RN; j++)
            if (live[j]) {
#pragma unroll
              for (int i = 0; i < RM; i++) acc_g[i][j] = gl_mma(ag[i], bc[j], acc_g[i][j]);
#pragma unroll
              for (int i = 0; i < RM; i++) acc_u[i][j] = gl_mma(au[i], bc[j], acc_u[i][j]);
            }
        }
        if (g + 1 < G)
#pragma unroll
          for (int j = 0; j < RN; j++) bc[j] = bn[j];
      }
    }
    if (!more_p) {
#pragma unroll
      for (int i = 0; i < RM; i++)
#pragma unroll
        for (int j = 0; j < RN; j++) {
          if (p == 0) run_g[i][j] = acc_g[i][j], run_u[i][j] = acc_u[i][j];
          else
#pragma unroll
            for (int e = 0; e < 8; e++) run_g[i][j][e] += acc_g[i][j][e], run_u[i][j][e] += acc_u[i][j][e];
          acc_g[i][j] = f8{}, acc_u[i][j] = f8{};
        }
    }
    if (!next) break;
    if constexpr (kDbl) {
      put_w(lds2[cur ^ 1][0], nstep, vg_p);
      put_w(lds2[cur ^ 1][1], nstep, vu_p);
      __syncthreads();
      cur ^= 1;
    } else {
      __syncthreads();
    }
    p = np, sl = nsl;
  }
  const uint32_t n16 = (n + kTile - 1) / kTile * kTile;
  constexpr int kHStride = kTile + 2;
  static_assert(8 * kTile * kHStride * sizeof(gl_f16) <= sizeof(lds2), "lds2 fits per-wave 16x18 f16 tile");
  const bool fast_store = ((uintptr_t) xe16 & 15u) == 0u;
  if (fast_store) __syncthreads();
  gl_f16 (*hepi)[kHStride] = (gl_f16 (*)[kHStride]) ((uint8_t*) lds2 + wave * kTile * kHStride * sizeof(gl_f16));
  const int lane = threadIdx.x & 31;
  bool over = false;
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t_base = c0 + (wc * RN + j) * kTile;
    if (t_base >= n16) continue;
#pragma unroll
    for (int i = 0; i < RM; i++) {
      const uint32_t r0 = row0 + (wr * RM + i) * kTile;
      if (r0 >= rows) continue;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const uint32_t tc = (uint32_t) gl_acc_col(e), tr = (uint32_t) gl_acc_row(e);
        const uint32_t t = t_base + tc;
        float val = 0.0f;
        if (t < n) {
          const float gv = slabs < (uint32_t) W ? run_g[i][j][e] + 0.0f : run_g[i][j][e];
          const float uv = slabs < (uint32_t) W ? run_u[i][j][e] + 0.0f : run_u[i][j][e];
          val = swiglu_clamped(gv, uv, lim);
          over |= !(fabsf(val) <= kF16Max);
          gl_keep(val);
        }
        if (fast_store)
          hepi[tc][tr] = (gl_f16) val;
        else if (t < n16)
          xe16[x16_at(t, r0 + tr, rows)] = (gl_f16) val;
      }
      if (fast_store) {
        gl_wave_barrier();
        const int tk = lane >> 1, c_off = (lane & 1) * 8;
        const uint32_t* p4 = (const uint32_t*) &hepi[tk][c_off];
        *(uint4*) (xe16 + x16_at(t_base, r0, rows) + (uint64_t) lane * 8u) = uint4{p4[0], p4[1], p4[2], p4[3]};
        gl_wave_barrier();
      }
    }
  }
  if (over) atomicOr(overflow, 1);
}

// one matrix, or two of one type on the same x16 (blockIdx.y the matrix: a pair's blocks in one launch - the shared
// expert's gate and up, q_a and kv), each tile as alone; the grid's rows the larger's, a block past its matrix's
// rows nothing
template <quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void kernel(const uint8_t* __restrict__ w0,
                                                            const uint8_t* __restrict__ w1, uint32_t rows0,
                                                            uint32_t rows1, uint32_t cols,
                                                            const gl_f16* __restrict__ x16, uint32_t n,
                                                            float* __restrict__ y0, float* __restrict__ y1,
                                                            uint32_t ys0, uint32_t ys1) {
  alignas(32) __shared__ gl_f16 lds[tile_lds_halves<T, S, CT>()];
  const uint32_t row0 = blockIdx.x * kTile;
  if (row0 >= (blockIdx.y ? rows1 : rows0)) return;  // the whole block
  tile<T, S, CT>(blockIdx.y ? w1 : w0, row0, cols, x16, cols, blockIdx.z * kTile * CT, n, blockIdx.y ? y1 : y0,
                 blockIdx.y ? ys1 : ys0, lds, Silu{}, StoreY{});
}

// a batch's matrices (mm_batch): one type and cols, each its own x16 - blockIdx.y the part, each tile as alone
constexpr int kBatch = 8;
struct Parts {
  const uint8_t* w[kBatch];
  const gl_f16* x16[kBatch];
  float* y[kBatch];
  uint32_t rows[kBatch], ys[kBatch], tile_end[kBatch];
};
template <quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void batch_kernel(Parts p, uint32_t count, uint32_t cols, uint32_t n) {
  alignas(32) __shared__ gl_f16 lds[tile_lds_halves<T, S, CT>()];
  const uint32_t ti = blockIdx.x;
  uint32_t b = 0;
  while (b + 1 < count && ti >= p.tile_end[b]) b++;
  const uint32_t row0 = (ti - (b ? p.tile_end[b - 1] : 0)) * kTile;
  tile<T, S, CT>(p.w[b], row0, cols, p.x16[b], cols, blockIdx.z * kTile * CT, n, p.y[b], p.ys[b], lds, Silu{},
                 StoreY{});
}

struct PartsX16 {
  Parts p;
  gl_f16* x16_out[kBatch];
  int32_t* overflow;
};
template <quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void batch_x16_kernel(PartsX16 px, uint32_t count, uint32_t cols,
                                                                     uint32_t n) {
  alignas(32) __shared__ gl_f16 lds[tile_lds_halves<T, S, CT>()];
  const uint32_t ti = blockIdx.x;
  uint32_t b = 0;
  while (b + 1 < count && ti >= px.p.tile_end[b]) b++;
  const uint32_t row0 = (ti - (b ? px.p.tile_end[b - 1] : 0)) * kTile;
  const Silu ep = {0.0f, px.x16_out[b], px.overflow, px.p.rows[b], true};
  tile<T, S, CT, true>(px.p.w[b], row0, cols, px.p.x16[b], cols, blockIdx.z * kTile * CT, n, px.p.y[b], px.p.ys[b],
                       lds, ep, StoreY{});
}

// one matrix with the silu epilogue (mm_run_silu)
template <quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void kernel_silu(const uint8_t* __restrict__ w, uint32_t rows,
                                                                 uint32_t cols, const gl_f16* __restrict__ x16,
                                                                 uint32_t n, float* __restrict__ y, uint32_t ys,
                                                                 Silu ep) {
  alignas(32) __shared__ gl_f16 lds[tile_lds_halves<T, S, CT>()];
  const uint32_t row0 = blockIdx.x * kTile;
  if (row0 >= rows) return;
  tile<T, S, CT, true>(w, row0, cols, x16, cols, blockIdx.z * kTile * CT, n, y, ys, lds, ep);
}

#if defined(__CUDACC__)
__device__ __forceinline__ float mm_ldcg(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void mm_stcg(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v));
}

// Register-direct single-wave Q8_0 m16n8k16 accumulator for CUDA n <= 8: zero LDS, zero ldmatrix, zero wave barriers,
// half the MMAs (n <= 8), exact same K-order as wave `wave` of tile<kQ8_0, Shape<128, W, 8>, 1> -> 0-ULP bit-exact.
template <class S>
__device__ __forceinline__ gl_f4 tile_wave_q8_n8_cuda(const uint8_t* __restrict__ w, uint32_t row0, uint32_t cols,
                                                         const gl_f16* __restrict__ x16, int wave, int lane) {
  const int g = lane >> 2, q = lane & 3;
  const size_t rb = (size_t) (cols >> 5) * 34u;
  const uint8_t* p0 = w + (size_t) (row0 + g) * rb;
  const uint8_t* p1 = w + (size_t) (row0 + g + 8) * rb;
  gl_f4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t k0 = (uint32_t) wave * 128u; k0 < cols; k0 += (uint32_t) S::kWaves * 128u) {
    const size_t blk_off = (size_t) (k0 >> 5) * 34u;
    const uint8_t *b0 = p0 + blk_off, *b1 = p1 + blk_off;
    const gl_f16* xb = x16 + (uint64_t) (k0 / kTile) * kFrag;
#pragma unroll
    for (int blk = 0; blk < 4; blk++) {
      const uint8_t *c0 = b0 + blk * 34, *c1 = b1 + blk * 34;
      const uint32_t sc0 = gl_f16_splat(*(const uint16_t*) c0);
      const uint32_t sc1 = gl_f16_splat(*(const uint16_t*) c1);
      const uint32_t r0_lo = (uint32_t) (*(const uint16_t*) (c0 + 2 + 2 * q)) |
                             ((uint32_t) (*(const uint16_t*) (c0 + 10 + 2 * q)) << 16);
      const uint32_t r1_lo = (uint32_t) (*(const uint16_t*) (c1 + 2 + 2 * q)) |
                             ((uint32_t) (*(const uint16_t*) (c1 + 10 + 2 * q)) << 16);
      const uint32_t r0_hi = (uint32_t) (*(const uint16_t*) (c0 + 18 + 2 * q)) |
                             ((uint32_t) (*(const uint16_t*) (c0 + 26 + 2 * q)) << 16);
      const uint32_t r1_hi = (uint32_t) (*(const uint16_t*) (c1 + 18 + 2 * q)) |
                             ((uint32_t) (*(const uint16_t*) (c1 + 26 + 2 * q)) << 16);
      gl_fa a;
      gl_q8_dequant4_u32(r0_lo, sc0, a.r[0], a.r[2]);
      gl_q8_dequant4_u32(r1_lo, sc1, a.r[1], a.r[3]);
      acc = gl_mma_n8(a, gl_load_b_n8(xb + (uint64_t) (2 * blk) * kFrag), acc);
      gl_q8_dequant4_u32(r0_hi, sc0, a.r[0], a.r[2]);
      gl_q8_dequant4_u32(r1_hi, sc1, a.r[1], a.r[3]);
      acc = gl_mma_n8(a, gl_load_b_n8(xb + (uint64_t) (2 * blk + 1) * kFrag), acc);
    }
  }
  return acc;
}

// Register-direct single-wave Q4_0 m16n8k16 accumulator for CUDA n <= 8: 4-lane quad coalesced 72-byte load (lane q
// loads block q via aligned 64-bit __ldg) + in-warp quad shuffle, zero weight LDS/ldmatrix/barriers (0-ULP bit-exact).
template <class S>
__device__ __forceinline__ gl_f4 tile_wave_q4_0_n8_cuda(const uint8_t* __restrict__ w, uint32_t row0, uint32_t cols,
                                                           const gl_f16* __restrict__ x16, int wave, int lane) {
  const int g = lane >> 2, q = lane & 3, base = lane & ~3;
  const size_t rb = (size_t) (cols >> 5) * 18u;
  const uint8_t* p0 = w + (size_t) (row0 + g) * rb;
  const uint8_t* p1 = w + (size_t) (row0 + g + 8) * rb;
  gl_f4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t k0 = (uint32_t) wave * 128u; k0 < cols; k0 += (uint32_t) S::kWaves * 128u) {
    const size_t blk_off = (size_t) ((k0 >> 5) + (uint32_t) q) * 18u;
    uint16_t d0, d1;
    uint32_t w0[4], w1[4];
    quant::ldg_q4_0_block(p0 + blk_off, d0, w0);
    quant::ldg_q4_0_block(p1 + blk_off, d1, w1);
    const gl_f16* xb = x16 + (uint64_t) (k0 / kTile) * kFrag;
#pragma unroll
    for (int blk = 0; blk < 4; blk++) {
      const int src = base + blk;
      const uint32_t sc0 = gl_f16_splat((uint16_t) __shfl_sync(0xffffffffu, (uint32_t) d0, src));
      const uint32_t sc1 = gl_f16_splat((uint16_t) __shfl_sync(0xffffffffu, (uint32_t) d1, src));
      const uint32_t a0_0 = __shfl_sync(0xffffffffu, w0[0], src);
      const uint32_t a0_1 = __shfl_sync(0xffffffffu, w0[1], src);
      const uint32_t a0_2 = __shfl_sync(0xffffffffu, w0[2], src);
      const uint32_t a0_3 = __shfl_sync(0xffffffffu, w0[3], src);
      const uint32_t a1_0 = __shfl_sync(0xffffffffu, w1[0], src);
      const uint32_t a1_1 = __shfl_sync(0xffffffffu, w1[1], src);
      const uint32_t a1_2 = __shfl_sync(0xffffffffu, w1[2], src);
      const uint32_t a1_3 = __shfl_sync(0xffffffffu, w1[3], src);
      const uint32_t lo0 = (q < 2) ? a0_0 : a0_1;
      const uint32_t hi0 = (q < 2) ? a0_2 : a0_3;
      const uint32_t lo1 = (q < 2) ? a1_0 : a1_1;
      const uint32_t hi1 = (q < 2) ? a1_2 : a1_3;
      const uint32_t b0_raw = (q & 1) ? ((lo0 >> 16) | (hi0 & 0xFFFF0000u)) : ((lo0 & 0xFFFFu) | (hi0 << 16));
      const uint32_t b1_raw = (q & 1) ? ((lo1 >> 16) | (hi1 & 0xFFFF0000u)) : ((lo1 & 0xFFFFu) | (hi1 << 16));
      gl_fa a;
      gl_q4_dequant4_u32(b0_raw & 0x0F0F0F0Fu, sc0, a.r[0], a.r[2]);
      gl_q4_dequant4_u32(b1_raw & 0x0F0F0F0Fu, sc1, a.r[1], a.r[3]);
      acc = gl_mma_n8(a, gl_load_b_n8(xb + (uint64_t) (2 * blk) * kFrag), acc);
      gl_q4_dequant4_u32((b0_raw >> 4) & 0x0F0F0F0Fu, sc0, a.r[0], a.r[2]);
      gl_q4_dequant4_u32((b1_raw >> 4) & 0x0F0F0F0Fu, sc1, a.r[1], a.r[3]);
      acc = gl_mma_n8(a, gl_load_b_n8(xb + (uint64_t) (2 * blk + 1) * kFrag), acc);
    }
  }
  return acc;
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_cuda(uint32_t b2) {
  using h2v = gl_h2;
  float f0 = __uint_as_float((b2 & 0xFFFFu) << 16);
  float f1 = __uint_as_float(b2 & 0xFFFF0000u);
  gl_keep(f0);
  gl_keep(f1);
  return gl_bit_cast<uint32_t>(h2v{(gl_f16) f0, (gl_f16) f1});
}

// Register-direct single-wave BF16/BF16R m16n8k16 accumulator for CUDA n <= 8: 64-bit coalesced loads (32 B full
// sector per 4-lane quad -> 100% DRAM sector efficiency), in-warp quad shuffle, zero LDS/ldmatrix/barriers (0-ULP).
template <quant::Type T, class S>
__device__ __forceinline__ gl_f4 tile_wave_bf16_n8_cuda(const uint8_t* __restrict__ w, uint32_t row0, uint32_t cols,
                                                           const gl_f16* __restrict__ x16, int wave, int lane) {
  constexpr int SL = S::kSlab, G = SL / kTile;
  static_assert((T == quant::kBF16 || T == quant::kBF16R) && (G == 4 || G == 8), "BF16/BF16R 64/128 slab");
  const int gr = lane >> 2, q = lane & 3, base = lane & ~3;
  const int src_lo = base + (q >> 1), src_hi = src_lo + 2;
  const uint32_t r0 = row0 + (uint32_t) gr, r1 = r0 + 8u;
  const uint32_t cpr = cols >> 3;
  const uint8_t* p0 = w + (size_t) r0 * cols * 2u;
  const uint8_t* p1 = w + (size_t) r1 * cols * 2u;
  const uint32_t rot0 = (T == quant::kBF16R) ? ((r0 & 15u) << 4) : 0u;
  const uint32_t rot1 = (T == quant::kBF16R) ? ((r1 & 15u) << 4) : 0u;
  gl_f4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t k0 = (uint32_t) wave * (uint32_t) SL; k0 < cols; k0 += (uint32_t) S::kWaves * (uint32_t) SL) {
    const uint8_t *b0, *b1;
    if constexpr (T == quant::kBF16R) {
      const uint32_t c = k0 >> 3;
      b0 = p0 + (size_t) ((c + rot0) & (cpr - 1u)) * 16u + (size_t) q * 8u;
      b1 = p1 + (size_t) ((c + rot1) & (cpr - 1u)) * 16u + (size_t) q * 8u;
    } else {
      b0 = p0 + (size_t) k0 * 2u + (size_t) q * 8u;
      b1 = p1 + (size_t) k0 * 2u + (size_t) q * 8u;
    }
    const gl_f16* xb = x16 + (uint64_t) (k0 / kTile) * kFrag;
#pragma unroll
    for (int g0 = 0; g0 < G; g0 += 4) {
      uint2 v0[4], v1[4];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const size_t off = (size_t) (g0 + u) * 32u;
        v0[u] = *(const uint2*) (b0 + off);
        v1[u] = *(const uint2*) (b1 + off);
      }
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const uint32_t f0x = bf16x2_to_f16x2_cuda(v0[u].x);
        const uint32_t f0y = bf16x2_to_f16x2_cuda(v0[u].y);
        const uint32_t f1x = bf16x2_to_f16x2_cuda(v1[u].x);
        const uint32_t f1y = bf16x2_to_f16x2_cuda(v1[u].y);
        const uint32_t a0l0 = __shfl_sync(0xffffffffu, f0x, src_lo);
        const uint32_t a0l1 = __shfl_sync(0xffffffffu, f0y, src_lo);
        const uint32_t a0h0 = __shfl_sync(0xffffffffu, f0x, src_hi);
        const uint32_t a0h1 = __shfl_sync(0xffffffffu, f0y, src_hi);
        const uint32_t a1l0 = __shfl_sync(0xffffffffu, f1x, src_lo);
        const uint32_t a1l1 = __shfl_sync(0xffffffffu, f1y, src_lo);
        const uint32_t a1h0 = __shfl_sync(0xffffffffu, f1x, src_hi);
        const uint32_t a1h1 = __shfl_sync(0xffffffffu, f1y, src_hi);
        gl_fa a;
        a.r[0] = (q & 1) ? a0l1 : a0l0;
        a.r[1] = (q & 1) ? a1l1 : a1l0;
        a.r[2] = (q & 1) ? a0h1 : a0h0;
        a.r[3] = (q & 1) ? a1h1 : a1h0;
        acc = gl_mma_n8(a, gl_load_b_n8(xb + (uint64_t) (g0 + u) * kFrag), acc);
      }
    }
  }
  return acc;
}

// Register-direct single-slab Q8_0 m16n8k16 helper (128 cols = 4 blocks) shared by dense and grouped n<=8 kernels.
__device__ __forceinline__ gl_f4 tile_slab_q8_n8_cuda(const uint8_t* __restrict__ b0, const uint8_t* __restrict__ b1,
                                                         int q, const gl_fb4 (&bx)[8], gl_f4 acc) {
#pragma unroll
  for (int blk = 0; blk < 4; blk++) {
    const uint8_t *c0 = b0 + blk * 34, *c1 = b1 + blk * 34;
    const uint32_t sc0 = gl_f16_splat(*(const uint16_t*) c0);
    const uint32_t sc1 = gl_f16_splat(*(const uint16_t*) c1);
    const uint32_t r0_lo = (uint32_t) (*(const uint16_t*) (c0 + 2 + 2 * q)) |
                           ((uint32_t) (*(const uint16_t*) (c0 + 10 + 2 * q)) << 16);
    const uint32_t r1_lo = (uint32_t) (*(const uint16_t*) (c1 + 2 + 2 * q)) |
                           ((uint32_t) (*(const uint16_t*) (c1 + 10 + 2 * q)) << 16);
    const uint32_t r0_hi = (uint32_t) (*(const uint16_t*) (c0 + 18 + 2 * q)) |
                           ((uint32_t) (*(const uint16_t*) (c0 + 26 + 2 * q)) << 16);
    const uint32_t r1_hi = (uint32_t) (*(const uint16_t*) (c1 + 18 + 2 * q)) |
                           ((uint32_t) (*(const uint16_t*) (c1 + 26 + 2 * q)) << 16);
    gl_fa a;
    gl_q8_dequant4_u32(r0_lo, sc0, a.r[0], a.r[2]);
    gl_q8_dequant4_u32(r1_lo, sc1, a.r[1], a.r[3]);
    acc = gl_mma_n8(a, bx[2 * blk], acc);
    gl_q8_dequant4_u32(r0_hi, sc0, a.r[0], a.r[2]);
    gl_q8_dequant4_u32(r1_hi, sc1, a.r[1], a.r[3]);
    acc = gl_mma_n8(a, bx[2 * blk + 1], acc);
  }
  return acc;
}

__device__ __forceinline__ void fp8_128_u32_f32_cuda(uint32_t du, uint32_t w, uint32_t& fx, uint32_t& fy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const float d = __uint_as_float(du);
  uint32_t h0, h1;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((uint16_t) w));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((uint16_t) (w >> 16)));
  float a0 = d * __half2float(__ushort_as_half((unsigned short) (h0 & 0xFFFFu)));
  float a1 = d * __half2float(__ushort_as_half((unsigned short) (h0 >> 16)));
  float b0 = d * __half2float(__ushort_as_half((unsigned short) (h1 & 0xFFFFu)));
  float b1 = d * __half2float(__ushort_as_half((unsigned short) (h1 >> 16)));
  gl_keep(a0);
  gl_keep(a1);
  gl_keep(b0);
  gl_keep(b1);
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(fx) : "f"(a1), "f"(a0));
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(fy) : "f"(b1), "f"(b0));
#else
  using h2v = gl_h2;
  const float d = __uint_as_float(du);
  float a0 = d * rnd::e4m3_value((uint8_t) w);
  float a1 = d * rnd::e4m3_value((uint8_t) (w >> 8));
  float b0 = d * rnd::e4m3_value((uint8_t) (w >> 16));
  float b1 = d * rnd::e4m3_value((uint8_t) (w >> 24));
  gl_keep(a0);
  gl_keep(a1);
  gl_keep(b0);
  gl_keep(b1);
  fx = gl_bit_cast<uint32_t>(h2v{(gl_f16) a0, (gl_f16) a1});
  fy = gl_bit_cast<uint32_t>(h2v{(gl_f16) b0, (gl_f16) b1});
#endif
}

// Register-direct single-slab FP8_128 m16n8k16 helper (128 cols = 1 block): zero LDS, zero ldmatrix, zero wave
// barriers, coalesced 32-bit loads + in-warp quad shuffle + sm_89+ hardware F2FP/HMUL2 (0-ULP bit-exact).
__device__ __forceinline__ gl_f4 tile_slab_fp8_128_n8_cuda(const uint8_t* __restrict__ b0,
                                                              const uint8_t* __restrict__ b1, int lane,
                                                              const gl_fb4 (&bx)[8], gl_f4 acc) {
  const int q = lane & 3, base = lane & ~3;
  const int src_lo = base + (q >> 1), src_hi = src_lo + 2;
  const uint32_t du0 = *(const uint32_t*) b0, du1 = *(const uint32_t*) b1;
  const uint32_t* qp0 = (const uint32_t*) (b0 + 4);
  const uint32_t* qp1 = (const uint32_t*) (b1 + 4);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const bool ok0 = quant::fp8_128_fast_ok(du0), ok1 = quant::fp8_128_fast_ok(du1);
  const uint32_t d20 = gl_f16_splat(gl_bit_cast<uint16_t>((gl_f16) __uint_as_float(du0)));
  const uint32_t d21 = gl_f16_splat(gl_bit_cast<uint16_t>((gl_f16) __uint_as_float(du1)));
#endif
#pragma unroll
  for (int g0 = 0; g0 < 8; g0 += 4) {
    uint32_t w0[4], w1[4];
#pragma unroll
    for (int u = 0; u < 4; u++) {
      w0[u] = qp0[4 * (g0 + u) + q];
      w1[u] = qp1[4 * (g0 + u) + q];
    }
#pragma unroll
    for (int u = 0; u < 4; u++) {
      uint32_t f0x, f0y, f1x, f1y;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
      if (__builtin_expect(ok0 && ok1, 1)) {
        uint32_t h0_lo, h0_hi, h1_lo, h1_hi;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0_lo) : "h"((uint16_t) w0[u]));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0_hi) : "h"((uint16_t) (w0[u] >> 16)));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1_lo) : "h"((uint16_t) w1[u]));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1_hi) : "h"((uint16_t) (w1[u] >> 16)));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(f0x) : "r"(h0_lo), "r"(d20));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(f0y) : "r"(h0_hi), "r"(d20));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(f1x) : "r"(h1_lo), "r"(d21));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(f1y) : "r"(h1_hi), "r"(d21));
      } else {
        if (ok0) {
          uint32_t h0_lo, h0_hi;
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0_lo) : "h"((uint16_t) w0[u]));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0_hi) : "h"((uint16_t) (w0[u] >> 16)));
          asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(f0x) : "r"(h0_lo), "r"(d20));
          asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(f0y) : "r"(h0_hi), "r"(d20));
        } else {
          fp8_128_u32_f32_cuda(du0, w0[u], f0x, f0y);
        }
        if (ok1) {
          uint32_t h1_lo, h1_hi;
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1_lo) : "h"((uint16_t) w1[u]));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1_hi) : "h"((uint16_t) (w1[u] >> 16)));
          asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(f1x) : "r"(h1_lo), "r"(d21));
          asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(f1y) : "r"(h1_hi), "r"(d21));
        } else {
          fp8_128_u32_f32_cuda(du1, w1[u], f1x, f1y);
        }
      }
#else
      fp8_128_u32_f32_cuda(du0, w0[u], f0x, f0y);
      fp8_128_u32_f32_cuda(du1, w1[u], f1x, f1y);
#endif
      const uint32_t a0l0 = __shfl_sync(0xffffffffu, f0x, src_lo);
      const uint32_t a0l1 = __shfl_sync(0xffffffffu, f0y, src_lo);
      const uint32_t a0h0 = __shfl_sync(0xffffffffu, f0x, src_hi);
      const uint32_t a0h1 = __shfl_sync(0xffffffffu, f0y, src_hi);
      const uint32_t a1l0 = __shfl_sync(0xffffffffu, f1x, src_lo);
      const uint32_t a1l1 = __shfl_sync(0xffffffffu, f1y, src_lo);
      const uint32_t a1h0 = __shfl_sync(0xffffffffu, f1x, src_hi);
      const uint32_t a1h1 = __shfl_sync(0xffffffffu, f1y, src_hi);
      gl_fa a;
      a.r[0] = (q & 1) ? a0l1 : a0l0;
      a.r[1] = (q & 1) ? a1l1 : a1l0;
      a.r[2] = (q & 1) ? a0h1 : a0h0;
      a.r[3] = (q & 1) ? a1h1 : a1h0;
      acc = gl_mma_n8(a, bx[g0 + u], acc);
    }
  }
  return acc;
}

template <class S>
__device__ __forceinline__ gl_f4 tile_wave_fp8_128_n8_cuda(const uint8_t* __restrict__ w, uint32_t row0,
                                                              uint32_t cols, const gl_f16* __restrict__ x16, int wave,
                                                              int lane) {
  const int gr = lane >> 2;
  const size_t rb = (size_t) (cols >> 7) * 132u;
  const uint8_t* p0 = w + (size_t) (row0 + (uint32_t) gr) * rb;
  const uint8_t* p1 = w + (size_t) (row0 + (uint32_t) gr + 8u) * rb;
  gl_f4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t k0 = (uint32_t) wave * 128u; k0 < cols; k0 += (uint32_t) S::kWaves * 128u) {
    const gl_f16* xb = x16 + (uint64_t) (k0 / kTile) * kFrag;
    gl_fb4 bx[8];
#pragma unroll
    for (int g = 0; g < 8; g++) bx[g] = gl_load_b_n8(xb + (uint64_t) g * kFrag);
    const size_t boff = (size_t) (k0 >> 7) * 132u;
    acc = tile_slab_fp8_128_n8_cuda(p0 + boff, p1 + boff, lane, bx, acc);
  }
  return acc;
}

// Single-wave slab accumulator for CUDA n <= 8 (half-MMA: 4 floats/lane instead of 8 -> 2x fewer MMAs & B loads, 0-ULP).
template <quant::Type T, class S>
__device__ __forceinline__ gl_f4 tile_wave_acc_n8_cuda(const uint8_t* __restrict__ w, uint32_t row0, uint32_t cols,
                                                          const gl_f16* __restrict__ x16, int wave, int lane,
                                                          gl_f16* __restrict__ slds) {
  if constexpr (T == quant::kQ8_0 && S::kSlab == 128)
    return tile_wave_q8_n8_cuda<S>(w, row0, cols, x16, wave, lane);
  if constexpr (T == quant::kQ4_0 && S::kSlab == 128)
    return tile_wave_q4_0_n8_cuda<S>(w, row0, cols, x16, wave, lane);
  if constexpr (T == quant::kFP8_128 && S::kSlab == 128)
    return tile_wave_fp8_128_n8_cuda<S>(w, row0, cols, x16, wave, lane);
  if constexpr ((T == quant::kBF16 || T == quant::kBF16R) && (S::kSlab == 64 || S::kSlab == 128))
    return tile_wave_bf16_n8_cuda<T, S>(w, row0, cols, x16, wave, lane);
  constexpr int SL = S::kSlab, G = SL / kTile;
  gl_f4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
  if constexpr (SL == 128 && T != quant::kFP8_128) {
    constexpr int kSub = 64, kSubRowLds = kSub + kPad, kSubCpr = kSub / quant::kChunk;
    for (uint32_t k0 = (uint32_t) wave * SL; k0 < cols; k0 += S::kWaves * SL) {
#pragma unroll 1
      for (int sub = 0; sub < SL; sub += kSub) {
        const uint32_t ks = k0 + (uint32_t) sub;
        if constexpr (kRuns<T>) {
          const int r = lane >> 1, c = (lane & 1) * 4;
          int kk;
          h8 hv[4];
          quant::decode_hn<T, 4>(quant::at<T>(w, row0 + r, cols, ks / quant::kChunk + c, &kk), kk, hv);
#pragma unroll
          for (int u = 0; u < 4; u++) *(h8*) (slds + r * kSubRowLds + (c + u) * quant::kChunk) = hv[u];
        } else {
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const int d = lane + kWave * i, r = d / kSubCpr, c = d % kSubCpr;
            int kk;
            const h8 hv = quant::decode_h<T>(quant::at<T>(w, row0 + r, cols, ks / quant::kChunk + c, &kk), kk);
            *(h8*) (slds + r * kSubRowLds + c * quant::kChunk) = hv;
          }
        }
        gl_wave_barrier();
#pragma unroll
        for (int g = 0; g < 4; g++) {
          const gl_fa ag = gl_load_a_lds(slds + g * kTile, kSubRowLds);
          const gl_fb4 bg = gl_load_b_n8(x16 + (uint64_t) (ks / kTile + g) * kFrag);
          acc = gl_mma_n8(ag, bg, acc);
        }
        gl_wave_barrier();
      }
    }
  } else {
    constexpr int CPR = SL / quant::kChunk, NR = run_chunks<T, CPR, S::kLane>();
    for (uint32_t k0 = (uint32_t) wave * SL; k0 < cols; k0 += S::kWaves * SL) {
      if constexpr (T == quant::kFP8_128 && SL == 128) {
        quant::fp8_128_slab_to_lds(w, row0, cols, k0, lane, slds, S::kRowLds);
      } else if constexpr (NR > 1) {
        constexpr int RU = S::kUnroll > NR ? S::kUnroll / NR : 1;
#pragma unroll 1
        for (int i0 = 0; i0 < S::kLane / NR; i0 += RU) {
#pragma unroll
          for (int i = i0; i < i0 + RU; i++) {
            const int d = lane + kWave * i, r = d / (CPR / NR), c = (d % (CPR / NR)) * NR;
            int kk;
            h8 hv[NR];
            quant::decode_hn<T, NR>(quant::at<T>(w, row0 + r, cols, k0 / quant::kChunk + c, &kk), kk, hv);
            for (int u = 0; u < NR; u++) *(h8*) (slds + r * S::kRowLds + (c + u) * quant::kChunk) = hv[u];
          }
        }
      } else {
#pragma unroll 1
        for (int i0 = 0; i0 < S::kLane; i0 += S::kUnroll) {
#pragma unroll
          for (int i = i0; i < i0 + S::kUnroll; i++) {
            const int d = lane + kWave * i, r = d / CPR, c = d % CPR;
            int kk;
            const h8 hv = quant::decode_h<T>(quant::at<T>(w, row0 + r, cols, k0 / quant::kChunk + c, &kk), kk);
            *(h8*) (slds + r * S::kRowLds + c * quant::kChunk) = hv;
          }
        }
      }
      gl_wave_barrier();
#pragma unroll
      for (int g = 0; g < G; g++) {
        const gl_fa ag = gl_load_a_lds(slds + g * kTile, S::kRowLds);
        const gl_fb4 bg = gl_load_b_n8(x16 + (uint64_t) (k0 / kTile + g) * kFrag);
        acc = gl_mma_n8(ag, bg, acc);
      }
      gl_wave_barrier();
    }
  }
  return acc;
}

template <quant::Type T, class S, bool E>
__device__ __forceinline__ void tile_split_run_n8(const uint8_t* __restrict__ w, uint32_t row0, uint32_t cols,
                                                  const gl_f16* __restrict__ x16, uint32_t n, float* __restrict__ y,
                                                  uint32_t ys, Silu ep, float* __restrict__ part,
                                                  uint32_t* __restrict__ done, uint32_t slot_ti) {
  constexpr bool kNoLds = ((T == quant::kQ8_0 || T == quant::kFP8_128) && S::kSlab == 128) ||
                          ((T == quant::kBF16 || T == quant::kBF16R) && (S::kSlab == 64 || S::kSlab == 128));
  const int lane = threadIdx.x, wave = (int) blockIdx.y;
  gl_f4 acc;
  if constexpr (kNoLds) {
    acc = tile_wave_acc_n8_cuda<T, S>(w, row0, cols, x16, wave, lane, nullptr);
  } else {
    constexpr int kSub = tile_sub_slab<T, S, 1>();
    alignas(32) __shared__ gl_f16 slds[kTile * (kSub + kPad)];
    acc = tile_wave_acc_n8_cuda<T, S>(w, row0, cols, x16, wave, lane, slds);
  }
  float* dst = part + ((size_t) slot_ti * S::kWaves + (size_t) wave) * (4u * kWave);
#pragma unroll
  for (int j = 0; j < 4; j++) mm_stcg(dst + j * kWave + lane, acc[j]);
  __threadfence();
  uint32_t prev = 0;
  if (lane == 0) prev = atomicAdd(&done[slot_ti], 1u);
  prev = (uint32_t) __shfl_sync(0xffffffffu, (int) prev, 0);
  if (prev != (uint32_t) (S::kWaves - 1)) return;
  __threadfence();
  const float* base = part + (size_t) slot_ti * S::kWaves * (4u * kWave);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint32_t t = gl_acc_col(j);
    if (t < n || (E && ep.plain)) {
      float s = mm_ldcg(base + j * kWave + lane);
#pragma unroll
      for (int v = 1; v < S::kWaves; v++) s += mm_ldcg(base + (v * 4 + j) * kWave + lane);
      if constexpr (E) {
        if (t < n) {
          if (!ep.plain) {
            const float u = s * ep.scale;
            s = silu(u);
          }
          x16_put(ep.x16, t, row0 + gl_acc_row(j), ep.cols, s, ep.overflow);
        } else if (ep.plain) {
          ep.x16[x16_at(t, row0 + gl_acc_row(j), ep.cols)] = (gl_f16) 0.0f;
        }
      }
      if (y && t < n) y[(uint64_t) t * ys + row0 + gl_acc_row(j)] = s;
    }
  }
  if constexpr (E) {
    if (ep.plain) {
      // Zero padded token columns 8..15 matching tile<..., true> plain epilogue
#pragma unroll
      for (int j = 4; j < 8; j++)
        ep.x16[x16_at(gl_acc_col(j), row0 + gl_acc_row(j), ep.cols)] = (gl_f16) 0.0f;
    }
  }
  __syncwarp();
  if (lane == 0) atomicExch(&done[slot_ti], 0u);
}

// Split-wave small-row matmul on CUDA n <= 8: launches (row_tiles, S::kWaves, n_mats) 1-wave CTAs with register-direct
// Q8_0 (0 LDS) + half-MMA + L2 last-CTA reduction (0-ULP bit-identical to kernel / kernel_silu).
template <quant::Type T, class S>
__global__ __launch_bounds__(kWave) void kernel_split(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                                                      uint32_t rows0, uint32_t rows1, uint32_t cols,
                                                      const gl_f16* __restrict__ x16, uint32_t n,
                                                      float* __restrict__ y0, float* __restrict__ y1, uint32_t ys0,
                                                      uint32_t ys1, float* __restrict__ part,
                                                      uint32_t* __restrict__ done) {
  const uint32_t row0 = blockIdx.x * kTile;
  const bool second = blockIdx.z != 0;
  if (row0 >= (second ? rows1 : rows0)) return;
  const uint32_t slot_ti = blockIdx.z * gridDim.x + blockIdx.x;
  tile_split_run_n8<T, S, false>(second ? w1 : w0, row0, cols, x16, n, second ? y1 : y0, second ? ys1 : ys0, Silu{},
                                 part, done, slot_ti);
}

template <quant::Type T, class S>
__global__ __launch_bounds__(kWave) void kernel_silu_split(const uint8_t* __restrict__ w, uint32_t rows, uint32_t cols,
                                                           const gl_f16* __restrict__ x16, uint32_t n,
                                                           float* __restrict__ y, uint32_t ys, Silu ep,
                                                           float* __restrict__ part, uint32_t* __restrict__ done) {
  const uint32_t row0 = blockIdx.x * kTile;
  if (row0 >= rows) return;
  tile_split_run_n8<T, S, true>(w, row0, cols, x16, n, y, ys, ep, part, done, blockIdx.x);
}

// Register-direct multi-wave n <= 8 kernel for Q8_0 / BF16 / BF16R: zero weight LDS, zero ldmatrix, half the MMAs,
// 4 KB reduction SMEM (vs 19.5 KB in tile<..., 1>), 0-ULP bit-identical to kernel<T, S, 1>.
template <quant::Type T, class S>
__global__ __launch_bounds__(kWave* S::kWaves) void kernel_n8(const uint8_t* __restrict__ w0,
                                                              const uint8_t* __restrict__ w1, uint32_t rows0,
                                                              uint32_t rows1, uint32_t cols,
                                                              const gl_f16* __restrict__ x16, uint32_t n,
                                                              float* __restrict__ y0, float* __restrict__ y1,
                                                              uint32_t ys0, uint32_t ys1) {
  __shared__ float part[S::kWaves * 4 * kWave];
  const uint32_t row0 = blockIdx.x * kTile;
  const bool second = blockIdx.y != 0;
  if (row0 >= (second ? rows1 : rows0)) return;
  const int wave = threadIdx.x / kWave, lane = threadIdx.x & 31;
  const gl_f4 acc = tile_wave_acc_n8_cuda<T, S>(second ? w1 : w0, row0, cols, x16, wave, lane, nullptr);
#pragma unroll
  for (int j = 0; j < 4; j++) part[(wave * 4 + j) * kWave + lane] = acc[j];
  __syncthreads();
  float* y = second ? y1 : y0;
  const uint32_t ys = second ? ys1 : ys0;
  for (int j = wave; j < 4; j += S::kWaves) {
    const uint32_t t = gl_acc_col(j);
    if (t < n) {
      float s = part[j * kWave + lane];
#pragma unroll
      for (int v = 1; v < S::kWaves; v++) s += part[(v * 4 + j) * kWave + lane];
      y[(uint64_t) t * ys + row0 + gl_acc_row(j)] = s;
    }
  }
}

// Register-direct multi-wave n <= 8 batch kernel for Q8_0 / Q4_0 / FP8_128 / BF16 / BF16R (0-ULP with batch_kernel).
template <quant::Type T, class S>
__global__ __launch_bounds__(kWave* S::kWaves) void batch_n8_kernel(Parts p, uint32_t count, uint32_t cols, uint32_t n) {
  __shared__ float part[S::kWaves * 4 * kWave];
  const uint32_t ti = blockIdx.x;
  uint32_t b = 0;
  while (b + 1 < count && ti >= p.tile_end[b]) b++;
  const uint32_t row0 = (ti - (b ? p.tile_end[b - 1] : 0)) * kTile;
  const int wave = threadIdx.x / kWave, lane = threadIdx.x & 31;
  const gl_f4 acc = tile_wave_acc_n8_cuda<T, S>(p.w[b], row0, cols, p.x16[b], wave, lane, nullptr);
#pragma unroll
  for (int j = 0; j < 4; j++) part[(wave * 4 + j) * kWave + lane] = acc[j];
  __syncthreads();
  float* y = p.y[b];
  const uint32_t ys = p.ys[b];
  for (int j = wave; j < 4; j += S::kWaves) {
    const uint32_t t = gl_acc_col(j);
    if (t < n) {
      float s = part[j * kWave + lane];
#pragma unroll
      for (int v = 1; v < S::kWaves; v++) s += part[(v * 4 + j) * kWave + lane];
      y[(uint64_t) t * ys + row0 + gl_acc_row(j)] = s;
    }
  }
}
#endif

// the hyper-connection mixer's up with q4x_hc_gated_mean's mean as its epilogue: up's rows hc streams of dim, a
// block one 16-row tile of each stream in turn (tile's own sums, the same bits as mm_run's), each wave keeping its rows'
// sum += xn sigmoid(up) in stream order - the gated mean's expression and order - then out = sum / hc and its f16 for
// the next matmul; up's own F32 (hc dim a token) never written nor read back
struct GatedMean {
  const float* xn;  // [token][hc][dim]
  float* out;       // [token][dim]
  gl_f16* x16;    // out's f16 (dim wide, its tokens from row0), or nullptr
  int32_t* overflow;
  uint32_t row0, hc, dim;
};
template <quant::Type T, class S, int CT>
__global__ __launch_bounds__(kWave* S::kWaves) void kernel_gated_mean(const uint8_t* __restrict__ w, uint32_t cols,
                                                                      const gl_f16* __restrict__ x16, uint32_t n,
                                                                      GatedMean gm) {
  alignas(32) __shared__ gl_f16 lds[tile_lds_halves<T, S, CT>()];
  const uint32_t d0 = blockIdx.x * kTile, c0 = blockIdx.z * kTile * CT;
  const int wave = threadIdx.x / kWave, lane = threadIdx.x & (kWave - 1);

  constexpr int kPer = (8 + S::kWaves - 1) / S::kWaves;
  constexpr bool kSmemSum = gl_cuda && (CT * kPer >= 16);
  __shared__ float sum_s[kSmemSum ? S::kWaves : 1][kSmemSum ? CT : 1][kSmemSum ? kPer : 1][kSmemSum ? kWave : 1];
  __shared__ float g_s[kSmemSum ? S::kWaves : 1][kSmemSum ? CT : 1][kSmemSum ? kPer : 1][kSmemSum ? kWave : 1];
  float sum_r[kSmemSum ? 1 : CT][kSmemSum ? 1 : kPer] = {};
  if constexpr (kSmemSum) {
#pragma unroll
    for (int ct = 0; ct < CT; ct++)
#pragma unroll
      for (int u = 0; u < kPer; u++) sum_s[wave][ct][u][lane] = 0.0f;
  }
  for (uint32_t s = 0; s < gm.hc; s++) {
    tile<T, S, CT, false>(w, s * gm.dim + d0, cols, x16, cols, c0, n, nullptr, 0, lds, {},
                          [&](int ct, int u, int j, uint32_t t, float g) {
                            if constexpr (kSmemSum) {
                              g_s[wave][ct][u][lane] = g;
                            } else if (t < n) {
                              const float v = gm.xn[((uint64_t) t * gm.hc + s) * gm.dim + d0 + gl_acc_row(j)] * sigmoid(g);
                              sum_r[ct][u] += v;
                            }
                          });
    if constexpr (kSmemSum) {
#if defined(__CUDACC__)
#pragma unroll 1
#endif
      for (int ct = 0; ct < CT; ct++) {
#if defined(__CUDACC__)
#pragma unroll 1
#endif
        for (int u = 0; u < kPer; u++) {
          const int j = wave + u * S::kWaves;
          if (j >= 8) break;
          const uint32_t t = c0 + (uint32_t) ct * kTile + (uint32_t) gl_acc_col(j);
          if (t < n) {
            const float g = g_s[wave][ct][u][lane];
            sum_s[wave][ct][u][lane] +=
                gm.xn[((uint64_t) t * gm.hc + s) * gm.dim + d0 + (uint32_t) gl_acc_row(j)] * sigmoid(g);
          }
        }
      }
    }
    __syncthreads();  // wave 0 done with the sums' LDS before the next stream's slabs
  }
  if constexpr (kSmemSum) {
#if defined(__CUDACC__)
#pragma unroll 1
#endif
    for (int ct = 0; ct < CT; ct++)
#if defined(__CUDACC__)
#pragma unroll 1
#endif
      for (int u = 0; u < kPer; u++) {  // the rows this wave took (tile's kSpread)
        const int j = wave + u * S::kWaves;
        if (j >= 8) break;
        const uint32_t t = c0 + ct * kTile + gl_acc_col(j), d = d0 + gl_acc_row(j);
        if (t >= n) continue;
        const float sv = sum_s[wave][ct][u][lane];
        const float v = sv / (float) gm.hc;
        gm.out[(uint64_t) t * gm.dim + d] = v;
        if (gm.x16) x16_put(gm.x16, gm.row0 + t, d, gm.dim, v, gm.overflow);
      }
  } else {
#pragma unroll
    for (int ct = 0; ct < CT; ct++)
#pragma unroll
      for (int u = 0; u < kPer; u++) {  // the rows this wave took (tile's kSpread)
        const int j = wave + u * S::kWaves;
        if (j >= 8) break;
        const uint32_t t = c0 + ct * kTile + gl_acc_col(j), d = d0 + gl_acc_row(j);
        if (t >= n) continue;
        const float sv = sum_r[ct][u];
        const float v = sv / (float) gm.hc;
        gm.out[(uint64_t) t * gm.dim + d] = v;
        if (gm.x16) x16_put(gm.x16, gm.row0 + t, d, gm.dim, v, gm.overflow);
      }
  }
}

#if defined(__CUDACC__)
// Register-direct multi-wave n <= 8 gated-mean kernel for Q8_0 / BF16 / BF16R: zero weight LDS, half the MMAs,
// 2-4 KB reduction SMEM, wave-spread sigmoid accumulation in exact stream order -> 0-ULP bit-exact.
template <quant::Type T, class S>
__global__ __launch_bounds__(kWave* S::kWaves) void kernel_gated_mean_n8(const uint8_t* __restrict__ w, uint32_t cols,
                                                                         const gl_f16* __restrict__ x16, uint32_t n,
                                                                         GatedMean gm) {
  __shared__ float part[S::kWaves * 4 * kWave];
  const uint32_t d0 = blockIdx.x * kTile;
  const int wave = threadIdx.x / kWave, lane = threadIdx.x & 31;
  if constexpr (S::kWaves >= 4) {
    const uint32_t t = wave < 4 ? (uint32_t) gl_acc_col(wave) : n;
    const uint32_t d = wave < 4 ? d0 + (uint32_t) gl_acc_row(wave) : 0u;
    float sum = 0.0f;
    for (uint32_t s = 0; s < gm.hc; s++) {
      const gl_f4 acc = tile_wave_acc_n8_cuda<T, S>(w, s * gm.dim + d0, cols, x16, wave, lane, nullptr);
#pragma unroll
      for (int j = 0; j < 4; j++) part[(wave * 4 + j) * kWave + lane] = acc[j];
      __syncthreads();
      if (wave < 4 && t < n) {
        float g = part[wave * kWave + lane];
#pragma unroll
        for (int v = 1; v < S::kWaves; v++) g += part[(v * 4 + wave) * kWave + lane];
        sum += gm.xn[((uint64_t) t * gm.hc + s) * gm.dim + d] * sigmoid(g);
      }
      __syncthreads();
    }
    if (wave < 4 && t < n) {
      const float v = sum / (float) gm.hc;
      gm.out[(uint64_t) t * gm.dim + d] = v;
      if (gm.x16) x16_put(gm.x16, gm.row0 + t, d, gm.dim, v, gm.overflow);
    }
  } else {
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (uint32_t s = 0; s < gm.hc; s++) {
      const gl_f4 acc = tile_wave_acc_n8_cuda<T, S>(w, s * gm.dim + d0, cols, x16, wave, lane, nullptr);
#pragma unroll
      for (int j = 0; j < 4; j++) part[(wave * 4 + j) * kWave + lane] = acc[j];
      __syncthreads();
      if (wave == 0) {
        auto acc_j = [&](int j, float& sj) __attribute__((always_inline)) {
          const uint32_t t = gl_acc_col(j);
          if (t < n) {
            float g = part[j * kWave + lane];
#pragma unroll
            for (int v = 1; v < S::kWaves; v++) g += part[(v * 4 + j) * kWave + lane];
            sj += gm.xn[((uint64_t) t * gm.hc + s) * gm.dim + d0 + gl_acc_row(j)] * sigmoid(g);
          }
        };
        acc_j(0, sum0);
        acc_j(1, sum1);
        acc_j(2, sum2);
        acc_j(3, sum3);
      }
      __syncthreads();
    }
    if (wave == 0) {
      auto put_j = [&](int j, float sj) __attribute__((always_inline)) {
        const uint32_t t = gl_acc_col(j), d = d0 + gl_acc_row(j);
        if (t >= n) return;
        const float v = sj / (float) gm.hc;
        gm.out[(uint64_t) t * gm.dim + d] = v;
        if (gm.x16) x16_put(gm.x16, gm.row0 + t, d, gm.dim, v, gm.overflow);
      };
      put_j(0, sum0);
      put_j(1, sum1);
      put_j(2, sum2);
      put_j(3, sum3);
    }
  }
}
#endif

// prompt-sized GEMM for the hyper-connection mixer's up + gated mean: gemm_body's exact partition schedule per
// stream, accumulating sum += xn * sigmoid(up) in stream order without materializing up's F32 output (0-ULP identical
// to mm_run + q4x_hc_gated_mean). Hoisting all 8 gm.xn loads ahead of the sigmoid loop overlaps DRAM fetches with ALU.
template <quant::Type T, class S, int RM, int RN, int WR, int WC>
__global__ __launch_bounds__(256) void gemm_gated_mean_kernel(const uint8_t* __restrict__ w, uint32_t cols,
                                                              const gl_f16* __restrict__ x16, uint32_t n,
                                                              GatedMean gm) {
  static_assert(WR * WC * kWave == 256, "8 waves");
  constexpr int SL = S::kSlab, W = S::kWaves, BM = kTile * RM * WR, BN = kTile * RN * WC, RL = SL + kPad;
  constexpr int kEpiStride = kTile + 1;
  alignas(32) __shared__ union {
    gl_f16 lds2[2][gemm_stage_slabs<T, S>() * BM * RL];
    float epi[8][kTile][kEpiStride];
  } smem;
  const uint32_t d0 = blockIdx.x * BM, c0 = blockIdx.z * BN;
  if (d0 >= gm.dim) return;
  const int wave = threadIdx.x / kWave, wr = wave / WC, wc = wave % WC;
  const gl_f16* xb[RN];
  bool live[RN];
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t0 = c0 + (wc * RN + j) * kTile;
    live[j] = t0 < n, xb[j] = x16 + x16_at(t0 < n ? t0 : c0, 0, cols);
  }
  const uint32_t slabs = cols / SL;
  // Hold sum_t directly in coalesced (token, dim) layout: each lane owns dim = d_base + (lane & 15) across 8 tokens
  // (tk = 2*k + (lane >> 4)). Transposing each stream's run[i][j] through smem.epi turns 32 KB-strided gm.xn loads and
  // 8 KB-strided gm.out / gm.x16 stores into 100%-coalesced 64-byte full-line transactions at strict 0-ULP.
  float (*epi)[kEpiStride] = smem.epi[wave];
  const int lane = threadIdx.x & 31, half_w = lane >> 4, dr = lane & 15;
  float sum_t[RM][RN][8];
#pragma unroll
  for (int i = 0; i < RM; i++)
#pragma unroll
    for (int j = 0; j < RN; j++)
#pragma unroll
      for (int k = 0; k < 8; k++) sum_t[i][j][k] = 0.0f;
  for (uint32_t s = 0; s < gm.hc; s++) {
    f8 run[RM][RN];
    gemm_body<T, S, RM, RN, WR, WC, true, !gl_cuda>(w, s * gm.dim + d0, (s + 1) * gm.dim, cols, xb, live, wr, smem.lds2, run);
    __syncthreads();  // all waves done reading smem.lds2 in gemm_body
#pragma unroll
    for (int j = 0; j < RN; j++) {
      const uint32_t t_tile = c0 + (wc * RN + j) * kTile;
      if (t_tile >= n) continue;
#pragma unroll
      for (int i = 0; i < RM; i++) {
        const uint32_t d_base = d0 + (wr * RM + i) * kTile;
        if (d_base >= gm.dim) continue;
#pragma unroll
        for (int e = 0; e < 8; e++)
          epi[gl_acc_col(e)][gl_acc_row(e)] = slabs < (uint32_t) W ? run[i][j][e] + 0.0f : run[i][j][e];
        gl_wave_barrier();
        const uint32_t d = d_base + (uint32_t) dr;
        if (d < gm.dim) {
#pragma unroll
          for (int k = 0; k < 8; k++) {
            const uint32_t t = t_tile + (uint32_t) (2 * k + half_w);
            if (t < n) {
              const float* xp = gm.xn + ((uint64_t) t * gm.hc + s) * gm.dim + d;
#if defined(__HIP__)
              const float xv = n > 512u ? __builtin_nontemporal_load(xp) : *xp;
#else
              const float xv = *xp;
#endif
              sum_t[i][j][k] += xv * sigmoid(epi[2 * k + half_w][dr]);
            }
          }
        }
        gl_wave_barrier();
      }
    }
    if (s + 1 < gm.hc) __syncthreads();  // smem free for the next stream's gemm_body
  }
  bool over = false;
#pragma unroll
  for (int j = 0; j < RN; j++) {
    const uint32_t t_tile = c0 + (wc * RN + j) * kTile;
    if (t_tile >= n) continue;
#pragma unroll
    for (int i = 0; i < RM; i++) {
      const uint32_t d_base = d0 + (wr * RM + i) * kTile;
      if (d_base >= gm.dim) continue;
      const uint32_t d = d_base + (uint32_t) dr;
      if (d >= gm.dim) continue;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const uint32_t t = t_tile + (uint32_t) (2 * k + half_w);
        if (t < n) {
          float v = sum_t[i][j][k] / (float) gm.hc;
          gm.out[(uint64_t) t * gm.dim + d] = v;
          if (gm.x16) {
            over |= !(fabsf(v) <= kF16Max);
            gl_keep(v);
            gm.x16[x16_at(gm.row0 + t, d, gm.dim)] = (gl_f16) v;
          }
        }
      }
    }
  }
  if (over) atomicOr(gm.overflow, 1);
}

}  // namespace mm
