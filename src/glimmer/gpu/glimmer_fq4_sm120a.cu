/* SPDX-License-Identifier: MIT */
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <mutex>
#include "launch.h"
#include "port.h"
extern "C" {
#include "fq4.h"
}
namespace {
using launches::ok;
using launches::st;
constexpr uint32_t kTile = FQ4_TILE_ROWS;
constexpr uint32_t kGroup = FQ4_GROUP;
constexpr uint32_t kTileBytes = FQ4_TILE_BYTES;
constexpr uint32_t kActGroup = FQ4_ACT_GROUP;
constexpr uint32_t kSubPerBlk = kGroup / kActGroup;
__device__ inline float silu_f(float x) { return x / (1.0f + expf(-x)); }
template <int SWIZ>
__device__ inline void swizzle_cta(uint32_t& bx, uint32_t& by) {
  if constexpr (SWIZ > 1) {
    const uint32_t gx = gridDim.x, gy = gridDim.y;
    const uint32_t lin = by * gx + bx;
    const uint32_t n_grp = lin / (gx * (uint32_t) SWIZ);
    const uint32_t y0 = n_grp * (uint32_t) SWIZ;
    const uint32_t cur_sz = (gy - y0) < (uint32_t) SWIZ ? (gy - y0) : (uint32_t) SWIZ;
    const uint32_t in_g = lin - y0 * gx;
    bx = in_g / cur_sz;
    by = y0 + (in_g % cur_sz);
  }
}
__device__ inline float fq4_blk_finish(float acc, float d_w, float sb, float dm_w, float xsum) {
  return fmaf(-dm_w, xsum, fmaf(d_w, sb, acc));
}
struct MultiSpec {
  const uint8_t* w[FQ4_JOINT_MAX];
  float* y[FQ4_JOINT_MAX];
  uint32_t ys[FQ4_JOINT_MAX];
  uint32_t tile_end[FQ4_JOINT_MAX];
  uint32_t tile_base[FQ4_JOINT_MAX];
  uint32_t base[FQ4_JOINT_MAX];
  uint32_t n_out;
};
__device__ inline int find_slice(const MultiSpec& ms, uint32_t global_tile, uint32_t& local_tile) {
  for (uint32_t i = 0; i < ms.n_out; i++) {
    if (global_tile < ms.tile_end[i]) { local_tile = global_tile - ms.tile_base[i]; return (int) i; }
  }
  local_tile = 0;
  return -1;
}
struct Fq4A32 { uint32_t r[4]; };
struct Fq4B32 { int32_t r[4]; };
__device__ inline Fq4A32 fq4_load_a32(const uint8_t* wbase_g, uint32_t g_row, uint32_t q_col) {
  const uint32_t w_off = (q_col >> 1) * 4u, w_sh = (q_col & 1u) * 4u;
  const uint8_t* p0 = wbase_g + g_row * 16u + w_off;
  const uint8_t* p1 = wbase_g + (g_row + 8u) * 16u + w_off;
  const uint32_t lo0 = *(const uint32_t*) p0, hi0 = *(const uint32_t*) (p0 + 8u);
  const uint32_t lo1 = *(const uint32_t*) p1, hi1 = *(const uint32_t*) (p1 + 8u);
  return {{(lo0 >> w_sh) & 0x0F0F0F0Fu, (lo1 >> w_sh) & 0x0F0F0F0Fu, (hi0 >> w_sh) & 0x0F0F0F0Fu, (hi1 >> w_sh) & 0x0F0F0F0Fu}};
}
__device__ inline gl_i8 fq4_mma_u8s8_k32(Fq4A32 a, Fq4B32 b) {
  int d[8]; const int z = 0;
  asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[0]), "r"(b.r[1]), "r"(z));
  asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
      : "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7])
      : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[2]), "r"(b.r[3]), "r"(z));
  return gl_i8{d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]};
}
__device__ inline int sum32_g_i32_cuda(int q0, int q1, int q2, int q3) {
  int s = (q0 + q1) + (q2 + q3);
  s += __shfl_xor_sync(0xFFFFFFFFu, s, 16); s += __shfl_xor_sync(0xFFFFFFFFu, s, 8); s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
  return s;
}
__device__ inline bool any_nan32_g_cuda(float a, float b, float c, float d) {
  uint32_t m = (uint32_t) (isnan(a) || isnan(b) || isnan(c) || isnan(d));
  m |= __shfl_xor_sync(0xFFFFFFFFu, m, 16); m |= __shfl_xor_sync(0xFFFFFFFFu, m, 8); m |= __shfl_xor_sync(0xFFFFFFFFu, m, 4);
  return m != 0u;
}
__device__ inline float max32_g_cuda(float a, float b, float c, float d) {
  float m = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
  m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 16)); m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 8)); m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
  return m;
}
static std::mutex g_tma_mu;
static void* g_tma_buf[16] = {};
static size_t g_tma_cap[16] = {};
// --- Blackwell (sm_120a) Warp-Specialized TMA 1D Bulk Prefill Kernels (0-spill, 0-ULP bit-exact) ---
// Pre-packs activations [n_tok, cols] into stage-blocked BULK_B layout (pad_n = align128(n_tok), zero-padded tails)
// so a single producer warp (40 regs, elect_one_sync) issues hardware UBLKCP.S.G bulk copies into a 2-stage SMEM ring
// while 8 consumer warps (2x4, RM=4, RN=2, 232 regs, 128x128 CTA) execute native u8.s8 IMMA with zero K-loop barriers.

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ inline uint32_t fq4_to_smem(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

__device__ inline uint64_t fq4_to_glob(const void* p) {
  uint64_t g;
  asm("cvta.to.global.u64 %0, %1;" : "=l"(g) : "l"(p));
  return g;
}

__device__ inline bool fq4_elect_one_sync() {
  uint32_t pred = 0;
  asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xFFFFFFFF;\nselp.b32 %0, 1, 0, P;\n}\n" : "=r"(pred));
  return pred != 0u;
}

__device__ inline void fq4_fence_mbar_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ inline void fq4_fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ inline void fq4_mbar_init(uint64_t* mbar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(fq4_to_smem(mbar)), "r"(count) : "memory");
}

__device__ inline void fq4_mbar_arrive_expect_tx(uint64_t* mbar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(fq4_to_smem(mbar)), "r"(tx) : "memory");
}

__device__ inline void fq4_mbar_arrive(uint64_t* mbar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(fq4_to_smem(mbar)) : "memory");
}

__device__ inline void fq4_mbar_wait_parity(uint64_t* mbar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra LAB_W_%=;\n}\n"
               :: "r"(fq4_to_smem(mbar)), "r"(phase) : "memory");
}

__device__ inline void fq4_cp_bulk_g(void* dst, uint64_t src, uint32_t bytes, uint64_t* mbar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(fq4_to_smem(dst)), "l"(src), "r"(bytes), "r"(fq4_to_smem(mbar)) : "memory");
}

template <int N>
__device__ inline void fq4_reg_alloc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}

template <int N>
__device__ inline void fq4_reg_dealloc() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}

// Single-base offset ldmatrix.x4: prevents LLVM LICM from hoisting 16 SMEM pointers across the K-loop (keeps STACK:0).
__device__ inline Fq4B32 fq4_load_b32_off(uint32_t sB_base, uint32_t off) {
  Fq4B32 b;
  asm volatile("{\n.reg .u32 A;\nadd.u32 A, %4, %5;\nldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [A];\n}\n"
               : "=r"(b.r[0]), "=r"(b.r[1]), "=r"(b.r[2]), "=r"(b.r[3])
               : "r"(sB_base), "r"(off)
               : "memory");
  return b;
}
#endif

__global__ __launch_bounds__(256) void fq4_pack_bulk_b_cuda(const int8_t* __restrict__ aq, const float* __restrict__ asx,
                                                            const float* __restrict__ axsum, int4* __restrict__ aqB,
                                                            float* __restrict__ asxB, float* __restrict__ axsumB,
                                                            uint32_t nb, uint32_t n_tok, uint32_t pad_n) {
  __shared__ int4 sh_q[32][17];
  __shared__ float sh_sx[32][9];
  const uint32_t b = blockIdx.x, tok0 = blockIdx.y * 32u, tid = threadIdx.x;
  const uint32_t by = tok0 >> 7, t_in_bn = tok0 & 127u, n_bn = pad_n >> 7;
  const uint32_t cols16 = nb * 16u, ns = nb * kSubPerBlk;
  const int4* aq16 = (const int4*) aq;
#pragma unroll
  for (uint32_t i = 0; i < 2u; i++) {
    const uint32_t idx = tid + i * 256u, t = idx >> 4, kk = idx & 15u, gt = tok0 + t;
    sh_q[t][kk] = gt < n_tok ? aq16[(uint64_t) gt * cols16 + b * 16u + kk] : make_int4(0, 0, 0, 0);
  }
  {
    const uint32_t t = tid >> 3, g = tid & 7u, gt = tok0 + t;
    sh_sx[t][g] = gt < n_tok ? asx[(uint64_t) gt * ns + b * kSubPerBlk + g] : 0.0f;
  }
  if (tid < 32u) {
    const uint32_t gt = tok0 + tid;
    axsumB[(uint64_t) b * pad_n + tok0 + tid] = gt < n_tok ? axsum[(uint64_t) gt * nb + b] : 0.0f;
  }
  __syncthreads();
#pragma unroll
  for (uint32_t i = 0; i < 2u; i++) {
    const uint32_t idx = tid + i * 256u, kk = idx >> 5, t = idx & 31u;
    const uint32_t st_i = b * 2u + (kk >> 3), kk8 = kk & 7u;
    aqB[(((uint64_t) st_i * n_bn + by) * 8u + kk8) * 128u + t_in_bn + t] = sh_q[t][kk];
  }
  {
    const uint32_t g = tid >> 5, t = tid & 31u;
    const uint32_t st_i = b * 2u + (g >> 2), g4 = g & 3u;
    asxB[(((uint64_t) st_i * n_bn + by) * 4u + g4) * 128u + t_in_bn + t] = sh_sx[t][g];
  }
}

struct alignas(128) Fq4Stage128 {
  alignas(16) uint8_t sA[8][1024];
  alignas(16) int4 sB[8][128];
  alignas(16) float sD[8][32];
  alignas(16) float sSx[4][128];
  alignas(16) float sXs[128];
};

struct alignas(128) Fq4TmaMatShmem {
  Fq4Stage128 st[2];
  alignas(8) uint64_t full_mbar[2];
  alignas(8) uint64_t empty_mbar[2];
};

struct alignas(128) Fq4TmaGuShmem {
  union {
    Fq4Stage128 st[2];
    struct {
      float gu[2][4][4][2][32][8];  // 64 KB
      uint8_t qbuf[8][4][32];       // 1 KB
    } e;
  };
  alignas(8) uint64_t full_mbar[2];
  alignas(8) uint64_t empty_mbar[2];
};

template <int SWIZ>
__global__ __launch_bounds__(384, 1) void fq4_wmma_tma_ws_cuda(
    MultiSpec ms, uint32_t nb, uint32_t n_tok, uint32_t pad_n, const int4* __restrict__ aqB,
    const float* __restrict__ asxB, const float* __restrict__ axsumB) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr int RM = 4, RN = 2, MTILES = 8, BN = 128;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Fq4TmaMatShmem& sh = *reinterpret_cast<Fq4TmaMatShmem*>(smem_raw);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  if (tid == 0u) {
    fq4_mbar_init(&sh.full_mbar[0], 1u);
    fq4_mbar_init(&sh.empty_mbar[0], 256u);
    fq4_mbar_init(&sh.full_mbar[1], 1u);
    fq4_mbar_init(&sh.empty_mbar[1], 256u);
    fq4_fence_mbar_init();
  }
  __syncthreads();

  if (wave >= 8u) {
    fq4_reg_dealloc<40>();
    if (wave == 8u && fq4_elect_one_sync()) {
      uint32_t bx = blockIdx.x, by = blockIdx.y;
      swizzle_cta<SWIZ>(bx, by);
      const uint32_t tile_cta = bx * MTILES, tok_cta = by * BN, n_bn = pad_n >> 7;
      const uint64_t tile_stride = (uint64_t) nb * kTileBytes, pad_n_4 = (uint64_t) pad_n * 4ull;
      const uint64_t aq_g = fq4_to_glob(aqB), sx_g = fq4_to_glob(asxB), xs_g = fq4_to_glob(axsumB);
      uint64_t w_tile_g[MTILES];
#pragma unroll
      for (int mt = 0; mt < MTILES; mt++) {
        uint32_t lt = 0;
        const int si = find_slice(ms, tile_cta + (uint32_t) mt, lt);
        w_tile_g[mt] = si >= 0 ? (fq4_to_glob(ms.w[si]) + (uint64_t) lt * tile_stride) : 0ull;
      }
      const uint32_t n_stages = nb * 2u;
      int slot = 0;
      uint32_t empty_phase = 1u;
      for (uint32_t st_i = 0; st_i < n_stages; st_i++) {
        if (st_i >= 2u) fq4_mbar_wait_parity(&sh.empty_mbar[slot], empty_phase);
        const uint32_t b = st_i >> 1, half = st_i & 1u, g0 = half * 4u;
        const uint64_t blk_off = (uint64_t) b * kTileBytes;
        Fq4Stage128& dst = sh.st[slot];
        uint32_t tx = 0;
#pragma unroll
        for (int mt = 0; mt < MTILES; mt++) {
          if (w_tile_g[mt]) {
            fq4_cp_bulk_g(dst.sA[mt], w_tile_g[mt] + blk_off + (uint64_t) g0 * 256ull, 1024u, &sh.full_mbar[slot]);
            tx += 1024u;
          }
        }
        const uint64_t sb_idx = (uint64_t) st_i * n_bn + by;
        fq4_cp_bulk_g(dst.sB[0], aq_g + sb_idx * 16384ull, 16384u, &sh.full_mbar[slot]);
        fq4_cp_bulk_g(dst.sSx[0], sx_g + sb_idx * 2048ull, 2048u, &sh.full_mbar[slot]);
        tx += 18432u;
        if (half) {
          fq4_cp_bulk_g(dst.sXs, xs_g + (uint64_t) b * pad_n_4 + (uint64_t) tok_cta * 4ull, 512u, &sh.full_mbar[slot]);
          tx += 512u;
#pragma unroll
          for (int mt = 0; mt < MTILES; mt++) {
            if (w_tile_g[mt]) {
              fq4_cp_bulk_g(dst.sD[mt], w_tile_g[mt] + blk_off + 2048ull, 128u, &sh.full_mbar[slot]);
              tx += 128u;
            }
          }
        }
        fq4_mbar_arrive_expect_tx(&sh.full_mbar[slot], tx);
        if (++slot == 2) {
          slot = 0;
          empty_phase ^= 1u;
        }
      }
    }
    return;
  }

  fq4_reg_alloc<232>();
  const uint32_t wr = wave >> 2, wc = wave & 3u, g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t sB0_base = fq4_to_smem(&sh.st[0].sB[(lane >> 3) & 1u][wc * 32u + ((lane >> 4) << 3) + (lane & 7u)]);
  const uint32_t tb_wc = wc * 32u + 2u * q_col;
  gl_f8 acc[RM][RN] = {}, sb[RM][RN] = {};

  uint32_t phase = 0u;
  for (uint32_t b = 0; b < nb; b++) {
    fq4_mbar_wait_parity(&sh.full_mbar[0], phase);
#pragma unroll
    for (uint32_t gi = 0; gi < 4u; gi++) {
      Fq4A32 af[RM];
#pragma unroll
      for (int rm = 0; rm < RM; rm++) af[rm] = fq4_load_a32(sh.st[0].sA[wr * RM + rm] + gi * 256u, g_row, q_col);
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t off_n = tb_wc + (uint32_t) rn * 16u;
        const Fq4B32 bf = fq4_load_b32_off(sB0_base, gi * 4096u + (uint32_t) rn * 256u);
        const float2 sx01 = *(const float2*) &sh.st[0].sSx[gi][off_n];
        const float2 sx23 = *(const float2*) &sh.st[0].sSx[gi][off_n + 8u];
#pragma unroll
        for (int rm = 0; rm < RM; rm++) {
          const gl_i8 id = fq4_mma_u8s8_k32(af[rm], bf);
          sb[rm][rn][0] = fmaf(sx01.x, (float) id[0], sb[rm][rn][0]);
          sb[rm][rn][1] = fmaf(sx01.y, (float) id[1], sb[rm][rn][1]);
          sb[rm][rn][2] = fmaf(sx01.x, (float) id[2], sb[rm][rn][2]);
          sb[rm][rn][3] = fmaf(sx01.y, (float) id[3], sb[rm][rn][3]);
          sb[rm][rn][4] = fmaf(sx23.x, (float) id[4], sb[rm][rn][4]);
          sb[rm][rn][5] = fmaf(sx23.y, (float) id[5], sb[rm][rn][5]);
          sb[rm][rn][6] = fmaf(sx23.x, (float) id[6], sb[rm][rn][6]);
          sb[rm][rn][7] = fmaf(sx23.y, (float) id[7], sb[rm][rn][7]);
        }
      }
    }
    // All 256 consumer threads arrive on empty_mbar after fencing generic-proxy LDS/LDSM; the always-true uniform
    // if (n_tok) preserves an LLVM BB boundary between stages so ptxas stays STACK:0 at 232 dynamic regs.
    fq4_fence_proxy_async();
    if (n_tok) fq4_mbar_arrive(&sh.empty_mbar[0]);

    fq4_mbar_wait_parity(&sh.full_mbar[1], phase);
#pragma unroll
    for (uint32_t gi = 0; gi < 4u; gi++) {
      Fq4A32 af[RM];
#pragma unroll
      for (int rm = 0; rm < RM; rm++) af[rm] = fq4_load_a32(sh.st[1].sA[wr * RM + rm] + gi * 256u, g_row, q_col);
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t off_n = tb_wc + (uint32_t) rn * 16u;
        const Fq4B32 bf = fq4_load_b32_off(sB0_base, (uint32_t) sizeof(Fq4Stage128) + gi * 4096u + (uint32_t) rn * 256u);
        const float2 sx01 = *(const float2*) &sh.st[1].sSx[gi][off_n];
        const float2 sx23 = *(const float2*) &sh.st[1].sSx[gi][off_n + 8u];
        if (gi == 3u) {
          const uint32_t sd_off0 = ((g_row & 1u) * 8u + (g_row >> 1));
          const float2 xs01 = *(const float2*) &sh.st[1].sXs[off_n];
          const float2 xs23 = *(const float2*) &sh.st[1].sXs[off_n + 8u];
#pragma unroll
          for (int rm = 0; rm < RM; rm++) {
            const gl_i8 id = fq4_mma_u8s8_k32(af[rm], bf);
            const uint32_t mt = wr * RM + rm;
            const float d0 = sh.st[1].sD[mt][sd_off0], d1 = sh.st[1].sD[mt][sd_off0 + 4u];
            const float dm0 = sh.st[1].sD[mt][16u + sd_off0], dm1 = sh.st[1].sD[mt][16u + sd_off0 + 4u];
            acc[rm][rn][0] = fq4_blk_finish(acc[rm][rn][0], d0, fmaf(sx01.x, (float) id[0], sb[rm][rn][0]), dm0, xs01.x), sb[rm][rn][0] = 0.0f;
            acc[rm][rn][1] = fq4_blk_finish(acc[rm][rn][1], d0, fmaf(sx01.y, (float) id[1], sb[rm][rn][1]), dm0, xs01.y), sb[rm][rn][1] = 0.0f;
            acc[rm][rn][2] = fq4_blk_finish(acc[rm][rn][2], d1, fmaf(sx01.x, (float) id[2], sb[rm][rn][2]), dm1, xs01.x), sb[rm][rn][2] = 0.0f;
            acc[rm][rn][3] = fq4_blk_finish(acc[rm][rn][3], d1, fmaf(sx01.y, (float) id[3], sb[rm][rn][3]), dm1, xs01.y), sb[rm][rn][3] = 0.0f;
            acc[rm][rn][4] = fq4_blk_finish(acc[rm][rn][4], d0, fmaf(sx23.x, (float) id[4], sb[rm][rn][4]), dm0, xs23.x), sb[rm][rn][4] = 0.0f;
            acc[rm][rn][5] = fq4_blk_finish(acc[rm][rn][5], d0, fmaf(sx23.y, (float) id[5], sb[rm][rn][5]), dm0, xs23.y), sb[rm][rn][5] = 0.0f;
            acc[rm][rn][6] = fq4_blk_finish(acc[rm][rn][6], d1, fmaf(sx23.x, (float) id[6], sb[rm][rn][6]), dm1, xs23.x), sb[rm][rn][6] = 0.0f;
            acc[rm][rn][7] = fq4_blk_finish(acc[rm][rn][7], d1, fmaf(sx23.y, (float) id[7], sb[rm][rn][7]), dm1, xs23.y), sb[rm][rn][7] = 0.0f;
          }
        } else {
#pragma unroll
          for (int rm = 0; rm < RM; rm++) {
            const gl_i8 id = fq4_mma_u8s8_k32(af[rm], bf);
            sb[rm][rn][0] = fmaf(sx01.x, (float) id[0], sb[rm][rn][0]);
            sb[rm][rn][1] = fmaf(sx01.y, (float) id[1], sb[rm][rn][1]);
            sb[rm][rn][2] = fmaf(sx01.x, (float) id[2], sb[rm][rn][2]);
            sb[rm][rn][3] = fmaf(sx01.y, (float) id[3], sb[rm][rn][3]);
            sb[rm][rn][4] = fmaf(sx23.x, (float) id[4], sb[rm][rn][4]);
            sb[rm][rn][5] = fmaf(sx23.y, (float) id[5], sb[rm][rn][5]);
            sb[rm][rn][6] = fmaf(sx23.x, (float) id[6], sb[rm][rn][6]);
            sb[rm][rn][7] = fmaf(sx23.y, (float) id[7], sb[rm][rn][7]);
          }
        }
      }
    }
    fq4_fence_proxy_async();
    if (n_tok) fq4_mbar_arrive(&sh.empty_mbar[1]);
    phase ^= 1u;
  }

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);
  const uint32_t tile_cta = bx * MTILES, tok_cta = by * BN;
  const uint32_t e_wave = threadIdx.x >> 5, e_lane = threadIdx.x & 31u;
  const uint32_t e_wr = e_wave >> 2, e_wc = e_wave & 3u, e_gr = e_lane >> 2, e_qc = e_lane & 3u;
#pragma unroll
  for (int rm = 0; rm < RM; rm++) {
    uint32_t ltile = 0;
    const int si = find_slice(ms, tile_cta + e_wr * RM + (uint32_t) rm, ltile);
    if (si < 0) continue;
    float* y = ms.y[si];
    const uint32_t ys = ms.ys[si], r0 = ltile * kTile;
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      const uint32_t tb0 = tok_cta + (e_wc * RN + rn) * 16u;
      const uint32_t dt[4] = {tb0 + 2u * e_qc, tb0 + 2u * e_qc + 1u, tb0 + 8u + 2u * e_qc, tb0 + 8u + 2u * e_qc + 1u};
      if (dt[0] < n_tok) y[(uint64_t) dt[0] * ys + r0 + e_gr] = acc[rm][rn][0], y[(uint64_t) dt[0] * ys + r0 + e_gr + 8u] = acc[rm][rn][2];
      if (dt[1] < n_tok) y[(uint64_t) dt[1] * ys + r0 + e_gr] = acc[rm][rn][1], y[(uint64_t) dt[1] * ys + r0 + e_gr + 8u] = acc[rm][rn][3];
      if (dt[2] < n_tok) y[(uint64_t) dt[2] * ys + r0 + e_gr] = acc[rm][rn][4], y[(uint64_t) dt[2] * ys + r0 + e_gr + 8u] = acc[rm][rn][6];
      if (dt[3] < n_tok) y[(uint64_t) dt[3] * ys + r0 + e_gr] = acc[rm][rn][5], y[(uint64_t) dt[3] * ys + r0 + e_gr + 8u] = acc[rm][rn][7];
    }
  }
#else
  (void) ms;
  (void) nb;
  (void) n_tok;
  (void) pad_n;
  (void) aqB;
  (void) asxB;
  (void) axsumB;
#endif
}

template <int SWIZ>
__global__ __launch_bounds__(384, 1) void fq4_gate_up_swiglu_tma_ws_cuda(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_nb, uint32_t out_nb, uint32_t n_tok,
    uint32_t pad_n, const int4* __restrict__ iaqB, const float* __restrict__ iasxB, const float* __restrict__ iaxsumB,
    int8_t* __restrict__ oaq, float* __restrict__ oasx, float* __restrict__ oaxsum_part) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  constexpr int RM = 4, RN = 2, BN = 128;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  Fq4TmaGuShmem& sh = *reinterpret_cast<Fq4TmaGuShmem*>(smem_raw);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  if (tid == 0u) {
    fq4_mbar_init(&sh.full_mbar[0], 1u);
    fq4_mbar_init(&sh.empty_mbar[0], 256u);
    fq4_mbar_init(&sh.full_mbar[1], 1u);
    fq4_mbar_init(&sh.empty_mbar[1], 256u);
    fq4_fence_mbar_init();
  }
  __syncthreads();

  if (wave >= 8u) {
    fq4_reg_dealloc<40>();
    if (wave == 8u && fq4_elect_one_sync()) {
      uint32_t bx = blockIdx.x, by = blockIdx.y;
      swizzle_cta<SWIZ>(bx, by);
      const uint32_t tile_cta = bx * 4u, tok_cta = by * BN, n_bn = pad_n >> 7;
      const uint64_t wg_g = fq4_to_glob(wg), wu_g = fq4_to_glob(wu);
      const uint64_t aq_g = fq4_to_glob(iaqB), sx_g = fq4_to_glob(iasxB), xs_g = fq4_to_glob(iaxsumB);
      const uint64_t tile_stride = (uint64_t) in_nb * kTileBytes, pad_n_4 = (uint64_t) pad_n * 4ull;
      const uint32_t n_stages = in_nb * 2u;
      int slot = 0;
      uint32_t empty_phase = 1u;
      for (uint32_t st_i = 0; st_i < n_stages; st_i++) {
        if (st_i >= 2u) fq4_mbar_wait_parity(&sh.empty_mbar[slot], empty_phase);
        const uint32_t b = st_i >> 1, half = st_i & 1u, g0 = half * 4u;
        const uint64_t blk_off = (uint64_t) b * kTileBytes;
        Fq4Stage128& dst = sh.st[slot];
        uint32_t tx = 0;
#pragma unroll
        for (int mt = 0; mt < 4; mt++) {
          const uint64_t toff = (uint64_t) (tile_cta + (uint32_t) mt) * tile_stride + blk_off + (uint64_t) g0 * 256ull;
          fq4_cp_bulk_g(dst.sA[mt], wg_g + toff, 1024u, &sh.full_mbar[slot]);
          fq4_cp_bulk_g(dst.sA[mt + 4], wu_g + toff, 1024u, &sh.full_mbar[slot]);
          tx += 2048u;
        }
        const uint64_t sb_idx = (uint64_t) st_i * n_bn + by;
        fq4_cp_bulk_g(dst.sB[0], aq_g + sb_idx * 16384ull, 16384u, &sh.full_mbar[slot]);
        fq4_cp_bulk_g(dst.sSx[0], sx_g + sb_idx * 2048ull, 2048u, &sh.full_mbar[slot]);
        tx += 18432u;
        if (half) {
          fq4_cp_bulk_g(dst.sXs, xs_g + (uint64_t) b * pad_n_4 + (uint64_t) tok_cta * 4ull, 512u, &sh.full_mbar[slot]);
          tx += 512u;
#pragma unroll
          for (int mt = 0; mt < 4; mt++) {
            const uint64_t toff = (uint64_t) (tile_cta + (uint32_t) mt) * tile_stride + blk_off + 2048ull;
            fq4_cp_bulk_g(dst.sD[mt], wg_g + toff, 128u, &sh.full_mbar[slot]);
            fq4_cp_bulk_g(dst.sD[mt + 4], wu_g + toff, 128u, &sh.full_mbar[slot]);
            tx += 256u;
          }
        }
        fq4_mbar_arrive_expect_tx(&sh.full_mbar[slot], tx);
        if (++slot == 2) {
          slot = 0;
          empty_phase ^= 1u;
        }
      }
    }
    return;
  }

  fq4_reg_alloc<232>();
  const uint32_t wr = wave >> 2, wc = wave & 3u, g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t sd_off0 = ((g_row & 1u) * 8u + (g_row >> 1));
  const uint32_t sB0_base = fq4_to_smem(&sh.st[0].sB[(lane >> 3) & 1u][wc * 32u + ((lane >> 4) << 3) + (lane & 7u)]);
  gl_f8 acc[RM][RN] = {}, sb[RM][RN] = {};

  uint32_t phase = 0u;
  for (uint32_t b = 0; b < in_nb; b++) {
    fq4_mbar_wait_parity(&sh.full_mbar[0], phase);
#pragma unroll
    for (uint32_t gi = 0; gi < 4u; gi++) {
      Fq4A32 af[RM];
#pragma unroll
      for (int rm = 0; rm < RM; rm++) af[rm] = fq4_load_a32(sh.st[0].sA[wr * RM + rm] + gi * 256u, g_row, q_col);
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t tb0 = (wc * RN + rn) * 16u;
        const Fq4B32 bf = fq4_load_b32_off(sB0_base, gi * 4096u + (uint32_t) rn * 256u);
        const float2 sx01 = *(const float2*) &sh.st[0].sSx[gi][tb0 + 2u * q_col];
        const float2 sx23 = *(const float2*) &sh.st[0].sSx[gi][tb0 + 8u + 2u * q_col];
#pragma unroll
        for (int rm = 0; rm < RM; rm++) {
          const gl_i8 id = fq4_mma_u8s8_k32(af[rm], bf);
          sb[rm][rn][0] = fmaf(sx01.x, (float) id[0], sb[rm][rn][0]);
          sb[rm][rn][1] = fmaf(sx01.y, (float) id[1], sb[rm][rn][1]);
          sb[rm][rn][2] = fmaf(sx01.x, (float) id[2], sb[rm][rn][2]);
          sb[rm][rn][3] = fmaf(sx01.y, (float) id[3], sb[rm][rn][3]);
          sb[rm][rn][4] = fmaf(sx23.x, (float) id[4], sb[rm][rn][4]);
          sb[rm][rn][5] = fmaf(sx23.y, (float) id[5], sb[rm][rn][5]);
          sb[rm][rn][6] = fmaf(sx23.x, (float) id[6], sb[rm][rn][6]);
          sb[rm][rn][7] = fmaf(sx23.y, (float) id[7], sb[rm][rn][7]);
        }
      }
    }
    // All 256 consumer threads arrive on empty_mbar after fencing generic-proxy LDS/LDSM; the always-true uniform
    // if (n_tok) preserves an LLVM BB boundary between stages so ptxas stays STACK:0 at 232 dynamic regs.
    fq4_fence_proxy_async();
    if (n_tok) fq4_mbar_arrive(&sh.empty_mbar[0]);

    fq4_mbar_wait_parity(&sh.full_mbar[1], phase);
#pragma unroll
    for (uint32_t gi = 0; gi < 4u; gi++) {
      Fq4A32 af[RM];
#pragma unroll
      for (int rm = 0; rm < RM; rm++) af[rm] = fq4_load_a32(sh.st[1].sA[wr * RM + rm] + gi * 256u, g_row, q_col);
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t tb0 = (wc * RN + rn) * 16u;
        const Fq4B32 bf = fq4_load_b32_off(sB0_base, (uint32_t) sizeof(Fq4Stage128) + gi * 4096u + (uint32_t) rn * 256u);
        const float2 sx01 = *(const float2*) &sh.st[1].sSx[gi][tb0 + 2u * q_col];
        const float2 sx23 = *(const float2*) &sh.st[1].sSx[gi][tb0 + 8u + 2u * q_col];
        if (gi == 3u) {
          const float2 xs01 = *(const float2*) &sh.st[1].sXs[tb0 + 2u * q_col];
          const float2 xs23 = *(const float2*) &sh.st[1].sXs[tb0 + 8u + 2u * q_col];
#pragma unroll
          for (int rm = 0; rm < RM; rm++) {
            const gl_i8 id = fq4_mma_u8s8_k32(af[rm], bf);
            const uint32_t mt = wr * RM + rm;
            const float d0 = sh.st[1].sD[mt][sd_off0], d1 = sh.st[1].sD[mt][sd_off0 + 4u];
            const float dm0 = sh.st[1].sD[mt][16u + sd_off0], dm1 = sh.st[1].sD[mt][16u + sd_off0 + 4u];
            acc[rm][rn][0] = fq4_blk_finish(acc[rm][rn][0], d0, fmaf(sx01.x, (float) id[0], sb[rm][rn][0]), dm0, xs01.x), sb[rm][rn][0] = 0.0f;
            acc[rm][rn][1] = fq4_blk_finish(acc[rm][rn][1], d0, fmaf(sx01.y, (float) id[1], sb[rm][rn][1]), dm0, xs01.y), sb[rm][rn][1] = 0.0f;
            acc[rm][rn][2] = fq4_blk_finish(acc[rm][rn][2], d1, fmaf(sx01.x, (float) id[2], sb[rm][rn][2]), dm1, xs01.x), sb[rm][rn][2] = 0.0f;
            acc[rm][rn][3] = fq4_blk_finish(acc[rm][rn][3], d1, fmaf(sx01.y, (float) id[3], sb[rm][rn][3]), dm1, xs01.y), sb[rm][rn][3] = 0.0f;
            acc[rm][rn][4] = fq4_blk_finish(acc[rm][rn][4], d0, fmaf(sx23.x, (float) id[4], sb[rm][rn][4]), dm0, xs23.x), sb[rm][rn][4] = 0.0f;
            acc[rm][rn][5] = fq4_blk_finish(acc[rm][rn][5], d0, fmaf(sx23.y, (float) id[5], sb[rm][rn][5]), dm0, xs23.y), sb[rm][rn][5] = 0.0f;
            acc[rm][rn][6] = fq4_blk_finish(acc[rm][rn][6], d1, fmaf(sx23.x, (float) id[6], sb[rm][rn][6]), dm1, xs23.x), sb[rm][rn][6] = 0.0f;
            acc[rm][rn][7] = fq4_blk_finish(acc[rm][rn][7], d1, fmaf(sx23.y, (float) id[7], sb[rm][rn][7]), dm1, xs23.y), sb[rm][rn][7] = 0.0f;
          }
        } else {
#pragma unroll
          for (int rm = 0; rm < RM; rm++) {
            const gl_i8 id = fq4_mma_u8s8_k32(af[rm], bf);
            sb[rm][rn][0] = fmaf(sx01.x, (float) id[0], sb[rm][rn][0]);
            sb[rm][rn][1] = fmaf(sx01.y, (float) id[1], sb[rm][rn][1]);
            sb[rm][rn][2] = fmaf(sx01.x, (float) id[2], sb[rm][rn][2]);
            sb[rm][rn][3] = fmaf(sx01.y, (float) id[3], sb[rm][rn][3]);
            sb[rm][rn][4] = fmaf(sx23.x, (float) id[4], sb[rm][rn][4]);
            sb[rm][rn][5] = fmaf(sx23.y, (float) id[5], sb[rm][rn][5]);
            sb[rm][rn][6] = fmaf(sx23.x, (float) id[6], sb[rm][rn][6]);
            sb[rm][rn][7] = fmaf(sx23.y, (float) id[7], sb[rm][rn][7]);
          }
        }
      }
    }
    fq4_fence_proxy_async();
    if (n_tok) fq4_mbar_arrive(&sh.empty_mbar[1]);
    phase ^= 1u;
  }

  asm volatile("bar.sync 1, 256;\n" ::: "memory");
#pragma unroll
  for (int rm = 0; rm < RM; rm++)
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      float4* dst4 = (float4*) sh.e.gu[wr][wc][rm][rn][lane];
      dst4[0] = make_float4(acc[rm][rn][0], acc[rm][rn][1], acc[rm][rn][2], acc[rm][rn][3]);
      dst4[1] = make_float4(acc[rm][rn][4], acc[rm][rn][5], acc[rm][rn][6], acc[rm][rn][7]);
    }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);
  const uint32_t tok_cta = by * BN;
  const uint32_t out_cols = out_nb * kGroup, out_ns = out_nb * kSubPerBlk;
  const uint32_t sub_idx = bx * 2u + wr, rm0 = wr * 2u;
#pragma unroll 1
  for (int rn = 0; rn < RN; rn++) {
    const uint32_t tb0 = tok_cta + (wc * RN + rn) * 16u;
#pragma unroll 1
    for (int e = 0; e < 4; e++) {
      const uint32_t ia = (uint32_t) ((e & 2) * 2 + (e & 1));
      const uint32_t ib = ia + 2u;
      const uint32_t dte = tb0 + (uint32_t) ((e & 2) * 4) + 2u * q_col + (uint32_t) (e & 1);
      const float r0 = silu_f(sh.e.gu[0][wc][rm0][rn][lane][ia]) * sh.e.gu[1][wc][rm0][rn][lane][ia];
      const float r1 = silu_f(sh.e.gu[0][wc][rm0][rn][lane][ib]) * sh.e.gu[1][wc][rm0][rn][lane][ib];
      const float r2 = silu_f(sh.e.gu[0][wc][rm0 + 1][rn][lane][ia]) * sh.e.gu[1][wc][rm0 + 1][rn][lane][ia];
      const float r3 = silu_f(sh.e.gu[0][wc][rm0 + 1][rn][lane][ib]) * sh.e.gu[1][wc][rm0 + 1][rn][lane][ib];
      const bool has_nan = any_nan32_g_cuda(r0, r1, r2, r3);
      const float am = max32_g_cuda(r0, r1, r2, r3);
      float sx = am > 0.0f ? am / 127.0f : 0.0f;
      const float inv_raw = am > 0.0f ? 127.0f / am : 0.0f;
      const bool sub_ovf = !isfinite(inv_raw);
      if (sub_ovf) sx = 0.0f;
      const float inv = (has_nan || sub_ovf) ? 0.0f : inv_raw;
      if (has_nan) sx = __builtin_nanf("");
      auto qclip = [&](float v) -> int8_t {
        int qi = inv > 0.0f ? (isfinite(v) ? (int) rintf(v * inv) : (v > 0.0f ? 127 : -127)) : 0;
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        return (int8_t) qi;
      };
      const int8_t q0 = qclip(r0), q1 = qclip(r1), q2 = qclip(r2), q3 = qclip(r3);
      const float wsum = sx * (float) sum32_g_i32_cuda((int) q0, (int) q1, (int) q2, (int) q3);
      sh.e.qbuf[wave][q_col][g_row] = (uint8_t) q0;
      sh.e.qbuf[wave][q_col][8u + g_row] = (uint8_t) q1;
      sh.e.qbuf[wave][q_col][16u + g_row] = (uint8_t) q2;
      sh.e.qbuf[wave][q_col][24u + g_row] = (uint8_t) q3;
      asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
      if (dte < n_tok) {
        uint32_t* qdst32 = (uint32_t*) (oaq + (uint64_t) dte * out_cols + (uint64_t) sub_idx * 32u);
        qdst32[g_row] = ((const uint32_t*) sh.e.qbuf[wave][q_col])[g_row];
        if (g_row == 0u) {
          oasx[(uint64_t) dte * out_ns + sub_idx] = sx;
          oaxsum_part[(uint64_t) dte * out_ns + sub_idx] = wsum;
        }
      }
      asm volatile("bar.warp.sync 0xffffffff;\n" ::: "memory");
    }
  }
#else
  (void) wg;
  (void) wu;
  (void) in_nb;
  (void) out_nb;
  (void) n_tok;
  (void) pad_n;
  (void) iaqB;
  (void) iasxB;
  (void) iaxsumB;
  (void) oaq;
  (void) oasx;
  (void) oaxsum_part;
#endif
}

struct Fq4BulkViews {
  int4* aqB;
  float* asxB;
  float* axsumB;
  uint32_t pad_n;
};

static bool fq4_prepare_tma_bulk(const Fq4Act* act, uint32_t nb, uint32_t n_tok, cudaStream_t s, Fq4BulkViews& v,
                                 bool for_gu) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
  
  static int g_cc[16] = {};
  static bool g_smem_mat[16] = {}, g_smem_gu[16] = {};
  
  

  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) return false;

  const uint32_t pad_n = (n_tok + 127u) & ~127u;
  if (pad_n / 32u > launches::kMaxGridY) return false;
  const size_t aq_bytes = (size_t) pad_n * nb * kGroup;
  const size_t sx_bytes = (size_t) pad_n * nb * kSubPerBlk * sizeof(float);
  const size_t xs_bytes = (size_t) pad_n * nb * sizeof(float);
  const size_t total_bytes = aq_bytes + sx_bytes + xs_bytes;

  void* base = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_tma_mu);
    if (g_cc[dev] == 0) {
      int major = 0, minor = 0;
      if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
          cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess)
        g_cc[dev] = major * 10 + minor;
      else
        g_cc[dev] = -1;
    }
    if (g_cc[dev] != 120 && g_cc[dev] != 121) return false;
    if (for_gu) {
      if (!g_smem_gu[dev]) {
        if (cudaFuncSetAttribute(fq4_gate_up_swiglu_tma_ws_cuda<16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(Fq4TmaGuShmem)) != cudaSuccess) {
          (void) cudaGetLastError();
          g_cc[dev] = -1;
          return false;
        }
        g_smem_gu[dev] = true;
      }
    } else {
      if (!g_smem_mat[dev]) {
        if (cudaFuncSetAttribute(fq4_wmma_tma_ws_cuda<16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(Fq4TmaMatShmem)) != cudaSuccess) {
          (void) cudaGetLastError();
          g_cc[dev] = -1;
          return false;
        }
        g_smem_mat[dev] = true;
      }
    }
    if (total_bytes > g_tma_cap[dev]) {
      if (g_tma_buf[dev]) {
        (void) cudaStreamSynchronize(s);
        (void) cudaFree(g_tma_buf[dev]);
        g_tma_buf[dev] = nullptr;
        g_tma_cap[dev] = 0;
      }
      size_t alloc_bytes = total_bytes;
      if (alloc_bytes >= (16ull << 20) && alloc_bytes < (104ull << 20)) {
        size_t free_b = 0, tot_b = 0;
        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b > (512ull << 20)) alloc_bytes = 104ull << 20;
      }
      void* nb_ptr = nullptr;
      if (cudaMalloc(&nb_ptr, alloc_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        if (alloc_bytes == total_bytes || cudaMalloc(&nb_ptr, total_bytes) != cudaSuccess) {
          (void) cudaGetLastError();
          return false;
        }
        alloc_bytes = total_bytes;
      }
      g_tma_buf[dev] = nb_ptr;
      g_tma_cap[dev] = alloc_bytes;
    }
    base = g_tma_buf[dev];
  }

  v.aqB = (int4*) base;
  v.asxB = (float*) ((uint8_t*) base + aq_bytes);
  v.axsumB = (float*) ((uint8_t*) base + aq_bytes + sx_bytes);
  v.pad_n = pad_n;
  fq4_pack_bulk_b_cuda<<<dim3(nb, pad_n / 32u), 256, 0, s>>>(act->q, act->sx, act->xsum, v.aqB, v.asxB, v.axsumB, nb,
                                                             n_tok, pad_n);
  return ok();
}

}  // namespace
extern "C" bool gl_fq4_tma_mat_sm120a(const Fq4TmaMatArgs* args, uint32_t nb, uint32_t n, const Fq4Act* act, void* stream) {
  if (!args || !act || !args->n_out || args->n_out > FQ4_JOINT_MAX) return false;
  const uint32_t gx8 = (args->total_tiles + 7u) / 8u, nt128 = (n + 127u) / 128u;
  if (nt128 > launches::kMaxGridY) return false;
  cudaStream_t s = st(stream);
  Fq4BulkViews bv{};
  if (!fq4_prepare_tma_bulk(act, nb, n, s, bv, false)) return false;
  MultiSpec ms{}; ms.n_out = args->n_out; uint32_t off = 0;
  for (uint32_t i = 0; i < args->n_out; i++) {
    const uint32_t tiles = args->rows[i] / kTile;
    ms.w[i] = (const uint8_t*) args->w[i]; ms.y[i] = args->y[i]; ms.ys[i] = args->ys[i];
    ms.tile_base[i] = off; ms.tile_end[i] = off + tiles; ms.base[i] = 0u; off += tiles;
  }
  fq4_wmma_tma_ws_cuda<16><<<dim3(gx8, nt128), 384, sizeof(Fq4TmaMatShmem), s>>>(ms, nb, n, bv.pad_n, bv.aqB, bv.asxB, bv.axsumB);
  return ok();
}
extern "C" bool gl_fq4_tma_gate_up_sm120a(const void* wg, const void* wu, uint32_t nb, uint32_t ob, uint32_t n,
                                          const Fq4Act* in_act, const Fq4Act* out_act, void* stream) {
  if (!wg || !wu || !in_act || !out_act) return false;
  const uint32_t nt128 = (n + 127u) / 128u;
  if (nt128 > launches::kMaxGridY) return false;
  cudaStream_t s = st(stream);
  Fq4BulkViews bv{};
  if (!fq4_prepare_tma_bulk(in_act, nb, n, s, bv, true)) return false;
  fq4_gate_up_swiglu_tma_ws_cuda<16><<<dim3(ob * 4u, nt128), 384, sizeof(Fq4TmaGuShmem), s>>>(
      (const uint8_t*) wg, (const uint8_t*) wu, nb, ob, n, bv.pad_n, bv.aqB, bv.asxB, bv.axsumB, out_act->q, out_act->sx, out_act->part);
  return ok();
}
extern "C" void gl_fq4_tma_cleanup(void) {
  std::lock_guard<std::mutex> lk(g_tma_mu);
  int prev = -1;
  (void) cudaGetDevice(&prev);
  for (int d = 0; d < 16; d++) {
    if (g_tma_buf[d]) {
      if (cudaSetDevice(d) == cudaSuccess) {
        (void) cudaDeviceSynchronize();
        (void) cudaFree(g_tma_buf[d]);
      }
      g_tma_buf[d] = nullptr;
      g_tma_cap[d] = 0;
    }
  }
  if (prev >= 0) (void) cudaSetDevice(prev);
}
