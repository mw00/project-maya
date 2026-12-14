// src/kernels/cuda/glm_hip_down.cu - HIP-only zero-idle-warp MoE decode/verify kernels (zero scratch spills).
// 1) moe_down (T=1): 8 warps = 8 output rows/block (16 on gfx906 rpw=2), loops over active experts (0-ULP exact).
// 2) moe_down_dedup (T=2..4, RDNA3): 8 warps = 8 rows/block, deduplicates unique experts across T tokens.
// 3) moe_gate_up_dedup: IQ2_XXS dedup (T=1..4, RDNA3) and IQ2_S 8-warp LDS (T>=1, gfx906, 0-ULP exact).
#if defined(MAYA_USE_HIP)

#include "maya/kernels/glm_hip_down.hpp"

#include <cuda_fp16.h>
#include <cstdlib>
#include <cstring>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

namespace maya::kernels::glm_hip_down {
namespace {

struct XV {
    int u[8];
    float d;
};

__device__ __forceinline__ XV load_xv(const block_q8_1* b) {
    XV x;
    const int* p = (const int*) b->qs;
#pragma unroll
    for (int i = 0; i < 8; ++i) x.u[i] = p[i];
    x.d = __low2float(b->ds);
    return x;
}

__device__ __forceinline__ int get_int_b2(const void* x, int i32) {
    int v;
    __builtin_memcpy(&v, (const uint8_t*) x + 4 * i32, 4);
    return v;
}

__device__ __forceinline__ uint4 direct_signs(unsigned b, bool parity) {
    b &= parity ? 127u : 255u;
    if (parity) b |= (__popc(b) & 1u) << 7;
    const unsigned lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    const unsigned hi = ((((b >> 4) & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return make_uint4(lo * 255u, lo, hi * 255u, hi);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void q8_1_store_warp(float v, block_q8_1* dst, int lane) {
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}

template <int TD>
__device__ __forceinline__ float dw_down(const uint8_t* row, int kbx, int iqs, const XV& x, const uint32_t* tab);

// IQ3_XXS (type 18)
template <>
__device__ __forceinline__ float dw_down<18>(const uint8_t* row, int kbx, int iqs, const XV& x, const uint32_t* tab) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) row + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = (uint32_t) get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2((int) tab[q3[l0 + 0]], (int) tab[q3[l0 + 1]]);
        const uint4 signs = direct_signs(aux32 >> (7 * l0 / 2), true);
        sumi = __dp4a((int) ((grid_pos.x ^ signs.x) + signs.y), x.u[l0 + 0], sumi);
        sumi = __dp4a((int) ((grid_pos.y ^ signs.z) + signs.w), x.u[l0 + 1], sumi);
    }
    const int ls = (int) (aux32 >> 28);
    sumi = (ls * sumi + sumi / 2) / 2;
    return __half2float(bq3->d) * x.d * sumi;
}

// IQ2_S (type 22)
template <>
__device__ __forceinline__ float dw_down<22>(const uint8_t* row, int kbx, int iqs, const XV& x, const uint32_t* tab) {
    const block_iq2_s* bq2 = (const block_iq2_s*) row + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*) tab)[qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)];
        const uint4 signs = direct_signs(signs_packed_8[l0 / 2], false);
        const int grid_l = (int) ((grid_pos.x ^ signs.x) + signs.y);
        const int grid_h = (int) ((grid_pos.y ^ signs.z) + signs.w);
        if (l0 < 4) {
            sumi0 = __dp4a(grid_l, x.u[l0 + 0], sumi0);
            sumi0 = __dp4a(grid_h, x.u[l0 + 1], sumi0);
        } else {
            sumi1 = __dp4a(grid_l, x.u[l0 + 0], sumi1);
            sumi1 = __dp4a(grid_h, x.u[l0 + 1], sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    return __half2float(bq2->d) * x.d * sumi;
}

// IQ3_S (type 21)
template <>
__device__ __forceinline__ float dw_down<21>(const uint8_t* row, int kbx, int iqs, const XV& x, const uint32_t* tab) {
    const block_iq3_s* bq3 = (const block_iq3_s*) row + kbx;
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 gp = make_int2((int) tab[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                  (int) tab[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        const uint4 sg = direct_signs(signs_packed_8[l0 / 2], false);
        sumi = __dp4a((int) ((gp.x ^ sg.x) + sg.y), x.u[l0 + 0], sumi);
        sumi = __dp4a((int) ((gp.y ^ sg.z) + sg.w), x.u[l0 + 1], sumi);
    }
    const int ls = (bq3->scales[iqs / 4] >> ((iqs & 2) << 1)) & 0x0F;
    return __half2float(bq3->d) * x.d * ((1 + 2 * ls) * sumi);
}

template <int TD>
__device__ __forceinline__ size_t down_row_bytes(int n_ff) {
    if constexpr (TD == 18) return (size_t) (n_ff / 256) * sizeof(block_iq3_xxs);
    else if constexpr (TD == 21) return (size_t) (n_ff / 256) * sizeof(block_iq3_s);
    else return (size_t) (n_ff / 256) * sizeof(block_iq2_s);
}

// -----------------------------------------------------------------------------
// 1. Zero-idle-warp moe_down (T=1 or non-dedup multi): 8 warps = 8 output rows
// -----------------------------------------------------------------------------
template <int TD, bool MULTI>
__global__ void __launch_bounds__(256)
moe_down_hip_kernel(glmf::MoeDev d, int k, int n_embd, int n_ff, size_t down_off,
                    const block_q8_1* __restrict__ hq, const float* __restrict__ sh_out,
                    float* __restrict__ out) {
    if (d.skip != nullptr && *d.skip) return;
    int rb0 = (int) blockIdx.x;
    if constexpr (MULTI) {
        const int t = rb0 % d.mt_T;
        rb0 = rb0 / d.mt_T;
        d.plan_ptr += 8 * t;
        d.plan_w += 8 * t;
        hq += (size_t) t * d.mt_hq_s;
        if (sh_out != nullptr) sh_out += (size_t) t * d.mt_out_s;
        out += (size_t) t * d.mt_out_s;
        if (d.cpu_flag != nullptr) d.cpu_flag += t;
        if (d.cpu_part != nullptr) d.cpu_part += (size_t) t * d.mt_cpu_s;
    }

    __shared__ unsigned long long s_ptr[8];
    __shared__ float s_w[8];
    __shared__ uint32_t s_tab[TD == 18 ? 256 : 2048];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (TD == 18) {
        s_tab[tid] = iq3xxs_grid[tid];
    } else {
        const uint4* src4 = (const uint4*) iq2s_grid;
        uint4* dst4 = (uint4*) s_tab;
        dst4[tid] = src4[tid];
        dst4[tid + 256] = src4[tid + 256];
    }
    if (tid < 8) {
        s_ptr[tid] = tid < k ? d.plan_ptr[tid] : 0ull;
        s_w[tid] = tid < k ? d.plan_w[tid] : 0.0f;
    }
    __syncthreads();

    const int r = rb0 * 8 + warp;
    if (r >= n_embd) return;
    const size_t drb = down_row_bytes<TD>(n_ff);
    const uint32_t* tab = s_tab;
    const int nq = n_ff / 32;

    float sum = 0.0f;
    for (int e = 0; e < k; ++e) {
        const unsigned long long ptr = s_ptr[e];
        if (ptr == 0ull) continue;
        const uint8_t* row = (const uint8_t*) ptr + down_off + (size_t) r * drb;
        const block_q8_1* hqe = hq + (size_t) e * (size_t) nq;
        float acc = 0.0f;
        for (int ki = lane; ki < nq; ki += 32) {
            const XV xv = load_xv(hqe + ki);
            acc += dw_down<TD>(row, ki >> 3, (ki & 7) << 1, xv, tab);
        }
        sum += s_w[e] * warp_sum(acc);
    }
    if (lane == 0) {
        if (d.cpu_flag != nullptr && *d.cpu_flag) sum += d.cpu_part[r];
        out[r] = sum + (sh_out != nullptr ? sh_out[r] : 0.0f);
    }
}

// -----------------------------------------------------------------------------
// 2. Zero-idle-warp DEDUP moe_down (T=2..4): compile-time CNT=1..4 (0 spills)
// -----------------------------------------------------------------------------
template <int TD, int CNT>
__device__ __forceinline__ void down_dedup_step(const uint8_t* row, int nq, int lane, const uint32_t* tab,
                                                const block_q8_1* hq, unsigned int mt_hq_s,
                                                const uint8_t* tok, const uint8_t* slot,
                                                float s_part_w[4][8]) {
    float acc[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) acc[m] = 0.0f;

    for (int ki = lane; ki < nq; ki += 32) {
        const int kbx = ki >> 3;
        const int iqs = (ki & 7) << 1;
        if constexpr (CNT == 1) {
            const XV xv = load_xv(hq + (size_t) tok[0] * mt_hq_s + (size_t) slot[0] * (size_t) nq + ki);
            acc[0] += dw_down<TD>(row, kbx, iqs, xv, tab);
        } else if constexpr (TD == 22) {
            const block_iq2_s* bq2 = (const block_iq2_s*) row + kbx;
            const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
            const uint8_t* qs = (const uint8_t*) &qs_packed;
            const int qh = bq2->qh[iqs / 2];
            const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
            const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
            const int ls0 = bq2->scales[iqs / 2] & 0x0F;
            const int ls1 = bq2->scales[iqs / 2] >> 4;
            const float bd = __half2float(bq2->d);
            int gl[4], gh[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 gp = ((const uint2*) tab)[qs[j] | ((qh << (8 - 2 * j)) & 0x300)];
                const uint4 sg = direct_signs(signs_packed_8[j], false);
                gl[j] = (int) ((gp.x ^ sg.x) + sg.y);
                gh[j] = (int) ((gp.y ^ sg.z) + sg.w);
            }
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const block_q8_1* hb = hq + (size_t) tok[m] * mt_hq_s + (size_t) slot[m] * (size_t) nq + ki;
                const int* xp = (const int*) hb->qs;
                int sumi0 = 0, sumi1 = 0;
                sumi0 = __dp4a(gl[0], xp[0], sumi0);
                sumi0 = __dp4a(gh[0], xp[1], sumi0);
                sumi0 = __dp4a(gl[1], xp[2], sumi0);
                sumi0 = __dp4a(gh[1], xp[3], sumi0);
                sumi1 = __dp4a(gl[2], xp[4], sumi1);
                sumi1 = __dp4a(gh[2], xp[5], sumi1);
                sumi1 = __dp4a(gl[3], xp[6], sumi1);
                sumi1 = __dp4a(gh[3], xp[7], sumi1);
                const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
                acc[m] += bd * __low2float(hb->ds) * sumi;
            }
        } else {
            const block_iq3_xxs* bq3 = (const block_iq3_xxs*) row + kbx;
            const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
            const uint8_t* q3 = (const uint8_t*) &q3_packed;
            const uint32_t aux32 = (uint32_t) get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
            const int ls = (int) (aux32 >> 28);
            const float bd = __half2float(bq3->d);
            int gl[4], gh[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int2 gp = make_int2((int) tab[q3[2 * j + 0]], (int) tab[q3[2 * j + 1]]);
                const uint4 sg = direct_signs(aux32 >> (7 * j), true);
                gl[j] = (int) ((gp.x ^ sg.x) + sg.y);
                gh[j] = (int) ((gp.y ^ sg.z) + sg.w);
            }
#pragma unroll
            for (int m = 0; m < CNT; ++m) {
                const block_q8_1* hb = hq + (size_t) tok[m] * mt_hq_s + (size_t) slot[m] * (size_t) nq + ki;
                const int* xp = (const int*) hb->qs;
                int sumi = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sumi = __dp4a(gl[j], xp[2 * j + 0], sumi);
                    sumi = __dp4a(gh[j], xp[2 * j + 1], sumi);
                }
                sumi = (ls * sumi + sumi / 2) / 2;
                acc[m] += bd * __low2float(hb->ds) * sumi;
            }
        }
    }
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        const float v = warp_sum(acc[m]);
        if (lane == 0) s_part_w[tok[m]][slot[m]] = v;
    }
}

template <int TD>
__global__ void __launch_bounds__(256)
moe_down_dedup_kernel(glmf::MoeDev d, int k, int n_embd, int n_ff, size_t down_off,
                      const block_q8_1* __restrict__ hq, const float* __restrict__ sh_out,
                      float* __restrict__ out) {
    if (d.skip != nullptr && *d.skip) return;
    const int T = d.mt_T;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    __shared__ uint64_t s_uptr[32];
    __shared__ uint8_t s_cnt[32];
    __shared__ uint8_t s_tok[32][4];
    __shared__ uint8_t s_slot[32][4];
    __shared__ int s_nu;
    __shared__ uint32_t s_tab[TD == 18 ? 256 : 2048];
    __shared__ float s_part[8][4][8];

    if constexpr (TD == 18) {
        s_tab[tid] = iq3xxs_grid[tid];
    } else {
        const uint4* src4 = (const uint4*) iq2s_grid;
        uint4* dst4 = (uint4*) s_tab;
        dst4[tid] = src4[tid];
        dst4[tid + 256] = src4[tid + 256];
    }
    ((float*) s_part)[tid] = 0.0f;
    if (tid == 0) {
        int nu = 0;
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < k; ++e) {
                const uint64_t p = d.plan_ptr[t * 8 + e];
                if (p == 0ull) continue;
                int u = 0;
                for (; u < nu; ++u) {
                    if (s_uptr[u] == p) break;
                }
                if (u == nu) {
                    s_uptr[nu] = p;
                    s_cnt[nu] = 0;
                    ++nu;
                }
                const int c = s_cnt[u];
                if (c < 4) {
                    s_tok[u][c] = (uint8_t) t;
                    s_slot[u][c] = (uint8_t) e;
                    s_cnt[u] = (uint8_t) (c + 1);
                }
            }
        }
        s_nu = nu;
    }
    __syncthreads();

    const int r = (int) blockIdx.x * 8 + warp;
    if (r >= n_embd) return;
    const size_t drb = down_row_bytes<TD>(n_ff);
    const uint32_t* tab = s_tab;
    const int nq = n_ff / 32;
    const int nu = s_nu;

    for (int u = 0; u < nu; ++u) {
        const uint8_t* row = (const uint8_t*) s_uptr[u] + down_off + (size_t) r * drb;
        const int cnt = s_cnt[u];
        if (cnt == 1)
            down_dedup_step<TD, 1>(row, nq, lane, tab, hq, d.mt_hq_s, s_tok[u], s_slot[u], s_part[warp]);
        else if (cnt == 2)
            down_dedup_step<TD, 2>(row, nq, lane, tab, hq, d.mt_hq_s, s_tok[u], s_slot[u], s_part[warp]);
        else if (cnt == 3)
            down_dedup_step<TD, 3>(row, nq, lane, tab, hq, d.mt_hq_s, s_tok[u], s_slot[u], s_part[warp]);
        else
            down_dedup_step<TD, 4>(row, nq, lane, tab, hq, d.mt_hq_s, s_tok[u], s_slot[u], s_part[warp]);
    }

    if (lane == 0) {
        for (int t = 0; t < T; ++t) {
            float sum = 0.0f;
            for (int e = 0; e < k; ++e) {
                if (d.plan_ptr[t * 8 + e] != 0ull) sum += d.plan_w[t * 8 + e] * s_part[warp][t][e];
            }
            if (d.cpu_flag != nullptr && d.cpu_flag[t]) sum += d.cpu_part[(size_t) t * d.mt_cpu_s + r];
            out[(size_t) t * d.mt_out_s + r] = sum + (sh_out != nullptr ? sh_out[(size_t) t * d.mt_out_s + r] : 0.0f);
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Tuned RDNA3 DEDUP moe_gate_up (IQ2_XXS, T=2..4, 16 warps, 2.6 KB LDS, 0 spills)
// -----------------------------------------------------------------------------
template <int CNT>
__device__ __forceinline__ void gu_iq2xxs_run(const uint8_t* blob, size_t rb, int r0, int nq, int lane, int warp,
                                              int chunk, int n_ff, float limit, const uint64_t* s_tab,
                                              const block_q8_1* xq, unsigned int mt_xq_s,
                                              block_q8_1* hq, unsigned int mt_hq_s,
                                              const uint8_t* s_tok, const uint8_t* s_ei,
                                              float (*sg)[32], float (*su)[32]) {
    float a0[CNT], a1[CNT], a2[CNT], a3[CNT];
#pragma unroll
    for (int m = 0; m < CNT; ++m) a0[m] = a1[m] = a2[m] = a3[m] = 0.0f;

    for (int kb = lane; kb < nq; kb += 32) {
        const int kbx = kb >> 3;
        const int iqs = (kb & 7) << 1;
        XV xv[CNT];
#pragma unroll
        for (int m = 0; m < CNT; ++m) xv[m] = load_xv(xq + (size_t) s_tok[m] * mt_xq_s + kb);

        const auto do_row = [&](const uint8_t* rptr, float (&a)[CNT]) {
            const block_iq2_xxs* bq2 = (const block_iq2_xxs*) rptr + kbx;
            uint2 qa;
            __builtin_memcpy(&qa, (const uint8_t*) bq2->qs + 4 * iqs, 8);
            const int q2 = (int) qa.x;
            const uint8_t* aux8 = (const uint8_t*) &q2;
            const uint32_t aux32 = qa.y;
            const int ls = (int) (aux32 >> 27) | 1;
            const float bd = __half2float(bq2->d);
            if constexpr (CNT == 1) {
                int sumi = 0;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint64_t gp64 = s_tab[aux8[q]];
                    const uint4 sgn = direct_signs(aux32 >> (7 * q), true);
                    sumi = __dp4a((int) (((uint32_t) gp64 ^ sgn.x) + sgn.y), xv[0].u[2 * q + 0], sumi);
                    sumi = __dp4a((int) (((uint32_t) (gp64 >> 32) ^ sgn.z) + sgn.w), xv[0].u[2 * q + 1], sumi);
                }
                a[0] += (bd * xv[0].d) * ((sumi * ls) / 8);
            } else {
                int g0[4], g1[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint64_t gp64 = s_tab[aux8[q]];
                    const uint4 sgn = direct_signs(aux32 >> (7 * q), true);
                    g0[q] = (int) (((uint32_t) gp64 ^ sgn.x) + sgn.y);
                    g1[q] = (int) (((uint32_t) (gp64 >> 32) ^ sgn.z) + sgn.w);
                }
#pragma unroll
                for (int m = 0; m < CNT; ++m) {
                    int sumi = 0;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        sumi = __dp4a(g0[q], xv[m].u[2 * q + 0], sumi);
                        sumi = __dp4a(g1[q], xv[m].u[2 * q + 1], sumi);
                    }
                    a[m] += (bd * xv[m].d) * ((sumi * ls) / 8);
                }
            }
        };
        do_row(blob + (size_t) (r0 + 0) * rb, a0);
        do_row(blob + (size_t) (r0 + 1) * rb, a1);
        do_row(blob + (size_t) (n_ff + r0 + 0) * rb, a2);
        do_row(blob + (size_t) (n_ff + r0 + 1) * rb, a3);
    }
#pragma unroll
    for (int m = 0; m < CNT; ++m) {
        const float v0 = warp_sum(a0[m]), v1 = warp_sum(a1[m]);
        const float v2 = warp_sum(a2[m]), v3 = warp_sum(a3[m]);
        if (lane == 0) {
            sg[m][warp * 2 + 0] = v0;
            sg[m][warp * 2 + 1] = v1;
            su[m][warp * 2 + 0] = v2;
            su[m][warp * 2 + 1] = v3;
        }
    }
    __syncthreads();
    if (warp < CNT) {
        const float g = fminf(sg[warp][lane], limit);
        const float u_v = fminf(fmaxf(su[warp][lane], -limit), limit);
        q8_1_store_warp((g / (1.0f + expf(-g))) * u_v,
                        hq + (size_t) s_tok[warp] * mt_hq_s + (size_t) s_ei[warp] * (size_t) (n_ff / 32) + chunk,
                        lane);
    }
}

__global__ void __launch_bounds__(512)
moe_gate_up_iq2xxs_t1_kernel(glmf::MoeDev d, int k, int n_embd, int n_ff, float limit,
                             const block_q8_1* __restrict__ xq, block_q8_1* __restrict__ hq) {
    if (d.skip != nullptr && *d.skip) return;
    const int u = (int) blockIdx.x;
    const int chunk = (int) blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint64_t p = d.plan_ptr[u];
    if (p == 0ull) return;

    __shared__ uint64_t s_tab[256];
    __shared__ float sg[1][32], su[1][32];
    if (tid < 256) s_tab[tid] = iq2xxs_grid[tid];
    __syncthreads();

    const uint8_t s_tok[1] = {0};
    const uint8_t s_ei[1] = {(uint8_t) u};
    const uint8_t* blob = (const uint8_t*) p;
    const size_t rb = (size_t) (n_embd / 256) * sizeof(block_iq2_xxs);
    const int r0 = chunk * 32 + warp * 2;
    const int nq = n_embd / 32;
    gu_iq2xxs_run<1>(blob, rb, r0, nq, lane, warp, chunk, n_ff, limit, s_tab, xq, d.mt_xq_s, hq, d.mt_hq_s,
                     s_tok, s_ei, sg, su);
}

__global__ void __launch_bounds__(512)
moe_gate_up_iq2xxs_dedup_kernel(glmf::MoeDev d, int k, int n_embd, int n_ff, float limit,
                                const block_q8_1* __restrict__ xq, block_q8_1* __restrict__ hq) {
    if (d.skip != nullptr && *d.skip) return;
    const int T = d.mt_T;
    const int u = (int) blockIdx.x;
    const int chunk = (int) blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    __shared__ uint64_t s_all[32];
    __shared__ uint8_t s_tok[4];
    __shared__ uint8_t s_ei[4];
    __shared__ int s_cnt;
    __shared__ uint64_t s_ptr;
    __shared__ uint64_t s_tab[256];
    __shared__ float sg[4][32], su[4][32];

    const int n_all = T * k;
    if (tid < n_all) {
        const int t = tid / k;
        const int e = tid - t * k;
        s_all[tid] = d.plan_ptr[t * 8 + e];
    }
    __syncthreads();

    if (tid == 0) {
        const uint64_t p = s_all[u];
        s_ptr = p;
        int cnt = 0;
        if (p != 0ull) {
            bool dup = false;
            for (int j = 0; j < u; ++j) {
                if (s_all[j] == p) { dup = true; break; }
            }
            if (!dup) {
                for (int j = u; j < n_all && cnt < 4; ++j) {
                    if (s_all[j] == p) {
                        const int t = j / k;
                        s_tok[cnt] = (uint8_t) t;
                        s_ei[cnt] = (uint8_t) (j - t * k);
                        ++cnt;
                    }
                }
            }
        }
        s_cnt = cnt;
    }
    __syncthreads();
    const int cnt = s_cnt;
    if (cnt == 0) return;

    if (tid < 256) s_tab[tid] = iq2xxs_grid[tid];
    __syncthreads();

    const uint8_t* blob = (const uint8_t*) s_ptr;
    const size_t rb = (size_t) (n_embd / 256) * sizeof(block_iq2_xxs);
    const int r0 = chunk * 32 + warp * 2;
    const int nq = n_embd / 32;

    if (cnt == 1)
        gu_iq2xxs_run<1>(blob, rb, r0, nq, lane, warp, chunk, n_ff, limit, s_tab, xq, d.mt_xq_s, hq, d.mt_hq_s, s_tok, s_ei, sg, su);
    else if (cnt == 2)
        gu_iq2xxs_run<2>(blob, rb, r0, nq, lane, warp, chunk, n_ff, limit, s_tab, xq, d.mt_xq_s, hq, d.mt_hq_s, s_tok, s_ei, sg, su);
    else if (cnt == 3)
        gu_iq2xxs_run<3>(blob, rb, r0, nq, lane, warp, chunk, n_ff, limit, s_tab, xq, d.mt_xq_s, hq, d.mt_hq_s, s_tok, s_ei, sg, su);
    else
        gu_iq2xxs_run<4>(blob, rb, r0, nq, lane, warp, chunk, n_ff, limit, s_tab, xq, d.mt_xq_s, hq, d.mt_hq_s, s_tok, s_ei, sg, su);
}

// -----------------------------------------------------------------------------
// 4. gfx906 (Vega 20 wave64) low-VGPR IQ2_S gate/up (8 warps, LDS grid) & 2-row/warp down (IQ3_XXS/IQ3_S)
// -----------------------------------------------------------------------------
bool is_gfx906() {
    static const bool legacy = [] {
        const char* v = std::getenv("MAYA_HIP_EXPERTS_LEGACY");
        return v != nullptr && v[0] == '1';
    }();
    if (legacy) return false;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return false;
    static thread_local int cached_device = -1;
    static thread_local bool cached_906 = false;
    if (cached_device != device) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) return false;
        cached_906 = std::strncmp(prop.gcnArchName, "gfx906", 6) == 0;
        cached_device = device;
    }
    return cached_906;
}

template <bool MULTI>
__global__ void __launch_bounds__(256)
moe_gate_up_iq2s_lds8_kernel(glmf::MoeDev d, int k, int n_embd, int n_ff, float limit,
                             const block_q8_1* __restrict__ xq, block_q8_1* __restrict__ hq) {
    if (d.skip != nullptr && *d.skip) return;
    int ei = (int) blockIdx.y, chunk = (int) blockIdx.x;
    if constexpr (MULTI) {
        const int t = (int) blockIdx.x % d.mt_T;
        ei = (int) blockIdx.x / d.mt_T;
        chunk = (int) blockIdx.y;
        d.plan_ptr += 8 * t;
        xq += (size_t) t * d.mt_xq_s;
        hq += (size_t) t * d.mt_hq_s;
    }
    const uint64_t ptr = d.plan_ptr[ei];
    if (ptr == 0ull) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    __shared__ float sg[32], su[32];
    __shared__ uint32_t s_tab[2048];
    const uint4* src4 = (const uint4*) iq2s_grid;
    uint4* dst4 = (uint4*) s_tab;
    dst4[tid] = src4[tid];
    dst4[tid + 256] = src4[tid + 256];
    __syncthreads();

    const uint8_t* blob = (const uint8_t*) ptr;
    const size_t rb = (size_t) (n_embd / 256) * sizeof(block_iq2_s);
    const int nq = n_embd / 32;
    const int r0 = chunk * 32 + warp * 4;
    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb = lane; kb < nq; kb += 32) {
        const XV xv = load_xv(xq + kb);
        const int kbx = kb >> 3, iqs = (kb & 7) << 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ag[j] += dw_down<22>(blob + (size_t) (r0 + j) * rb, kbx, iqs, xv, s_tab);
            au[j] += dw_down<22>(blob + (size_t) (n_ff + r0 + j) * rb, kbx, iqs, xv, s_tab);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float vg = warp_sum(ag[j]);
        const float vu = warp_sum(au[j]);
        if (lane == 0) {
            sg[warp * 4 + j] = vg;
            su[warp * 4 + j] = vu;
        }
    }
    __syncthreads();
    if (warp == 0) {
        const float g = fminf(sg[lane], limit);
        const float u = fminf(fmaxf(su[lane], -limit), limit);
        q8_1_store_warp((g / (1.0f + expf(-g))) * u, hq + (size_t) ei * (size_t) (n_ff / 32) + chunk, lane);
    }
}

template <int TD, bool MULTI>
__global__ void __launch_bounds__(256)
moe_down_hip_rpw2_kernel(glmf::MoeDev d, int k, int n_embd, int n_ff, size_t down_off,
                         const block_q8_1* __restrict__ hq, const float* __restrict__ sh_out,
                         float* __restrict__ out) {
    if (d.skip != nullptr && *d.skip) return;
    int rb0 = (int) blockIdx.x;
    if constexpr (MULTI) {
        const int t = rb0 % d.mt_T;
        rb0 = rb0 / d.mt_T;
        d.plan_ptr += 8 * t;
        d.plan_w += 8 * t;
        hq += (size_t) t * d.mt_hq_s;
        if (sh_out != nullptr) sh_out += (size_t) t * d.mt_out_s;
        out += (size_t) t * d.mt_out_s;
        if (d.cpu_flag != nullptr) d.cpu_flag += t;
        if (d.cpu_part != nullptr) d.cpu_part += (size_t) t * d.mt_cpu_s;
    }

    __shared__ unsigned long long s_ptr[8];
    __shared__ float s_w[8];
    __shared__ uint32_t s_tab[TD == 18 ? 256 : 512];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (TD == 18) {
        s_tab[tid] = iq3xxs_grid[tid];
    } else {
        s_tab[tid] = iq3s_grid[tid];
        s_tab[tid + 256] = iq3s_grid[tid + 256];
    }
    if (tid < 8) {
        s_ptr[tid] = tid < k ? d.plan_ptr[tid] : 0ull;
        s_w[tid] = tid < k ? d.plan_w[tid] : 0.0f;
    }
    __syncthreads();

    const int r0 = rb0 * 16 + warp * 2;
    if (r0 >= n_embd) return;
    const size_t drb = down_row_bytes<TD>(n_ff);
    const int nq = n_ff / 32;
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int e = 0; e < k; ++e) {
        const unsigned long long ptr = s_ptr[e];
        if (ptr == 0ull) continue;
        const uint8_t* base = (const uint8_t*) ptr + down_off + (size_t) r0 * drb;
        const block_q8_1* hqe = hq + (size_t) e * (size_t) nq;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int ki = lane; ki < nq; ki += 32) {
            const XV xv = load_xv(hqe + ki);
            const int kbx = ki >> 3, iqs = (ki & 7) << 1;
            acc0 += dw_down<TD>(base, kbx, iqs, xv, s_tab);
            acc1 += dw_down<TD>(base + drb, kbx, iqs, xv, s_tab);
        }
        sum0 += s_w[e] * warp_sum(acc0);
        sum1 += s_w[e] * warp_sum(acc1);
    }
    if (lane == 0) {
        const bool cf = d.cpu_flag != nullptr && *d.cpu_flag;
        if (cf) {
            sum0 += d.cpu_part[r0];
            sum1 += d.cpu_part[r0 + 1];
        }
        out[r0] = sum0 + (sh_out != nullptr ? sh_out[r0] : 0.0f);
        out[r0 + 1] = sum1 + (sh_out != nullptr ? sh_out[r0 + 1] : 0.0f);
    }
}

} // namespace

bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_HIP_DOWN8");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

bool dedup_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_HIP_DEDUP");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

bool supported(int d_type, int n_embd, int n_ff) {
    if (!enabled() || (n_embd % 8 != 0) || (n_ff % 256 != 0)) return false;
    if (d_type == 18 || d_type == 22) return true;
    return d_type == 21 && is_gfx906() && (n_embd % 16 == 0);
}

bool moe_down(int d_type, const glmf::MoeDev& d, int k, int n_embd, int n_ff, size_t down_off,
              const void* hq, const float* sh_out, float* out, cudaStream_t s) {
    if (!supported(d_type, n_embd, n_ff)) return false;
    if (is_gfx906() && (d_type == 18 || d_type == 21) && (n_embd % 16 == 0)) {
        if (d_type == 18 && k >= 7) return false;
        const unsigned blocks = (unsigned) (n_embd / 16);
        if (d_type == 18)
            moe_down_hip_rpw2_kernel<18, false><<<blocks, 256, 0, s>>>(d, k, n_embd, n_ff, down_off,
                                                                       (const block_q8_1*) hq, sh_out, out);
        else
            moe_down_hip_rpw2_kernel<21, false><<<blocks, 256, 0, s>>>(d, k, n_embd, n_ff, down_off,
                                                                       (const block_q8_1*) hq, sh_out, out);
        return true;
    }
    if (d_type == 21) return false;
    const unsigned blocks = (unsigned) (n_embd / 8);
    if (d_type == 22)
        moe_down_hip_kernel<22, false><<<blocks, 256, 0, s>>>(d, k, n_embd, n_ff, down_off,
                                                              (const block_q8_1*) hq, sh_out, out);
    else
        moe_down_hip_kernel<18, false><<<blocks, 256, 0, s>>>(d, k, n_embd, n_ff, down_off,
                                                              (const block_q8_1*) hq, sh_out, out);
    return true;
}

bool moe_down_multi(int d_type, const glmf::MoeDev& d, int k, int n_embd, int n_ff, size_t down_off,
                    const void* hq, const float* sh_out, float* out, cudaStream_t s) {
    if (!supported(d_type, n_embd, n_ff) || d.mt_T < 1) return false;
    if (is_gfx906() && (d_type == 18 || d_type == 21) && (n_embd % 16 == 0)) {
        const unsigned blocks = (unsigned) ((n_embd / 16) * d.mt_T);
        if (d_type == 18)
            moe_down_hip_rpw2_kernel<18, true><<<blocks, 256, 0, s>>>(d, k, n_embd, n_ff, down_off,
                                                                      (const block_q8_1*) hq, sh_out, out);
        else
            moe_down_hip_rpw2_kernel<21, true><<<blocks, 256, 0, s>>>(d, k, n_embd, n_ff, down_off,
                                                                      (const block_q8_1*) hq, sh_out, out);
        return true;
    }
    if (d_type == 21) return false;
    if (dedup_enabled() && d.mt_T >= 2 && d.mt_T <= 4 && k <= 8) {
        const unsigned blocks = (unsigned) (n_embd / 8);
        if (d_type == 22)
            moe_down_dedup_kernel<22><<<blocks, 256, 0, s>>>(d, k, n_embd, n_ff, down_off,
                                                             (const block_q8_1*) hq, sh_out, out);
        else
            moe_down_dedup_kernel<18><<<blocks, 256, 0, s>>>(d, k, n_embd, n_ff, down_off,
                                                             (const block_q8_1*) hq, sh_out, out);
        return true;
    }
    const unsigned blocks = (unsigned) ((n_embd / 8) * d.mt_T);
    if (d_type == 22)
        moe_down_hip_kernel<22, true><<<blocks, 256, 0, s>>>(d, k, n_embd, n_ff, down_off,
                                                             (const block_q8_1*) hq, sh_out, out);
    else
        moe_down_hip_kernel<18, true><<<blocks, 256, 0, s>>>(d, k, n_embd, n_ff, down_off,
                                                             (const block_q8_1*) hq, sh_out, out);
    return true;
}

bool moe_gate_up_dedup(int gu_type, const glmf::MoeDev& d, int k, int n_embd, int n_ff, float limit,
                       const void* xq, void* hq, cudaStream_t s) {
    if (is_gfx906() && enabled() && gu_type == 22 && d.mt_T >= 1 && k >= 1 && k <= 8 &&
        (n_embd % 256 == 0) && (n_ff % 32 == 0)) {
        if (d.mt_T == 1) {
            const dim3 grid((unsigned) (n_ff / 32), (unsigned) k);
            moe_gate_up_iq2s_lds8_kernel<false><<<grid, 256, 0, s>>>(d, k, n_embd, n_ff, limit,
                                                                     (const block_q8_1*) xq, (block_q8_1*) hq);
        } else {
            const dim3 grid((unsigned) (d.mt_T * k), (unsigned) (n_ff / 32));
            moe_gate_up_iq2s_lds8_kernel<true><<<grid, 256, 0, s>>>(d, k, n_embd, n_ff, limit,
                                                                    (const block_q8_1*) xq, (block_q8_1*) hq);
        }
        return true;
    }
    if (!dedup_enabled() || gu_type != 16 || d.mt_T < 1 || d.mt_T > 4 || k > 8 ||
        (n_embd % 256 != 0) || (n_ff % 32 != 0))
        return false;
    if (d.mt_T == 1) {
        const dim3 grid((unsigned) k, (unsigned) (n_ff / 32));
        moe_gate_up_iq2xxs_t1_kernel<<<grid, 512, 0, s>>>(d, k, n_embd, n_ff, limit,
                                                          (const block_q8_1*) xq, (block_q8_1*) hq);
        return true;
    }
    const dim3 grid((unsigned) (d.mt_T * k), (unsigned) (n_ff / 32));
    moe_gate_up_iq2xxs_dedup_kernel<<<grid, 512, 0, s>>>(d, k, n_embd, n_ff, limit,
                                                         (const block_q8_1*) xq, (block_q8_1*) hq);
    return true;
}

bool moe_gate_up_token(int gu_type, const glmf::MoeDev& d, int k, int n_embd, int n_ff, float limit,
                       const void* xq, void* hq, cudaStream_t s) {
    if (!is_gfx906() || gu_type != 22) return false;
    glmf::MoeDev d1 = d;
    d1.mt_T = 1;
    return moe_gate_up_dedup(gu_type, d1, k, n_embd, n_ff, limit, xq, hq, s);
}

} // namespace maya::kernels::glm_hip_down

#endif // MAYA_USE_HIP
