#pragma once

#include "nc_iq_tables.hpp"
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <unordered_map>

namespace strata::glimmer::tc16 {

struct __align__(4) Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Q81Block must be 36 bytes");

__device__ __forceinline__ uint32_t smem_u32_a2(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return *reinterpret_cast<const uint32_t*>(p);
    }
    const auto* p16 = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
}

__device__ __forceinline__ float smem_f16_a2(const uint8_t* p) {
    uint16_t raw = *reinterpret_cast<const uint16_t*>(p);
    __half h;
    memcpy(&h, &raw, sizeof(h));
    return __half2float(h);
}

__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(d[0]), "r"(d[1]), "r"(d[2]), "r"(d[3]));
#else
    d[0] = d[1] = d[2] = d[3] = 0;
#endif
}

__device__ __forceinline__ void mma_s8_m16n8k16(
    int32_t d[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0),
          "r"(d[0]), "r"(d[1]), "r"(d[2]), "r"(d[3]));
#else
    d[0] = d[1] = d[2] = d[3] = 0;
#endif
}

__device__ __forceinline__ void decode_k4_scale_min(const uint8_t* sc, int b, float& s, float& m) {
    if (b < 4) {
        s = static_cast<float>(sc[b] & 63u);
        m = static_cast<float>(sc[b + 4] & 63u);
    } else {
        s = static_cast<float>((sc[b + 4] & 0x0Fu) | ((sc[b - 4] >> 6) << 4));
        m = static_cast<float>((sc[b + 4] >> 4) | ((sc[b] >> 6) << 4));
    }
}

__device__ __forceinline__ uint32_t apply_sign_nib4(uint32_t g, uint32_t s4) {
    const uint32_t neg_mask =
        ((s4 & 1u) ? 0x000000FFu : 0u) |
        ((s4 & 2u) ? 0x0000FF00u : 0u) |
        ((s4 & 4u) ? 0x00FF0000u : 0u) |
        ((s4 & 8u) ? 0xFF000000u : 0u);
    return (g ^ neg_mask) + (neg_mask & 0x01010101u);
}

// 2-stage cp.async double-buffered SMEM Q4_K INT8 Tensor Core kernel for T <= 16.
// Loads 16 rows x 144 bytes per K=256 chunk with 100%-coalesced 128-bit cp.async (zero alignment waste).
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q4k_cpasync(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;

    __shared__ alignas(16) uint8_t sw[2][16][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][256];
            float dx[2][BN][8];
            float xs[2][BN][8];
        } act;
        float red[8][BN][16];
    } u;

    const int w_row = tid >> 4;  // 0..15
    const int w_seg = tid & 15;  // 0..15 (only 0..8 used for 144B)
    const bool w_ok = (w_seg < 9) && ((m0 + w_row) < n_out);
    const uint8_t* const w_base = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes + static_cast<size_t>(w_seg) * 16u;
    const int w_z = w_ok ? 16 : 0;

    auto stage_chunk = [&](int chunk, int slot) {
        if (w_seg < 9) {
            const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][w_row][w_seg * 16]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(smem), "l"(w_base + static_cast<size_t>(chunk) * 144u), "r"(w_z) : "memory");
        }
        if (tid < BN * 8) {
            const int tk = tid >> 3;
            const int b = tid & 7;
            if (tk < T) {
                const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
                const float dx = __low2float(blk.ds);
                u.act.dx[slot][tk][b] = dx;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = s32[0], x1 = s32[1], x2 = s32[2], x3 = s32[3];
                const uint32_t x4 = s32[4], x5 = s32[5], x6 = s32[6], x7 = s32[7];
                int qsum = __dp4a(0x01010101, static_cast<int>(x0), 0);
                qsum = __dp4a(0x01010101, static_cast<int>(x1), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x2), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x3), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x4), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x5), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x6), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x7), qsum);
                u.act.xs[slot][tk][b] = dx * static_cast<float>(qsum);
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                u.act.dx[slot][tk][b] = 0.0f;
                u.act.xs[slot][tk][b] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    stage_chunk(0, 0);
    if (chunks > 1) stage_chunk(1, 1);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int b = warp;
    const int j = b >> 1;
    const int hi = b & 1;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        const int slot = chunk & 1;
        const uint8_t* blk0 = sw[slot][g];
        const uint8_t* blk1 = sw[slot][g + 8];
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
        float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
        if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
        if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
        const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
        const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
        const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + tig * 4) : 0u;
        const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + 16 + tig * 4) : 0u;
        const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + tig * 4) : 0u;
        const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + 16 + tig * 4) : 0u;
        const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
        const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
        const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
        const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            acc[nt][0] = fmaf(ds0 * u.act.dx[slot][t0][b], static_cast<float>(d[0]), fmaf(-ms0, u.act.xs[slot][t0][b], acc[nt][0]));
            acc[nt][1] = fmaf(ds0 * u.act.dx[slot][t1][b], static_cast<float>(d[1]), fmaf(-ms0, u.act.xs[slot][t1][b], acc[nt][1]));
            acc[nt][2] = fmaf(ds1 * u.act.dx[slot][t0][b], static_cast<float>(d[2]), fmaf(-ms1, u.act.xs[slot][t0][b], acc[nt][2]));
            acc[nt][3] = fmaf(ds1 * u.act.dx[slot][t1][b], static_cast<float>(d[3]), fmaf(-ms1, u.act.xs[slot][t1][b], acc[nt][3]));
        }
        __syncthreads();
        if (chunk + 2 < chunks) stage_chunk(chunk + 2, slot);
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[warp][t0][g] = acc[nt][0];
        u.red[warp][t1][g] = acc[nt][1];
        u.red[warp][t0][8 + g] = acc[nt][2];
        u.red[warp][t1][8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum += u.red[k][tk][lr];
            y[static_cast<size_t>(tk) * n_out + row] = sum;
        }
    }
#endif
}

// 2-stage register-prefetched double-buffered SMEM IQ3_S (21, 110B) / IQ3_XXS (18, 98B) INT8 TC kernel for T <= 16.
// Coalesced 16-threads/row load into sw[2][16][28] overlaps global memory latency with mma.sync.
template <int GTYPE, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq3_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(GTYPE == 18 || GTYPE == 21, "IQ3_XXS (18) or IQ3_S (21)");
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = (GTYPE == 18) ? 98 : 110;
    constexpr int FULL_U32 = CHUNK_BYTES >> 2; // 24 for IQ3_XXS, 27 for IQ3_S
    constexpr int GRID_U32 = (GTYPE == 18) ? 256 : 512;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

    __shared__ alignas(16) uint32_t sw[2][16][28];
    __shared__ alignas(16) uint32_t s_grid[GRID_U32];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][256];
            float dx[2][BN][8];
        } act;
        float red[8][BN][16];
    } u;

    if constexpr (GTYPE == 18) {
        for (int i = tid; i < 256; i += 256) s_grid[i] = strata::nemochonk::iq::c_iq3xxs_grid[i];
    } else {
        for (int i = tid; i < 512; i += 256) s_grid[i] = strata::nemochonk::iq::c_iq3s_grid[i];
    }

    const int w_row = tid >> 4;  // 0..15
    const int w_col = tid & 15;  // 0..15
    const bool w_ok = (m0 + w_row) < n_out;
    const uint8_t* const row_ptr = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes;

    auto ld_u32_safe = [](const uint8_t* p) -> uint32_t {
        if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
            return __ldg(reinterpret_cast<const uint32_t*>(p));
        }
        const auto* p16 = reinterpret_cast<const uint16_t*>(p);
        return static_cast<uint32_t>(__ldg(p16)) | (static_cast<uint32_t>(__ldg(p16 + 1)) << 16);
    };

    uint32_t pf_w0 = 0u, pf_w1 = 0u;
    auto prefetch_w = [&](int chunk) {
        if (w_ok) {
            const uint8_t* p = row_ptr + static_cast<size_t>(chunk) * CHUNK_BYTES;
            pf_w0 = ld_u32_safe(p + w_col * 4);
            if (w_col + 16 < FULL_U32) {
                pf_w1 = ld_u32_safe(p + (w_col + 16) * 4);
            } else if (w_col == 15) {
                pf_w1 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + FULL_U32 * 4)));
            }
        }
    };
    auto commit_w = [&](int slot) {
        sw[slot][w_row][w_col] = pf_w0;
        if (w_col + 16 < FULL_U32) {
            sw[slot][w_row][w_col + 16] = pf_w1;
        } else if (w_col == 15) {
            sw[slot][w_row][FULL_U32] = pf_w1;
        }
    };
    auto stage_act = [&](int chunk, int slot) {
        if (tid < BN * 8) {
            const int tk = tid >> 3;
            const int b = tid & 7;
            if (tk < T) {
                const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
                u.act.dx[slot][tk][b] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                dst4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.act.dx[slot][tk][b] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    prefetch_w(0);
    commit_w(0);
    stage_act(0, 0);
    __syncthreads();

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int b = warp;
    const int p_lo = tig >> 1;
    const int s_sh = 4 * (tig & 1);

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1;
        const int next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_w(chunk + 1);
            stage_act(chunk + 1, next_slot);
        }

        const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][g]);
        const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][g + 8]);
        float dw0 = 0.0f, dw1 = 0.0f;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;

        if constexpr (GTYPE == 18) {
            const float d0_all = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
            const float d1_all = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
            const uint32_t aux0 = v0 ? smem_u32_a2(blk0 + 66 + 4 * b) : 0u;
            const uint32_t aux1 = v1 ? smem_u32_a2(blk1 + 66 + 4 * b) : 0u;
            dw0 = v0 ? (d0_all * static_cast<float>(2u * (aux0 >> 28) + 1u)) : 0.0f;
            dw1 = v1 ? (d1_all * static_cast<float>(2u * (aux1 >> 28) + 1u)) : 0.0f;
            a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig]],
                                      strata::nemochonk::iq::c_ksigns_iq2xs[(aux0 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
            a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig]],
                                      strata::nemochonk::iq::c_ksigns_iq2xs[(aux0 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
            a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig]],
                                      strata::nemochonk::iq::c_ksigns_iq2xs[(aux1 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
            a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig]],
                                      strata::nemochonk::iq::c_ksigns_iq2xs[(aux1 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
        } else {
            const float d0_all = v0 ? smem_f16_a2(blk0) : 0.0f;
            const float d1_all = v1 ? smem_f16_a2(blk1) : 0.0f;
            const uint32_t ls0 = v0 ? (1u + 2u * ((blk0[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
            const uint32_t ls1 = v1 ? (1u + 2u * ((blk1[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
            dw0 = d0_all * static_cast<float>(ls0);
            dw1 = d1_all * static_cast<float>(ls1);
            const uint32_t qh0 = v0 ? static_cast<uint32_t>(blk0[66 + b]) : 0u;
            const uint32_t qh1 = v1 ? static_cast<uint32_t>(blk1[66 + b]) : 0u;
            a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig] | (((qh0 >> tig) & 1u) << 8)],
                                      blk0[74 + 4 * b + p_lo] >> s_sh) : 0u;
            a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig] | (((qh0 >> (4 + tig)) & 1u) << 8)],
                                      blk0[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
            a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig] | (((qh1 >> tig) & 1u) << 8)],
                                      blk1[74 + 4 * b + p_lo] >> s_sh) : 0u;
            a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig] | (((qh1 >> (4 + tig)) & 1u) << 8)],
                                      blk1[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
        }

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            acc[nt][0] = fmaf(dw0 * u.act.dx[slot][t0][b], static_cast<float>(d[0]), acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * u.act.dx[slot][t1][b], static_cast<float>(d[1]), acc[nt][1]);
            acc[nt][2] = fmaf(dw1 * u.act.dx[slot][t0][b], static_cast<float>(d[2]), acc[nt][2]);
            acc[nt][3] = fmaf(dw1 * u.act.dx[slot][t1][b], static_cast<float>(d[3]), acc[nt][3]);
        }

        if (chunk + 1 < chunks) {
            commit_w(next_slot);
            __syncthreads();
        }
    }
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[warp][t0][g] = acc[nt][0];
        u.red[warp][t1][g] = acc[nt][1];
        u.red[warp][t0][8 + g] = acc[nt][2];
        u.red[warp][t1][8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum += u.red[k][tk][lr];
            y[static_cast<size_t>(tk) * n_out + row] = sum;
        }
    }
#endif
}

inline bool launch_tc16_q4k(const void* weights, const void* x_q8_1, float* y,
                            int K, int N, int T, cudaStream_t s) {
    if ((K & 255) != 0 || (reinterpret_cast<uintptr_t>(weights) & 15u) != 0) return false;
    const unsigned grid = static_cast<unsigned>((N + 15) / 16);
    if (T <= 8) {
        k_tc16_q4k_cpasync<1><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(weights), static_cast<const Q81Block*>(x_q8_1), y, K, N, T);
    } else if (T <= 16) {
        k_tc16_q4k_cpasync<2><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(weights), static_cast<const Q81Block*>(x_q8_1), y, K, N, T);
    } else {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_tc16_iq3(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                            int K, int N, int T, cudaStream_t s) {
    if ((K & 255) != 0 || (ggml_type != 18 && ggml_type != 21)) return false;
    const unsigned grid = static_cast<unsigned>((N + 15) / 16);
    if (ggml_type == 18) {
        if (T <= 8) k_tc16_iq3_2stage<18, 1><<<grid, 256, 0, s>>>(static_cast<const uint8_t*>(weights), static_cast<const Q81Block*>(x_q8_1), y, K, N, T);
        else if (T <= 16) k_tc16_iq3_2stage<18, 2><<<grid, 256, 0, s>>>(static_cast<const uint8_t*>(weights), static_cast<const Q81Block*>(x_q8_1), y, K, N, T);
        else return false;
    } else {
        if (T <= 8) k_tc16_iq3_2stage<21, 1><<<grid, 256, 0, s>>>(static_cast<const uint8_t*>(weights), static_cast<const Q81Block*>(x_q8_1), y, K, N, T);
        else if (T <= 16) k_tc16_iq3_2stage<21, 2><<<grid, 256, 0, s>>>(static_cast<const uint8_t*>(weights), static_cast<const Q81Block*>(x_q8_1), y, K, N, T);
        else return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

// 2-stage cp.async double-buffered SMEM Q5_K (176B) INT8 Tensor Core kernel for T <= 16.
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q5k_cpasync(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 176u;

    __shared__ alignas(16) uint8_t sw[2][16][176];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][256];
            float dx[2][BN][8];
            float xs[2][BN][8];
        } act;
        float red[8][BN][16];
    } u;

    const int w_row = tid >> 4;  // 0..15
    const int w_seg = tid & 15;  // 0..15 (0..10 used for 176B)
    const bool w_ok = (w_seg < 11) && ((m0 + w_row) < n_out);
    const uint8_t* const w_base = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes + static_cast<size_t>(w_seg) * 16u;
    const int w_z = w_ok ? 16 : 0;

    auto stage_chunk = [&](int chunk, int slot) {
        if (w_seg < 11) {
            const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][w_row][w_seg * 16]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(smem), "l"(w_base + static_cast<size_t>(chunk) * 176u), "r"(w_z) : "memory");
        }
        if (tid < BN * 8) {
            const int tk = tid >> 3;
            const int b = tid & 7;
            if (tk < T) {
                const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
                const float dx = __low2float(blk.ds);
                u.act.dx[slot][tk][b] = dx;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = s32[0], x1 = s32[1], x2 = s32[2], x3 = s32[3];
                const uint32_t x4 = s32[4], x5 = s32[5], x6 = s32[6], x7 = s32[7];
                int qsum = __dp4a(0x01010101, static_cast<int>(x0), 0);
                qsum = __dp4a(0x01010101, static_cast<int>(x1), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x2), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x3), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x4), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x5), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x6), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x7), qsum);
                u.act.xs[slot][tk][b] = dx * static_cast<float>(qsum);
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                u.act.dx[slot][tk][b] = 0.0f;
                u.act.xs[slot][tk][b] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    stage_chunk(0, 0);
    if (chunks > 1) stage_chunk(1, 1);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int b = warp;
    const int j = b >> 1;
    const int hi = b & 1;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        const int slot = chunk & 1;
        const uint8_t* blk0 = sw[slot][g];
        const uint8_t* blk1 = sw[slot][g + 8];
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
        float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
        if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
        if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
        const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
        const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;

        const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 48 + 32 * j + tig * 4) : 0u;
        const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 48 + 32 * j + 16 + tig * 4) : 0u;
        const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 48 + 32 * j + tig * 4) : 0u;
        const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 48 + 32 * j + 16 + tig * 4) : 0u;
        const uint32_t qh0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + tig * 4) : 0u;
        const uint32_t qh0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 16 + tig * 4) : 0u;
        const uint32_t qh1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + tig * 4) : 0u;
        const uint32_t qh1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 16 + tig * 4) : 0u;

        const uint32_t a0 = (hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu)) | (((qh0_lo >> b) & 0x01010101u) << 4);
        const uint32_t a2 = (hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu)) | (((qh0_hi >> b) & 0x01010101u) << 4);
        const uint32_t a1 = (hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu)) | (((qh1_lo >> b) & 0x01010101u) << 4);
        const uint32_t a3 = (hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu)) | (((qh1_hi >> b) & 0x01010101u) << 4);

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            acc[nt][0] = fmaf(ds0 * u.act.dx[slot][t0][b], static_cast<float>(d[0]), fmaf(-ms0, u.act.xs[slot][t0][b], acc[nt][0]));
            acc[nt][1] = fmaf(ds0 * u.act.dx[slot][t1][b], static_cast<float>(d[1]), fmaf(-ms0, u.act.xs[slot][t1][b], acc[nt][1]));
            acc[nt][2] = fmaf(ds1 * u.act.dx[slot][t0][b], static_cast<float>(d[2]), fmaf(-ms1, u.act.xs[slot][t0][b], acc[nt][2]));
            acc[nt][3] = fmaf(ds1 * u.act.dx[slot][t1][b], static_cast<float>(d[3]), fmaf(-ms1, u.act.xs[slot][t1][b], acc[nt][3]));
        }
        __syncthreads();
        if (chunk + 2 < chunks) stage_chunk(chunk + 2, slot);
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[warp][t0][g] = acc[nt][0];
        u.red[warp][t1][g] = acc[nt][1];
        u.red[warp][t0][8 + g] = acc[nt][2];
        u.red[warp][t1][8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum += u.red[k][tk][lr];
            y[static_cast<size_t>(tk) * n_out + row] = sum;
        }
    }
#endif
}

// 2-stage SMEM IQ2_S (22, 82B) INT8 Tensor Core kernel for T <= 16 (uses mma.m16n8k16 for 16-elem sub-scales).
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq2s_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 82;
    constexpr int FULL_U32 = 20;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

    __shared__ alignas(16) uint32_t sw[2][16][22];
    __shared__ alignas(16) uint64_t s_grid[1024];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][256];
            float dx[2][BN][8];
        } act;
        float red[8][BN][16];
    } u;

    for (int i = tid; i < 1024; i += 256) s_grid[i] = strata::nemochonk::iq::c_iq2s_grid[i];

    const int w_row = tid >> 4;
    const int w_col = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const uint8_t* const row_ptr = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes;

    auto ld_u32_safe = [](const uint8_t* p) -> uint32_t {
        if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) return __ldg(reinterpret_cast<const uint32_t*>(p));
        const auto* p16 = reinterpret_cast<const uint16_t*>(p);
        return static_cast<uint32_t>(__ldg(p16)) | (static_cast<uint32_t>(__ldg(p16 + 1)) << 16);
    };

    uint32_t pf_w0 = 0u, pf_w1 = 0u;
    auto prefetch_w = [&](int chunk) {
        if (w_ok) {
            const uint8_t* p = row_ptr + static_cast<size_t>(chunk) * CHUNK_BYTES;
            pf_w0 = ld_u32_safe(p + w_col * 4);
            if (w_col + 16 < FULL_U32) pf_w1 = ld_u32_safe(p + (w_col + 16) * 4);
            else if (w_col == 15) pf_w1 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + FULL_U32 * 4)));
        }
    };
    auto commit_w = [&](int slot) {
        sw[slot][w_row][w_col] = pf_w0;
        if (w_col + 16 < FULL_U32) sw[slot][w_row][w_col + 16] = pf_w1;
        else if (w_col == 15) sw[slot][w_row][FULL_U32] = pf_w1;
    };
    auto stage_act = [&](int chunk, int slot) {
        if (tid < BN * 8) {
            const int tk = tid >> 3;
            const int b = tid & 7;
            if (tk < T) {
                const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
                u.act.dx[slot][tk][b] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                dst4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.act.dx[slot][tk][b] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    prefetch_w(0);
    commit_w(0);
    stage_act(0, 0);
    __syncthreads();

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int b = warp;
    const int l_lo = tig >> 1; // 0..1 (half of the 16-elem sub-block)
    const int half_word = tig & 1; // 0=lo32, 1=hi32 of uint64_t grid

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1;
        const int next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_w(chunk + 1);
            stage_act(chunk + 1, next_slot);
        }

        const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][g]);
        const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][g + 8]);
        const float d0_all = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
        const float d1_all = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
        const uint8_t scb0 = v0 ? blk0[74 + b] : 0u;
        const uint8_t scb1 = v1 ? blk1[74 + b] : 0u;
        const uint8_t qh0 = v0 ? blk0[66 + b] : 0u;
        const uint8_t qh1 = v1 ? blk1[66 + b] : 0u;

#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            const int l = h16 * 2 + l_lo; // 0..3
            const float dw0 = v0 ? (d0_all * (0.5f + static_cast<float>(h16 ? (scb0 >> 4) : (scb0 & 0xFu)))) : 0.0f;
            const float dw1 = v1 ? (d1_all * (0.5f + static_cast<float>(h16 ? (scb1 >> 4) : (scb1 & 0xFu)))) : 0.0f;
            const uint64_t g0 = v0 ? s_grid[static_cast<uint32_t>(blk0[2 + 4 * b + l]) | ((static_cast<uint32_t>(qh0 >> (2 * l)) & 3u) << 8)] : 0ULL;
            const uint64_t g1 = v1 ? s_grid[static_cast<uint32_t>(blk1[2 + 4 * b + l]) | ((static_cast<uint32_t>(qh1 >> (2 * l)) & 3u) << 8)] : 0ULL;
            const uint8_t sb0 = v0 ? blk0[34 + 4 * b + l] : 0u;
            const uint8_t sb1 = v1 ? blk1[34 + 4 * b + l] : 0u;
            const uint32_t a0 = v0 ? apply_sign_nib4(static_cast<uint32_t>(half_word ? (g0 >> 32) : g0), half_word ? (sb0 >> 4) : (sb0 & 0xFu)) : 0u;
            const uint32_t a1 = v1 ? apply_sign_nib4(static_cast<uint32_t>(half_word ? (g1 >> 32) : g1), half_word ? (sb1 >> 4) : (sb1 & 0xFu)) : 0u;

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + h16 * 16 + tig * 4]);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(d, a0, a1, b0);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * u.act.dx[slot][t0][b], static_cast<float>(d[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * u.act.dx[slot][t1][b], static_cast<float>(d[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * u.act.dx[slot][t0][b], static_cast<float>(d[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * u.act.dx[slot][t1][b], static_cast<float>(d[3]), acc[nt][3]);
            }
        }

        if (chunk + 1 < chunks) {
            commit_w(next_slot);
            __syncthreads();
        }
    }
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[warp][t0][g] = acc[nt][0];
        u.red[warp][t1][g] = acc[nt][1];
        u.red[warp][t0][8 + g] = acc[nt][2];
        u.red[warp][t1][8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum += u.red[k][tk][lr];
            y[static_cast<size_t>(tk) * n_out + row] = sum;
        }
    }
#endif
}

inline bool launch_tc16_q5k(const void* weights, const void* x_q8_1, float* y,
                            int K, int N, int T, cudaStream_t s) {
    if ((K & 255) != 0 || (reinterpret_cast<uintptr_t>(weights) & 15u) != 0) return false;
    const unsigned grid = static_cast<unsigned>((N + 15) / 16);
    if (T <= 8) k_tc16_q5k_cpasync<1><<<grid, 256, 0, s>>>(static_cast<const uint8_t*>(weights), static_cast<const Q81Block*>(x_q8_1), y, K, N, T);
    else if (T <= 16) k_tc16_q5k_cpasync<2><<<grid, 256, 0, s>>>(static_cast<const uint8_t*>(weights), static_cast<const Q81Block*>(x_q8_1), y, K, N, T);
    else return false;
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_tc16_iq2s(const void* weights, const void* x_q8_1, float* y,
                             int K, int N, int T, cudaStream_t s) {
    if ((K & 255) != 0) return false;
    const unsigned grid = static_cast<unsigned>((N + 15) / 16);
    if (T <= 8) k_tc16_iq2s_2stage<1><<<grid, 256, 0, s>>>(static_cast<const uint8_t*>(weights), static_cast<const Q81Block*>(x_q8_1), y, K, N, T);
    else if (T <= 16) k_tc16_iq2s_2stage<2><<<grid, 256, 0, s>>>(static_cast<const uint8_t*>(weights), static_cast<const Q81Block*>(x_q8_1), y, K, N, T);
    else return false;
    return cudaGetLastError() == cudaSuccess;
}

// Coalesced cp.async BM=32, BN=64 prefill kernel for Q4_K (T > 16).
__global__ void __launch_bounds__(256) k_tc_prefill_q4k_cpasync(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int T, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 32;
    constexpr int BN = 64;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;  // 0..1 (16 rows each)
    const int wn = warp & 3;   // 0..3 (16 tokens each -> NTILES=2)
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    if (n0 >= T || m0 >= N) return;

    const int r0 = m0 + wm * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < N;
    const bool v1 = r1 < N;

    const int chunks = K >> 8;
    const int nb32 = K >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;

    __shared__ alignas(16) uint8_t sw[2][BM][144];
    __shared__ alignas(16) int8_t s_xq[BN * 256];
    __shared__ float s_dx[BN * 8];
    __shared__ float s_xs[BN * 8];

    // 256 threads load 32 rows x 9 uint4s = 288 segments (1.125 per thread)
    const int w_row0 = tid >> 4;        // 0..15
    const int w_seg0 = tid & 15;        // 0..15
    const int w_row1 = 16 + w_row0;     // 16..31
    const bool w_ok0 = (w_seg0 < 9) && ((m0 + w_row0) < N);
    const bool w_ok1 = (w_seg0 < 9) && ((m0 + w_row1) < N);
    const uint8_t* const wb0 = weights + static_cast<size_t>(w_ok0 ? (m0 + w_row0) : 0) * rbytes + static_cast<size_t>(w_seg0) * 16u;
    const uint8_t* const wb1 = weights + static_cast<size_t>(w_ok1 ? (m0 + w_row1) : 0) * rbytes + static_cast<size_t>(w_seg0) * 16u;

    auto stage_w = [&](int chunk, int slot) {
        if (w_seg0 < 9) {
            const size_t off = static_cast<size_t>(chunk) * 144u;
            const unsigned s0 = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][w_row0][w_seg0 * 16]));
            const unsigned s1 = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][w_row1][w_seg0 * 16]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s0), "l"(wb0 + off), "r"(w_ok0 ? 16 : 0) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s1), "l"(wb1 + off), "r"(w_ok1 ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    stage_w(0, 0);

    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

    const int tok_base = wn * 16;
    const int8_t* my_xq = s_xq + tok_base * 256;
    const float* my_dx = s_dx + tok_base * 8;
    const float* my_xs = s_xs + tok_base * 8;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            const int tg = n0 + tk;
            if (tg < T) {
                const Q81Block& blk = xq[static_cast<size_t>(tg) * nb32 + chunk * 8 + b];
                const float dx = __low2float(blk.ds);
                s_dx[idx] = dx;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = s32[0], x1 = s32[1], x2 = s32[2], x3 = s32[3];
                const uint32_t x4 = s32[4], x5 = s32[5], x6 = s32[6], x7 = s32[7];
                int qsum = __dp4a(0x01010101, static_cast<int>(x0), 0);
                qsum = __dp4a(0x01010101, static_cast<int>(x1), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x2), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x3), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x4), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x5), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x6), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x7), qsum);
                s_xs[idx] = dx * static_cast<float>(qsum);
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                s_dx[idx] = 0.0f;
                s_xs[idx] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        const int slot = chunk & 1;
        if (chunk + 1 < chunks) stage_w(chunk + 1, slot ^ 1);

        const uint8_t* blk0 = sw[slot][wm * 16 + g];
        const uint8_t* blk1 = sw[slot][wm * 16 + 8 + g];
        const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
        const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
        const float d0 = __low2float(dm0), m0f = __high2float(dm0);
        const float d1 = __low2float(dm1), m1f = __high2float(dm1);

#pragma unroll
        for (int b = 0; b < 8; ++b) {
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
            if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
            const float ds0 = d0 * s0, ms0 = m0f * mn0;
            const float ds1 = d1 * s1, ms1 = m1f * mn1;
            const int j = b >> 1, hi = b & 1;
            const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
            const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
            const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
            const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);

#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(ds0 * my_dx[t0 * 8 + b], static_cast<float>(d[0]), fmaf(-ms0, my_xs[t0 * 8 + b], acc[nt][0]));
                acc[nt][1] = fmaf(ds0 * my_dx[t1 * 8 + b], static_cast<float>(d[1]), fmaf(-ms0, my_xs[t1 * 8 + b], acc[nt][1]));
                acc[nt][2] = fmaf(ds1 * my_dx[t0 * 8 + b], static_cast<float>(d[2]), fmaf(-ms1, my_xs[t0 * 8 + b], acc[nt][2]));
                acc[nt][3] = fmaf(ds1 * my_dx[t1 * 8 + b], static_cast<float>(d[3]), fmaf(-ms1, my_xs[t1 * 8 + b], acc[nt][3]));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int t0 = n0 + tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        if (v0 && t0 < T) y[static_cast<size_t>(t0) * N + r0] = acc[nt][0];
        if (v0 && t1 < T) y[static_cast<size_t>(t1) * N + r0] = acc[nt][1];
        if (v1 && t0 < T) y[static_cast<size_t>(t0) * N + r1] = acc[nt][2];
        if (v1 && t1 < T) y[static_cast<size_t>(t1) * N + r1] = acc[nt][3];
    }
#endif
}

// Coalesced SMEM BM=32, BN=64 prefill kernel for IQ3_XXS (18) and IQ3_S (21) (T > 16).
template <int GTYPE>
__global__ void __launch_bounds__(256) k_tc_prefill_iq3_smem(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int T, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(GTYPE == 18 || GTYPE == 21, "IQ3_XXS (18) or IQ3_S (21)");
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int CHUNK_BYTES = (GTYPE == 18) ? 98 : 110;
    constexpr int FULL_U32 = CHUNK_BYTES >> 2;
    constexpr int GRID_U32 = (GTYPE == 18) ? 256 : 512;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;  // 0..1
    const int wn = warp & 3;   // 0..3
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int m0 = static_cast<int>(blockIdx.y) * BM;
    if (n0 >= T || m0 >= N) return;

    const int r0 = m0 + wm * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < N;
    const bool v1 = r1 < N;

    const int chunks = K >> 8;
    const int nb32 = K >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

    __shared__ alignas(16) uint32_t sw[BM][28];
    __shared__ alignas(16) uint32_t s_grid[GRID_U32];
    __shared__ alignas(16) int8_t s_xq[BN * 256];
    __shared__ float s_dx[BN * 8];

    if constexpr (GTYPE == 18) {
        for (int i = tid; i < 256; i += 256) s_grid[i] = strata::nemochonk::iq::c_iq3xxs_grid[i];
    } else {
        for (int i = tid; i < 512; i += 256) s_grid[i] = strata::nemochonk::iq::c_iq3s_grid[i];
    }

    auto ld_u32_safe = [](const uint8_t* p) -> uint32_t {
        if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
            return __ldg(reinterpret_cast<const uint32_t*>(p));
        }
        const auto* p16 = reinterpret_cast<const uint16_t*>(p);
        return static_cast<uint32_t>(__ldg(p16)) | (static_cast<uint32_t>(__ldg(p16 + 1)) << 16);
    };

    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

    const int tok_base = wn * 16;
    const int8_t* my_xq = s_xq + tok_base * 256;
    const float* my_dx = s_dx + tok_base * 8;
    const int p_lo = tig >> 1;
    const int s_sh = 4 * (tig & 1);

    for (int chunk = 0; chunk < chunks; ++chunk) {
        // 8 warps cooperatively load 32 rows (4 rows/warp, 100% coalesced within each row)
        for (int rr = 0; rr < 4; ++rr) {
            const int lr = warp * 4 + rr;
            if (m0 + lr < N) {
                const uint8_t* p = weights + static_cast<size_t>(m0 + lr) * rbytes + static_cast<size_t>(chunk) * CHUNK_BYTES;
                if (lane < FULL_U32) sw[lr][lane] = ld_u32_safe(p + lane * 4);
                if (lane == 0) sw[lr][FULL_U32] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + FULL_U32 * 4)));
            }
        }
        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            const int tg = n0 + tk;
            if (tg < T) {
                const Q81Block& blk = xq[static_cast<size_t>(tg) * nb32 + chunk * 8 + b];
                s_dx[idx] = __low2float(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                dst4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                s_dx[idx] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[wm * 16 + g]);
        const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[wm * 16 + 8 + g]);
        const float d0_all = v0 ? (smem_f16_a2(blk0) * ((GTYPE == 18) ? 0.25f : 1.0f)) : 0.0f;
        const float d1_all = v1 ? (smem_f16_a2(blk1) * ((GTYPE == 18) ? 0.25f : 1.0f)) : 0.0f;

#pragma unroll
        for (int b = 0; b < 8; ++b) {
            float dw0 = 0.0f, dw1 = 0.0f;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if constexpr (GTYPE == 18) {
                const uint32_t aux0 = v0 ? smem_u32_a2(blk0 + 66 + 4 * b) : 0u;
                const uint32_t aux1 = v1 ? smem_u32_a2(blk1 + 66 + 4 * b) : 0u;
                dw0 = v0 ? (d0_all * static_cast<float>(2u * (aux0 >> 28) + 1u)) : 0.0f;
                dw1 = v1 ? (d1_all * static_cast<float>(2u * (aux1 >> 28) + 1u)) : 0.0f;
                a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig]],
                                          strata::nemochonk::iq::c_ksigns_iq2xs[(aux0 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
                a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig]],
                                          strata::nemochonk::iq::c_ksigns_iq2xs[(aux0 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
                a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig]],
                                          strata::nemochonk::iq::c_ksigns_iq2xs[(aux1 >> (7 * p_lo)) & 127u] >> s_sh) : 0u;
                a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig]],
                                          strata::nemochonk::iq::c_ksigns_iq2xs[(aux1 >> (7 * (2 + p_lo))) & 127u] >> s_sh) : 0u;
            } else {
                const uint32_t ls0 = v0 ? (1u + 2u * ((blk0[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                const uint32_t ls1 = v1 ? (1u + 2u * ((blk1[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                dw0 = d0_all * static_cast<float>(ls0);
                dw1 = d1_all * static_cast<float>(ls1);
                const uint32_t qh0 = v0 ? static_cast<uint32_t>(blk0[66 + b]) : 0u;
                const uint32_t qh1 = v1 ? static_cast<uint32_t>(blk1[66 + b]) : 0u;
                a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig] | (((qh0 >> tig) & 1u) << 8)],
                                          blk0[74 + 4 * b + p_lo] >> s_sh) : 0u;
                a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig] | (((qh0 >> (4 + tig)) & 1u) << 8)],
                                          blk0[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
                a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig] | (((qh1 >> tig) & 1u) << 8)],
                                          blk1[74 + 4 * b + p_lo] >> s_sh) : 0u;
                a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig] | (((qh1 >> (4 + tig)) & 1u) << 8)],
                                          blk1[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + tig * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig;
                const int t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], static_cast<float>(d[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], static_cast<float>(d[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], static_cast<float>(d[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], static_cast<float>(d[3]), acc[nt][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int t0 = n0 + tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        if (v0 && t0 < T) y[static_cast<size_t>(t0) * N + r0] = acc[nt][0];
        if (v0 && t1 < T) y[static_cast<size_t>(t1) * N + r0] = acc[nt][1];
        if (v1 && t0 < T) y[static_cast<size_t>(t0) * N + r1] = acc[nt][2];
        if (v1 && t1 < T) y[static_cast<size_t>(t1) * N + r1] = acc[nt][3];
    }
#endif
}

inline bool launch_tc_prefill_smem(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                                   int T, int N, int K, cudaStream_t s) {
    if ((K & 255) != 0) return false;
    const dim3 grid(static_cast<unsigned>((T + 63) / 64), static_cast<unsigned>((N + 31) / 32));
    if (ggml_type == 12 && (reinterpret_cast<uintptr_t>(weights) & 15u) == 0) {
        k_tc_prefill_q4k_cpasync<<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(weights), static_cast<const Q81Block*>(x_q8_1), y, T, N, K);
        return cudaGetLastError() == cudaSuccess;
    }
    if (ggml_type == 18) {
        k_tc_prefill_iq3_smem<18><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(weights), static_cast<const Q81Block*>(x_q8_1), y, T, N, K);
        return cudaGetLastError() == cudaSuccess;
    }
    if (ggml_type == 21) {
        k_tc_prefill_iq3_smem<21><<<grid, 256, 0, s>>>(
            static_cast<const uint8_t*>(weights), static_cast<const Q81Block*>(x_q8_1), y, T, N, K);
        return cudaGetLastError() == cudaSuccess;
    }
    return false;
}

__global__ void k_f32_to_fp8(const float* __restrict__ in, __nv_fp8_e4m3* __restrict__ out, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __nv_fp8_e4m3(in[i]);
}

inline bool fp8_lt_gemm(cublasLtHandle_t lt, void* ws_buf, size_t ws_bytes,
                        const __nv_fp8_e4m3* W_fp8, const __nv_fp8_e4m3* A_fp8,
                        float* Y_f32, int T, int N, int K, cudaStream_t s) {
    struct CachedPlan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lW = nullptr, lA = nullptr, lY = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool ok = false;
    };
    struct Key {
        uintptr_t lt;
        int T, N, K;
        bool operator==(const Key& o) const noexcept {
            return lt == o.lt && T == o.T && N == o.N && K == o.K;
        }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            return (k.lt * 1315423911u) ^ (static_cast<size_t>(k.T) << 32) ^
                   (static_cast<size_t>(k.N) << 16) ^ static_cast<size_t>(k.K);
        }
    };
    static thread_local std::unordered_map<Key, CachedPlan, KeyHash> cache;
    const Key key{reinterpret_cast<uintptr_t>(lt), T, N, K};
    auto it = cache.find(key);
    if (it == cache.end()) {
        CachedPlan plan;
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        if (cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatrixLayoutCreate(&plan.lW, CUDA_R_8F_E4M3, K, N, K);
            cublasLtMatrixLayoutCreate(&plan.lA, CUDA_R_8F_E4M3, K, T, K);
            cublasLtMatrixLayoutCreate(&plan.lY, CUDA_R_32F, N, T, N);
            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulPreferenceCreate(&pref);
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
            cublasLtMatmulHeuristicResult_t heur{};
            int returned = 0;
            if (cublasLtMatmulAlgoGetHeuristic(lt, plan.desc, plan.lW, plan.lA, plan.lY, plan.lY,
                                              pref, 1, &heur, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0) {
                plan.algo = heur.algo;
                plan.ok = true;
            }
            cublasLtMatmulPreferenceDestroy(pref);
        }
        it = cache.emplace(key, plan).first;
    }
    const CachedPlan& plan = it->second;
    if (!plan.ok) return false;
    const float alpha = 1.0f / 32.0f;
    const float beta = 0.0f;
    return cublasLtMatmul(lt, plan.desc, &alpha, W_fp8, plan.lW, A_fp8, plan.lA, &beta,
                          Y_f32, plan.lY, Y_f32, plan.lY, &plan.algo, ws_buf, ws_bytes, s) == CUBLAS_STATUS_SUCCESS;
}

} // namespace strata::glimmer::tc16
