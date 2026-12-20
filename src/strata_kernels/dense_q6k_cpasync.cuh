// src/kernels/cuda/dense_q6k_cpasync.cuh - Double-buffered 128-bit cp.async.cg Q6_K INT8 Tensor Core GEMM (sm_80+).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Included inside namespace strata::kernels in dense_i8_tc.cu.
// Eliminates the uncoalesced scalar ld32_b2/LDG.U16 global loads of Q6_K (210 B/superblock, 2 mod 4 on odd chunks)
// by double-buffering 16-byte-aligned 224 B (14 x 16 B) weight slabs per row via L2-coherent cp.async.cg.shared.global
// (LDGSTS.E.BYPASS.128) with exact zero-OOB boundary fixup for tensor head/tail edges, pipelined across mma.m16n8k16.
// Every instantiation fits strictly within <= 32 KiB SMEM (<= 32768 B incl. runtime overhead -> 3-6 CTAs/SM on sm_120,
// zero SMEM carveout bucket cliff, 0 B STACK/LOCAL spills):
//   - dense_i8_tc_q6k_bm16_cpasync_kernel<KW, TW, NTILES>: BM=16, 256 threads (T<=8..32 small/med N, T<=64 N<4096).
//   - dense_i8_tc_q6k_wide_cpasync_kernel<4, 1>:           BM=32, MW=2 x TW=4 = 8 warps (ZERO KW reduction!),
//     covering large-N decode T=17..32 N>=16384 (24 KiB SMEM -> 4 CTAs/SM).
//   - dense_i8_tc_q6k_bm64_cpasync_kernel:                 BM=64, BN=64, MW=4 x TW=2 = 8 warps (ZERO KW reduction!),
//     covering large-N decode T=33..64 N>=4096 (incl. output.weight 248320) and prompt prefill (32 KiB SMEM, 0-bank-conflict XOR-swizzled s_xq).

#pragma once

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

// Evaluate Q6_K superblock rows (lr0, lr1) across n in [n_lo .. n_hi) with 4x qh/ql reuse per n.
template <int NTILES>
__device__ __forceinline__ void eval_q6k_smem_nrange(
    const uint8_t* blk0, const uint8_t* blk1, bool v0, bool v1,
    const int8_t* s_xq, const __half* s_dx, int tok_base, int n_lo, int n_hi, int g, int tig, float (&acc)[NTILES][4]) {
    const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 208) : 0.0f;
    const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 208) : 0.0f;
    const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
    const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);

#pragma unroll 1
    for (int n = n_lo; n < n_hi; ++n) {
#pragma unroll 1
        for (int half16 = 0; half16 < 2; ++half16) {
            const int l0 = half16 * 16;
            const uint32_t qh0 = v0 ? smem_ld32_b2(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
            const uint32_t qh1 = v1 ? smem_ld32_b2(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
            const uint32_t ql0_a = v0 ? smem_ld32_b2(blk0 + 64 * n + l0 + tig * 4) : 0u;
            const uint32_t ql0_b = v0 ? smem_ld32_b2(blk0 + 64 * n + 32 + l0 + tig * 4) : 0u;
            const uint32_t ql1_a = v1 ? smem_ld32_b2(blk1 + 64 * n + l0 + tig * 4) : 0u;
            const uint32_t ql1_b = v1 ? smem_ld32_b2(blk1 + 64 * n + 32 + l0 + tig * 4) : 0u;

#pragma unroll
            for (int qid = 0; qid < 4; ++qid) {
                const int b = 4 * n + qid;
                const int sub = 2 * b + half16;
                const float dw0 = v0 ? (d0_all * (float) sc0_p[sub]) : 0.0f;
                const float dw1 = v1 ? (d1_all * (float) sc1_p[sub]) : 0.0f;

                const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);

#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = tok_base + nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + l0 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k16(d, a0, a1, b0);
                    const int t0 = tok_base + nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const float dx0 = __half2float(s_dx[t0 * 8 + b]);
                    const float dx1 = __half2float(s_dx[t1 * 8 + b]);
                    acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
                }
            }
        }
    }
}

// Single sub-block b in 0..7 evaluator for KW=8 warps.
template <int NTILES>
__device__ __forceinline__ void eval_q6k_smem_one_b(
    const uint8_t* blk0, const uint8_t* blk1, bool v0, bool v1,
    const int8_t* s_xq, const __half* s_dx, int tok_base, int b, int g, int tig, float (&acc)[NTILES][4]) {
    const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 208) : 0.0f;
    const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 208) : 0.0f;
    const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
    const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);
    const int n = b >> 2;
    const int qid = b & 3;
    const int ql_off = 64 * n + ((qid & 1) ? 32 : 0);

#pragma unroll
    for (int half16 = 0; half16 < 2; ++half16) {
        const int l0 = half16 * 16;
        const int sub = 2 * b + half16;
        const float dw0 = v0 ? (d0_all * (float) sc0_p[sub]) : 0.0f;
        const float dw1 = v1 ? (d1_all * (float) sc1_p[sub]) : 0.0f;
        const uint32_t qh0 = v0 ? smem_ld32_b2(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
        const uint32_t qh1 = v1 ? smem_ld32_b2(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
        const uint32_t src0 = v0 ? smem_ld32_b2(blk0 + ql_off + l0 + tig * 4) : 0u;
        const uint32_t src1 = v1 ? smem_ld32_b2(blk1 + ql_off + l0 + tig * 4) : 0u;
        const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
        const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
        const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
        const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = tok_base + nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + l0 + tig * 4);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k16(d, a0, a1, b0);
            const int t0 = tok_base + nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            const float dx0 = __half2float(s_dx[t0 * 8 + b]);
            const float dx1 = __half2float(s_dx[t1 * 8 + b]);
            acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
            acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
            acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
        }
    }
}

// Stage BN*8 Q81Blocks (single K=256 chunk) from L2-resident xq into compact s_xq[BN*256] + s_dx[BN*8] (no /18 div!).
template <int BN>
__device__ __forceinline__ void load_q81_chunk_to_smem(
    const Q81Block* __restrict__ xq, int8_t* s_xq, __half* s_dx,
    int64_t n0, int64_t T, int nb32, int k_blk0, int tid) {
    for (int idx = tid; idx < BN * 8; idx += 256) {
        const int tk = idx >> 3;
        const int b = idx & 7;
        const int64_t t_glob = n0 + tk;
        uint4* d4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
        if (t_glob < T) {
            const Q81Block& blk = xq[(size_t) t_glob * (size_t) nb32 + (size_t) (k_blk0 + b)];
            s_dx[idx] = __low2half(blk.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
            d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
        } else {
            s_dx[idx] = __ushort_as_half(0u);
            d4[0] = make_uint4(0u, 0u, 0u, 0u);
            d4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

#endif  // !__HIPCC__ && __CUDA_ARCH__ >= 800

// ---- BM=16 Double-Buffered Weight cp.async.cg Q6_K Decode Kernel (T=1..64, 256 threads) ----
// Total static SMEM (+1 KiB runtime <= 32 KiB on every config -> 4-6 CTAs/SM, 0 SMEM bucket cliff):
//   - <8, 1, 1> (BN=8):  7168 + 4096  = 11264 B (12 KiB -> 6 CTAs/SM)
//   - <8, 1, 2> (BN=16): 7168 + 8192  = 15360 B (16 KiB -> 6 CTAs/SM)
//   - <8, 1, 3> (BN=24): 7168 + 12288 = 19456 B (20 KiB -> 4 CTAs/SM)
//   - <8, 1, 4> (BN=32): 7168 + 16384 = 23552 B (24 KiB -> 4 CTAs/SM)
//   - <2, 4, 2> (BN=64): 7168 + 17408 = 24576 B (25 KiB -> 4 CTAs/SM)
template <int KW, int TW, int NTILES>
__global__ void __launch_bounds__(256) dense_i8_tc_q6k_bm16_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(KW * TW == 8, "8 warps per CTA");
    static_assert(KW == 8 || KW == 2, "KW must be 8 or 2");
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int kw = (TW == 1) ? warp : (warp / TW);
    const int tw = (TW == 1) ? 0 : (warp % TW);

    const int m0 = (int) blockIdx.x * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) chunks * 210u;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + (size_t) n_out * rbytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    __shared__ alignas(16) uint8_t sw[2][16][224];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            __half dx[BN * 8];
        } x;
        float red[KW * BN * 16];
    } u;

    const int w_row = tid >> 4;   // 0..15
    const int w_seg = tid & 15;   // 0..13 active
    const int w_glob = m0 + w_row;
    const bool w_ok = (w_seg < 14) && (w_glob < n_out);
    const uintptr_t w_row_base = w_lo + (size_t) (w_ok ? w_glob : 0) * rbytes;
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + 16 >= n_out);

    auto stage_w = [&](int chunk, int slot) {
        if (w_seg < 14) {
            const uintptr_t raw = w_row_base + (size_t) chunk * 210u;
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + (size_t) w_seg * 16u;
            const bool full16 = w_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
            const uintptr_t src = full16 ? addr : safe16;
            const int z = full16 ? 16 : 0;
            const unsigned smem = (unsigned) __cvta_generic_to_shared(&sw[slot][w_row][w_seg * 16]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(smem), "l"(src), "r"(z) : "memory");
        }
    };

    stage_w(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");

    const int tok_base = tw * BN_W;
    const int off0_base = (int) ((w_lo + (size_t) (v0 ? r0 : 0) * rbytes) & 15u);
    const int off1_base = (int) ((w_lo + (size_t) (v1 ? r1 : 0) * rbytes) & 15u);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = chunk & 1;
        load_q81_chunk_to_smem<BN>(xq, u.x.xq, u.x.dx, 0, T, nb32, chunk << 3, tid);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        if (__builtin_expect(tile_has_edge && w_ok && (chunk == 0 || chunk == chunks - 1), 0)) {
            const uintptr_t raw = w_row_base + (size_t) chunk * 210u;
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + (size_t) w_seg * 16u;
            if ((addr < w_lo) || (addr + 16u > w_hi)) {
                const uintptr_t lo = addr > raw ? addr : raw;
                const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                for (uintptr_t p = lo; p < hi; ++p) {
                    sw[cur][w_row][(int) (p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                }
            }
        }
        __syncthreads();

        if (chunk + 1 < chunks) {
            stage_w(chunk + 1, cur ^ 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        if (tok_base < T) {
            const int c2 = (chunk << 1);
            const uint8_t* blk0 = &sw[cur][g][(off0_base + c2) & 15];
            const uint8_t* blk1 = &sw[cur][g + 8][(off1_base + c2) & 15];
            if constexpr (KW == 8) {
                eval_q6k_smem_one_b<NTILES>(blk0, blk1, v0, v1, u.x.xq, u.x.dx, tok_base, kw, g, tig, acc);
            } else {
                eval_q6k_smem_nrange<NTILES>(blk0, blk1, v0, v1, u.x.xq, u.x.dx, tok_base, kw, kw + 1, g, tig, acc);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * 16 + lr];
            y[(size_t) tk * (size_t) n_out + (size_t) row] = sum;
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

// ---- Wide BM=32 Double-Buffered Weight cp.async.cg Q6_K Kernel (Decode large-N & Prefill, 256 threads) ----
// MW=2 row warps x TW=4 token warps == 8 warps -> ZERO KW reduction, ZERO epilogue sync!
// Total static SMEM (+1 KiB runtime <= 32 KiB -> 3-4 CTAs/SM, 0 SMEM bucket cliff):
//   - <4, 1> (BN=32): 14336 + 8192 + 512  = 23040 B (24 KiB -> 4 CTAs/SM; T=17..32 N>=16384)
template <int TW, int NTILES>
__global__ void __launch_bounds__(256, 3) dense_i8_tc_q6k_wide_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 32;
    static_assert(2 * TW == 8, "MW=2 x TW=4 == 8 warps per CTA");
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;

    const int64_t n0 = (int64_t) blockIdx.x * BN;
    if (n0 >= T) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 2;     // 0..1
    const int tw = warp & 3;      // 0..3
    const int tok_base = tw * BN_W;

    const int chunks = (int) (K >> 8);
    const int nb32 = (int) (K >> 5);
    const size_t rbytes = (size_t) chunks * 210u;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + (size_t) N * rbytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    __shared__ alignas(16) uint8_t sw[2][BM][224];
    __shared__ alignas(16) int8_t s_xq[BN * 256];
    __shared__ __half s_dx[BN * 8];

    const int w_row0 = tid >> 4;   // 0..15
    const int w_seg = tid & 15;    // 0..13 active
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    auto stage_w = [&](int64_t m0, int chunk, int slot) {
        if (w_seg < 14) {
            const size_t coff = (size_t) chunk * 210u;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int lr = p * 16 + w_row0;
                const int64_t row = m0 + lr;
                const bool row_ok = row < N;
                const uintptr_t raw = w_lo + (size_t) (row_ok ? row : 0) * rbytes + coff;
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + (size_t) w_seg * 16u;
                const bool full16 = row_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
                const uintptr_t src = full16 ? addr : safe16;
                const int z = full16 ? 16 : 0;
                const unsigned smem = (unsigned) __cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(smem), "l"(src), "r"(z) : "memory");
            }
        }
    };

    for (int64_t m0 = (int64_t) blockIdx.y * BM; m0 < N; m0 += (int64_t) gridDim.y * BM) {
        const int64_t r0 = m0 + lr0;
        const int64_t r1 = m0 + lr1;
        const bool v0 = r0 < N;
        const bool v1 = r1 < N;
        const int off0_base = (int) ((w_lo + (size_t) (v0 ? r0 : 0) * rbytes) & 15u);
        const int off1_base = (int) ((w_lo + (size_t) (v1 ? r1 : 0) * rbytes) & 15u);
        const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= N);

        float acc[NTILES][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        stage_w(m0, 0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");

        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int cur = chunk & 1;
            load_q81_chunk_to_smem<BN>(xq, s_xq, s_dx, n0, T, nb32, chunk << 3, tid);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if (__builtin_expect(tile_has_edge && (w_seg < 14) && (chunk == 0 || chunk == chunks - 1), 0)) {
                const size_t coff = (size_t) chunk * 210u;
#pragma unroll 1
                for (int p = 0; p < 2; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int64_t row = m0 + lr;
                    if (row < N) {
                        const uintptr_t raw = w_lo + (size_t) row * rbytes + coff;
                        const uintptr_t base16 = raw & ~uintptr_t(15);
                        const uintptr_t addr = base16 + (size_t) w_seg * 16u;
                        if ((addr < w_lo) || (addr + 16u > w_hi)) {
                            const uintptr_t lo = addr > raw ? addr : raw;
                            const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                            for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                                sw[cur][lr][(int) (ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
                            }
                        }
                    }
                }
            }
            __syncthreads();

            if (chunk + 1 < chunks) {
                stage_w(m0, chunk + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            if ((m0 + mw * 16 < N) && (n0 + tok_base < T)) {
                const int c2 = (chunk << 1);
                eval_q6k_smem_nrange<NTILES>(
                    &sw[cur][lr0][(off0_base + c2) & 15],
                    &sw[cur][lr1][(off1_base + c2) & 15],
                    v0, v1, s_xq, s_dx, tok_base, 0, 2, g, tig, acc);
            }
            __syncthreads();
        }

        auto store = [&](int64_t row, int64_t tok, float val) {
            if (tok < T) {
                float* dst = y + (size_t) tok * (size_t) ldy + (size_t) row;
                *dst = (beta == 0.0f) ? val : fmaf(beta, *dst, val);
            }
        };
        if (v0) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int64_t t0 = n0 + tok_base + nt * 8 + 2 * tig;
                store(r0, t0, acc[nt][0]);
                store(r0, t0 + 1, acc[nt][1]);
            }
        }
        if (v1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int64_t t0 = n0 + tok_base + nt * 8 + 2 * tig;
                store(r1, t0, acc[nt][2]);
                store(r1, t0 + 1, acc[nt][3]);
            }
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) T; (void) N; (void) K; (void) ldy; (void) beta;
#endif
}

// ---- BM=64 BN=64 Coalesced 128-bit cp.async.cg Q6_K Kernel (T=33..64 N>=4096 & Prefill, 256 threads) ----
// Matches dense_i8_tc_prefill_kernel<Q6_K> geometry (BM=64, BN=64 -> 2x fewer CTAs & 2x less L2 xq traffic than BM=32,
// 0 KW reduction, fully unrolled IMMA=64) while replacing all 82 uncoalesced scalar LDG.U16/LDG.S8 weight loads with
// 4 coalesced 128-bit cp.async.cg loads into sw[64][224] (14,336 B), overlapped with L2 Q8_1 xq staging!
// Transposed __half s_dx[8][64] (1,024 B) enables 4B-aligned half2 broadcast loads (1 LDS.32 for dx0+dx1!).
// Total static SMEM = 14336 + 16384 + 1024 = 31,744 B (+1024 runtime = 32,768 B EXACT <= 32 KiB -> 0 SMEM cliff!).
__global__ void __launch_bounds__(256, 2) dense_i8_tc_q6k_bm64_cpasync_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int NTILES = 4;

    const int64_t n0 = (int64_t) blockIdx.x * BN;
    if (n0 >= T) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int mw = warp >> 1;      // 0..3 (row tile: 0, 16, 32, 48)
    const int tw = warp & 1;       // 0..1 (tok tile: 0, 32)
    const int tok_base = tw * 32;

    const int chunks = (int) (K >> 8);
    const int nb32 = (int) (K >> 5);
    const size_t rbytes = (size_t) chunks * 210u;
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + (size_t) N * rbytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    __shared__ alignas(16) uint8_t sw[BM][224];      // 14,336 B
    __shared__ alignas(16) uint4 s_xq4[BN * 16];     // 16,384 B (XOR-swizzled [tk*16 + ((half16<<3)|(b^(tk&7)))]: 0 bank conflicts!)
    __shared__ alignas(16) __half s_dx[8][BN];       //  1,024 B (transposed [b][t] for half2 broadcast!)

    const int w_row0 = tid >> 4;   // 0..15
    const int w_seg = tid & 15;    // 0..13 active
    const int lr0 = mw * 16 + g;
    const int lr1 = lr0 + 8;

    for (int64_t m0 = (int64_t) blockIdx.y * BM; m0 < N; m0 += (int64_t) gridDim.y * BM) {
        const int64_t r0 = m0 + lr0;
        const int64_t r1 = m0 + lr1;
        const bool v0 = r0 < N;
        const bool v1 = r1 < N;
        const int off0_base = (int) ((w_lo + (size_t) (v0 ? r0 : 0) * rbytes) & 15u);
        const int off1_base = (int) ((w_lo + (size_t) (v1 ? r1 : 0) * rbytes) & 15u);
        const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + BM >= N);

        float acc[NTILES][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        for (int chunk = 0; chunk < chunks; ++chunk) {
            const size_t coff = (size_t) chunk * 210u;
            // Issue 4 coalesced 128-bit cp.async.cg weight loads per thread (64 rows x 224 B = 14 KiB) first!
            if (w_seg < 14) {
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int64_t row = m0 + lr;
                    const bool row_ok = row < N;
                    const uintptr_t raw = w_lo + (size_t) (row_ok ? row : 0) * rbytes + coff;
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr = base16 + (size_t) w_seg * 16u;
                    const bool full16 = row_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
                    const uintptr_t src = full16 ? addr : safe16;
                    const int z = full16 ? 16 : 0;
                    const unsigned smem = (unsigned) __cvta_generic_to_shared(&sw[lr][w_seg * 16]);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                                 :: "r"(smem), "l"(src), "r"(z) : "memory");
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");

            // Overlap L2 Q8_1 activation staging (2 blocks/thread) while DRAM weights stream via cp.async.cg!
            const int k_blk0 = chunk << 3;
            for (int idx = tid; idx < BN * 8; idx += 256) {
                const int tk = idx >> 3;
                const int b = idx & 7;
                const int bs = b ^ (tk & 7);
                const int64_t t_glob = n0 + tk;
                if (t_glob < T) {
                    const Q81Block& blk = xq[(size_t) t_glob * (size_t) nb32 + (size_t) (k_blk0 + b)];
                    s_dx[b][tk] = __low2half(blk.ds);
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                    s_xq4[tk * 16 + bs] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                    s_xq4[tk * 16 + 8 + bs] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
                } else {
                    s_dx[b][tk] = __ushort_as_half(0u);
                    s_xq4[tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                    s_xq4[tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
                }
            }

            asm volatile("cp.async.wait_group 0;" ::: "memory");
            if (__builtin_expect(tile_has_edge && (w_seg < 14) && (chunk == 0 || chunk == chunks - 1), 0)) {
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int lr = p * 16 + w_row0;
                    const int64_t row = m0 + lr;
                    if (row < N) {
                        const uintptr_t raw = w_lo + (size_t) row * rbytes + coff;
                        const uintptr_t base16 = raw & ~uintptr_t(15);
                        const uintptr_t addr = base16 + (size_t) w_seg * 16u;
                        if ((addr < w_lo) || (addr + 16u > w_hi)) {
                            const uintptr_t lo = addr > raw ? addr : raw;
                            const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                            for (uintptr_t ptr = lo; ptr < hi; ++ptr) {
                                sw[lr][(int) (ptr - base16)] = *reinterpret_cast<const uint8_t*>(ptr);
                            }
                        }
                    }
                }
            }
            __syncthreads();

            if ((m0 + mw * 16 < N) && (n0 + tok_base < T)) {
                const int c2 = chunk << 1;
                const uint8_t* blk0 = &sw[lr0][(off0_base + c2) & 15];
                const uint8_t* blk1 = &sw[lr1][(off1_base + c2) & 15];
                const float d0_all = v0 ? smem_ld_fp16_b2(blk0 + 208) : 0.0f;
                const float d1_all = v1 ? smem_ld_fp16_b2(blk1 + 208) : 0.0f;
                const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192);
                const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192);

#pragma unroll
                for (int n = 0; n < 2; ++n) {
#pragma unroll
                    for (int half16 = 0; half16 < 2; ++half16) {
                        const int l0 = half16 * 16;
                        const uint32_t qh0 = v0 ? smem_ld32_b2(blk0 + 128 + 32 * n + l0 + tig * 4) : 0u;
                        const uint32_t qh1 = v1 ? smem_ld32_b2(blk1 + 128 + 32 * n + l0 + tig * 4) : 0u;
                        const uint32_t ql0_a = v0 ? smem_ld32_b2(blk0 + 64 * n + l0 + tig * 4) : 0u;
                        const uint32_t ql0_b = v0 ? smem_ld32_b2(blk0 + 64 * n + 32 + l0 + tig * 4) : 0u;
                        const uint32_t ql1_a = v1 ? smem_ld32_b2(blk1 + 64 * n + l0 + tig * 4) : 0u;
                        const uint32_t ql1_b = v1 ? smem_ld32_b2(blk1 + 64 * n + 32 + l0 + tig * 4) : 0u;

#pragma unroll
                        for (int qid = 0; qid < 4; ++qid) {
                            const int b = 4 * n + qid;
                            const int sub = 2 * b + half16;
                            const float dw0 = v0 ? (d0_all * (float) sc0_p[sub]) : 0.0f;
                            const float dw1 = v1 ? (d1_all * (float) sc1_p[sub]) : 0.0f;

                            const uint32_t src0 = (qid & 1) ? ql0_b : ql0_a;
                            const uint32_t src1 = (qid & 1) ? ql1_b : ql1_a;
                            const uint32_t lo0 = (qid < 2) ? (src0 & 0x0F0F0F0Fu) : ((src0 >> 4) & 0x0F0F0F0Fu);
                            const uint32_t lo1 = (qid < 2) ? (src1 & 0x0F0F0F0Fu) : ((src1 >> 4) & 0x0F0F0F0Fu);
                            const uint32_t a0 = __vsub4(lo0 | (((qh0 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);
                            const uint32_t a1 = __vsub4(lo1 | (((qh1 >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);

                            const uint32_t* s_xq32 = reinterpret_cast<const uint32_t*>(s_xq4);
                            const int col = (half16 << 3) | (b ^ g);
#pragma unroll
                            for (int nt = 0; nt < NTILES; ++nt) {
                                const int tg = tok_base + nt * 8 + g;
                                const uint32_t b0 = s_xq32[(tg * 16 + col) * 4 + tig];
                                int32_t d[4] = {0, 0, 0, 0};
                                mma_s8_m16n8k16(d, a0, a1, b0);
                                const int t0 = tok_base + nt * 8 + 2 * tig;
                                const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&s_dx[b][t0]));
                                acc[nt][0] = fmaf(dw0 * dx01.x, (float) d[0], acc[nt][0]);
                                acc[nt][1] = fmaf(dw0 * dx01.y, (float) d[1], acc[nt][1]);
                                acc[nt][2] = fmaf(dw1 * dx01.x, (float) d[2], acc[nt][2]);
                                acc[nt][3] = fmaf(dw1 * dx01.y, (float) d[3], acc[nt][3]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        auto store = [&](int64_t row, int64_t tok, float val) {
            if (tok < T) {
                float* dst = y + (size_t) tok * (size_t) ldy + (size_t) row;
                *dst = (beta == 0.0f) ? val : fmaf(beta, *dst, val);
            }
        };
        if (v0) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int64_t t0 = n0 + tok_base + nt * 8 + 2 * tig;
                store(r0, t0, acc[nt][0]);
                store(r0, t0 + 1, acc[nt][1]);
            }
        }
        if (v1) {
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int64_t t0 = n0 + tok_base + nt * 8 + 2 * tig;
                store(r1, t0, acc[nt][2]);
                store(r1, t0 + 1, acc[nt][3]);
            }
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) T; (void) N; (void) K; (void) ldy; (void) beta;
#endif
}

static int dense_i8_tc_q6k_cpasync_mode(const void* w, const void* xq, int64_t n_in) {
#if !defined(__HIPCC__)
    static const int mode = [] {
        const char* e = std::getenv("STRATA_Q6K_CPASYNC");
        if (e == nullptr || e[0] == 0) return -1;
        return std::atoi(e);
    }();
    if (mode == 0 || n_in <= 0 || (n_in % 256) != 0 || (((uintptr_t) w & 1u) != 0) || xq == nullptr || (((uintptr_t) xq & 3u) != 0)) {
        return 0;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    static std::atomic<int> ready[64];
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaFuncAttributes fa0{}, fa1{}, fa2{};
        const bool ok =
            cudaFuncGetAttributes(&fa0, dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 1>) == cudaSuccess &&
            fa0.binaryVersion >= 80 && fa0.ptxVersion >= 80 &&
            cudaFuncGetAttributes(&fa1, dense_i8_tc_q6k_wide_cpasync_kernel<4, 1>) == cudaSuccess &&
            fa1.binaryVersion >= 80 && fa1.ptxVersion >= 80 &&
            cudaFuncGetAttributes(&fa2, dense_i8_tc_q6k_bm64_cpasync_kernel) == cudaSuccess &&
            fa2.binaryVersion >= 80 && fa2.ptxVersion >= 80;
        if (!ok) {
            (void) cudaGetLastError();
            v = -1;
        } else {
            // Desktop sm_120 (RTX 5090) and Ampere sm_86 (RTX 3090) default ON; Spark sm_121 & other sm_80+ opt-in via STRATA_Q6K_CPASYNC=1.
            const int cc = current_cc();
            const bool def_on = !strata::qwen_defaults_026() &&
                                ((cc == 120 && strata::sm120_series()) || (cc == 86 && strata::sm86_series())) && strata::nv8211_current();
            v = def_on ? 2 : 1;
        }
        ready[dev].store(v, std::memory_order_release);
    }
    if (v < 0) return 0;
    if (mode < 0) return (v == 2) ? 1 : 0;
    return mode;
#else
    (void) w; (void) xq; (void) n_in;
    return 0;
#endif
}
