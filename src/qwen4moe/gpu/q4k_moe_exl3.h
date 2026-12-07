// Project Maya - qwen4moe
//
// gpu/q4k_moe_exl3.h - fast fused EXL3 MUL1 (cb == 2, K = 1..4) MoE + router kernels (repeatable off).
// Merges gate_inp + shexp_gate_inp + sigmoid, runs FP32 warp-parallel routing with shared expert appended as slot k_il,
// and executes all routed + shared experts in 2 dp4a register-streaming launches (Stage A: gate+up+SwiGLU+pre-rotate;
// Stage B: down+Had128+svh+weighted combine directly into out).
#pragma once

#include "q4a_moe_exl3.h"
#include "q4k_exl3.h"

#if !defined(Q4_GPU_SYCL)

constexpr int q4k_moe_exl3_gemv_nt  = 128;
constexpr int q4k_moe_exl3_route_nt = 256;
constexpr int q4k_moe_exl3_stage_nt = 128;

Q4_DEV const uint8_t * q4k_moe_exl3_ptr(const q4a_route_x & x, int e) {
    return x.table != nullptr ? x.table[e] : x.data + (uint64_t) e * x.stride;
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel 1: merged F16 GEMV for gate_inp [ne, n_embd] + optional shexp_gate [1, n_embd] (with fast sigmoid).
// Grid: (ceil((ne + has_sh) / 4)), NT = 128 (4 logical warps of 32 threads, 1 row per warp).
template <int NT, int TC>
Q4_DEV void q4k_route_gemv_f16(const q4_item & it, unsigned char * lds, const q4a_moe_exl3 & a) {
    static_assert(NT == 128, "q4k_route_gemv_f16: NT = 128");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_route_gemv_f16: TC = 1, 2, 4 or 8");

    const int tid    = it.tid();
    const int w32    = tid >> 5;
    const int l32    = tid & 31;
    const int l16    = q4_lane16(it);
    const int row    = it.bx() * 4 + w32;
    const int n_rows = a.ne + (a.has_sh ? 1 : 0);
    const int live   = row < n_rows ? 1 : 0;
    const int T      = TC == 1 ? 1 : a.T;
    const int D8     = a.n_embd >> 3;
    float *   sh     = q4_lds_take<float>(lds, 8u);

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }

    if (live) {
        const uint16_t * wp = row < a.ne ? (a.gate_inp + (size_t) row * (size_t) a.n_embd) : a.shexp_gate;
        const uint4 *    w8 = reinterpret_cast<const uint4 *>(wp);
        for (int c0 = 0; c0 < D8; c0 += 64) {
            const int   c_a = c0 + l32;
            const int   c_b = c0 + 32 + l32;
            const uint4 pka = c_a < D8 ? q4_ldcs_u4(w8 + c_a) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 pkb = c_b < D8 ? q4_ldcs_u4(w8 + c_b) : make_uint4(0u, 0u, 0u, 0u);
            if (c_a < D8) {
                const float2 f0 = q4_f16x2_to_f32x2(pka.x);
                const float2 f1 = q4_f16x2_to_f32x2(pka.y);
                const float2 f2 = q4_f16x2_to_f32x2(pka.z);
                const float2 f3 = q4_f16x2_to_f32x2(pka.w);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC == 1 || t < T) {
                        const float4 * x4 = reinterpret_cast<const float4 *>(a.x + (size_t) t * (size_t) a.ldx);
                        const float4   x0 = x4[2 * c_a];
                        const float4   x1 = x4[2 * c_a + 1];
                        float          v  = acc[t];
                        v                 = q4_fma(x0.x, f0.x, v);
                        v                 = q4_fma(x0.y, f0.y, v);
                        v                 = q4_fma(x0.z, f1.x, v);
                        v                 = q4_fma(x0.w, f1.y, v);
                        v                 = q4_fma(x1.x, f2.x, v);
                        v                 = q4_fma(x1.y, f2.y, v);
                        v                 = q4_fma(x1.z, f3.x, v);
                        v                 = q4_fma(x1.w, f3.y, v);
                        acc[t]            = v;
                    }
                }
            }
            if (c_b < D8) {
                const float2 f0 = q4_f16x2_to_f32x2(pkb.x);
                const float2 f1 = q4_f16x2_to_f32x2(pkb.y);
                const float2 f2 = q4_f16x2_to_f32x2(pkb.z);
                const float2 f3 = q4_f16x2_to_f32x2(pkb.w);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (TC == 1 || t < T) {
                        const float4 * x4 = reinterpret_cast<const float4 *>(a.x + (size_t) t * (size_t) a.ldx);
                        const float4   x0 = x4[2 * c_b];
                        const float4   x1 = x4[2 * c_b + 1];
                        float          v  = acc[t];
                        v                 = q4_fma(x0.x, f0.x, v);
                        v                 = q4_fma(x0.y, f0.y, v);
                        v                 = q4_fma(x0.z, f1.x, v);
                        v                 = q4_fma(x0.w, f1.y, v);
                        v                 = q4_fma(x1.x, f2.x, v);
                        v                 = q4_fma(x1.y, f2.y, v);
                        v                 = q4_fma(x1.z, f3.x, v);
                        v                 = q4_fma(x1.w, f3.y, v);
                        acc[t]            = v;
                    }
                }
            }
        }
    }

    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        if (TC == 1 || t < T) {
            float s = q4_sum16(it, acc[t]);
            if constexpr (Q4_WARP >= 32) {
                (void) sh;
                (void) l16;
                s += q4_shfl_xor(it, s, 16);
            } else {
                if (l16 == 0) {
                    sh[w32 * 2 + (l32 >> 4)] = s;
                }
                q4_sync(it);
                if (l32 == 0) {
                    s += sh[w32 * 2 + 1];
                }
                q4_sync(it);
            }
            if (live && l32 == 0) {
                if (row < a.ne) {
                    a.logits[(size_t) t * (size_t) a.ne + (size_t) row] = s;
                } else {
                    a.sg[t] = q4_fast_sigmoid(s);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel 2: fast FP32 softmax + top-k + shared expert slot append + run grouping + counter zero.
// Grid: (1), NT = 256 (16 groups of 16 lanes; group g < T owns token g).
template <int NT>
Q4_DEV void q4k_moe_route_fast(const q4_item & it, unsigned char * lds, const q4a_moe_exl3 & a) {
    static_assert(NT == 256, "q4k_moe_route_fast: NT = 256");

    int32_t * ssel     = q4_lds_take<int32_t>(lds, (size_t) q4a_moe_exl3_max_slots);
    int32_t * sh_first = q4_lds_take<int32_t>(lds, (size_t) q4a_moe_exl3_max_slots);
    int32_t * sh_cpu   = q4_lds_take<int32_t>(lds, 4u);
    float *   sh_top_p = q4_lds_take<float>(lds, 64u);
    const int tid      = it.tid();
    const int spt      = a.k_il + (a.has_sh ? 1 : 0);  // slots per token
    const int S_tot    = a.T * spt;

    if constexpr (Q4_WARP >= 32) {
        // 32 lanes (1 full warp) per token -> 8 elements/lane (zero stack spills, 2x fewer passes than 16 lanes/tok).
        const int g = tid >> 5;
        const int l = tid & 31;
        if (g < a.T) {
            const float * x = a.logits + (size_t) g * (size_t) a.ne;
            float         v[8];
            float         lm = q4_neg_inf();
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                const int i = l + 32 * j;
                v[j]        = i < a.ne ? x[i] : q4_neg_inf();
                lm          = fmaxf(lm, v[j]);
            }
            Q4_UNROLL
            for (int m = 1; m < 32; m <<= 1) {
                lm = fmaxf(lm, q4_shfl_xor(it, lm, m));
            }
            float esum = 0.0f;
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                const int i = l + 32 * j;
                v[j]        = i < a.ne ? q4_fast_expf(v[j] - lm) : 0.0f;
                esum += v[j];
            }
            float sum32 = q4_sum16(it, esum);
            sum32 += q4_shfl_xor(it, sum32, 16);
            const float inv = 1.0f / sum32;
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                v[j] *= inv;
            }

            uint32_t taken = 0u;
            float    sum_k = 0.0f;
            for (int k = 0; k < a.k0; ++k) {
                float bp = q4_neg_inf();
                int   bi = 0x7fffffff;
                Q4_UNROLL
                for (int j = 0; j < 8; ++j) {
                    const int i = l + 32 * j;
                    if (i < a.ne && ((taken >> j) & 1u) == 0u && (v[j] > bp || (v[j] == bp && i < bi))) {
                        bp = v[j];
                        bi = i;
                    }
                }
                Q4_UNROLL
                for (int m = 1; m < 32; m <<= 1) {
                    const float op = q4_shfl_xor(it, bp, m);
                    const int   oi = q4_shfl_xor(it, bi, m);
                    if (op > bp || (op == bp && oi < bi)) {
                        bp = op;
                        bi = oi;
                    }
                }
                if ((bi & 31) == l) {
                    taken |= 1u << (bi >> 5);
                }
                sum_k += bp;
                if (l == 0 && k < a.k_il) {
                    ssel[g * spt + k]    = bi;
                    sh_top_p[g * 8 + k]  = bp;
                }
            }
            if (l == 0) {
                const float invc = 1.0f / fmaxf(sum_k, 6.103515625e-5f);
                for (int k = 0; k < a.k_il; ++k) {
                    a.wts[g * spt + k] = sh_top_p[g * 8 + k] * invc;
                }
                if (a.has_sh) {
                    const int s = g * spt + a.k_il;
                    ssel[s]     = a.ne;
                    a.wts[s]    = a.sg[g];
                }
            }
        }
    } else {
        const int g          = q4_group16(it);
        const int l          = q4_lane16(it);
        const int live       = g < a.T ? 1 : 0;
        const int sg_first_g = (tid / Q4_WARP) * (Q4_WARP / 16);
        if (sg_first_g < a.T) {
            const float * x = a.logits + (size_t) (live ? g : 0) * (size_t) a.ne;
            float         v[16];
            float         lm = q4_neg_inf();
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                const int i = l + 16 * j;
                v[j]        = i < a.ne ? x[i] : q4_neg_inf();
                lm          = fmaxf(lm, v[j]);
            }
            Q4_UNROLL
            for (int m = 1; m < 16; m <<= 1) {
                lm = fmaxf(lm, q4_shfl_xor(it, lm, m));
            }
            float esum = 0.0f;
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                const int i = l + 16 * j;
                v[j]        = i < a.ne ? q4_fast_expf(v[j] - lm) : 0.0f;
                esum += v[j];
            }
            const float inv = 1.0f / q4_sum16(it, esum);
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                v[j] *= inv;
            }

            uint32_t taken = 0u;
            float    sum_k = 0.0f;
            for (int k = 0; k < a.k0; ++k) {
                float bp = q4_neg_inf();
                int   bi = 0x7fffffff;
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    const int i = l + 16 * j;
                    if (i < a.ne && ((taken >> j) & 1u) == 0u && (v[j] > bp || (v[j] == bp && i < bi))) {
                        bp = v[j];
                        bi = i;
                    }
                }
                Q4_UNROLL
                for (int m = 1; m < 16; m <<= 1) {
                    const float op = q4_shfl_xor(it, bp, m);
                    const int   oi = q4_shfl_xor(it, bi, m);
                    if (op > bp || (op == bp && oi < bi)) {
                        bp = op;
                        bi = oi;
                    }
                }
                if ((bi & 15) == l) {
                    taken |= 1u << (bi >> 4);
                }
                sum_k += bp;
                if (live && l == 0 && k < a.k_il) {
                    ssel[g * spt + k]   = bi;
                    sh_top_p[g * 8 + k] = bp;
                }
            }
            if (live && l == 0) {
                const float invc = 1.0f / fmaxf(sum_k, 6.103515625e-5f);
                for (int k = 0; k < a.k_il; ++k) {
                    a.wts[g * spt + k] = sh_top_p[g * 8 + k] * invc;
                }
                if (a.has_sh) {
                    const int s = g * spt + a.k_il;
                    ssel[s]     = a.ne;
                    a.wts[s]    = a.sg[g];
                }
            }
        }
    }
    q4_sync(it);

    // Optional zero-copy CPU RPC doorbell: dispatch any selected RAM-tier experts to spinning AVX-512 workers right
    // away so CPU execution overlaps run-grouping, Stage A, and Stage B of VRAM + shared experts on the GPU.
    if (a.cpu_mask != nullptr && a.cpu_rpc != nullptr) {
        if (tid == 0) {
            int32_t nj = 0;
            for (int s = 0; s < S_tot; ++s) {
                const int32_t e = ssel[s];
                if (e < a.ne && a.cpu_mask[e] != 0 && nj < 64) {
                    a.cpu_rpc->jobs[nj].tok = s / spt;
                    a.cpu_rpc->jobs[nj].exp = e;
                    a.cpu_rpc->jobs[nj].wt  = a.wts[s];
                    a.cpu_rpc->jobs[nj].pad = 0;
                    ++nj;
                }
            }
            a.meta[q4a_moe_meta_cpu_njobs] = nj;
            sh_cpu[0]                      = nj;
            if (nj > 0) {
                const uint32_t seq           = a.cpu_rpc->gpu_seq + 1u;
                a.cpu_rpc->gpu_seq           = seq;
                a.meta[q4a_moe_meta_cpu_seq] = (int32_t) seq;
                a.cpu_rpc->layer             = a.layer;
                a.cpu_rpc->T                 = a.T;
                a.cpu_rpc->n_embd            = a.n_embd;
                a.cpu_rpc->n_ff              = a.n_ff;
                a.cpu_rpc->n_jobs            = nj;
            }
        }
        q4_sync(it);
        if (sh_cpu[0] > 0) {
            const int n4 = a.n_embd >> 2;
            for (int t = 0; t < a.T; ++t) {
                const float4 * src4 = reinterpret_cast<const float4 *>(a.x + (size_t) t * (size_t) a.ldx);
                float4 *       dst4 = reinterpret_cast<float4 *>(a.cpu_rpc->x + (size_t) t * (size_t) a.n_embd);
                for (int i = tid; i < n4; i += NT) {
                    dst4[i] = src4[i];
                }
            }
            q4_sync(it);
            if (tid == 0) {
                q4_st_rel_sys_u32(&a.cpu_rpc->req_seq, (uint32_t) a.meta[q4a_moe_meta_cpu_seq]);
            }
        }
    }

    // Group S_tot slots into runs by expert id (0 .. ne).
    int32_t * run_exp   = a.meta + q4a_moe_meta_run_exp;
    int32_t * run_off   = a.meta + q4a_moe_meta_run_off;
    int32_t * run_len   = a.meta + q4a_moe_meta_run_len;
    int32_t * run_slots = a.meta + q4a_moe_meta_run_slots;
    int32_t * n_runs    = a.meta + q4a_moe_meta_n_runs;

    auto run_key = [&](int32_t e) -> int32_t {
        const bool is_ram = a.ram_mask != nullptr && e >= 0 && e < a.ne && a.ram_mask[e] != 0;
        return is_ram ? e : (512 + e);
    };

    if (a.T == 1) {
        // Single token: all k_il routed experts and the optional shared expert are distinct (1 slot per run).
        // Order non-VRAM (RAM/file) experts first so Wave 0 starts PCIe transfers concurrently with VRAM experts.
        if (tid < S_tot) {
            const int32_t my_e = ssel[tid];
            int32_t       r    = tid;
            if (a.ram_mask != nullptr) {
                const int32_t my_k = run_key(my_e);
                r                  = 0;
                for (int s = 0; s < S_tot; ++s) {
                    const int32_t ok = run_key(ssel[s]);
                    if (ok < my_k || (ok == my_k && s < tid)) {
                        ++r;
                    }
                }
            }
            run_exp[r]   = my_e;
            run_off[r]   = r;
            run_len[r]   = 1;
            run_slots[r] = tid;
            if (a.counts != nullptr && my_e < a.ne) {
                q4_atomic_add(a.counts + my_e, 1u);
            }
        }
        if (tid == 0) {
            *n_runs = S_tot;
        }
    } else {
        int32_t my_e = -1, my_k = 0, my_below = 0, my_len = 0, my_first = 0;
        if (tid < S_tot) {
            my_e         = ssel[tid];
            my_k         = run_key(my_e);
            int32_t n    = 0;
            int32_t bel  = 0;
            int32_t earl = 0;
            for (int s = 0; s < S_tot; ++s) {
                const int32_t f  = ssel[s];
                const int32_t fk = run_key(f);
                bel += fk < my_k ? 1 : 0;
                n += f == my_e ? 1 : 0;
                earl += (f == my_e && s < tid) ? 1 : 0;
            }
            run_slots[bel + earl] = tid;
            if (a.counts != nullptr && my_e < a.ne) {
                q4_atomic_add(a.counts + my_e, 1u);
            }
            my_below      = bel;
            my_len        = n;
            my_first      = earl == 0 ? 1 : 0;
            sh_first[tid] = my_first;
        }
        q4_sync(it);

        if (tid < S_tot && my_first) {
            int32_t r = 0;
            for (int s = 0; s < S_tot; ++s) {
                if (sh_first[s] && run_key(ssel[s]) < my_k) {
                    ++r;
                }
            }
            run_exp[r] = my_e;
            run_off[r] = my_below;
            run_len[r] = my_len;
        }
        if (tid == 0) {
            int32_t nr = 0;
            for (int s = 0; s < S_tot; ++s) {
                nr += sh_first[s];
            }
            *n_runs = nr;
        }
    }

    // Zero Stage A and Stage B arrival counters in parallel.
    int32_t * ctr_a   = a.meta + q4a_moe_meta_ctr_a;
    int32_t * ctr_b   = a.meta + a.ctr_b_off;
    const int n_ctr_a = S_tot * (a.n_ff >> 7);
    const int n_ctr_b = a.T * (a.n_embd >> 7);
    for (int i = tid; i < n_ctr_a; i += NT) {
        ctr_a[i] = 0;
    }
    for (int i = tid; i < n_ctr_b; i += NT) {
        ctr_b[i] = 0;
    }
}

// Helper: 4-tile-per-warp streaming accumulation over tile rows [r_begin, r_end) of sh_A for RN rows (RN = 1 or 2).
template <int K, int RN>
Q4_DEV void q4k_moe_stream_4tiles(const q4_item & it, const uint32_t * bp, size_t row_stride, const float * sh_A,
                                  size_t a_stride, int r_begin, int r_end, int l32, int prev_in_sg, int rn_live,
                                  float (&fa0)[RN], float (&fa1)[RN]) {
    auto acc_run = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5, uint32_t w6,
                       uint32_t w7, int r, int run_idx) {
        const float f0 = q4k_exl3_mul1_w(w0);
        const float f1 = q4k_exl3_mul1_w(w1);
        const float f2 = q4k_exl3_mul1_w(w2);
        const float f3 = q4k_exl3_mul1_w(w3);
        const float f4 = q4k_exl3_mul1_w(w4);
        const float f5 = q4k_exl3_mul1_w(w5);
        const float f6 = q4k_exl3_mul1_w(w6);
        const float f7 = q4k_exl3_mul1_w(w7);
        Q4_UNROLL
        for (int q = 0; q < RN; ++q) {
            if (RN == 1 || q < rn_live) {
                const float2 * af2 = reinterpret_cast<const float2 *>(sh_A + (size_t) q * a_stride + (size_t) (r << 4));
                const float2   p01 = af2[run_idx];
                const float2   p89 = af2[run_idx + 4];
                fa0[q] = q4_fma(p89.y, f3, q4_fma(p89.x, f2, q4_fma(p01.y, f1, q4_fma(p01.x, f0, fa0[q]))));
                fa1[q] = q4_fma(p89.y, f7, q4_fma(p89.x, f6, q4_fma(p01.y, f5, q4_fma(p01.x, f4, fa1[q]))));
            }
        }
    };

    if constexpr (K == 1) {
        const uint32_t * bp1 = bp + l32;
        uint32_t         r0  = r_begin < r_end ? q4_ldcs_u32(bp1) : 0u;
        uint32_t         r1  = (r_begin + 1) < r_end ? q4_ldcs_u32(bp1 + row_stride) : 0u;
        for (int r = r_begin; r < r_end; ++r) {
            const uint32_t r2   = (r + 2) < r_end ? q4_ldcs_u32(bp1 + (size_t) (r - r_begin + 2) * row_stride) : 0u;
            const uint32_t prev = q4_shfl_u32(it, r0, prev_in_sg);
            uint32_t       w0, w1, w2, w3, w4, w5, w6, w7;
            q4k_exl3_ext8_k1<24>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
            acc_run(w0, w1, w2, w3, w4, w5, w6, w7, r, 0);
            q4k_exl3_ext8_k1<16>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
            acc_run(w0, w1, w2, w3, w4, w5, w6, w7, r, 1);
            q4k_exl3_ext8_k1<8>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
            acc_run(w0, w1, w2, w3, w4, w5, w6, w7, r, 2);
            q4k_exl3_ext8_k1<0>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
            acc_run(w0, w1, w2, w3, w4, w5, w6, w7, r, 3);
            r0 = r1;
            r1 = r2;
        }
    } else if constexpr (K == 2) {
        const uint2 * bp2     = reinterpret_cast<const uint2 *>(bp) + l32;
        const size_t  stride2 = row_stride >> 1;
        uint2         r0      = r_begin < r_end ? q4_ldcs_u2(bp2) : make_uint2(0u, 0u);
        uint2         r1      = (r_begin + 1) < r_end ? q4_ldcs_u2(bp2 + stride2) : make_uint2(0u, 0u);
        for (int r = r_begin; r < r_end; ++r) {
            const uint2 r2 = (r + 2) < r_end ? q4_ldcs_u2(bp2 + (size_t) (r - r_begin + 2) * stride2)
                                             : make_uint2(0u, 0u);
            const uint32_t prev = q4_shfl_u32(it, r0.y, prev_in_sg);
            uint32_t       w0, w1, w2, w3, w4, w5, w6, w7;
            q4k_exl3_ext8_k2<1>(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
            acc_run(w0, w1, w2, w3, w4, w5, w6, w7, r, 0);
            q4k_exl3_ext8_k2<0>(r0.x, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
            acc_run(w0, w1, w2, w3, w4, w5, w6, w7, r, 1);
            q4k_exl3_ext8_k2<1>(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
            acc_run(w0, w1, w2, w3, w4, w5, w6, w7, r, 2);
            q4k_exl3_ext8_k2<0>(r0.y, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
            acc_run(w0, w1, w2, w3, w4, w5, w6, w7, r, 3);
            r0 = r1;
            r1 = r2;
        }
    } else if constexpr (K == 3) {
        auto ld3 = [&](int i, uint32_t & u0, uint32_t & u1, uint32_t & u2) {
            const uint32_t * p = bp + (size_t) i * row_stride + 3 * l32;
            u0                 = q4_ldcs_u32(p);
            u1                 = q4_ldcs_u32(p + 1);
            u2                 = q4_ldcs_u32(p + 2);
        };
        uint32_t a0 = 0u, b0 = 0u, c0 = 0u, a1 = 0u, b1 = 0u, c1 = 0u;
        if (r_begin < r_end) {
            ld3(0, a0, b0, c0);
        }
        if (r_begin + 1 < r_end) {
            ld3(1, a1, b1, c1);
        }
        for (int r = r_begin; r < r_end; ++r) {
            uint32_t a2 = 0u, b2 = 0u, c2 = 0u;
            if (r + 2 < r_end) {
                ld3(r - r_begin + 2, a2, b2, c2);
            }
            const uint32_t prev = q4_shfl_u32(it, c0, prev_in_sg);
            uint32_t       w0, w1, w2, w3, w4, w5, w6, w7;
            q4k_exl3_ext8_k3<8>(prev, a0, w0, w1, w2, w3, w4, w5, w6, w7);
            acc_run(w0, w1, w2, w3, w4, w5, w6, w7, r, 0);
            q4k_exl3_ext8_k3<16>(a0, b0, w0, w1, w2, w3, w4, w5, w6, w7);
            acc_run(w0, w1, w2, w3, w4, w5, w6, w7, r, 1);
            q4k_exl3_ext8_k3<24>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
            acc_run(w0, w1, w2, w3, w4, w5, w6, w7, r, 2);
            q4k_exl3_ext8_k3<0>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
            acc_run(w0, w1, w2, w3, w4, w5, w6, w7, r, 3);
            a0 = a1;
            b0 = b1;
            c0 = c1;
            a1 = a2;
            b1 = b2;
            c1 = c2;
        }
    } else {  // K == 4
        const uint4 * bp4     = reinterpret_cast<const uint4 *>(bp) + l32;
        const size_t  stride4 = row_stride >> 2;
        uint4         r0      = r_begin < r_end ? q4_ldcs_u4(bp4) : make_uint4(0u, 0u, 0u, 0u);
        uint4         r1      = (r_begin + 1) < r_end ? q4_ldcs_u4(bp4 + stride4) : make_uint4(0u, 0u, 0u, 0u);
        for (int r = r_begin; r < r_end; ++r) {
            const uint4 r2 = (r + 2) < r_end ? q4_ldcs_u4(bp4 + (size_t) (r - r_begin + 2) * stride4)
                                             : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t prev = q4_shfl_u32(it, r0.w, prev_in_sg);
            uint32_t       w0, w1, w2, w3, w4, w5, w6, w7;
            q4k_exl3_ext8_k4(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
            acc_run(w0, w1, w2, w3, w4, w5, w6, w7, r, 0);
            q4k_exl3_ext8_k4(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
            acc_run(w0, w1, w2, w3, w4, w5, w6, w7, r, 1);
            q4k_exl3_ext8_k4(r0.y, r0.z, w0, w1, w2, w3, w4, w5, w6, w7);
            acc_run(w0, w1, w2, w3, w4, w5, w6, w7, r, 2);
            q4k_exl3_ext8_k4(r0.z, r0.w, w0, w1, w2, w3, w4, w5, w6, w7);
            acc_run(w0, w1, w2, w3, w4, w5, w6, w7, r, 3);
            r0 = r1;
            r1 = r2;
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel 3: Stage A - gate & up 4-tile-per-warp dp4a + SwiGLU + pre-rotated act_had for Stage B.
// Grid: (max_runs * 2 * (n_ff / 128)), NT = 128 (2 warps on N = 128 cols x 2 warps on K).
// SMEM: 8-chunk (1024-float/row) sliding window keeps T=1 at 6 KB, T=2 at 10 KB, T=3 at 16 KB, T>=4 at 20 KB
// (3x higher SM occupancy at T=3 than a 16-chunk 36 KB window, while keeping identical reduction order for all T).
inline size_t q4k_moe_dp4a_a_lds(int T = 2) {
    const size_t sh_a = T <= 1 ? 1024u : (T == 2 ? 2048u : (T == 3 ? 3072u : 4096u));
    const size_t sh_r = T >= 3 ? 1024u : 512u;
    return (sh_a + sh_r) * sizeof(float);
}

template <int NT, int K, int TC = 4>
Q4_DEV void q4k_moe_dp4a_a(const q4_item & it, unsigned char * lds, const q4a_moe_exl3 & a) {
    static_assert(NT == 128, "q4k_moe_dp4a_a: NT = 128");
    static_assert(K >= 1 && K <= 4, "q4k_moe_dp4a_a: K = 1..4");
    static_assert(TC == 1 || TC == 2 || TC == 4, "q4k_moe_dp4a_a: TC = 1, 2, or 4");

    const int item    = it.bx();
    const int is_up   = item & 1;
    const int rem     = item >> 1;
    const int n_ch    = a.n_ff >> 7;  // 128-col chunks
    const int chunk   = rem % n_ch;
    const int run_idx = rem / n_ch;

    const int32_t n_runs = a.meta[q4a_moe_meta_n_runs];
    if (run_idx >= n_runs) {
        return;
    }

    const int32_t   exp       = a.meta[q4a_moe_meta_run_exp + run_idx];
    const int32_t   off       = a.meta[q4a_moe_meta_run_off + run_idx];
    const int32_t   nrows     = a.meta[q4a_moe_meta_run_len + run_idx];
    const int32_t * run_slots = a.meta + q4a_moe_meta_run_slots;
    int32_t *       ctr_a     = a.meta + q4a_moe_meta_ctr_a;

    const int tid        = it.tid();
    const int w32        = tid >> 5;
    const int l32        = tid & 31;
    const int wn         = w32 & 1;
    const int wk         = w32 >> 1;
    const int g16        = q4_group16(it);
    const int l16        = q4_lane16(it);
    const int spt        = a.k_il + (a.has_sh ? 1 : 0);
    const int prev_in_sg = (q4_lane(it) & ~7) | ((q4_lane(it) + 7) & 7);

    const uint8_t *  w_bytes = nullptr;
    const uint16_t * suh     = nullptr;
    const uint16_t * g_svh   = nullptr;
    const uint16_t * u_svh   = nullptr;
    const uint16_t * d_suh   = nullptr;
    if (exp < a.ne) {
        if (a.cpu_mask != nullptr && a.cpu_mask[exp] != 0) {
            return;
        }
        w_bytes = is_up ? q4k_moe_exl3_ptr(a.up, exp) : q4k_moe_exl3_ptr(a.gate, exp);
        if (w_bytes == nullptr) {
            return;
        }
        suh     = (is_up ? a.up.suh : a.gate.suh) + (size_t) exp * (size_t) a.n_embd;
        g_svh   = a.gate.svh + (size_t) exp * (size_t) a.n_ff;
        u_svh   = a.up.svh + (size_t) exp * (size_t) a.n_ff;
        d_suh   = a.down.suh + (size_t) exp * (size_t) a.n_ff;
    } else {
        w_bytes = is_up ? a.sh_up : a.sh_gate;
        if (w_bytes == nullptr) {
            return;
        }
        suh     = is_up ? a.sh_u_suh : a.sh_g_suh;
        g_svh   = a.sh_g_svh;
        u_svh   = a.sh_u_svh;
        d_suh   = a.sh_d_suh;
    }

    const size_t sh_a_n = a.T <= 1 ? 1024u : (a.T == 2 ? 2048u : (a.T == 3 ? 3072u : 4096u));
    const size_t sh_r_n = a.T >= 3 ? 1024u : 512u;
    float *      sh_A   = q4_lds_take<float>(lds, sh_a_n);
    float *      sh_red = q4_lds_take<float>(lds, sh_r_n);
    float4 *     sh_had = reinterpret_cast<float4 *>(sh_red);

    constexpr int    TWORDS     = 8 * K;
    const size_t     row_stride = (size_t) (a.n_ff >> 4) * (size_t) TWORDS;
    const uint32_t * B32        = reinterpret_cast<const uint32_t *>(w_bytes);
    const int        tile_base  = chunk * 8 + wn * 4;
    const int        col0       = wn * 64 + (l32 >> 3) * 16 + (l32 & 7);
    const int        kchunks    = a.n_embd >> 7;
    const float      k_inv      = q4k_exl3_k_inv();
    const float      k_resid    = q4k_exl3_k_resid();
    float *          gu_dst     = is_up ? a.gu_u : a.gu_g;

    if (TC == 1 || nrows == 1) {
        const int s0   = run_slots[off];
        const int row0 = s0 / spt;
        float     fa0[1] = {0.0f}, fa1[1] = {0.0f};
        float     sum_a = 0.0f;
        for (int ch_off = 0; ch_off < kchunks; ch_off += 8) {
            const int cur_kc = (kchunks - ch_off) < 8 ? (kchunks - ch_off) : 8;
            const int ch_lim = (cur_kc + 3) & ~3;
            if (ch_off > 0) {
                q4_sync(it);
            }
            float local_sum = 0.0f;
            for (int ch = w32; ch < ch_lim; ch += 4) {
                float     v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                const int base = (ch_off + ch) * 128 + (l32 << 2);
                if (ch < cur_kc) {
                    const float4 xv = *reinterpret_cast<const float4 *>(a.x + (size_t) row0 * (size_t) a.ldx + base);
                    const uint2  sv = *reinterpret_cast<const uint2 *>(suh + base);
                    const float2 s0f = q4_f16x2_to_f32x2(sv.x);
                    const float2 s1f = q4_f16x2_to_f32x2(sv.y);
                    v0               = xv.x * s0f.x;
                    v1               = xv.y * s0f.y;
                    v2               = xv.z * s1f.x;
                    v3               = xv.w * s1f.y;
                }
                q4k_exl3_had128_reg(it, v0, v1, v2, v3, l32, sh_had);
                if (ch < cur_kc) {
                    local_sum += (v0 + v1) + (v2 + v3);
                    *reinterpret_cast<float4 *>(sh_A + ((size_t) ch << 7) + (size_t) (l32 << 2)) =
                        make_float4(v0, v1, v2, v3);
                }
            }
            const float s16 = q4_sum16(it, local_sum);
            if (l16 == 0) {
                sh_red[g16] = s16;
            }
            q4_sync(it);
            sum_a += ((sh_red[0] + sh_red[1]) + (sh_red[2] + sh_red[3])) +
                     ((sh_red[4] + sh_red[5]) + (sh_red[6] + sh_red[7]));
            q4_sync(it);

            const int        cur_nrows = cur_kc << 3;
            const int        mid       = cur_nrows >> 1;
            const int        r_begin   = wk ? mid : 0;
            const int        r_end     = wk ? cur_nrows : mid;
            const int        kb_start  = (ch_off << 3) + r_begin;
            const uint32_t * bp        = B32 + (size_t) kb_start * row_stride + (size_t) tile_base * (size_t) TWORDS;
            q4k_moe_stream_4tiles<K, 1>(it, bp, row_stride, sh_A, 0u, r_begin, r_end, l32, prev_in_sg, 1, fa0, fa1);
        }
        sh_red[wk * 128 + col0]     = fa0[0];
        sh_red[wk * 128 + col0 + 8] = fa1[0];
        q4_sync(it);
        gu_dst[(size_t) s0 * (size_t) a.n_ff + (size_t) (chunk * 128 + tid)] =
            q4_fma(k_inv, sh_red[tid] + sh_red[128 + tid], k_resid * sum_a);
    } else if constexpr (TC >= 2) {
        if (TC == 2 || nrows == 2) {
        const int s0     = run_slots[off];
        const int s1     = run_slots[off + 1];
        const int rw[2]  = {s0 / spt, s1 / spt};
        float     fa0[2] = {0.0f, 0.0f}, fa1[2] = {0.0f, 0.0f}, sum_a[2] = {0.0f, 0.0f};
        for (int ch_off = 0; ch_off < kchunks; ch_off += 8) {
            const int cur_kc = (kchunks - ch_off) < 8 ? (kchunks - ch_off) : 8;
            const int ch_lim = (cur_kc + 3) & ~3;
            if (ch_off > 0) {
                q4_sync(it);
            }
            float s16_q[2];
            Q4_UNROLL
            for (int q = 0; q < 2; ++q) {
                float local_sum = 0.0f;
                for (int ch = w32; ch < ch_lim; ch += 4) {
                    float     v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                    const int base = (ch_off + ch) * 128 + (l32 << 2);
                    if (ch < cur_kc) {
                        const float4 xv =
                            *reinterpret_cast<const float4 *>(a.x + (size_t) rw[q] * (size_t) a.ldx + base);
                        const uint2  sv  = *reinterpret_cast<const uint2 *>(suh + base);
                        const float2 s0f = q4_f16x2_to_f32x2(sv.x);
                        const float2 s1f = q4_f16x2_to_f32x2(sv.y);
                        v0               = xv.x * s0f.x;
                        v1               = xv.y * s0f.y;
                        v2               = xv.z * s1f.x;
                        v3               = xv.w * s1f.y;
                    }
                    q4k_exl3_had128_reg(it, v0, v1, v2, v3, l32, sh_had);
                    if (ch < cur_kc) {
                        local_sum += (v0 + v1) + (v2 + v3);
                        *reinterpret_cast<float4 *>(sh_A + (size_t) q * 1024u + ((size_t) ch << 7) +
                                                    (size_t) (l32 << 2)) = make_float4(v0, v1, v2, v3);
                    }
                }
                s16_q[q] = q4_sum16(it, local_sum);
            }
            if constexpr (Q4_WARP < 32) {
                q4_sync(it);
            }
            if (l16 == 0) {
                sh_red[g16]     = s16_q[0];
                sh_red[8 + g16] = s16_q[1];
            }
            q4_sync(it);
            Q4_UNROLL
            for (int q = 0; q < 2; ++q) {
                sum_a[q] += ((sh_red[q * 8 + 0] + sh_red[q * 8 + 1]) + (sh_red[q * 8 + 2] + sh_red[q * 8 + 3])) +
                            ((sh_red[q * 8 + 4] + sh_red[q * 8 + 5]) + (sh_red[q * 8 + 6] + sh_red[q * 8 + 7]));
            }
            const int        cur_nrows = cur_kc << 3;
            const int        mid       = cur_nrows >> 1;
            const int        r_begin   = wk ? mid : 0;
            const int        r_end     = wk ? cur_nrows : mid;
            const int        kb_start  = (ch_off << 3) + r_begin;
            const uint32_t * bp        = B32 + (size_t) kb_start * row_stride + (size_t) tile_base * (size_t) TWORDS;
            q4k_moe_stream_4tiles<K, 2>(it, bp, row_stride, sh_A, 1024u, r_begin, r_end, l32, prev_in_sg, 2, fa0, fa1);
        }
        q4_sync(it);
        Q4_UNROLL
        for (int q = 0; q < 2; ++q) {
            sh_red[(wk * 2 + q) * 128 + col0]     = fa0[q];
            sh_red[(wk * 2 + q) * 128 + col0 + 8] = fa1[q];
        }
        q4_sync(it);
        Q4_UNROLL
        for (int q = 0; q < 2; ++q) {
            const int sq = q == 0 ? s0 : s1;
            gu_dst[(size_t) sq * (size_t) a.n_ff + (size_t) (chunk * 128 + tid)] =
                q4_fma(k_inv, sh_red[q * 128 + tid] + sh_red[(2 + q) * 128 + tid], k_resid * sum_a[q]);
        }
        } else if constexpr (TC >= 4) {
        for (int r0_idx = 0; r0_idx < nrows; r0_idx += 4) {
            const int rn = (nrows - r0_idx) < 4 ? (nrows - r0_idx) : 4;
            int       sl[4], rw[4];
            Q4_UNROLL
            for (int q = 0; q < 4; ++q) {
                sl[q] = q < rn ? run_slots[off + r0_idx + q] : run_slots[off + r0_idx];
                rw[q] = sl[q] / spt;
            }
            float fa0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float fa1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float sum_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int ch_off = 0; ch_off < kchunks; ch_off += 8) {
                const int cur_kc = (kchunks - ch_off) < 8 ? (kchunks - ch_off) : 8;
                const int ch_lim = (cur_kc + 3) & ~3;
                if (ch_off > 0 || r0_idx > 0) {
                    q4_sync(it);
                }
                float s16_q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                Q4_UNROLL
                for (int q = 0; q < 4; ++q) {
                    if (q < rn) {
                        float local_sum = 0.0f;
                        for (int ch = w32; ch < ch_lim; ch += 4) {
                            float     v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                            const int base = (ch_off + ch) * 128 + (l32 << 2);
                            if (ch < cur_kc) {
                                const float4 xv =
                                    *reinterpret_cast<const float4 *>(a.x + (size_t) rw[q] * (size_t) a.ldx + base);
                                const uint2  sv  = *reinterpret_cast<const uint2 *>(suh + base);
                                const float2 s0f = q4_f16x2_to_f32x2(sv.x);
                                const float2 s1f = q4_f16x2_to_f32x2(sv.y);
                                v0               = xv.x * s0f.x;
                                v1               = xv.y * s0f.y;
                                v2               = xv.z * s1f.x;
                                v3               = xv.w * s1f.y;
                            }
                            q4k_exl3_had128_reg(it, v0, v1, v2, v3, l32, sh_had);
                            if (ch < cur_kc) {
                                local_sum += (v0 + v1) + (v2 + v3);
                                *reinterpret_cast<float4 *>(sh_A + (size_t) q * 1024u + ((size_t) ch << 7) +
                                                            (size_t) (l32 << 2)) = make_float4(v0, v1, v2, v3);
                            }
                        }
                        s16_q[q] = q4_sum16(it, local_sum);
                    }
                }
                if constexpr (Q4_WARP < 32) {
                    q4_sync(it);
                }
                if (l16 == 0) {
                    Q4_UNROLL
                    for (int q = 0; q < 4; ++q) {
                        if (q < rn) {
                            sh_red[q * 8 + g16] = s16_q[q];
                        }
                    }
                }
                q4_sync(it);
                Q4_UNROLL
                for (int q = 0; q < 4; ++q) {
                    if (q < rn) {
                        sum_a[q] += ((sh_red[q * 8 + 0] + sh_red[q * 8 + 1]) + (sh_red[q * 8 + 2] + sh_red[q * 8 + 3])) +
                                    ((sh_red[q * 8 + 4] + sh_red[q * 8 + 5]) + (sh_red[q * 8 + 6] + sh_red[q * 8 + 7]));
                    }
                }
                const int        cur_nrows = cur_kc << 3;
                const int        mid       = cur_nrows >> 1;
                const int        r_begin   = wk ? mid : 0;
                const int        r_end     = wk ? cur_nrows : mid;
                const int        kb_start  = (ch_off << 3) + r_begin;
                const uint32_t * bp = B32 + (size_t) kb_start * row_stride + (size_t) tile_base * (size_t) TWORDS;
                q4k_moe_stream_4tiles<K, 4>(it, bp, row_stride, sh_A, 1024u, r_begin, r_end, l32, prev_in_sg, rn, fa0,
                                            fa1);
            }
            q4_sync(it);
            Q4_UNROLL
            for (int q = 0; q < 4; ++q) {
                if (q < rn) {
                    sh_red[(wk * 4 + q) * 128 + col0]     = fa0[q];
                    sh_red[(wk * 4 + q) * 128 + col0 + 8] = fa1[q];
                }
            }
            q4_sync(it);
            Q4_UNROLL
            for (int q = 0; q < 4; ++q) {
                if (q < rn) {
                    gu_dst[(size_t) sl[q] * (size_t) a.n_ff + (size_t) (chunk * 128 + tid)] =
                        q4_fma(k_inv, sh_red[q * 128 + tid] + sh_red[(4 + q) * 128 + tid], k_resid * sum_a[q]);
                }
            }
        }
        }
    }

    q4_threadfence();
    q4_sync(it);

    // Epilogue: the 2nd block to finish a 128-col chunk (gate + up) runs parallel warp-0/1 Had128 + svh + SwiGLU
    // + d_suh + Had128 into act_had.
    for (int r = 0; r < nrows; ++r) {
        const int s = run_slots[off + r];
        if (tid == 0) {
            reinterpret_cast<int32_t *>(sh_red)[0] = (q4_atomic_add(&ctr_a[s * n_ch + chunk], 1) == 1) ? 1 : 0;
        }
        q4_sync(it);
        const int is_last = reinterpret_cast<int32_t *>(sh_red)[0];
        q4_sync(it);
        if (is_last) {
            const int    col = chunk * 128 + (l32 << 2);
            const size_t go  = (size_t) s * (size_t) a.n_ff + (size_t) col;
            if constexpr (Q4_WARP >= 32) {
                if (w32 == 0) {
                    float g0 = q4_ldcg_f32(a.gu_g + go + 0);
                    float g1 = q4_ldcg_f32(a.gu_g + go + 1);
                    float g2 = q4_ldcg_f32(a.gu_g + go + 2);
                    float g3 = q4_ldcg_f32(a.gu_g + go + 3);
                    q4k_exl3_had128_reg(it, g0, g1, g2, g3, l32, sh_had);
                    const uint2  svg = *reinterpret_cast<const uint2 *>(g_svh + col);
                    const float2 sg0 = q4_f16x2_to_f32x2(svg.x);
                    const float2 sg1 = q4_f16x2_to_f32x2(svg.y);
                    *reinterpret_cast<float4 *>(sh_A + (size_t) (l32 << 2)) =
                        make_float4(g0 * sg0.x, g1 * sg0.y, g2 * sg1.x, g3 * sg1.y);
                } else if (w32 == 1) {
                    float u0 = q4_ldcg_f32(a.gu_u + go + 0);
                    float u1 = q4_ldcg_f32(a.gu_u + go + 1);
                    float u2 = q4_ldcg_f32(a.gu_u + go + 2);
                    float u3 = q4_ldcg_f32(a.gu_u + go + 3);
                    q4k_exl3_had128_reg(it, u0, u1, u2, u3, l32, sh_had);
                    const uint2  svu = *reinterpret_cast<const uint2 *>(u_svh + col);
                    const float2 su0 = q4_f16x2_to_f32x2(svu.x);
                    const float2 su1 = q4_f16x2_to_f32x2(svu.y);
                    *reinterpret_cast<float4 *>(sh_A + 128u + (size_t) (l32 << 2)) =
                        make_float4(u0 * su0.x, u1 * su0.y, u2 * su1.x, u3 * su1.y);
                }
                q4_sync(it);
                if (w32 == 0) {
                    const float4 g4  = *reinterpret_cast<const float4 *>(sh_A + (size_t) (l32 << 2));
                    const float4 u4  = *reinterpret_cast<const float4 *>(sh_A + 128u + (size_t) (l32 << 2));
                    const uint2  dsv = *reinterpret_cast<const uint2 *>(d_suh + col);
                    const float2 ds0 = q4_f16x2_to_f32x2(dsv.x);
                    const float2 ds1 = q4_f16x2_to_f32x2(dsv.y);
                    float        a0  = q4_fast_silu(g4.x) * u4.x * ds0.x;
                    float        a1  = q4_fast_silu(g4.y) * u4.y * ds0.y;
                    float        a2  = q4_fast_silu(g4.z) * u4.z * ds1.x;
                    float        a3  = q4_fast_silu(g4.w) * u4.w * ds1.y;
                    q4k_exl3_had128_reg(it, a0, a1, a2, a3, l32, sh_had);
                    *reinterpret_cast<float4 *>(a.act_had + go) = make_float4(a0, a1, a2, a3);
                }
            } else {
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                if (w32 == 0) {
                    g0 = q4_ldcg_f32(a.gu_g + go + 0);
                    g1 = q4_ldcg_f32(a.gu_g + go + 1);
                    g2 = q4_ldcg_f32(a.gu_g + go + 2);
                    g3 = q4_ldcg_f32(a.gu_g + go + 3);
                    u0 = q4_ldcg_f32(a.gu_u + go + 0);
                    u1 = q4_ldcg_f32(a.gu_u + go + 1);
                    u2 = q4_ldcg_f32(a.gu_u + go + 2);
                    u3 = q4_ldcg_f32(a.gu_u + go + 3);
                }
                q4k_exl3_had128_reg(it, g0, g1, g2, g3, l32, sh_had);
                q4k_exl3_had128_reg(it, u0, u1, u2, u3, l32, sh_had);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (w32 == 0) {
                    const uint2  svg = *reinterpret_cast<const uint2 *>(g_svh + col);
                    const float2 sg0 = q4_f16x2_to_f32x2(svg.x);
                    const float2 sg1 = q4_f16x2_to_f32x2(svg.y);
                    const uint2  svu = *reinterpret_cast<const uint2 *>(u_svh + col);
                    const float2 su0 = q4_f16x2_to_f32x2(svu.x);
                    const float2 su1 = q4_f16x2_to_f32x2(svu.y);
                    const uint2  dsv = *reinterpret_cast<const uint2 *>(d_suh + col);
                    const float2 ds0 = q4_f16x2_to_f32x2(dsv.x);
                    const float2 ds1 = q4_f16x2_to_f32x2(dsv.y);
                    a0               = q4_fast_silu(g0 * sg0.x) * (u0 * su0.x) * ds0.x;
                    a1               = q4_fast_silu(g1 * sg0.y) * (u1 * su0.y) * ds0.y;
                    a2               = q4_fast_silu(g2 * sg1.x) * (u2 * su1.x) * ds1.x;
                    a3               = q4_fast_silu(g3 * sg1.y) * (u3 * su1.y) * ds1.y;
                }
                q4k_exl3_had128_reg(it, a0, a1, a2, a3, l32, sh_had);
                if (w32 == 0) {
                    *reinterpret_cast<float4 *>(a.act_had + go) = make_float4(a0, a1, a2, a3);
                }
            }
        }
        if (r + 1 < nrows) {
            q4_sync(it);
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Kernel 4: Stage B - down 4-tile-per-warp dp4a + Had128 + d_svh + weighted combine directly into a.out.
// Grid: (max_runs * (n_embd / 128)), NT = 128 (2 warps on N = 128 cols x 2 warps on K).
// SMEM: 1024 floats (sh_A: 4 KB) + 512 floats (sh_red / sh_had: 2 KB) = 6 KB.
inline size_t q4k_moe_dp4a_b_lds(int T = 2) {
    const size_t sh_a = T <= 1 ? 512u : (T == 2 ? 1024u : 2048u);
    const size_t sh_r = T >= 3 ? 1024u : 512u;
    return (sh_a + sh_r) * sizeof(float);
}

template <int NT, int K, int TC = 4>
Q4_DEV void q4k_moe_dp4a_b(const q4_item & it, unsigned char * lds, const q4a_moe_exl3 & a) {
    static_assert(NT == 128, "q4k_moe_dp4a_b: NT = 128");
    static_assert(K >= 1 && K <= 4, "q4k_moe_dp4a_b: K = 1..4");
    static_assert(TC == 1 || TC == 2 || TC == 4, "q4k_moe_dp4a_b: TC = 1, 2, or 4");

    const int ng      = a.n_embd >> 7;
    const int chunk   = it.bx() % ng;
    const int run_idx = it.bx() / ng;

    const int32_t n_runs = a.meta[q4a_moe_meta_n_runs];
    if (run_idx >= n_runs) {
        return;
    }

    const int32_t   exp       = a.meta[q4a_moe_meta_run_exp + run_idx];
    const int32_t   off       = a.meta[q4a_moe_meta_run_off + run_idx];
    const int32_t   nrows     = a.meta[q4a_moe_meta_run_len + run_idx];
    const int32_t * run_slots = a.meta + q4a_moe_meta_run_slots;
    int32_t *       ctr_b     = a.meta + a.ctr_b_off;

    const int tid        = it.tid();
    const int w32        = tid >> 5;
    const int l32        = tid & 31;
    const int wn         = w32 & 1;
    const int wk         = w32 >> 1;
    const int g16        = q4_group16(it);
    const int l16        = q4_lane16(it);
    const int spt        = a.k_il + (a.has_sh ? 1 : 0);
    const int prev_in_sg = (q4_lane(it) & ~7) | ((q4_lane(it) + 7) & 7);

    const uint8_t *  w_bytes = exp < a.ne ? q4k_moe_exl3_ptr(a.down, exp) : a.sh_down;
    const uint16_t * d_svh   = exp < a.ne ? (a.down.svh + (size_t) exp * (size_t) a.n_embd) : a.sh_d_svh;

    const size_t sh_a_n = a.T <= 1 ? 512u : (a.T == 2 ? 1024u : 2048u);
    const size_t sh_r_n = a.T >= 3 ? 1024u : 512u;
    float *      sh_A   = q4_lds_take<float>(lds, sh_a_n);
    float *      sh_red = q4_lds_take<float>(lds, sh_r_n);
    float4 *     sh_had = reinterpret_cast<float4 *>(sh_red);

    const bool skip_cpu = a.cpu_mask != nullptr && exp < a.ne && a.cpu_mask[exp] != 0;
    if (w_bytes == nullptr || skip_cpu) {
        // Remote TP rank or CPU RPC worker owns this expert: write 0.0f so the arrival-counter epilogue sums cleanly.
        for (int r = 0; r < nrows; ++r) {
            const int s = run_slots[off + r];
            a.d_out[(size_t) s * (size_t) a.n_embd + (size_t) (chunk * 128 + tid)] = 0.0f;
        }
    } else {
    constexpr int    TWORDS     = 8 * K;
    const size_t     row_stride = (size_t) (a.n_embd >> 4) * (size_t) TWORDS;
    const uint32_t * B32        = reinterpret_cast<const uint32_t *>(w_bytes);
    const int        tile_base  = chunk * 8 + wn * 4;
    const int        col0       = wn * 64 + (l32 >> 3) * 16 + (l32 & 7);
    const int        kchunks    = a.n_ff >> 7;
    const float      k_inv      = q4k_exl3_k_inv();
    const float      k_resid    = q4k_exl3_k_resid();

    const int    out_base = chunk * 128 + (l32 << 2);
    const uint2  sv       = *reinterpret_cast<const uint2 *>(d_svh + out_base);
    const float2 s0f      = q4_f16x2_to_f32x2(sv.x);
    const float2 s1f      = q4_f16x2_to_f32x2(sv.y);

    if (TC == 1 || nrows == 1) {
        const int   s0     = run_slots[off];
        const float wt0    = a.wts[s0];
        float       fa0[1] = {0.0f}, fa1[1] = {0.0f};
        float       sum_a = 0.0f;
        for (int ch_off = 0; ch_off < kchunks; ch_off += 4) {
            const int cur_kc = (kchunks - ch_off) < 4 ? (kchunks - ch_off) : 4;
            const int n4     = cur_kc << 5;  // cur_kc * 32 float4s
            if (ch_off > 0) {
                q4_sync(it);
            }
            const float4 * src4 =
                reinterpret_cast<const float4 *>(a.act_had + (size_t) s0 * (size_t) a.n_ff + (size_t) (ch_off << 7));
            float4 * dst4      = reinterpret_cast<float4 *>(sh_A);
            float    local_sum = 0.0f;
            for (int i = tid; i < n4; i += NT) {
                const float4 v = src4[i];
                dst4[i]        = v;
                local_sum += (v.x + v.y) + (v.z + v.w);
            }
            const float s16 = q4_sum16(it, local_sum);
            if (l16 == 0) {
                sh_red[g16] = s16;
            }
            q4_sync(it);
            sum_a += ((sh_red[0] + sh_red[1]) + (sh_red[2] + sh_red[3])) +
                     ((sh_red[4] + sh_red[5]) + (sh_red[6] + sh_red[7]));
            q4_sync(it);

            const int        cur_nrows = cur_kc << 3;
            const int        mid       = cur_nrows >> 1;
            const int        r_begin   = wk ? mid : 0;
            const int        r_end     = wk ? cur_nrows : mid;
            const int        kb_start  = (ch_off << 3) + r_begin;
            const uint32_t * bp        = B32 + (size_t) kb_start * row_stride + (size_t) tile_base * (size_t) TWORDS;
            q4k_moe_stream_4tiles<K, 1>(it, bp, row_stride, sh_A, 0u, r_begin, r_end, l32, prev_in_sg, 1, fa0, fa1);
        }
        sh_red[wk * 128 + col0]     = fa0[0];
        sh_red[wk * 128 + col0 + 8] = fa1[0];
        q4_sync(it);
        sh_A[tid] = q4_fma(k_inv, sh_red[tid] + sh_red[128 + tid], k_resid * sum_a);
        q4_sync(it);
        if constexpr (Q4_WARP >= 32) {
            if (w32 == 0) {
                float4 v = *reinterpret_cast<const float4 *>(sh_A + (size_t) (l32 << 2));
                q4k_exl3_had128_reg(it, v.x, v.y, v.z, v.w, l32, sh_had);
                v.x *= s0f.x * wt0;
                v.y *= s0f.y * wt0;
                v.z *= s1f.x * wt0;
                v.w *= s1f.y * wt0;
                *reinterpret_cast<float4 *>(a.d_out + (size_t) s0 * (size_t) a.n_embd + out_base) = v;
            }
        } else {
            float4 v = w32 == 0 ? *reinterpret_cast<const float4 *>(sh_A + (size_t) (l32 << 2))
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            q4k_exl3_had128_reg(it, v.x, v.y, v.z, v.w, l32, sh_had);
            if (w32 == 0) {
                v.x *= s0f.x * wt0;
                v.y *= s0f.y * wt0;
                v.z *= s1f.x * wt0;
                v.w *= s1f.y * wt0;
                *reinterpret_cast<float4 *>(a.d_out + (size_t) s0 * (size_t) a.n_embd + out_base) = v;
            }
        }
    } else if constexpr (TC >= 2) {
        if (TC == 2 || nrows == 2) {
        const int s[2]   = {run_slots[off], run_slots[off + 1]};
        float     fa0[2] = {0.0f, 0.0f}, fa1[2] = {0.0f, 0.0f}, sum_a[2] = {0.0f, 0.0f};
        for (int ch_off = 0; ch_off < kchunks; ch_off += 4) {
            const int cur_kc = (kchunks - ch_off) < 4 ? (kchunks - ch_off) : 4;
            const int n4     = cur_kc << 5;
            if (ch_off > 0) {
                q4_sync(it);
            }
            Q4_UNROLL
            for (int q = 0; q < 2; ++q) {
                const float4 * src4 = reinterpret_cast<const float4 *>(
                    a.act_had + (size_t) s[q] * (size_t) a.n_ff + (size_t) (ch_off << 7));
                float4 * dst4      = reinterpret_cast<float4 *>(sh_A + (size_t) q * 512u);
                float    local_sum = 0.0f;
                for (int i = tid; i < n4; i += NT) {
                    const float4 v = src4[i];
                    dst4[i]        = v;
                    local_sum += (v.x + v.y) + (v.z + v.w);
                }
                const float s16 = q4_sum16(it, local_sum);
                if (l16 == 0) {
                    sh_red[q * 8 + g16] = s16;
                }
            }
            q4_sync(it);
            Q4_UNROLL
            for (int q = 0; q < 2; ++q) {
                sum_a[q] += ((sh_red[q * 8 + 0] + sh_red[q * 8 + 1]) + (sh_red[q * 8 + 2] + sh_red[q * 8 + 3])) +
                            ((sh_red[q * 8 + 4] + sh_red[q * 8 + 5]) + (sh_red[q * 8 + 6] + sh_red[q * 8 + 7]));
            }
            const int        cur_nrows = cur_kc << 3;
            const int        mid       = cur_nrows >> 1;
            const int        r_begin   = wk ? mid : 0;
            const int        r_end     = wk ? cur_nrows : mid;
            const int        kb_start  = (ch_off << 3) + r_begin;
            const uint32_t * bp        = B32 + (size_t) kb_start * row_stride + (size_t) tile_base * (size_t) TWORDS;
            q4k_moe_stream_4tiles<K, 2>(it, bp, row_stride, sh_A, 512u, r_begin, r_end, l32, prev_in_sg, 2, fa0, fa1);
        }
        q4_sync(it);
        Q4_UNROLL
        for (int q = 0; q < 2; ++q) {
            sh_red[(wk * 2 + q) * 128 + col0]     = fa0[q];
            sh_red[(wk * 2 + q) * 128 + col0 + 8] = fa1[q];
        }
        q4_sync(it);
        Q4_UNROLL
        for (int q = 0; q < 2; ++q) {
            sh_A[q * 128 + tid] = q4_fma(k_inv, sh_red[q * 128 + tid] + sh_red[(2 + q) * 128 + tid], k_resid * sum_a[q]);
        }
        q4_sync(it);
        if constexpr (Q4_WARP >= 32) {
            if (w32 < 2) {
                const int   sw = w32 == 0 ? s[0] : s[1];
                const float wt = a.wts[sw];
                float4      v  = *reinterpret_cast<const float4 *>(sh_A + (size_t) w32 * 128u + (size_t) (l32 << 2));
                q4k_exl3_had128_reg(it, v.x, v.y, v.z, v.w, l32, sh_had);
                v.x *= s0f.x * wt;
                v.y *= s0f.y * wt;
                v.z *= s1f.x * wt;
                v.w *= s1f.y * wt;
                *reinterpret_cast<float4 *>(a.d_out + (size_t) sw * (size_t) a.n_embd + out_base) = v;
            }
        } else {
            float4 v = w32 < 2
                           ? *reinterpret_cast<const float4 *>(sh_A + (size_t) w32 * 128u + (size_t) (l32 << 2))
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            q4k_exl3_had128_reg(it, v.x, v.y, v.z, v.w, l32, sh_had);
            if (w32 < 2) {
                const int   sw = w32 == 0 ? s[0] : s[1];
                const float wt = a.wts[sw];
                v.x *= s0f.x * wt;
                v.y *= s0f.y * wt;
                v.z *= s1f.x * wt;
                v.w *= s1f.y * wt;
                *reinterpret_cast<float4 *>(a.d_out + (size_t) sw * (size_t) a.n_embd + out_base) = v;
            }
        }
        } else if constexpr (TC >= 4) {
        for (int r0_idx = 0; r0_idx < nrows; r0_idx += 4) {
            const int rn = (nrows - r0_idx) < 4 ? (nrows - r0_idx) : 4;
            int       s[4];
            Q4_UNROLL
            for (int q = 0; q < 4; ++q) {
                s[q] = q < rn ? run_slots[off + r0_idx + q] : run_slots[off + r0_idx];
            }
            float fa0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float fa1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float sum_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int ch_off = 0; ch_off < kchunks; ch_off += 4) {
                const int cur_kc = (kchunks - ch_off) < 4 ? (kchunks - ch_off) : 4;
                const int n4     = cur_kc << 5;
                if (ch_off > 0 || r0_idx > 0) {
                    q4_sync(it);
                }
                Q4_UNROLL
                for (int q = 0; q < 4; ++q) {
                    if (q < rn) {
                        const float4 * src4 = reinterpret_cast<const float4 *>(
                            a.act_had + (size_t) s[q] * (size_t) a.n_ff + (size_t) (ch_off << 7));
                        float4 * dst4      = reinterpret_cast<float4 *>(sh_A + (size_t) q * 512u);
                        float    local_sum = 0.0f;
                        for (int i = tid; i < n4; i += NT) {
                            const float4 v = src4[i];
                            dst4[i]        = v;
                            local_sum += (v.x + v.y) + (v.z + v.w);
                        }
                        const float s16 = q4_sum16(it, local_sum);
                        if (l16 == 0) {
                            sh_red[q * 8 + g16] = s16;
                        }
                    }
                }
                q4_sync(it);
                Q4_UNROLL
                for (int q = 0; q < 4; ++q) {
                    if (q < rn) {
                        sum_a[q] += ((sh_red[q * 8 + 0] + sh_red[q * 8 + 1]) + (sh_red[q * 8 + 2] + sh_red[q * 8 + 3])) +
                                    ((sh_red[q * 8 + 4] + sh_red[q * 8 + 5]) + (sh_red[q * 8 + 6] + sh_red[q * 8 + 7]));
                    }
                }
                const int        cur_nrows = cur_kc << 3;
                const int        mid       = cur_nrows >> 1;
                const int        r_begin   = wk ? mid : 0;
                const int        r_end     = wk ? cur_nrows : mid;
                const int        kb_start  = (ch_off << 3) + r_begin;
                const uint32_t * bp = B32 + (size_t) kb_start * row_stride + (size_t) tile_base * (size_t) TWORDS;
                q4k_moe_stream_4tiles<K, 4>(it, bp, row_stride, sh_A, 512u, r_begin, r_end, l32, prev_in_sg, rn, fa0,
                                            fa1);
            }
            q4_sync(it);
            Q4_UNROLL
            for (int q = 0; q < 4; ++q) {
                if (q < rn) {
                    sh_red[(wk * 4 + q) * 128 + col0]     = fa0[q];
                    sh_red[(wk * 4 + q) * 128 + col0 + 8] = fa1[q];
                }
            }
            q4_sync(it);
            Q4_UNROLL
            for (int q = 0; q < 4; ++q) {
                if (q < rn) {
                    sh_A[q * 128 + tid] =
                        q4_fma(k_inv, sh_red[q * 128 + tid] + sh_red[(4 + q) * 128 + tid], k_resid * sum_a[q]);
                }
            }
            q4_sync(it);
            if constexpr (Q4_WARP >= 32) {
                if (w32 < rn) {
                    const int   sw = run_slots[off + r0_idx + w32];
                    const float wt = a.wts[sw];
                    float4      v  = *reinterpret_cast<const float4 *>(sh_A + (size_t) w32 * 128u + (size_t) (l32 << 2));
                    q4k_exl3_had128_reg(it, v.x, v.y, v.z, v.w, l32, sh_had);
                    v.x *= s0f.x * wt;
                    v.y *= s0f.y * wt;
                    v.z *= s1f.x * wt;
                    v.w *= s1f.y * wt;
                    *reinterpret_cast<float4 *>(a.d_out + (size_t) sw * (size_t) a.n_embd + out_base) = v;
                }
            } else {
                float4 v = w32 < rn
                               ? *reinterpret_cast<const float4 *>(sh_A + (size_t) w32 * 128u + (size_t) (l32 << 2))
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                q4k_exl3_had128_reg(it, v.x, v.y, v.z, v.w, l32, sh_had);
                if (w32 < rn) {
                    const int   sw = run_slots[off + r0_idx + w32];
                    const float wt = a.wts[sw];
                    v.x *= s0f.x * wt;
                    v.y *= s0f.y * wt;
                    v.z *= s1f.x * wt;
                    v.w *= s1f.y * wt;
                    *reinterpret_cast<float4 *>(a.d_out + (size_t) sw * (size_t) a.n_embd + out_base) = v;
                }
            }
            if (r0_idx + 4 < nrows) {
                q4_sync(it);
            }
        }
        }
    }
    }  // end if (w_bytes != nullptr)

    q4_threadfence();
    q4_sync(it);

    // Epilogue: the last expert to finish (row, chunk) sums all spt weighted d_out slots in fixed slot order into out.
    for (int r = 0; r < nrows; ++r) {
        const int s   = run_slots[off + r];
        const int row = s / spt;
        if (tid == 0) {
            reinterpret_cast<int32_t *>(sh_red)[0] =
                (q4_atomic_add(&ctr_b[row * ng + chunk], 1) == spt - 1) ? 1 : 0;
        }
        q4_sync(it);
        const int is_last = reinterpret_cast<int32_t *>(sh_red)[0];
        q4_sync(it);
        if (is_last) {
            const int col = chunk * 128 + tid;
            float     o   = 0.0f;
            for (int j = 0; j < spt; ++j) {
                o += q4_ldcg_f32(a.d_out + (size_t) (row * spt + j) * (size_t) a.n_embd + (size_t) col);
            }
            a.out[(size_t) row * (size_t) a.ldo + (size_t) col] = o;
        }
        if (r + 1 < nrows) {
            q4_sync(it);
        }
    }
}

// Kernel 5: optional zero-copy CPU RPC merge (1 block of 256 threads). Exits immediately when n_jobs == 0;
// otherwise spins on host-mapped done_seq (already ready when overlapped behind VRAM experts) and adds CPU output.
template <int NT>
Q4_DEV void q4k_moe_cpu_merge(const q4_item & it, const q4a_moe_exl3 & a) {
    static_assert(NT == 256, "q4k_moe_cpu_merge: NT = 256");
    if (a.meta[q4a_moe_meta_cpu_njobs] <= 0) {
        return;
    }
    const int tid = it.tid();
    if (tid == 0) {
        const uint32_t   want = (uint32_t) a.meta[q4a_moe_meta_cpu_seq];
        const uint32_t * dp   = &a.cpu_rpc->done_seq;
        while (q4_ld_acq_sys_u32(dp) < want) {
        }
    }
    q4_sync(it);
    const int n4 = a.n_embd >> 2;
    for (int t = 0; t < a.T; ++t) {
        const float4 * src4 = reinterpret_cast<const float4 *>(a.cpu_rpc->out + (size_t) t * (size_t) a.n_embd);
        float4 *       dst4 = reinterpret_cast<float4 *>(a.out + (size_t) t * (size_t) a.ldo);
        for (int i = tid; i < n4; i += NT) {
            const float4 cv = q4_ld_cv_f4(src4 + i);
            const float4 gv = dst4[i];
            dst4[i]         = make_float4(gv.x + cv.x, gv.y + cv.y, gv.z + cv.z, gv.w + cv.w);
        }
    }
}

void q4g_moe_exl3_fast(q4g_stream_t s, const q4a_moe_exl3 & a);

// ================================================================================================================
// Batched Tensor-Core EXL3 MUL1 MoE prefill (T > 8, K = 1..8, cb == 2, ne <= 256, sm_70+).
constexpr int q4k_moe_pf_nt         = 256;
constexpr int q4k_moe_pf_x_stride   = 136;  // 128 + 8 for aligned conflict-free wmma loads
constexpr int q4k_moe_pf_plan_lds   = 512 * (int) sizeof(int32_t);

inline size_t q4k_moe_pf_a_lds() {
    // Phase 1: sh_x[64][136] (17408 B) + sh_w[128][72] (18432 B) + sh_tok[64] (256 B) = 36096 B.
    // Phase 2 overlays sh_g[32][128] (16384 B) + sh_u[32][128] (16384 B) = 32768 B.
    return (size_t) (64u * (size_t) q4k_moe_pf_x_stride + 128u * (size_t) q4k_exl3_tc_stride) * sizeof(uint16_t) +
           64u * sizeof(int32_t) + 128u;
}

inline size_t q4k_moe_pf_b_lds() {
    // sh_sc[64] (256 B) + overlaid (sh_a[64][72] + sh_w[128][72] = 27648 B) / (sh_c[32][128] = 16384 B).
    return 64u * sizeof(float) + (size_t) (64u + 128u) * (size_t) q4k_exl3_tc_stride * sizeof(uint16_t) + 128u;
}

// Prefill Kernel 1: FP32 softmax + top-k0 routing across all T tokens + per-expert histogram.
// Grid: (ceil(T / 16)), NT = 256 (16 groups of 16 lanes; all groups execute shuffles uniformly).
template <int NT>
Q4_DEV void q4k_moe_prefill_route(const q4_item & it, unsigned char * lds, const q4a_moe_exl3_prefill & a) {
    static_assert(NT == 256, "q4k_moe_prefill_route: NT = 256");
    (void) lds;
    const int     g      = q4_group16(it);
    const int     l      = q4_lane16(it);
    const int     t      = it.bx() * 16 + g;
    const int     live   = t < a.T ? 1 : 0;
    const float * x      = a.logits + (size_t) (live ? t : 0) * (size_t) a.ne;

    float v[16];
    float lm = q4_neg_inf();
    Q4_UNROLL
    for (int j = 0; j < 16; ++j) {
        const int i = l + 16 * j;
        v[j]        = i < a.ne ? x[i] : q4_neg_inf();
        lm          = fmaxf(lm, v[j]);
    }
    lm = q4_max16(it, lm);

    float esum = 0.0f;
    Q4_UNROLL
    for (int j = 0; j < 16; ++j) {
        const int i = l + 16 * j;
        v[j]        = i < a.ne ? q4_fast_expf(v[j] - lm) : 0.0f;
        esum += v[j];
    }
    const float inv = 1.0f / q4_sum16(it, esum);
    Q4_UNROLL
    for (int j = 0; j < 16; ++j) {
        v[j] *= inv;
    }

    uint32_t taken = 0u;
    int32_t  top_i[8];
    float    top_p[8];
    for (int k = 0; k < a.k0; ++k) {
        float bp = q4_neg_inf();
        int   bi = 0x7fffffff;
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            const int i = l + 16 * j;
            if (i < a.ne && ((taken >> j) & 1u) == 0u && (v[j] > bp || (v[j] == bp && i < bi))) {
                bp = v[j];
                bi = i;
            }
        }
        Q4_UNROLL
        for (int m = 1; m < 16; m <<= 1) {
            const float op = q4_shfl_xor(it, bp, m);
            const int   oi = q4_shfl_xor(it, bi, m);
            if (op > bp || (op == bp && oi < bi)) {
                bp = op;
                bi = oi;
            }
        }
        if ((bi & 15) == l) {
            taken |= 1u << (bi >> 4);
        }
        if (k < 8) {
            top_i[k] = bi;
            top_p[k] = bp;
        }
    }

    if (live && l == 0) {
        float sum_k = 0.0f;
        for (int k = 0; k < a.k0; ++k) {
            sum_k += top_p[k];
        }
        const float invc = 1.0f / fmaxf(sum_k, 6.103515625e-5f);
        const int   s0   = t * a.k_il;
        for (int k = 0; k < a.k_il; ++k) {
            const int32_t e = top_i[k];
            a.sel[s0 + k]   = e;
            a.wts[s0 + k]   = top_p[k] * invc;
            q4_atomic_add(a.exp_cnt + e, 1);
        }
    }
}

// Prefill Kernel 2: exclusive prefix sums for expert offsets and BM=64 tile worklist + routing count update.
// Grid: (1), NT = 256.
template <int NT>
Q4_DEV void q4k_moe_prefill_plan(const q4_item & it, unsigned char * lds, const q4a_moe_exl3_prefill & a) {
    static_assert(NT == 256, "q4k_moe_prefill_plan: NT = 256");
    int32_t * sh_c = q4_lds_take<int32_t>(lds, 256u);
    int32_t * sh_t = q4_lds_take<int32_t>(lds, 256u);
    const int tid  = it.tid();

    const int32_t c      = tid < a.ne ? a.exp_cnt[tid] : 0;
    const bool    is_cpu = a.cpu_mask != nullptr && tid < a.ne && a.cpu_mask[tid] != 0;
    const int32_t nt     = is_cpu ? 0 : ((c + 63) >> 6);
    if (a.counts != nullptr && tid < a.ne && c > 0) {
        q4_atomic_add(a.counts + tid, (uint32_t) c);
    }

    sh_c[tid] = c;
    sh_t[tid] = nt;
    q4_sync(it);

    for (int step = 1; step < 256; step <<= 1) {
        const int32_t vc = tid >= step ? sh_c[tid - step] : 0;
        const int32_t vt = tid >= step ? sh_t[tid - step] : 0;
        q4_sync(it);
        sh_c[tid] += vc;
        sh_t[tid] += vt;
        q4_sync(it);
    }

    const int32_t off  = sh_c[tid] - c;
    const int32_t toff = sh_t[tid] - nt;
    if (tid < a.ne) {
        a.exp_off[tid] = off;
        a.exp_cur[tid] = off;
        if (a.h_exp_cnt != nullptr) {
            a.h_exp_cnt[tid] = c;
        }
        if (a.h_exp_off != nullptr) {
            a.h_exp_off[tid] = off;
        }
        for (int32_t k = 0; k < nt; ++k) {
            const int32_t rem    = c - (k << 6);
            a.tile_e[toff + k]   = tid;
            a.tile_pos[toff + k] = off + (k << 6);
            a.tile_m[toff + k]   = rem < 64 ? rem : 64;
        }
    }
    if (tid == a.ne - 1) {
        a.exp_off[a.ne] = sh_c[tid];
        if (a.h_exp_off != nullptr) {
            a.h_exp_off[a.ne] = sh_c[tid];
        }
        a.n_tiles[0] = sh_t[tid];
        a.n_tiles[1] = 0;
    }
}

// Prefill Kernel 2b: emit BM=64 tile worklist for an expert subset (a.cpu_mask[e] != 0) reusing existing exp_cnt/exp_off.
// Grid: (1), NT = 256.
template <int NT>
Q4_DEV void q4k_moe_prefill_plan_subset(const q4_item & it, unsigned char * lds, const q4a_moe_exl3_prefill & a) {
    static_assert(NT == 256, "q4k_moe_prefill_plan_subset: NT = 256");
    int32_t * sh_t = q4_lds_take<int32_t>(lds, 256u);
    const int tid  = it.tid();

    const int32_t c    = tid < a.ne ? a.exp_cnt[tid] : 0;
    const int32_t off  = tid < a.ne ? a.exp_off[tid] : 0;
    const bool    keep = a.cpu_mask != nullptr && tid < a.ne && a.cpu_mask[tid] != 0;
    const int32_t nt   = keep ? ((c + 63) >> 6) : 0;

    sh_t[tid] = nt;
    q4_sync(it);

    for (int step = 1; step < 256; step <<= 1) {
        const int32_t vt = tid >= step ? sh_t[tid - step] : 0;
        q4_sync(it);
        sh_t[tid] += vt;
        q4_sync(it);
    }

    const int32_t toff = sh_t[tid] - nt;
    if (tid < a.ne) {
        for (int32_t k = 0; k < nt; ++k) {
            const int32_t rem    = c - (k << 6);
            a.tile_e[toff + k]   = tid;
            a.tile_pos[toff + k] = off + (k << 6);
            a.tile_m[toff + k]   = rem < 64 ? rem : 64;
        }
    }
    if (tid == a.ne - 1) {
        a.n_tiles[0] = sh_t[tid];
        a.n_tiles[1] = 0;
    }
}

// Prefill Kernel 3: scatter slots and weights into contiguous per-expert buckets.
// Grid: (ceil(S / 256)), NT = 256.
template <int NT>
Q4_DEV void q4k_moe_prefill_scatter(const q4_item & it, unsigned char * lds, const q4a_moe_exl3_prefill & a) {
    static_assert(NT == 256, "q4k_moe_prefill_scatter: NT = 256");
    (void) lds;
    const int s = it.bx() * NT + it.tid();
    const int S = a.T * a.k_il;
    if (s >= S) {
        return;
    }
    const int32_t e    = a.sel[s];
    const int32_t pos  = q4_atomic_add(a.exp_cur + e, 1);
    const float   wt   = a.wts[s];
    a.sorted_slot[pos] = s;
    a.sorted_wt[pos]   = wt;
    if (a.h_sorted_slot != nullptr) {
        a.h_sorted_slot[pos] = s;
    }
    if (a.h_sorted_wt != nullptr) {
        a.h_sorted_wt[pos] = wt;
    }
}

// Prefill Kernel 3b (INT8 IMMA): pre-rotate a.x with gate.suh and up.suh -> Had128 -> INT8 once per sorted slot.
// Stores gx_i8 / ux_i8 in upper half of a.d_out (FP16 d_out uses lower half) and scales/sums in upper part of a.act_h.
// Eliminates 4x redundant a.x reads and Had128 transforms across the n_ff/128 Stage A blocks (zero extra VRAM).
// Grid: (n_embd / 128, max_tiles), NT = 256, lds = 0.
template <int NT>
Q4_DEV void q4k_moe_prefill_had_x_i8(const q4_item & it, unsigned char * lds, const q4a_moe_exl3_prefill & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NT == 256, "q4k_moe_prefill_had_x_i8: NT = 256");
    (void) lds;
    const int tile_id = it.by();
    if (tile_id >= a.n_tiles[0]) {
        return;
    }
    const int exp   = a.tile_e[tile_id];
    const int pos0  = a.tile_pos[tile_id];
    const int m_cnt = a.tile_m[tile_id];
    const int blk   = it.bx();
    const int tid   = it.tid();
    const int w32   = tid >> 5;
    const int l32   = tid & 31;
    const int kbase = (blk << 7) + (l32 << 2);

    const uint2  gsv = *reinterpret_cast<const uint2 *>(a.gate.suh + (size_t) exp * (size_t) a.n_embd + (size_t) kbase);
    const float2 gs0 = q4_f16x2_to_f32x2(gsv.x);
    const float2 gs1 = q4_f16x2_to_f32x2(gsv.y);
    const uint2  usv = *reinterpret_cast<const uint2 *>(a.up.suh + (size_t) exp * (size_t) a.n_embd + (size_t) kbase);
    const float2 us0 = q4_f16x2_to_f32x2(usv.x);
    const float2 us1 = q4_f16x2_to_f32x2(usv.y);

    const size_t S_tot  = (size_t) a.T * (size_t) a.k_il;
    const size_t n_e_b  = (size_t) (a.n_embd >> 7);
    const size_t n_ff_b = (size_t) (a.n_ff >> 7);
    int8_t *     gx_i8  = reinterpret_cast<int8_t *>(a.d_out) + 2u * S_tot * (size_t) a.n_embd;
    int8_t *     ux_i8  = gx_i8 + S_tot * (size_t) a.n_embd;
    float *      gx_sc  = a.act_h + ((S_tot * (size_t) a.n_ff) >> 2) + 2u * S_tot * n_ff_b;
    float *      gx_sum = gx_sc + S_tot * n_e_b;
    float *      ux_sc  = gx_sum + S_tot * n_e_b;
    float *      ux_sum = ux_sc + S_tot * n_e_b;

    for (int m = w32; m < m_cnt; m += 8) {
        const size_t pos = (size_t) (pos0 + m);
        const int    sl  = a.sorted_slot[pos];
        const int    tok = a.k_il == 8 ? (sl >> 3) : (sl / a.k_il);
        const float4 xv  = *reinterpret_cast<const float4 *>(a.x + (size_t) tok * (size_t) a.ldx + (size_t) kbase);
        {
            float v0 = xv.x * gs0.x;
            float v1 = xv.y * gs0.y;
            float v2 = xv.z * gs1.x;
            float v3 = xv.w * gs1.y;
            q4k_exl3_had128_reg(it, v0, v1, v2, v3, l32, nullptr);
            float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            float sm = (v0 + v1) + (v2 + v3);
            Q4_UNROLL
            for (int mask = 1; mask < 32; mask <<= 1) {
                mx = fmaxf(mx, q4_shfl_xor(it, mx, mask));
                sm += q4_shfl_xor(it, sm, mask);
            }
            const float inv_sc = mx > 0.0f ? (127.0f / mx) : 0.0f;
            if (l32 == 0) {
                gx_sc[pos * n_e_b + (size_t) blk]  = mx * (1.0f / 127.0f);
                gx_sum[pos * n_e_b + (size_t) blk] = sm;
            }
            *reinterpret_cast<uint32_t *>(gx_i8 + pos * (size_t) a.n_embd + (size_t) kbase) =
                q4k_exl3_pack4_i8(v0, v1, v2, v3, inv_sc);
        }
        {
            float v0 = xv.x * us0.x;
            float v1 = xv.y * us0.y;
            float v2 = xv.z * us1.x;
            float v3 = xv.w * us1.y;
            q4k_exl3_had128_reg(it, v0, v1, v2, v3, l32, nullptr);
            float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            float sm = (v0 + v1) + (v2 + v3);
            Q4_UNROLL
            for (int mask = 1; mask < 32; mask <<= 1) {
                mx = fmaxf(mx, q4_shfl_xor(it, mx, mask));
                sm += q4_shfl_xor(it, sm, mask);
            }
            const float inv_sc = mx > 0.0f ? (127.0f / mx) : 0.0f;
            if (l32 == 0) {
                ux_sc[pos * n_e_b + (size_t) blk]  = mx * (1.0f / 127.0f);
                ux_sum[pos * n_e_b + (size_t) blk] = sm;
            }
            *reinterpret_cast<uint32_t *>(ux_i8 + pos * (size_t) a.n_embd + (size_t) kbase) =
                q4k_exl3_pack4_i8(v0, v1, v2, v3, inv_sc);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// Prefill Kernel 4 (Stage A): BM=64, BN=128 Tensor-Core EXL3 gate+up + H128 + svh + SwiGLU + down.suh + H128.
// Writes pre-rotated FP32 activations in sorted position order to a.act_h[pos][n_ff].
// Grid: (n_ff / 128, max_tiles), NT = 256 (8 warps, sm_70+).
template <int NT, int K>
Q4_DEV void q4k_moe_prefill_a(const q4_item & it, unsigned char * lds, const q4a_moe_exl3_prefill & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(NT == 256, "q4k_moe_prefill_a: NT = 256");
    static_assert(K >= 1 && K <= 8, "q4k_moe_prefill_a: K = 1..8");
    const int tile_id = it.by();
    if (tile_id >= a.n_tiles[0]) {
        return;
    }
    const int       exp     = a.tile_e[tile_id];
    const uint8_t * g_bytes = q4k_moe_exl3_ptr(a.gate, exp);
    const uint8_t * u_bytes = q4k_moe_exl3_ptr(a.up, exp);
    if (g_bytes == nullptr || u_bytes == nullptr) {
        return;
    }

    namespace wm                = nvcuda::wmma;
    const int        tid        = it.tid();
    const int        w32        = tid >> 5;
    const int        l32        = tid & 31;
    const int        blk        = it.bx();
    const int        n0         = blk << 7;
    const int        pos0       = a.tile_pos[tile_id];
    const int        m_cnt      = a.tile_m[tile_id];
    const int        two_h      = m_cnt > 32 ? 1 : 0;
    const int        m_lim      = m_cnt <= 16 ? 16 : (two_h ? 64 : 32);
    const int        mt0        = (w32 >> 2) * 16;
    const int        warp_do_m  = (m_cnt > 16 || mt0 == 0) ? 1 : 0;
    const int        nt         = (w32 & 3) * 32;
    const int        wk         = w32 & 3;
    const int        wn         = w32 >> 2;
    const int        prev_in_sg = (l32 & ~7) | ((l32 + 7) & 7);
    constexpr int    TWORDS     = 8 * K;
    const size_t     row_stride = (size_t) (a.n_ff >> 4) * (size_t) TWORDS;
    const size_t     w_col_off  = (size_t) (blk * 8 + wn * 4) * (size_t) TWORDS;
    const uint32_t * G32        = reinterpret_cast<const uint32_t *>(g_bytes);
    const uint32_t * U32        = reinterpret_cast<const uint32_t *>(u_bytes);
    const uint16_t * g_suh      = a.gate.suh + (size_t) exp * (size_t) a.n_embd;
    const uint16_t * u_suh      = a.up.suh + (size_t) exp * (size_t) a.n_embd;

    unsigned char * p      = lds;
    uint16_t *      sh_x   = q4k_exl3_lds_take32<uint16_t>(p, (size_t) 64 * (size_t) q4k_moe_pf_x_stride);
    uint16_t *      sh_w   = q4k_exl3_lds_take32<uint16_t>(p, (size_t) 128 * (size_t) q4k_exl3_tc_stride);
    int32_t *       sh_tok = q4k_exl3_lds_take32<int32_t>(p, 64u);

    if (tid < m_cnt) {
        sh_tok[tid] = a.sorted_slot[pos0 + tid] / a.k_il;
    }
    uint4 g_raw0 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (K == 4) {
        if (a.n_embd > 0) {
            const uint32_t * bp0 = G32 + (size_t) wk * row_stride + w_col_off;
            g_raw0               = q4_ldcs_u4(reinterpret_cast<const uint4 *>(bp0) + l32);
        }
    }
    q4_sync(it);

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc_g[2][2];
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc_u[2][2];
    Q4_UNROLL
    for (int im = 0; im < 2; ++im) {
        Q4_UNROLL
        for (int in = 0; in < 2; ++in) {
            wm::fill_fragment(acc_g[im][in], 0.0f);
            wm::fill_fragment(acc_u[im][in], 0.0f);
        }
    }

    for (int k0 = 0; k0 < a.n_embd; k0 += 128) {
        const int    kbase = k0 + (l32 << 2);
        const uint2  sgv   = *reinterpret_cast<const uint2 *>(g_suh + kbase);
        const float2 sg0   = q4_f16x2_to_f32x2(sgv.x);
        const float2 sg1   = q4_f16x2_to_f32x2(sgv.y);
        const uint2  suv   = *reinterpret_cast<const uint2 *>(u_suh + kbase);
        const float2 su0   = q4_f16x2_to_f32x2(suv.x);
        const float2 su1   = q4_f16x2_to_f32x2(suv.y);

        // Gate: transform x * gate.suh -> H128 -> FP16 in sh_x, then 2 x 64-K wmma steps with pipelined weight loads.
        for (int m = w32; m < m_lim; m += 8) {
            if (m < m_cnt) {
                const int    tok = sh_tok[m];
                const float4 xv  = *reinterpret_cast<const float4 *>(a.x + (size_t) tok * (size_t) a.ldx + kbase);
                float        v0  = xv.x * sg0.x;
                float        v1  = xv.y * sg0.y;
                float        v2  = xv.z * sg1.x;
                float        v3  = xv.w * sg1.y;
                q4k_exl3_had128_reg(it, v0, v1, v2, v3, l32, nullptr);
                *reinterpret_cast<uint2 *>(sh_x + (size_t) m * (size_t) q4k_moe_pf_x_stride + (size_t) (l32 << 2)) =
                    make_uint2(q4_f32x2_to_f16x2(v0, v1), q4_f32x2_to_f16x2(v2, v3));
            } else {
                *reinterpret_cast<uint2 *>(sh_x + (size_t) m * (size_t) q4k_moe_pf_x_stride + (size_t) (l32 << 2)) =
                    make_uint2(0u, 0u);
            }
        }
        uint4 u_raw0 = make_uint4(0u, 0u, 0u, 0u);
        Q4_UNROLL
        for (int k_sub = 0; k_sub < 128; k_sub += 64) {
            uint4 nxt_raw = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (K == 4) {
                if (k_sub == 0) {
                    const int        kr_n = ((k0 + 64) >> 4) + wk;
                    const uint32_t * bp_n = G32 + (size_t) kr_n * row_stride + w_col_off;
                    nxt_raw               = q4_ldcs_u4(reinterpret_cast<const uint4 *>(bp_n) + l32);
                } else {
                    const int        kr_u = (k0 >> 4) + wk;
                    const uint32_t * bp_u = U32 + (size_t) kr_u * row_stride + w_col_off;
                    u_raw0                = q4_ldcs_u4(reinterpret_cast<const uint4 *>(bp_u) + l32);
                }
                q4k_exl3_decode_4tiles_f16_u4(it, g_raw0, l32, prev_in_sg, sh_w, wn * 64, wk * 16, q4k_exl3_tc_stride);
                if (k_sub == 0) {
                    g_raw0 = nxt_raw;
                }
            } else {
                const int        kr = ((k0 + k_sub) >> 4) + wk;
                const uint32_t * bp = G32 + (size_t) kr * row_stride + w_col_off;
                q4k_exl3_decode_4tiles_f16<K>(it, bp, l32, prev_in_sg, sh_w, wn * 64, wk * 16, q4k_exl3_tc_stride);
            }
            q4_sync(it);

            if (warp_do_m) {
                Q4_UNROLL
                for (int kk = 0; kk < 64; kk += 16) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af0, af1;
                    wm::load_matrix_sync(
                        af0,
                        reinterpret_cast<const __half *>(sh_x + (size_t) mt0 * (size_t) q4k_moe_pf_x_stride + k_sub + kk),
                        q4k_moe_pf_x_stride);
                    if (two_h) {
                        wm::load_matrix_sync(
                            af1,
                            reinterpret_cast<const __half *>(sh_x + (size_t) (mt0 + 32) * (size_t) q4k_moe_pf_x_stride +
                                                             k_sub + kk),
                            q4k_moe_pf_x_stride);
                    }
                    Q4_UNROLL
                    for (int in = 0; in < 2; ++in) {
                        wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf;
                        wm::load_matrix_sync(
                            bf,
                            reinterpret_cast<const __half *>(sh_w + (size_t) (nt + in * 16) * q4k_exl3_tc_stride + kk),
                            q4k_exl3_tc_stride);
                        wm::mma_sync(acc_g[0][in], af0, bf, acc_g[0][in]);
                        if (two_h) {
                            wm::mma_sync(acc_g[1][in], af1, bf, acc_g[1][in]);
                        }
                    }
                }
            }
            q4_sync(it);
        }

        // Up: transform x * up.suh -> H128 -> FP16 in sh_x, then 2 x 64-K wmma steps with pipelined weight loads.
        for (int m = w32; m < m_lim; m += 8) {
            if (m < m_cnt) {
                const int    tok = sh_tok[m];
                const float4 xv  = *reinterpret_cast<const float4 *>(a.x + (size_t) tok * (size_t) a.ldx + kbase);
                float        v0  = xv.x * su0.x;
                float        v1  = xv.y * su0.y;
                float        v2  = xv.z * su1.x;
                float        v3  = xv.w * su1.y;
                q4k_exl3_had128_reg(it, v0, v1, v2, v3, l32, nullptr);
                *reinterpret_cast<uint2 *>(sh_x + (size_t) m * (size_t) q4k_moe_pf_x_stride + (size_t) (l32 << 2)) =
                    make_uint2(q4_f32x2_to_f16x2(v0, v1), q4_f32x2_to_f16x2(v2, v3));
            } else {
                *reinterpret_cast<uint2 *>(sh_x + (size_t) m * (size_t) q4k_moe_pf_x_stride + (size_t) (l32 << 2)) =
                    make_uint2(0u, 0u);
            }
        }
        Q4_UNROLL
        for (int k_sub = 0; k_sub < 128; k_sub += 64) {
            uint4 nxt_raw = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (K == 4) {
                if (k_sub == 0) {
                    const int        kr_n = ((k0 + 64) >> 4) + wk;
                    const uint32_t * bp_n = U32 + (size_t) kr_n * row_stride + w_col_off;
                    nxt_raw               = q4_ldcs_u4(reinterpret_cast<const uint4 *>(bp_n) + l32);
                } else if (k0 + 128 < a.n_embd) {
                    const int        kr_g = ((k0 + 128) >> 4) + wk;
                    const uint32_t * bp_g = G32 + (size_t) kr_g * row_stride + w_col_off;
                    g_raw0                = q4_ldcs_u4(reinterpret_cast<const uint4 *>(bp_g) + l32);
                }
                q4k_exl3_decode_4tiles_f16_u4(it, u_raw0, l32, prev_in_sg, sh_w, wn * 64, wk * 16, q4k_exl3_tc_stride);
                if (k_sub == 0) {
                    u_raw0 = nxt_raw;
                }
            } else {
                const int        kr = ((k0 + k_sub) >> 4) + wk;
                const uint32_t * bp = U32 + (size_t) kr * row_stride + w_col_off;
                q4k_exl3_decode_4tiles_f16<K>(it, bp, l32, prev_in_sg, sh_w, wn * 64, wk * 16, q4k_exl3_tc_stride);
            }
            q4_sync(it);

            if (warp_do_m) {
                Q4_UNROLL
                for (int kk = 0; kk < 64; kk += 16) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af0, af1;
                    wm::load_matrix_sync(
                        af0,
                        reinterpret_cast<const __half *>(sh_x + (size_t) mt0 * (size_t) q4k_moe_pf_x_stride + k_sub + kk),
                        q4k_moe_pf_x_stride);
                    if (two_h) {
                        wm::load_matrix_sync(
                            af1,
                            reinterpret_cast<const __half *>(sh_x + (size_t) (mt0 + 32) * (size_t) q4k_moe_pf_x_stride +
                                                             k_sub + kk),
                            q4k_moe_pf_x_stride);
                    }
                    Q4_UNROLL
                    for (int in = 0; in < 2; ++in) {
                        wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf;
                        wm::load_matrix_sync(
                            bf,
                            reinterpret_cast<const __half *>(sh_w + (size_t) (nt + in * 16) * q4k_exl3_tc_stride + kk),
                            q4k_exl3_tc_stride);
                        wm::mma_sync(acc_u[0][in], af0, bf, acc_u[0][in]);
                        if (two_h) {
                            wm::mma_sync(acc_u[1][in], af1, bf, acc_u[1][in]);
                        }
                    }
                }
            }
            q4_sync(it);
        }
    }

    // Epilogue: reuse SMEM for sh_g[32][128] + sh_u[32][128] (32 KB), one 32-row half at a time.
    float *      sh_g  = reinterpret_cast<float *>(sh_x);
    float *      sh_u  = sh_g + 32u * 128u;
    const int    nbase = n0 + (l32 << 2);
    const uint2  gsv   = *reinterpret_cast<const uint2 *>(a.gate.svh + (size_t) exp * (size_t) a.n_ff + nbase);
    const float2 gs0   = q4_f16x2_to_f32x2(gsv.x);
    const float2 gs1   = q4_f16x2_to_f32x2(gsv.y);
    const uint2  usv   = *reinterpret_cast<const uint2 *>(a.up.svh + (size_t) exp * (size_t) a.n_ff + nbase);
    const float2 us0   = q4_f16x2_to_f32x2(usv.x);
    const float2 us1   = q4_f16x2_to_f32x2(usv.y);
    const uint2  dsv   = *reinterpret_cast<const uint2 *>(a.down.suh + (size_t) exp * (size_t) a.n_ff + nbase);
    const float2 ds0   = q4_f16x2_to_f32x2(dsv.x);
    const float2 ds1   = q4_f16x2_to_f32x2(dsv.y);

    const int n_half = two_h ? 2 : 1;
    for (int half = 0; half < n_half; ++half) {
        if (half > 0) {
            q4_sync(it);
        }
        Q4_UNROLL
        for (int in = 0; in < 2; ++in) {
            wm::store_matrix_sync(sh_g + (size_t) mt0 * 128u + (size_t) (nt + in * 16), acc_g[half][in], 128,
                                  wm::mem_row_major);
            wm::store_matrix_sync(sh_u + (size_t) mt0 * 128u + (size_t) (nt + in * 16), acc_u[half][in], 128,
                                  wm::mem_row_major);
        }
        q4_sync(it);

        for (int ml = w32; ml < 32; ml += 8) {
            const int m = half * 32 + ml;
            if (m < m_cnt) {
                float4 gv = *reinterpret_cast<const float4 *>(sh_g + (size_t) ml * 128u + (size_t) (l32 << 2));
                float4 uv = *reinterpret_cast<const float4 *>(sh_u + (size_t) ml * 128u + (size_t) (l32 << 2));
                q4k_exl3_had128_reg(it, gv.x, gv.y, gv.z, gv.w, l32, nullptr);
                q4k_exl3_had128_reg(it, uv.x, uv.y, uv.z, uv.w, l32, nullptr);
                gv.x *= gs0.x;
                gv.y *= gs0.y;
                gv.z *= gs1.x;
                gv.w *= gs1.y;
                uv.x *= us0.x;
                uv.y *= us0.y;
                uv.z *= us1.x;
                uv.w *= us1.y;
                float a0 = gv.x * q4_fast_sigmoid(gv.x) * uv.x * ds0.x;
                float a1 = gv.y * q4_fast_sigmoid(gv.y) * uv.y * ds0.y;
                float a2 = gv.z * q4_fast_sigmoid(gv.z) * uv.z * ds1.x;
                float a3 = gv.w * q4_fast_sigmoid(gv.w) * uv.w * ds1.y;
                q4k_exl3_had128_reg(it, a0, a1, a2, a3, l32, nullptr);
                if (fabsf(a0) > 16384.0f || fabsf(a1) > 16384.0f || fabsf(a2) > 16384.0f || fabsf(a3) > 16384.0f) {
                    a.n_tiles[1] = 1;
                }
                *reinterpret_cast<float4 *>(a.act_h + (size_t) (pos0 + m) * (size_t) a.n_ff + nbase) =
                    make_float4(a0, a1, a2, a3);
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// Prefill Kernel 5 (Stage B): BM=64, BN=128 Tensor-Core EXL3 down + H128 + svh * sorted_wt -> d_out[slot].
// Deterministic slot writes (zero FP32 atomics). Grid: (n_embd / 128, max_tiles), NT = 256 (sm_70+).
template <int NT, int K>
Q4_DEV void q4k_moe_prefill_b(const q4_item & it, unsigned char * lds, const q4a_moe_exl3_prefill & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(NT == 256, "q4k_moe_prefill_b: NT = 256");
    static_assert(K >= 1 && K <= 8, "q4k_moe_prefill_b: K = 1..8");
    const int tile_id = it.by();
    if (tile_id >= a.n_tiles[0]) {
        return;
    }
    const int       exp     = a.tile_e[tile_id];
    const uint8_t * d_bytes = q4k_moe_exl3_ptr(a.down, exp);
    if (d_bytes == nullptr) {
        return;
    }

    namespace wm                = nvcuda::wmma;
    const int        tid        = it.tid();
    const int        w32        = tid >> 5;
    const int        l32        = tid & 31;
    const int        blk        = it.bx();
    const int        n0         = blk << 7;
    const int        pos0       = a.tile_pos[tile_id];
    const int        m_cnt      = a.tile_m[tile_id];
    const int        two_h      = m_cnt > 32 ? 1 : 0;
    const int        mt0        = (w32 >> 2) * 16;
    const int        warp_do_m  = (m_cnt > 16 || mt0 == 0) ? 1 : 0;
    const int        nt         = (w32 & 3) * 32;
    const int        wk         = w32 & 3;
    const int        wn         = w32 >> 2;
    const int        prev_in_sg = (l32 & ~7) | ((l32 + 7) & 7);
    constexpr int    TWORDS     = 8 * K;
    const size_t     row_stride = (size_t) (a.n_embd >> 4) * (size_t) TWORDS;
    const size_t     w_col_off  = (size_t) (blk * 8 + wn * 4) * (size_t) TWORDS;
    const uint32_t * D32        = reinterpret_cast<const uint32_t *>(d_bytes);
    const int        overflow   = a.n_tiles[1];

    unsigned char * p      = lds;
    float *         sh_sc  = q4k_exl3_lds_take32<float>(p, 64u);
    unsigned char * p_work = p;
    uint16_t *      sh_a   = q4k_exl3_lds_take32<uint16_t>(p, (size_t) 64 * (size_t) q4k_exl3_tc_stride);
    uint16_t *      sh_w   = q4k_exl3_lds_take32<uint16_t>(p, (size_t) 128 * (size_t) q4k_exl3_tc_stride);

    if (overflow) {
        for (int m = w32; m < m_cnt; m += 8) {
            const float * row = a.act_h + (size_t) (pos0 + m) * (size_t) a.n_ff;
            float         mx  = 0.0f;
            for (int c = l32 << 2; c < a.n_ff; c += 128) {
                const float4 v   = *reinterpret_cast<const float4 *>(row + c);
                const float  a01 = fmaxf(fabsf(v.x), fabsf(v.y));
                const float  a23 = fmaxf(fabsf(v.z), fabsf(v.w));
                mx               = fmaxf(mx, fmaxf(a01, a23));
            }
            const float m16  = q4_max16(it, mx);
            const float mtot = fmaxf(m16, q4_shfl_xor(it, m16, 16));
            float       sc   = 1.0f;
            if (mtot > 16384.0f && (q4_as_u32(mtot) & 0x7f800000u) != 0x7f800000u) {
                while (mtot > sc * 16384.0f && sc < 1e30f) {
                    sc *= 2.0f;
                }
            }
            if (l32 == 0) {
                sh_sc[m] = sc;
            }
        }
        q4_sync(it);
    }

    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2][2];
    Q4_UNROLL
    for (int im = 0; im < 2; ++im) {
        Q4_UNROLL
        for (int in = 0; in < 2; ++in) {
            wm::fill_fragment(acc[im][in], 0.0f);
        }
    }

    const int n_u = m_cnt <= 16 ? 1 : (two_h ? 4 : 2);
    uint4     d_raw0 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (K == 4) {
        if (a.n_ff > 0) {
            const uint32_t * bp0 = D32 + (size_t) wk * row_stride + w_col_off;
            d_raw0               = q4_ldcs_u4(reinterpret_cast<const uint4 *>(bp0) + l32);
        }
    }
    for (int k0 = 0; k0 < a.n_ff; k0 += 64) {
        uint4 d_nxt = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (K == 4) {
            if (k0 + 64 < a.n_ff) {
                const int        kr_n = ((k0 + 64) >> 4) + wk;
                const uint32_t * bp_n = D32 + (size_t) kr_n * row_stride + w_col_off;
                d_nxt                 = q4_ldcs_u4(reinterpret_cast<const uint4 *>(bp_n) + l32);
            }
        }
        for (int u = 0; u < n_u; ++u) {
            const int idx = tid + u * NT;
            const int m   = idx >> 4;
            const int ck  = (idx & 15) << 2;
            uint2     vh  = make_uint2(0u, 0u);
            if (m < m_cnt) {
                float4 v = *reinterpret_cast<const float4 *>(a.act_h + (size_t) (pos0 + m) * (size_t) a.n_ff +
                                                             (size_t) (k0 + ck));
                if (overflow) {
                    const float inv_sc = 1.0f / sh_sc[m];
                    v.x *= inv_sc;
                    v.y *= inv_sc;
                    v.z *= inv_sc;
                    v.w *= inv_sc;
                }
                vh = make_uint2(q4_f32x2_to_f16x2(v.x, v.y), q4_f32x2_to_f16x2(v.z, v.w));
            }
            *reinterpret_cast<uint2 *>(sh_a + (size_t) m * (size_t) q4k_exl3_tc_stride + ck) = vh;
        }
        if constexpr (K == 4) {
            q4k_exl3_decode_4tiles_f16_u4(it, d_raw0, l32, prev_in_sg, sh_w, wn * 64, wk * 16, q4k_exl3_tc_stride);
            d_raw0 = d_nxt;
        } else {
            const int        kr = (k0 >> 4) + wk;
            const uint32_t * bp = D32 + (size_t) kr * row_stride + w_col_off;
            q4k_exl3_decode_4tiles_f16<K>(it, bp, l32, prev_in_sg, sh_w, wn * 64, wk * 16, q4k_exl3_tc_stride);
        }
        q4_sync(it);

        if (warp_do_m) {
            Q4_UNROLL
            for (int kk = 0; kk < 64; kk += 16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af0, af1;
                wm::load_matrix_sync(af0, reinterpret_cast<const __half *>(sh_a + (size_t) mt0 * q4k_exl3_tc_stride + kk),
                                     q4k_exl3_tc_stride);
                if (two_h) {
                    wm::load_matrix_sync(
                        af1, reinterpret_cast<const __half *>(sh_a + (size_t) (mt0 + 32) * q4k_exl3_tc_stride + kk),
                        q4k_exl3_tc_stride);
                }
                Q4_UNROLL
                for (int in = 0; in < 2; ++in) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf;
                    wm::load_matrix_sync(
                        bf, reinterpret_cast<const __half *>(sh_w + (size_t) (nt + in * 16) * q4k_exl3_tc_stride + kk),
                        q4k_exl3_tc_stride);
                    wm::mma_sync(acc[0][in], af0, bf, acc[0][in]);
                    if (two_h) {
                        wm::mma_sync(acc[1][in], af1, bf, acc[1][in]);
                    }
                }
            }
        }
        q4_sync(it);
    }

    // Two-pass 32-row epilogue (16 KB SMEM) so total SMEM stays at 28.0 KB (higher SM occupancy).
    float *      sh_c   = reinterpret_cast<float *>(p_work);
    const int    base   = n0 + (l32 << 2);
    const uint2  sv     = *reinterpret_cast<const uint2 *>(a.down.svh + (size_t) exp * (size_t) a.n_embd + base);
    const float2 s0     = q4_f16x2_to_f32x2(sv.x);
    const float2 s1     = q4_f16x2_to_f32x2(sv.y);
    const int    n_half = two_h ? 2 : 1;
    for (int half = 0; half < n_half; ++half) {
        if (half > 0) {
            q4_sync(it);
        }
        if (warp_do_m) {
            Q4_UNROLL
            for (int in = 0; in < 2; ++in) {
                wm::store_matrix_sync(sh_c + (size_t) mt0 * 128u + (size_t) (nt + in * 16), acc[half][in], 128,
                                      wm::mem_row_major);
            }
        }
        q4_sync(it);
        for (int ml = w32; ml < 32; ml += 8) {
            const int m = half * 32 + ml;
            if (m < m_cnt) {
                float4 v = *reinterpret_cast<const float4 *>(sh_c + (size_t) ml * 128u + (size_t) (l32 << 2));
                q4k_exl3_had128_reg(it, v.x, v.y, v.z, v.w, l32, nullptr);
                const int   pos = pos0 + m;
                const float wt  = a.sorted_wt[pos] * (overflow ? sh_sc[m] : 1.0f);
                v.x *= wt * s0.x;
                v.y *= wt * s0.y;
                v.z *= wt * s1.x;
                v.w *= wt * s1.y;
                const int sl = a.sorted_slot[pos];
                *reinterpret_cast<float4 *>(a.d_out + (size_t) sl * (size_t) a.n_embd + base) = v;
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// Prefill Kernel 5b: scatter FP16 CPU-computed RAM-expert slot outputs into FP32 d_out[slot].
// Grid: (ceil((cpu_n_slots * (n_embd / 4)) / 256)), NT = 256.
template <int NT>
Q4_DEV void q4k_moe_prefill_cpu_scatter(const q4_item & it, unsigned char * lds, const q4a_moe_exl3_prefill & a) {
    static_assert(NT == 256, "q4k_moe_prefill_cpu_scatter: NT = 256");
    (void) lds;
    const int e4    = a.n_embd >> 2;
    const int n_vec = a.cpu_n_slots * e4;
    const int vidx  = it.bx() * NT + it.tid();
    if (vidx >= n_vec) {
        return;
    }
    const int    idx = vidx / e4;
    const int    c4  = vidx - idx * e4;
    const int    sl  = a.cpu_out_slot[idx];
    const uint2  hv  = reinterpret_cast<const uint2 *>(a.cpu_out_f16)[(size_t) idx * (size_t) e4 + (size_t) c4];
    const float2 f0  = q4_f16x2_to_f32x2(hv.x);
    const float2 f1  = q4_f16x2_to_f32x2(hv.y);
    *reinterpret_cast<float4 *>(a.d_out + (size_t) sl * (size_t) a.n_embd + (size_t) (c4 << 2)) =
        make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Prefill Kernel 6: deterministic fixed-order combine of k_il weighted slots + optional gated shared expert into out.
// Grid: (ceil((T * (n_embd / 4)) / 256)), NT = 256.
template <int NT>
Q4_DEV void q4k_moe_prefill_combine(const q4_item & it, unsigned char * lds, const q4a_moe_exl3_prefill & a) {
    static_assert(NT == 256, "q4k_moe_prefill_combine: NT = 256");
    (void) lds;
    const int e4    = a.n_embd >> 2;
    const int n_vec = a.T * e4;
    const int vidx  = it.bx() * NT + it.tid();
    if (vidx >= n_vec) {
        return;
    }
    const int      t   = vidx / e4;
    const int      c4  = vidx - t * e4;
    const float4 * d4  = reinterpret_cast<const float4 *>(a.d_out) + (size_t) (t * a.k_il) * (size_t) e4 + (size_t) c4;
    float4         acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < a.k_il; ++k) {
        const float4 v = d4[(size_t) k * (size_t) e4];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    if (a.sh_out != nullptr) {
        const float4 sv = reinterpret_cast<const float4 *>(a.sh_out)[(size_t) t * (size_t) e4 + (size_t) c4];
        const float  sg = a.sh_gate[t];
        acc.x           = q4_fma(sg, sv.x, acc.x);
        acc.y           = q4_fma(sg, sv.y, acc.y);
        acc.z           = q4_fma(sg, sv.z, acc.z);
        acc.w           = q4_fma(sg, sv.w, acc.w);
    }
    *reinterpret_cast<float4 *>(a.out + (size_t) t * (size_t) a.ldo + (size_t) (c4 << 2)) = acc;
}

// ----------------------------------------------------------------------------------------------------------------
// Ampere/Blackwell INT8 IMMA (m16n8k32) EXL3 MUL1 MoE prefill (sm_80+).
// Stage A writes int8 act_i8 + per-128-block act_sc/act_sum inside a.act_h; Stage B writes FP16 d_out inside a.d_out.

inline size_t q4k_moe_pf_a_i8_lds() {
    // Persistent sh_silu_f16[64][128] (16 KB) + work area (25.6 KB: sh_x 8 KB + double-buffered sh_w 2*8 KB +
    // meta 768 B; overlaid in epilogue by sh_c[32][128] = 16 KB). Total ~42 KB (< 48 KB, 2 CTAs/SM, 0 spills).
    return 16384u + 25600u + 256u;
}

inline size_t q4k_moe_pf_b_i8_lds() {
    // Phase 1: sh_a[64][128] (8 KB) + double-buffered sh_w[2][128][64] (16 KB) + sh_sc/sum (512 B) = 25.1 KB.
    // Phase 2 overlays sh_c[32][128] (16 KB).
    return 25600u + 128u;
}

template <int RUN>
Q4_DEV void q4k_moe_store_run_i8_swz(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5,
                                     uint32_t w6, uint32_t w7, int8_t * sh_w, int col0, int k_tile_swz) {
    uint16_t * d0 = reinterpret_cast<uint16_t *>(sh_w + (size_t) col0 * 64u + (size_t) k_tile_swz);
    uint16_t * d1 = reinterpret_cast<uint16_t *>(sh_w + (size_t) (col0 + 8) * 64u + (size_t) k_tile_swz);
    d0[RUN]       = (uint16_t) q4k_exl3_mul1_i8_pair(w0, w1);
    d0[RUN + 4]   = (uint16_t) q4k_exl3_mul1_i8_pair(w2, w3);
    d1[RUN]       = (uint16_t) q4k_exl3_mul1_i8_pair(w4, w5);
    d1[RUN + 4]   = (uint16_t) q4k_exl3_mul1_i8_pair(w6, w7);
}

Q4_DEV void q4k_moe_decode_4tiles_i8_u4_swz(const q4_item & it, uint4 r0, int l32, int prev_in_sg, int8_t * sh_w,
                                            int col_off, int k_tile) {
    const int      col0       = col_off + ((l32 >> 3) << 4) + (l32 & 7);
    const int      k_tile_swz = k_tile ^ ((col0 & 3) << 4);
    const uint32_t prev       = q4_shfl_u32(it, r0.w, prev_in_sg);
    uint32_t       w0, w1, w2, w3, w4, w5, w6, w7;
    q4k_exl3_ext8_k4(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
    const uint32_t p00 = q4k_exl3_mul1_i8_pair(w0, w1);
    const uint32_t p04 = q4k_exl3_mul1_i8_pair(w2, w3);
    const uint32_t q00 = q4k_exl3_mul1_i8_pair(w4, w5);
    const uint32_t q04 = q4k_exl3_mul1_i8_pair(w6, w7);
    q4k_exl3_ext8_k4(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
    const uint32_t a0 = p00 | (q4k_exl3_mul1_i8_pair(w0, w1) << 16);
    const uint32_t a2 = p04 | (q4k_exl3_mul1_i8_pair(w2, w3) << 16);
    const uint32_t b0 = q00 | (q4k_exl3_mul1_i8_pair(w4, w5) << 16);
    const uint32_t b2 = q04 | (q4k_exl3_mul1_i8_pair(w6, w7) << 16);
    q4k_exl3_ext8_k4(r0.y, r0.z, w0, w1, w2, w3, w4, w5, w6, w7);
    const uint32_t p20 = q4k_exl3_mul1_i8_pair(w0, w1);
    const uint32_t p24 = q4k_exl3_mul1_i8_pair(w2, w3);
    const uint32_t q20 = q4k_exl3_mul1_i8_pair(w4, w5);
    const uint32_t q24 = q4k_exl3_mul1_i8_pair(w6, w7);
    q4k_exl3_ext8_k4(r0.z, r0.w, w0, w1, w2, w3, w4, w5, w6, w7);
    const uint32_t a1 = p20 | (q4k_exl3_mul1_i8_pair(w0, w1) << 16);
    const uint32_t a3 = p24 | (q4k_exl3_mul1_i8_pair(w2, w3) << 16);
    const uint32_t b1 = q20 | (q4k_exl3_mul1_i8_pair(w4, w5) << 16);
    const uint32_t b3 = q24 | (q4k_exl3_mul1_i8_pair(w6, w7) << 16);
    *reinterpret_cast<uint4 *>(sh_w + (size_t) col0 * 64u + (size_t) k_tile_swz)       = make_uint4(a0, a1, a2, a3);
    *reinterpret_cast<uint4 *>(sh_w + (size_t) (col0 + 8) * 64u + (size_t) k_tile_swz) = make_uint4(b0, b1, b2, b3);
}

template <int K>
Q4_DEV void q4k_moe_decode_4tiles_i8_swz(const q4_item & it, const uint32_t * bp, int l32, int prev_in_sg,
                                         int8_t * sh_w, int col_off, int k_tile) {
    const int col0       = col_off + ((l32 >> 3) << 4) + (l32 & 7);
    const int k_tile_swz = k_tile ^ ((col0 & 3) << 4);
    uint32_t  w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (K == 4) {
        const uint4 r0 = q4_ldcs_u4(reinterpret_cast<const uint4 *>(bp) + l32);
        q4k_moe_decode_4tiles_i8_u4_swz(it, r0, l32, prev_in_sg, sh_w, col_off, k_tile);
    } else if constexpr (K == 1) {
        const uint32_t r0   = q4_ldcs_u32(bp + l32);
        const uint32_t prev = q4_shfl_u32(it, r0, prev_in_sg);
        q4k_exl3_ext8_k1<24>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
        q4k_exl3_ext8_k1<16>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
        q4k_exl3_ext8_k1<8>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
        q4k_exl3_ext8_k1<0>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
    } else if constexpr (K == 2) {
        const uint2    r0   = q4_ldcs_u2(reinterpret_cast<const uint2 *>(bp) + l32);
        const uint32_t prev = q4_shfl_u32(it, r0.y, prev_in_sg);
        q4k_exl3_ext8_k2<1>(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
        q4k_exl3_ext8_k2<0>(r0.x, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
        q4k_exl3_ext8_k2<1>(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
        q4k_exl3_ext8_k2<0>(r0.y, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
    } else if constexpr (K == 3) {
        const uint32_t * p    = bp + 3 * l32;
        const uint32_t   a0   = q4_ldcs_u32(p);
        const uint32_t   b0   = q4_ldcs_u32(p + 1);
        const uint32_t   c0   = q4_ldcs_u32(p + 2);
        const uint32_t   prev = q4_shfl_u32(it, c0, prev_in_sg);
        q4k_exl3_ext8_k3<8>(prev, a0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
        q4k_exl3_ext8_k3<16>(a0, b0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
        q4k_exl3_ext8_k3<24>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
        q4k_exl3_ext8_k3<0>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
    } else if constexpr (K == 8) {
        const uint4 *  bp4  = reinterpret_cast<const uint4 *>(bp) + 2 * l32;
        const uint4    a0   = q4_ldcs_u4(bp4);
        const uint4    b0   = q4_ldcs_u4(bp4 + 1);
        const uint32_t prev = q4_shfl_u32(it, b0.w, prev_in_sg);
        q4k_exl3_ext8_k8(prev, a0.x, a0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
        q4k_exl3_ext8_k8(a0.y, a0.z, a0.w, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
        q4k_exl3_ext8_k8(a0.w, b0.x, b0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
        q4k_exl3_ext8_k8(b0.y, b0.z, b0.w, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
    } else {
        uint32_t         cur[K + 1];
        const uint32_t * p = bp + K * l32;
        Q4_UNROLL
        for (int j = 0; j < K; ++j) {
            cur[j + 1] = q4_ldcs_u32(p + j);
        }
        cur[0] = q4_shfl_u32(it, cur[K], prev_in_sg);
        q4k_exl3_ext8_generic<K, 0>(cur, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<0>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
        q4k_exl3_ext8_generic<K, 1>(cur, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<1>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
        q4k_exl3_ext8_generic<K, 2>(cur, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<2>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
        q4k_exl3_ext8_generic<K, 3>(cur, w0, w1, w2, w3, w4, w5, w6, w7);
        q4k_moe_store_run_i8_swz<3>(w0, w1, w2, w3, w4, w5, w6, w7, sh_w, col0, k_tile_swz);
    }
}

template <int NT, int K>
Q4_DEV void q4k_moe_prefill_a_i8(const q4_item & it, unsigned char * lds, const q4a_moe_exl3_prefill & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NT == 256, "q4k_moe_prefill_a_i8: NT = 256");
    static_assert(K >= 1 && K <= 8, "q4k_moe_prefill_a_i8: K = 1..8");
    const int tile_id = it.by();
    if (tile_id >= a.n_tiles[0]) {
        return;
    }
    const int       exp     = a.tile_e[tile_id];
    const uint8_t * g_bytes = q4k_moe_exl3_ptr(a.gate, exp);
    const uint8_t * u_bytes = q4k_moe_exl3_ptr(a.up, exp);
    if (g_bytes == nullptr || u_bytes == nullptr) {
        return;
    }

    const int        tid        = it.tid();
    const int        w32        = tid >> 5;
    const int        l32        = tid & 31;
    const int        blk        = it.bx();
    const int        n0         = blk << 7;
    const int        pos0       = a.tile_pos[tile_id];
    const int        m_cnt      = a.tile_m[tile_id];
    const int        two_h      = m_cnt > 32 ? 1 : 0;
    const int        mt0        = (w32 >> 2) * 16;
    const int        warp_do_m  = (m_cnt > 16 || mt0 == 0) ? 1 : 0;
    const int        rr         = (w32 & 3) * 32;
    const int        wk         = w32 & 3;
    const int        wn         = w32 >> 2;
    const int        prev_in_sg = (l32 & ~7) | ((l32 + 7) & 7);
    constexpr int    TWORDS     = 8 * K;
    const size_t     row_stride = (size_t) (a.n_ff >> 4) * (size_t) TWORDS;
    const size_t     w_col_off  = (size_t) (blk * 8 + wn * 4) * (size_t) TWORDS;
    const uint32_t * G32        = reinterpret_cast<const uint32_t *>(g_bytes);
    const uint32_t * U32        = reinterpret_cast<const uint32_t *>(u_bytes);

    unsigned char * p        = lds;
    uint16_t *      sh_silu  = q4k_exl3_lds_take32<uint16_t>(p, 64u * 128u);  // 16 KB: silu(gate)*d_suh across passes
    unsigned char * p_work   = p;
    int8_t *        sh_x     = q4k_exl3_lds_take32<int8_t>(p, 64u * 128u);    // 8 KB
    int8_t *        sh_w     = q4k_exl3_lds_take32<int8_t>(p, 2u * 128u * 64u);  // 16 KB (double-buffered)
    float *         sh_xsc   = q4k_exl3_lds_take32<float>(p, 64u);            // 256 B
    float *         sh_xsum  = q4k_exl3_lds_take32<float>(p, 64u);            // 256 B

    const size_t   S_tot  = (size_t) a.T * (size_t) a.k_il;
    const size_t   n_e_b  = (size_t) (a.n_embd >> 7);
    const size_t   n_ff_b = (size_t) (a.n_ff >> 7);
    const int8_t * gx_i8  = reinterpret_cast<const int8_t *>(a.d_out) + 2u * S_tot * (size_t) a.n_embd;
    const int8_t * ux_i8  = gx_i8 + S_tot * (size_t) a.n_embd;
    const float *  gx_sc  = a.act_h + ((S_tot * (size_t) a.n_ff) >> 2) + 2u * S_tot * n_ff_b;
    const float *  gx_sum = gx_sc + S_tot * n_e_b;
    const float *  ux_sc  = gx_sum + S_tot * n_e_b;
    const float *  ux_sum = ux_sc + S_tot * n_e_b;

    const float w_scale = 4.0f * q4k_exl3_k_inv();
    const float r_bias  = q4k_exl3_k_resid() - 0.5f * q4k_exl3_k_inv();
    const int   tr0     = l32 >> 2;
    const int   rc0     = (l32 & 3) << 1;
    const int   nbase   = n0 + (l32 << 2);
    const int   n_half  = two_h ? 2 : 1;
    const int   n_u     = two_h ? 2 : 1;

    auto run_proj = [&](const uint32_t * W32, const int8_t * x_i8, const float * x_sc, const float * x_sum,
                        float (&acc)[2][4][4]) {
        Q4_UNROLL
        for (int im = 0; im < 2; ++im) {
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                Q4_UNROLL
                for (int e = 0; e < 4; ++e) {
                    acc[im][j][e] = 0.0f;
                }
            }
        }
        uint4 w_raw0 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (K == 4) {
            if (a.n_embd > 0) {
                const uint32_t * bp0 = W32 + (size_t) wk * row_stride + w_col_off;
                w_raw0               = __ldg(reinterpret_cast<const uint4 *>(bp0) + l32);
            }
        }
        for (int k0 = 0; k0 < a.n_embd; k0 += 128) {
            const int kb = k0 >> 7;
            if (tid < 64) {
                if (tid < m_cnt) {
                    const size_t pos = (size_t) (pos0 + tid);
                    sh_xsc[tid]      = x_sc[pos * n_e_b + (size_t) kb];
                    sh_xsum[tid]     = x_sum[pos * n_e_b + (size_t) kb];
                } else {
                    sh_xsc[tid]  = 0.0f;
                    sh_xsum[tid] = 0.0f;
                }
            }
            for (int u = 0; u < n_u; ++u) {
                const int idx     = tid + u * NT;
                const int m       = idx >> 3;         // 0..31 or 32..63
                const int c       = (idx & 7) << 4;   // 0, 16, .., 112
                const int col_swz = c ^ ((m & 3) << 4);
                uint4     v       = make_uint4(0u, 0u, 0u, 0u);
                if (m < m_cnt) {
                    v = *reinterpret_cast<const uint4 *>(x_i8 + (size_t) (pos0 + m) * (size_t) a.n_embd +
                                                         (size_t) (k0 + c));
                }
                *reinterpret_cast<uint4 *>(sh_x + (size_t) m * 128u + (size_t) col_swz) = v;
            }

            int32_t sub[2][4][4] = {};
            Q4_UNROLL
            for (int k_sub = 0; k_sub < 128; k_sub += 64) {
                int8_t * const sh_wb   = sh_w + (size_t) (k_sub >> 6) * 8192u;
                uint4          nxt_raw = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (K == 4) {
                    if (k_sub == 0) {
                        const int        kr_n = ((k0 + 64) >> 4) + wk;
                        const uint32_t * bp_n = W32 + (size_t) kr_n * row_stride + w_col_off;
                        nxt_raw               = __ldg(reinterpret_cast<const uint4 *>(bp_n) + l32);
                    } else if (k0 + 128 < a.n_embd) {
                        const int        kr_n = ((k0 + 128) >> 4) + wk;
                        const uint32_t * bp_n = W32 + (size_t) kr_n * row_stride + w_col_off;
                        nxt_raw               = __ldg(reinterpret_cast<const uint4 *>(bp_n) + l32);
                    }
                    q4k_moe_decode_4tiles_i8_u4_swz(it, w_raw0, l32, prev_in_sg, sh_wb, wn * 64, wk * 16);
                    w_raw0 = nxt_raw;
                } else {
                    const int        kr = ((k0 + k_sub) >> 4) + wk;
                    const uint32_t * bp = W32 + (size_t) kr * row_stride + w_col_off;
                    q4k_moe_decode_4tiles_i8_swz<K>(it, bp, l32, prev_in_sg, sh_wb, wn * 64, wk * 16);
                }
                q4_sync(it);

                if (warp_do_m) {
                    Q4_UNROLL
                    for (int ks = 0; ks < 64; ks += 32) {
                        uint32_t b0[4], b1[4];
                        Q4_UNROLL
                        for (int j = 0; j < 4; ++j) {
                            const int      row = rr + j * 8 + (l32 & 7);
                            const int      col = (ks + ((l32 >> 3) & 1) * 16) ^ ((row & 3) << 4);
                            const unsigned sp  = (unsigned) __cvta_generic_to_shared(sh_wb + row * 64 + col);
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                         : "=r"(b0[j]), "=r"(b1[j])
                                         : "r"(sp));
                        }
                        const int      row0 = mt0 + (l32 & 15);
                        const int      col0 = (k_sub + ks + (l32 >> 4) * 16) ^ ((row0 & 3) << 4);
                        const unsigned sp0  = (unsigned) __cvta_generic_to_shared(sh_x + row0 * 128 + col0);
                        uint32_t       a0, a1, a2, a3;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                                     : "r"(sp0));
                        Q4_UNROLL
                        for (int j = 0; j < 4; ++j) {
                            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                                "{%0,%1,%2,%3};"
                                : "+r"(sub[0][j][0]), "+r"(sub[0][j][1]), "+r"(sub[0][j][2]), "+r"(sub[0][j][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[j]), "r"(b1[j]));
                        }
                        if (two_h) {
                            const int      row1 = mt0 + 32 + (l32 & 15);
                            const int      col1 = (k_sub + ks + (l32 >> 4) * 16) ^ ((row1 & 3) << 4);
                            const unsigned sp1  = (unsigned) __cvta_generic_to_shared(sh_x + row1 * 128 + col1);
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                                         : "r"(sp1));
                            Q4_UNROLL
                            for (int j = 0; j < 4; ++j) {
                                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                                    "{%8,%9}, {%0,%1,%2,%3};"
                                    : "+r"(sub[1][j][0]), "+r"(sub[1][j][1]), "+r"(sub[1][j][2]), "+r"(sub[1][j][3])
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[j]), "r"(b1[j]));
                            }
                        }
                    }
                }
            }

            if (warp_do_m) {
                const int   r0a = mt0 + tr0;
                const int   r0b = r0a + 8;
                const float sc0 = sh_xsc[r0a] * w_scale;
                const float bi0 = sh_xsum[r0a] * r_bias;
                const float sc1 = sh_xsc[r0b] * w_scale;
                const float bi1 = sh_xsum[r0b] * r_bias;
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    acc[0][j][0] = q4_fma((float) sub[0][j][0], sc0, acc[0][j][0] + bi0);
                    acc[0][j][1] = q4_fma((float) sub[0][j][1], sc0, acc[0][j][1] + bi0);
                    acc[0][j][2] = q4_fma((float) sub[0][j][2], sc1, acc[0][j][2] + bi1);
                    acc[0][j][3] = q4_fma((float) sub[0][j][3], sc1, acc[0][j][3] + bi1);
                }
                if (two_h) {
                    const int   r1a = mt0 + 32 + tr0;
                    const int   r1b = r1a + 8;
                    const float sc2 = sh_xsc[r1a] * w_scale;
                    const float bi2 = sh_xsum[r1a] * r_bias;
                    const float sc3 = sh_xsc[r1b] * w_scale;
                    const float bi3 = sh_xsum[r1b] * r_bias;
                    Q4_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        acc[1][j][0] = q4_fma((float) sub[1][j][0], sc2, acc[1][j][0] + bi2);
                        acc[1][j][1] = q4_fma((float) sub[1][j][1], sc2, acc[1][j][1] + bi2);
                        acc[1][j][2] = q4_fma((float) sub[1][j][2], sc3, acc[1][j][2] + bi3);
                        acc[1][j][3] = q4_fma((float) sub[1][j][3], sc3, acc[1][j][3] + bi3);
                    }
                }
            }
            q4_sync(it);
        }
    };

    float acc[2][4][4];
    // Pass 1: Gate projection -> Had128 * g_svh -> SiLU * d_suh -> sh_silu[64][128] FP16 (uses only 1 acc!).
    run_proj(G32, gx_i8, gx_sc, gx_sum, acc);
    {
        float *      sh_c = reinterpret_cast<float *>(p_work);
        const uint2  gsv  = *reinterpret_cast<const uint2 *>(a.gate.svh + (size_t) exp * (size_t) a.n_ff + nbase);
        const float2 gs0  = q4_f16x2_to_f32x2(gsv.x);
        const float2 gs1  = q4_f16x2_to_f32x2(gsv.y);
        const uint2  dsv  = *reinterpret_cast<const uint2 *>(a.down.suh + (size_t) exp * (size_t) a.n_ff + nbase);
        const float2 ds0  = q4_f16x2_to_f32x2(dsv.x);
        const float2 ds1  = q4_f16x2_to_f32x2(dsv.y);
        for (int half = 0; half < n_half; ++half) {
            if (half > 0) {
                q4_sync(it);
            }
            if (warp_do_m) {
                const int r_a = mt0 + tr0;
                const int r_b = r_a + 8;
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const int c = rr + j * 8 + rc0;
                    *reinterpret_cast<float2 *>(sh_c + (size_t) r_a * 128u + (size_t) c) =
                        make_float2(acc[half][j][0], acc[half][j][1]);
                    *reinterpret_cast<float2 *>(sh_c + (size_t) r_b * 128u + (size_t) c) =
                        make_float2(acc[half][j][2], acc[half][j][3]);
                }
            }
            q4_sync(it);
            for (int ml = w32; ml < 32; ml += 8) {
                const int m = half * 32 + ml;
                if (m < m_cnt) {
                    float4 gv = *reinterpret_cast<const float4 *>(sh_c + (size_t) ml * 128u + (size_t) (l32 << 2));
                    q4k_exl3_had128_reg(it, gv.x, gv.y, gv.z, gv.w, l32, nullptr);
                    gv.x *= gs0.x;
                    gv.y *= gs0.y;
                    gv.z *= gs1.x;
                    gv.w *= gs1.y;
                    const float a0 = gv.x * q4_fast_sigmoid(gv.x) * ds0.x;
                    const float a1 = gv.y * q4_fast_sigmoid(gv.y) * ds0.y;
                    const float a2 = gv.z * q4_fast_sigmoid(gv.z) * ds1.x;
                    const float a3 = gv.w * q4_fast_sigmoid(gv.w) * ds1.y;
                    *reinterpret_cast<uint2 *>(sh_silu + (size_t) m * 128u + (size_t) (l32 << 2)) =
                        make_uint2(q4_f32x2_to_f16x2(a0, a1), q4_f32x2_to_f16x2(a2, a3));
                }
            }
        }
        q4_sync(it);
    }

    // Pass 2: Up projection (reusing exact same acc registers!) -> Had128 * u_svh * sh_silu -> Had128 -> int8 act_i8.
    run_proj(U32, ux_i8, ux_sc, ux_sum, acc);
    {
        const size_t S_tot   = (size_t) a.T * (size_t) a.k_il;
        const size_t n_ff_b  = (size_t) (a.n_ff >> 7);
        int8_t *     act_i8  = reinterpret_cast<int8_t *>(a.act_h);
        float *      act_sc  = a.act_h + ((S_tot * (size_t) a.n_ff) >> 2);
        float *      act_sum = act_sc + S_tot * n_ff_b;
        float *      sh_c    = reinterpret_cast<float *>(p_work);
        const uint2  usv     = *reinterpret_cast<const uint2 *>(a.up.svh + (size_t) exp * (size_t) a.n_ff + nbase);
        const float2 us0     = q4_f16x2_to_f32x2(usv.x);
        const float2 us1     = q4_f16x2_to_f32x2(usv.y);

        for (int half = 0; half < n_half; ++half) {
            if (half > 0) {
                q4_sync(it);
            }
            if (warp_do_m) {
                const int r_a = mt0 + tr0;
                const int r_b = r_a + 8;
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const int c = rr + j * 8 + rc0;
                    *reinterpret_cast<float2 *>(sh_c + (size_t) r_a * 128u + (size_t) c) =
                        make_float2(acc[half][j][0], acc[half][j][1]);
                    *reinterpret_cast<float2 *>(sh_c + (size_t) r_b * 128u + (size_t) c) =
                        make_float2(acc[half][j][2], acc[half][j][3]);
                }
            }
            q4_sync(it);

            for (int ml = w32; ml < 32; ml += 8) {
                const int m = half * 32 + ml;
                if (m < m_cnt) {
                    float4       uv = *reinterpret_cast<const float4 *>(sh_c + (size_t) ml * 128u + (size_t) (l32 << 2));
                    const uint2  sv = *reinterpret_cast<const uint2 *>(sh_silu + (size_t) m * 128u + (size_t) (l32 << 2));
                    const float2 g0 = q4_f16x2_to_f32x2(sv.x);
                    const float2 g1 = q4_f16x2_to_f32x2(sv.y);
                    q4k_exl3_had128_reg(it, uv.x, uv.y, uv.z, uv.w, l32, nullptr);
                    float a0 = g0.x * (uv.x * us0.x);
                    float a1 = g0.y * (uv.y * us0.y);
                    float a2 = g1.x * (uv.z * us1.x);
                    float a3 = g1.y * (uv.w * us1.y);
                    q4k_exl3_had128_reg(it, a0, a1, a2, a3, l32, nullptr);
                    float mx = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
                    float sm = (a0 + a1) + (a2 + a3);
                    Q4_UNROLL
                    for (int mask = 1; mask < 32; mask <<= 1) {
                        mx = fmaxf(mx, q4_shfl_xor(it, mx, mask));
                        sm += q4_shfl_xor(it, sm, mask);
                    }
                    const float  inv_sc = mx > 0.0f ? (127.0f / mx) : 0.0f;
                    const size_t pos    = (size_t) (pos0 + m);
                    *reinterpret_cast<uint32_t *>(act_i8 + pos * (size_t) a.n_ff + (size_t) nbase) =
                        q4k_exl3_pack4_i8(a0, a1, a2, a3, inv_sc);
                    if (l32 == 0) {
                        act_sc[pos * n_ff_b + (size_t) blk]  = mx * (1.0f / 127.0f);
                        act_sum[pos * n_ff_b + (size_t) blk] = sm;
                    }
                }
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

template <int NT, int K>
Q4_DEV void q4k_moe_prefill_b_i8(const q4_item & it, unsigned char * lds, const q4a_moe_exl3_prefill & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NT == 256, "q4k_moe_prefill_b_i8: NT = 256");
    static_assert(K >= 1 && K <= 8, "q4k_moe_prefill_b_i8: K = 1..8");
    const int tile_id = it.by();
    if (tile_id >= a.n_tiles[0]) {
        return;
    }
    const int       exp     = a.tile_e[tile_id];
    const uint8_t * d_bytes = q4k_moe_exl3_ptr(a.down, exp);
    if (d_bytes == nullptr) {
        return;
    }

    const int        tid        = it.tid();
    const int        w32        = tid >> 5;
    const int        l32        = tid & 31;
    const int        blk        = it.bx();
    const int        n0         = blk << 7;
    const int        pos0       = a.tile_pos[tile_id];
    const int        m_cnt      = a.tile_m[tile_id];
    const int        two_h      = m_cnt > 32 ? 1 : 0;
    const int        mt0        = (w32 >> 2) * 16;
    const int        warp_do_m  = (m_cnt > 16 || mt0 == 0) ? 1 : 0;
    const int        rr         = (w32 & 3) * 32;
    const int        wk         = w32 & 3;
    const int        wn         = w32 >> 2;
    const int        prev_in_sg = (l32 & ~7) | ((l32 + 7) & 7);
    constexpr int    TWORDS     = 8 * K;
    const size_t     row_stride = (size_t) (a.n_embd >> 4) * (size_t) TWORDS;
    const size_t     w_col_off  = (size_t) (blk * 8 + wn * 4) * (size_t) TWORDS;
    const uint32_t * D32        = reinterpret_cast<const uint32_t *>(d_bytes);

    const size_t   S_tot   = (size_t) a.T * (size_t) a.k_il;
    const size_t   n_ff_b  = (size_t) (a.n_ff >> 7);
    const int8_t * act_i8  = reinterpret_cast<const int8_t *>(a.act_h);
    const float *  act_sc  = a.act_h + ((S_tot * (size_t) a.n_ff) >> 2);
    const float *  act_sum = act_sc + S_tot * n_ff_b;

    unsigned char * p       = lds;
    int8_t *        sh_a    = q4k_exl3_lds_take32<int8_t>(p, 64u * 128u);
    int8_t *        sh_w    = q4k_exl3_lds_take32<int8_t>(p, 2u * 128u * 64u);
    float *         sh_sc   = q4k_exl3_lds_take32<float>(p, 64u);
    float *         sh_sum  = q4k_exl3_lds_take32<float>(p, 64u);

    float acc[2][4][4];
    Q4_UNROLL
    for (int im = 0; im < 2; ++im) {
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            Q4_UNROLL
            for (int e = 0; e < 4; ++e) {
                acc[im][j][e] = 0.0f;
            }
        }
    }

    const float w_scale = 4.0f * q4k_exl3_k_inv();
    const float r_bias  = q4k_exl3_k_resid() - 0.5f * q4k_exl3_k_inv();
    const int   tr0     = l32 >> 2;
    const int   rc0     = (l32 & 3) << 1;

    uint4 d_raw0 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (K == 4) {
        if (a.n_ff > 0) {
            const uint32_t * bp0 = D32 + (size_t) wk * row_stride + w_col_off;
            d_raw0               = __ldg(reinterpret_cast<const uint4 *>(bp0) + l32);
        }
    }
    const int n_u_b = two_h ? 2 : 1;

    for (int k0 = 0; k0 < a.n_ff; k0 += 128) {
        const size_t kblk = (size_t) (k0 >> 7);
        if (tid < 64) {
            if (tid < m_cnt) {
                const size_t pos = (size_t) (pos0 + tid);
                sh_sc[tid]       = act_sc[pos * n_ff_b + kblk];
                sh_sum[tid]      = act_sum[pos * n_ff_b + kblk];
            } else {
                sh_sc[tid]  = 0.0f;
                sh_sum[tid] = 0.0f;
            }
        }
        // Stage 32 or 64 x 128 bytes of act_i8 into swizzled sh_a.
        for (int u = 0; u < n_u_b; ++u) {
            const int idx     = tid + u * NT;
            const int m       = idx >> 3;
            const int c       = (idx & 7) << 4;
            const int col_swz = c ^ ((m & 3) << 4);
            uint4     v       = make_uint4(0u, 0u, 0u, 0u);
            if (m < m_cnt) {
                v = *reinterpret_cast<const uint4 *>(act_i8 + (size_t) (pos0 + m) * (size_t) a.n_ff +
                                                     (size_t) (k0 + c));
            }
            *reinterpret_cast<uint4 *>(sh_a + (size_t) m * 128u + (size_t) col_swz) = v;
        }

        int32_t sub[2][4][4] = {};
        Q4_UNROLL
        for (int k_sub = 0; k_sub < 128; k_sub += 64) {
            int8_t * const sh_wb = sh_w + (size_t) (k_sub >> 6) * 8192u;
            uint4          d_nxt = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (K == 4) {
                if (k_sub == 0) {
                    const int        kr_n = ((k0 + 64) >> 4) + wk;
                    const uint32_t * bp_n = D32 + (size_t) kr_n * row_stride + w_col_off;
                    d_nxt                 = __ldg(reinterpret_cast<const uint4 *>(bp_n) + l32);
                } else if (k0 + 128 < a.n_ff) {
                    const int        kr_n = ((k0 + 128) >> 4) + wk;
                    const uint32_t * bp_n = D32 + (size_t) kr_n * row_stride + w_col_off;
                    d_nxt                 = __ldg(reinterpret_cast<const uint4 *>(bp_n) + l32);
                }
                q4k_moe_decode_4tiles_i8_u4_swz(it, d_raw0, l32, prev_in_sg, sh_wb, wn * 64, wk * 16);
                d_raw0 = d_nxt;
            } else {
                const int        kr = ((k0 + k_sub) >> 4) + wk;
                const uint32_t * bp = D32 + (size_t) kr * row_stride + w_col_off;
                q4k_moe_decode_4tiles_i8_swz<K>(it, bp, l32, prev_in_sg, sh_wb, wn * 64, wk * 16);
            }
            q4_sync(it);

            if (warp_do_m) {
                Q4_UNROLL
                for (int ks = 0; ks < 64; ks += 32) {
                    uint32_t b0[4], b1[4];
                    Q4_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        const int      row = rr + j * 8 + (l32 & 7);
                        const int      col = (ks + ((l32 >> 3) & 1) * 16) ^ ((row & 3) << 4);
                        const unsigned sp  = (unsigned) __cvta_generic_to_shared(sh_wb + row * 64 + col);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                                     : "=r"(b0[j]), "=r"(b1[j])
                                     : "r"(sp));
                    }
                    const int      row0 = mt0 + (l32 & 15);
                    const int      col0 = (k_sub + ks + (l32 >> 4) * 16) ^ ((row0 & 3) << 4);
                    const unsigned sp0  = (unsigned) __cvta_generic_to_shared(sh_a + row0 * 128 + col0);
                    uint32_t       a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                                 : "r"(sp0));
                    Q4_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                            "{%0,%1,%2,%3};"
                            : "+r"(sub[0][j][0]), "+r"(sub[0][j][1]), "+r"(sub[0][j][2]), "+r"(sub[0][j][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[j]), "r"(b1[j]));
                    }
                    if (two_h) {
                        const int      row1 = mt0 + 32 + (l32 & 15);
                        const int      col1 = (k_sub + ks + (l32 >> 4) * 16) ^ ((row1 & 3) << 4);
                        const unsigned sp1  = (unsigned) __cvta_generic_to_shared(sh_a + row1 * 128 + col1);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                                     : "r"(sp1));
                        Q4_UNROLL
                        for (int j = 0; j < 4; ++j) {
                            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                                "{%8,%9}, {%0,%1,%2,%3};"
                                : "+r"(sub[1][j][0]), "+r"(sub[1][j][1]), "+r"(sub[1][j][2]), "+r"(sub[1][j][3])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[j]), "r"(b1[j]));
                        }
                    }
                }
            }
        }

        if (warp_do_m) {
            const int   r0a = mt0 + tr0;
            const int   r0b = r0a + 8;
            const float sc0 = sh_sc[r0a] * w_scale;
            const float bi0 = sh_sum[r0a] * r_bias;
            const float sc1 = sh_sc[r0b] * w_scale;
            const float bi1 = sh_sum[r0b] * r_bias;
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                acc[0][j][0] = q4_fma((float) sub[0][j][0], sc0, acc[0][j][0] + bi0);
                acc[0][j][1] = q4_fma((float) sub[0][j][1], sc0, acc[0][j][1] + bi0);
                acc[0][j][2] = q4_fma((float) sub[0][j][2], sc1, acc[0][j][2] + bi1);
                acc[0][j][3] = q4_fma((float) sub[0][j][3], sc1, acc[0][j][3] + bi1);
            }
            if (two_h) {
                const int   r1a = mt0 + 32 + tr0;
                const int   r1b = r1a + 8;
                const float sc2 = sh_sc[r1a] * w_scale;
                const float bi2 = sh_sum[r1a] * r_bias;
                const float sc3 = sh_sc[r1b] * w_scale;
                const float bi3 = sh_sum[r1b] * r_bias;
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    acc[1][j][0] = q4_fma((float) sub[1][j][0], sc2, acc[1][j][0] + bi2);
                    acc[1][j][1] = q4_fma((float) sub[1][j][1], sc2, acc[1][j][1] + bi2);
                    acc[1][j][2] = q4_fma((float) sub[1][j][2], sc3, acc[1][j][2] + bi3);
                    acc[1][j][3] = q4_fma((float) sub[1][j][3], sc3, acc[1][j][3] + bi3);
                }
            }
        }
        q4_sync(it);
    }

    // Two-pass 32-row epilogue overlaying sh_a (16 KB = 32 * 128 * 4B); write FP16 into a.d_out.
    float *      sh_c   = reinterpret_cast<float *>(sh_a);
    uint16_t *   d_f16  = reinterpret_cast<uint16_t *>(a.d_out);
    const int    base   = n0 + (l32 << 2);
    const uint2  sv     = *reinterpret_cast<const uint2 *>(a.down.svh + (size_t) exp * (size_t) a.n_embd + base);
    const float2 s0     = q4_f16x2_to_f32x2(sv.x);
    const float2 s1     = q4_f16x2_to_f32x2(sv.y);
    const int    n_half = two_h ? 2 : 1;
    for (int half = 0; half < n_half; ++half) {
        if (half > 0) {
            q4_sync(it);
        }
        if (warp_do_m) {
            const int r_a = mt0 + tr0;
            const int r_b = r_a + 8;
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const int c = rr + j * 8 + rc0;
                *reinterpret_cast<float2 *>(sh_c + (size_t) r_a * 128u + (size_t) c) =
                    make_float2(acc[half][j][0], acc[half][j][1]);
                *reinterpret_cast<float2 *>(sh_c + (size_t) r_b * 128u + (size_t) c) =
                    make_float2(acc[half][j][2], acc[half][j][3]);
            }
        }
        q4_sync(it);
        for (int ml = w32; ml < 32; ml += 8) {
            const int m = half * 32 + ml;
            if (m < m_cnt) {
                float4 v = *reinterpret_cast<const float4 *>(sh_c + (size_t) ml * 128u + (size_t) (l32 << 2));
                q4k_exl3_had128_reg(it, v.x, v.y, v.z, v.w, l32, nullptr);
                const int   pos = pos0 + m;
                const float wt  = a.sorted_wt[pos];
                v.x *= wt * s0.x;
                v.y *= wt * s0.y;
                v.z *= wt * s1.x;
                v.w *= wt * s1.y;
                const int sl = a.sorted_slot[pos];
                *reinterpret_cast<uint2 *>(d_f16 + (size_t) sl * (size_t) a.n_embd + base) =
                    make_uint2(q4_f32x2_to_f16x2(v.x, v.y), q4_f32x2_to_f16x2(v.z, v.w));
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

template <int NT>
Q4_DEV void q4k_moe_prefill_cpu_scatter_f16(const q4_item & it, unsigned char * lds, const q4a_moe_exl3_prefill & a) {
    static_assert(NT == 256, "q4k_moe_prefill_cpu_scatter_f16: NT = 256");
    (void) lds;
    const int e4    = a.n_embd >> 2;
    const int n_vec = a.cpu_n_slots * e4;
    const int vidx  = it.bx() * NT + it.tid();
    if (vidx >= n_vec) {
        return;
    }
    const int   idx   = vidx / e4;
    const int   c4    = vidx - idx * e4;
    const int   sl    = a.cpu_out_slot[idx];
    const uint2 hv    = reinterpret_cast<const uint2 *>(a.cpu_out_f16)[(size_t) idx * (size_t) e4 + (size_t) c4];
    uint16_t *  d_f16 = reinterpret_cast<uint16_t *>(a.d_out);
    *reinterpret_cast<uint2 *>(d_f16 + (size_t) sl * (size_t) a.n_embd + (size_t) (c4 << 2)) = hv;
}

template <int NT>
Q4_DEV void q4k_moe_prefill_combine_f16(const q4_item & it, unsigned char * lds, const q4a_moe_exl3_prefill & a) {
    static_assert(NT == 256, "q4k_moe_prefill_combine_f16: NT = 256");
    (void) lds;
    const int e4    = a.n_embd >> 2;
    const int n_vec = a.T * e4;
    const int vidx  = it.bx() * NT + it.tid();
    if (vidx >= n_vec) {
        return;
    }
    const int     t   = e4 == 512 ? (vidx >> 9) : (vidx / e4);
    const int     c4  = e4 == 512 ? (vidx & 511) : (vidx - t * e4);
    const uint2 * d2  = reinterpret_cast<const uint2 *>(a.d_out) + (size_t) (t * a.k_il) * (size_t) e4 + (size_t) c4;
    float4        acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < a.k_il; ++k) {
        const uint2  hv = d2[(size_t) k * (size_t) e4];
        const float2 f0 = q4_f16x2_to_f32x2(hv.x);
        const float2 f1 = q4_f16x2_to_f32x2(hv.y);
        acc.x += f0.x;
        acc.y += f0.y;
        acc.z += f1.x;
        acc.w += f1.y;
    }
    if (a.sh_out != nullptr) {
        const float4 sv = reinterpret_cast<const float4 *>(a.sh_out)[(size_t) t * (size_t) e4 + (size_t) c4];
        const float  sg = a.sh_gate[t];
        acc.x           = q4_fma(sg, sv.x, acc.x);
        acc.y           = q4_fma(sg, sv.y, acc.y);
        acc.z           = q4_fma(sg, sv.z, acc.z);
        acc.w           = q4_fma(sg, sv.w, acc.w);
    }
    *reinterpret_cast<float4 *>(a.out + (size_t) t * (size_t) a.ldo + (size_t) (c4 << 2)) = acc;
}

bool q4g_moe_exl3_prefill_supported();
void q4g_moe_exl3_prefill(q4g_stream_t s, const q4a_moe_exl3_prefill & a);
void q4g_moe_exl3_check();
#endif
