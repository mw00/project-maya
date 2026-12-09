// Project Maya - qwen4moe
//
// q4k_gdn.h - the gated DeltaNet kernels (docs/qwen4moe/GPU_DESIGN.md 4.9), one body each for every backend (CUDA,
// HIP, SYCL, the CPU emulation); the arguments are q4a_gdn (gpu/q4a_gdn.h), the launchers gpu/q4g_gdn.cu and
// sycl/q4s_gdn.cpp. Per GDN layer and step: gdn_conv, gdn_prep, then gdn_scan (or gdn_wy), then gdn_out.
//
//   q4k_gdn_conv<NT>        one thread per channel c and 16 tokens, grid (ceil(cd / NT), ceil(T_cap / 16)): the window
//                           [conv state (dc - 1) | qkv of the step], sum = sum + win[t + i] * w[c][i] for i ascending
//                           from 0.0f (mul then add, the reference's order: bit for bit), silu (q4x_silu); the first
//                           token tile (the only reader of the window) writes the last dc - 1 inputs back. No barrier,
//                           no shuffle.
//   q4k_gdn_prep<NT>        grid (max(ceil(2 Hk / 16), ceil(Hv / NT)), T_cap): one 16-group per (t, q or k head):
//                           the L2 norm of 4.4, ss = canonical dot(x, x), mean = ss / S, scale = 1 / sqrt(mean +
//                           eps / S), x = (x * scale) * (1 / sqrt(S)), in place; thread (bx * NT + tid) < Hv per t:
//                           beta = sigmoid(b), g = softplus(alpha + dt[h]) * a[h] (q4x_*).
//   q4k_gdn_scan<NT, R>     the delta rule token by token, decode and the canonical prefill: one 16-group per state
//                           row (h, j), S = 16 R, grid (Hv S / 16) work-groups of 16 rows (one value head each); lane l
//                           keeps the row's key dims l R .. l R + R - 1 in registers (the canonical segments of a dot of
//                           S values) for all T tokens of the step; per token (key head kh = h % Hk, k and q staged in
//                           group-local memory, double-buffered, the next token's inputs loaded during this one):
//                             M_j *= exp(g);  d = dot(M_j, k);  delta = (v_j - d) * beta;  M_j[i] = M_j[i] + k[i]*delta;
//                             o_j = dot(M_j, q) * (1 / sqrt(S))
//                           with the canonical dot (q4_seg_len(S) = R): the 16 lane sums go through group-local memory
//                           and are added in q4_sum16's tree (two barriers a token, no shuffle; the same bits as
//                           q4_sum16 at every sub-group width). The same arithmetic for every token,
//                           so a step of T tokens gives the bits of T steps of one (class B), and chunked prefill =
//                           one-shot = decode.
//   q4k_gdn_out<NT>         grid (ceil(Hv / 16), T_cap): one 16-group per (t, value head): the gated RMSNorm of 4.4,
//                           y = ((o * scale) * ssm_norm[i]) * sigmoid(z), scale = 1 / sqrt(dot(o, o) / S + eps): the
//                           bits of q4k_norm with w = ssm_norm, post = 1 and the gate z.
//   q4k_gdn_wy_mat<NT, C>   the fast prefill (repeatable off), part 1: per (chunk of C tokens, value head), grid
//   q4k_gdn_wy_state<NT,R,C>  (ceil(T_cap / C), Hv), what does not depend on the state: with the segment sums
//                           S_r(s) = sum_{s < t <= r} g_t, accumulated per row backwards (S_r(r) = 0, S_r(s) = S_r(s + 1)
//                           + g_{s+1}, never as a difference of two cumulative sums), D[r][s] = exp(S_r(s)), G_r =
//                           S_r(-1), A[r][s] = beta_r D[r][s] (k_s . k_r) for s < r, and TI = (I + A)^-1 (forward
//                           substitution, one column per thread):
//                             Wk = TI diag(beta e^G) K,  Uv = TI diag(beta) V,  Wq[r][s] = D[r][s] (k_s . q_r) (s <= r),
//                             eG[r] = e^{G_r},  dC[s] = exp(S_last(s)).
//                           Part 2, grid (Hv S / 16) as the scan, the chunks in order, the rows in registers:
//                             u_r = Uv_r - Wk_r . M0_j;  o_r = scale (e^{G_r} (q_r . M0_j) + sum_{s <= r} Wq[r][s] u_s);
//                             M_j = e^{G_last} M0_j + sum_s dC[s] u_s k_s.
//                           FP32 throughout, in its own fixed order (the same bits on every run of a device, not
//                           the canonical bits): tested against the scan by tolerance (4.9).
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - ggml_ssm_conv (ops.cpp:10122-10128), the L2 norm
// (models.h:14, qwen4exp.cpp:1203-1204), beta and g (qwen4exp.cpp:1139-1146), ggml_gated_delta_net_ext's token loop
// (ops.cpp:11440-11481), build_norm_gated (qwen4exp.cpp:714-724). The code here is written for this engine.

#pragma once

#include "q4_gpu.h"
#include "q4a_gdn.h"
#if defined(Q4_GPU_HIP)
#    include "q4k_amd_mma.h"
#endif

#include "../q4_gguf.h"  // q4::error

#include <string>

// conv taps a kernel takes (the window lives in registers), and the tokens of one conv thread (grid y: token tiles)
#define Q4K_GDN_DC_MAX  8
#define Q4K_GDN_CONV_TT 16

// the work-group size of every GDN launch (rule R4: the launchers launch exactly NT threads)
#define Q4K_GDN_NT 256

// ---------------------------------------------------------------------------------------------------------------
// group-local memory of each kernel (q4_lds_take rounds each piece up to 16 bytes)

Q4_HD size_t q4k_gdn_lds_round(size_t floats) {
    return (floats * sizeof(float) + 15) & ~(size_t) 15;
}

Q4_HD size_t q4k_gdn_scan_lds_bytes(int S) {
    const size_t tb = S <= 128 ? 8u : 4u;
    return q4k_gdn_lds_round(2u * tb * (size_t) (2 * S)) + q4k_gdn_lds_round(4u * tb);
}

Q4_HD size_t q4k_gdn_wy_mat_lds_bytes() {
    const size_t c = Q4A_GDN_WY_C;
    return 2 * q4k_gdn_lds_round(c * (c + 1)) + 3 * q4k_gdn_lds_round(c);
}

Q4_HD size_t q4k_gdn_wy_state_lds_bytes(int S) {
    const size_t sp = (size_t) S + 1, c = Q4A_GDN_WY_C;
    return 3 * q4k_gdn_lds_round(16 * sp) + 2 * q4k_gdn_lds_round(c * 16);
}

// ---------------------------------------------------------------------------------------------------------------
// gdn_conv

template <int NT>
Q4_DEV void q4k_gdn_conv(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_gdn_conv: 64 to Q4_NT_MAX threads, a multiple of 64");
    static_assert(Q4K_GDN_CONV_TT >= Q4K_GDN_DC_MAX, "q4k_gdn_conv: only the first token tile reads the window");
    (void) lds;
    const int T  = a.seq.step->T;
    const int cd = q4a_gdn_cd(a);
    const int c  = it.bx() * NT + it.tid();
    const int t0 = it.by() * Q4K_GDN_CONV_TT;  // this thread's tokens: t0 .. t1 - 1
    if (c >= cd || t0 >= T) {
        return;  // no barrier or shuffle below
    }
    const int     t1 = q4_min(T, t0 + Q4K_GDN_CONV_TT);
    const int     dc = a.dc;
    const int     k1 = dc - 1;
    float *       st = k1 > 0 ? q4a_gdn_conv_state(a, a.seq.step->slot) + (size_t) c * (size_t) k1 : nullptr;
    const float * w  = a.conv_w + (size_t) c * (size_t) dc;
    const float * xc = a.qkv + (size_t) c;
    const size_t  ld = (size_t) a.ld_qkv;

    // win[0 .. dc - 2]: the dc - 1 inputs before the token, oldest first (input -1 - j is the window's slot k1 - 1 -
    // j; only the first tile, t0 = 0, reads the window); win[dc - 1]: the input of the token
    float wr[Q4K_GDN_DC_MAX], win[Q4K_GDN_DC_MAX], w0[Q4K_GDN_DC_MAX];
    Q4_UNROLL
    for (int i = 0; i < Q4K_GDN_DC_MAX; ++i) {
        const int idx = t0 - k1 + i;
        wr[i]         = i < dc ? w[i] : 0.0f;
        win[i]        = i < k1 ? (idx < 0 ? st[idx + k1] : xc[(size_t) idx * ld]) : 0.0f;
        w0[i]         = win[i];
    }
    for (int t = t0; t < t1; ++t) {
        const float xv = xc[(size_t) t * ld];
        Q4_UNROLL
        for (int i = 0; i < Q4K_GDN_DC_MAX; ++i) {
            if (i == k1) {
                win[i] = xv;
            }
        }
        float sum = 0.0f;
        Q4_UNROLL
        for (int i = 0; i < Q4K_GDN_DC_MAX; ++i) {
            if (i < dc) {
                sum = sum + win[i] * wr[i];
            }
        }
        const size_t at = (size_t) t * (size_t) cd + (size_t) c;
        if (a.x_raw) {
            a.x_raw[at] = sum;
        }
        a.x[at] = q4x_silu(sum);
        Q4_UNROLL
        for (int i = 0; i + 1 < Q4K_GDN_DC_MAX; ++i) {
            win[i] = win[i + 1];
        }
        if (a.st.win != nullptr && k1 > 0 && t + 1 < T) {
            float * sw = q4a_gdn_conv_win(a, t) + (size_t) c * (size_t) k1;
            Q4_UNROLL
            for (int j = 0; j < Q4K_GDN_DC_MAX; ++j) {
                if (j < k1) {
                    sw[j] = win[j];
                }
            }
        }
    }
    // the window after the step: inputs T - k1 .. T - 1, written by the first tile (the one that read it)
    if (t0 == 0) {
        Q4_UNROLL
        for (int j = 0; j < Q4K_GDN_DC_MAX; ++j) {
            const int idx = T - k1 + j;
            if (j < k1) {
                float v = 0.0f;
                if (idx >= 0) {
                    v = xc[(size_t) idx * ld];
                } else {
                    Q4_UNROLL
                    for (int i = 0; i < Q4K_GDN_DC_MAX; ++i) {
                        v = i == idx + k1 ? w0[i] : v;
                    }
                }
                st[j] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// gdn_prep

template <int NT>
Q4_DEV void q4k_gdn_prep(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_gdn_prep: 64 to Q4_NT_MAX threads, a multiple of 64");
    (void) lds;
    const int t = it.by();
    if (t >= a.seq.step->T) {
        return;  // the whole work-group
    }
    const int S  = a.S;
    const int cd = q4a_gdn_cd(a);

    // beta and g of value head hb
    const int hb = it.bx() * NT + it.tid();
    if (hb < a.Hv) {
        const float bl = a.b[(size_t) t * (size_t) a.ld_b + (size_t) hb];
        const float al = a.al[(size_t) t * (size_t) a.ld_al + (size_t) hb];
        a.beta[(size_t) t * (size_t) a.Hv + (size_t) hb] = q4x_sigmoid(bl);
        const float sp                                   = q4x_softplus(al + a.dt[hb]);
        a.g[(size_t) t * (size_t) a.Hv + (size_t) hb]    = sp * a.a[hb];
    }

    // the L2 norm of row r: q heads 0 .. Hk - 1, then k heads (row r starts at r * S: k follows q in x)
    const int     r   = it.bx() * (NT / 16) + q4_group16(it);
    const bool    on  = r < 2 * a.Hk;
    float *       row = a.x + (size_t) t * (size_t) cd + (size_t) (on ? r : 0) * (size_t) S;
    const float   ss  = q4_dot16(it, row, row, on ? S : 0);  // every lane of the sub-group (rule R5)
    if (on) {
        const float mean  = ss / (float) S;
        const float eps   = a.eps / (float) S;
        const float scale = 1.0f / q4_sqrtf(mean + eps);
        const float post  = 1.0f / q4_sqrtf((float) S);
        const int   lr    = q4_seg_len(S);
        for (int s = q4_lane16(it); s * lr < S; s += 16) {  // the lane's own segments of the dot
            const int e1 = s * lr + lr < S ? s * lr + lr : S;
            for (int e = s * lr; e < e1; ++e) {
                row[e] = (row[e] * scale) * post;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// gdn_scan

template <int NT, int R>
Q4_DEV void q4k_gdn_scan(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_gdn_scan: 64 to Q4_NT_MAX threads, a multiple of 64");
    constexpr int S = 16 * R;  // q4_seg_len(S) = R: lane l holds the canonical segment l of every row dot
    static_assert(R >= 1 && R <= 32 && S % (NT / 16) == 0, "q4k_gdn_scan: S = 16 R, the work-group in one head");
    constexpr int RW  = NT / 16;  // rows per work-group
    constexpr int TB  = S <= 128 ? 8 : 4;
    constexpr int KQS = TB * 2 * S;
    constexpr int PF  = (KQS + NT - 1) / NT;
    const int     T   = a.seq.step->T;
    if (T <= 0) {
        return;
    }
    float * kq = q4_lds_take<float>(lds, (size_t) (2 * KQS));  // [2][TB][k | q]
    float * gb = q4_lds_take<float>(lds, (size_t) (4 * TB));   // [2][2 * TB]: eg[TB], bt[TB]

    const int tid = it.tid();
    const int g   = q4_group16(it);
    const int r0  = it.bx() * RW;
    const int row = r0 + g;
    const int h   = r0 / S;
    const int j   = row - h * S;
    const int kh  = h % a.Hk;
    const int l   = q4_lane16(it);
    const int kd  = q4a_gdn_kd(a);
    const int vd  = q4a_gdn_vd(a);
    const int cd  = q4a_gdn_cd(a);

    float * M = q4a_gdn_ssm(a, a.seq.step->slot) + (size_t) row * S + (size_t) l * R;
    float   m[R];
    Q4_UNROLL
    for (int e = 0; e < R; ++e) {
        m[e] = M[e];
    }
    const float scale = 1.0f / q4_sqrtf((float) S);

    auto load_kq_batch = [&](int t_base, float (&dst)[PF]) {
        Q4_UNROLL
        for (int p = 0; p < PF; ++p) {
            const int idx = tid + p * NT;
            if (idx < KQS) {
                const int b  = idx / (2 * S);
                const int e  = idx - b * (2 * S);
                const int tt = t_base + b;
                if (tt < T) {
                    const float * xt = a.x + (size_t) tt * (size_t) cd;
                    dst[p]           = e < S ? xt[kd + kh * S + e] : xt[kh * S + e - S];
                } else {
                    dst[p] = 0.0f;
                }
            } else {
                dst[p] = 0.0f;
            }
        }
    };
    auto store_kq_batch = [&](int half, const float (&src)[PF]) {
        float * out = kq + (size_t) half * (size_t) KQS;
        Q4_UNROLL
        for (int p = 0; p < PF; ++p) {
            const int idx = tid + p * NT;
            if (idx < KQS) {
                out[idx] = src[p];
            }
        }
    };
    auto stage_gb = [&](int half, int t_base) {
        if (tid < TB) {
            const int tt = t_base + tid;
            float *   gh = gb + half * (2 * TB);
            gh[tid]      = tt < T ? q4x_expf(a.g[(size_t) tt * (size_t) a.Hv + h]) : 0.0f;
            gh[TB + tid] = tt < T ? a.beta[(size_t) tt * (size_t) a.Hv + h] : 0.0f;
        }
    };

    float pf[PF];
    load_kq_batch(0, pf);
    store_kq_batch(0, pf);
    stage_gb(0, 0);
    q4_sync(it);

    int half = 0;
    for (int t0 = 0; t0 < T; t0 += TB) {
        const int n_tok = q4_min(TB, T - t0);
        const int tn    = t0 + TB;
        if (tn < T) {
            load_kq_batch(tn, pf);
        }
        float vb[TB];
        Q4_UNROLL
        for (int b = 0; b < TB; ++b) {
            vb[b] = b < n_tok ? a.x[(size_t) (t0 + b) * (size_t) cd + 2 * kd + h * S + j] : 0.0f;
        }

        const float * cur_kq = kq + (size_t) half * (size_t) KQS;
        const float * cur_gb = gb + half * (2 * TB);
        for (int b = 0; b < n_tok; ++b) {
            const float * kk = cur_kq + (size_t) b * (size_t) (2 * S) + l * R;
            const float * qq = kk + S;
            const float   eg = cur_gb[b];
            const float   bt = cur_gb[TB + b];
            const float   vj = vb[b];
            float         kv[R];
            float         acc = 0.0f;
            Q4_UNROLL
            for (int e = 0; e < R; ++e) {
                kv[e] = kk[e];
                m[e]  = m[e] * eg;
                acc   = q4x_fma(m[e], kv[e], acc);
            }
            const float d     = q4_sum16(it, acc);
            const float delta = (vj - d) * bt;
            acc               = 0.0f;
            Q4_UNROLL
            for (int e = 0; e < R; ++e) {
                m[e] = m[e] + kv[e] * delta;
                acc  = q4x_fma(m[e], qq[e], acc);
            }
            if (a.st.win != nullptr && t0 + b + 1 < T) {
                float * Mw = q4a_gdn_ssm_win(a, t0 + b) + (size_t) row * S + (size_t) l * R;
                Q4_UNROLL
                for (int e = 0; e < R; ++e) {
                    Mw[e] = m[e];
                }
            }
            const float o = q4_sum16(it, acc);
            if (l == 0) {
                a.o[(size_t) (t0 + b) * (size_t) vd + (size_t) (h * S + j)] = o * scale;
            }
        }

        if (tn < T) {
            const int nxt = half ^ 1;
            store_kq_batch(nxt, pf);
            stage_gb(nxt, tn);
            q4_sync(it);
            half = nxt;
        }
    }
    Q4_UNROLL
    for (int e = 0; e < R; ++e) {
        M[e] = m[e];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// gdn_out

template <int NT>
Q4_DEV void q4k_gdn_out(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_gdn_out: 64 to Q4_NT_MAX threads, a multiple of 64");
    (void) lds;
    const int t = it.by();
    if (t >= a.seq.step->T) {
        return;  // the whole work-group
    }
    const int     S  = a.S;
    const int     h  = it.bx() * (NT / 16) + q4_group16(it);
    const bool    on = h < a.Hv;
    const size_t  at = (size_t) (on ? h : 0) * (size_t) S;
    const float * x  = a.o + (size_t) t * (size_t) q4a_gdn_vd(a) + at;
    const float   ss = q4_dot16(it, x, x, on ? S : 0);  // every lane of the sub-group (rule R5)
    if (!on) {
        return;
    }
    const float   mean  = ss / (float) S;
    const float   scale = 1.0f / q4_sqrtf(mean + a.eps);
    const float * z     = a.z + (size_t) t * (size_t) a.ld_z + at;
    float *       y     = a.y + (size_t) t * (size_t) a.ld_y + at;
    const int     lr    = q4_seg_len(S);
    for (int s = q4_lane16(it); s * lr < S; s += 16) {
        const int e1 = s * lr + lr < S ? s * lr + lr : S;
        for (int e = s * lr; e < e1; ++e) {
            const float nw = (x[e] * scale) * a.norm_w[e];
            y[e]           = nw * q4x_sigmoid(z[e]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// gdn_wy, part 1: the chunk matrices (no state)

template <int NT, int C>
Q4_DEV void q4k_gdn_wy_mat(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_gdn_wy_mat: 64 to Q4_NT_MAX threads, a multiple of 64");
    constexpr int ST = 16;           // key dims per tile of the dot products
    constexpr int CP = C + 1;        // padded rows of the C x C matrices
    constexpr int NP = C * C / NT;   // dot products per thread
    static_assert(C * C % NT == 0 && C <= NT && 2 * C * (ST + 1) <= C * CP, "q4k_gdn_wy_mat: C and NT");
    const int T  = a.seq.step->T;
    const int c  = it.bx();
    const int h  = it.by();
    const int t0 = c * C;
    if (t0 >= T) {
        return;  // the whole work-group
    }
    const int Cc  = q4_min(C, T - t0);
    const int S   = a.S;
    const int Hv  = a.Hv;
    const int kh  = h % a.Hk;
    const int kd  = q4a_gdn_kd(a);
    const int cd  = q4a_gdn_cd(a);
    const int tid = it.tid();

    float * P  = q4_lds_take<float>(lds, (size_t) C * CP);  // s < r: k_r . k_s, then A; s >= r: q_s . k_r
    float * TI = q4_lds_take<float>(lds, (size_t) C * CP);  // the tiles of the dots, then (I + A)^-1
    float * gv = q4_lds_take<float>(lds, C);
    float * bv = q4_lds_take<float>(lds, C);
    float * bw = q4_lds_take<float>(lds, C);
    float * Kt = TI;
    float * Qt = TI + C * (ST + 1);

    const float * xk = a.x + (size_t) t0 * cd + kd + kh * S;  // row s of the chunk at s * cd
    const float * xq = a.x + (size_t) t0 * cd + kh * S;
    const float * xv = a.x + (size_t) t0 * cd + 2 * kd + h * S;

    // P: every dot product of the chunk, ST key dims at a time
    float acc[NP];
    Q4_UNROLL
    for (int m = 0; m < NP; ++m) {
        acc[m] = 0.0f;
    }
    for (int i0 = 0; i0 < S; i0 += ST) {
        for (int e = tid; e < C * ST; e += NT) {
            const int  r  = e / ST;
            const int  i  = e - r * ST;
            const bool in = r < Cc;
            Kt[r * (ST + 1) + i] = in ? xk[(size_t) r * cd + i0 + i] : 0.0f;
            Qt[r * (ST + 1) + i] = in ? xq[(size_t) r * cd + i0 + i] : 0.0f;
        }
        q4_sync(it);
        Q4_UNROLL
        for (int m = 0; m < NP; ++m) {
            const int     p = tid + m * NT;
            const int     r = p / C;
            const int     s = p - r * C;
            const float * u = s < r ? Kt + r * (ST + 1) : Qt + s * (ST + 1);
            const float * v = s < r ? Kt + s * (ST + 1) : Kt + r * (ST + 1);
            for (int i = 0; i < ST; ++i) {
                acc[m] = q4_fma(u[i], v[i], acc[m]);
            }
        }
        q4_sync(it);
    }
    Q4_UNROLL
    for (int m = 0; m < NP; ++m) {
        const int p = tid + m * NT;
        const int r = p / C;
        P[r * CP + (p - r * C)] = acc[m];
    }
    for (int e = tid; e < C; e += NT) {
        gv[e] = e < Cc ? a.g[(size_t) (t0 + e) * Hv + h] : 0.0f;
        bv[e] = e < Cc ? a.beta[(size_t) (t0 + e) * Hv + h] : 0.0f;
    }
    q4_sync(it);

    float * blk = a.wy + ((uint64_t) c * (uint64_t) Hv + (uint64_t) h) * q4a_gdn_wy_block(S);
    float * Wk  = blk;
    float * Uv  = blk + (size_t) C * S;
    float * Wq  = blk + (size_t) 2 * C * S;
    float * eG  = Wq + C * C;
    float * dC  = eG + C;

    // row r: the segment sums backwards, D, A (into P's lower part), Wq, e^G
    if (tid < Cc) {
        const int r  = tid;
        float *   wq = Wq + r * C;
        wq[r]        = P[r * CP + r];  // D[r][r] = 1
        float sr     = 0.0f;           // S_r(s), s = r
        for (int s = r - 1; s >= 0; --s) {
            sr            = sr + gv[s + 1];
            const float D = q4x_expf(sr);
            wq[s]         = D * P[s * CP + r];
            P[r * CP + s] = (bv[r] * D) * P[r * CP + s];
            if (r == Cc - 1) {
                dC[s] = D;
            }
        }
        for (int s = r + 1; s < C; ++s) {
            wq[s] = 0.0f;
        }
        const float eg = q4x_expf(sr + gv[0]);  // G_r = S_r(-1)
        eG[r]          = eg;
        bw[r]          = bv[r] * eg;
        if (r == Cc - 1) {
            dC[r] = 1.0f;
        }
    }
    q4_sync(it);

    // TI = (I + A)^-1, unit lower triangular: column col by thread col
    if (tid < Cc) {
        const int col       = tid;
        TI[col * CP + col]  = 1.0f;
        for (int r = col + 1; r < Cc; ++r) {
            float s_ = 0.0f;
            for (int s = col; s < r; ++s) {
                s_ = q4_fma(P[r * CP + s], TI[s * CP + col], s_);
            }
            TI[r * CP + col] = -s_;
        }
    }
    q4_sync(it);

    // Wk = TI diag(beta e^G) K, Uv = TI diag(beta) V
    for (int p = tid; p < Cc * S; p += NT) {
        const int r  = p / S;
        const int i  = p - r * S;
        float     ak = 0.0f, av = 0.0f;
        for (int s = 0; s <= r; ++s) {
            const float ts = TI[r * CP + s];
            ak             = q4_fma(ts * bw[s], xk[(size_t) s * cd + i], ak);
            av             = q4_fma(ts * bv[s], xv[(size_t) s * cd + i], av);
        }
        Wk[(size_t) r * S + i] = ak;
        Uv[(size_t) r * S + i] = av;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// gdn_wy, part 2: the state through the chunks

template <int NT, int R, int C>
Q4_DEV void q4k_gdn_wy_state(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_gdn_wy_state: 64 to Q4_NT_MAX threads, a multiple of 64");
    constexpr int S  = 16 * R;
    constexpr int SP = S + 1;
    constexpr int TB = 16;  // tokens per tile: lane l of every 16-group takes token l of the tile
    constexpr int RW = NT / 16;  // rows per work-group
    static_assert(RW == 16 && S % RW == 0 && C % TB == 0, "q4k_gdn_wy_state: 16 rows of one head per work-group");
    const int T = a.seq.step->T;
    if (T <= 0) {
        return;
    }
    float * Ms = q4_lds_take<float>(lds, (size_t) RW * SP);  // the rows at the chunk's start
    float * Wt = q4_lds_take<float>(lds, (size_t) TB * SP);
    float * Qt = q4_lds_take<float>(lds, (size_t) TB * SP);
    float * u  = q4_lds_take<float>(lds, (size_t) C * RW);
    float * yq = q4_lds_take<float>(lds, (size_t) C * RW);

    const int r0  = it.bx() * RW;
    const int g   = q4_group16(it);
    const int row = r0 + g;
    const int h   = r0 / S;
    const int j   = row - h * S;
    const int kh  = h % a.Hk;
    const int l   = q4_lane16(it);
    const int kd  = q4a_gdn_kd(a);
    const int vd  = q4a_gdn_vd(a);
    const int cd  = q4a_gdn_cd(a);

    float * M = q4a_gdn_ssm(a, a.seq.step->slot) + (size_t) row * S + (size_t) l * R;
    float   m[R];
    Q4_UNROLL
    for (int e = 0; e < R; ++e) {
        m[e] = M[e];
    }
    const float scale = 1.0f / q4_sqrtf((float) S);
    const int   nch   = (T + C - 1) / C;

    for (int c = 0; c < nch; ++c) {
        const int     t0  = c * C;
        const int     Cc  = q4_min(C, T - t0);
        const float * blk = a.wy + ((uint64_t) c * (uint64_t) a.Hv + (uint64_t) h) * q4a_gdn_wy_block(S);
        const float * Wk  = blk;
        const float * Uv  = blk + (size_t) C * S;
        const float * Wq  = blk + (size_t) 2 * C * S;
        const float * eG  = Wq + C * C;
        const float * dC  = eG + C;
        const float * xk  = a.x + (size_t) t0 * cd + kd + kh * S;
        const float * xq  = a.x + (size_t) t0 * cd + kh * S;

        Q4_UNROLL
        for (int e = 0; e < R; ++e) {
            Ms[g * SP + l * R + e] = m[e];
        }
        // u_r = Uv_r - Wk_r . M0_j and e^{G_r} (q_r . M0_j), TB tokens at a time
        for (int rt = 0; rt < Cc; rt += TB) {
            q4_sync(it);
            for (int e = it.tid(); e < TB * S; e += NT) {
                const int  r  = e / S;
                const int  i  = e - r * S;
                const bool in = rt + r < Cc;
                Wt[r * SP + i] = in ? Wk[(size_t) (rt + r) * S + i] : 0.0f;
                Qt[r * SP + i] = in ? xq[(size_t) (rt + r) * cd + i] : 0.0f;
            }
            q4_sync(it);
            const int r = rt + l;
            if (r < Cc) {
                const float * mr = Ms + g * SP;
                const float * wr = Wt + l * SP;
                const float * qr = Qt + l * SP;
                float         dw = 0.0f, dq = 0.0f;
                for (int i = 0; i < S; ++i) {
                    dw = q4_fma(wr[i], mr[i], dw);
                    dq = q4_fma(qr[i], mr[i], dq);
                }
                u[r * RW + g]  = Uv[(size_t) r * S + j] - dw;
                yq[r * RW + g] = eG[r] * dq;
            }
        }
        q4_sync(it);
        // o_r = scale (e^{G_r} (q_r . M0_j) + sum_{s <= r} Wq[r][s] u_s)
        for (int r = l; r < Cc; r += 16) {
            const float * w   = Wq + r * C;
            float         acc = 0.0f;
            for (int s = 0; s <= r; ++s) {
                acc = q4_fma(w[s], u[s * RW + g], acc);
            }
            a.o[(size_t) (t0 + r) * (size_t) vd + (size_t) (h * S + j)] = scale * (yq[r * RW + g] + acc);
        }
        // M_j = e^{G_last} M0_j + sum_s dC[s] u_s k_s
        const float egl = eG[Cc - 1];
        Q4_UNROLL
        for (int e = 0; e < R; ++e) {
            m[e] = m[e] * egl;
        }
        for (int s = 0; s < Cc; ++s) {
            const float   cs = dC[s] * u[s * RW + g];
            const float * ks = xk + (size_t) s * cd + l * R;
            Q4_UNROLL
            for (int e = 0; e < R; ++e) {
                m[e] = q4_fma(cs, ks[e], m[e]);
            }
        }
        q4_sync(it);  // u, yq and Ms are rewritten by the next chunk
    }
    Q4_UNROLL
    for (int e = 0; e < R; ++e) {
        M[e] = m[e];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// host checks (the launchers call them before anything is queued)

// The head sizes the scan and the WY form take (S = 16 R, the row in registers): S 16 to 256 for the scan, 16 to 128
// for the WY form.
inline bool q4k_gdn_scan_s_ok(int S) {
    return S == 16 || S == 32 || S == 64 || S == 128 || S == 256;
}

inline bool q4k_gdn_wy_s_ok(int S) {
    return S == 16 || S == 32 || S == 64 || S == 128;
}

// what = "conv", "prep", "scan", "wy" or "out"
inline void q4a_check_gdn(const q4a_gdn & a, const char * what) {
    const std::string w = what;
    std::string       why;
    const bool        grid_t = w == "prep" || w == "out";
    if (a.seq.step == nullptr || a.seq.T_cap < 1) {
        why = "no step record or T_cap < 1";
    } else if (grid_t && a.seq.T_cap > 65535) {
        why = "T_cap above 65535 (the grid's y)";
    } else if (a.Hk < 1 || a.Hv < 1 || a.S < 16 || a.S % 16 != 0) {
        why = "Hk, Hv >= 1 and S a multiple of 16 are required";
    } else if ((w == "scan" && !q4k_gdn_scan_s_ok(a.S)) || (w == "wy" && !q4k_gdn_wy_s_ok(a.S))) {
        why = "head size S not supported by this kernel (scan: 16, 32, 64, 128, 256; wy: 16 to 128)";
    } else if (w == "conv" && (a.dc < 1 || a.dc > Q4K_GDN_DC_MAX || !a.qkv || !a.conv_w || !a.x ||
                               a.ld_qkv < q4a_gdn_cd(a) || (a.dc > 1 && !a.st.base))) {
        why = "conv: dc 1 to 8, qkv (ld_qkv >= cd), conv_w, x and the state are required";
    } else if (w == "prep" && (!a.x || !a.b || !a.al || !a.dt || !a.a || !a.beta || !a.g || a.ld_b < a.Hv ||
                               a.ld_al < a.Hv)) {
        why = "prep: x, b, al (ld >= Hv), dt, a, beta and g are required";
    } else if ((w == "scan" || w == "wy") && (!a.x || !a.beta || !a.g || !a.o || !a.st.base)) {
        why = "x, beta, g, o and the state are required";
    } else if (w == "wy" && (!a.wy || a.wy_floats < q4a_gdn_wy_floats(a.Hv, a.S, a.seq.T_cap))) {
        why = "wy: the scratch is missing or smaller than q4a_gdn_wy_floats(Hv, S, T_cap)";
    } else if (w == "out" && (!a.o || !a.z || !a.y || !a.norm_w || a.ld_z < q4a_gdn_vd(a) || a.ld_y < q4a_gdn_vd(a))) {
        why = "out: o, z (ld_z >= vd), y (ld_y >= vd) and norm_w are required";
    }
    if (why.empty() && w == "wy" && a.Hv > 65535) {
        why = "wy: Hv above 65535 (the grid's y)";
    }
    if (!why.empty()) {
        throw q4::error("gdn_" + w + ": " + why + " (Hk " + std::to_string(a.Hk) + ", Hv " + std::to_string(a.Hv) +
                        ", S " + std::to_string(a.S) + ", dc " + std::to_string(a.dc) + ")");
    }
}


// ---------------------------------------------------------------------------------------------------------------
// Ampere (sm_80+) Tensor-Core Chunked WY GDN Prefill (C = 64, FP22 hi + FP16-acc lo, repeatable off)

#define Q4_GDN_TC_KSTR 72
#define Q4_GDN_TC_MSTR 136

Q4_HD size_t q4k_gdn_wy_mat_tc_lds() {
    // Stage 1/4: 4 * 64 * 72 halfs (36864 B) + scA/scB (512 B) + smCol[8][64] (2048 B) = 39424 B (+ pad)
    // Stage 2/3: 2 * 64 * 65 floats (33280 B) + 3 * 64 floats (768 B) = 34048 B
    return (size_t) (4u * 64u * Q4_GDN_TC_KSTR * sizeof(uint16_t) + (2u * 64u + 512u) * sizeof(float) + 256u);
}

template <int TILE_S = 32>
Q4_HD size_t q4k_gdn_wy_state_tc_1p_lds() {
    static_assert(TILE_S == 16 || TILE_S == 32, "q4k_gdn_wy_state_tc_1p_lds: TILE_S must be 16 or 32");
    constexpr size_t u_str = (size_t) (TILE_S + 1);
    // 1-pass scaled FP16 WMMA/HMMA: 27.6 KiB (TILE_S=32) or 19.0 KiB (TILE_S=16)
    const size_t perm = (size_t) (64u * u_str + 5u * 64u) * sizeof(float) + 64u;
    const size_t scr  = (size_t) ((size_t) TILE_S * Q4_GDN_TC_MSTR + 64u * Q4_GDN_TC_KSTR) * sizeof(uint16_t) + 64u;
    const size_t st3  = (size_t) ((size_t) TILE_S * Q4_GDN_TC_KSTR + 64u * Q4_GDN_TC_KSTR) * sizeof(uint16_t) +
                        (size_t) (8u * 64u) * sizeof(float) + 64u;
    return perm + (scr > st3 ? scr : st3) + 128u;
}

template <int TILE_S = 32>
Q4_HD size_t q4k_gdn_wy_state_tc_lds() {
    static_assert(TILE_S == 16 || TILE_S == 32, "q4k_gdn_wy_state_tc_lds: TILE_S must be 16 or 32");
#if defined(Q4_GPU_HIP)
    return q4k_gdn_wy_state_tc_1p_lds<TILE_S>();
#else
    constexpr size_t u_str = (size_t) (TILE_S + 1);
    // Perm: smU[64][TILE_S+1] + eG,dC,scA,scB[2*64]
    // Step 1a/1b: smM[TILE_S][136]x2 + smX[64][72]x2 -> 44.6 KiB (TILE_S=32) or 32.25 KiB (TILE_S=16, 3 CTAs/SM)
    // Step 2: smWq[64][72]x2 + smU16[64][TILE_S+8]x2
    // Step 3: smUt[TILE_S][72]x2 + smK[64][72]x2 + smCol[NSEG][64]
    const size_t perm = (size_t) (64u * u_str + 5u * 64u) * sizeof(float) + 64u;
    const size_t scr  = (size_t) ((size_t) TILE_S * Q4_GDN_TC_MSTR * 2u + 64u * Q4_GDN_TC_KSTR * 2u) * sizeof(uint16_t) + 64u;
    return perm + scr + 128u;
#endif
}

#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700) || defined(Q4_MMA_AMD_WMMA)

Q4_DEV int q4k_gdn_expo(float amax) {
    const uint32_t u  = q4_as_u32(amax);
    const int      be = (int) ((u >> 23) & 0xffu);
    if (be == 0 || be == 255) {
        return 0;
    }
    int e = (be - 127) - 3;  // scaled max in [8, 16), |lo| <= 8 -> FP16 mma sum guaranteed < 16384
    if (e < -100) {
        e = -100;
    }
    if (e > 100) {
        e = 100;
    }
    return e;
}

Q4_DEV float q4k_gdn_pow2(int e) {
    return q4_as_f32((uint32_t) (e + 127) << 23);
}

#endif

#if defined(Q4_MMA_AMD_WMMA)

// Quantize a 16-element slice held by thread (seg in 0..3 of a 4-thread row group) into scaled FP16 pairs.
Q4_DEV void q4k_gdn_amd_quant_row4_16(const q4_item & it, const float * vals, int seg, uint16_t * dst,
                                      float * dst_sc) {
    float amax = 0.0f;
    Q4_UNROLL
    for (int j = 0; j < 16; ++j) {
        amax = q4_max(amax, q4_fabsf(vals[j]));
    }
    amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
    amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
    const int   e     = q4k_gdn_expo(amax);
    const float scale = q4k_gdn_pow2(-e);
    if (seg == 0 && dst_sc != nullptr) {
        *dst_sc = q4k_gdn_pow2(e);
    }
    uint32_t * oh = reinterpret_cast<uint32_t *>(dst);
    Q4_UNROLL
    for (int j = 0; j < 8; ++j) {
        oh[j] = q4p_pack_h2_amd(vals[2 * j] * scale, vals[2 * j + 1] * scale);
    }
}

// Stage B^T[n_cols][64] from row-major global B[n_rows][n_cols] quantized per column into smB[64][KSTR].
template <int NT>
Q4_DEV void q4k_gdn_amd_stage_bt(const q4_item & it, const float * src, int64_t ld_row, int n_rows, int n_cols,
                                 uint16_t * smB, float * scB, float * smCol) {
    static_assert(NT == 128 || NT == 256, "q4k_gdn_amd_stage_bt: NT must be 128 or 256");
    constexpr int NSEG = NT / 32;     // 4 or 8 row segments
    constexpr int RPT  = 64 / NSEG;   // 16 or 8 rows per thread
    const int     tid  = it.tid();
    const int     cp   = tid & 31;    // 32 column-pairs -> 64 columns
    const int     c0   = cp * 2;
    const int     seg  = tid >> 5;    // 0..NSEG-1
    const int     s0   = seg * RPT;
    float         v0[RPT], v1[RPT];
    float         am0 = 0.0f, am1 = 0.0f;
    if (c0 + 1 < n_cols) {
        Q4_UNROLL
        for (int m = 0; m < RPT; ++m) {
            const int s = s0 + m;
            if (s < n_rows) {
                const float x0 = src[(int64_t) s * ld_row + c0];
                const float x1 = src[(int64_t) s * ld_row + c0 + 1];
                v0[m]          = x0;
                v1[m]          = x1;
                am0            = q4_max(am0, q4_fabsf(x0));
                am1            = q4_max(am1, q4_fabsf(x1));
            } else {
                v0[m] = 0.0f;
                v1[m] = 0.0f;
            }
        }
    } else if (c0 < n_cols) {
        Q4_UNROLL
        for (int m = 0; m < RPT; ++m) {
            const int   s = s0 + m;
            const float x = s < n_rows ? src[(int64_t) s * ld_row + c0] : 0.0f;
            v0[m]         = x;
            v1[m]         = 0.0f;
            am0           = q4_max(am0, q4_fabsf(x));
        }
    } else {
        Q4_UNROLL
        for (int m = 0; m < RPT; ++m) {
            v0[m] = 0.0f;
            v1[m] = 0.0f;
        }
    }
    smCol[seg * 64 + c0]     = am0;
    smCol[seg * 64 + c0 + 1] = am1;
    q4_sync(it);
    if (tid < 64) {
        float cm = 0.0f;
        Q4_UNROLL
        for (int r = 0; r < NSEG; ++r) {
            cm = q4_max(cm, smCol[r * 64 + tid]);
        }
        const int e = q4k_gdn_expo(cm);
        scB[tid]    = q4k_gdn_pow2(e);
        smCol[tid]  = q4k_gdn_pow2(-e);
    }
    q4_sync(it);
    const float sc_inv0 = smCol[c0];
    const float sc_inv1 = smCol[c0 + 1];
    uint32_t *  h0_dst  = reinterpret_cast<uint32_t *>(smB + (size_t) c0 * Q4_GDN_TC_KSTR + s0);
    uint32_t *  h1_dst  = reinterpret_cast<uint32_t *>(smB + (size_t) (c0 + 1) * Q4_GDN_TC_KSTR + s0);
    Q4_UNROLL
    for (int m = 0; m < RPT / 2; ++m) {
        h0_dst[m] = q4p_pack_h2_amd(v0[2 * m] * sc_inv0, v0[2 * m + 1] * sc_inv0);
        h1_dst[m] = q4p_pack_h2_amd(v1[2 * m] * sc_inv1, v1[2 * m + 1] * sc_inv1);
    }
}

#endif  // Q4_MMA_AMD_WMMA

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750

Q4_DEV uint32_t q4k_gdn_smem_u32(const void * p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

Q4_DEV void q4k_gdn_ldmatrix_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * ptr) {
    const uint32_t addr = q4k_gdn_smem_u32(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

Q4_DEV void q4k_gdn_ldmatrix_x4_trans(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * ptr) {
    const uint32_t addr = q4k_gdn_smem_u32(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

Q4_DEV void q4k_gdn_mma_f32(float & d0, float & d1, float & d2, float & d3,
                              uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                              uint32_t b0, uint32_t b1,
                              float c0, float c1, float c2, float c3) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    float t0, t1, t2, t3;
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
                 : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
                 : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a2), "r"(a3), "r"(b1), "f"(t0), "f"(t1), "f"(t2), "f"(t3));
#endif
}

Q4_DEV void q4k_gdn_mma_f16(uint32_t & d0, uint32_t & d1,
                              uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                              uint32_t b0, uint32_t b1,
                              uint32_t c0, uint32_t c1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
#else
    uint32_t t0, t1;
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
                 "{%0, %1}, {%2, %3}, {%4}, {%5, %6};\n"
                 : "=r"(t0), "=r"(t1)
                 : "r"(a0), "r"(a1), "r"(b0), "r"(c0), "r"(c1));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
                 "{%0, %1}, {%2, %3}, {%4}, {%5, %6};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a2), "r"(a3), "r"(b1), "r"(t0), "r"(t1));
#endif
}

Q4_DEV float q4k_gdn_h2_lo(uint32_t h2) {
    return __low2float(reinterpret_cast<const __half2 &>(h2));
}

Q4_DEV float q4k_gdn_h2_hi(uint32_t h2) {
    return __high2float(reinterpret_cast<const __half2 &>(h2));
}

// Quantizes a 16-element slice held by thread (seg in 0..3 of a 4-thread row group) into __half2 hi/lo
Q4_DEV void q4k_gdn_quant_row4_16(const q4_item & it, const float * vals, int seg, uint16_t * dst_hi,
                                  uint16_t * dst_lo, float * dst_sc) {
    float amax = 0.0f;
    Q4_UNROLL
    for (int j = 0; j < 16; ++j) {
        amax = fmaxf(amax, fabsf(vals[j]));
    }
    amax = fmaxf(amax, q4_shfl_xor(it, amax, 1));
    amax = fmaxf(amax, q4_shfl_xor(it, amax, 2));
    const int   e     = q4k_gdn_expo(amax);
    const float scale = q4k_gdn_pow2(-e);
    if (seg == 0 && dst_sc != nullptr) {
        *dst_sc = q4k_gdn_pow2(e);
    }
    __half2 * oh = reinterpret_cast<__half2 *>(dst_hi);
    __half2 * ol = reinterpret_cast<__half2 *>(dst_lo);
    Q4_UNROLL
    for (int j = 0; j < 8; ++j) {
        const float  v0 = vals[2 * j] * scale;
        const float  v1 = vals[2 * j + 1] * scale;
        const __half h0 = __float2half_rn(v0);
        const __half h1 = __float2half_rn(v1);
        oh[j]           = __halves2half2(h0, h1);
        ol[j]           = __floats2half2_rn((v0 - __half2float(h0)) * 2048.0f, (v1 - __half2float(h1)) * 2048.0f);
    }
}

// Stages B[n_rows][n_cols] (row-major global) into smB_hi/lo[64][Q4_GDN_TC_KSTR] quantized per COLUMN
// Vectorized with float2 global loads and __half2 bank-conflict-free SMEM writes (32 col pairs x NSEG row segments)
template <int NT>
Q4_DEV void q4k_gdn_stage_b_col(const q4_item & it, const float * src, int64_t ld_row, int n_rows, int n_cols,
                                uint16_t * smB_hi, uint16_t * smB_lo, float * scB, float * smCol) {
    static_assert(NT == 128 || NT == 256, "q4k_gdn_stage_b_col: NT must be 128 or 256");
    constexpr int NSEG = NT / 32;    // 4 or 8 row segments
    constexpr int RPT  = 64 / NSEG;  // 16 or 8 rows per thread
    const int     tid  = it.tid();
    const int     cp   = tid & 31;   // 32 column-pairs -> 64 columns
    const int     c0   = cp * 2;
    const int     seg  = tid >> 5;   // 0..NSEG-1
    const int     s0   = seg * RPT;
    float         v0[RPT], v1[RPT];
    float         am0 = 0.0f, am1 = 0.0f;
    if (c0 + 1 < n_cols) {
        Q4_UNROLL
        for (int m = 0; m < RPT; ++m) {
            const int s = s0 + m;
            if (s < n_rows) {
                const float2 f2 = *reinterpret_cast<const float2 *>(src + (int64_t) s * ld_row + c0);
                v0[m]           = f2.x;
                v1[m]           = f2.y;
                am0             = fmaxf(am0, fabsf(f2.x));
                am1             = fmaxf(am1, fabsf(f2.y));
            } else {
                v0[m] = 0.0f;
                v1[m] = 0.0f;
            }
        }
    } else if (c0 < n_cols) {
        Q4_UNROLL
        for (int m = 0; m < RPT; ++m) {
            const int   s = s0 + m;
            const float x = s < n_rows ? src[(int64_t) s * ld_row + c0] : 0.0f;
            v0[m]         = x;
            v1[m]         = 0.0f;
            am0           = fmaxf(am0, fabsf(x));
        }
    } else {
        Q4_UNROLL
        for (int m = 0; m < RPT; ++m) {
            v0[m] = 0.0f;
            v1[m] = 0.0f;
        }
    }
    smCol[seg * 64 + c0]     = am0;
    smCol[seg * 64 + c0 + 1] = am1;
    q4_sync(it);
    if (tid < 64) {
        float cm = 0.0f;
        Q4_UNROLL
        for (int r = 0; r < NSEG; ++r) {
            cm = fmaxf(cm, smCol[r * 64 + tid]);
        }
        const int e = q4k_gdn_expo(cm);
        scB[tid]    = q4k_gdn_pow2(e);
        smCol[tid]  = q4k_gdn_pow2(-e);
    }
    q4_sync(it);
    const float sc_inv0 = smCol[c0];
    const float sc_inv1 = smCol[c0 + 1];
    Q4_UNROLL
    for (int m = 0; m < RPT; ++m) {
        const int    s   = s0 + m;
        const float  x0  = v0[m] * sc_inv0;
        const float  x1  = v1[m] * sc_inv1;
        const __half h0  = __float2half_rn(x0);
        const __half h1  = __float2half_rn(x1);
        const __half l0  = __float2half_rn((x0 - __half2float(h0)) * 2048.0f);
        const __half l1  = __float2half_rn((x1 - __half2float(h1)) * 2048.0f);
        reinterpret_cast<__half2 *>(smB_hi + (size_t) s * Q4_GDN_TC_KSTR)[cp] = __halves2half2(h0, h1);
        reinterpret_cast<__half2 *>(smB_lo + (size_t) s * Q4_GDN_TC_KSTR)[cp] = __halves2half2(l0, l1);
    }
}

#endif  // __CUDA_ARCH__ >= 750

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750

Q4_DEV uint32_t q4k_gdn_v70_pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
}

Q4_DEV void q4k_gdn_v70_hmma884(float d[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// One 16x16x16 FP16->FP32 MMA tile on Volta (sm_70): d[16x16] += A[y0..y0+15][ks_a..ks_a+15] * B[x0..x0+15][ks_b..ks_b+15]^T
Q4_DEV void q4k_gdn_v70_mma16(float d[8], const uint16_t * smA, int lda, int y0, int ks_a,
                              const uint16_t * smB, int ldb, int x0, int ks_b, int lane) {
    const int   a_row = y0 + (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int   b_row = x0 + (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 8) ? 8 : 0);
    const uint4 a01   = *reinterpret_cast<const uint4 *>(smA + (size_t) a_row * lda + ks_a);
    const uint4 b01   = *reinterpret_cast<const uint4 *>(smB + (size_t) b_row * ldb + ks_b);
    const uint4 a23   = *reinterpret_cast<const uint4 *>(smA + (size_t) a_row * lda + ks_a + 8);
    const uint4 b23   = *reinterpret_cast<const uint4 *>(smB + (size_t) b_row * ldb + ks_b + 8);
    q4k_gdn_v70_hmma884(d, a01.x, a01.y, b01.x, b01.y);
    q4k_gdn_v70_hmma884(d, a01.z, a01.w, b01.z, b01.w);
    q4k_gdn_v70_hmma884(d, a23.x, a23.y, b23.x, b23.y);
    q4k_gdn_v70_hmma884(d, a23.z, a23.w, b23.z, b23.w);
}

Q4_DEV void q4k_gdn_v70_quant_row4_16(const q4_item & it, const float * vals, int seg, uint16_t * dst,
                                      float * dst_sc) {
    float amax = 0.0f;
    Q4_UNROLL
    for (int j = 0; j < 16; ++j) {
        amax = fmaxf(amax, fabsf(vals[j]));
    }
    amax = fmaxf(amax, q4_shfl_xor(it, amax, 1));
    amax = fmaxf(amax, q4_shfl_xor(it, amax, 2));
    const int   e     = q4k_gdn_expo(amax);
    const float scale = q4k_gdn_pow2(-e);
    if (seg == 0 && dst_sc != nullptr) {
        *dst_sc = q4k_gdn_pow2(e);
    }
    uint32_t * oh = reinterpret_cast<uint32_t *>(dst);
    Q4_UNROLL
    for (int j = 0; j < 8; ++j) {
        oh[j] = q4k_gdn_v70_pack_h2(vals[2 * j] * scale, vals[2 * j + 1] * scale);
    }
}

template <int NT>
Q4_DEV void q4k_gdn_v70_stage_bt(const q4_item & it, const float * src, int64_t ld_row, int n_rows, int n_cols,
                                 uint16_t * smB, float * scB, float * smCol) {
    static_assert(NT == 128 || NT == 256, "q4k_gdn_v70_stage_bt: NT must be 128 or 256");
    constexpr int NSEG = NT / 32;
    constexpr int RPT  = 64 / NSEG;
    const int     tid  = it.tid();
    const int     cp   = tid & 31;
    const int     c0   = cp * 2;
    const int     seg  = tid >> 5;
    const int     s0   = seg * RPT;
    float         v0[RPT], v1[RPT];
    float         am0 = 0.0f, am1 = 0.0f;
    if (c0 + 1 < n_cols) {
        Q4_UNROLL
        for (int m = 0; m < RPT; ++m) {
            const int s = s0 + m;
            if (s < n_rows) {
                const float2 f2 = *reinterpret_cast<const float2 *>(src + (int64_t) s * ld_row + c0);
                v0[m]           = f2.x;
                v1[m]           = f2.y;
                am0             = fmaxf(am0, fabsf(f2.x));
                am1             = fmaxf(am1, fabsf(f2.y));
            } else {
                v0[m] = 0.0f;
                v1[m] = 0.0f;
            }
        }
    } else if (c0 < n_cols) {
        Q4_UNROLL
        for (int m = 0; m < RPT; ++m) {
            const int   s = s0 + m;
            const float x = s < n_rows ? src[(int64_t) s * ld_row + c0] : 0.0f;
            v0[m]         = x;
            v1[m]         = 0.0f;
            am0           = fmaxf(am0, fabsf(x));
        }
    } else {
        Q4_UNROLL
        for (int m = 0; m < RPT; ++m) {
            v0[m] = 0.0f;
            v1[m] = 0.0f;
        }
    }
    smCol[seg * 64 + c0]     = am0;
    smCol[seg * 64 + c0 + 1] = am1;
    q4_sync(it);
    if (tid < 64) {
        float cm = 0.0f;
        Q4_UNROLL
        for (int r = 0; r < NSEG; ++r) {
            cm = fmaxf(cm, smCol[r * 64 + tid]);
        }
        const int e = q4k_gdn_expo(cm);
        scB[tid]    = q4k_gdn_pow2(e);
        smCol[tid]  = q4k_gdn_pow2(-e);
    }
    q4_sync(it);
    const float sc_inv0 = smCol[c0];
    const float sc_inv1 = smCol[c0 + 1];
    uint32_t *  h0_dst  = reinterpret_cast<uint32_t *>(smB + (size_t) c0 * Q4_GDN_TC_KSTR + s0);
    uint32_t *  h1_dst  = reinterpret_cast<uint32_t *>(smB + (size_t) (c0 + 1) * Q4_GDN_TC_KSTR + s0);
    Q4_UNROLL
    for (int m = 0; m < RPT / 2; ++m) {
        h0_dst[m] = q4k_gdn_v70_pack_h2(v0[2 * m] * sc_inv0, v0[2 * m + 1] * sc_inv0);
        h1_dst[m] = q4k_gdn_v70_pack_h2(v1[2 * m] * sc_inv1, v1[2 * m + 1] * sc_inv1);
    }
}

#endif  // __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750

template <int NT, int C>
Q4_DEV void q4k_gdn_wy_mat_tc(const q4_item & it, unsigned char * lds, const q4a_gdn a, int chunk0) {
    static_assert(NT == 256 && C == 64, "q4k_gdn_wy_mat_tc: NT = 256, C = 64");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int T     = a.seq.step->T;
    const int c_loc = it.bx();
    const int c     = chunk0 + c_loc;
    const int h     = it.by();
    const int t0    = c * C;
    if (t0 >= T) {
        return;
    }
    const int Cc   = q4_min(C, T - t0);
    const int S    = a.S;
    const int Hv   = a.Hv;
    const int kh   = h % a.Hk;
    const int kd   = q4a_gdn_kd(a);
    const int cd   = q4a_gdn_cd(a);
    const int tid  = it.tid();
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float * xk = a.x + (size_t) t0 * cd + kd + kh * S;
    const float * xq = a.x + (size_t) t0 * cd + kh * S;
    const float * xv = a.x + (size_t) t0 * cd + 2 * kd + h * S;

    unsigned char * lp     = lds;
    uint16_t *      smA_hi = q4_lds_take<uint16_t>(lp, (size_t) C * Q4_GDN_TC_KSTR);
    uint16_t *      smA_lo = q4_lds_take<uint16_t>(lp, (size_t) C * Q4_GDN_TC_KSTR);
    uint16_t *      smB_hi = q4_lds_take<uint16_t>(lp, (size_t) C * Q4_GDN_TC_KSTR);
    uint16_t *      smB_lo = q4_lds_take<uint16_t>(lp, (size_t) C * Q4_GDN_TC_KSTR);
    float *         scA    = q4_lds_take<float>(lp, C);
    float *         scB    = q4_lds_take<float>(lp, C);
    float *         smCol  = q4_lds_take<float>(lp, 8 * C);

    // Stage 1: acc_kk = K * K^T [64][64], acc_qk = Q * K^T [64][64]
    // Sequential MMA inside each i0 slab reuses d_hi/d_lo to keep register count <= 96
    const int w_m = warp >> 1;
    const int w_n = warp & 1;
    const int y0  = w_m * 16;
    const int x0  = w_n * 32;

    float acc_kk[4][4], acc_qk[4][4];
    Q4_UNROLL
    for (int nt = 0; nt < 4; ++nt) {
        Q4_UNROLL
        for (int i = 0; i < 4; ++i) {
            acc_kk[nt][i] = 0.0f;
            acc_qk[nt][i] = 0.0f;
        }
    }

    for (int i0 = 0; i0 < S; i0 += 64) {
        const int     ks_lim = q4_min(64, S - i0);
        const int     r      = tid >> 2;
        const int     seg    = tid & 3;
        const int     col0   = seg * 16;
        const float * rkp    = xk + (size_t) r * cd + i0 + col0;
        const float * rqp    = xq + (size_t) r * cd + i0 + col0;
        {
            float kv[16];
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                kv[j] = (r < Cc && col0 + j < ks_lim) ? rkp[j] : 0.0f;
            }
            q4k_gdn_quant_row4_16(it, kv, seg, smA_hi + (size_t) r * Q4_GDN_TC_KSTR + col0,
                                  smA_lo + (size_t) r * Q4_GDN_TC_KSTR + col0, &scA[r]);
        }
        {
            float qv[16];
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                qv[j] = (r < Cc && col0 + j < ks_lim) ? rqp[j] : 0.0f;
            }
            q4k_gdn_quant_row4_16(it, qv, seg, smB_hi + (size_t) r * Q4_GDN_TC_KSTR + col0,
                                  smB_lo + (size_t) r * Q4_GDN_TC_KSTR + col0, &scB[r]);
        }
        q4_sync(it);

        const int row_a  = y0 + (lane & 15);
        const int col_a  = (lane >> 4) * 8;
        const int row_b0 = x0 + ((lane >> 4) * 8) + (lane & 7);
        const int row_b1 = x0 + 16 + ((lane >> 4) * 8) + (lane & 7);
        const int col_b  = ((lane >> 3) & 1) * 8;
        const int r0     = y0 + (lane >> 2);
        const int r1     = r0 + 8;

        // Pass 1a: K * K^T
        {
            float    d_hi[4][4];
            uint32_t d_lo[4][2];
            Q4_UNROLL
            for (int nt = 0; nt < 4; ++nt) {
                d_hi[nt][0] = 0.0f;
                d_hi[nt][1] = 0.0f;
                d_hi[nt][2] = 0.0f;
                d_hi[nt][3] = 0.0f;
                d_lo[nt][0] = 0u;
                d_lo[nt][1] = 0u;
            }
            for (int ks = 0; ks < ks_lim; ks += 16) {
                uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
                uint32_t bh0, bh1, bh2, bh3, bh4, bh5, bh6, bh7;
                uint32_t bl0, bl1, bl2, bl3, bl4, bl5, bl6, bl7;
                q4k_gdn_ldmatrix_x4(ah0, ah1, ah2, ah3, smA_hi + (size_t) row_a * Q4_GDN_TC_KSTR + ks + col_a);
                q4k_gdn_ldmatrix_x4(bh0, bh1, bh2, bh3, smA_hi + (size_t) row_b0 * Q4_GDN_TC_KSTR + ks + col_b);
                q4k_gdn_ldmatrix_x4(bh4, bh5, bh6, bh7, smA_hi + (size_t) row_b1 * Q4_GDN_TC_KSTR + ks + col_b);
                q4k_gdn_mma_f32(d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3], ah0, ah1, ah2, ah3, bh0, bh1, d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3]);
                q4k_gdn_mma_f32(d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3], ah0, ah1, ah2, ah3, bh2, bh3, d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3]);
                q4k_gdn_mma_f32(d_hi[2][0], d_hi[2][1], d_hi[2][2], d_hi[2][3], ah0, ah1, ah2, ah3, bh4, bh5, d_hi[2][0], d_hi[2][1], d_hi[2][2], d_hi[2][3]);
                q4k_gdn_mma_f32(d_hi[3][0], d_hi[3][1], d_hi[3][2], d_hi[3][3], ah0, ah1, ah2, ah3, bh6, bh7, d_hi[3][0], d_hi[3][1], d_hi[3][2], d_hi[3][3]);

                q4k_gdn_ldmatrix_x4(al0, al1, al2, al3, smA_lo + (size_t) row_a * Q4_GDN_TC_KSTR + ks + col_a);
                q4k_gdn_ldmatrix_x4(bl0, bl1, bl2, bl3, smA_lo + (size_t) row_b0 * Q4_GDN_TC_KSTR + ks + col_b);
                q4k_gdn_ldmatrix_x4(bl4, bl5, bl6, bl7, smA_lo + (size_t) row_b1 * Q4_GDN_TC_KSTR + ks + col_b);
                q4k_gdn_mma_f16(d_lo[0][0], d_lo[0][1], ah0, ah1, ah2, ah3, bl0, bl1, d_lo[0][0], d_lo[0][1]);
                q4k_gdn_mma_f16(d_lo[1][0], d_lo[1][1], ah0, ah1, ah2, ah3, bl2, bl3, d_lo[1][0], d_lo[1][1]);
                q4k_gdn_mma_f16(d_lo[2][0], d_lo[2][1], ah0, ah1, ah2, ah3, bl4, bl5, d_lo[2][0], d_lo[2][1]);
                q4k_gdn_mma_f16(d_lo[3][0], d_lo[3][1], ah0, ah1, ah2, ah3, bl6, bl7, d_lo[3][0], d_lo[3][1]);
                q4k_gdn_mma_f16(d_lo[0][0], d_lo[0][1], al0, al1, al2, al3, bh0, bh1, d_lo[0][0], d_lo[0][1]);
                q4k_gdn_mma_f16(d_lo[1][0], d_lo[1][1], al0, al1, al2, al3, bh2, bh3, d_lo[1][0], d_lo[1][1]);
                q4k_gdn_mma_f16(d_lo[2][0], d_lo[2][1], al0, al1, al2, al3, bh4, bh5, d_lo[2][0], d_lo[2][1]);
                q4k_gdn_mma_f16(d_lo[3][0], d_lo[3][1], al0, al1, al2, al3, bh6, bh7, d_lo[3][0], d_lo[3][1]);
            }
            const float sak0 = scA[r0], sak1 = scA[r1];
            Q4_UNROLL
            for (int nt = 0; nt < 4; ++nt) {
                const int   c0   = x0 + nt * 8 + (lane & 3) * 2;
                const float sck0 = scA[c0], sck1 = scA[c0 + 1];
                acc_kk[nt][0] = acc_kk[nt][0] + (d_hi[nt][0] + q4k_gdn_h2_lo(d_lo[nt][0]) * (1.0f / 2048.0f)) * sak0 * sck0;
                acc_kk[nt][1] = acc_kk[nt][1] + (d_hi[nt][1] + q4k_gdn_h2_hi(d_lo[nt][0]) * (1.0f / 2048.0f)) * sak0 * sck1;
                acc_kk[nt][2] = acc_kk[nt][2] + (d_hi[nt][2] + q4k_gdn_h2_lo(d_lo[nt][1]) * (1.0f / 2048.0f)) * sak1 * sck0;
                acc_kk[nt][3] = acc_kk[nt][3] + (d_hi[nt][3] + q4k_gdn_h2_hi(d_lo[nt][1]) * (1.0f / 2048.0f)) * sak1 * sck1;
            }
        }

        // Pass 1b: Q * K^T
        {
            float    d_hi[4][4];
            uint32_t d_lo[4][2];
            Q4_UNROLL
            for (int nt = 0; nt < 4; ++nt) {
                d_hi[nt][0] = 0.0f;
                d_hi[nt][1] = 0.0f;
                d_hi[nt][2] = 0.0f;
                d_hi[nt][3] = 0.0f;
                d_lo[nt][0] = 0u;
                d_lo[nt][1] = 0u;
            }
            for (int ks = 0; ks < ks_lim; ks += 16) {
                uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
                uint32_t bh0, bh1, bh2, bh3, bh4, bh5, bh6, bh7;
                uint32_t bl0, bl1, bl2, bl3, bl4, bl5, bl6, bl7;
                q4k_gdn_ldmatrix_x4(ah0, ah1, ah2, ah3, smB_hi + (size_t) row_a * Q4_GDN_TC_KSTR + ks + col_a);
                q4k_gdn_ldmatrix_x4(bh0, bh1, bh2, bh3, smA_hi + (size_t) row_b0 * Q4_GDN_TC_KSTR + ks + col_b);
                q4k_gdn_ldmatrix_x4(bh4, bh5, bh6, bh7, smA_hi + (size_t) row_b1 * Q4_GDN_TC_KSTR + ks + col_b);
                q4k_gdn_mma_f32(d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3], ah0, ah1, ah2, ah3, bh0, bh1, d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3]);
                q4k_gdn_mma_f32(d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3], ah0, ah1, ah2, ah3, bh2, bh3, d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3]);
                q4k_gdn_mma_f32(d_hi[2][0], d_hi[2][1], d_hi[2][2], d_hi[2][3], ah0, ah1, ah2, ah3, bh4, bh5, d_hi[2][0], d_hi[2][1], d_hi[2][2], d_hi[2][3]);
                q4k_gdn_mma_f32(d_hi[3][0], d_hi[3][1], d_hi[3][2], d_hi[3][3], ah0, ah1, ah2, ah3, bh6, bh7, d_hi[3][0], d_hi[3][1], d_hi[3][2], d_hi[3][3]);

                q4k_gdn_ldmatrix_x4(al0, al1, al2, al3, smB_lo + (size_t) row_a * Q4_GDN_TC_KSTR + ks + col_a);
                q4k_gdn_ldmatrix_x4(bl0, bl1, bl2, bl3, smA_lo + (size_t) row_b0 * Q4_GDN_TC_KSTR + ks + col_b);
                q4k_gdn_ldmatrix_x4(bl4, bl5, bl6, bl7, smA_lo + (size_t) row_b1 * Q4_GDN_TC_KSTR + ks + col_b);
                q4k_gdn_mma_f16(d_lo[0][0], d_lo[0][1], ah0, ah1, ah2, ah3, bl0, bl1, d_lo[0][0], d_lo[0][1]);
                q4k_gdn_mma_f16(d_lo[1][0], d_lo[1][1], ah0, ah1, ah2, ah3, bl2, bl3, d_lo[1][0], d_lo[1][1]);
                q4k_gdn_mma_f16(d_lo[2][0], d_lo[2][1], ah0, ah1, ah2, ah3, bl4, bl5, d_lo[2][0], d_lo[2][1]);
                q4k_gdn_mma_f16(d_lo[3][0], d_lo[3][1], ah0, ah1, ah2, ah3, bl6, bl7, d_lo[3][0], d_lo[3][1]);
                q4k_gdn_mma_f16(d_lo[0][0], d_lo[0][1], al0, al1, al2, al3, bh0, bh1, d_lo[0][0], d_lo[0][1]);
                q4k_gdn_mma_f16(d_lo[1][0], d_lo[1][1], al0, al1, al2, al3, bh2, bh3, d_lo[1][0], d_lo[1][1]);
                q4k_gdn_mma_f16(d_lo[2][0], d_lo[2][1], al0, al1, al2, al3, bh4, bh5, d_lo[2][0], d_lo[2][1]);
                q4k_gdn_mma_f16(d_lo[3][0], d_lo[3][1], al0, al1, al2, al3, bh6, bh7, d_lo[3][0], d_lo[3][1]);
            }
            const float saq0 = scB[r0], saq1 = scB[r1];
            Q4_UNROLL
            for (int nt = 0; nt < 4; ++nt) {
                const int   c0   = x0 + nt * 8 + (lane & 3) * 2;
                const float sck0 = scA[c0], sck1 = scA[c0 + 1];
                acc_qk[nt][0] = acc_qk[nt][0] + (d_hi[nt][0] + q4k_gdn_h2_lo(d_lo[nt][0]) * (1.0f / 2048.0f)) * saq0 * sck0;
                acc_qk[nt][1] = acc_qk[nt][1] + (d_hi[nt][1] + q4k_gdn_h2_hi(d_lo[nt][0]) * (1.0f / 2048.0f)) * saq0 * sck1;
                acc_qk[nt][2] = acc_qk[nt][2] + (d_hi[nt][2] + q4k_gdn_h2_lo(d_lo[nt][1]) * (1.0f / 2048.0f)) * saq1 * sck0;
                acc_qk[nt][3] = acc_qk[nt][3] + (d_hi[nt][3] + q4k_gdn_h2_hi(d_lo[nt][1]) * (1.0f / 2048.0f)) * saq1 * sck1;
            }
        }
        q4_sync(it);
    }

    // Stage 2: segment sums -> D, A, Wq, eG, dC
    constexpr int CP   = C + 1;
    unsigned char * l2 = lds;
    float * smP2       = q4_lds_take<float>(l2, (size_t) C * CP);
    float * smP1       = q4_lds_take<float>(l2, (size_t) C * CP);
    float * smGv       = q4_lds_take<float>(l2, C);
    float * smBv       = q4_lds_take<float>(l2, C);
    float * smBw       = q4_lds_take<float>(l2, C);

    float * blk = a.wy + ((uint64_t) c_loc * (uint64_t) Hv + (uint64_t) h) * q4a_gdn_wy_block(S);
    float * Wk  = blk;
    float * Uv  = blk + (size_t) C * S;
    float * Wq  = blk + (size_t) 2 * C * S;
    float * eG  = Wq + C * C;
    float * dC  = eG + C;

    {
        const int r0 = y0 + (lane >> 2);
        const int r1 = r0 + 8;
        Q4_UNROLL
        for (int nt = 0; nt < 4; ++nt) {
            const int c0           = x0 + nt * 8 + (lane & 3) * 2;
            smP1[r0 * CP + c0]     = acc_kk[nt][0];
            smP1[r0 * CP + c0 + 1] = acc_kk[nt][1];
            smP1[r1 * CP + c0]     = acc_kk[nt][2];
            smP1[r1 * CP + c0 + 1] = acc_kk[nt][3];
            smP2[r0 * CP + c0]     = acc_qk[nt][0];
            smP2[r0 * CP + c0 + 1] = acc_qk[nt][1];
            smP2[r1 * CP + c0]     = acc_qk[nt][2];
            smP2[r1 * CP + c0 + 1] = acc_qk[nt][3];
        }
    }
    if (tid < C) {
        smGv[tid] = tid < Cc ? a.g[(size_t) (t0 + tid) * Hv + h] : 0.0f;
        smBv[tid] = tid < Cc ? a.beta[(size_t) (t0 + tid) * Hv + h] : 0.0f;
        smBw[tid] = 0.0f;
        if (tid >= Cc) {
            eG[tid] = 0.0f;
            dC[tid] = 0.0f;
        }
    }
    q4_sync(it);

    if (tid < C) {
        const int r = tid;
        if (r < Cc) {
            smP1[r * CP + r] = 0.0f;
            for (int s = r + 1; s < C; ++s) {
                smP2[r * CP + s] = 0.0f;
                smP1[r * CP + s] = 0.0f;
            }
            float sr = 0.0f;
            for (int s = r - 1; s >= 0; --s) {
                sr               = sr + smGv[s + 1];
                const float D    = q4x_expf(sr);
                smP2[r * CP + s] = D * smP2[r * CP + s];
                smP1[r * CP + s] = (smBv[r] * D) * smP1[r * CP + s];
                if (r == Cc - 1) {
                    dC[s] = D;
                }
            }
            const float eg = q4x_expf(sr + smGv[0]);
            eG[r]          = eg;
            smBw[r]        = smBv[r] * eg;
            if (r == Cc - 1) {
                dC[r] = 1.0f;
            }
        } else {
            smBw[r] = 0.0f;
            for (int s = 0; s < C; ++s) {
                smP2[r * CP + s] = 0.0f;
                smP1[r * CP + s] = 0.0f;
            }
        }
    }
    q4_sync(it);

    for (int p = tid; p < C * C; p += NT) {
        const int r = p / C;
        Wq[p]       = smP2[r * CP + (p - r * C)];
    }
    q4_sync(it);

    // Stage 3: TI = (I + A)^-1
    for (int p = tid; p < C * CP; p += NT) {
        smP2[p] = 0.0f;
    }
    q4_sync(it);

    if (tid < C) {
        const int b   = tid >> 4;
        const int lc  = tid & 15;
        const int col = b * 16 + lc;
        smP2[col * CP + col] = 1.0f;
        for (int lr = lc + 1; lr < 16; ++lr) {
            const int r  = b * 16 + lr;
            float     s_ = 0.0f;
            for (int s = col; s < r; ++s) {
                s_ = q4_fma(smP1[r * CP + s], smP2[s * CP + col], s_);
            }
            smP2[r * CP + col] = -s_;
        }
    }
    q4_sync(it);

    {
        const int lr  = tid >> 4;
        const int lc  = tid & 15;
        float     z10 = 0.0f, z32 = 0.0f;
        for (int k = lc; k < 16; ++k) {
            z10 = q4_fma(smP1[(16 + lr) * CP + k], smP2[k * CP + lc], z10);
            z32 = q4_fma(smP1[(48 + lr) * CP + (32 + k)], smP2[(32 + k) * CP + (32 + lc)], z32);
        }
        q4_sync(it);
        smP1[(16 + lr) * CP + lc]        = z10;
        smP1[(48 + lr) * CP + (32 + lc)] = z32;
        q4_sync(it);
        float t10 = 0.0f, t32 = 0.0f;
        for (int k = 0; k <= lr; ++k) {
            t10 = q4_fma(smP2[(16 + lr) * CP + (16 + k)], smP1[(16 + k) * CP + lc], t10);
            t32 = q4_fma(smP2[(48 + lr) * CP + (48 + k)], smP1[(48 + k) * CP + (32 + lc)], t32);
        }
        smP2[(16 + lr) * CP + lc]        = -t10;
        smP2[(48 + lr) * CP + (32 + lc)] = -t32;
        q4_sync(it);
    }

    {
        float zv[4];
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            const int p  = tid + e * NT;
            const int lr = p >> 5;
            const int lc = p & 31;
            float     z  = 0.0f;
            for (int k = lc; k < 32; ++k) {
                z = q4_fma(smP1[(32 + lr) * CP + k], smP2[k * CP + lc], z);
            }
            zv[e] = z;
        }
        q4_sync(it);
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            const int p               = tid + e * NT;
            const int lr              = p >> 5;
            const int lc              = p & 31;
            smP1[(32 + lr) * CP + lc] = zv[e];
        }
        q4_sync(it);
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            const int p  = tid + e * NT;
            const int lr = p >> 5;
            const int lc = p & 31;
            float     t  = 0.0f;
            for (int k = 0; k <= lr; ++k) {
                t = q4_fma(smP2[(32 + lr) * CP + (32 + k)], smP1[(32 + k) * CP + lc], t);
            }
            smP2[(32 + lr) * CP + lc] = -t;
        }
        q4_sync(it);
    }

    // Hold TI in registers [64][64] -> 16 floats/thread; read bw/bv from smBw/smBv into smP1 tail or temp regs
    float ti_reg[16];
    {
        const int r    = tid >> 2;
        const int col0 = (tid & 3) * 16;
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            ti_reg[j] = smP2[r * CP + col0 + j];
        }
    }
    // Save bw[64] and bv[64] briefly in smP1[0..127] -> hold in registers only during quant? Better: keep bv/bw in
    // smBw/smBv NOT clobbered! Notice Stage 4 uses 39424 B starting at lds[0], overwriting smBw (at 33536..34048).
    // Copy bw, bv to scA, scB FIRST? scA is at 36864..37120 (FREE during copy!), scB at 37120..37376 (FREE!)!
    // No: scA/scB are overwritten by quantize! Even simpler: 128 floats = only 4 floats/warp -> store bw/bv in
    // unused smCol? No, smCol is also at 37376..39424!
    // Just keep bw[j] (8 regs -> half?) OR pack bw,bv as 2 floats per thread (`tid < 128`)? Each thread only needs
    // cols `col0..col0+15`, wait 2*16 = 32 regs pushes reg count slightly, vs putting bw+bv cleanly in registers ONLY
    // before q4_sync OR storing at END of lds (+512 B)! Adding 512 B at END of lds keeps regs low AND costs 0!
    // Wait: let's read smBw/smBv directly before overwriting, wait we didn't reserve +512 B in q4k_gdn_wy_mat_tc_lds():
    // look at q4k_gdn_wy_mat_tc_lds(): it has +256 B slack, let's check: smBv/smBw at end of Stage 1/4!
    // Wait: Stage 1/4 offsets use up to `scA + scB + smCol` = `39424 B`. Notice `smP2 + smP1 + smGv + smBv + smBw`
    // = `34048 B`, so putting `smBw` + `smBv` ABOVE `39424 B` (never clobbered!) is even cleaner!
    // Actually right here we ALREADY have smBv/smBw inside Stage 2 (`33536..34048`), and `bv/bw` only need `32` bytes per 4 threads (`seg=0..3`): wait: holding `float ti_k[16]` vs computing `M_k` BEFORE `smP2` dies, OR storing `bw[64], bv[64]` at top of lds!
    // Wait: for `Wk` (`mat == 0`) then `Uv` (`mat == 1`), let's hold `bw_reg[16]` ONLY across `mat == 0`, OR keep `smBv_hi = lds + 39424` (`+512 B` reserved by lds)! Let's reserve `smBw/smBv` after `smCol`? Already `lds` size has `+256 B`, wait — let's keep `bw` & `bv` at `lds + ...`? Easier: copy `smBw[tid]`/`smBv[tid]` to `float * persist = reinterpret_cast<float *>(lds + 4 * 64 * Q4_GDN_TC_KSTR * 2 + ...)` OR just read `bw[j] = smBw[col0 + j]` BEFORE `q4_sync` into registers for `mat == 0`, and pack `bv[16]` cleanly -> 16 regs is fine since `acc_kk` & `acc_qk` are DEAD now!!
    // Yes! `acc_kk` & `acc_qk` (32 regs) are DEAD here, so 16+16 regs for `ti_reg` + `bv_reg` won't increase peak regs at all!
    float bv_reg[16];
    {
        const int seg  = tid & 3;
        const int col0 = seg * 16;
        const int r    = tid >> 2;
        float     bw_tmp[16];
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            bw_tmp[j] = smBw[col0 + j];
            bv_reg[j] = smBv[col0 + j];
        }
        q4_sync(it);

        // mat 0: Wk = (TI * diag(bw)) * K
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            bw_tmp[j] = ti_reg[j] * bw_tmp[j];
        }
        q4k_gdn_quant_row4_16(it, bw_tmp, seg, smA_hi + (size_t) r * Q4_GDN_TC_KSTR + col0,
                              smA_lo + (size_t) r * Q4_GDN_TC_KSTR + col0, &scA[r]);
    }

    for (int mat = 0; mat < 2; ++mat) {
        if (mat == 1) {
            const int r    = tid >> 2;
            const int seg  = tid & 3;
            const int col0 = seg * 16;
            float     mv[16];
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                mv[j] = ti_reg[j] * bv_reg[j];
            }
            q4k_gdn_quant_row4_16(it, mv, seg, smA_hi + (size_t) r * Q4_GDN_TC_KSTR + col0,
                                  smA_lo + (size_t) r * Q4_GDN_TC_KSTR + col0, &scA[r]);
        }

        const float * xsrc = mat == 0 ? xk : xv;
        float *       ydst = mat == 0 ? Wk : Uv;
        for (int j0 = 0; j0 < S; j0 += 64) {
            const int j_lim = q4_min(64, S - j0);
            q4k_gdn_stage_b_col<NT>(it, xsrc + j0, cd, Cc, j_lim, smB_hi, smB_lo, scB, smCol);
            q4_sync(it);

            float    d_hi[4][4];
            uint32_t d_lo[4][2];
            Q4_UNROLL
            for (int nt = 0; nt < 4; ++nt) {
                d_hi[nt][0] = 0.0f;
                d_hi[nt][1] = 0.0f;
                d_hi[nt][2] = 0.0f;
                d_hi[nt][3] = 0.0f;
                d_lo[nt][0] = 0u;
                d_lo[nt][1] = 0u;
            }
            const int row_a  = y0 + (lane & 15);
            const int col_a  = (lane >> 4) * 8;
            const int col_b0 = x0 + (lane >> 4) * 8;
            const int col_b1 = x0 + 16 + (lane >> 4) * 8;
            const int row_b  = lane & 15;

            for (int ks = 0; ks < Cc; ks += 16) {
                uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
                uint32_t bh0, bh1, bh2, bh3, bh4, bh5, bh6, bh7;
                uint32_t bl0, bl1, bl2, bl3, bl4, bl5, bl6, bl7;
                q4k_gdn_ldmatrix_x4(ah0, ah1, ah2, ah3, smA_hi + (size_t) row_a * Q4_GDN_TC_KSTR + ks + col_a);
                q4k_gdn_ldmatrix_x4_trans(bh0, bh1, bh2, bh3, smB_hi + (size_t) (ks + row_b) * Q4_GDN_TC_KSTR + col_b0);
                q4k_gdn_ldmatrix_x4_trans(bh4, bh5, bh6, bh7, smB_hi + (size_t) (ks + row_b) * Q4_GDN_TC_KSTR + col_b1);
                q4k_gdn_mma_f32(d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3], ah0, ah1, ah2, ah3, bh0, bh1, d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3]);
                q4k_gdn_mma_f32(d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3], ah0, ah1, ah2, ah3, bh2, bh3, d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3]);
                q4k_gdn_mma_f32(d_hi[2][0], d_hi[2][1], d_hi[2][2], d_hi[2][3], ah0, ah1, ah2, ah3, bh4, bh5, d_hi[2][0], d_hi[2][1], d_hi[2][2], d_hi[2][3]);
                q4k_gdn_mma_f32(d_hi[3][0], d_hi[3][1], d_hi[3][2], d_hi[3][3], ah0, ah1, ah2, ah3, bh6, bh7, d_hi[3][0], d_hi[3][1], d_hi[3][2], d_hi[3][3]);

                q4k_gdn_ldmatrix_x4(al0, al1, al2, al3, smA_lo + (size_t) row_a * Q4_GDN_TC_KSTR + ks + col_a);
                q4k_gdn_ldmatrix_x4_trans(bl0, bl1, bl2, bl3, smB_lo + (size_t) (ks + row_b) * Q4_GDN_TC_KSTR + col_b0);
                q4k_gdn_ldmatrix_x4_trans(bl4, bl5, bl6, bl7, smB_lo + (size_t) (ks + row_b) * Q4_GDN_TC_KSTR + col_b1);
                q4k_gdn_mma_f16(d_lo[0][0], d_lo[0][1], ah0, ah1, ah2, ah3, bl0, bl1, d_lo[0][0], d_lo[0][1]);
                q4k_gdn_mma_f16(d_lo[1][0], d_lo[1][1], ah0, ah1, ah2, ah3, bl2, bl3, d_lo[1][0], d_lo[1][1]);
                q4k_gdn_mma_f16(d_lo[2][0], d_lo[2][1], ah0, ah1, ah2, ah3, bl4, bl5, d_lo[2][0], d_lo[2][1]);
                q4k_gdn_mma_f16(d_lo[3][0], d_lo[3][1], ah0, ah1, ah2, ah3, bl6, bl7, d_lo[3][0], d_lo[3][1]);
                q4k_gdn_mma_f16(d_lo[0][0], d_lo[0][1], al0, al1, al2, al3, bh0, bh1, d_lo[0][0], d_lo[0][1]);
                q4k_gdn_mma_f16(d_lo[1][0], d_lo[1][1], al0, al1, al2, al3, bh2, bh3, d_lo[1][0], d_lo[1][1]);
                q4k_gdn_mma_f16(d_lo[2][0], d_lo[2][1], al0, al1, al2, al3, bh4, bh5, d_lo[2][0], d_lo[2][1]);
                q4k_gdn_mma_f16(d_lo[3][0], d_lo[3][1], al0, al1, al2, al3, bh6, bh7, d_lo[3][0], d_lo[3][1]);
            }

            const int   r0  = y0 + (lane >> 2);
            const int   r1  = r0 + 8;
            const float sa0 = scA[r0], sa1 = scA[r1];
            Q4_UNROLL
            for (int nt = 0; nt < 4; ++nt) {
                const int   c0  = x0 + nt * 8 + (lane & 3) * 2;
                const float l00 = q4k_gdn_h2_lo(d_lo[nt][0]) * (1.0f / 2048.0f);
                const float l01 = q4k_gdn_h2_hi(d_lo[nt][0]) * (1.0f / 2048.0f);
                const float l10 = q4k_gdn_h2_lo(d_lo[nt][1]) * (1.0f / 2048.0f);
                const float l11 = q4k_gdn_h2_hi(d_lo[nt][1]) * (1.0f / 2048.0f);
                if (c0 + 1 < j_lim) {
                    const float sb0 = scB[c0], sb1 = scB[c0 + 1];
                    if (r0 < Cc) {
                        *reinterpret_cast<float2 *>(ydst + (size_t) r0 * S + j0 + c0) =
                            make_float2((d_hi[nt][0] + l00) * sa0 * sb0, (d_hi[nt][1] + l01) * sa0 * sb1);
                    }
                    if (r1 < Cc) {
                        *reinterpret_cast<float2 *>(ydst + (size_t) r1 * S + j0 + c0) =
                            make_float2((d_hi[nt][2] + l10) * sa1 * sb0, (d_hi[nt][3] + l11) * sa1 * sb1);
                    }
                } else if (c0 < j_lim) {
                    const float sb0 = scB[c0];
                    if (r0 < Cc) {
                        ydst[(size_t) r0 * S + j0 + c0] = (d_hi[nt][0] + l00) * sa0 * sb0;
                    }
                    if (r1 < Cc) {
                        ydst[(size_t) r1 * S + j0 + c0] = (d_hi[nt][2] + l10) * sa1 * sb0;
                    }
                }
            }
            q4_sync(it);
        }
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    const int T     = a.seq.step->T;
    const int c_loc = it.bx();
    const int c     = chunk0 + c_loc;
    const int h     = it.by();
    const int t0    = c * C;
    if (t0 >= T) {
        return;
    }
    const int Cc   = q4_min(C, T - t0);
    const int S    = a.S;
    const int Hv   = a.Hv;
    const int kh   = h % a.Hk;
    const int kd   = q4a_gdn_kd(a);
    const int cd   = q4a_gdn_cd(a);
    const int tid  = it.tid();
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float * xk = a.x + (size_t) t0 * cd + kd + kh * S;
    const float * xq = a.x + (size_t) t0 * cd + kh * S;
    const float * xv = a.x + (size_t) t0 * cd + 2 * kd + h * S;

    constexpr size_t P_H   = (size_t) C * Q4_GDN_TC_KSTR;
    uint16_t *       smA   = reinterpret_cast<uint16_t *>(lds);
    uint16_t *       smB   = smA + P_H;
    float *          scA   = reinterpret_cast<float *>(lds + 2u * P_H * sizeof(uint16_t));
    float *          scB   = scA + C;
    float *          smCol = scB + C;

    const int w_m = warp >> 1;
    const int w_n = warp & 1;
    const int y0  = w_m * 16;
    const int x0  = w_n * 32;
    const int r0  = y0 + (lane & 1) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int r2  = r0 + 2;
    const int lc0 = ((lane & 2) ? 2 : 0) + ((lane & 8) ? 8 : 0);

    float acc_kk[2][8], acc_qk[2][8];
    Q4_UNROLL
    for (int nt = 0; nt < 2; ++nt) {
        Q4_UNROLL
        for (int e = 0; e < 8; ++e) {
            acc_kk[nt][e] = 0.0f;
            acc_qk[nt][e] = 0.0f;
        }
    }

    for (int i0 = 0; i0 < S; i0 += 64) {
        const int     ks_lim = q4_min(64, S - i0);
        const int     r      = tid >> 2;
        const int     seg    = tid & 3;
        const int     col0   = seg * 16;
        const float * rkp    = xk + (size_t) r * cd + i0 + col0;
        const float * rqp    = xq + (size_t) r * cd + i0 + col0;
        {
            float kv[16];
            if (r < Cc && col0 + 16 <= ks_lim) {
                const float4 * p4 = reinterpret_cast<const float4 *>(rkp);
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const float4 f = p4[j];
                    kv[4 * j + 0]  = f.x;
                    kv[4 * j + 1]  = f.y;
                    kv[4 * j + 2]  = f.z;
                    kv[4 * j + 3]  = f.w;
                }
            } else {
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    kv[j] = (r < Cc && col0 + j < ks_lim) ? rkp[j] : 0.0f;
                }
            }
            q4k_gdn_v70_quant_row4_16(it, kv, seg, smA + (size_t) r * Q4_GDN_TC_KSTR + col0, &scA[r]);
        }
        {
            float qv[16];
            if (r < Cc && col0 + 16 <= ks_lim) {
                const float4 * p4 = reinterpret_cast<const float4 *>(rqp);
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const float4 f = p4[j];
                    qv[4 * j + 0]  = f.x;
                    qv[4 * j + 1]  = f.y;
                    qv[4 * j + 2]  = f.z;
                    qv[4 * j + 3]  = f.w;
                }
            } else {
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    qv[j] = (r < Cc && col0 + j < ks_lim) ? rqp[j] : 0.0f;
                }
            }
            q4k_gdn_v70_quant_row4_16(it, qv, seg, smB + (size_t) r * Q4_GDN_TC_KSTR + col0, &scB[r]);
        }
        q4_sync(it);

        // Sequential Pass 1a (K*K^T) then Pass 1b (Q*K^T) to keep register pressure low
        {
            float dk[2][8];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                Q4_UNROLL
                for (int e = 0; e < 8; ++e) {
                    dk[nt][e] = 0.0f;
                }
            }
            for (int ks = 0; ks < ks_lim; ks += 16) {
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    q4k_gdn_v70_mma16(dk[nt], smA, Q4_GDN_TC_KSTR, y0, ks, smA, Q4_GDN_TC_KSTR, x0 + nt * 16, ks, lane);
                }
            }
            const float ska0 = scA[r0], ska2 = scA[r2];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                const int   cc0 = x0 + nt * 16 + lc0;
                const float s0 = scA[cc0], s1 = scA[cc0 + 1], s4 = scA[cc0 + 4], s5 = scA[cc0 + 5];
                acc_kk[nt][0] += dk[nt][0] * ska0 * s0;
                acc_kk[nt][1] += dk[nt][1] * ska0 * s1;
                acc_kk[nt][2] += dk[nt][2] * ska2 * s0;
                acc_kk[nt][3] += dk[nt][3] * ska2 * s1;
                acc_kk[nt][4] += dk[nt][4] * ska0 * s4;
                acc_kk[nt][5] += dk[nt][5] * ska0 * s5;
                acc_kk[nt][6] += dk[nt][6] * ska2 * s4;
                acc_kk[nt][7] += dk[nt][7] * ska2 * s5;
            }
        }
        {
            float dq[2][8];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                Q4_UNROLL
                for (int e = 0; e < 8; ++e) {
                    dq[nt][e] = 0.0f;
                }
            }
            for (int ks = 0; ks < ks_lim; ks += 16) {
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    q4k_gdn_v70_mma16(dq[nt], smB, Q4_GDN_TC_KSTR, y0, ks, smA, Q4_GDN_TC_KSTR, x0 + nt * 16, ks, lane);
                }
            }
            const float sqa0 = scB[r0], sqa2 = scB[r2];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                const int   cc0 = x0 + nt * 16 + lc0;
                const float s0 = scA[cc0], s1 = scA[cc0 + 1], s4 = scA[cc0 + 4], s5 = scA[cc0 + 5];
                acc_qk[nt][0] += dq[nt][0] * sqa0 * s0;
                acc_qk[nt][1] += dq[nt][1] * sqa0 * s1;
                acc_qk[nt][2] += dq[nt][2] * sqa2 * s0;
                acc_qk[nt][3] += dq[nt][3] * sqa2 * s1;
                acc_qk[nt][4] += dq[nt][4] * sqa0 * s4;
                acc_qk[nt][5] += dq[nt][5] * sqa0 * s5;
                acc_qk[nt][6] += dq[nt][6] * sqa2 * s4;
                acc_qk[nt][7] += dq[nt][7] * sqa2 * s5;
            }
        }
        q4_sync(it);
    }

    // Stage 2: D, Wq, A, eG, dC
    constexpr int CP   = C + 1;
    float *       smP2 = reinterpret_cast<float *>(lds);
    float *       smP1 = smP2 + (size_t) C * CP;
    float *       smGv = smP1 + (size_t) C * CP;
    float *       smBv = smGv + C;
    float *       smBw = smBv + C;

    Q4_UNROLL
    for (int nt = 0; nt < 2; ++nt) {
        const int cc0           = x0 + nt * 16 + lc0;
        smP1[r0 * CP + cc0]     = acc_kk[nt][0];
        smP1[r0 * CP + cc0 + 1] = acc_kk[nt][1];
        smP1[r2 * CP + cc0]     = acc_kk[nt][2];
        smP1[r2 * CP + cc0 + 1] = acc_kk[nt][3];
        smP1[r0 * CP + cc0 + 4] = acc_kk[nt][4];
        smP1[r0 * CP + cc0 + 5] = acc_kk[nt][5];
        smP1[r2 * CP + cc0 + 4] = acc_kk[nt][6];
        smP1[r2 * CP + cc0 + 5] = acc_kk[nt][7];
        smP2[r0 * CP + cc0]     = acc_qk[nt][0];
        smP2[r0 * CP + cc0 + 1] = acc_qk[nt][1];
        smP2[r2 * CP + cc0]     = acc_qk[nt][2];
        smP2[r2 * CP + cc0 + 1] = acc_qk[nt][3];
        smP2[r0 * CP + cc0 + 4] = acc_qk[nt][4];
        smP2[r0 * CP + cc0 + 5] = acc_qk[nt][5];
        smP2[r2 * CP + cc0 + 4] = acc_qk[nt][6];
        smP2[r2 * CP + cc0 + 5] = acc_qk[nt][7];
    }
    if (tid < C) {
        smGv[tid] = tid < Cc ? a.g[(size_t) (t0 + tid) * Hv + h] : 0.0f;
        smBv[tid] = tid < Cc ? a.beta[(size_t) (t0 + tid) * Hv + h] : 0.0f;
    }
    q4_sync(it);

    float * blk = a.wy + ((uint64_t) c_loc * (uint64_t) Hv + (uint64_t) h) * q4a_gdn_wy_block(S);
    float * Wk  = blk;
    float * Uv  = blk + (size_t) C * S;
    float * Wq  = blk + (size_t) 2 * C * S;
    float * eG  = Wq + C * C;
    float * dC  = eG + C;

    if (tid < C) {
        const int r = tid;
        if (r < Cc) {
            for (int s = r; s < C; ++s) {
                smP1[r * CP + s] = 0.0f;
            }
            for (int s = r + 1; s < C; ++s) {
                smP2[r * CP + s] = 0.0f;
            }
            float sr = 0.0f;
            for (int s = r - 1; s >= 0; --s) {
                sr               = sr + smGv[s + 1];
                const float D    = q4x_expf(sr);
                smP2[r * CP + s] = D * smP2[r * CP + s];
                smP1[r * CP + s] = (smBv[r] * D) * smP1[r * CP + s];
                if (r == Cc - 1) {
                    dC[s] = D;
                }
            }
            const float eg = q4x_expf(sr + smGv[0]);
            eG[r]          = eg;
            smBw[r]        = smBv[r] * eg;
            if (r == Cc - 1) {
                dC[r] = 1.0f;
            }
        } else {
            smBw[r] = 0.0f;
            eG[r]   = 0.0f;
            dC[r]   = 0.0f;
            for (int s = 0; s < C; ++s) {
                smP2[r * CP + s] = 0.0f;
                smP1[r * CP + s] = 0.0f;
            }
        }
    }
    q4_sync(it);

    for (int p = tid; p < C * C; p += NT) {
        const int r = p / C;
        Wq[p]       = smP2[r * CP + (p - r * C)];
    }
    q4_sync(it);

    // Stage 3: TI = (I + A)^-1 (block-recursive parallel inversion)
    for (int p = tid; p < C * CP; p += NT) {
        smP2[p] = 0.0f;
    }
    q4_sync(it);

    if (tid < C) {
        const int b          = tid >> 4;
        const int lc         = tid & 15;
        const int col        = b * 16 + lc;
        smP2[col * CP + col] = 1.0f;
        for (int lr = lc + 1; lr < 16; ++lr) {
            const int r  = b * 16 + lr;
            float     s_ = 0.0f;
            for (int s = col; s < r; ++s) {
                s_ = q4_fma(smP1[r * CP + s], smP2[s * CP + col], s_);
            }
            smP2[r * CP + col] = -s_;
        }
    }
    q4_sync(it);

    {
        const int lr  = tid >> 4;
        const int lc  = tid & 15;
        float     z10 = 0.0f, z32 = 0.0f;
        for (int k = lc; k < 16; ++k) {
            z10 = q4_fma(smP1[(16 + lr) * CP + k], smP2[k * CP + lc], z10);
            z32 = q4_fma(smP1[(48 + lr) * CP + (32 + k)], smP2[(32 + k) * CP + (32 + lc)], z32);
        }
        q4_sync(it);
        smP1[(16 + lr) * CP + lc]        = z10;
        smP1[(48 + lr) * CP + (32 + lc)] = z32;
        q4_sync(it);
        float t10 = 0.0f, t32 = 0.0f;
        for (int k = 0; k <= lr; ++k) {
            t10 = q4_fma(smP2[(16 + lr) * CP + (16 + k)], smP1[(16 + k) * CP + lc], t10);
            t32 = q4_fma(smP2[(48 + lr) * CP + (48 + k)], smP1[(48 + k) * CP + (32 + lc)], t32);
        }
        smP2[(16 + lr) * CP + lc]        = -t10;
        smP2[(48 + lr) * CP + (32 + lc)] = -t32;
        q4_sync(it);
    }

    {
        float zv[4];
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            const int p  = tid + e * NT;
            const int lr = p >> 5;
            const int lc = p & 31;
            float     z  = 0.0f;
            for (int k = lc; k < 32; ++k) {
                z = q4_fma(smP1[(32 + lr) * CP + k], smP2[k * CP + lc], z);
            }
            zv[e] = z;
        }
        q4_sync(it);
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            const int p               = tid + e * NT;
            const int lr              = p >> 5;
            const int lc              = p & 31;
            smP1[(32 + lr) * CP + lc] = zv[e];
        }
        q4_sync(it);
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            const int p  = tid + e * NT;
            const int lr = p >> 5;
            const int lc = p & 31;
            float     t  = 0.0f;
            for (int k = 0; k <= lr; ++k) {
                t = q4_fma(smP2[(32 + lr) * CP + (32 + k)], smP1[(32 + k) * CP + lc], t);
            }
            smP2[(32 + lr) * CP + lc] = -t;
        }
        q4_sync(it);
    }

    float ti_reg[16], bv_reg[16];
    {
        const int r    = tid >> 2;
        const int seg  = tid & 3;
        const int col0 = seg * 16;
        float     bw_tmp[16];
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            ti_reg[j] = smP2[r * CP + col0 + j];
            bw_tmp[j] = smBw[col0 + j];
            bv_reg[j] = smBv[col0 + j];
        }
        q4_sync(it);
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            bw_tmp[j] = ti_reg[j] * bw_tmp[j];
        }
        q4k_gdn_v70_quant_row4_16(it, bw_tmp, seg, smA + (size_t) r * Q4_GDN_TC_KSTR + col0, &scA[r]);
    }

    // Stage 4: Wk = (TI * diag(bw)) * K, Uv = (TI * diag(bv)) * V
    for (int mat = 0; mat < 2; ++mat) {
        if (mat == 1) {
            const int r    = tid >> 2;
            const int seg  = tid & 3;
            const int col0 = seg * 16;
            float     mv[16];
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                mv[j] = ti_reg[j] * bv_reg[j];
            }
            q4k_gdn_v70_quant_row4_16(it, mv, seg, smA + (size_t) r * Q4_GDN_TC_KSTR + col0, &scA[r]);
        }

        const float * xsrc = mat == 0 ? xk : xv;
        float *       ydst = mat == 0 ? Wk : Uv;
        for (int j0 = 0; j0 < S; j0 += 64) {
            const int j_lim = q4_min(64, S - j0);
            q4k_gdn_v70_stage_bt<NT>(it, xsrc + j0, cd, Cc, j_lim, smB, scB, smCol);
            q4_sync(it);

            float d_hi[2][8];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                Q4_UNROLL
                for (int e = 0; e < 8; ++e) {
                    d_hi[nt][e] = 0.0f;
                }
            }
            for (int ks = 0; ks < Cc; ks += 16) {
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    q4k_gdn_v70_mma16(d_hi[nt], smA, Q4_GDN_TC_KSTR, y0, ks, smB, Q4_GDN_TC_KSTR, x0 + nt * 16, ks, lane);
                }
            }
            const float sa0 = scA[r0], sa2 = scA[r2];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                const int   cc0     = x0 + nt * 16 + lc0;
                const int   cols[4] = {cc0, cc0 + 1, cc0 + 4, cc0 + 5};
                const float v_r0[4] = {d_hi[nt][0], d_hi[nt][1], d_hi[nt][4], d_hi[nt][5]};
                const float v_r2[4] = {d_hi[nt][2], d_hi[nt][3], d_hi[nt][6], d_hi[nt][7]};
                Q4_UNROLL
                for (int q = 0; q < 4; ++q) {
                    if (cols[q] < j_lim) {
                        const float sb = scB[cols[q]];
                        if (r0 < Cc) {
                            ydst[(size_t) r0 * S + j0 + cols[q]] = v_r0[q] * sa0 * sb;
                        }
                        if (r2 < Cc) {
                            ydst[(size_t) r2 * S + j0 + cols[q]] = v_r2[q] * sa2 * sb;
                        }
                    }
                }
            }
            q4_sync(it);
        }
    }
#elif defined(Q4_MMA_AMD_WMMA)
    const int T     = a.seq.step->T;
    const int c_loc = it.bx();
    const int c     = chunk0 + c_loc;
    const int h     = it.by();
    const int t0    = c * C;
    if (t0 >= T) {
        return;
    }
    const int Cc   = q4_min(C, T - t0);
    const int S    = a.S;
    const int Hv   = a.Hv;
    const int kh   = h % a.Hk;
    const int kd   = q4a_gdn_kd(a);
    const int cd   = q4a_gdn_cd(a);
    const int tid  = it.tid();
    const int warp = q4_warp_id(it);
    const int lane = (int) q4_lane(it);
    const int row  = lane & 15;
    const int hi   = lane >> 4;

    const float * xk = a.x + (size_t) t0 * cd + kd + kh * S;
    const float * xq = a.x + (size_t) t0 * cd + kh * S;
    const float * xv = a.x + (size_t) t0 * cd + 2 * kd + h * S;

    constexpr size_t P_H    = (size_t) C * Q4_GDN_TC_KSTR;
    uint16_t *       sm16   = reinterpret_cast<uint16_t *>(lds);
    uint16_t *       smA    = sm16;
    uint16_t *       smB    = sm16 + P_H;
    float *          scA    = reinterpret_cast<float *>(lds + 2u * P_H * sizeof(uint16_t));
    float *          scB    = scA + C;
    float *          smCol  = scB + C;

    const int w_m = warp >> 1;
    const int w_n = warp & 1;
    const int y0  = w_m * 16;
    const int x0  = w_n * 32;

    q4_wmma_f8 acc_kk[2], acc_qk[2];
    acc_kk[0] = q4_wmma_f8{};
    acc_kk[1] = q4_wmma_f8{};
    acc_qk[0] = q4_wmma_f8{};
    acc_qk[1] = q4_wmma_f8{};

    for (int i0 = 0; i0 < S; i0 += 64) {
        const int     ks_lim = q4_min(64, S - i0);
        const int     r      = tid >> 2;
        const int     seg    = tid & 3;
        const int     col0   = seg * 16;
        const float * rkp    = xk + (size_t) r * cd + i0 + col0;
        const float * rqp    = xq + (size_t) r * cd + i0 + col0;
        {
            float kv[16];
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                kv[j] = (r < Cc && col0 + j < ks_lim) ? rkp[j] : 0.0f;
            }
            q4k_gdn_amd_quant_row4_16(it, kv, seg, smA + (size_t) r * Q4_GDN_TC_KSTR + col0, &scA[r]);
        }
        {
            float qv[16];
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                qv[j] = (r < Cc && col0 + j < ks_lim) ? rqp[j] : 0.0f;
            }
            q4k_gdn_amd_quant_row4_16(it, qv, seg, smB + (size_t) r * Q4_GDN_TC_KSTR + col0, &scB[r]);
        }
        q4_sync(it);

        // Pass 1a: K * K^T and Pass 1b: Q * K^T (single-pass scaled FP16 WMMA, sharing bh loads)
        {
            q4_wmma_f8 dk[2] = {q4_wmma_f8{}, q4_wmma_f8{}};
            q4_wmma_f8 dq[2] = {q4_wmma_f8{}, q4_wmma_f8{}};
            for (int ks = 0; ks < ks_lim; ks += 16) {
                const q4_wmma_frag ak = q4p_frag_str(smA, y0 + row, Q4_GDN_TC_KSTR, ks, hi);
                const q4_wmma_frag aq = q4p_frag_str(smB, y0 + row, Q4_GDN_TC_KSTR, ks, hi);
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    const q4_wmma_frag bk = q4p_frag_str(smA, x0 + nt * 16 + row, Q4_GDN_TC_KSTR, ks, hi);
                    dk[nt]                = q4p_mma_fast(ak, bk, dk[nt]);
                    dq[nt]                = q4p_mma_fast(aq, bk, dq[nt]);
                }
            }
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                const float sc_c = scA[x0 + nt * 16 + row];
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int rr  = y0 + q4p_mma_row(i, hi);
                    acc_kk[nt][i] = acc_kk[nt][i] + dk[nt][i] * scA[rr] * sc_c;
                    acc_qk[nt][i] = acc_qk[nt][i] + dq[nt][i] * scB[rr] * sc_c;
                }
            }
        }
        q4_sync(it);
    }

    // Stage 2: D, Wq, A, eG, dC
    constexpr int CP   = C + 1;
    float *       smP2 = reinterpret_cast<float *>(lds);
    float *       smP1 = smP2 + (size_t) C * CP;
    float *       smGv = smP1 + (size_t) C * CP;
    float *       smBv = smGv + C;
    float *       smBw = smBv + C;

    Q4_UNROLL
    for (int nt = 0; nt < 2; ++nt) {
        const int cc = x0 + nt * 16 + row;
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            const int rr        = y0 + q4p_mma_row(i, hi);
            smP1[rr * CP + cc]  = acc_kk[nt][i];
            smP2[rr * CP + cc]  = acc_qk[nt][i];
        }
    }
    if (tid < C) {
        smGv[tid] = tid < Cc ? a.g[(size_t) (t0 + tid) * Hv + h] : 0.0f;
        smBv[tid] = tid < Cc ? a.beta[(size_t) (t0 + tid) * Hv + h] : 0.0f;
    }
    q4_sync(it);

    float * blk = a.wy + ((uint64_t) c_loc * (uint64_t) Hv + (uint64_t) h) * q4a_gdn_wy_block(S);
    float * Wk  = blk;
    float * Uv  = blk + (size_t) C * S;
    float * Wq  = blk + (size_t) 2 * C * S;
    float * eG  = Wq + C * C;
    float * dC  = eG + C;

    if (tid < C) {
        const int r = tid;
        if (r < Cc) {
            for (int s = r; s < C; ++s) {
                smP1[r * CP + s] = 0.0f;
            }
            for (int s = r + 1; s < C; ++s) {
                smP2[r * CP + s] = 0.0f;
            }
            float sr = 0.0f;
            for (int s = r - 1; s >= 0; --s) {
                sr               = sr + smGv[s + 1];
                const float D    = q4x_expf(sr);
                smP2[r * CP + s] = D * smP2[r * CP + s];
                smP1[r * CP + s] = (smBv[r] * D) * smP1[r * CP + s];
                if (r == Cc - 1) {
                    dC[s] = D;
                }
            }
            const float eg = q4x_expf(sr + smGv[0]);
            eG[r]          = eg;
            smBw[r]        = smBv[r] * eg;
            if (r == Cc - 1) {
                dC[r] = 1.0f;
            }
        } else {
            smBw[r] = 0.0f;
            for (int s = 0; s < C; ++s) {
                smP2[r * CP + s] = 0.0f;
                smP1[r * CP + s] = 0.0f;
            }
        }
    }
    q4_sync(it);

    for (int p = tid; p < C * C; p += NT) {
        const int r = p / C;
        Wq[p]       = smP2[r * CP + (p - r * C)];
    }
    q4_sync(it);

    // Stage 3: TI = (I + A)^-1 (block-recursive parallel inversion)
    for (int p = tid; p < C * CP; p += NT) {
        smP2[p] = 0.0f;
    }
    q4_sync(it);

    if (tid < C) {
        const int b          = tid >> 4;
        const int lc         = tid & 15;
        const int col        = b * 16 + lc;
        smP2[col * CP + col] = 1.0f;
        for (int lr = lc + 1; lr < 16; ++lr) {
            const int r  = b * 16 + lr;
            float     s_ = 0.0f;
            for (int s = col; s < r; ++s) {
                s_ = q4_fma(smP1[r * CP + s], smP2[s * CP + col], s_);
            }
            smP2[r * CP + col] = -s_;
        }
    }
    q4_sync(it);

    {
        const int lr  = tid >> 4;
        const int lc  = tid & 15;
        float     z10 = 0.0f, z32 = 0.0f;
        for (int k = lc; k < 16; ++k) {
            z10 = q4_fma(smP1[(16 + lr) * CP + k], smP2[k * CP + lc], z10);
            z32 = q4_fma(smP1[(48 + lr) * CP + (32 + k)], smP2[(32 + k) * CP + (32 + lc)], z32);
        }
        q4_sync(it);
        smP1[(16 + lr) * CP + lc]        = z10;
        smP1[(48 + lr) * CP + (32 + lc)] = z32;
        q4_sync(it);
        float t10 = 0.0f, t32 = 0.0f;
        for (int k = 0; k <= lr; ++k) {
            t10 = q4_fma(smP2[(16 + lr) * CP + (16 + k)], smP1[(16 + k) * CP + lc], t10);
            t32 = q4_fma(smP2[(48 + lr) * CP + (48 + k)], smP1[(48 + k) * CP + (32 + lc)], t32);
        }
        smP2[(16 + lr) * CP + lc]        = -t10;
        smP2[(48 + lr) * CP + (32 + lc)] = -t32;
        q4_sync(it);
    }

    {
        float zv[4];
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            const int p  = tid + e * NT;
            const int lr = p >> 5;
            const int lc = p & 31;
            float     z  = 0.0f;
            for (int k = lc; k < 32; ++k) {
                z = q4_fma(smP1[(32 + lr) * CP + k], smP2[k * CP + lc], z);
            }
            zv[e] = z;
        }
        q4_sync(it);
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            const int p               = tid + e * NT;
            const int lr              = p >> 5;
            const int lc              = p & 31;
            smP1[(32 + lr) * CP + lc] = zv[e];
        }
        q4_sync(it);
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            const int p  = tid + e * NT;
            const int lr = p >> 5;
            const int lc = p & 31;
            float     t  = 0.0f;
            for (int k = 0; k <= lr; ++k) {
                t = q4_fma(smP2[(32 + lr) * CP + (32 + k)], smP1[(32 + k) * CP + lc], t);
            }
            smP2[(32 + lr) * CP + lc] = -t;
        }
        q4_sync(it);
    }

    float ti_reg[16], bv_reg[16];
    {
        const int r    = tid >> 2;
        const int seg  = tid & 3;
        const int col0 = seg * 16;
        float     bw_tmp[16];
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            ti_reg[j] = smP2[r * CP + col0 + j];
            bw_tmp[j] = smBw[col0 + j];
            bv_reg[j] = smBv[col0 + j];
        }
        q4_sync(it);
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            bw_tmp[j] = ti_reg[j] * bw_tmp[j];
        }
        q4k_gdn_amd_quant_row4_16(it, bw_tmp, seg, smA + (size_t) r * Q4_GDN_TC_KSTR + col0, &scA[r]);
    }

    // Stage 4: Wk = (TI * diag(bw)) * K, Uv = (TI * diag(bv)) * V
    for (int mat = 0; mat < 2; ++mat) {
        if (mat == 1) {
            const int r    = tid >> 2;
            const int seg  = tid & 3;
            const int col0 = seg * 16;
            float     mv[16];
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                mv[j] = ti_reg[j] * bv_reg[j];
            }
            q4k_gdn_amd_quant_row4_16(it, mv, seg, smA + (size_t) r * Q4_GDN_TC_KSTR + col0, &scA[r]);
        }

        const float * xsrc = mat == 0 ? xk : xv;
        float *       ydst = mat == 0 ? Wk : Uv;
        for (int j0 = 0; j0 < S; j0 += 64) {
            const int j_lim = q4_min(64, S - j0);
            q4k_gdn_amd_stage_bt<NT>(it, xsrc + j0, cd, Cc, j_lim, smB, scB, smCol);
            q4_sync(it);

            q4_wmma_f8 d_hi[2] = {q4_wmma_f8{}, q4_wmma_f8{}};
            for (int ks = 0; ks < Cc; ks += 16) {
                const q4_wmma_frag ah = q4p_frag_str(smA, y0 + row, Q4_GDN_TC_KSTR, ks, hi);
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    const q4_wmma_frag bh = q4p_frag_str(smB, x0 + nt * 16 + row, Q4_GDN_TC_KSTR, ks, hi);
                    d_hi[nt]              = q4p_mma_fast(ah, bh, d_hi[nt]);
                }
            }
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                const int cc = x0 + nt * 16 + row;
                if (cc < j_lim) {
                    const float sc_c = scB[cc];
                    Q4_UNROLL
                    for (int i = 0; i < 8; ++i) {
                        const int rr = y0 + q4p_mma_row(i, hi);
                        if (rr < Cc) {
                            ydst[(size_t) rr * S + j0 + cc] = d_hi[nt][i] * scA[rr] * sc_c;
                        }
                    }
                }
            }
            q4_sync(it);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
    (void) chunk0;
#endif
}

template <int NT, int C, int TILE_S = 32>
Q4_DEV void q4k_gdn_wy_state_tc(const q4_item & it, unsigned char * lds, const q4a_gdn a, int chunk0, int nch) {
    static_assert(C == 64 && ((NT == 256 && TILE_S == 32) || (NT == 128 && TILE_S == 16)),
                  "q4k_gdn_wy_state_tc: (NT, C, TILE_S) must be (256, 64, 32) or (128, 64, 16)");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int U_STR   = TILE_S + 1;
    constexpr int U16_STR = TILE_S + 8;
    constexpr int NW_N    = TILE_S / 16;
    constexpr int R_PASS  = (C * 4) / NT;
    const int T = a.seq.step->T;
    if (T <= chunk0 * C) {
        return;
    }
    const int S      = a.S;
    const int j0     = it.bx() * TILE_S;
    const int JB_act = q4_min(TILE_S, S - j0);
    if (JB_act <= 0) {
        return;
    }
    const int h    = it.by();
    const int Hv   = a.Hv;
    const int kh   = h % a.Hk;
    const int kd   = q4a_gdn_kd(a);
    const int vd   = q4a_gdn_vd(a);
    const int cd   = q4a_gdn_cd(a);
    const int tid  = it.tid();
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int jm  = tid >> 3;         // row 0..TILE_S-1 of M_sub
    const int ic0 = (tid & 7) * 16;   // 16 cols of M_sub
    float *   M_h = q4a_gdn_ssm(a, a.seq.step->slot) + ((size_t) h * S + (size_t) j0) * S;
    float     m_reg[16];
    Q4_UNROLL
    for (int e = 0; e < 16; ++e) {
        m_reg[e] = (jm < JB_act && ic0 + e < S) ? M_h[(size_t) jm * S + ic0 + e] : 0.0f;
    }

    unsigned char * lp     = lds;
    float *         smU    = q4_lds_take<float>(lp, (size_t) C * (size_t) U_STR);
    float *         sm_eG  = q4_lds_take<float>(lp, C);
    float *         sm_dC  = q4_lds_take<float>(lp, C);
    float *         sm_scA = q4_lds_take<float>(lp, C);
    float *         sm_scB = q4_lds_take<float>(lp, 2u * C);  // up to 2 slabs * TILE_S rows for M, or 64 cols
    unsigned char * scr    = lp;

    const float scale    = 1.0f / q4_sqrtf((float) S);
    const int   nch_live = q4_min(nch, (T - chunk0 * C + C - 1) / C);

    for (int c_loc = 0; c_loc < nch_live; ++c_loc) {
        const int     c   = chunk0 + c_loc;
        const int     t0  = c * C;
        const int     Cc  = q4_min(C, T - t0);
        const float * blk = a.wy + ((uint64_t) c_loc * (uint64_t) Hv + (uint64_t) h) * q4a_gdn_wy_block(S);
        const float * Wk  = blk;
        const float * Uv  = blk + (size_t) C * S;
        const float * Wq  = blk + (size_t) 2 * C * S;
        const float * eG  = Wq + C * C;
        const float * dC  = eG + C;
        const float * xk  = a.x + (size_t) t0 * cd + kd + kh * S;
        const float * xq  = a.x + (size_t) t0 * cd + kh * S;

        if (tid < C) {
            sm_eG[tid] = tid < Cc ? eG[tid] : 0.0f;
            sm_dC[tid] = tid < Cc ? dC[tid] : 0.0f;
        }

        const int wm4 = (NW_N == 2) ? (warp >> 1) : warp;
        const int wn2 = (NW_N == 2) ? (warp & 1) : 0;
        const int y0  = wm4 * 16;
        const int x0  = wn2 * 16;

        // Quantize ALL of M_sub[TILE_S][S] ONCE per chunk into smM[TILE_S][136]x2!
        unsigned char * s1     = scr;
        uint16_t *      smM_hi = q4_lds_take<uint16_t>(s1, (size_t) TILE_S * Q4_GDN_TC_MSTR);
        uint16_t *      smM_lo = q4_lds_take<uint16_t>(s1, (size_t) TILE_S * Q4_GDN_TC_MSTR);
        uint16_t *      smX_hi = q4_lds_take<uint16_t>(s1, (size_t) C * Q4_GDN_TC_KSTR);
        uint16_t *      smX_lo = q4_lds_take<uint16_t>(s1, (size_t) C * Q4_GDN_TC_KSTR);

        {
            const int m_slab = (tid >> 2) & 1;  // 0 for cols 0..63, 1 for cols 64..127
            q4k_gdn_quant_row4_16(it, m_reg, tid & 3, smM_hi + (size_t) jm * Q4_GDN_TC_MSTR + ic0,
                                  smM_lo + (size_t) jm * Q4_GDN_TC_MSTR + ic0, &sm_scB[m_slab * TILE_S + jm]);
        }

        // Step 1a: Wk * M^T -> write smU = Uv - Wk*M^T (dead acc_wk before Step 1b -> much fewer regs!)
        {
            float acc_wk[2][4];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    acc_wk[nt][i] = 0.0f;
                }
            }
            for (int k0 = 0; k0 < S; k0 += 64) {
                const int ks_lim = q4_min(64, S - k0);
                const int seg    = tid & 3;
                const int col0   = seg * 16;
                Q4_UNROLL
                for (int rp = 0; rp < R_PASS; ++rp) {
                    const int r = (tid >> 2) + rp * (NT >> 2);
                    float     xv[16];
                    Q4_UNROLL
                    for (int m = 0; m < 16; ++m) {
                        xv[m] = (r < Cc && col0 + m < ks_lim) ? Wk[(size_t) r * S + k0 + col0 + m] : 0.0f;
                    }
                    q4k_gdn_quant_row4_16(it, xv, seg, smX_hi + (size_t) r * Q4_GDN_TC_KSTR + col0,
                                          smX_lo + (size_t) r * Q4_GDN_TC_KSTR + col0, &sm_scA[r]);
                }
                q4_sync(it);

                float    d_hi[2][4];
                uint32_t d_lo[2][2];
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    d_hi[nt][0] = 0.0f;
                    d_hi[nt][1] = 0.0f;
                    d_hi[nt][2] = 0.0f;
                    d_hi[nt][3] = 0.0f;
                    d_lo[nt][0] = 0u;
                    d_lo[nt][1] = 0u;
                }
                const int row_a = y0 + (lane & 15);
                const int col_a = (lane >> 4) * 8;
                const int row_b = x0 + ((lane >> 4) * 8) + (lane & 7);
                const int col_b = ((lane >> 3) & 1) * 8;
                for (int ks = 0; ks < ks_lim; ks += 16) {
                    uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
                    q4k_gdn_ldmatrix_x4(ah0, ah1, ah2, ah3, smX_hi + (size_t) row_a * Q4_GDN_TC_KSTR + ks + col_a);
                    q4k_gdn_ldmatrix_x4(bh0, bh1, bh2, bh3, smM_hi + (size_t) row_b * Q4_GDN_TC_MSTR + k0 + ks + col_b);
                    q4k_gdn_mma_f32(d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3], ah0, ah1, ah2, ah3, bh0, bh1, d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3]);
                    q4k_gdn_mma_f32(d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3], ah0, ah1, ah2, ah3, bh2, bh3, d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3]);

                    q4k_gdn_ldmatrix_x4(al0, al1, al2, al3, smX_lo + (size_t) row_a * Q4_GDN_TC_KSTR + ks + col_a);
                    q4k_gdn_ldmatrix_x4(bl0, bl1, bl2, bl3, smM_lo + (size_t) row_b * Q4_GDN_TC_MSTR + k0 + ks + col_b);
                    q4k_gdn_mma_f16(d_lo[0][0], d_lo[0][1], ah0, ah1, ah2, ah3, bl0, bl1, d_lo[0][0], d_lo[0][1]);
                    q4k_gdn_mma_f16(d_lo[1][0], d_lo[1][1], ah0, ah1, ah2, ah3, bl2, bl3, d_lo[1][0], d_lo[1][1]);
                    q4k_gdn_mma_f16(d_lo[0][0], d_lo[0][1], al0, al1, al2, al3, bh0, bh1, d_lo[0][0], d_lo[0][1]);
                    q4k_gdn_mma_f16(d_lo[1][0], d_lo[1][1], al0, al1, al2, al3, bh2, bh3, d_lo[1][0], d_lo[1][1]);
                }
                const int   r0  = y0 + (lane >> 2);
                const int   r1  = r0 + 8;
                const float sa0 = sm_scA[r0], sa1 = sm_scA[r1];
                const int   mb  = (k0 >> 6) * TILE_S;
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    const int   c0  = x0 + nt * 8 + (lane & 3) * 2;
                    const float sb0 = sm_scB[mb + c0], sb1 = sm_scB[mb + c0 + 1];
                    acc_wk[nt][0] = acc_wk[nt][0] + (d_hi[nt][0] + q4k_gdn_h2_lo(d_lo[nt][0]) * (1.0f / 2048.0f)) * sa0 * sb0;
                    acc_wk[nt][1] = acc_wk[nt][1] + (d_hi[nt][1] + q4k_gdn_h2_hi(d_lo[nt][0]) * (1.0f / 2048.0f)) * sa0 * sb1;
                    acc_wk[nt][2] = acc_wk[nt][2] + (d_hi[nt][2] + q4k_gdn_h2_lo(d_lo[nt][1]) * (1.0f / 2048.0f)) * sa1 * sb0;
                    acc_wk[nt][3] = acc_wk[nt][3] + (d_hi[nt][3] + q4k_gdn_h2_hi(d_lo[nt][1]) * (1.0f / 2048.0f)) * sa1 * sb1;
                }
                q4_sync(it);
            }
            const int r0 = y0 + (lane >> 2);
            const int r1 = r0 + 8;
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                const int c0              = x0 + nt * 8 + (lane & 3) * 2;
                smU[r0 * U_STR + c0]      = (r0 < Cc && c0 < JB_act ? Uv[(size_t) r0 * S + j0 + c0] : 0.0f) - acc_wk[nt][0];
                smU[r0 * U_STR + c0 + 1]  = (r0 < Cc && c0 + 1 < JB_act ? Uv[(size_t) r0 * S + j0 + c0 + 1] : 0.0f) - acc_wk[nt][1];
                smU[r1 * U_STR + c0]      = (r1 < Cc && c0 < JB_act ? Uv[(size_t) r1 * S + j0 + c0] : 0.0f) - acc_wk[nt][2];
                smU[r1 * U_STR + c0 + 1]  = (r1 < Cc && c0 + 1 < JB_act ? Uv[(size_t) r1 * S + j0 + c0 + 1] : 0.0f) - acc_wk[nt][3];
            }
        }

        // Step 1b: acc_o = eG * (Q * M^T), reusing smM in SMEM without re-quantizing M
        float acc_o[2][4];
        {
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    acc_o[nt][i] = 0.0f;
                }
            }
            for (int k0 = 0; k0 < S; k0 += 64) {
                const int ks_lim = q4_min(64, S - k0);
                const int seg    = tid & 3;
                const int col0   = seg * 16;
                Q4_UNROLL
                for (int rp = 0; rp < R_PASS; ++rp) {
                    const int r = (tid >> 2) + rp * (NT >> 2);
                    float     xv[16];
                    Q4_UNROLL
                    for (int m = 0; m < 16; ++m) {
                        xv[m] = (r < Cc && col0 + m < ks_lim) ? xq[(size_t) r * cd + k0 + col0 + m] : 0.0f;
                    }
                    q4k_gdn_quant_row4_16(it, xv, seg, smX_hi + (size_t) r * Q4_GDN_TC_KSTR + col0,
                                          smX_lo + (size_t) r * Q4_GDN_TC_KSTR + col0, &sm_scA[r]);
                }
                q4_sync(it);

                float    d_hi[2][4];
                uint32_t d_lo[2][2];
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    d_hi[nt][0] = 0.0f;
                    d_hi[nt][1] = 0.0f;
                    d_hi[nt][2] = 0.0f;
                    d_hi[nt][3] = 0.0f;
                    d_lo[nt][0] = 0u;
                    d_lo[nt][1] = 0u;
                }
                const int row_a = y0 + (lane & 15);
                const int col_a = (lane >> 4) * 8;
                const int row_b = x0 + ((lane >> 4) * 8) + (lane & 7);
                const int col_b = ((lane >> 3) & 1) * 8;
                for (int ks = 0; ks < ks_lim; ks += 16) {
                    uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
                    q4k_gdn_ldmatrix_x4(ah0, ah1, ah2, ah3, smX_hi + (size_t) row_a * Q4_GDN_TC_KSTR + ks + col_a);
                    q4k_gdn_ldmatrix_x4(bh0, bh1, bh2, bh3, smM_hi + (size_t) row_b * Q4_GDN_TC_MSTR + k0 + ks + col_b);
                    q4k_gdn_mma_f32(d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3], ah0, ah1, ah2, ah3, bh0, bh1, d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3]);
                    q4k_gdn_mma_f32(d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3], ah0, ah1, ah2, ah3, bh2, bh3, d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3]);

                    q4k_gdn_ldmatrix_x4(al0, al1, al2, al3, smX_lo + (size_t) row_a * Q4_GDN_TC_KSTR + ks + col_a);
                    q4k_gdn_ldmatrix_x4(bl0, bl1, bl2, bl3, smM_lo + (size_t) row_b * Q4_GDN_TC_MSTR + k0 + ks + col_b);
                    q4k_gdn_mma_f16(d_lo[0][0], d_lo[0][1], ah0, ah1, ah2, ah3, bl0, bl1, d_lo[0][0], d_lo[0][1]);
                    q4k_gdn_mma_f16(d_lo[1][0], d_lo[1][1], ah0, ah1, ah2, ah3, bl2, bl3, d_lo[1][0], d_lo[1][1]);
                    q4k_gdn_mma_f16(d_lo[0][0], d_lo[0][1], al0, al1, al2, al3, bh0, bh1, d_lo[0][0], d_lo[0][1]);
                    q4k_gdn_mma_f16(d_lo[1][0], d_lo[1][1], al0, al1, al2, al3, bh2, bh3, d_lo[1][0], d_lo[1][1]);
                }
                const int   r0  = y0 + (lane >> 2);
                const int   r1  = r0 + 8;
                const float sa0 = sm_scA[r0], sa1 = sm_scA[r1];
                const int   mb  = (k0 >> 6) * TILE_S;
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    const int   c0  = x0 + nt * 8 + (lane & 3) * 2;
                    const float sb0 = sm_scB[mb + c0], sb1 = sm_scB[mb + c0 + 1];
                    acc_o[nt][0] = acc_o[nt][0] + (d_hi[nt][0] + q4k_gdn_h2_lo(d_lo[nt][0]) * (1.0f / 2048.0f)) * sa0 * sb0;
                    acc_o[nt][1] = acc_o[nt][1] + (d_hi[nt][1] + q4k_gdn_h2_hi(d_lo[nt][0]) * (1.0f / 2048.0f)) * sa0 * sb1;
                    acc_o[nt][2] = acc_o[nt][2] + (d_hi[nt][2] + q4k_gdn_h2_lo(d_lo[nt][1]) * (1.0f / 2048.0f)) * sa1 * sb0;
                    acc_o[nt][3] = acc_o[nt][3] + (d_hi[nt][3] + q4k_gdn_h2_hi(d_lo[nt][1]) * (1.0f / 2048.0f)) * sa1 * sb1;
                }
                q4_sync(it);
            }
            const int   r0  = y0 + (lane >> 2);
            const int   r1  = r0 + 8;
            const float eg0 = sm_eG[r0], eg1 = sm_eG[r1];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                acc_o[nt][0] = acc_o[nt][0] * eg0;
                acc_o[nt][1] = acc_o[nt][1] * eg0;
                acc_o[nt][2] = acc_o[nt][2] * eg1;
                acc_o[nt][3] = acc_o[nt][3] * eg1;
            }
        }

        // Step 2: acc_o += Wq[64][64] * smU[64][TILE_S] -> write a.o
        {
            unsigned char * s2      = scr;
            uint16_t *      smWq_hi = q4_lds_take<uint16_t>(s2, (size_t) C * Q4_GDN_TC_KSTR);
            uint16_t *      smWq_lo = q4_lds_take<uint16_t>(s2, (size_t) C * Q4_GDN_TC_KSTR);
            uint16_t *      smU_hi  = q4_lds_take<uint16_t>(s2, (size_t) C * (size_t) U16_STR);
            uint16_t *      smU_lo  = q4_lds_take<uint16_t>(s2, (size_t) C * (size_t) U16_STR);

            {
                const int seg  = tid & 3;
                const int col0 = seg * 16;
                Q4_UNROLL
                for (int rp = 0; rp < R_PASS; ++rp) {
                    const int r = (tid >> 2) + rp * (NT >> 2);
                    float     wv[16];
                    Q4_UNROLL
                    for (int m = 0; m < 16; ++m) {
                        wv[m] = r < Cc && col0 + m < Cc ? Wq[(size_t) r * C + col0 + m] : 0.0f;
                    }
                    q4k_gdn_quant_row4_16(it, wv, seg, smWq_hi + (size_t) r * Q4_GDN_TC_KSTR + col0,
                                          smWq_lo + (size_t) r * Q4_GDN_TC_KSTR + col0, &sm_scA[r]);
                }
            }
            {
                const int j   = tid >> 3;
                const int seg = tid & 7;
                const int s0  = seg * 8;
                float     uv[8];
                float     amax = 0.0f;
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) {
                    const float v = (s0 + m < Cc && j < JB_act) ? smU[(s0 + m) * U_STR + j] : 0.0f;
                    uv[m]         = v;
                    amax          = fmaxf(amax, fabsf(v));
                }
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 1));
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 2));
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 4));
                const int   e      = q4k_gdn_expo(amax);
                const float sc_inv = q4k_gdn_pow2(-e);
                if (seg == 0) {
                    sm_scB[j] = q4k_gdn_pow2(e);
                }
                __half * uh = reinterpret_cast<__half *>(smU_hi);
                __half * ul = reinterpret_cast<__half *>(smU_lo);
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) {
                    const int    s       = s0 + m;
                    const float  v       = uv[m] * sc_inv;
                    const __half h0      = __float2half_rn(v);
                    uh[s * U16_STR + j]  = h0;
                    ul[s * U16_STR + j]  = __float2half_rn((v - __half2float(h0)) * 2048.0f);
                }
            }
            q4_sync(it);

            float    d_hi[2][4];
            uint32_t d_lo[2][2];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                d_hi[nt][0] = 0.0f;
                d_hi[nt][1] = 0.0f;
                d_hi[nt][2] = 0.0f;
                d_hi[nt][3] = 0.0f;
                d_lo[nt][0] = 0u;
                d_lo[nt][1] = 0u;
            }
            const int row_a  = y0 + (lane & 15);
            const int col_a  = (lane >> 4) * 8;
            const int row_b  = lane & 15;
            const int col_b0 = x0 + (lane >> 4) * 8;
            for (int ks = 0; ks < Cc; ks += 16) {
                uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
                q4k_gdn_ldmatrix_x4(ah0, ah1, ah2, ah3, smWq_hi + (size_t) row_a * Q4_GDN_TC_KSTR + ks + col_a);
                q4k_gdn_ldmatrix_x4_trans(bh0, bh1, bh2, bh3, smU_hi + (size_t) (ks + row_b) * (size_t) U16_STR + col_b0);
                q4k_gdn_mma_f32(d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3], ah0, ah1, ah2, ah3, bh0, bh1, d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3]);
                q4k_gdn_mma_f32(d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3], ah0, ah1, ah2, ah3, bh2, bh3, d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3]);

                q4k_gdn_ldmatrix_x4(al0, al1, al2, al3, smWq_lo + (size_t) row_a * Q4_GDN_TC_KSTR + ks + col_a);
                q4k_gdn_ldmatrix_x4_trans(bl0, bl1, bl2, bl3, smU_lo + (size_t) (ks + row_b) * (size_t) U16_STR + col_b0);
                q4k_gdn_mma_f16(d_lo[0][0], d_lo[0][1], ah0, ah1, ah2, ah3, bl0, bl1, d_lo[0][0], d_lo[0][1]);
                q4k_gdn_mma_f16(d_lo[1][0], d_lo[1][1], ah0, ah1, ah2, ah3, bl2, bl3, d_lo[1][0], d_lo[1][1]);
                q4k_gdn_mma_f16(d_lo[0][0], d_lo[0][1], al0, al1, al2, al3, bh0, bh1, d_lo[0][0], d_lo[0][1]);
                q4k_gdn_mma_f16(d_lo[1][0], d_lo[1][1], al0, al1, al2, al3, bh2, bh3, d_lo[1][0], d_lo[1][1]);
            }

            const int   r0  = y0 + (lane >> 2);
            const int   r1  = r0 + 8;
            const float sa0 = sm_scA[r0], sa1 = sm_scA[r1];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                const int   c0  = x0 + nt * 8 + (lane & 3) * 2;
                const float sb0 = sm_scB[c0], sb1 = sm_scB[c0 + 1];
                const float l00 = q4k_gdn_h2_lo(d_lo[nt][0]) * (1.0f / 2048.0f);
                const float l01 = q4k_gdn_h2_hi(d_lo[nt][0]) * (1.0f / 2048.0f);
                const float l10 = q4k_gdn_h2_lo(d_lo[nt][1]) * (1.0f / 2048.0f);
                const float l11 = q4k_gdn_h2_hi(d_lo[nt][1]) * (1.0f / 2048.0f);
                if (c0 + 1 < JB_act) {
                    if (r0 < Cc) {
                        *reinterpret_cast<float2 *>(a.o + (size_t) (t0 + r0) * (size_t) vd + (size_t) (h * S + j0 + c0)) =
                            make_float2(scale * (acc_o[nt][0] + (d_hi[nt][0] + l00) * sa0 * sb0),
                                        scale * (acc_o[nt][1] + (d_hi[nt][1] + l01) * sa0 * sb1));
                    }
                    if (r1 < Cc) {
                        *reinterpret_cast<float2 *>(a.o + (size_t) (t0 + r1) * (size_t) vd + (size_t) (h * S + j0 + c0)) =
                            make_float2(scale * (acc_o[nt][2] + (d_hi[nt][2] + l10) * sa1 * sb0),
                                        scale * (acc_o[nt][3] + (d_hi[nt][3] + l11) * sa1 * sb1));
                    }
                } else if (c0 < JB_act) {
                    if (r0 < Cc) {
                        a.o[(size_t) (t0 + r0) * (size_t) vd + (size_t) (h * S + j0 + c0)] =
                            scale * (acc_o[nt][0] + (d_hi[nt][0] + l00) * sa0 * sb0);
                    }
                    if (r1 < Cc) {
                        a.o[(size_t) (t0 + r1) * (size_t) vd + (size_t) (h * S + j0 + c0)] =
                            scale * (acc_o[nt][2] + (d_hi[nt][2] + l10) * sa1 * sb0);
                    }
                }
            }
            q4_sync(it);
        }

        // Step 3: M_sub = eG[Cc - 1] * M_sub + (dC * u)^T * K
        {
            const float egl = sm_eG[Cc - 1];
            Q4_UNROLL
            for (int e = 0; e < 16; ++e) {
                m_reg[e] = m_reg[e] * egl;
            }

            unsigned char * s3      = scr;
            uint16_t *      smUt_hi = q4_lds_take<uint16_t>(s3, (size_t) TILE_S * Q4_GDN_TC_KSTR);
            uint16_t *      smUt_lo = q4_lds_take<uint16_t>(s3, (size_t) TILE_S * Q4_GDN_TC_KSTR);
            uint16_t *      smK_hi  = q4_lds_take<uint16_t>(s3, (size_t) C * Q4_GDN_TC_KSTR);
            uint16_t *      smK_lo  = q4_lds_take<uint16_t>(s3, (size_t) C * Q4_GDN_TC_KSTR);
            float *         smCol   = q4_lds_take<float>(s3, (size_t) (NT / 32) * (size_t) C);

            {
                const int j   = tid >> 3;
                const int seg = tid & 7;
                const int s0  = seg * 8;
                float     usv[8];
                float     amax = 0.0f;
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) {
                    const int   s = s0 + m;
                    const float v = (s < Cc && j < JB_act) ? sm_dC[s] * smU[s * U_STR + j] : 0.0f;
                    usv[m]        = v;
                    amax          = fmaxf(amax, fabsf(v));
                }
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 1));
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 2));
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 4));
                const int   e      = q4k_gdn_expo(amax);
                const float sc_inv = q4k_gdn_pow2(-e);
                if (seg == 0) {
                    sm_scA[j] = q4k_gdn_pow2(e);
                }
                __half2 * uh2 = reinterpret_cast<__half2 *>(smUt_hi + (size_t) j * Q4_GDN_TC_KSTR + s0);
                __half2 * ul2 = reinterpret_cast<__half2 *>(smUt_lo + (size_t) j * Q4_GDN_TC_KSTR + s0);
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    const float  v0 = usv[2 * m] * sc_inv;
                    const float  v1 = usv[2 * m + 1] * sc_inv;
                    const __half h0 = __float2half_rn(v0);
                    const __half h1 = __float2half_rn(v1);
                    uh2[m]          = __halves2half2(h0, h1);
                    ul2[m]          = __floats2half2_rn((v0 - __half2float(h0)) * 2048.0f,
                                                        (v1 - __half2float(h1)) * 2048.0f);
                }
            }

            const int y0m = (TILE_S == 32) ? ((warp >> 2) * 16) : 0;
            const int x0i = (warp & 3) * 16;

            for (int k0 = 0; k0 < S; k0 += 64) {
                const int j_lim = q4_min(64, S - k0);
                q4k_gdn_stage_b_col<NT>(it, xk + k0, cd, Cc, j_lim, smK_hi, smK_lo, sm_scB, smCol);
                q4_sync(it);

                float    d_hi[2][4];
                uint32_t d_lo[2][2];
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    d_hi[nt][0] = 0.0f;
                    d_hi[nt][1] = 0.0f;
                    d_hi[nt][2] = 0.0f;
                    d_hi[nt][3] = 0.0f;
                    d_lo[nt][0] = 0u;
                    d_lo[nt][1] = 0u;
                }
                const int row_a  = y0m + (lane & 15);
                const int col_a  = (lane >> 4) * 8;
                const int row_b  = lane & 15;
                const int col_b0 = x0i + (lane >> 4) * 8;
                for (int ks = 0; ks < Cc; ks += 16) {
                    uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3, bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
                    q4k_gdn_ldmatrix_x4(ah0, ah1, ah2, ah3, smUt_hi + (size_t) row_a * Q4_GDN_TC_KSTR + ks + col_a);
                    q4k_gdn_ldmatrix_x4_trans(bh0, bh1, bh2, bh3, smK_hi + (size_t) (ks + row_b) * Q4_GDN_TC_KSTR + col_b0);
                    q4k_gdn_mma_f32(d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3], ah0, ah1, ah2, ah3, bh0, bh1, d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3]);
                    q4k_gdn_mma_f32(d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3], ah0, ah1, ah2, ah3, bh2, bh3, d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3]);

                    q4k_gdn_ldmatrix_x4(al0, al1, al2, al3, smUt_lo + (size_t) row_a * Q4_GDN_TC_KSTR + ks + col_a);
                    q4k_gdn_ldmatrix_x4_trans(bl0, bl1, bl2, bl3, smK_lo + (size_t) (ks + row_b) * Q4_GDN_TC_KSTR + col_b0);
                    q4k_gdn_mma_f16(d_lo[0][0], d_lo[0][1], ah0, ah1, ah2, ah3, bl0, bl1, d_lo[0][0], d_lo[0][1]);
                    q4k_gdn_mma_f16(d_lo[1][0], d_lo[1][1], ah0, ah1, ah2, ah3, bl2, bl3, d_lo[1][0], d_lo[1][1]);
                    q4k_gdn_mma_f16(d_lo[0][0], d_lo[0][1], al0, al1, al2, al3, bh0, bh1, d_lo[0][0], d_lo[0][1]);
                    q4k_gdn_mma_f16(d_lo[1][0], d_lo[1][1], al0, al1, al2, al3, bh2, bh3, d_lo[1][0], d_lo[1][1]);
                }
                q4_sync(it);

                float *     smDm = reinterpret_cast<float *>(smK_hi);
                const int   r0   = y0m + (lane >> 2);
                const int   r1   = r0 + 8;
                const float sa0  = sm_scA[r0], sa1 = sm_scA[r1];
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    const int   c0  = x0i + nt * 8 + (lane & 3) * 2;
                    const float sb0 = sm_scB[c0], sb1 = sm_scB[c0 + 1];
                    smDm[r0 * 65 + c0]     = (d_hi[nt][0] + q4k_gdn_h2_lo(d_lo[nt][0]) * (1.0f / 2048.0f)) * sa0 * sb0;
                    smDm[r0 * 65 + c0 + 1] = (d_hi[nt][1] + q4k_gdn_h2_hi(d_lo[nt][0]) * (1.0f / 2048.0f)) * sa0 * sb1;
                    smDm[r1 * 65 + c0]     = (d_hi[nt][2] + q4k_gdn_h2_lo(d_lo[nt][1]) * (1.0f / 2048.0f)) * sa1 * sb0;
                    smDm[r1 * 65 + c0 + 1] = (d_hi[nt][3] + q4k_gdn_h2_hi(d_lo[nt][1]) * (1.0f / 2048.0f)) * sa1 * sb1;
                }
                q4_sync(it);

                if (((tid >> 2) & 1) == (k0 >> 6)) {
                    const int c_loc_base = (tid & 3) * 16;
                    Q4_UNROLL
                    for (int e = 0; e < 16; ++e) {
                        m_reg[e] = m_reg[e] + smDm[jm * 65 + c_loc_base + e];
                    }
                }
                q4_sync(it);
            }
        }
    }

    if (jm < JB_act) {
        Q4_UNROLL
        for (int e = 0; e < 16; ++e) {
            if (ic0 + e < S) {
                M_h[(size_t) jm * S + ic0 + e] = m_reg[e];
            }
        }
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    constexpr int U_STR  = TILE_S + 1;
    constexpr int NW_N   = TILE_S / 16;
    constexpr int R_PASS = (C * 4) / NT;
    const int T = a.seq.step->T;
    if (T <= chunk0 * C) {
        return;
    }
    const int S      = a.S;
    const int j0     = it.bx() * TILE_S;
    const int JB_act = q4_min(TILE_S, S - j0);
    if (JB_act <= 0) {
        return;
    }
    const int h    = it.by();
    const int Hv   = a.Hv;
    const int kh   = h % a.Hk;
    const int kd   = q4a_gdn_kd(a);
    const int vd   = q4a_gdn_vd(a);
    const int cd   = q4a_gdn_cd(a);
    const int tid  = it.tid();
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int jm  = tid >> 3;
    const int ic0 = (tid & 7) * 16;
    float *   M_h = q4a_gdn_ssm(a, a.seq.step->slot) + ((size_t) h * S + (size_t) j0) * S;
    float     m_reg[16];
    Q4_UNROLL
    for (int e = 0; e < 16; ++e) {
        m_reg[e] = (jm < JB_act && ic0 + e < S) ? M_h[(size_t) jm * S + ic0 + e] : 0.0f;
    }

    constexpr size_t SM_U_F = (size_t) C * (size_t) U_STR;
    constexpr size_t PERM_B = ((SM_U_F + 5u * (size_t) C) * sizeof(float) + 63u) & ~(size_t) 63u;
    float *          smU    = reinterpret_cast<float *>(lds);
    float *          sm_eG  = smU + SM_U_F;
    float *          sm_dC  = sm_eG + C;
    float *          sm_scA = sm_dC + C;
    float *          sm_scB = sm_scA + C;
    unsigned char *  scr    = lds + PERM_B;

    const float scale    = 1.0f / q4_sqrtf((float) S);
    const int   nch_live = q4_min(nch, (T - chunk0 * C + C - 1) / C);
    const int   w_m      = (NW_N == 2) ? (warp >> 1) : warp;
    const int   w_n      = (NW_N == 2) ? (warp & 1) : 0;
    const int   y0       = w_m * 16;
    const int   x0       = w_n * 16;
    const int   r0       = y0 + (lane & 1) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int   r2       = r0 + 2;
    const int   c0       = x0 + ((lane & 2) ? 2 : 0) + ((lane & 8) ? 8 : 0);

    for (int c_loc = 0; c_loc < nch_live; ++c_loc) {
        const int     c   = chunk0 + c_loc;
        const int     t0  = c * C;
        const int     Cc  = q4_min(C, T - t0);
        const float * blk = a.wy + ((uint64_t) c_loc * (uint64_t) Hv + (uint64_t) h) * q4a_gdn_wy_block(S);
        const float * Wk  = blk;
        const float * Uv  = blk + (size_t) C * S;
        const float * Wq  = blk + (size_t) 2 * C * S;
        const float * eG  = Wq + C * C;
        const float * dC  = eG + C;
        const float * xk  = a.x + (size_t) t0 * cd + kd + kh * S;
        const float * xq  = a.x + (size_t) t0 * cd + kh * S;

        if (tid < C) {
            sm_eG[tid] = tid < Cc ? eG[tid] : 0.0f;
            sm_dC[tid] = tid < Cc ? dC[tid] : 0.0f;
        }

        float acc_o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        // Step 1: stage M_sub [TILE_S][S] into scaled FP16, compute u = Uv - Wk * M^T and acc_o = eG * (Q * M^T)
        {
            constexpr size_t SM_M_H = (size_t) TILE_S * Q4_GDN_TC_MSTR;
            uint16_t *       smM    = reinterpret_cast<uint16_t *>(scr);
            uint16_t *       smX    = smM + SM_M_H;

            const int slab = (tid >> 2) & 1;
            const int seg  = tid & 3;
            q4k_gdn_v70_quant_row4_16(it, m_reg, seg, smM + (size_t) jm * Q4_GDN_TC_MSTR + ic0,
                                      &sm_scB[slab * TILE_S + jm]);

            float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int k0 = 0; k0 < S; k0 += 64) {
                const int ks_lim = q4_min(64, S - k0);
                const int s4     = tid & 3;
                const int col0   = s4 * 16;
                Q4_UNROLL
                for (int rp = 0; rp < R_PASS; ++rp) {
                    const int r = (tid >> 2) + rp * (NT >> 2);
                    float     xv[16];
                    if (r < Cc && col0 + 16 <= ks_lim) {
                        const float4 * p4 = reinterpret_cast<const float4 *>(Wk + (size_t) r * S + k0 + col0);
                        Q4_UNROLL
                        for (int m = 0; m < 4; ++m) {
                            const float4 f = p4[m];
                            xv[4 * m + 0]  = f.x;
                            xv[4 * m + 1]  = f.y;
                            xv[4 * m + 2]  = f.z;
                            xv[4 * m + 3]  = f.w;
                        }
                    } else {
                        Q4_UNROLL
                        for (int m = 0; m < 16; ++m) {
                            xv[m] = (r < Cc && col0 + m < ks_lim) ? Wk[(size_t) r * S + k0 + col0 + m] : 0.0f;
                        }
                    }
                    q4k_gdn_v70_quant_row4_16(it, xv, s4, smX + (size_t) r * Q4_GDN_TC_KSTR + col0, &sm_scA[r]);
                }
                q4_sync(it);

                float d_hi[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int ks = 0; ks < ks_lim; ks += 16) {
                    q4k_gdn_v70_mma16(d_hi, smX, Q4_GDN_TC_KSTR, y0, ks, smM, Q4_GDN_TC_MSTR, x0, k0 + ks, lane);
                }
                const int   mb  = (k0 >> 6) * TILE_S;
                const float sa0 = sm_scA[r0], sa2 = sm_scA[r2];
                const float sb0 = sm_scB[mb + c0], sb1 = sm_scB[mb + c0 + 1];
                const float sb4 = sm_scB[mb + c0 + 4], sb5 = sm_scB[mb + c0 + 5];
                acc_u[0] += d_hi[0] * sa0 * sb0;
                acc_u[1] += d_hi[1] * sa0 * sb1;
                acc_u[2] += d_hi[2] * sa2 * sb0;
                acc_u[3] += d_hi[3] * sa2 * sb1;
                acc_u[4] += d_hi[4] * sa0 * sb4;
                acc_u[5] += d_hi[5] * sa0 * sb5;
                acc_u[6] += d_hi[6] * sa2 * sb4;
                acc_u[7] += d_hi[7] * sa2 * sb5;
                q4_sync(it);
            }

            {
                const int   cols[4] = {c0, c0 + 1, c0 + 4, c0 + 5};
                const float u0[4]   = {acc_u[0], acc_u[1], acc_u[4], acc_u[5]};
                const float u2[4]   = {acc_u[2], acc_u[3], acc_u[6], acc_u[7]};
                Q4_UNROLL
                for (int q = 0; q < 4; ++q) {
                    const int cc = cols[q];
                    smU[r0 * U_STR + cc] = (r0 < Cc && cc < JB_act) ? (Uv[(size_t) r0 * S + j0 + cc] - u0[q]) : 0.0f;
                    smU[r2 * U_STR + cc] = (r2 < Cc && cc < JB_act) ? (Uv[(size_t) r2 * S + j0 + cc] - u2[q]) : 0.0f;
                }
            }

            for (int k0 = 0; k0 < S; k0 += 64) {
                const int ks_lim = q4_min(64, S - k0);
                const int s4     = tid & 3;
                const int col0   = s4 * 16;
                Q4_UNROLL
                for (int rp = 0; rp < R_PASS; ++rp) {
                    const int r = (tid >> 2) + rp * (NT >> 2);
                    float     xv[16];
                    if (r < Cc && col0 + 16 <= ks_lim) {
                        const float4 * p4 = reinterpret_cast<const float4 *>(xq + (size_t) r * cd + k0 + col0);
                        Q4_UNROLL
                        for (int m = 0; m < 4; ++m) {
                            const float4 f = p4[m];
                            xv[4 * m + 0]  = f.x;
                            xv[4 * m + 1]  = f.y;
                            xv[4 * m + 2]  = f.z;
                            xv[4 * m + 3]  = f.w;
                        }
                    } else {
                        Q4_UNROLL
                        for (int m = 0; m < 16; ++m) {
                            xv[m] = (r < Cc && col0 + m < ks_lim) ? xq[(size_t) r * cd + k0 + col0 + m] : 0.0f;
                        }
                    }
                    q4k_gdn_v70_quant_row4_16(it, xv, s4, smX + (size_t) r * Q4_GDN_TC_KSTR + col0, &sm_scA[r]);
                }
                q4_sync(it);

                float d_hi[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int ks = 0; ks < ks_lim; ks += 16) {
                    q4k_gdn_v70_mma16(d_hi, smX, Q4_GDN_TC_KSTR, y0, ks, smM, Q4_GDN_TC_MSTR, x0, k0 + ks, lane);
                }
                const int   mb  = (k0 >> 6) * TILE_S;
                const float sa0 = sm_scA[r0], sa2 = sm_scA[r2];
                const float sb0 = sm_scB[mb + c0], sb1 = sm_scB[mb + c0 + 1];
                const float sb4 = sm_scB[mb + c0 + 4], sb5 = sm_scB[mb + c0 + 5];
                acc_o[0] += d_hi[0] * sa0 * sb0;
                acc_o[1] += d_hi[1] * sa0 * sb1;
                acc_o[2] += d_hi[2] * sa2 * sb0;
                acc_o[3] += d_hi[3] * sa2 * sb1;
                acc_o[4] += d_hi[4] * sa0 * sb4;
                acc_o[5] += d_hi[5] * sa0 * sb5;
                acc_o[6] += d_hi[6] * sa2 * sb4;
                acc_o[7] += d_hi[7] * sa2 * sb5;
                q4_sync(it);
            }
            const float eg0 = sm_eG[r0], eg2 = sm_eG[r2];
            acc_o[0] *= eg0;
            acc_o[1] *= eg0;
            acc_o[4] *= eg0;
            acc_o[5] *= eg0;
            acc_o[2] *= eg2;
            acc_o[3] *= eg2;
            acc_o[6] *= eg2;
            acc_o[7] *= eg2;
        }

        // Step 2: o = scale * (acc_o + Wq[64][64] * smU[64][TILE_S])
        {
            constexpr size_t SM_W_H = (size_t) C * Q4_GDN_TC_KSTR;
            uint16_t *       smWq   = reinterpret_cast<uint16_t *>(scr);
            uint16_t *       smUt   = smWq + SM_W_H;

            {
                const int s4   = tid & 3;
                const int col0 = s4 * 16;
                Q4_UNROLL
                for (int rp = 0; rp < R_PASS; ++rp) {
                    const int r = (tid >> 2) + rp * (NT >> 2);
                    float     wv[16];
                    if (r < Cc && col0 + 16 <= Cc) {
                        const float4 * p4 = reinterpret_cast<const float4 *>(Wq + (size_t) r * C + col0);
                        Q4_UNROLL
                        for (int m = 0; m < 4; ++m) {
                            const float4 f = p4[m];
                            wv[4 * m + 0]  = f.x;
                            wv[4 * m + 1]  = f.y;
                            wv[4 * m + 2]  = f.z;
                            wv[4 * m + 3]  = f.w;
                        }
                    } else {
                        Q4_UNROLL
                        for (int m = 0; m < 16; ++m) {
                            wv[m] = (r < Cc && col0 + m < Cc) ? Wq[(size_t) r * C + col0 + m] : 0.0f;
                        }
                    }
                    q4k_gdn_v70_quant_row4_16(it, wv, s4, smWq + (size_t) r * Q4_GDN_TC_KSTR + col0, &sm_scA[r]);
                }
            }
            {
                const int j   = tid >> 3;
                const int seg = tid & 7;
                const int s0  = seg * 8;
                float     uv[8];
                float     amax = 0.0f;
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) {
                    const float v = (s0 + m < Cc && j < JB_act) ? smU[(s0 + m) * U_STR + j] : 0.0f;
                    uv[m]         = v;
                    amax          = fmaxf(amax, fabsf(v));
                }
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 1));
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 2));
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 4));
                const int   e      = q4k_gdn_expo(amax);
                const float sc_inv = q4k_gdn_pow2(-e);
                if (seg == 0) {
                    sm_scB[j] = q4k_gdn_pow2(e);
                }
                uint32_t * oh = reinterpret_cast<uint32_t *>(smUt + (size_t) j * Q4_GDN_TC_KSTR + s0);
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    oh[m] = q4k_gdn_v70_pack_h2(uv[2 * m] * sc_inv, uv[2 * m + 1] * sc_inv);
                }
            }
            q4_sync(it);

            float d_hi[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int ks = 0; ks < Cc; ks += 16) {
                q4k_gdn_v70_mma16(d_hi, smWq, Q4_GDN_TC_KSTR, y0, ks, smUt, Q4_GDN_TC_KSTR, x0, ks, lane);
            }

            const float sa0     = sm_scA[r0], sa2 = sm_scA[r2];
            const int   cols[4] = {c0, c0 + 1, c0 + 4, c0 + 5};
            const float o0[4]   = {acc_o[0], acc_o[1], acc_o[4], acc_o[5]};
            const float o2[4]   = {acc_o[2], acc_o[3], acc_o[6], acc_o[7]};
            const float d0[4]   = {d_hi[0], d_hi[1], d_hi[4], d_hi[5]};
            const float d2[4]   = {d_hi[2], d_hi[3], d_hi[6], d_hi[7]};
            Q4_UNROLL
            for (int q = 0; q < 4; ++q) {
                const int cc = cols[q];
                if (cc < JB_act) {
                    const float sb = sm_scB[cc];
                    if (r0 < Cc) {
                        a.o[(size_t) (t0 + r0) * (size_t) vd + (size_t) (h * S + j0 + cc)] =
                            scale * (o0[q] + d0[q] * sa0 * sb);
                    }
                    if (r2 < Cc) {
                        a.o[(size_t) (t0 + r2) * (size_t) vd + (size_t) (h * S + j0 + cc)] =
                            scale * (o2[q] + d2[q] * sa2 * sb);
                    }
                }
            }
            q4_sync(it);
        }

        // Step 3: M_sub = eG[Cc - 1] * M_sub + (dC * u)^T * K
        {
            const float egl = sm_eG[Cc - 1];
            Q4_UNROLL
            for (int e = 0; e < 16; ++e) {
                m_reg[e] = m_reg[e] * egl;
            }

            constexpr size_t SM_UT_H = (size_t) TILE_S * Q4_GDN_TC_KSTR;
            constexpr size_t SM_K_H  = (size_t) C * Q4_GDN_TC_KSTR;
            uint16_t *       smUt    = reinterpret_cast<uint16_t *>(scr);
            uint16_t *       smK     = smUt + SM_UT_H;
            float *          smCol   = reinterpret_cast<float *>(smK + SM_K_H);

            {
                const int j   = tid >> 3;
                const int seg = tid & 7;
                const int s0  = seg * 8;
                float     usv[8];
                float     amax = 0.0f;
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) {
                    const int   s = s0 + m;
                    const float v = (s < Cc && j < JB_act) ? sm_dC[s] * smU[s * U_STR + j] : 0.0f;
                    usv[m]        = v;
                    amax          = fmaxf(amax, fabsf(v));
                }
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 1));
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 2));
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 4));
                const int   e      = q4k_gdn_expo(amax);
                const float sc_inv = q4k_gdn_pow2(-e);
                if (seg == 0) {
                    sm_scA[j] = q4k_gdn_pow2(e);
                }
                uint32_t * oh = reinterpret_cast<uint32_t *>(smUt + (size_t) j * Q4_GDN_TC_KSTR + s0);
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    oh[m] = q4k_gdn_v70_pack_h2(usv[2 * m] * sc_inv, usv[2 * m + 1] * sc_inv);
                }
            }

            const int y0m = (TILE_S == 32) ? ((warp >> 2) * 16) : 0;
            const int x0i = (warp & 3) * 16;
            const int rm0 = y0m + (lane & 1) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
            const int rm2 = rm0 + 2;
            const int cm0 = x0i + ((lane & 2) ? 2 : 0) + ((lane & 8) ? 8 : 0);

            for (int k0 = 0; k0 < S; k0 += 64) {
                const int j_lim = q4_min(64, S - k0);
                q4k_gdn_v70_stage_bt<NT>(it, xk + k0, cd, Cc, j_lim, smK, sm_scB, smCol);
                q4_sync(it);

                float d_hi[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int ks = 0; ks < Cc; ks += 16) {
                    q4k_gdn_v70_mma16(d_hi, smUt, Q4_GDN_TC_KSTR, y0m, ks, smK, Q4_GDN_TC_KSTR, x0i, ks, lane);
                }
                q4_sync(it);

                float *     smDm = reinterpret_cast<float *>(smK);
                const float sa0 = sm_scA[rm0], sa2 = sm_scA[rm2];
                const float sb0 = sm_scB[cm0], sb1 = sm_scB[cm0 + 1], sb4 = sm_scB[cm0 + 4], sb5 = sm_scB[cm0 + 5];
                smDm[rm0 * 65 + cm0]     = d_hi[0] * sa0 * sb0;
                smDm[rm0 * 65 + cm0 + 1] = d_hi[1] * sa0 * sb1;
                smDm[rm2 * 65 + cm0]     = d_hi[2] * sa2 * sb0;
                smDm[rm2 * 65 + cm0 + 1] = d_hi[3] * sa2 * sb1;
                smDm[rm0 * 65 + cm0 + 4] = d_hi[4] * sa0 * sb4;
                smDm[rm0 * 65 + cm0 + 5] = d_hi[5] * sa0 * sb5;
                smDm[rm2 * 65 + cm0 + 4] = d_hi[6] * sa2 * sb4;
                smDm[rm2 * 65 + cm0 + 5] = d_hi[7] * sa2 * sb5;
                q4_sync(it);

                if (((tid >> 2) & 1) == (k0 >> 6)) {
                    const int c_loc_base = (tid & 3) * 16;
                    Q4_UNROLL
                    for (int e = 0; e < 16; ++e) {
                        m_reg[e] = m_reg[e] + smDm[jm * 65 + c_loc_base + e];
                    }
                }
                q4_sync(it);
            }
        }
    }

    if (jm < JB_act) {
        Q4_UNROLL
        for (int e = 0; e < 16; ++e) {
            if (ic0 + e < S) {
                M_h[(size_t) jm * S + ic0 + e] = m_reg[e];
            }
        }
    }
#elif defined(Q4_MMA_AMD_WMMA)
    constexpr int U_STR  = TILE_S + 1;
    constexpr int NW_N   = TILE_S / 16;
    constexpr int R_PASS = (C * 4) / NT;
    const int T = a.seq.step->T;
    if (T <= chunk0 * C) {
        return;
    }
    const int S      = a.S;
    const int j0     = it.bx() * TILE_S;
    const int JB_act = q4_min(TILE_S, S - j0);
    if (JB_act <= 0) {
        return;
    }
    const int h    = it.by();
    const int Hv   = a.Hv;
    const int kh   = h % a.Hk;
    const int kd   = q4a_gdn_kd(a);
    const int vd   = q4a_gdn_vd(a);
    const int cd   = q4a_gdn_cd(a);
    const int tid  = it.tid();
    const int warp = q4_warp_id(it);
    const int lane = (int) q4_lane(it);
    const int row  = lane & 15;
    const int hi   = lane >> 4;

    const int jm  = tid >> 3;        // row 0..TILE_S-1 of M_sub
    const int ic0 = (tid & 7) * 16;  // 16 cols of M_sub
    float *   M_h = q4a_gdn_ssm(a, a.seq.step->slot) + ((size_t) h * S + (size_t) j0) * S;
    float     m_reg[16];
    Q4_UNROLL
    for (int e = 0; e < 16; ++e) {
        m_reg[e] = (jm < JB_act && ic0 + e < S) ? M_h[(size_t) jm * S + ic0 + e] : 0.0f;
    }

    constexpr size_t SM_U_F   = (size_t) C * (size_t) U_STR;
    constexpr size_t PERM_B   = ((SM_U_F + 5u * (size_t) C) * sizeof(float) + 63u) & ~(size_t) 63u;
    float *          smU      = reinterpret_cast<float *>(lds);
    float *          sm_eG    = smU + SM_U_F;
    float *          sm_dC    = sm_eG + C;
    float *          sm_scA   = sm_dC + C;
    float *          sm_scB   = sm_scA + C;
    unsigned char *  scr      = lds + PERM_B;

    const float scale    = 1.0f / q4_sqrtf((float) S);
    const int   nch_live = q4_min(nch, (T - chunk0 * C + C - 1) / C);
    const int   w_m      = (NW_N == 2) ? (warp >> 1) : warp;
    const int   w_n      = (NW_N == 2) ? (warp & 1) : 0;
    const int   y0       = w_m * 16;
    const int   x0       = w_n * 16;

    for (int c_loc = 0; c_loc < nch_live; ++c_loc) {
        const int     c   = chunk0 + c_loc;
        const int     t0  = c * C;
        const int     Cc  = q4_min(C, T - t0);
        const float * blk = a.wy + ((uint64_t) c_loc * (uint64_t) Hv + (uint64_t) h) * q4a_gdn_wy_block(S);
        const float * Wk  = blk;
        const float * Uv  = blk + (size_t) C * S;
        const float * Wq  = blk + (size_t) 2 * C * S;
        const float * eG  = Wq + C * C;
        const float * dC  = eG + C;
        const float * xk  = a.x + (size_t) t0 * cd + kd + kh * S;
        const float * xq  = a.x + (size_t) t0 * cd + kh * S;

        if (tid < C) {
            sm_eG[tid] = tid < Cc ? eG[tid] : 0.0f;
            sm_dC[tid] = tid < Cc ? dC[tid] : 0.0f;
        }

        q4_wmma_f8 acc_o = q4_wmma_f8{};

        // Step 1: stage M_sub [TILE_S][S] into scaled FP16, compute u = Uv - Wk * M^T and acc_o = eG * (Q * M^T)
        {
            constexpr size_t SM_M_H = (size_t) TILE_S * Q4_GDN_TC_MSTR;
            uint16_t *       smM    = reinterpret_cast<uint16_t *>(scr);
            uint16_t *       smX    = smM + SM_M_H;

            const int slab = (tid >> 2) & 1;
            const int seg  = tid & 3;
            q4k_gdn_amd_quant_row4_16(it, m_reg, seg, smM + (size_t) jm * Q4_GDN_TC_MSTR + ic0,
                                      &sm_scB[slab * TILE_S + jm]);

            q4_wmma_f8 acc_u = q4_wmma_f8{};
            for (int k0 = 0; k0 < S; k0 += 64) {
                const int ks_lim = q4_min(64, S - k0);
                const int s4     = tid & 3;
                const int col0   = s4 * 16;
                Q4_UNROLL
                for (int rp = 0; rp < R_PASS; ++rp) {
                    const int r = (tid >> 2) + rp * (NT >> 2);
                    float     xv[16];
                    Q4_UNROLL
                    for (int m = 0; m < 16; ++m) {
                        xv[m] = (r < Cc && col0 + m < ks_lim) ? Wk[(size_t) r * S + k0 + col0 + m] : 0.0f;
                    }
                    q4k_gdn_amd_quant_row4_16(it, xv, s4, smX + (size_t) r * Q4_GDN_TC_KSTR + col0, &sm_scA[r]);
                }
                q4_sync(it);

                q4_wmma_f8 d_hi = q4_wmma_f8{};
                for (int ks = 0; ks < ks_lim; ks += 16) {
                    const q4_wmma_frag ah = q4p_frag_str(smX, y0 + row, Q4_GDN_TC_KSTR, ks, hi);
                    const q4_wmma_frag bh = q4p_frag_str(smM, x0 + row, Q4_GDN_TC_MSTR, k0 + ks, hi);
                    d_hi                  = q4p_mma_fast(ah, bh, d_hi);
                }
                const float sb = sm_scB[(k0 >> 6) * TILE_S + x0 + row];
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int rr = y0 + q4p_mma_row(i, hi);
                    acc_u[i]     = acc_u[i] + d_hi[i] * sm_scA[rr] * sb;
                }
                q4_sync(it);
            }

            {
                const int cc = x0 + row;
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int rr = y0 + q4p_mma_row(i, hi);
                    if (rr < Cc && cc < JB_act) {
                        smU[rr * U_STR + cc] = Uv[(size_t) rr * S + j0 + cc] - acc_u[i];
                    } else {
                        smU[rr * U_STR + cc] = 0.0f;
                    }
                }
            }

            for (int k0 = 0; k0 < S; k0 += 64) {
                const int ks_lim = q4_min(64, S - k0);
                const int s4     = tid & 3;
                const int col0   = s4 * 16;
                Q4_UNROLL
                for (int rp = 0; rp < R_PASS; ++rp) {
                    const int r = (tid >> 2) + rp * (NT >> 2);
                    float     xv[16];
                    Q4_UNROLL
                    for (int m = 0; m < 16; ++m) {
                        xv[m] = (r < Cc && col0 + m < ks_lim) ? xq[(size_t) r * cd + k0 + col0 + m] : 0.0f;
                    }
                    q4k_gdn_amd_quant_row4_16(it, xv, s4, smX + (size_t) r * Q4_GDN_TC_KSTR + col0, &sm_scA[r]);
                }
                q4_sync(it);

                q4_wmma_f8 d_hi = q4_wmma_f8{};
                for (int ks = 0; ks < ks_lim; ks += 16) {
                    const q4_wmma_frag ah = q4p_frag_str(smX, y0 + row, Q4_GDN_TC_KSTR, ks, hi);
                    const q4_wmma_frag bh = q4p_frag_str(smM, x0 + row, Q4_GDN_TC_MSTR, k0 + ks, hi);
                    d_hi                  = q4p_mma_fast(ah, bh, d_hi);
                }
                const float sb = sm_scB[(k0 >> 6) * TILE_S + x0 + row];
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int rr = y0 + q4p_mma_row(i, hi);
                    acc_o[i]     = acc_o[i] + d_hi[i] * sm_scA[rr] * sb;
                }
                q4_sync(it);
            }
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                const int rr = y0 + q4p_mma_row(i, hi);
                acc_o[i]     = acc_o[i] * sm_eG[rr];
            }
        }

        // Step 2: o = scale * (acc_o + Wq[64][64] * smU[64][TILE_S])
        {
            constexpr size_t SM_W_H = (size_t) C * Q4_GDN_TC_KSTR;
            uint16_t *       smWq   = reinterpret_cast<uint16_t *>(scr);
            uint16_t *       smUt   = smWq + SM_W_H;

            {
                const int s4   = tid & 3;
                const int col0 = s4 * 16;
                Q4_UNROLL
                for (int rp = 0; rp < R_PASS; ++rp) {
                    const int r = (tid >> 2) + rp * (NT >> 2);
                    float     wv[16];
                    Q4_UNROLL
                    for (int m = 0; m < 16; ++m) {
                        wv[m] = (r < Cc && col0 + m < Cc) ? Wq[(size_t) r * C + col0 + m] : 0.0f;
                    }
                    q4k_gdn_amd_quant_row4_16(it, wv, s4, smWq + (size_t) r * Q4_GDN_TC_KSTR + col0, &sm_scA[r]);
                }
            }
            {
                const int j   = tid >> 3;
                const int seg = tid & 7;
                const int s0  = seg * 8;
                float     uv[8];
                float     amax = 0.0f;
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) {
                    const float v = (s0 + m < Cc && j < JB_act) ? smU[(s0 + m) * U_STR + j] : 0.0f;
                    uv[m]         = v;
                    amax          = q4_max(amax, q4_fabsf(v));
                }
                amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
                amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
                amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
                const int   e      = q4k_gdn_expo(amax);
                const float sc_inv = q4k_gdn_pow2(-e);
                if (seg == 0) {
                    sm_scB[j] = q4k_gdn_pow2(e);
                }
                uint32_t * oh = reinterpret_cast<uint32_t *>(smUt + (size_t) j * Q4_GDN_TC_KSTR + s0);
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    oh[m] = q4p_pack_h2_amd(uv[2 * m] * sc_inv, uv[2 * m + 1] * sc_inv);
                }
            }
            q4_sync(it);

            q4_wmma_f8 d_hi = q4_wmma_f8{};
            for (int ks = 0; ks < Cc; ks += 16) {
                const q4_wmma_frag ah = q4p_frag_str(smWq, y0 + row, Q4_GDN_TC_KSTR, ks, hi);
                const q4_wmma_frag bh = q4p_frag_str(smUt, x0 + row, Q4_GDN_TC_KSTR, ks, hi);
                d_hi                  = q4p_mma_fast(ah, bh, d_hi);
            }

            const int cc = x0 + row;
            if (cc < JB_act) {
                const float sb = sm_scB[cc];
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int rr = y0 + q4p_mma_row(i, hi);
                    if (rr < Cc) {
                        const float v = acc_o[i] + d_hi[i] * sm_scA[rr] * sb;
                        a.o[(size_t) (t0 + rr) * (size_t) vd + (size_t) (h * S + j0 + cc)] = scale * v;
                    }
                }
            }
            q4_sync(it);
        }

        // Step 3: M_sub = eG[Cc - 1] * M_sub + (dC * u)^T * K
        {
            const float egl = sm_eG[Cc - 1];
            Q4_UNROLL
            for (int e = 0; e < 16; ++e) {
                m_reg[e] = m_reg[e] * egl;
            }

            constexpr size_t SM_UT_H = (size_t) TILE_S * Q4_GDN_TC_KSTR;
            constexpr size_t SM_K_H  = (size_t) C * Q4_GDN_TC_KSTR;
            uint16_t *       smUt    = reinterpret_cast<uint16_t *>(scr);
            uint16_t *       smK     = smUt + SM_UT_H;
            float *          smCol   = reinterpret_cast<float *>(smK + SM_K_H);

            {
                const int j   = tid >> 3;
                const int seg = tid & 7;
                const int s0  = seg * 8;
                float     usv[8];
                float     amax = 0.0f;
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) {
                    const int   s = s0 + m;
                    const float v = (s < Cc && j < JB_act) ? sm_dC[s] * smU[s * U_STR + j] : 0.0f;
                    usv[m]        = v;
                    amax          = q4_max(amax, q4_fabsf(v));
                }
                amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
                amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
                amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
                const int   e      = q4k_gdn_expo(amax);
                const float sc_inv = q4k_gdn_pow2(-e);
                if (seg == 0) {
                    sm_scA[j] = q4k_gdn_pow2(e);
                }
                uint32_t * oh = reinterpret_cast<uint32_t *>(smUt + (size_t) j * Q4_GDN_TC_KSTR + s0);
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    oh[m] = q4p_pack_h2_amd(usv[2 * m] * sc_inv, usv[2 * m + 1] * sc_inv);
                }
            }

            const int y0m = (TILE_S == 32) ? ((warp >> 2) * 16) : 0;
            const int x0i = (warp & 3) * 16;

            for (int k0 = 0; k0 < S; k0 += 64) {
                const int j_lim = q4_min(64, S - k0);
                q4k_gdn_amd_stage_bt<NT>(it, xk + k0, cd, Cc, j_lim, smK, sm_scB, smCol);
                q4_sync(it);

                q4_wmma_f8 d_hi = q4_wmma_f8{};
                for (int ks = 0; ks < Cc; ks += 16) {
                    const q4_wmma_frag ah = q4p_frag_str(smUt, y0m + row, Q4_GDN_TC_KSTR, ks, hi);
                    const q4_wmma_frag bh = q4p_frag_str(smK, x0i + row, Q4_GDN_TC_KSTR, ks, hi);
                    d_hi                  = q4p_mma_fast(ah, bh, d_hi);
                }
                q4_sync(it);

                float *     smDm = reinterpret_cast<float *>(smK);
                const int   cc   = x0i + row;
                const float sb   = sm_scB[cc];
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int rr       = y0m + q4p_mma_row(i, hi);
                    smDm[rr * 65 + cc] = d_hi[i] * sm_scA[rr] * sb;
                }
                q4_sync(it);

                if (((tid >> 2) & 1) == (k0 >> 6)) {
                    const int c_loc_base = (tid & 3) * 16;
                    Q4_UNROLL
                    for (int e = 0; e < 16; ++e) {
                        m_reg[e] = m_reg[e] + smDm[jm * 65 + c_loc_base + e];
                    }
                }
                q4_sync(it);
            }
        }
    }

    if (jm < JB_act) {
        Q4_UNROLL
        for (int e = 0; e < 16; ++e) {
            if (ic0 + e < S) {
                M_h[(size_t) jm * S + ic0 + e] = m_reg[e];
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
    (void) chunk0;
    (void) nch;
#endif
}

