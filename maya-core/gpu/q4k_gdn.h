// Project Maya - Maya-Core
//
// q4k_gdn.h - the gated DeltaNet kernels (docs/maya-core/GPU_DESIGN.md 4.9), one body each for every backend (CUDA,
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
        if (a.st.snap_prev != nullptr && k1 > 0 && t == T - 2) {
            float * sp = reinterpret_cast<float *>(q4a_state_snap_prev(a.st)) + (size_t) c * (size_t) k1;
            Q4_UNROLL
            for (int j = 0; j < Q4K_GDN_DC_MAX; ++j) {
                if (j < k1) {
                    sp[j] = win[j];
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
    auto store_kq_batch = [&](int pp, const float (&src)[PF]) {
        float * out = kq + (size_t) pp * (size_t) KQS;
        Q4_UNROLL
        for (int p = 0; p < PF; ++p) {
            const int idx = tid + p * NT;
            if (idx < KQS) {
                out[idx] = src[p];
            }
        }
    };
    auto stage_gb = [&](int pp, int t_base) {
        if (tid < TB) {
            const int tt = t_base + tid;
            float *   gh = gb + pp * (2 * TB);
            gh[tid]      = tt < T ? q4x_expf(a.g[(size_t) tt * (size_t) a.Hv + h]) : 0.0f;
            gh[TB + tid] = tt < T ? a.beta[(size_t) tt * (size_t) a.Hv + h] : 0.0f;
        }
    };

    float pf[PF];
    load_kq_batch(0, pf);
    store_kq_batch(0, pf);
    stage_gb(0, 0);
    q4_sync(it);

    int pp = 0;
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

        const float * cur_kq = kq + (size_t) pp * (size_t) KQS;
        const float * cur_gb = gb + pp * (2 * TB);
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
            if (a.st.snap_prev != nullptr && t0 + b == T - 2) {
                float * Mp = reinterpret_cast<float *>(a.st.snap_prev + a.ssm_off) + (size_t) row * S + (size_t) l * R;
                Q4_UNROLL
                for (int e = 0; e < R; ++e) {
                    Mp[e] = m[e];
                }
            }
            const float o = q4_sum16(it, acc);
            if (l == 0) {
                a.o[(size_t) (t0 + b) * (size_t) vd + (size_t) (h * S + j)] = o * scale;
            }
        }

        if (tn < T) {
            if constexpr (Q4_WARP == 64) {
                // #1657: Explicit barrier before double-buffer LDS write on wave64 (gfx906)
                // prevents multi-batch (>2) LDS hazard across staggered 64-lane wavefronts.
                q4_sync(it);
            }
            const int nxt = pp ^ 1;
            store_kq_batch(nxt, pf);
            stage_gb(nxt, tn);
            q4_sync(it);
            pp = nxt;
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

#if !defined(__METAL_VERSION__)  // the host side: host checks; the kernels go on below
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
#endif  // !__METAL_VERSION__


// ---------------------------------------------------------------------------------------------------------------
// Tensor-Core Chunked WY GDN Prefill (C = 64, 1-pass scaled FP16, paired key heads, compact scratch, repeatable off)

#define Q4_GDN_TC_KSTR 72
#define Q4_GDN_TC_MSTR 136

// Compact 256B-aligned FP16+FP32 chunk layout inside the WY scratch buffer (works for S <= 128):
//   Per key head kh in 0..Hk-1:
//     K16[64][S] halfs | scK[n_slab][64] floats | Q16[64][S] halfs | scQ[n_slab][64] floats
//   Per value head h in 0..Hv-1:
//     Wk16[64][S] halfs | scWk[n_slab][64] floats | Uv16[64][S] halfs | scUv[n_slab][64] floats |
//     Wq16[64][64] halfs | scWq[64] floats | eG[64] floats | dC[64] floats
// For Qwen4 (Hk=16, Hv=32, S=128): 1.82 MiB/chunk -> 32 chunks (T=2048) = 58.25 MiB (1 pass inside 64 MiB w16).
Q4_HD size_t q4k_gdn_wy_tc_align256(size_t n) {
    return (n + 255u) & ~(size_t) 255u;
}

Q4_HD int q4k_gdn_wy_tc_nslab(int S) {
    return (S + 63) / 64;
}

Q4_HD size_t q4k_gdn_wy_tc_kh_bytes(int S) {
    const size_t c     = Q4A_GDN_WY_C;
    const size_t nslab = (size_t) q4k_gdn_wy_tc_nslab(S);
    return q4k_gdn_wy_tc_align256(2u * (c * (size_t) S * sizeof(uint16_t) + nslab * c * sizeof(float)));
}

Q4_HD size_t q4k_gdn_wy_tc_vh_bytes(int S) {
    const size_t c     = Q4A_GDN_WY_C;
    const size_t nslab = (size_t) q4k_gdn_wy_tc_nslab(S);
    const size_t wk_b  = c * (size_t) S * sizeof(uint16_t) + nslab * c * sizeof(float);
    const size_t uv_b  = c * (size_t) S * sizeof(uint16_t) + nslab * c * sizeof(float);
    const size_t wq_b  = c * c * sizeof(uint16_t) + 3u * c * sizeof(float);  // scWq, eG, dC
    return q4k_gdn_wy_tc_align256(wk_b + uv_b + wq_b);
}

Q4_HD size_t q4k_gdn_wy_tc_chunk_bytes(int Hk, int Hv, int S) {
    return (size_t) Hk * q4k_gdn_wy_tc_kh_bytes(S) + (size_t) Hv * q4k_gdn_wy_tc_vh_bytes(S);
}

struct q4k_gdn_wy_tc_kh_ptrs {
    uint16_t * K16;
    float *    scK;
    uint16_t * Q16;
    float *    scQ;
};

struct q4k_gdn_wy_tc_vh_ptrs {
    uint16_t * Wk16;
    float *    scWk;
    uint16_t * Uv16;
    float *    scUv;
    uint16_t * Wq16;
    float *    scWq;
    float *    eG;
    float *    dC;
};

Q4_HD q4k_gdn_wy_tc_kh_ptrs q4k_gdn_wy_tc_get_kh(uint8_t * base, int c_loc, int kh, int Hk, int Hv, int S) {
    const size_t c     = Q4A_GDN_WY_C;
    const size_t nslab = (size_t) q4k_gdn_wy_tc_nslab(S);
    uint8_t *    p     = base + (size_t) c_loc * q4k_gdn_wy_tc_chunk_bytes(Hk, Hv, S) +
                         (size_t) kh * q4k_gdn_wy_tc_kh_bytes(S);
    q4k_gdn_wy_tc_kh_ptrs r{};
    r.K16 = reinterpret_cast<uint16_t *>(p); p += c * (size_t) S * sizeof(uint16_t);
    r.scK = reinterpret_cast<float *>(p);    p += nslab * c * sizeof(float);
    r.Q16 = reinterpret_cast<uint16_t *>(p); p += c * (size_t) S * sizeof(uint16_t);
    r.scQ = reinterpret_cast<float *>(p);
    return r;
}

Q4_HD q4k_gdn_wy_tc_vh_ptrs q4k_gdn_wy_tc_get_vh(uint8_t * base, int c_loc, int h, int Hk, int Hv, int S) {
    const size_t c     = Q4A_GDN_WY_C;
    const size_t nslab = (size_t) q4k_gdn_wy_tc_nslab(S);
    uint8_t *    p     = base + (size_t) c_loc * q4k_gdn_wy_tc_chunk_bytes(Hk, Hv, S) +
                         (size_t) Hk * q4k_gdn_wy_tc_kh_bytes(S) + (size_t) h * q4k_gdn_wy_tc_vh_bytes(S);
    q4k_gdn_wy_tc_vh_ptrs r{};
    r.Wk16 = reinterpret_cast<uint16_t *>(p); p += c * (size_t) S * sizeof(uint16_t);
    r.scWk = reinterpret_cast<float *>(p);    p += nslab * c * sizeof(float);
    r.Uv16 = reinterpret_cast<uint16_t *>(p); p += c * (size_t) S * sizeof(uint16_t);
    r.scUv = reinterpret_cast<float *>(p);    p += nslab * c * sizeof(float);
    r.Wq16 = reinterpret_cast<uint16_t *>(p); p += c * c * sizeof(uint16_t);
    r.scWq = reinterpret_cast<float *>(p);    p += c * sizeof(float);
    r.eG   = reinterpret_cast<float *>(p);    p += c * sizeof(float);
    r.dC   = reinterpret_cast<float *>(p);
    return r;
}

// Persistent offset at the top of wy_mat_tc LDS for smBw_keep[64] + smBv_keep[64] (above both Stage 1/4 and Stage 2/3)
constexpr size_t q4k_gdn_wy_mat_tc_persist_off =
    ((2u * (size_t) Q4A_GDN_WY_C * (size_t) (Q4A_GDN_WY_C + 1) + 3u * (size_t) Q4A_GDN_WY_C) * sizeof(float) + 63u) &
    ~(size_t) 63u;

Q4_HD size_t q4k_gdn_wy_mat_tc_lds() {
    // Stage 1/4: 2*64*72 halfs (18432 B) + (2*64 + 8*64 + 128 + 64) floats (3328 B) = 21760 B
    // Stage 2/3: 2*64*65 floats (33280 B) + 3*64 floats (768 B) = 34048 B
    // Top persist: smBw_keep[64] + smBv_keep[64] = 512 B
    return q4k_gdn_wy_mat_tc_persist_off + 2u * (size_t) Q4A_GDN_WY_C * sizeof(float) + 256u;
}

Q4_HD size_t q4k_gdn_wy_mat_tc_swz_lds() {
    // sm_75+ XOR-swizzled layout:
    //   Stage 2/3: smP2[64][64] (16384 B) + smP1[64][64] (16384 B) = 32768 B
    //   + smKQ_save[64][64] (16384 B) at [32768..49152) -> 48.0 KiB (2 CTAs/SM on all 96+ KiB GPUs!)
    //   Stage 1/4: smA + smB + scalars (19712 B) + smBw/Bv_keep at 20480 (512 B) < 32768 B
    return (size_t) 49152u;
}

template <int TILE_S = 32>
Q4_HD size_t q4k_gdn_wy_state_tc_swz_lds() {
    static_assert(TILE_S == 16 || TILE_S == 32 || TILE_S == 64,
                  "q4k_gdn_wy_state_tc_swz_lds: TILE_S must be 16, 32, or 64");
    // sm_75+ XOR-swizzled layout aliasing smU over Step 1 scr:
    //   TILE_S = 16 -> 22,976 B (single-buffered, 4 CTAs/SM on all 96+ KiB GPUs)
    //   TILE_S = 32 -> 43,392 B (double-buffered Wk/Q/K/scA/scA2 + smUv prefetch, 2 CTAs/SM on 99 KiB)
    //   TILE_S = 64 -> 60,544 B (double-buffered Wk/Q/K/scA/scA2 + smUv prefetch, 1 CTA/SM on 99+ KiB, halves wy reads!)
    constexpr bool   db_smem = (TILE_S >= 32);
    constexpr size_t u_str   = (size_t) (TILE_S + 1);
    constexpr size_t perm_b  = ((8u * 64u + 2u * (size_t) TILE_S) * sizeof(float) + 63u) & ~(size_t) 63u;
    constexpr size_t u_bytes = (64u * u_str * sizeof(float) + 63u) & ~(size_t) 63u;
    constexpr size_t st1_b   = ((size_t) TILE_S * 128u + (db_smem ? 4u : 2u) * 64u * 64u) * sizeof(uint16_t);
    constexpr size_t st2_b   = u_bytes + (64u * 64u + 64u * (size_t) (TILE_S + 8)) * sizeof(uint16_t);
    constexpr size_t st3_b   = u_bytes + ((size_t) TILE_S * 64u + (db_smem ? 2u : 1u) * 64u * 64u) * sizeof(uint16_t) +
                               (size_t) TILE_S * 65u * sizeof(float);
    constexpr size_t scr_b   = (st1_b > st2_b ? st1_b : st2_b) > st3_b ? (st1_b > st2_b ? st1_b : st2_b) : st3_b;
    return perm_b + scr_b + 128u;
}

template <int TILE_S = 32>
Q4_HD size_t q4k_gdn_wy_state_tc_1p_lds() {
    static_assert(TILE_S == 16 || TILE_S == 32, "q4k_gdn_wy_state_tc_1p_lds: TILE_S must be 16 or 32");
    constexpr size_t u_str = (size_t) (TILE_S + 1);
    // 1-pass scaled FP16 MMA with merged Step 1 (smM + smWk + smQ) and non-aliasing Step 3 smDm (< 37 KiB for TILE_S=32).
    const size_t perm = (size_t) (64u * u_str + 7u * 64u) * sizeof(float) + 64u;
    const size_t scr  = (size_t) ((size_t) TILE_S * Q4_GDN_TC_MSTR + 2u * 64u * Q4_GDN_TC_KSTR) * sizeof(uint16_t) + 64u;
    const size_t st3  = (size_t) ((size_t) TILE_S * Q4_GDN_TC_KSTR + 64u * Q4_GDN_TC_KSTR) * sizeof(uint16_t) +
                        (size_t) TILE_S * 65u * sizeof(float) + 64u;
    return perm + (scr > st3 ? scr : st3) + 128u;
}

template <int TILE_S = 32>
Q4_HD size_t q4k_gdn_wy_state_tc_lds() {
    static_assert(TILE_S == 16 || TILE_S == 32, "q4k_gdn_wy_state_tc_lds: TILE_S must be 16 or 32");
    return q4k_gdn_wy_state_tc_1p_lds<TILE_S>();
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
Q4_DEV void q4k_gdn_cp_async16(void * dst_smem, const void * src_gmem, bool valid) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(addr), "l"(src_gmem), "r"(valid ? 16 : 0)
                 : "memory");
}

Q4_DEV void q4k_gdn_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

Q4_DEV void q4k_gdn_cp_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
#endif

// Coalesced 128-bit load of a [64][ks_lim] FP16 slab from global scratch into row-major SMEM [64][Q4_GDN_TC_KSTR].
// On CUDA sm_80+ fast path, issues non-blocking cp.async.cg so caller can overlap quantization before commit/wait.
template <int NT>
Q4_DEV bool q4k_gdn_load_f16_slab_row_async(int tid, const uint16_t * src, int src_ld, uint16_t * dst, int ks_lim) {
    static_assert(NT == 128 || NT == 256, "q4k_gdn_load_f16_slab_row_async: NT must be 128 or 256");
    constexpr int R_PASS = (64 * 4) / NT;
    const int     col0   = (tid & 3) * 16;
    const bool    fast16 = (col0 + 16 <= ks_lim) && (((uintptr_t) src & 15u) == 0u) && ((src_ld & 7) == 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (ks_lim >= 64 && (((uintptr_t) src & 15u) == 0u) && ((src_ld & 7) == 0)) {
        Q4_UNROLL
        for (int rp = 0; rp < R_PASS; ++rp) {
            const int        r  = (tid >> 2) + rp * (NT >> 2);
            uint16_t *       d  = dst + (size_t) r * Q4_GDN_TC_KSTR + col0;
            const uint16_t * sr = src + (size_t) r * (size_t) src_ld + col0;
            q4k_gdn_cp_async16(d + 0, sr + 0, true);
            q4k_gdn_cp_async16(d + 8, sr + 8, true);
        }
        return true;
    }
#endif
    Q4_UNROLL
    for (int rp = 0; rp < R_PASS; ++rp) {
        const int  r = (tid >> 2) + rp * (NT >> 2);
        uint16_t * d = dst + (size_t) r * Q4_GDN_TC_KSTR + col0;
        if (fast16) {
            const uint4 * s4 = reinterpret_cast<const uint4 *>(src + (size_t) r * (size_t) src_ld + col0);
            uint4 *       d4 = reinterpret_cast<uint4 *>(d);
            d4[0]            = s4[0];
            d4[1]            = s4[1];
        } else {
            const uint16_t * sr = src + (size_t) r * (size_t) src_ld + col0;
            Q4_UNROLL
            for (int m = 0; m < 16; ++m) {
                d[m] = (col0 + m < ks_lim) ? sr[m] : 0u;
            }
        }
    }
    return false;
}

template <int NT>
Q4_DEV void q4k_gdn_load_f16_slab_row(int tid, const uint16_t * src, int src_ld, uint16_t * dst, int ks_lim) {
    static_assert(NT == 128 || NT == 256, "q4k_gdn_load_f16_slab_row: NT must be 128 or 256");
    constexpr int R_PASS = (64 * 4) / NT;
    const int     col0   = (tid & 3) * 16;
    const bool    fast16 = (col0 + 16 <= ks_lim) && (((uintptr_t) src & 15u) == 0u) && ((src_ld & 7) == 0);
    Q4_UNROLL
    for (int rp = 0; rp < R_PASS; ++rp) {
        const int  r = (tid >> 2) + rp * (NT >> 2);
        uint16_t * d = dst + (size_t) r * Q4_GDN_TC_KSTR + col0;
        if (fast16) {
            const uint4 * s4 = reinterpret_cast<const uint4 *>(src + (size_t) r * (size_t) src_ld + col0);
            uint4 *       d4 = reinterpret_cast<uint4 *>(d);
            d4[0]            = s4[0];
            d4[1]            = s4[1];
        } else {
            const uint16_t * sr = src + (size_t) r * (size_t) src_ld + col0;
            Q4_UNROLL
            for (int m = 0; m < 16; ++m) {
                d[m] = (col0 + m < ks_lim) ? sr[m] : 0u;
            }
        }
    }
}

// Coalesced 128-bit load of a [64][ks_lim] FP16 slab from global scratch transposed into SMEM [64][Q4_GDN_TC_KSTR].
template <int NT>
Q4_DEV void q4k_gdn_load_f16_slab_trans(int tid, const uint16_t * src, int src_ld, uint16_t * dst, int ks_lim) {
    static_assert(NT == 128 || NT == 256, "q4k_gdn_load_f16_slab_trans: NT must be 128 or 256");
    constexpr int R_PASS = (64 * 4) / NT;
    const int     col0   = (tid & 3) * 16;
    const bool    fast16 = (col0 + 16 <= ks_lim) && (((uintptr_t) src & 15u) == 0u) && ((src_ld & 7) == 0);
    Q4_UNROLL
    for (int rp = 0; rp < R_PASS; ++rp) {
        const int r = (tid >> 2) + rp * (NT >> 2);
        uint16_t  tmp[16];
        if (fast16) {
            const uint4 * s4 = reinterpret_cast<const uint4 *>(src + (size_t) r * (size_t) src_ld + col0);
            uint4 *       t4 = reinterpret_cast<uint4 *>(tmp);
            t4[0]            = s4[0];
            t4[1]            = s4[1];
        } else {
            const uint16_t * sr = src + (size_t) r * (size_t) src_ld + col0;
            Q4_UNROLL
            for (int m = 0; m < 16; ++m) {
                tmp[m] = (col0 + m < ks_lim) ? sr[m] : 0u;
            }
        }
        Q4_UNROLL
        for (int m = 0; m < 16; ++m) {
            dst[(size_t) (col0 + m) * Q4_GDN_TC_KSTR + r] = tmp[m];
        }
    }
}

// Store a 16-half row slice from SMEM into global compact FP16 scratch (zero-padded for out-of-range cols).
Q4_DEV void q4k_gdn_store_f16_row16(const uint16_t * sm_row16, uint16_t * g_dst, int col0, int ks_lim) {
    if (col0 + 16 <= ks_lim && (((uintptr_t) g_dst & 15u) == 0u)) {
        const uint4 * s4 = reinterpret_cast<const uint4 *>(sm_row16);
        uint4 *       d4 = reinterpret_cast<uint4 *>(g_dst);
        d4[0]            = s4[0];
        d4[1]            = s4[1];
    } else {
        Q4_UNROLL
        for (int m = 0; m < 16; ++m) {
            if (col0 + m < ks_lim) {
                g_dst[m] = sm_row16[m];
            }
        }
    }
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

constexpr int Q4_GDN_SWZ_KSTR = 64;
constexpr int Q4_GDN_SWZ_MSTR = 128;

Q4_DEV int q4k_gdn_swz8(int r, int c8) {
    return c8 ^ (r & 7);
}

Q4_DEV int q4k_gdn_swz32(int r, int c) {
    return c ^ (r & 31);
}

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

#if __CUDA_ARCH__ >= 800
Q4_DEV void q4k_gdn_mma_f16(uint32_t & d0, uint32_t & d1,
                              uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                              uint32_t b0, uint32_t b1,
                              uint32_t c0, uint32_t c1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}
#endif

// Quantizes a 16-element slice held by thread (seg in 0..3 of a 4-thread row group) into 1-pass scaled __half2
Q4_DEV void q4k_gdn_quant_row4_16_1p(const q4_item & it, const float * vals, int seg, uint16_t * dst_hi,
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
    __half2 * oh = reinterpret_cast<__half2 *>(dst_hi);
    Q4_UNROLL
    for (int j = 0; j < 8; ++j) {
        oh[j] = __floats2half2_rn(vals[2 * j] * scale, vals[2 * j + 1] * scale);
    }
}

// 1-pass scaled column-quantized stage of row-major global B[n_rows][n_cols] into smB_hi[64][Q4_GDN_TC_KSTR]
template <int NT>
Q4_DEV void q4k_gdn_stage_b_col_1p(const q4_item & it, const float * src, int64_t ld_row, int n_rows, int n_cols,
                                   uint16_t * smB_hi, float * scB, float * smCol) {
    static_assert(NT == 128 || NT == 256, "q4k_gdn_stage_b_col_1p: NT must be 128 or 256");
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
    Q4_UNROLL
    for (int m = 0; m < RPT; ++m) {
        const int s = s0 + m;
        reinterpret_cast<__half2 *>(smB_hi + (size_t) s * Q4_GDN_TC_KSTR)[cp] =
            __floats2half2_rn(v0[m] * sc_inv0, v1[m] * sc_inv1);
    }
}

template <int NT>
Q4_DEV void q4k_gdn_stage_b_col_1p_f16(const q4_item & it, const uint16_t * src, int64_t ld_row, int n_rows, int n_cols,
                                       uint16_t * smB_hi, float * scB, float * smCol) {
    static_assert(NT == 128 || NT == 256, "q4k_gdn_stage_b_col_1p_f16: NT must be 128 or 256");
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
                const __half2 h2 = *reinterpret_cast<const __half2 *>(src + (int64_t) s * ld_row + c0);
                const float2  f2 = __half22float2(h2);
                v0[m]            = f2.x;
                v1[m]            = f2.y;
                am0              = fmaxf(am0, fabsf(f2.x));
                am1              = fmaxf(am1, fabsf(f2.y));
            } else {
                v0[m] = 0.0f;
                v1[m] = 0.0f;
            }
        }
    } else if (c0 < n_cols) {
        Q4_UNROLL
        for (int m = 0; m < RPT; ++m) {
            const int   s = s0 + m;
            const float x = s < n_rows ? __half2float(*reinterpret_cast<const __half *>(src + (int64_t) s * ld_row + c0)) : 0.0f;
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
        const int s = s0 + m;
        reinterpret_cast<__half2 *>(smB_hi + (size_t) s * Q4_GDN_TC_KSTR)[cp] =
            __floats2half2_rn(v0[m] * sc_inv0, v1[m] * sc_inv1);
    }
}

// XOR-swizzled stride-64/128 helpers for sm_75+ (zero SMEM bank conflicts on STS.128, cp.async, and ldmatrix).
template <int NT>
Q4_DEV bool q4k_gdn_load_f16_slab_row_async_swz(int tid, const uint16_t * src, int src_ld, uint16_t * dst, int ks_lim) {
    static_assert(NT == 128 || NT == 256 || NT == 512,
                  "q4k_gdn_load_f16_slab_row_async_swz: NT must be 128, 256, or 512");
    if constexpr (NT == 512) {
        const int  r      = tid >> 3;
        const int  c8     = tid & 7;
        const int  col0   = c8 * 8;
        const bool fast16 = (col0 + 8 <= ks_lim) && (((uintptr_t) src & 15u) == 0u) && ((src_ld & 7) == 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (ks_lim >= 64 && (((uintptr_t) src & 15u) == 0u) && ((src_ld & 7) == 0)) {
            uint16_t *       dr = dst + (size_t) r * Q4_GDN_SWZ_KSTR;
            const uint16_t * sr = src + (size_t) r * (size_t) src_ld + col0;
            q4k_gdn_cp_async16(dr + q4k_gdn_swz8(r, c8) * 8, sr, true);
            return true;
        }
#endif
        uint16_t * d0 = dst + (size_t) r * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(r, c8) * 8;
        if (fast16) {
            *reinterpret_cast<uint4 *>(d0) = *reinterpret_cast<const uint4 *>(src + (size_t) r * (size_t) src_ld + col0);
        } else {
            const uint16_t * sr = src + (size_t) r * (size_t) src_ld + col0;
            Q4_UNROLL
            for (int m = 0; m < 8; ++m) {
                d0[m] = (col0 + m < ks_lim) ? sr[m] : 0u;
            }
        }
        return false;
    } else {
        constexpr int R_PASS = (64 * 4) / NT;
        const int     seg    = tid & 3;
        const int     col0   = seg * 16;
        const int     c8_0   = seg * 2;
        const int     c8_1   = c8_0 + 1;
        const bool    fast16 = (col0 + 16 <= ks_lim) && (((uintptr_t) src & 15u) == 0u) && ((src_ld & 7) == 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (ks_lim >= 64 && (((uintptr_t) src & 15u) == 0u) && ((src_ld & 7) == 0)) {
            Q4_UNROLL
            for (int rp = 0; rp < R_PASS; ++rp) {
                const int        r  = (tid >> 2) + rp * (NT >> 2);
                uint16_t *       dr = dst + (size_t) r * Q4_GDN_SWZ_KSTR;
                const uint16_t * sr = src + (size_t) r * (size_t) src_ld + col0;
                q4k_gdn_cp_async16(dr + q4k_gdn_swz8(r, c8_0) * 8, sr + 0, true);
                q4k_gdn_cp_async16(dr + q4k_gdn_swz8(r, c8_1) * 8, sr + 8, true);
            }
            return true;
        }
#endif
        Q4_UNROLL
        for (int rp = 0; rp < R_PASS; ++rp) {
            const int  r  = (tid >> 2) + rp * (NT >> 2);
            uint16_t * d0 = dst + (size_t) r * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(r, c8_0) * 8;
            uint16_t * d1 = dst + (size_t) r * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(r, c8_1) * 8;
            if (fast16) {
                const uint4 * s4               = reinterpret_cast<const uint4 *>(src + (size_t) r * (size_t) src_ld + col0);
                *reinterpret_cast<uint4 *>(d0) = s4[0];
                *reinterpret_cast<uint4 *>(d1) = s4[1];
            } else {
                const uint16_t * sr = src + (size_t) r * (size_t) src_ld + col0;
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) {
                    d0[m] = (col0 + m < ks_lim) ? sr[m] : 0u;
                    d1[m] = (col0 + 8 + m < ks_lim) ? sr[8 + m] : 0u;
                }
            }
        }
        return false;
    }
}

template <int NT>
Q4_DEV void q4k_gdn_load_f16_slab_row_swz(int tid, const uint16_t * src, int src_ld, uint16_t * dst, int ks_lim) {
    static_assert(NT == 128 || NT == 256, "q4k_gdn_load_f16_slab_row_swz: NT must be 128 or 256");
    constexpr int R_PASS = (64 * 4) / NT;
    const int     seg    = tid & 3;
    const int     col0   = seg * 16;
    const int     c8_0   = seg * 2;
    const int     c8_1   = c8_0 + 1;
    const bool    fast16 = (col0 + 16 <= ks_lim) && (((uintptr_t) src & 15u) == 0u) && ((src_ld & 7) == 0);
    Q4_UNROLL
    for (int rp = 0; rp < R_PASS; ++rp) {
        const int  r  = (tid >> 2) + rp * (NT >> 2);
        uint16_t * d0 = dst + (size_t) r * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(r, c8_0) * 8;
        uint16_t * d1 = dst + (size_t) r * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(r, c8_1) * 8;
        if (fast16) {
            const uint4 * s4 = reinterpret_cast<const uint4 *>(src + (size_t) r * (size_t) src_ld + col0);
            *reinterpret_cast<uint4 *>(d0) = s4[0];
            *reinterpret_cast<uint4 *>(d1) = s4[1];
        } else {
            const uint16_t * sr = src + (size_t) r * (size_t) src_ld + col0;
            Q4_UNROLL
            for (int m = 0; m < 8; ++m) {
                d0[m] = (col0 + m < ks_lim) ? sr[m] : 0u;
                d1[m] = (col0 + 8 + m < ks_lim) ? sr[8 + m] : 0u;
            }
        }
    }
}

Q4_DEV void q4k_gdn_quant_row4_16_1p_swz(const q4_item & it, const float * vals, int seg, uint16_t * dst_row, int r,
                                         int c8_0, float * dst_sc, uint16_t * g_dst = nullptr, int col0 = 0,
                                         int ks_lim = 0) {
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
    __half2 h[8];
    Q4_UNROLL
    for (int j = 0; j < 8; ++j) {
        h[j] = __floats2half2_rn(vals[2 * j] * scale, vals[2 * j + 1] * scale);
    }
    const uint4 u0 = *reinterpret_cast<const uint4 *>(&h[0]);
    const uint4 u1 = *reinterpret_cast<const uint4 *>(&h[4]);
    *reinterpret_cast<uint4 *>(dst_row + q4k_gdn_swz8(r, c8_0) * 8)     = u0;
    *reinterpret_cast<uint4 *>(dst_row + q4k_gdn_swz8(r, c8_0 + 1) * 8) = u1;
    if (g_dst != nullptr) {
        if (col0 + 16 <= ks_lim && (((uintptr_t) g_dst & 15u) == 0u)) {
            uint4 * d4 = reinterpret_cast<uint4 *>(g_dst);
            d4[0]      = u0;
            d4[1]      = u1;
        } else {
            const uint16_t * hp = reinterpret_cast<const uint16_t *>(h);
            Q4_UNROLL
            for (int m = 0; m < 16; ++m) {
                if (col0 + m < ks_lim) {
                    g_dst[m] = hp[m];
                }
            }
        }
    }
}

template <int NT, bool X_F16>
Q4_DEV void q4k_gdn_stage_b_col_1p_swz(const q4_item & it, const void * src_v, int64_t ld_row, int n_rows, int n_cols,
                                       uint16_t * smB_hi, float * scB, float * smCol) {
    static_assert(NT == 128 || NT == 256, "q4k_gdn_stage_b_col_1p_swz: NT must be 128 or 256");
    constexpr int NSEG = NT / 32;
    constexpr int RPT  = 64 / NSEG;
    const int     tid  = it.tid();
    const int     cp   = tid & 31;
    const int     c0   = cp * 2;
    const int     seg  = tid >> 5;
    const int     s0   = seg * RPT;
    float         v0[RPT], v1[RPT];
    float         am0 = 0.0f, am1 = 0.0f;
    if constexpr (X_F16) {
        const uint16_t * src = reinterpret_cast<const uint16_t *>(src_v);
        if (c0 + 1 < n_cols) {
            Q4_UNROLL
            for (int m = 0; m < RPT; ++m) {
                const int s = s0 + m;
                if (s < n_rows) {
                    const __half2 h2 = *reinterpret_cast<const __half2 *>(src + (int64_t) s * ld_row + c0);
                    const float2  f2 = __half22float2(h2);
                    v0[m]            = f2.x;
                    v1[m]            = f2.y;
                    am0              = fmaxf(am0, fabsf(f2.x));
                    am1              = fmaxf(am1, fabsf(f2.y));
                } else {
                    v0[m] = 0.0f;
                    v1[m] = 0.0f;
                }
            }
        } else if (c0 < n_cols) {
            Q4_UNROLL
            for (int m = 0; m < RPT; ++m) {
                const int   s = s0 + m;
                const float x = s < n_rows ? __half2float(*reinterpret_cast<const __half *>(src + (int64_t) s * ld_row + c0)) : 0.0f;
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
    } else {
        const float * src = reinterpret_cast<const float *>(src_v);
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
    const int   c8      = cp >> 2;
    const int   cp_in8  = cp & 3;
    Q4_UNROLL
    for (int m = 0; m < RPT; ++m) {
        const int s       = s0 + m;
        const int cp_swz  = (q4k_gdn_swz8(s, c8) << 2) | cp_in8;
        reinterpret_cast<__half2 *>(smB_hi + (size_t) s * Q4_GDN_SWZ_KSTR)[cp_swz] =
            __floats2half2_rn(v0[m] * sc_inv0, v1[m] * sc_inv1);
    }
}

// Stage 2 + Stage 3 reading acc_qk/acc_kk from XOR-swizzled smKQ_save[64][64] (lower=acc_qk, upper=acc_kk^T),
// using stride-64 XOR-swizzled smP2/smP1 at lds[0..32768) so PAIR==2 fits in 48.0 KiB with ZERO register spills!
template <int NT, int C>
Q4_DEV void q4k_gdn_wy_mat_stage23_swz(const q4_item & it, unsigned char * lds, const float * smKQ_save,
                                       const q4a_gdn & a, int t0, int Cc, int h, const q4k_gdn_wy_tc_vh_ptrs & vp,
                                       float & my_bw, float & my_bv, float (&ti_reg)[16]) {
    const int tid  = it.tid();
    const int Hv   = a.Hv;
    float *   smP2 = reinterpret_cast<float *>(lds);
    float *   smP1 = smP2 + (size_t) C * C;
    // During Stage 2, smP2 is not yet populated -> alias smGv/smBv/smBw at lds + 0!
    float *   smGv = smP2;
    float *   smBv = smGv + C;
    float *   smBw = smBv + C;

    if (tid < C) {
        smGv[tid] = tid < Cc ? a.g[(size_t) (t0 + tid) * (size_t) Hv + (size_t) h] : 0.0f;
        smBv[tid] = tid < Cc ? a.beta[(size_t) (t0 + tid) * (size_t) Hv + (size_t) h] : 0.0f;
    }
    q4_sync(it);

    if (tid < 8) {
        const int b0 = tid * 8;
        float     s  = 0.0f;
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            s            = s + smGv[b0 + j];
            smGv[b0 + j] = s;
        }
        smBw[tid] = s;
    }
    q4_sync(it);
    if (tid == 0) {
        float acc = 0.0f;
        Q4_UNROLL
        for (int g = 0; g < 8; ++g) {
            const float v = smBw[g];
            smBw[g]       = acc;
            acc           = acc + v;
        }
    }
    q4_sync(it);
    if (tid < C) {
        const float gp = smGv[tid] + smBw[tid >> 3];
        smGv[tid]      = gp;
        const float eg = (tid < Cc) ? __expf(gp) : 0.0f;
        vp.eG[tid]     = eg;
        my_bw          = smBv[tid] * eg;
        my_bv          = smBv[tid];
    }
    q4_sync(it);
    if (tid < C) {
        vp.dC[tid] = (tid < Cc) ? __expf(smGv[Cc - 1] - smGv[tid]) : 0.0f;
    }

    // Stage 2: compute D, write strictly-lower A into smP1, quantize & write Wq16!
    {
        const int   r    = tid >> 2;
        const int   seg  = tid & 3;
        const int   col0 = seg * 16;
        const float gr   = smGv[r];
        const float bvr  = smBv[r];
        float       wq[16];
        float       amax = 0.0f;
        if (r < Cc) {
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                const int s = col0 + j;
                if (s < r) {
                    const float D  = __expf(gr - smGv[s]);
                    const float wv = D * smKQ_save[r * C + q4k_gdn_swz32(r, s)];
                    wq[j]          = wv;
                    amax           = fmaxf(amax, fabsf(wv));
                    smP1[r * C + q4k_gdn_swz32(r, s)] = (bvr * D) * smKQ_save[s * C + q4k_gdn_swz32(s, r)];
                } else if (s == r) {
                    const float wv = smKQ_save[r * C + q4k_gdn_swz32(r, r)];
                    wq[j]          = wv;
                    amax           = fmaxf(amax, fabsf(wv));
                    smP1[r * C + q4k_gdn_swz32(r, s)] = 0.0f;
                } else {
                    wq[j]                             = 0.0f;
                    smP1[r * C + q4k_gdn_swz32(r, s)] = 0.0f;
                }
            }
        } else {
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                const int s                       = col0 + j;
                wq[j]                             = 0.0f;
                smP1[r * C + q4k_gdn_swz32(r, s)] = 0.0f;
            }
        }
        amax = fmaxf(amax, q4_shfl_xor(it, amax, 1));
        amax = fmaxf(amax, q4_shfl_xor(it, amax, 2));
        const int   ewq    = q4k_gdn_expo(amax);
        const float wq_inv = (r < Cc) ? q4k_gdn_pow2(-ewq) : 0.0f;
        if (seg == 0) {
            vp.scWq[r] = (r < Cc) ? q4k_gdn_pow2(ewq) : 1.0f;
        }
        uint32_t * wq2 = reinterpret_cast<uint32_t *>(vp.Wq16 + (size_t) r * C + col0);
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            const __half2 hh = __floats2half2_rn(wq[2 * j] * wq_inv, wq[2 * j + 1] * wq_inv);
            wq2[j]           = *reinterpret_cast<const uint32_t *>(&hh);
        }
    }
    q4_sync(it);

    // Stage 3: TI = (I + A)^-1 (block-recursive parallel inversion, XOR-swizzled stride-64)
    for (int p = tid; p < C * C; p += NT) {
        smP2[p] = 0.0f;
    }
    q4_sync(it);

    if (tid < C) {
        const int b   = tid >> 4;
        const int lc  = tid & 15;
        const int col = b * 16 + lc;
        smP2[col * C + q4k_gdn_swz32(col, col)] = 1.0f;
        for (int lr = lc + 1; lr < 16; ++lr) {
            const int r  = b * 16 + lr;
            float     s_ = 0.0f;
            for (int s = col; s < r; ++s) {
                s_ = q4_fma(smP1[r * C + q4k_gdn_swz32(r, s)], smP2[s * C + q4k_gdn_swz32(s, col)], s_);
            }
            smP2[r * C + q4k_gdn_swz32(r, col)] = -s_;
        }
    }
    q4_sync(it);

    {
        const int lr  = tid >> 4;
        const int lc  = tid & 15;
        const int r10 = 16 + lr;
        const int r32 = 48 + lr;
        float     z10 = 0.0f, z32 = 0.0f;
        for (int k = lc; k < 16; ++k) {
            z10 = q4_fma(smP1[r10 * C + q4k_gdn_swz32(r10, k)], smP2[k * C + q4k_gdn_swz32(k, lc)], z10);
            z32 = q4_fma(smP1[r32 * C + q4k_gdn_swz32(r32, 32 + k)], smP2[(32 + k) * C + q4k_gdn_swz32(32 + k, 32 + lc)], z32);
        }
        q4_sync(it);
        smP1[r10 * C + q4k_gdn_swz32(r10, lc)]      = z10;
        smP1[r32 * C + q4k_gdn_swz32(r32, 32 + lc)] = z32;
        q4_sync(it);
        float t10 = 0.0f, t32 = 0.0f;
        for (int k = 0; k <= lr; ++k) {
            t10 = q4_fma(smP2[r10 * C + q4k_gdn_swz32(r10, 16 + k)], smP1[(16 + k) * C + q4k_gdn_swz32(16 + k, lc)], t10);
            t32 = q4_fma(smP2[r32 * C + q4k_gdn_swz32(r32, 48 + k)], smP1[(48 + k) * C + q4k_gdn_swz32(48 + k, 32 + lc)], t32);
        }
        smP2[r10 * C + q4k_gdn_swz32(r10, lc)]      = -t10;
        smP2[r32 * C + q4k_gdn_swz32(r32, 32 + lc)] = -t32;
        q4_sync(it);
    }

    {
        float zv[4];
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            const int p  = tid + e * NT;
            const int lr = p >> 5;
            const int lc = p & 31;
            const int rr = 32 + lr;
            float     z  = 0.0f;
            for (int k = lc; k < 32; ++k) {
                z = q4_fma(smP1[rr * C + q4k_gdn_swz32(rr, k)], smP2[k * C + q4k_gdn_swz32(k, lc)], z);
            }
            zv[e] = z;
        }
        q4_sync(it);
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            const int p  = tid + e * NT;
            const int lr = p >> 5;
            const int lc = p & 31;
            const int rr = 32 + lr;
            smP1[rr * C + q4k_gdn_swz32(rr, lc)] = zv[e];
        }
        q4_sync(it);
        Q4_UNROLL
        for (int e = 0; e < 4; ++e) {
            const int p  = tid + e * NT;
            const int lr = p >> 5;
            const int lc = p & 31;
            const int rr = 32 + lr;
            float     t  = 0.0f;
            for (int k = 0; k <= lr; ++k) {
                t = q4_fma(smP2[rr * C + q4k_gdn_swz32(rr, 32 + k)], smP1[(32 + k) * C + q4k_gdn_swz32(32 + k, lc)], t);
            }
            smP2[rr * C + q4k_gdn_swz32(rr, lc)] = -t;
        }
        q4_sync(it);
    }

    {
        const int r    = tid >> 2;
        const int col0 = (tid & 3) * 16;
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            ti_reg[j] = smP2[r * C + q4k_gdn_swz32(r, col0 + j)];
        }
    }
    q4_sync(it);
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

#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700) || defined(Q4_MMA_AMD_WMMA)

Q4_DEV uint32_t q4k_gdn_pack_h2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
#else
    return q4p_pack_h2_amd(a, b);
#endif
}

Q4_DEV float q4k_gdn_f16_to_f32(uint16_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    return __half2float(__ushort_as_half(u));
#else
    return q4_f16_to_f32(u);
#endif
}

Q4_DEV float q4k_gdn_tc_expf(float x) {
#if defined(__CUDA_ARCH__) || (defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU))
    return __expf(x);
#else
    return q4x_expf(x);
#endif
}

// Shared Stage 2 (D, A, compact Wq16+scWq, eG, dC, persistent bw/bv) + Stage 3 (block-recursive TI = (I + A)^-1).
// Expects smP1 = acc_kk and smP2 = acc_qk already populated at lds. Returns TI slice in ti_reg[16].
template <int NT, int C>
Q4_DEV void q4k_gdn_wy_mat_stage23(const q4_item & it, unsigned char * lds, const q4a_gdn & a, int t0, int Cc, int h,
                                   const q4k_gdn_wy_tc_vh_ptrs & vp, float * smBw_keep, float * smBv_keep,
                                   float (&ti_reg)[16]) {
    constexpr int CP   = C + 1;
    const int     tid  = it.tid();
    const int     Hv   = a.Hv;
    float *       smP2 = reinterpret_cast<float *>(lds);
    float *       smP1 = smP2 + (size_t) C * CP;
    float *       smGv = smP1 + (size_t) C * CP;
    float *       smBv = smGv + C;
    float *       smBw = smBv + C;

    if (tid < C) {
        smGv[tid] = tid < Cc ? a.g[(size_t) (t0 + tid) * (size_t) Hv + (size_t) h] : 0.0f;
        smBv[tid] = tid < Cc ? a.beta[(size_t) (t0 + tid) * (size_t) Hv + (size_t) h] : 0.0f;
    }
    q4_sync(it);

    // 2-level portable inclusive prefix sum of smGv[0..63] (8 groups of 8 -> 16 adds total, warp-size independent)
    if (tid < 8) {
        const int b0 = tid * 8;
        float     s  = 0.0f;
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            s              = s + smGv[b0 + j];
            smGv[b0 + j]   = s;
        }
        smBw[tid] = s;
    }
    q4_sync(it);
    if (tid == 0) {
        float acc = 0.0f;
        Q4_UNROLL
        for (int g = 0; g < 8; ++g) {
            const float v = smBw[g];
            smBw[g]       = acc;
            acc           = acc + v;
        }
    }
    q4_sync(it);
    if (tid < C) {
        const float gp = smGv[tid] + smBw[tid >> 3];
        smGv[tid]      = gp;
        const float eg = (tid < Cc) ? q4k_gdn_tc_expf(gp) : 0.0f;
        vp.eG[tid]     = eg;
        smBw_keep[tid] = smBv[tid] * eg;
        smBv_keep[tid] = smBv[tid];
    }
    q4_sync(it);
    if (tid < C) {
        vp.dC[tid] = (tid < Cc) ? q4k_gdn_tc_expf(smGv[Cc - 1] - smGv[tid]) : 0.0f;
    }

    // All 256 threads in parallel (4 threads/row x 16 cols/thread): compute D, update smP1, quantize & write Wq16!
    {
        const int   r    = tid >> 2;
        const int   seg  = tid & 3;
        const int   col0 = seg * 16;
        const float gr   = smGv[r];
        const float bvr  = smBv[r];
        float       wq[16];
        float       amax = 0.0f;
        if (r < Cc) {
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                const int s = col0 + j;
                if (s < r) {
                    const float D  = q4k_gdn_tc_expf(gr - smGv[s]);
                    const float wv = D * smP2[r * CP + s];
                    wq[j]          = wv;
                    amax           = q4_max(amax, q4_fabsf(wv));
                    smP1[r * CP + s] = (bvr * D) * smP1[r * CP + s];
                } else if (s == r) {
                    const float wv = smP2[r * CP + r];
                    wq[j]          = wv;
                    amax           = q4_max(amax, q4_fabsf(wv));
                    smP1[r * CP + s] = 0.0f;
                } else {
                    wq[j]            = 0.0f;
                    smP1[r * CP + s] = 0.0f;
                }
            }
        } else {
            Q4_UNROLL
            for (int j = 0; j < 16; ++j) {
                wq[j]                  = 0.0f;
                smP1[r * CP + col0 + j] = 0.0f;
            }
        }
        amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
        amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
        const int   ewq    = q4k_gdn_expo(amax);
        const float wq_inv = (r < Cc) ? q4k_gdn_pow2(-ewq) : 0.0f;
        if (seg == 0) {
            vp.scWq[r] = (r < Cc) ? q4k_gdn_pow2(ewq) : 1.0f;
        }
        uint32_t * wq2 = reinterpret_cast<uint32_t *>(vp.Wq16 + (size_t) r * C + col0);
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            wq2[j] = q4k_gdn_pack_h2(wq[2 * j] * wq_inv, wq[2 * j + 1] * wq_inv);
        }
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

    {
        const int r    = tid >> 2;
        const int col0 = (tid & 3) * 16;
        Q4_UNROLL
        for (int j = 0; j < 16; ++j) {
            ti_reg[j] = smP2[r * CP + col0 + j];
        }
    }
    q4_sync(it);
}

#endif  // (__CUDA_ARCH__ >= 700) || Q4_MMA_AMD_WMMA

#include "q4k_gdn_wy_tc.h"

#if defined(Q4_GPU_SYCL)
void q4s_gdn_conv(sycl::queue & q, const q4a_gdn & a);
void q4s_gdn_prep(sycl::queue & q, const q4a_gdn & a);
void q4s_gdn_scan(sycl::queue & q, const q4a_gdn & a);
void q4s_gdn_scan_fast(sycl::queue & q, const q4a_gdn & a);
void q4s_gdn_wy(sycl::queue & q, const q4a_gdn & a);
void q4s_gdn_out(sycl::queue & q, const q4a_gdn & a);
void q4s_gdn_check(sycl::queue & q);
#endif
