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
    return q4k_gdn_lds_round((size_t) 4 * (size_t) S) + q4k_gdn_lds_round((size_t) 2 * Q4K_GDN_NT);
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
        if (a.snap_base != nullptr && t0 == 0 && t + 1 < T && k1 > 0) {
            float * sp = reinterpret_cast<float *>(a.snap_base + (uint64_t) t * a.snap_stride + a.st.off) +
                         (size_t) c * (size_t) k1;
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

// q4_sum16's tree (design 5.3) over 16 lane values in group-local memory: the bits q4_sum16 gives lane 0 (and every
// lane), without the four shuffle rounds
Q4_DEV float q4k_gdn_sum16(const float * p) {
    return (((p[0] + p[8]) + (p[4] + p[12])) + ((p[2] + p[10]) + (p[6] + p[14]))) +
           (((p[1] + p[9]) + (p[5] + p[13])) + ((p[3] + p[11]) + (p[7] + p[15])));
}

template <int NT, int R>
Q4_DEV void q4k_gdn_scan(const q4_item & it, unsigned char * lds, const q4a_gdn & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_gdn_scan: 64 to Q4_NT_MAX threads, a multiple of 64");
    constexpr int S = 16 * R;  // q4_seg_len(S) = R: lane l holds the canonical segment l of every row dot
    static_assert(R >= 1 && R <= 32 && S % (NT / 16) == 0, "q4k_gdn_scan: S = 16 R, the work-group in one head");
    constexpr int RW = NT / 16;                 // rows per work-group
    constexpr int PF = (2 * S + NT - 1) / NT;   // k and q values each thread stages per token
    const int     T  = a.seq.step->T;
    if (T <= 0) {
        return;
    }
    float * kq = q4_lds_take<float>(lds, 4 * S);  // [2][k | q], token t in half t & 1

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
    if constexpr (R % 4 == 0) {
        Q4_UNROLL
        for (int e = 0; e < R; e += 4) {
            const q4_f4 v = q4_ld_f4(M + e);
            m[e + 0] = v.x; m[e + 1] = v.y; m[e + 2] = v.z; m[e + 3] = v.w;
        }
    } else {
        Q4_UNROLL
        for (int e = 0; e < R; ++e) {
            m[e] = M[e];
        }
    }
    const float scale = 1.0f / q4_sqrtf((float) S);

    // value e of the staged [k | q] of token t
    const auto kq_at = [&](int t, int e) {
        const float * xt = a.x + (size_t) t * (size_t) cd;
        return e < S ? xt[kd + kh * S + e] : xt[kh * S + e - S];
    };
    Q4_UNROLL
    for (int p = 0; p < PF; ++p) {
        const int e = it.tid() + p * NT;
        if (e < 2 * S) {
            kq[e] = kq_at(0, e);
        }
    }
    float g_n = a.g[h], b_n = a.beta[h], v_n = a.x[2 * kd + h * S + j];
    q4_sync(it);

    for (int t = 0; t < T; ++t) {
        const float * buf = kq + (t & 1) * 2 * S;
        float *       nxt = kq + ((t + 1) & 1) * 2 * S;
        const float * kk  = buf + l * R;
        const float * qq  = buf + S + l * R;
        const float   eg  = q4x_expf(g_n);
        const float   bt  = b_n;
        const float   vj  = v_n;
        // the next token's inputs, loaded while this one is computed
        float pf[PF];
        Q4_UNROLL
        for (int p = 0; p < PF; ++p) {
            pf[p] = 0.0f;
        }
        if (t + 1 < T) {
            Q4_UNROLL
            for (int p = 0; p < PF; ++p) {
                const int e = it.tid() + p * NT;
                pf[p]       = e < 2 * S ? kq_at(t + 1, e) : 0.0f;
            }
            g_n = a.g[(size_t) (t + 1) * a.Hv + h];
            b_n = a.beta[(size_t) (t + 1) * a.Hv + h];
            v_n = a.x[(size_t) (t + 1) * cd + 2 * kd + h * S + j];
        }

        float acc = 0.0f;
        Q4_UNROLL
        for (int e = 0; e < R; ++e) {
            m[e] = m[e] * eg;
            acc  = q4x_fma(m[e], kk[e], acc);
        }
        const float d     = q4_sum16(it, acc);
        const float delta = (vj - d) * bt;
        acc               = 0.0f;
        Q4_UNROLL
        for (int e = 0; e < R; ++e) {
            m[e] = m[e] + kk[e] * delta;
            acc  = q4x_fma(m[e], qq[e], acc);
        }
        const float o = q4_sum16(it, acc);
        if (l == 0) {
            a.o[(size_t) t * (size_t) vd + (size_t) (h * S + j)] = o * scale;
        }
        if (a.snap_base != nullptr && t + 1 < T) {
            float * ms = reinterpret_cast<float *>(a.snap_base + (uint64_t) t * a.snap_stride + a.ssm_off) +
                         (size_t) row * S + (size_t) l * R;
            if constexpr (R % 4 == 0) {
                Q4_UNROLL
                for (int e = 0; e < R; e += 4) {
                    q4_st_f4(ms + e, q4_f4{ m[e + 0], m[e + 1], m[e + 2], m[e + 3] });
                }
            } else {
                Q4_UNROLL
                for (int e = 0; e < R; ++e) {
                    ms[e] = m[e];
                }
            }
        }
        if (t + 1 < T) {
            Q4_UNROLL
            for (int p = 0; p < PF; ++p) {
                const int e = it.tid() + p * NT;
                if (e < 2 * S) {
                    nxt[e] = pf[p];  // the other half: last read in token t - 1 before the previous iteration's sync
                }
            }
            q4_sync(it);
        }
    }
    if constexpr (R % 4 == 0) {
        Q4_UNROLL
        for (int e = 0; e < R; e += 4) {
            q4_st_f4(M + e, q4_f4{ m[e + 0], m[e + 1], m[e + 2], m[e + 3] });
        }
    } else {
        Q4_UNROLL
        for (int e = 0; e < R; ++e) {
            M[e] = m[e];
        }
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
