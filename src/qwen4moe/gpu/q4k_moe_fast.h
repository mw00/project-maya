// Project Maya - qwen4moe
//
// gpu/q4k_moe_fast.h - On-device MoE tile planner (filtered by per-device expert mask), dynamic vectorized SwiGLU,
// deterministic local slot-order weighted accumulation, and vectorized float4 residual add. Uses only q4_gpu.h
// primitives (no raw CUDA/HIP calls, no __global__).
#pragma once

#include "q4_gpu.h"
#include "q4a_fast.h"
#include "q4a_moe.h"

constexpr size_t q4kf_moe_router_lds = (size_t) (512u + 512u + 64u + 64u + 32u + 16u + 16u) * 4u;  // 4864 B
constexpr size_t q4kf_moe_plan_lds   = (size_t) 5u * 512u * sizeof(int32_t);                       // 10240 B

struct q4kf_rpick {
    float   v;
    int32_t i;
};

Q4_DEV q4kf_rpick q4kf_rpick_better(q4kf_rpick a, q4kf_rpick b) {
    if (b.v > a.v) {
        return b;
    }
    if (b.v < a.v) {
        return a;
    }
    return b.i < a.i ? b : a;
}

Q4_DEV q4kf_rpick q4kf_rpick16(const q4_item & it, q4kf_rpick p) {
    Q4_UNROLL
    for (int o = 8; o > 0; o >>= 1) {
        q4kf_rpick q;
        q.v = q4_shfl_xor(it, p.v, o);
        q.i = q4_shfl_xor(it, p.i, o);
        p   = q4kf_rpick_better(p, q);
    }
    return p;
}

template <int NT>
Q4_DEV q4kf_rpick q4kf_rpick_block(const q4_item & it, q4kf_rpick p, float * redf, int32_t * redi) {
    static_assert(NT == 256, "q4kf_rpick_block: 256 threads");
    constexpr int NG = NT / 16;
    p                = q4kf_rpick16(it, p);
    if (q4_lane16(it) == 0) {
        redf[it.tid() >> 4] = p.v;
        redi[it.tid() >> 4] = p.i;
    }
    q4_sync(it);
    const int  l = q4_lane16(it);
    q4kf_rpick q;
    q.v = l < NG ? redf[l] : q4_neg_inf();
    q.i = l < NG ? redi[l] : 0x7fffffff;
    p   = q4kf_rpick16(it, q);
    q4_sync(it);
    return p;
}

// One work-group per token (NT = 256, ne <= 512, n_groups <= 64, k0 <= 32).
// Bit-identical to q4k_router, and safely skips sg when a.sg_logit == nullptr.
template <int NT>
Q4_DEV void q4k_moe_router_fast(const q4_item & it, unsigned char * lds, const q4a_router & a) {
    static_assert(NT == 256, "q4k_moe_router_fast: 256 threads");
    float *   p     = q4_lds_take<float>(lds, 512u);
    float *   pm    = q4_lds_take<float>(lds, 512u);
    float *   gsc   = q4_lds_take<float>(lds, 64u);
    int32_t * gkeep = q4_lds_take<int32_t>(lds, 64u);
    int32_t * psel  = q4_lds_take<int32_t>(lds, 32u);
    float *   redf  = q4_lds_take<float>(lds, 16u);
    int32_t * redi  = q4_lds_take<int32_t>(lds, 16u);

    const int     t   = it.bx();
    const int     tid = it.tid();
    const float * lg  = a.logits + (int64_t) t * a.ld;

    float mx = q4_neg_inf();
    for (int i = tid; i < a.ne; i += NT) {
        mx = fmaxf(mx, lg[i]);
    }
    mx = q4_block_max<NT>(it, mx, redf);
    float acc = 0.0f;
    for (int i = tid; i < a.ne; i += NT) {
        const float e = q4x_expf(lg[i] - mx);
        pm[i]         = e;
        acc           = acc + e;
    }
    const float sum = q4_block_sum16<NT>(it, acc, redf);
    const float inv = 1.0f / sum;
    for (int i = tid; i < a.ne; i += NT) {
        const float pi = pm[i] * inv;
        p[i]           = pi;
        pm[i]          = pi;
    }
    q4_sync(it);

    if (a.n_groups > 1) {
        const int per = a.ne / a.n_groups;
        for (int gi = 0; gi < a.n_groups; ++gi) {
            const int  base = gi * per;
            q4kf_rpick p1;
            p1.v = q4_neg_inf();
            p1.i = 0x7fffffff;
            for (int k = tid; k < per; k += NT) {
                q4kf_rpick c;
                c.v = p[base + k];
                c.i = k;
                p1  = q4kf_rpick_better(p1, c);
            }
            p1 = q4kf_rpick_block<NT>(it, p1, redf, redi);
            q4kf_rpick p2;
            p2.v = q4_neg_inf();
            p2.i = 0x7fffffff;
            for (int k = tid; k < per; k += NT) {
                if (k == p1.i) {
                    continue;
                }
                q4kf_rpick c;
                c.v = p[base + k];
                c.i = k;
                p2  = q4kf_rpick_better(p2, c);
            }
            p2 = q4kf_rpick_block<NT>(it, p2, redf, redi);
            if (tid == 0) {
                gsc[gi] = p1.v + p2.v;
            }
            q4_sync(it);
        }
        for (int gi = tid; gi < a.n_groups; gi += NT) {
            int rank = 0;
            for (int j = 0; j < a.n_groups; ++j) {
                if (gsc[j] > gsc[gi] || (gsc[j] == gsc[gi] && j < gi)) {
                    ++rank;
                }
            }
            gkeep[gi] = rank < a.n_group_used ? 1 : 0;
        }
        q4_sync(it);
        for (int i = tid; i < a.ne; i += NT) {
            if (gkeep[i / per] == 0) {
                pm[i] = q4_neg_inf();
            }
        }
        q4_sync(it);
    }

    for (int j = 0; j < a.k0; ++j) {
        q4kf_rpick c;
        c.v = q4_neg_inf();
        c.i = 0x7fffffff;
        for (int i = tid; i < a.ne; i += NT) {
            q4kf_rpick x;
            x.v = pm[i];
            x.i = i;
            c   = q4kf_rpick_better(c, x);
        }
        c = q4kf_rpick_block<NT>(it, c, redf, redi);
        if (tid == 0) {
            psel[j]                       = c.i;
            a.sel[(int64_t) t * a.k0 + j] = c.i;
        }
        for (int i = tid; i < a.ne; i += NT) {
            if (i == c.i) {
                pm[i] = q4_neg_inf();
            }
        }
        q4_sync(it);
    }

    float sp = p[psel[0]];
    float c2 = 0.0f;
    for (int j = 1; j < a.k0; ++j) {
        const float wv  = p[psel[j]];
        const float tt  = sp + wv;
        const float z   = tt - sp;
        const float err = (sp - (tt - z)) + (wv - z);
        c2              = c2 + err;
        sp              = tt;
    }
    const float wclamp = fmaxf(sp + c2, 6.103515625e-5f);
    for (int j = tid; j < a.k0; j += NT) {
        a.wts[(int64_t) t * a.k0 + j] = p[psel[j]] / wclamp;
    }
    if (tid == 0 && a.sg_logit != nullptr && a.sg != nullptr) {
        a.sg[t] = q4x_sigmoid(a.sg_logit[t]);
    }
    if (a.counts != nullptr) {
        const int nk = a.k_il > 0 && a.k_il < a.k0 ? a.k_il : a.k0;
        for (int j = tid; j < nk; j += NT) {
            q4_atomic_add(&a.counts[psel[j]], 1);
        }
    }
}

// 1-CTA on-device MoE tile planner (NT = 256, supports ne <= 512).
template <int NT>
Q4_DEV void q4k_moe_plan_dev(const q4_item & it, unsigned char * lds, const q4a_moe_plan & a) {
    static_assert(NT == 256, "q4k_moe_plan_dev: 256 threads");
    int32_t * cnt  = q4_lds_take<int32_t>(lds, 512);
    int32_t * off  = q4_lds_take<int32_t>(lds, 512);
    int32_t * cur  = q4_lds_take<int32_t>(lds, 512);
    int32_t * toff = q4_lds_take<int32_t>(lds, 512);
    int32_t * ttmp = q4_lds_take<int32_t>(lds, 512);

    const int tid     = it.tid();
    const int n_slots = a.T * a.k0;
    for (int e = tid; e < 512; e += NT) {
        cnt[e] = 0;
    }
    for (int s = tid; s < n_slots; s += NT) {
        a.slot_pos[s] = -1;
    }
    q4_sync(it);

    for (int s = tid; s < n_slots; s += NT) {
        if ((s % a.k0) < a.k_il) {
            const int e = a.sel[s];
            if (e >= 0 && e < a.ne && (a.dev_mask == nullptr || a.dev_mask[e] != 0)) {
                q4_atomic_add(&cnt[e], 1);
            }
        }
    }
    q4_sync(it);

    const int tw = a.tw;
    for (int e = tid; e < 512; e += NT) {
        const int c = e < a.ne ? cnt[e] : 0;
        off[e]      = c;
        toff[e]     = c > 0 ? ((c + tw - 1) / tw) : 0;
    }
    q4_sync(it);

    // 9-step Hillis-Steele inclusive scan over 512 entries (odd count -> lands in cur / ttmp)
    int32_t * s0 = off;
    int32_t * d0 = cur;
    int32_t * s1 = toff;
    int32_t * d1 = ttmp;
    Q4_UNROLL
    for (int dist = 1; dist < 512; dist <<= 1) {
        Q4_UNROLL
        for (int k = 0; k < 2; ++k) {
            const int e = tid + k * NT;
            d0[e]       = e >= dist ? (s0[e] + s0[e - dist]) : s0[e];
            d1[e]       = e >= dist ? (s1[e] + s1[e - dist]) : s1[e];
        }
        q4_sync(it);
        int32_t * t = s0;
        s0          = d0;
        d0          = t;
        t           = s1;
        s1          = d1;
        d1          = t;
    }
    // Now s0 == cur (inclusive cnt scan) and s1 == ttmp (inclusive tile scan)
    const int n_local = a.ne > 0 ? s0[a.ne - 1] : 0;
    const int n_tiles = a.ne > 0 ? s1[a.ne - 1] : 0;
    for (int e = tid; e < a.ne; e += NT) {
        const int c  = cnt[e];
        const int nt = c > 0 ? ((c + tw - 1) / tw) : 0;
        off[e]       = s0[e] - c;
        toff[e]      = s1[e] - nt;
    }
    if (tid == 0) {
        a.meta[0] = n_local;
        a.meta[1] = n_tiles;
    }
    q4_sync(it);

    for (int e = tid; e < a.ne; e += NT) {
        cur[e] = off[e];
    }
    q4_sync(it);

    for (int s = tid; s < n_slots; s += NT) {
        if ((s % a.k0) < a.k_il) {
            const int e = a.sel[s];
            if (e >= 0 && e < a.ne && (a.dev_mask == nullptr || a.dev_mask[e] != 0)) {
                const int pos = q4_atomic_add(&cur[e], 1);
                a.tok_in[pos] = s / a.k0;
                a.cexp[pos]   = e;
                a.slot_pos[s] = pos;
            }
        }
    }
    for (int e = tid; e < a.ne; e += NT) {
        const int c = cnt[e];
        if (c > 0) {
            const int b0 = off[e];
            const int t0 = toff[e];
            for (int j = 0; j < c; j += tw) {
                const int ti        = t0 + j / tw;
                const int nc        = c - j < tw ? c - j : tw;
                a.tiles[3 * ti + 0] = e;
                a.tiles[3 * ti + 1] = b0 + j;
                a.tiles[3 * ti + 2] = nc;
            }
        }
    }
}

// Dynamic vectorized SwiGLU over rows [0, meta[0]) of gu[row][2 * n_ff] -> act[row][n_ff].
// Expects n_ff % 4 == 0; grid-stride 1D over float4 elements.
template <int NT>
Q4_DEV void q4k_swiglu_dyn(const q4_item & it, const float * gu, float * act, const int32_t * meta, int32_t n_ff) {
    const int      n_rows = meta[0];
    const int      nf4    = n_ff >> 2;
    const uint64_t total  = (uint64_t) n_rows * (uint64_t) nf4;
    const uint64_t step   = (uint64_t) it.nbx() * (uint64_t) NT;
    for (uint64_t i = (uint64_t) it.bx() * (uint64_t) NT + (uint64_t) it.tid(); i < total; i += step) {
        const int   row = (int) (i / (uint64_t) nf4);
        const int   c   = (int) (i % (uint64_t) nf4) * 4;
        const q4_f4 g   = q4_ld_f4(gu + (int64_t) row * (2 * n_ff) + c);
        const q4_f4 u   = q4_ld_f4(gu + (int64_t) row * (2 * n_ff) + n_ff + c);
        q4_st_f4(act + (int64_t) row * n_ff + c,
                 q4_f4{ g.x * q4_sigmoid_fast(g.x) * u.x, g.y * q4_sigmoid_fast(g.y) * u.y,
                        g.z * q4_sigmoid_fast(g.z) * u.z, g.w * q4_sigmoid_fast(g.w) * u.w });
    }
}

// Deterministic per-token weighted sum of local routed experts (plus optional shared expert).
// Grid (T, ceil(E / (4 * NT))), E % 4 == 0.
template <int NT>
Q4_DEV void q4k_moe_accum_local(const q4_item & it, const q4a_moe_accum & a) {
    const int tok = it.bx();
    const int c   = (it.by() * NT + it.tid()) * 4;
    if (tok >= a.T || c >= a.E) {
        return;
    }
    const int     base = tok * a.k0;
    float         s0   = 0.0f;
    float         s1   = 0.0f;
    float         s2   = 0.0f;
    float         s3   = 0.0f;
    bool          hit  = (a.sh != nullptr);
    for (int j = 0; j < a.k_il; ++j) {
        const int pos = a.slot_pos[base + j];
        if (pos >= 0) {
            hit           = true;
            const float w = a.wts[base + j];
            const q4_f4 v = q4_ld_f4(a.down + (int64_t) pos * a.E + c);
            s0 += v.x * w;
            s1 += v.y * w;
            s2 += v.z * w;
            s3 += v.w * w;
        }
    }
    if (a.add_to_y != 0u) {
        if (!hit) {
            return;
        }
        const q4_f4 prev = q4_ld_f4(a.y + (int64_t) tok * a.E + c);
        s0 += prev.x;
        s1 += prev.y;
        s2 += prev.z;
        s3 += prev.w;
    }
    if (a.sh != nullptr) {
        const float g = a.sg[tok];
        const q4_f4 v = q4_ld_f4(a.sh + (int64_t) tok * a.E + c);
        s0 += v.x * g;
        s1 += v.y * g;
        s2 += v.z * g;
        s3 += v.w * g;
    }
    q4_st_f4(a.y + (int64_t) tok * a.E + c, q4_f4{ s0, s1, s2, s3 });
}

// Vectorized float4 in-place add: dst[i] += src[i] for i < n (n % 4 == 0).
template <int NT>
Q4_DEV void q4k_vec_add_f4(const q4_item & it, float * dst, const float * src, uint64_t n) {
    const uint64_t n4   = n >> 2;
    const uint64_t step = (uint64_t) it.nbx() * (uint64_t) NT;
    for (uint64_t i = (uint64_t) it.bx() * (uint64_t) NT + (uint64_t) it.tid(); i < n4; i += step) {
        const q4_f4 a = q4_ld_f4(dst + i * 4u);
        const q4_f4 b = q4_ld_f4(src + i * 4u);
        q4_st_f4(dst + i * 4u, q4_f4{ a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w });
    }
}
