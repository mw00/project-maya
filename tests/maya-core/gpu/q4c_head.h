// Project Maya - qwen4moe
//
// q4c_head.h - the CPU twins of the G11 kernels (docs/maya-core/GPU_DESIGN.md 4.11, 6.4; tests/maya-core/gpu/
// test_head.cpp), written from q4_canon.h as every package writes its own:
//
//   q4c_head_sumsq(x, n, nt)          the canonical sum of squares over nt threads: thread t runs one q4x_fma chain
//                                    over the segments t, t + nt, ... of q4c_seg_len(n) values, then
//                                    q4c_block_sum16            (q4k_sumsq, gpu/q4k_head.h)
//   q4c_head_scale(ss, n, eps)       1 / sqrt(ss / n + eps)     (q4k_norm_scale)
//   q4c_head_mtp_in(...)             the MTP block's input rows: hn = norm(h row) * hnorm[s], en = norm(e) * enorm,
//                                    cat = [en ; hn_s]           (q4k_mtp_in)
//   q4c_head_draft_pick(...)         the top-k of a logits row, its top id, its probability among the top k and the
//                                    stop flag                   (q4k_draft_pick)
//
// The comparisons are the kernel's total order (logit descending, id ascending, an empty slot last, a NaN after every
// number), so both sides select the same sets; the kernels must match these bit for bit except for the NaN payloads
// (class B). Header only; build with -ffp-contract=off, as the kernel tests are.

#pragma once

#include "q4_canon.h"
#include "q4_exact.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

// the canonical sum of squares of x[0..n) over nt threads (q4k_sumsq)
inline float q4c_head_sumsq(const float * x, int64_t n, int nt) {
    const int64_t lr = q4c_seg_len(n);
    std::vector<float> v((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        float s = 0.0f;
        for (int64_t seg = t; seg * lr < n; seg += nt) {
            const int64_t e1 = seg * lr + lr < n ? seg * lr + lr : n;
            for (int64_t e = seg * lr; e < e1; ++e) {
                s = q4x_fma(x[e], x[e], s);
            }
        }
        v[(size_t) t] = s;
    }
    return q4c_block_sum16(v.data(), nt);
}

// the reference's scale for a row with the sum of squares ss
inline float q4c_head_scale(float ss, int64_t n, float eps) {
    const float mean = ss / (float) n;
    return 1.0f / std::sqrt(mean + eps);
}

// the MTP block's input: hn [T][hc][n], cat [T*hc][2n] (h, e and the gates as q4a_head has them)
inline void q4c_head_mtp_in(const float * h, const float * e, const float * hnorm, const float * enorm, float eps,
                            int hc, int64_t n, int64_t T, int nt, float * hn, float * cat) {
    for (int64_t t = 0; t < T; ++t) {
        const float * et = e + t * n;
        const float   ce = q4c_head_scale(q4c_head_sumsq(et, n, nt), n, eps);
        for (int s = 0; s < hc; ++s) {
            const float * hs = h + (t * hc + s) * n;
            const float   ch = q4c_head_scale(q4c_head_sumsq(hs, n, nt), n, eps);
            float *       cc = cat + (t * hc + s) * 2 * n;
            for (int64_t i = 0; i < n; ++i) {
                const float en = (et[i] * ce) * enorm[i];
                const float hh = (hs[i] * ch) * hnorm[s * n + i];
                cc[i]     = en;
                cc[n + i] = hh;
                if (hn != nullptr) {
                    hn[(t * hc + s) * n + i] = hh;
                }
            }
        }
    }
}

// the kernel's order: logit descending, id ascending, an empty slot (id -1) last, a NaN after every number
inline bool q4c_head_before(float av, int32_t ai, float bv, int32_t bi) {
    if (ai < 0) {
        return false;
    }
    if (bi < 0) {
        return true;
    }
    const bool an = av != av, bn = bv != bv;
    if (an || bn) {
        return an != bn ? bn : ai < bi;
    }
    return av > bv || (av == bv && ai < bi);
}

struct q4c_draft {
    int32_t tok  = -1;
    float   p_top = 0.0f;
    bool    stop  = false;
};

// one draft pick: the top-k list of the row by q4c_head_before, p_top = 1 / sum of q4x_expf(l_j - l_0) over it in
// rank order, the top id when p_top >= p_min and the stop otherwise (q4k_draft_pick, without the parallel merge)
inline q4c_draft q4c_head_draft_pick(const float * logits, int64_t n_vocab, int k, float p_min) {
    std::vector<std::pair<float, int32_t>> top;
    top.reserve((size_t) k);
    for (int64_t i = 0; i < n_vocab; ++i) {
        const std::pair<float, int32_t> c{ logits[i], (int32_t) i };
        // insertion into the k best, the kernel's order (identical bits: no arithmetic here)
        size_t p = 0;
        while (p < top.size() &&
               !q4c_head_before(c.first, c.second, top[p].first, top[p].second)) {
            ++p;
        }
        if (p < (size_t) k) {
            top.insert(top.begin() + (long) p, c);
            if (top.size() > (size_t) k) {
                top.pop_back();
            }
        }
    }
    q4c_draft d;
    const int cnt = k < (int) n_vocab ? k : (int) n_vocab;
    if (cnt < 1 || top.empty()) {
        return d;
    }
    const float mx = top[0].first;
    float       sum = 0.0f;
    for (int j = 0; j < cnt; ++j) {
        sum += q4x_expf(top[(size_t) j].first - mx);
    }
    d.p_top = 1.0f / sum;
    if (d.p_top < p_min) {
        d.stop = true;
    } else {
        d.tok = top[0].second;
    }
    return d;
}
