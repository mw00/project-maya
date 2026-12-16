// Project Maya - qwen4moe
//
// q4c_moe.h - the CPU twins of the MoE kernels (src/qwen4moe/gpu/q4k_moe.h, docs/qwen4moe/GPU_DESIGN.md 4.7, row G7
// of section 8), from q4_canon.h as section 5.3 asks:
//   q4c_moe_router      q4k_router: the softmax (the same per-thread striding and q4c_block_sum16), the group mask,
//                       the top-k0 in the total order (probability descending, index ascending), the weights' float-pair
//                       sum, the clamp and sigmoid(sg_logit);
//   q4c_moe_up          q4k_moe_up: act = silu(q4c_gemv_row(gate)) * q4c_gemv_row(up) per slot;
//   q4c_moe_ffn         q4k_moe_down / q4k_moe_combine: d_j = q4c_gemv_row(down row, act) (or the lane row), v_j =
//                       d_j * w_j, the slots added in slot order, then the shared expert;
//   q4c_moe_shared      the shared expert through the generic products (mm, silu * up, mm, times its sigmoid gate),
//                       which the GPU backend runs on G3 and G5; here with q4c_gemv_row so a test has the whole FFN.
// These are the reference of the kernels' class B checks; they take host pointers and strides, never a q4_wdesc's
// device fields, so the same test builds for CUDA and HIP, where the host cannot read the device's weights.
//
// Header only, host code: include q4_canon.h (and q4a_mm.h for q4_wdesc) after src/qwen4moe/gpu/q4_gpu.h, or on its
// own for the CPU lane's use. Build with -ffp-contract=off (the additions must stay separate roundings).

#pragma once

#include "../../../src/qwen4moe/q4_canon.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

// A weight as the CPU twin reads it: the rows of expert e at data + e * expert_stride, or at experts[e] (a table with
// nullptr for an expert that is not resident).
struct q4c_wmat {
    const uint8_t *        data          = nullptr;
    const uint8_t * const * experts      = nullptr;  // a device table's rows (host twins read data instead)
    const uint8_t * const * live         = nullptr;  // residency: nullptr entry = the expert is on the CPU lane
    uint64_t               row_bytes     = 0;
    uint64_t               expert_stride = 0;
    uint32_t               type          = 0;
    int64_t                n_in          = 0;
    int64_t                n_out         = 0;
};

inline q4c_wmat q4c_moe_wmat(const q4_wdesc & w) {
    q4c_wmat m;
    m.data          = w.data;
    m.experts       = w.experts;
    m.live          = w.experts;  // on the device the table is both: its rows come from it too
    m.row_bytes     = w.row_bytes;
    m.expert_stride = w.expert_stride;
    m.type          = w.type;
    m.n_in          = w.n_in;
    m.n_out         = w.n_out;
    return m;
}

inline bool q4c_moe_resident(const q4c_wmat & w, int e) { return w.live == nullptr || w.live[e] != nullptr; }

inline const uint8_t * q4c_moe_rows(const q4c_wmat & w, int e) {
    return w.experts != nullptr ? w.experts[e] : w.data + (uint64_t) e * w.expert_stride;
}

inline const uint8_t * q4c_moe_row(const q4c_wmat & w, int e, int64_t r) {
    return q4c_moe_rows(w, e) + (uint64_t) r * w.row_bytes;
}

// ---------------------------------------------------------------------------------------------------------------
// the router

struct q4c_router_in {
    const float * logits   = nullptr;
    int32_t       ld       = 0;
    const float * sg_logit = nullptr;
    int32_t       T = 0, ne = 0, k0 = 0, k_il = 0, n_groups = 0, n_group_used = 0;
};

// the softmax of one token: the max, q4x_expf, the sum by the per-thread striding and q4c_block_sum16<nt>, e * (1/sum)
inline void q4c_moe_probs(const float * lg, int ne, float * p, int nt) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < ne; ++i) {
        mx = std::fmax(mx, lg[i]);
    }
    std::vector<float> e((size_t) ne);
    std::vector<float> acc((size_t) nt, 0.0f);
    for (int i = 0; i < ne; ++i) {
        e[(size_t) i] = q4x_expf(lg[i] - mx);
    }
    for (int t = 0; t < nt; ++t) {
        for (int i = t; i < ne; i += nt) {
            acc[(size_t) t] = acc[(size_t) t] + e[(size_t) i];
        }
    }
    const float sum = q4c_block_sum16(acc.data(), nt);
    const float inv = 1.0f / sum;
    for (int i = 0; i < ne; ++i) {
        p[(size_t) i] = e[(size_t) i] * inv;
    }
}

// the whole router: sel (T * k0), wts (T * k0), sg (T); probs (T * ne) when asked for
inline void q4c_moe_router(const q4c_router_in & in, int nt, std::vector<int32_t> & sel, std::vector<float> & wts,
                           std::vector<float> & sg, std::vector<float> * probs = nullptr) {
    const int k_il = in.k_il > 0 ? in.k_il : in.k0;
    sel.assign((size_t) ((int64_t) in.T * in.k0), 0);
    wts.assign((size_t) ((int64_t) in.T * in.k0), 0.0f);
    sg.assign((size_t) in.T, 0.0f);
    if (probs) {
        probs->assign((size_t) ((int64_t) in.T * in.ne), 0.0f);
    }
    std::vector<float>   p((size_t) in.ne), pm((size_t) in.ne), gsc((size_t) std::max(in.n_groups, 1));
    std::vector<uint8_t> keep((size_t) std::max(in.n_groups, 1));
    for (int32_t t = 0; t < in.T; ++t) {
        const float * lg = in.logits + (int64_t) t * in.ld;
        q4c_moe_probs(lg, in.ne, p.data(), nt);
        if (probs) {
            std::copy(p.begin(), p.end(), probs->begin() + (int64_t) t * in.ne);
        }
        pm = p;
        if (in.n_groups > 1) {
            const int per = in.ne / in.n_groups;
            for (int gi = 0; gi < in.n_groups; ++gi) {
                const float * gp = p.data() + (int64_t) gi * per;
                std::vector<int32_t> ord((size_t) per);
                for (int k = 0; k < per; ++k) {
                    ord[(size_t) k] = k;
                }
                std::stable_sort(ord.begin(), ord.end(), [gp](int32_t x, int32_t y) { return gp[x] > gp[y]; });
                gsc[(size_t) gi] = gp[ord[0]] + gp[ord[1]];
            }
            std::vector<int32_t> gord((size_t) in.n_groups);
            for (int gi = 0; gi < in.n_groups; ++gi) {
                gord[(size_t) gi] = gi;
            }
            std::stable_sort(gord.begin(), gord.end(),
                             [&gsc](int32_t x, int32_t y) { return gsc[(size_t) x] > gsc[(size_t) y]; });
            std::fill(keep.begin(), keep.end(), (uint8_t) 0);
            for (int j = 0; j < in.n_group_used; ++j) {
                keep[(size_t) gord[(size_t) j]] = 1;
            }
            for (int gi = 0; gi < in.n_groups; ++gi) {
                if (keep[(size_t) gi] == 0) {
                    for (int i = 0; i < per; ++i) {
                        pm[(size_t) (gi * per + i)] = -std::numeric_limits<float>::infinity();
                    }
                }
            }
        }
        for (int j = 0; j < in.k0; ++j) {
            int32_t best = -1;
            for (int i = 0; i < in.ne; ++i) {
                if (best < 0 || pm[(size_t) i] > pm[(size_t) best]) {
                    best = i;
                }
            }
            sel[(int64_t) t * in.k0 + j] = best;
            pm[(size_t) best]             = -std::numeric_limits<float>::infinity();
        }
        float sp = p[(size_t) sel[(int64_t) t * in.k0]];
        float c2 = 0.0f;
        for (int j = 1; j < in.k0; ++j) {
            const float wv  = p[(size_t) sel[(int64_t) t * in.k0 + j]];
            const float tt  = sp + wv;
            const float z   = tt - sp;
            const float err = (sp - (tt - z)) + (wv - z);
            c2              = c2 + err;
            sp              = tt;
        }
        const float wclamp = std::fmax(sp + c2, 6.103515625e-5f);
        for (int j = 0; j < in.k0; ++j) {
            wts[(int64_t) t * in.k0 + j] = p[(size_t) sel[(int64_t) t * in.k0 + j]] / wclamp;
        }
        sg[(size_t) t] = q4x_sigmoid(in.sg_logit[t]);
        (void) k_il;
    }
}

// A reference router with the reference's own arithmetic (q4_ref.cpp:1620-1747): the softmax sums in double with the
// platform's exp, the selection sorts with std::stable_sort (a defined tie order, the reference's is not), the weight
// sum is a double sum. Selections compare in class S (a step whose k-th and (k+1)-th masked probabilities differ by at
// most 1e-5 relative is flagged), weights and probabilities in U(8).
struct q4c_router_ref {
    std::vector<int32_t> sel, order;
    std::vector<float>   wts, probs, sg, pmask;  // pmask: the probabilities after the group mask (T * ne)
};

inline void q4c_moe_router_ref(const q4c_router_in & in, q4c_router_ref & r) {
    r.sel.assign((size_t) ((int64_t) in.T * in.k0), 0);
    r.wts.assign((size_t) ((int64_t) in.T * in.k0), 0.0f);
    r.probs.assign((size_t) ((int64_t) in.T * in.ne), 0.0f);
    r.order.assign((size_t) ((int64_t) in.T * in.ne), 0);
    r.pmask.assign((size_t) ((int64_t) in.T * in.ne), 0.0f);
    r.sg.assign((size_t) in.T, 0.0f);
    std::vector<float> pm((size_t) in.ne);
    for (int32_t t = 0; t < in.T; ++t) {
        const float * lg = in.logits + (int64_t) t * in.ld;
        float         mx = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < in.ne; ++i) {
            mx = std::max(mx, lg[i]);
        }
        double sum = 0.0;
        for (int i = 0; i < in.ne; ++i) {
            const float e                    = (float) std::exp(lg[i] - mx);
            r.probs[(int64_t) t * in.ne + i] = e;
            sum += (double) e;
        }
        const float inv = (float) (1.0 / sum);
        for (int i = 0; i < in.ne; ++i) {
            r.probs[(int64_t) t * in.ne + i] *= inv;
        }
        pm.assign(r.probs.begin() + (int64_t) t * in.ne, r.probs.begin() + (int64_t) (t + 1) * in.ne);
        if (in.n_groups > 1) {
            const int per = in.ne / in.n_groups;
            std::vector<int32_t> gord((size_t) in.n_groups);
            std::vector<float>   gsc((size_t) in.n_groups);
            for (int gi = 0; gi < in.n_groups; ++gi) {
                std::vector<int32_t> ord((size_t) per);
                for (int k = 0; k < per; ++k) {
                    ord[(size_t) k] = k;
                }
                const float * gp = pm.data() + (int64_t) gi * per;
                std::sort(ord.begin(), ord.end(), [gp](int32_t x, int32_t y) { return gp[x] > gp[y]; });
                double s = 0.0;
                s += (double) gp[ord[0]];
                s += (double) gp[ord[1]];
                gsc[(size_t) gi] = (float) s;
            }
            for (int gi = 0; gi < in.n_groups; ++gi) {
                gord[(size_t) gi] = gi;
            }
            std::stable_sort(gord.begin(), gord.end(),
                             [&gsc](int32_t x, int32_t y) { return gsc[(size_t) x] > gsc[(size_t) y]; });
            std::vector<uint8_t> keep((size_t) in.n_groups, 0);
            for (int j = 0; j < in.n_group_used; ++j) {
                keep[(size_t) gord[(size_t) j]] = 1;
            }
            for (int gi = 0; gi < in.n_groups; ++gi) {
                if (keep[(size_t) gi] == 0) {
                    for (int i = 0; i < per; ++i) {
                        pm[(size_t) (gi * per + i)] = -std::numeric_limits<float>::infinity();
                    }
                }
            }
        }
        int32_t * o = r.order.data() + (int64_t) t * in.ne;
        for (int i = 0; i < in.ne; ++i) {
            o[i] = i;
        }
        std::stable_sort(o, o + in.ne, [&pm](int32_t x, int32_t y) { return pm[(size_t) x] > pm[(size_t) y]; });
        std::copy(pm.begin(), pm.end(), r.pmask.begin() + (int64_t) t * in.ne);
        double sumw = 0.0;
        for (int j = 0; j < in.k0; ++j) {
            r.sel[(int64_t) t * in.k0 + j] = o[j];
            sumw += (double) r.probs[(int64_t) t * in.ne + o[j]];
        }
        const float wsum   = (float) sumw;
        const float wclamp = std::max(wsum, 6.103515625e-5f);
        for (int j = 0; j < in.k0; ++j) {
            r.wts[(int64_t) t * in.k0 + j] = r.probs[(int64_t) t * in.ne + o[j]] / wclamp;
        }
        r.sg[(size_t) t] = 1.0f / (1.0f + (float) std::exp(-in.sg_logit[t]));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// the routed experts and the combine

// act[i] = silu(gate row i) * up row i of expert e (4.7; rows i and n_ff + i of a merged tensor)
inline void q4c_moe_up(const q4c_wmat & gu, const q4c_wmat & gate, const q4c_wmat & up, const float * x, int64_t n_embd,
                       int64_t n_ff, int e, float * act) {
    const bool    merged = gu.data != nullptr || gu.experts != nullptr;
    const q4c_wmat & wg  = merged ? gu : gate;
    const q4c_wmat & wu  = merged ? gu : up;
    for (int64_t i = 0; i < n_ff; ++i) {
        const float g = q4c_gemv_row(wg.type, q4c_moe_row(wg, e, i), x, n_embd);
        const float u = q4c_gemv_row(wu.type, q4c_moe_row(wu, e, merged ? i + n_ff : i), x, n_embd);
        act[i]        = q4x_silu(g) * u;
    }
}

// The routed experts of one layer (4.7): the act rows of the first k_il slots, each slot's d row (the kernel's dot, or
// the lane row when the expert is not resident), v_j = d_j * w_j, the slots added in slot order, the shared expert
// added. act and lane are the kernels' buffers ([T * k0][lda], [T * k0][ldlane]); out is [T][ldo].
inline void q4c_moe_ffn(const q4c_wmat & gu, const q4c_wmat & gate, const q4c_wmat & up, const q4c_wmat & down,
                        const float * cur, int32_t T, int32_t ldx, int32_t n_embd, int32_t n_ff,
                        const int32_t * sel, int32_t lsel, int32_t k0, int32_t k_il, const float * wts, int32_t lwt,
                        const float * sh, int32_t ldh, float * out, int32_t ldo, float * act, int32_t lda,
                        float * lane, int32_t ldlane, bool fill_lane = false) {
    for (int32_t t = 0; t < T; ++t) {
        const float * x = cur + (int64_t) t * ldx;
        for (int32_t j = 0; j < k_il; ++j) {
            const int e = sel[(int64_t) t * lsel + j];
            if (!q4c_moe_resident(down, e)) {
                continue;  // the CPU lane computed this slot's d row
            }
            q4c_moe_up(gu, gate, up, x, n_embd, n_ff, e, act + (int64_t) (t * k0 + j) * lda);
        }
        // the prefill's d rows: every resident slot's row into the lane buffer (q4k_moe_down_slots)
        if (fill_lane) {
            for (int32_t j = 0; j < k_il; ++j) {
                const int   slot = t * k0 + j;
                const int   e    = sel[(int64_t) t * lsel + j];
                if (!q4c_moe_resident(down, e)) {
                    continue;
                }
                for (int32_t r = 0; r < n_embd; ++r) {
                    lane[(int64_t) slot * ldlane + r] =
                        q4c_gemv_row(down.type, q4c_moe_row(down, e, r), act + (int64_t) slot * lda, n_ff);
                }
            }
        }
        float * o = out + (int64_t) t * ldo;
        for (int32_t r = 0; r < n_embd; ++r) {
            float moe = 0.0f;
            for (int32_t j = 0; j < k_il; ++j) {
                const int   slot = t * k0 + j;
                const int   e    = sel[(int64_t) t * lsel + j];
                const float d    = q4c_moe_resident(down, e)
                                       ? q4c_gemv_row(down.type, q4c_moe_row(down, e, r), act + (int64_t) slot * lda, n_ff)
                                       : lane[(int64_t) slot * ldlane + r];
                const float v = d * wts[(int64_t) t * lwt + j];
                moe           = j == 0 ? v : moe + v;
            }
            o[r] = moe + sh[(int64_t) t * ldh + r];
        }
    }
}

// The shared expert through the generic products (4.7): mm(up), mm(gate), silu(gate) * up, mm(down), times the
// sigmoid gate sg[t]. sh is [T][ldh].
inline void q4c_moe_shared(const q4c_wmat & gate_sh, const q4c_wmat & up_sh, const q4c_wmat & down_sh, const float * cur,
                           int32_t T, int32_t ldx, int32_t n_embd, int32_t n_sh, const float * sg, float * sh,
                           int32_t ldh) {
    std::vector<float> u((size_t) n_sh), g((size_t) n_sh), a((size_t) n_sh);
    for (int32_t t = 0; t < T; ++t) {
        const float * x = cur + (int64_t) t * ldx;
        for (int32_t i = 0; i < n_sh; ++i) {
            u[(size_t) i] = q4c_gemv_row(up_sh.type, q4c_moe_row(up_sh, 0, i), x, n_embd);
            g[(size_t) i] = q4c_gemv_row(gate_sh.type, q4c_moe_row(gate_sh, 0, i), x, n_embd);
        }
        for (int32_t i = 0; i < n_sh; ++i) {
            a[(size_t) i] = q4x_silu(g[(size_t) i]) * u[(size_t) i];
        }
        for (int32_t r = 0; r < n_embd; ++r) {
            const float v          = q4c_gemv_row(down_sh.type, q4c_moe_row(down_sh, 0, r), a.data(), n_sh);
            sh[(int64_t) t * ldh + r] = v * sg[t];
        }
    }
}

// The CPU lane's down rows of the slots whose expert is not resident (q4_dev_lane.cpp's arithmetic): act from
// q4c_moe_up, then the canonical dot per output row, into lane[slot].
inline void q4c_moe_lane(const q4c_wmat & gu, const q4c_wmat & gate, const q4c_wmat & up, const q4c_wmat & down,
                         const float * cur, int32_t T, int32_t ldx, int32_t n_embd, int32_t n_ff, const int32_t * sel,
                         int32_t lsel, int32_t k0, int32_t k_il, float * act, int32_t lda, float * lane,
                         int32_t ldlane) {
    std::vector<float> a((size_t) n_ff);
    for (int32_t t = 0; t < T; ++t) {
        const float * x = cur + (int64_t) t * ldx;
        for (int32_t j = 0; j < k_il; ++j) {
            const int   e    = sel[(int64_t) t * lsel + j];
            const int   slot = t * k0 + j;
            if (q4c_moe_resident(down, e)) {
                continue;
            }
            q4c_moe_up(gu, gate, up, x, n_embd, n_ff, e, a.data());
            for (int32_t r = 0; r < n_embd; ++r) {
                lane[(int64_t) slot * ldlane + r] = q4c_gemv_row(down.type, q4c_moe_row(down, e, r), a.data(), n_ff);
            }
            if (act != nullptr) {
                std::copy(a.begin(), a.end(), act + (int64_t) slot * lda);
            }
        }
    }
}
