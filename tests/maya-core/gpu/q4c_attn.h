// Project Maya - qwen4moe
//
// q4c_attn.h - the CPU twins of the QSA indexer and attention kernels (gpu/q4k_qsa.h, gpu/q4k_attn.h;
// docs/maya-core/GPU_DESIGN.md 4.8, 5.3): the same arithmetic in the same order on the host, built from q4_canon.h,
// q4_exact.h and the G1 RoPE twin, so a kernel's output equals its twin's bit for bit (class B). They read and write
// the same argument structs (q4a_attn.h) over host copies of the buffers. The KV types go through the library's own
// conversions (q4::fp32_to_fp16, q4::quantize_row(T_Q8_0), q4::dequantize_row), not the kernels' helpers, so the
// stored K, V and indexer keys are checked against an independent writer. The selection twin sorts by (score
// descending, pool ascending) instead of the kernel's radix select.

#pragma once

#include "gpu/q4a_attn.h"
#include "q4_canon.h"
#include "q4_dev_step.h"  // q4_rope_rotate
#include "q4_exact.h"
#include "q4_gguf.h"
#include "q4_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace q4c {

inline float ninf() {
    return -std::numeric_limits<float>::infinity();
}

// a row of the KV type in FP32
inline void kv_row(uint32_t kt, const uint8_t * row, int n, float * y) {
    q4::dequantize_row(kt, row, y, n);
}

inline std::vector<float> kv_row(uint32_t kt, const uint8_t * row, int n) {
    std::vector<float> y((size_t) n);
    kv_row(kt, row, n, y.data());
    return y;
}

// x written as a row of the KV type
inline void kv_put(uint32_t kt, const float * x, uint8_t * row, int n) {
    if (kt == q4a_kv_f16) {
        for (int i = 0; i < n; ++i) {
            const uint16_t h = q4::fp32_to_fp16(x[i]);
            std::memcpy(row + 2 * i, &h, 2);
        }
    } else {
        q4::quantize_row(kt, x, row, n);
    }
}

// x rounded through the KV type
inline void kv_round(uint32_t kt, float * x, int n) {
    std::vector<uint8_t> b((size_t) q4a_kv_row_bytes(kt, n));
    kv_put(kt, x, b.data(), n);
    kv_row(kt, b.data(), n, x);
}

// RMSNorm (canonical dot), times w, RoPE (q4_rope_rotate) with a row of n_rot floats (none: rope == nullptr)
inline void norm_rope(float * x, int n, float eps, const float * w, const float * rope, int n_rot) {
    const float ss    = q4c_dot16(x, x, n);
    const float scale = 1.0f / std::sqrt(ss / (float) n + eps);
    for (int i = 0; i < n; ++i) {
        const float y = x[i] * scale;
        x[i]          = y * w[i];
    }
    if (rope && n_rot > 0) {
        q4_rope_rotate(rope, n_rot, x);
    }
}

inline void attn_prep(const q4a_attn_prep & a) {
    const q4_step & st = *a.seq.step;
    const int       hd = a.kv.hd, nkv = a.kv.nkv;
    std::vector<float> x((size_t) std::max(hd, a.idim));
    for (int t = 0; t < st.T; ++t) {
        const float * rope = a.n_rot > 0 ? q4a_rope_rows(a.seq) + (int64_t) t * a.n_rot : nullptr;
        for (int h = 0; h < a.nh; ++h) {
            const float * src = a.qg + (int64_t) t * a.ldqg + (int64_t) h * 2 * hd;
            std::copy(src, src + hd, x.begin());
            norm_rope(x.data(), hd, a.eps, a.q_norm, rope, a.n_rot);
            std::copy(x.begin(), x.begin() + hd, a.q + ((int64_t) t * a.nh + h) * hd);
            std::copy(src + hd, src + 2 * hd, a.gate + ((int64_t) t * a.nh + h) * hd);
        }
        for (int h = 0; h < nkv; ++h) {
            const float * src = a.k + (int64_t) t * a.ldk + (int64_t) h * hd;
            std::copy(src, src + hd, x.begin());
            norm_rope(x.data(), hd, a.eps, a.k_norm, rope, a.n_rot);
            kv_put(a.kv.kv_type, x.data(), q4a_k_row(a.kv, st.slot, st.n0 + t, h), hd);
            kv_put(a.kv.kv_type, a.v + (int64_t) t * a.ldv + (int64_t) h * hd, q4a_v_row(a.kv, st.slot, st.n0 + t, h),
                   hd);
        }
        for (int h = 0; h < a.ih; ++h) {
            const float * src = a.iq + (int64_t) t * a.ldiq + (int64_t) h * a.idim;
            std::copy(src, src + a.idim, x.begin());
            norm_rope(x.data(), a.idim, a.eps, a.iq_norm, rope, a.n_rot);
            std::copy(x.begin(), x.begin() + a.idim, a.iq_out + ((int64_t) t * a.ih + h) * a.idim);
        }
    }
}

// the pools of the step and the new unfinished block (q4k_qsa_pool, then q4k_qsa_tail)
inline void qsa_pool(const q4a_qsa_pool & a) {
    const q4_step & st = *a.seq.step;
    const int       n = a.idim, kp = a.kp;
    const uint32_t  kt = a.kv.kv_type;
    std::vector<float> acc((size_t) n), mb((size_t) n);
    for (int p = st.pool0; p < st.n_pools; ++p) {
        for (int m = 0; m < kp; ++m) {
            const int c = p * kp + m;
            if (c < st.n0) {
                kv_row(kt, q4a_pool_raw_key(a.st, st.slot, c % kp, kt, n), n, mb.data());
            } else {
                std::copy(a.kraw + (int64_t) (c - st.n0) * a.ldk, a.kraw + (int64_t) (c - st.n0) * a.ldk + n,
                          mb.begin());
                kv_round(kt, mb.data(), n);
            }
            for (int i = 0; i < n; ++i) {
                acc[i] = m == 0 ? mb[i] : acc[i] + mb[i];
            }
        }
        const float inv_kp = 1.0f / (float) kp;
        for (int i = 0; i < n; ++i) {
            acc[i] = acc[i] * inv_kp;
        }
        norm_rope(acc.data(), n, a.eps, a.k_norm,
                  a.n_rot > 0 ? q4a_rope_pool_rows(a.seq) + (int64_t) (p - st.pool0) * a.n_rot : nullptr, a.n_rot);
        kv_put(kt, acc.data(), q4a_pool_key(a.kv, st.slot, p, kp, n), n);
    }
    const int c0 = std::max(st.n_pools * kp, st.n0);
    for (int c = st.n0; c < st.n0 + st.T; ++c) {  // every cell's whole-cell row (ka), then the unfinished block
        if (a.ka.base != nullptr) {
            kv_put(kt, a.kraw + (int64_t) (c - st.n0) * a.ldk,
                   q4a_state_at(a.ka, st.slot) + (uint64_t) c * q4a_kv_row_bytes(kt, n), n);
        }
        if (c >= c0) {
            kv_put(kt, a.kraw + (int64_t) (c - st.n0) * a.ldk, q4a_pool_raw_key(a.st, st.slot, c % kp, kt, n), n);
        }
    }
}

// the score row of token t: kpool_pad(n_pools) values
inline void qsa_score(const q4a_qsa_sel & a, int t, float * row) {
    const q4_step & st  = *a.seq.step;
    const int       pad = q4a_kpool_pad(st.n_pools);
    const int       nv  = q4a_pools_visible(st.n_pools, st.n0 + t, a.kp);
    for (int p = 0; p < pad; ++p) {
        if (p >= nv) {
            row[p] = ninf();
            continue;
        }
        const std::vector<float> k = kv_row(a.kv.kv_type, q4a_pool_key(a.kv, st.slot, p, a.kp, a.idim), a.idim);
        float                    s = 0.0f;
        for (int h = 0; h < a.ih; ++h) {
            const float d = q4c_dot16(a.iq + ((int64_t) t * a.ih + h) * a.idim, k.data(), a.idim);
            const float w = std::max(d, 0.0f) * a.wgt;
            s             = s + w;
        }
        row[p] = s + 0.0f;
    }
}

// the picks of token t from its score row: the min(nv, n_top) best by (score descending, pool ascending), ascending
inline std::vector<int32_t> qsa_topk(const q4a_qsa_sel & a, int t, const float * row) {
    const q4_step &      st = *a.seq.step;
    const int            nv = q4a_pools_visible(st.n_pools, st.n0 + t, a.kp);
    const int            n_top = q4a_qsa_n_top(st.n_pools, a.top_k, a.kp);
    std::vector<int32_t> ord((size_t) nv);
    for (int p = 0; p < nv; ++p) {
        ord[(size_t) p] = p;
    }
    const int k = std::min(nv, n_top);
    std::partial_sort(ord.begin(), ord.begin() + k, ord.end(), [row](int32_t x, int32_t y) {
        return row[x] > row[y] || (row[x] == row[y] && x < y);
    });
    ord.resize((size_t) k);
    std::sort(ord.begin(), ord.end());
    return ord;
}

// the cells token t keeps (QSA: picked pools ascending, then the tail; dense: 0 .. rank, -1 where masked)
inline std::vector<int32_t> attn_cells(const q4a_attn & a, int t) {
    const q4_step &      st   = *a.seq.step;
    const int            rank = st.n0 + t;
    std::vector<int32_t> c;
    if (a.kp > 0) {
        const int n_sel = a.n_sel[t], n_tail = (rank + 1) % a.kp;
        for (int j = 0; j < n_sel; ++j) {
            for (int m = 0; m < a.kp; ++m) {
                c.push_back(a.pools[(int64_t) t * a.ld_pools + j] * a.kp + m);
            }
        }
        for (int j = rank + 1 - n_tail; j <= rank; ++j) {
            c.push_back(j);
        }
    } else {
        const int32_t * pin = q4a_pin(a.seq) + (int64_t) t * 4;
        for (int e = 0; e <= rank; ++e) {
            const int32_t * cp = q4a_cell_pos(a.kv, st.slot, e);
            const bool masked =
                cp[0] > pin[0] || (cp[0] == pin[0] && (cp[1] > pin[1] || (cp[1] == pin[1] && cp[2] > pin[2])));
            c.push_back(masked ? -1 : e);
        }
    }
    return c;
}

// q4k_attn and q4k_attn_merge for token t: out[nh][hd] (att*sigmoid(gate)), pregate[nh][hd] when set
inline void attn_token(const q4a_attn & a, int t, float * out, float * pregate) {
    const q4_step &            st = *a.seq.step;
    const int                  hd = a.kv.hd, grp = a.nh / a.kv.nkv;
    const uint32_t             kt = a.kv.kv_type;
    const std::vector<int32_t> cells = attn_cells(a, t);
    const int                  n_kept = (int) cells.size(), ns = q4a_attn_ns(n_kept);
    const int                  n_chunks = (n_kept + 63) / 64;
    std::vector<float>         kr((size_t) hd), x(64), e(64), oc((size_t) hd);
    for (int h = 0; h < a.nh; ++h) {
        const int     g = h / grp;
        const float * q = a.q + ((int64_t) t * a.nh + h) * hd;
        std::vector<float> ms((size_t) ns, ninf()), ls((size_t) ns, 0.0f), os((size_t) ns * hd, 0.0f);
        for (int s = 0; s < ns; ++s) {
            bool have = false;
            for (int c = s; c < n_chunks; c += ns) {
                const int nc = std::min(64, n_kept - c * 64);
                float     mc = ninf();
                for (int jj = 0; jj < 64; ++jj) {
                    const int cell = jj < nc ? cells[(size_t) (c * 64 + jj)] : -1;
                    x[jj]          = ninf();
                    if (cell >= 0) {
                        kv_row(kt, q4a_k_row(a.kv, st.slot, cell, g), hd, kr.data());
                        x[jj] = q4c_dot16(q, kr.data(), hd) * a.scale;
                    }
                    mc = std::max(mc, x[jj]);
                }
                if (!(mc > ninf())) {
                    continue;
                }
                for (int jj = 0; jj < 64; ++jj) {
                    const int cell = jj < nc ? cells[(size_t) (c * 64 + jj)] : -1;
                    e[jj]          = cell >= 0 ? q4x_expf(x[jj] - mc) : 0.0f;
                }
                const float lc = q4c_vsum16(e.data(), nc);
                std::fill(oc.begin(), oc.end(), 0.0f);
                for (int jj = 0; jj < nc; ++jj) {
                    const int cell = cells[(size_t) (c * 64 + jj)];
                    if (cell >= 0) {
                        kv_row(kt, q4a_v_row(a.kv, st.slot, cell, g), hd, kr.data());
                        for (int d = 0; d < hd; ++d) {
                            oc[d] = q4x_fma(e[jj], kr[d], oc[d]);
                        }
                    }
                }
                float * o = os.data() + (size_t) s * hd;
                if (!have) {
                    ms[s] = mc, ls[s] = lc;
                    std::copy(oc.begin(), oc.end(), o);
                } else {
                    const float m2 = std::max(ms[s], mc);
                    const float fa = q4x_expf(ms[s] - m2), fb = q4x_expf(mc - m2);
                    ls[s]          = q4x_fma(lc, fb, ls[s] * fa);
                    ms[s]          = m2;
                    for (int d = 0; d < hd; ++d) {
                        o[d] = q4x_fma(oc[d], fb, o[d] * fa);
                    }
                }
                have = true;
            }
        }
        float m = ninf();
        for (int s = 0; s < ns; ++s) {
            m = std::max(m, ms[s]);
        }
        std::vector<float> w((size_t) ns);
        float              l = 0.0f;
        for (int s = 0; s < ns; ++s) {
            w[s] = q4x_expf(ms[s] - m);
            l    = q4x_fma(ls[s], w[s], l);
        }
        const float * gate = a.gate + ((int64_t) t * a.nh + h) * hd;
        for (int d = 0; d < hd; ++d) {
            float o = 0.0f;
            for (int s = 0; s < ns; ++s) {
                o = q4x_fma(os[(size_t) s * hd + d], w[s], o);
            }
            const float att = o / l;
            if (pregate) {
                pregate[h * hd + d] = att;
            }
            out[h * hd + d] = att * q4x_sigmoid(gate[d]);
        }
    }
}

}  // namespace q4c
