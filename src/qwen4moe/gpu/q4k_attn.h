// Project Maya - qwen4moe
//
// gpu/q4k_attn.h - the attention kernel bodies (docs/qwen4moe/GPU_DESIGN.md 4.8.2, 4.8.4, 4.8.7) and the KV-type
// helpers the QSA bodies (gpu/q4k_qsa.h) share:
//   q4k_attn_prep<256>   q, k and the indexer queries: RMSNorm per head times its weight, RoPE; the gate copied;
//                        K and V written into the pages in the KV type (F32, F16 or Q8_0);
//   q4k_attn<256>        one partial slot of (token, kv head): its chunks of 64 kept entries folded in order;
//   q4k_attn_merge<256>  the slots of (token, head) merged in order, att/l times sigmoid(gate).
// Every reduction is canonical (5.3): the dots and sums of q4_dot16 / q4_vsum16, maxima exact, fma chains in a fixed
// order, q4x_expf / q4x_sigmoid (5.4), so the bits do not depend on the device, the sub-group width or the number
// of work-groups. The CPU twins are tests/qwen4moe/gpu/q4c_attn.h.
//
// Architecture: llama.cpp PR 33626 (MIT): build_layer_attn, build_attn_qsa (qwen4exp.cpp); the reference arithmetic
// is q4_ref.cpp's attn_layer.

#pragma once

#include "q4_gpu.h"
#include "q4a_attn.h"

#include "../q4_gguf.h"  // q4::error

#include <cstdint>
#include <string>

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    include <mma.h>
#endif

// ----------------------------------------------------------------------------------------------------------------
// the KV types (3.6): F32, F16 (round to nearest even), Q8_0 (blocks of 32 along the row, as q4::quantize_row)

Q4_DEV float q4k_ninf() {
    return q4_as_f32(0xff800000u);
}

// C's float -> int32 conversion as the reference's quantiser writes it (q4_quant.cpp trunc_i32: INT32_MIN when the
// value does not fit, as x86 gives)
Q4_DEV int32_t q4k_trunc_i32(float v) {
    if (!(v > -2147483904.0f && v < 2147483648.0f)) {
        return (int32_t) 0x80000000u;
    }
    return (int32_t) v;
}

// value e of a row of KV type KT, in FP32 (exact: F16 widened, Q8_0 as q4::dequantize_row: (float) q * d)
template <uint32_t KT> Q4_DEV float q4k_kv_val(const uint8_t * row, int e) {
    if constexpr (KT == q4a_kv_f16) {
        return q4_f16_to_f32(reinterpret_cast<const uint16_t *>(row)[e]);
    } else if constexpr (KT == q4a_kv_q8_0) {
        const uint8_t * b = row + (e >> 5) * 34;
        const float     d = q4_f16_to_f32((uint16_t) (b[0] | (b[1] << 8)));
        return (float) (int8_t) b[2 + (e & 31)] * d;
    } else {
        return reinterpret_cast<const float *>(row)[e];
    }
}

Q4_DEV float q4k_kv_get(uint32_t kt, const uint8_t * row, int e) {
    return kt == q4a_kv_f16 ? q4k_kv_val<q4a_kv_f16>(row, e)
         : kt == q4a_kv_q8_0 ? q4k_kv_val<q4a_kv_q8_0>(row, e)
                             : q4k_kv_val<q4a_kv_f32>(row, e);
}

// the canonical dot (q4_dot16) of a[0..k) with a row of KV type KT read in FP32; called by every lane of the
// sub-group (k = 0 for a 16-group with nothing to compute)
template <uint32_t KT> Q4_DEV float q4k_kv_dot_t(const q4_item & it, const float * a, const uint8_t * row, int k) {
    const int lr  = q4_seg_len(k);
    float     acc = 0.0f;
    for (int s = q4_lane16(it); s * lr < k; s += 16) {
        const int e1 = s * lr + lr < k ? s * lr + lr : k;
        for (int e = s * lr; e < e1; ++e) {
            acc = q4x_fma(a[e], q4k_kv_val<KT>(row, e), acc);
        }
    }
    return q4_sum16(it, acc);
}

Q4_DEV float q4k_kv_dot(const q4_item & it, const float * a, const uint8_t * row, uint32_t kt, int k) {
    return kt == q4a_kv_f16 ? q4k_kv_dot_t<q4a_kv_f16>(it, a, row, k)
         : kt == q4a_kv_q8_0 ? q4k_kv_dot_t<q4a_kv_q8_0>(it, a, row, k)
                             : q4k_kv_dot_t<q4a_kv_f32>(it, a, row, k);
}

// one Q8_0 block of 32 values as q4_quant.cpp enc_q8_0: amax (first maximum), d = amax/127, id = 1/d (0 for d = 0),
// the scale stored as F16, q = the low byte of trunc(roundf(x*id)); with y set, y gets the decoded values (q*f16(d))
Q4_DEV void q4k_q8_block(const float * x, uint8_t * b, float * y) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float v = q4_fabsf(x[j]);
        amax          = amax > v ? amax : v;
    }
    const float    d  = amax / 127.0f;
    const float    id = d != 0.0f ? 1.0f / d : 0.0f;
    const uint16_t h  = q4_f32_to_f16(d);
    const float    dh = q4_f16_to_f32(h);
    if (b) {
        b[0] = (uint8_t) (h & 0xffu);
        b[1] = (uint8_t) (h >> 8);
    }
    for (int j = 0; j < 32; ++j) {
        const uint8_t q = (uint8_t) ((uint32_t) q4k_trunc_i32(q4x_roundf(x[j] * id)) & 0xffu);
        if (b) {
            b[2 + j] = q;
        }
        if (y) {
            y[j] = (float) (int8_t) q * dh;
        }
    }
}

// a 16-group writes buf[0..n) (FP32) as a row of KV type kt: lanes over values (F32, F16) or blocks (Q8_0)
Q4_DEV void q4k_kv_store(const q4_item & it, const float * buf, uint8_t * row, uint32_t kt, int n) {
    const int l = q4_lane16(it);
    if (kt == q4a_kv_f16) {
        for (int i = l; i < n; i += 16) {
            reinterpret_cast<uint16_t *>(row)[i] = q4_f32_to_f16(buf[i]);
        }
    } else if (kt == q4a_kv_q8_0) {
#if defined(Q4_GPU_CUDA)
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            const float * xb   = buf + b * 32;
            float         amax = 0.0f;
            Q4_UNROLL
            for (int j = 0; j < 32; ++j) {
                const float v = q4_fabsf(xb[j]);
                amax          = amax > v ? amax : v;
            }
            const float d  = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t *   bp = row + b * 34;
            if (l == 0) {
                const uint16_t h = q4_f32_to_f16(d);
                bp[0]            = (uint8_t) (h & 0xffu);
                bp[1]            = (uint8_t) (h >> 8);
            }
            bp[2 + l]      = (uint8_t) ((uint32_t) q4k_trunc_i32(q4x_roundf(xb[l] * id)) & 0xffu);
            bp[2 + 16 + l] = (uint8_t) ((uint32_t) q4k_trunc_i32(q4x_roundf(xb[16 + l] * id)) & 0xffu);
        }
#else
        for (int b = l; b < n / 32; b += 16) {
            q4k_q8_block(buf + b * 32, row + b * 34, nullptr);
        }
#endif
    } else {
        for (int i = l; i < n; i += 16) {
            reinterpret_cast<float *>(row)[i] = buf[i];
        }
    }
}

// a 16-group rounds buf[0..n) in place through KV type kt (the values a row of that type would read back)
Q4_DEV void q4k_kv_round(const q4_item & it, float * buf, uint32_t kt, int n) {
    const int l = q4_lane16(it);
    if (kt == q4a_kv_f16) {
        for (int i = l; i < n; i += 16) {
            buf[i] = q4_f16_to_f32(q4_f32_to_f16(buf[i]));
        }
    } else if (kt == q4a_kv_q8_0) {
#if defined(Q4_GPU_CUDA)
        const int nb = n / 32;
        for (int b = 0; b < nb; ++b) {
            float * xb   = buf + b * 32;
            float   amax = 0.0f;
            Q4_UNROLL
            for (int j = 0; j < 32; ++j) {
                const float v = q4_fabsf(xb[j]);
                amax          = amax > v ? amax : v;
            }
            const float    d  = amax / 127.0f;
            const float    id = d != 0.0f ? 1.0f / d : 0.0f;
            const uint16_t h  = q4_f32_to_f16(d);
            const float    dh = q4_f16_to_f32(h);
            const uint8_t  q0 = (uint8_t) ((uint32_t) q4k_trunc_i32(q4x_roundf(xb[l] * id)) & 0xffu);
            const uint8_t  q1 = (uint8_t) ((uint32_t) q4k_trunc_i32(q4x_roundf(xb[16 + l] * id)) & 0xffu);
            xb[l]             = (float) (int8_t) q0 * dh;
            xb[16 + l]        = (float) (int8_t) q1 * dh;
        }
#else
        for (int b = l; b < n / 32; b += 16) {
            q4k_q8_block(buf + b * 32, nullptr, buf + b * 32);
        }
#endif
    }
}

// RMSNorm of a row in group-local memory by its 16-group, times w, then RoPE (NeoX halves, no FMA) with a
// (cos, sin) row of n_rot floats: ss = canonical dot(x, x), scale = 1/sqrt(ss/n + eps), x = x*scale, x = x*w, then
// x0' = x0*c - x1*s, x1' = x0*s + x1*c on pairs (i, i + n_rot/2). Called by every thread of the work-group (it holds
// barriers); a 16-group with on == false only takes part.
Q4_DEV void q4k_norm_rope16(const q4_item & it, float * buf, int n, bool on, float eps, const float * w,
                            const float * rope, int n_rot) {
    const int   l  = q4_lane16(it);
    const float ss = q4_dot16(it, buf, buf, on ? n : 0);
    q4_sync(it);
    if (on) {
        const float scale = 1.0f / q4_sqrtf(ss / (float) n + eps);
        for (int i = l; i < n; i += 16) {
            const float y = buf[i] * scale;
            buf[i]        = y * w[i];
        }
    }
    q4_sync(it);
    if (on && rope) {
        const int half = n_rot / 2;
        for (int ic = l; ic < half; ic += 16) {
            const float c = rope[2 * ic], s = rope[2 * ic + 1];
            const float x0 = buf[ic], x1 = buf[ic + half];
            const float a0 = x0 * c, a1 = x1 * s, b0 = x0 * s, b1 = x1 * c;
            buf[ic]        = a0 - a1;
            buf[ic + half] = b0 + b1;
        }
    }
    q4_sync(it);
}

// block-wide inclusive scan (exact) of one int per thread placed at position pos (a permutation of the threads;
// default the thread's own index), through v[NT + NT/16] of group-local memory: returns the sum over positions <= pos.
// Two levels (16 serial sums of 16, then one serial sum of NT/16) keep it to four barriers.
template <int NT> Q4_DEV int q4k_scan_incl(const q4_item & it, int * v, int x, int pos = -1) {
    const int tid = it.tid();
    int *     tot = v + NT;
    pos           = pos < 0 ? tid : pos;
    q4_sync(it);
    v[pos] = x;
    q4_sync(it);
    if (tid < NT / 16) {
        int s = 0;
        for (int j = 0; j < 16; ++j) {
            s += v[tid * 16 + j];
            v[tid * 16 + j] = s;
        }
        tot[tid] = s;
    }
    q4_sync(it);
    if (tid == 0) {
        int s = 0;
        for (int b = 0; b < NT / 16; ++b) {
            s += tot[b];
            tot[b] = s;
        }
    }
    q4_sync(it);
    return v[pos] + (pos >= 16 ? tot[pos / 16 - 1] : 0);
}

// ----------------------------------------------------------------------------------------------------------------
// q4k_attn_prep (4.8.2, 4.8.4)

template <int NT> Q4_DEV void q4k_attn_prep(const q4_item & it, unsigned char * lds, const q4a_attn_prep & a) {
    static_assert(NT % 64 == 0, "q4k_attn_prep: NT");
    const q4_step & st = *a.seq.step;
    const int       t  = it.by();
    if (t >= st.T) {
        return;
    }
    const int hd = a.kv.hd, nkv = a.kv.nkv;
    const int maxn = hd > a.idim ? hd : a.idim;
    const int g = q4_group16(it), l = q4_lane16(it);
    const int r = it.bx() * (NT / 16) + g;
    float *   buf = reinterpret_cast<float *>(lds) + g * maxn;

    int           kind = -1, h = 0, n = 0;  // 0 q, 1 k, 2 v, 3 indexer q
    const float * src = nullptr;
    const float * w   = nullptr;
    if (r < a.nh) {
        kind = 0, h = r, n = hd, src = a.qg + (int64_t) t * a.ldqg + (int64_t) h * 2 * hd, w = a.q_norm;
    } else if (r < a.nh + nkv) {
        kind = 1, h = r - a.nh, n = hd, src = a.k + (int64_t) t * a.ldk + (int64_t) h * hd, w = a.k_norm;
    } else if (r < a.nh + 2 * nkv) {
        kind = 2, h = r - a.nh - nkv, n = hd, src = a.v + (int64_t) t * a.ldv + (int64_t) h * hd;
    } else if (r < a.nh + 2 * nkv + a.ih) {
        kind = 3, h = r - a.nh - 2 * nkv, n = a.idim, src = a.iq + (int64_t) t * a.ldiq + (int64_t) h * a.idim;
        w = a.iq_norm;
    }
    for (int i = l; i < n; i += 16) {
        buf[i] = src[i];
    }
    q4_sync(it);
    const bool nrm = kind == 0 || kind == 1 || kind == 3;
    q4k_norm_rope16(it, buf, n, nrm, a.eps, w, a.n_rot > 0 ? q4a_rope_rows(a.seq) + (int64_t) t * a.n_rot : nullptr,
                    a.n_rot);
    if (kind == 0) {
        float * qo = a.q + ((int64_t) t * a.nh + h) * hd;
        float * go = a.gate + ((int64_t) t * a.nh + h) * hd;
        for (int i = l; i < n; i += 16) {
            qo[i] = buf[i];
            go[i] = src[hd + i];
        }
    } else if (kind == 1) {
        q4k_kv_store(it, buf, q4a_k_row(a.kv, st.slot, st.n0 + t, h), a.kv.kv_type, hd);
    } else if (kind == 2) {
        q4k_kv_store(it, buf, q4a_v_row(a.kv, st.slot, st.n0 + t, h), a.kv.kv_type, hd);
    } else if (kind == 3) {
        float * qo = a.iq_out + ((int64_t) t * a.ih + h) * a.idim;
        for (int i = l; i < n; i += 16) {
            qo[i] = buf[i];
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// q4k_attn and q4k_attn_merge (4.8.7)

// kept entries of token t (rank = n0 + t): QSA n_sel*kp + (rank + 1) % kp, dense rank + 1
Q4_DEV int32_t q4k_attn_kept(const q4a_attn & a, int32_t t, int32_t rank) {
    return a.kp > 0 ? a.n_sel[t] * a.kp + (rank + 1) % a.kp : rank + 1;
}

// the group-local bytes of q4k_attn for grp heads per kv head of hd values
Q4A_HD uint64_t q4k_al16(uint64_t b) {
    return (b + 15u) & ~(uint64_t) 15u;
}

Q4A_HD uint64_t q4k_attn_lds(int32_t grp, int32_t hd) {
    return 2u * q4k_al16((uint64_t) grp * hd * 4u) + q4k_al16((uint64_t) grp * 64u * 4u) + q4k_al16(64u * 4u) +
           2u * q4k_al16(64u * sizeof(void *)) + q4k_al16(6u * (uint64_t) grp * 4u);
}

template <int NT> Q4_DEV void q4k_attn(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
    static_assert(NT % 64 == 0, "q4k_attn: NT");
    const q4_step & st = *a.seq.step;
    const int       y  = it.bz(), t = a.t0 + y;
    if (t >= st.T) {
        return;
    }
    const int rank   = st.n0 + t;
    const int n_kept = q4k_attn_kept(a, t, rank);
    const int ns     = q4a_attn_ns(n_kept);
    const int s      = it.bx();
    if (s >= ns) {
        return;
    }
    const int      g = it.by(), hd = a.kv.hd, grp = a.nh / a.kv.nkv, tid = it.tid();
    const int      n_chunks = (n_kept + q4a_attn_chunk - 1) / q4a_attn_chunk;
    const int      kp = a.kp, n_sel = kp > 0 ? a.n_sel[t] : 0, n_tail = kp > 0 ? (rank + 1) % kp : 0;
    const uint32_t kt   = a.kv.kv_type;
    const float    ninf = q4k_ninf();

    unsigned char *   p    = lds;
    float *           qs   = q4_lds_take<float>(p, (size_t) grp * hd);
    float *           os   = q4_lds_take<float>(p, (size_t) grp * hd);
    float *           xs   = q4_lds_take<float>(p, (size_t) grp * 64);
    int *             cl   = q4_lds_take<int>(p, 64);
    const uint8_t **  kr   = q4_lds_take<const uint8_t *>(p, 64);
    const uint8_t **  vr   = q4_lds_take<const uint8_t *>(p, 64);
    float *           hv   = q4_lds_take<float>(p, (size_t) 6 * grp);
    float *ms = hv, *ls = hv + grp, *mc = hv + 2 * grp, *fa = hv + 4 * grp, *fb = hv + 5 * grp;

    const float * qsrc = a.q + ((int64_t) t * a.nh + (int64_t) g * grp) * hd;
    for (int i = tid; i < grp * hd; i += NT) {
        qs[i] = qsrc[i];
        os[i] = 0.0f;
    }
    for (int h = tid; h < grp; h += NT) {
        ms[h] = ninf;
        ls[h] = 0.0f;
    }
    const int32_t * pin  = q4a_pin(a.seq) + (int64_t) t * 4;
    bool            have = false;
    for (int c = s; c < n_chunks; c += ns) {
        const int e0 = c * q4a_attn_chunk;
        const int nc = n_kept - e0 < q4a_attn_chunk ? n_kept - e0 : q4a_attn_chunk;
        for (int jj = tid; jj < 64; jj += NT) {
            int cell = -1;
            if (jj < nc) {
                const int e = e0 + jj;
                if (kp > 0) {
                    cell = e < n_sel * kp ? a.pools[(int64_t) t * a.ld_pools + e / kp] * kp + e % kp
                                          : rank + 1 - n_tail + (e - n_sel * kp);
                } else if (a.kv.cell_pos != nullptr) {
                    const int32_t * cp = q4a_cell_pos(a.kv, st.slot, e);
                    const bool      masked =
                        cp[0] > pin[0] || (cp[0] == pin[0] && (cp[1] > pin[1] || (cp[1] == pin[1] && cp[2] > pin[2])));
                    cell = masked ? -1 : e;
                } else {
                    cell = e;
                }
            }
            cl[jj] = cell;
            kr[jj] = cell >= 0 ? q4a_k_row(a.kv, st.slot, cell, g) : nullptr;
            vr[jj] = cell >= 0 ? q4a_v_row(a.kv, st.slot, cell, g) : nullptr;
        }
        q4_sync(it);
        // x_j = dot(q_h, k_j)*scale for the (head, entry) tasks of the chunk's entries rounded up to 16, one task per
        // 16-group at a time (the same number of rounds for every 16-group); the other entries are -inf
        const int nc16 = (nc + 15) & ~15;
        for (int u = q4_group16(it); u < grp * nc16; u += NT / 16) {
            const int   h = u / nc16, jj = u - h * nc16;
            const bool  on = jj < nc && cl[jj] >= 0;
            const float d  = q4k_kv_dot(it, qs + h * hd, on ? kr[jj] : nullptr, kt, on ? hd : 0);
            if (q4_lane16(it) == 0) {
                xs[h * 64 + jj] = on ? d * a.scale : ninf;
            }
        }
        for (int i = tid; i < grp * 64; i += NT) {
            if ((i & 63) >= nc16) {
                xs[i] = ninf;
            }
        }
        q4_sync(it);
        for (int h0 = 0; h0 < grp; h0 += NT / 16) {
            const int h = h0 + q4_group16(it);
            float     m = ninf;
            if (h < grp) {
                for (int jj = q4_lane16(it); jj < 64; jj += 16) {
                    m = q4_max(m, xs[h * 64 + jj]);
                }
            }
            m = q4_max16(it, m);
            if (h < grp && q4_lane16(it) == 0) {
                mc[h] = m;
            }
        }
        q4_sync(it);
        if (!(mc[0] > ninf)) {  // every entry of the chunk masked (dense layers only): nothing to fold
            continue;
        }
        for (int i = tid; i < grp * 64; i += NT) {
            xs[i] = cl[i & 63] >= 0 ? q4x_expf(xs[i] - mc[i >> 6]) : 0.0f;
        }
        q4_sync(it);
        for (int h0 = 0; h0 < grp; h0 += NT / 16) {
            const int   h  = h0 + q4_group16(it);
            const float lc = q4_vsum16(it, xs + (h < grp ? h : 0) * 64, h < grp ? nc : 0);
            if (h < grp && q4_lane16(it) == 0) {
                if (!have) {
                    ms[h] = mc[h];
                    ls[h] = lc;
                } else {
                    const float m2 = q4_max(ms[h], mc[h]);
                    const float fa_ = q4x_expf(ms[h] - m2), fb_ = q4x_expf(mc[h] - m2);
                    ls[h]           = q4x_fma(lc, fb_, ls[h] * fa_);
                    ms[h]           = m2;
                    fa[h]           = fa_;
                    fb[h]           = fb_;
                }
            }
        }
        q4_sync(it);
        for (int i = tid; i < grp * hd; i += NT) {
            const int     h = i / hd, d = i - h * hd;
            const float * e = xs + h * 64;
            float         acc = 0.0f;
            for (int jj = 0; jj < nc; ++jj) {
                if (cl[jj] >= 0) {
                    acc = q4x_fma(e[jj], q4k_kv_get(kt, vr[jj], d), acc);
                }
            }
            os[i] = have ? q4x_fma(acc, fb[h], os[i] * fa[h]) : acc;
        }
        have = true;
        q4_sync(it);
    }
    for (int i = tid; i < grp * hd; i += NT) {
        const int h = i / hd, d = i - h * hd;
        a.part[(((int64_t) y * a.nh + g * grp + h) * q4a_attn_slots + s) * (hd + 2) + d] = os[i];
    }
    for (int h = tid; h < grp; h += NT) {
        float * pp = a.part + (((int64_t) y * a.nh + g * grp + h) * q4a_attn_slots + s) * (hd + 2);
        pp[hd]     = ms[h];
        pp[hd + 1] = ls[h];
    }
}

template <int NT> Q4_DEV void q4k_attn_merge(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
    const q4_step & st = *a.seq.step;
    const int       y  = it.by(), t = a.t0 + y;
    if (t >= st.T) {
        return;
    }
    const int     h = it.bx(), hd = a.kv.hd, tid = it.tid();
    const int     ns   = q4a_attn_ns(q4k_attn_kept(a, t, st.n0 + t));
    const float * base = a.part + ((int64_t) y * a.nh + h) * q4a_attn_slots * (hd + 2);
    float *       wv   = reinterpret_cast<float *>(lds);  // [64] the slots' factors
    float         m    = q4k_ninf();
    for (int s = 0; s < ns; ++s) {
        m = q4_max(m, base[(int64_t) s * (hd + 2) + hd]);
    }
    for (int s = tid; s < ns; s += NT) {
        wv[s] = q4x_expf(base[(int64_t) s * (hd + 2) + hd] - m);
    }
    q4_sync(it);
    float l = 0.0f;
    for (int s = 0; s < ns; ++s) {
        l = q4x_fma(base[(int64_t) s * (hd + 2) + hd + 1], wv[s], l);
    }
    const int64_t row = ((int64_t) t * a.nh + h) * hd;
    for (int d = tid; d < hd; d += NT) {
        float o = 0.0f;
        for (int s = 0; s < ns; ++s) {
            o = q4x_fma(base[(int64_t) s * (hd + 2) + d], wv[s], o);
        }
        const float att = o / l;
        if (a.pregate) {
            a.pregate[row + d] = att;
        }
        a.out[row + d] = att * q4x_sigmoid(a.gate[row + d]);
    }
}

// host: the launchers' shape checks (q4::error before anything is queued); they return the group-local bytes
inline void q4k_attn_kv_check(const q4a_kv & kv, const char * who) {
    const bool ok = (kv.kv_type == q4a_kv_f32 || kv.kv_type == q4a_kv_f16 ||
                     (kv.kv_type == q4a_kv_q8_0 && kv.hd % 32 == 0)) && kv.hd > 0 && kv.nkv > 0;
    if (!ok) {
        throw q4::error(std::string(who) + ": KV type " + std::to_string(kv.kv_type) + " with hd " +
                        std::to_string(kv.hd) + ", nkv " + std::to_string(kv.nkv) + " is not supported");
    }
}

inline uint64_t q4k_attn_prep_check(const q4a_attn_prep & a) {
    q4k_attn_kv_check(a.kv, "attn_prep");
    const int      maxn = a.kv.hd > a.idim ? a.kv.hd : a.idim;
    const uint64_t lds  = 16u * (uint64_t) maxn * 4u;  // 16 groups of 16 (NT = 256)
    if (a.nh <= 0 || a.n_rot < 0 || a.n_rot > a.kv.hd || a.n_rot % 2 != 0 ||
        (a.ih > 0 && (a.idim < a.n_rot || (a.kv.kv_type == q4a_kv_q8_0 && a.idim % 32 != 0))) || lds > Q4_LDS_MAX ||
        a.seq.T_cap <= 0) {
        throw q4::error("attn_prep: bad shape (nh " + std::to_string(a.nh) + ", hd " + std::to_string(a.kv.hd) +
                        ", ih " + std::to_string(a.ih) + ", idim " + std::to_string(a.idim) + ")");
    }
    return lds;
}

// ns_max covers every token's NS: the merge reads q4a_attn_ns(n_kept) slots, and q4k_attn writes only slots below
// ns_max. n_kept is at most n_ctx, and for a QSA layer ld_pools*kp + kp - 1 (n_sel <= ld_pools, a tail < kp).
inline uint64_t q4k_attn_args_check(const q4a_attn & a, int ta) {
    q4k_attn_kv_check(a.kv, "attn");
    const int      grp = a.nh / a.kv.nkv;
    const uint64_t lds = q4k_attn_lds(grp, a.kv.hd);
    const int64_t  kq  = a.kp > 0 ? (int64_t) a.ld_pools * a.kp + a.kp - 1 : (int64_t) a.kv.n_ctx;
    const int32_t  ns_need = q4a_attn_ns(kq < (int64_t) a.kv.n_ctx ? (int32_t) kq : a.kv.n_ctx);
    if (grp <= 0 || a.nh % a.kv.nkv != 0 || lds > Q4_LDS_MAX || ta < 1 || ta > q4a_attn_ta || a.ns_max < 1 ||
        a.ns_max > q4a_attn_slots || a.ns_max < ns_need || a.kv.n_ctx < 1 ||
        (a.kp > 0 && (!a.pools || !a.n_sel || a.ld_pools < 1)) || a.seq.T_cap <= 0) {
        throw q4::error("attn: bad shape (nh " + std::to_string(a.nh) + ", nkv " + std::to_string(a.kv.nkv) +
                        ", hd " + std::to_string(a.kv.hd) + ", ta " + std::to_string(ta) + ", ns_max " +
                        std::to_string(a.ns_max) + " of at least " + std::to_string(ns_need) + ")");
    }
    return lds;
}

// the launchers (gpu/q4g_attn.cu for CUDA, HIP and the emulation; sycl/q4s_attn.cpp for SYCL). Shapes are checked
// (q4::error) before anything is queued. q4*_attn runs the sub-batches t0 = 0, ta, 2*ta, ... < T_cap (ta <= 32): per
// sub-batch q4k_attn on (ns_max, nkv, n) then q4k_attn_merge on (nh, n); a.t0 is set by the launcher.
#if defined(Q4_GPU_SYCL)
void q4s_attn_prep(sycl::queue & q, const q4a_attn_prep & a);
void q4s_attn(sycl::queue & q, const q4a_attn & a, int ta = q4a_attn_ta);
void q4s_attn_check(sycl::queue & q);
#else
// ----------------------------------------------------------------------------------------------------------------
// Fast split-KV decode/verify attention (repeatable off, hd == 256, grp = nh / nkv <= 8):
//   q4k_attn_fast<256>        grid (ns_max, nkv, T): 8 warps = 1 warp per query head, 8 dims/lane in registers,
//                             cooperatively dequantizes 8 KV rows per chunk into SMEM (F32 / F16 / Q8_0),
//                             warp-shuffle dot + online softmax.
//   q4k_attn_merge_fast<256>  grid (nh, T): merges ns_max splits + multiplies by fast sigmoid(gate).

constexpr int q4k_attn_ex_fast_nt  = 256;
constexpr int q4k_attn_ex_fast_ns  = 16;
constexpr int q4k_attn_ex_fast_str = 260;  // 256 + 4 floats padding (16-byte aligned)

Q4_DEV void q4k_attn_dequant8(const uint8_t * row, uint32_t kt, int l32, float * dst) {
    if (kt == q4a_kv_q8_0) {
        const uint8_t *  bp = row + (size_t) (l32 >> 2) * 34u;
        const float      d  = q4_f16_to_f32((uint16_t) (bp[0] | ((uint16_t) bp[1] << 8)));
        const uint16_t * q2 = reinterpret_cast<const uint16_t *>(bp + 2 + (l32 & 3) * 8);
        const uint16_t   u0 = q2[0];
        const uint16_t   u1 = q2[1];
        const uint16_t   u2 = q2[2];
        const uint16_t   u3 = q2[3];
        const float4     v0 = make_float4((float) (int8_t) (u0 & 0xffu) * d, (float) (int8_t) (u0 >> 8) * d,
                                          (float) (int8_t) (u1 & 0xffu) * d, (float) (int8_t) (u1 >> 8) * d);
        const float4     v1 = make_float4((float) (int8_t) (u2 & 0xffu) * d, (float) (int8_t) (u2 >> 8) * d,
                                          (float) (int8_t) (u3 & 0xffu) * d, (float) (int8_t) (u3 >> 8) * d);
        *reinterpret_cast<float4 *>(dst)     = v0;
        *reinterpret_cast<float4 *>(dst + 4) = v1;
    } else if (kt == q4a_kv_f16) {
        const uint4  pk = *reinterpret_cast<const uint4 *>(row + (size_t) (l32 << 4));
        const float2 f0 = q4_f16x2_to_f32x2(pk.x);
        const float2 f1 = q4_f16x2_to_f32x2(pk.y);
        const float2 f2 = q4_f16x2_to_f32x2(pk.z);
        const float2 f3 = q4_f16x2_to_f32x2(pk.w);
        *reinterpret_cast<float4 *>(dst)     = make_float4(f0.x, f0.y, f1.x, f1.y);
        *reinterpret_cast<float4 *>(dst + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
    } else {
        const float4 * s4                    = reinterpret_cast<const float4 *>(row) + (l32 << 1);
        *reinterpret_cast<float4 *>(dst)     = s4[0];
        *reinterpret_cast<float4 *>(dst + 4) = s4[1];
    }
}

Q4A_HD uint64_t q4k_attn_ex_fast_lds() {
    return (2u * 8u * (uint64_t) q4k_attn_ex_fast_str + 16u + 16u) * sizeof(float);
}

template <int NT>
Q4_DEV void q4k_attn_ex_fast(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
    static_assert(NT == 256, "q4k_attn_ex_fast: NT = 256");
    const q4_step & st = *a.seq.step;
    const int       y  = it.bz();
    const int       t  = a.t0 + y;
    if (t >= st.T) {
        return;
    }
    const int tid    = it.tid();
    const int w32    = tid >> 5;
    const int l32    = tid & 31;
    const int s      = it.bx();
    const int g      = it.by();
    const int grp    = a.nh / a.kv.nkv;
    const int ns     = a.ns_max;
    const int rank   = st.n0 + t;
    const int n_kept = q4k_attn_kept(a, t, rank);
    const int e0_s   = (s * n_kept) / ns;
    const int e1_s   = ((s + 1) * n_kept) / ns;
    const float ninf = q4k_ninf();

    float4 o0    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  m_cur = ninf;
    float  l_cur = 0.0f;

    if (e0_s < e1_s) {
        float *   sh_K   = q4_lds_take<float>(lds, 8u * (size_t) q4k_attn_ex_fast_str);
        float *   sh_V   = q4_lds_take<float>(lds, 8u * (size_t) q4k_attn_ex_fast_str);
        int32_t * sh_val = q4_lds_take<int32_t>(lds, 16u);
        float *   sh_red = q4_lds_take<float>(lds, 16u);

        float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (w32 < grp) {
            const float * qh = a.q + ((int64_t) t * a.nh + (int64_t) g * grp + w32) * 256 + (l32 << 3);
            q0               = *reinterpret_cast<const float4 *>(qh);
            q1               = *reinterpret_cast<const float4 *>(qh + 4);
            q0.x *= a.scale;
            q0.y *= a.scale;
            q0.z *= a.scale;
            q0.w *= a.scale;
            q1.x *= a.scale;
            q1.y *= a.scale;
            q1.z *= a.scale;
            q1.w *= a.scale;
        }

        const int       kp     = a.kp;
        const int       n_sel  = kp > 0 ? a.n_sel[t] : 0;
        const int       n_tail = kp > 0 ? (rank + 1) % kp : 0;
        const uint32_t  kt     = a.kv.kv_type;
        const int32_t * pin    = q4a_pin(a.seq) + (int64_t) t * 4;

        for (int e0 = e0_s; e0 < e1_s; e0 += 8) {
            const int nc = (e1_s - e0) < 8 ? (e1_s - e0) : 8;
            if (w32 < nc) {
                const int e    = e0 + w32;
                int       cell = -1;
                if (kp > 0) {
                    cell = e < n_sel * kp ? a.pools[(int64_t) t * a.ld_pools + e / kp] * kp + e % kp
                                          : rank + 1 - n_tail + (e - n_sel * kp);
                } else if (a.kv.cell_pos != nullptr) {
                    const int32_t * cp = q4a_cell_pos(a.kv, st.slot, e);
                    const bool      masked =
                        cp[0] > pin[0] || (cp[0] == pin[0] && (cp[1] > pin[1] || (cp[1] == pin[1] && cp[2] > pin[2])));
                    cell = masked ? -1 : e;
                } else {
                    cell = e;
                }
                if (l32 == 0) {
                    sh_val[w32] = cell >= 0 ? 1 : 0;
                }
                if (cell >= 0) {
                    const uint8_t * kr = q4a_k_row(a.kv, st.slot, cell, g);
                    const uint8_t * vr = q4a_v_row(a.kv, st.slot, cell, g);
                    q4k_attn_dequant8(kr, kt, l32, sh_K + w32 * q4k_attn_ex_fast_str + (l32 << 3));
                    q4k_attn_dequant8(vr, kt, l32, sh_V + w32 * q4k_attn_ex_fast_str + (l32 << 3));
                }
            }
            q4_sync(it);

            for (int jj = 0; jj < nc; ++jj) {
                if (sh_val[jj] == 0) {
                    continue;
                }
                const float * kptr = sh_K + jj * q4k_attn_ex_fast_str + (l32 << 3);
                const float4  k0   = *reinterpret_cast<const float4 *>(kptr);
                const float4  k1   = *reinterpret_cast<const float4 *>(kptr + 4);
                float         dot  = q4_fma(q0.x, k0.x, q4_fma(q0.y, k0.y, q4_fma(q0.z, k0.z, q0.w * k0.w))) +
                                     q4_fma(q1.x, k1.x, q4_fma(q1.y, k1.y, q4_fma(q1.z, k1.z, q1.w * k1.w)));
                dot = q4_sum16(it, dot);
                if constexpr (Q4_WARP >= 32) {
                    (void) sh_red;
                    dot += q4_shfl_xor(it, dot, 16);
                } else {
                    if ((l32 & 15) == 0) {
                        sh_red[w32 * 2 + (l32 >> 4)] = dot;
                    }
                    q4_sync(it);
                    dot = sh_red[w32 * 2] + sh_red[w32 * 2 + 1];
                    q4_sync(it);
                }
                if (w32 < grp) {
                    const float   m_new = fmaxf(m_cur, dot);
                    const float   alpha = m_cur > ninf ? q4_fast_expf(m_cur - m_new) : 0.0f;
                    const float   p     = q4_fast_expf(dot - m_new);
                    l_cur               = q4_fma(l_cur, alpha, p);
                    m_cur               = m_new;
                    const float * vptr  = sh_V + jj * q4k_attn_ex_fast_str + (l32 << 3);
                    const float4  v0    = *reinterpret_cast<const float4 *>(vptr);
                    const float4  v1    = *reinterpret_cast<const float4 *>(vptr + 4);
                    o0.x                = q4_fma(p, v0.x, o0.x * alpha);
                    o0.y                = q4_fma(p, v0.y, o0.y * alpha);
                    o0.z                = q4_fma(p, v0.z, o0.z * alpha);
                    o0.w                = q4_fma(p, v0.w, o0.w * alpha);
                    o1.x                = q4_fma(p, v1.x, o1.x * alpha);
                    o1.y                = q4_fma(p, v1.y, o1.y * alpha);
                    o1.z                = q4_fma(p, v1.z, o1.z * alpha);
                    o1.w                = q4_fma(p, v1.w, o1.w * alpha);
                }
            }
            if (e0 + 8 < e1_s) {
                q4_sync(it);
            }
        }
    }

    if (w32 < grp) {
        float * pp = a.part + (((int64_t) y * a.nh + (int64_t) g * grp + w32) * ns + s) * q4k_attn_ex_fast_str;
        *reinterpret_cast<float4 *>(pp + (l32 << 3))     = o0;
        *reinterpret_cast<float4 *>(pp + (l32 << 3) + 4) = o1;
        if (l32 == 0) {
            pp[256] = m_cur;
            pp[257] = l_cur;
        }
    }
}

template <int NT>
Q4_DEV void q4k_attn_merge_fast(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
    static_assert(NT == 256, "q4k_attn_merge_fast: NT = 256");
    const q4_step & st = *a.seq.step;
    const int       y  = it.by();
    const int       t  = a.t0 + y;
    if (t >= st.T) {
        return;
    }
    const int     h    = it.bx();
    const int     d    = it.tid();
    const int     ns   = a.ns_max;
    const float   ninf = q4k_ninf();
    const float * base = a.part + ((int64_t) y * a.nh + h) * ns * q4k_attn_ex_fast_str;
    float *       wv   = q4_lds_take<float>(lds, 64u);

    float m = ninf;
    for (int s = 0; s < ns; ++s) {
        m = fmaxf(m, base[(int64_t) s * q4k_attn_ex_fast_str + 256]);
    }
    if (d < ns) {
        const float ms = base[(int64_t) d * q4k_attn_ex_fast_str + 256];
        wv[d]          = (m > ninf && ms > ninf) ? q4_fast_expf(ms - m) : 0.0f;
    }
    q4_sync(it);

    float l = 0.0f;
    float o = 0.0f;
    for (int s = 0; s < ns; ++s) {
        const float w = wv[s];
        l             = q4_fma(base[(int64_t) s * q4k_attn_ex_fast_str + 257], w, l);
        o             = q4_fma(base[(int64_t) s * q4k_attn_ex_fast_str + d], w, o);
    }
    const float   att = l > 0.0f ? (o / l) : 0.0f;
    const int64_t row = ((int64_t) t * a.nh + h) * 256;
    if (a.pregate) {
        a.pregate[row + d] = att;
    }
    a.out[row + d] = att * q4_fast_sigmoid(a.gate[row + d]);
}

// ----------------------------------------------------------------------------------------------------------------
// Tiled FP16 Tensor-Core FlashAttention-style causal GQA prefill (hd == 256, kp == 0, cell_pos == nullptr, sm_70+).
// Grid: (ceil(T / 16), nh), NT = 256 (8 warps). BQ = 16, BKV = 32, HD = 256; SMEM ~45.1 KiB (< 48 KiB).
constexpr int q4k_attn_pf_nt  = 256;
constexpr int q4k_attn_pf_str = 264;  // 256 + 8 halfs (16-byte aligned, bank-conflict free)

Q4A_HD uint64_t q4k_attn_prefill_lds() {
    return (uint64_t) (16u * q4k_attn_pf_str + 32u * q4k_attn_pf_str) * sizeof(uint16_t) +
           (uint64_t) (16u * 256u + 2u * 16u * 32u + 48u) * sizeof(float) + 256u;
}

template <class T>
Q4_DEV T * q4k_attn_lds_take32(unsigned char *& p, size_t n) {
    uintptr_t a = (uintptr_t) p;
    a           = (a + 31u) & ~(uintptr_t) 31u;
    T * r       = reinterpret_cast<T *>(a);
    p           = reinterpret_cast<unsigned char *>(a) + ((n * sizeof(T) + 31u) & ~(size_t) 31u);
    return r;
}

Q4_DEV void q4k_attn_dequant8_f16(const uint8_t * row, uint32_t kt, int l32, uint16_t * dst) {
    if (kt == q4a_kv_q8_0) {
        const uint8_t *  bp = row + (size_t) (l32 >> 2) * 34u;
        const float      d  = q4_f16_to_f32((uint16_t) (bp[0] | ((uint16_t) bp[1] << 8)));
        const uint16_t * q2 = reinterpret_cast<const uint16_t *>(bp + 2 + (l32 & 3) * 8);
        const uint16_t   u0 = q2[0];
        const uint16_t   u1 = q2[1];
        const uint16_t   u2 = q2[2];
        const uint16_t   u3 = q2[3];
        const uint32_t   h0 = q4_f32x2_to_f16x2((float) (int8_t) (u0 & 0xffu) * d, (float) (int8_t) (u0 >> 8) * d);
        const uint32_t   h1 = q4_f32x2_to_f16x2((float) (int8_t) (u1 & 0xffu) * d, (float) (int8_t) (u1 >> 8) * d);
        const uint32_t   h2 = q4_f32x2_to_f16x2((float) (int8_t) (u2 & 0xffu) * d, (float) (int8_t) (u2 >> 8) * d);
        const uint32_t   h3 = q4_f32x2_to_f16x2((float) (int8_t) (u3 & 0xffu) * d, (float) (int8_t) (u3 >> 8) * d);
        *reinterpret_cast<uint4 *>(dst) = make_uint4(h0, h1, h2, h3);
    } else if (kt == q4a_kv_f16) {
        *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(row + (size_t) (l32 << 4));
    } else {
        const float4 * s4 = reinterpret_cast<const float4 *>(row) + (l32 << 1);
        const float4   v0 = s4[0];
        const float4   v1 = s4[1];
        *reinterpret_cast<uint4 *>(dst) =
            make_uint4(q4_f32x2_to_f16x2(v0.x, v0.y), q4_f32x2_to_f16x2(v0.z, v0.w),
                       q4_f32x2_to_f16x2(v1.x, v1.y), q4_f32x2_to_f16x2(v1.z, v1.w));
    }
}

template <int NT>
Q4_DEV void q4k_attn_prefill_tc(const q4_item & it, unsigned char * lds, const q4a_attn & a) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(NT == 256, "q4k_attn_prefill_tc: NT = 256");
    const q4_step & st = *a.seq.step;
    const int       t0 = it.bx() << 4;
    if (t0 >= st.T) {
        return;
    }
    namespace wm          = nvcuda::wmma;
    const int       tid   = it.tid();
    const int       w32   = tid >> 5;
    const int       l32   = tid & 31;
    const int       h     = it.by();
    const int       grp   = a.nh / a.kv.nkv;
    const int       g     = h / grp;
    const int       mlive = (st.T - t0) < 16 ? (st.T - t0) : 16;
    const int       pmax  = st.n0 + t0 + mlive - 1;
    const uint32_t  kt    = a.kv.kv_type;
    const float     ninf  = q4k_ninf();

    unsigned char * p        = lds;
    uint16_t *      sh_Q     = q4k_attn_lds_take32<uint16_t>(p, (size_t) 16 * (size_t) q4k_attn_pf_str);
    uint16_t *      sh_KV    = q4k_attn_lds_take32<uint16_t>(p, (size_t) 32 * (size_t) q4k_attn_pf_str);
    float *         sh_O     = q4k_attn_lds_take32<float>(p, 16u * 256u);
    float *         sh_S     = q4k_attn_lds_take32<float>(p, 2u * 16u * 32u);
    float *         sh_m     = q4k_attn_lds_take32<float>(p, 16u);
    float *         sh_l     = q4k_attn_lds_take32<float>(p, 16u);
    float *         sh_alpha = q4k_attn_lds_take32<float>(p, 16u);

    Q4_UNROLL
    for (int u = 0; u < 4; ++u) {
        const int idx = tid + u * NT;
        const int r   = idx >> 6;
        const int d4  = (idx & 63) << 2;
        uint2     qh  = make_uint2(0u, 0u);
        if (r < mlive) {
            const float4 qv = *reinterpret_cast<const float4 *>(
                a.q + ((int64_t) (t0 + r) * a.nh + h) * 256 + d4);
            qh = make_uint2(q4_f32x2_to_f16x2(qv.x * a.scale, qv.y * a.scale),
                            q4_f32x2_to_f16x2(qv.z * a.scale, qv.w * a.scale));
        }
        *reinterpret_cast<uint2 *>(sh_Q + (size_t) r * (size_t) q4k_attn_pf_str + d4) = qh;
        reinterpret_cast<float4 *>(sh_O)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (tid < 16) {
        sh_m[tid] = ninf;
        sh_l[tid] = 0.0f;
    }
    q4_sync(it);

    const int wk = w32 >> 1;
    const int wn = w32 & 1;
    const int c0 = w32 << 5;

    for (int kv0 = 0; kv0 <= pmax; kv0 += 32) {
        const int nc = (pmax + 1 - kv0) < 32 ? (pmax + 1 - kv0) : 32;

        // 1) Dequantize K[kv0 .. kv0 + nc) -> FP16 in sh_KV[32][264].
        for (int j = w32; j < 32; j += 8) {
            uint16_t * dst = sh_KV + (size_t) j * (size_t) q4k_attn_pf_str + (size_t) (l32 << 3);
            if (j < nc) {
                q4k_attn_dequant8_f16(q4a_k_row(a.kv, st.slot, kv0 + j, g), kt, l32, dst);
            } else {
                *reinterpret_cast<uint4 *>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        q4_sync(it);

        // 2) S = Q[16, 256] @ K[32, 256]^T via Split-K=4 across 8 warps.
        wm::fragment<wm::accumulator, 16, 16, 16, float> acc_s;
        wm::fill_fragment(acc_s, 0.0f);
        const int d_off = wk << 6;
        Q4_UNROLL
        for (int kk = 0; kk < 64; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> af;
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> bf;
            wm::load_matrix_sync(af, reinterpret_cast<const __half *>(sh_Q + d_off + kk), q4k_attn_pf_str);
            wm::load_matrix_sync(
                bf, reinterpret_cast<const __half *>(sh_KV + (size_t) (wn * 16) * (size_t) q4k_attn_pf_str + d_off + kk),
                q4k_attn_pf_str);
            wm::mma_sync(acc_s, af, bf, acc_s);
        }
        if (wk < 2) {
            wm::store_matrix_sync(sh_S + (size_t) wk * 512u + (size_t) (wn * 16), acc_s, 32, wm::mem_row_major);
        }
        q4_sync(it);
        const float sa = sh_S[tid] + sh_S[512 + tid];
        const float sb = sh_S[256 + tid] + sh_S[512 + 256 + tid];
        q4_sync(it);
        if (wk >= 2) {
            wm::store_matrix_sync(sh_S + (size_t) (wk - 2) * 512u + (size_t) (wn * 16), acc_s, 32, wm::mem_row_major);
        }
        q4_sync(it);
        sh_S[tid]       = sa + sh_S[tid] + sh_S[512 + tid];
        sh_S[256 + tid] = sb + sh_S[256 + tid] + sh_S[512 + 256 + tid];
        q4_sync(it);

        // 3) Causal mask + online softmax -> FP16 P in sh_P[16][40] (overlaid on sh_S + 512).
        uint16_t * sh_P = reinterpret_cast<uint16_t *>(sh_S + 512);
        Q4_UNROLL
        for (int rr = 0; rr < 2; ++rr) {
            const int   r     = w32 + rr * 8;
            const int   pos_q = st.n0 + t0 + r;
            const int   kv_p  = kv0 + l32;
            const float sc    = (r < mlive && l32 < nc && kv_p <= pos_q) ? sh_S[r * 32 + l32] : ninf;
            const float m16   = q4_max16(it, sc);
            const float m_blk = fmaxf(m16, q4_shfl_xor(it, m16, 16));
            const float m_old = sh_m[r];
            const float m_new = fmaxf(m_old, m_blk);
            const float alpha = (m_old > -1e30f && m_new > -1e30f) ? q4_fast_expf(m_old - m_new) : 0.0f;
            const float pv    = (sc > -1e30f && m_new > -1e30f) ? q4_fast_expf(sc - m_new) : 0.0f;
            float       l_blk = q4_sum16(it, pv);
            l_blk += q4_shfl_xor(it, l_blk, 16);
            if (l32 == 0) {
                sh_m[r]     = m_new;
                sh_l[r]     = q4_fma(sh_l[r], alpha, l_blk);
                sh_alpha[r] = alpha;
            }
            sh_P[r * 40 + l32] = q4_f32_to_f16(pv);
        }
        q4_sync(it);

        // 4) Dequantize V[kv0 .. kv0 + nc) -> FP16 in sh_KV[32][264].
        for (int j = w32; j < 32; j += 8) {
            uint16_t * dst = sh_KV + (size_t) j * (size_t) q4k_attn_pf_str + (size_t) (l32 << 3);
            if (j < nc) {
                q4k_attn_dequant8_f16(q4a_v_row(a.kv, st.slot, kv0 + j, g), kt, l32, dst);
            } else {
                *reinterpret_cast<uint4 *>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        q4_sync(it);

        // 5) PV = P[16, 32] @ V[32, 256] (warp w32 owns 32 output cols c0 .. c0 + 31).
        wm::fragment<wm::accumulator, 16, 16, 16, float> acc_pv[2];
        wm::fill_fragment(acc_pv[0], 0.0f);
        wm::fill_fragment(acc_pv[1], 0.0f);
        Q4_UNROLL
        for (int kk = 0; kk < 32; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> pf;
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> vf0, vf1;
            wm::load_matrix_sync(pf, reinterpret_cast<const __half *>(sh_P + kk), 40);
            wm::load_matrix_sync(vf0, reinterpret_cast<const __half *>(sh_KV + (size_t) kk * (size_t) q4k_attn_pf_str + c0),
                                 q4k_attn_pf_str);
            wm::load_matrix_sync(
                vf1, reinterpret_cast<const __half *>(sh_KV + (size_t) kk * (size_t) q4k_attn_pf_str + c0 + 16),
                q4k_attn_pf_str);
            wm::mma_sync(acc_pv[0], pf, vf0, acc_pv[0]);
            wm::mma_sync(acc_pv[1], pf, vf1, acc_pv[1]);
        }
        q4_sync(it);

        // 6) Rescale & accumulate PV into sh_O[16][256] (overlaying sh_pv on sh_KV).
        float * sh_pv = reinterpret_cast<float *>(sh_KV);
        wm::store_matrix_sync(sh_pv + c0, acc_pv[0], 256, wm::mem_row_major);
        wm::store_matrix_sync(sh_pv + c0 + 16, acc_pv[1], 256, wm::mem_row_major);
        q4_sync(it);
        Q4_UNROLL
        for (int u = 0; u < 4; ++u) {
            const int    idx = tid + u * NT;
            const int    r   = idx >> 6;
            const float  al  = sh_alpha[r];
            const float4 ov  = reinterpret_cast<const float4 *>(sh_O)[idx];
            const float4 pv  = reinterpret_cast<const float4 *>(sh_pv)[idx];
            reinterpret_cast<float4 *>(sh_O)[idx] =
                make_float4(q4_fma(ov.x, al, pv.x), q4_fma(ov.y, al, pv.y), q4_fma(ov.z, al, pv.z),
                            q4_fma(ov.w, al, pv.w));
        }
        q4_sync(it);
    }

    Q4_UNROLL
    for (int u = 0; u < 4; ++u) {
        const int idx = tid + u * NT;
        const int r   = idx >> 6;
        const int d4  = (idx & 63) << 2;
        if (r < mlive) {
            const float   inv_l = sh_l[r] > 0.0f ? (1.0f / sh_l[r]) : 0.0f;
            const float4  ov    = reinterpret_cast<const float4 *>(sh_O)[idx];
            const int64_t row   = ((int64_t) (t0 + r) * a.nh + h) * 256 + d4;
            const float4  gv    = *reinterpret_cast<const float4 *>(a.gate + row);
            const float4  att   = make_float4(ov.x * inv_l, ov.y * inv_l, ov.z * inv_l, ov.w * inv_l);
            if (a.pregate) {
                *reinterpret_cast<float4 *>(a.pregate + row) = att;
            }
            *reinterpret_cast<float4 *>(a.out + row) =
                make_float4(att.x * q4_fast_sigmoid(gv.x), att.y * q4_fast_sigmoid(gv.y),
                            att.z * q4_fast_sigmoid(gv.z), att.w * q4_fast_sigmoid(gv.w));
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

bool q4g_attn_prefill_supported();
void q4g_attn_prep(q4g_stream_t s, const q4a_attn_prep & a);
void q4g_attn(q4g_stream_t s, const q4a_attn & a, int ta = q4a_attn_ta);
void q4g_attn_ex_fast(q4g_stream_t s, const q4a_attn & a);
void q4g_attn_prefill(q4g_stream_t s, const q4a_attn & a);
void q4g_attn_check();
#endif
