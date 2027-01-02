// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
// Spec: docs/maya-core/spec/backend-table.md
//
// gpu/q4k_attn.h - the attention kernel bodies (docs/maya-core/GPU_DESIGN.md 4.8.2, 4.8.4, 4.8.7) and the KV-type
// helpers the QSA bodies (gpu/q4k_qsa.h) share:
//   q4k_attn_prep<256>   q, k and the indexer queries: RMSNorm per head times its weight, RoPE; the gate copied;
//                        K and V written into the pages in the KV type (F32, F16 or Q8_0);
//   q4k_attn<256>        one partial slot of (token, kv head): its chunks of 64 kept entries folded in order;
//   q4k_attn_merge<256>  the slots of (token, head) merged in order, att/l times sigmoid(gate).
// Every reduction is canonical (5.3): the dots and sums of q4_dot16 / q4_vsum16, maxima exact, fma chains in a fixed
// order, q4x_expf / q4x_sigmoid (5.4), so the bits do not depend on the device, the sub-group width or the number
// of work-groups. The CPU twins are tests/maya-core/gpu/q4c_attn.h.
//
// Architecture: llama.cpp PR 33626 (MIT): build_layer_attn, build_attn_qsa (qwen4exp.cpp); the reference arithmetic
// is q4_ref.cpp's attn_layer.

#pragma once

#include "q4_gpu.h"
#include "q4a_attn.h"

#include "../q4_gguf.h"  // q4::error

#include <cstdint>
#include <string>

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
#if defined(Q4_GPU_HIP)
        if ((n & 31) == 0 && ((uintptr_t) row & 3u) == 0u) {
            uint32_t * dst32 = reinterpret_cast<uint32_t *>(row);
            for (int i = l; i < n / 2; i += 16) {
                const uint32_t h0 = q4_f32_to_f16(buf[2 * i]);
                const uint32_t h1 = q4_f32_to_f16(buf[2 * i + 1]);
                dst32[i]          = h0 | (h1 << 16);
            }
            return;
        }
#endif
        for (int i = l; i < n; i += 16) {
            reinterpret_cast<uint16_t *>(row)[i] = q4_f32_to_f16(buf[i]);
        }
    } else if (kt == q4a_kv_q8_0) {
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
        const int nb = n / 32;
#    if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if ((nb & 1) == 0 && ((uintptr_t) row & 3u) == 0u) {
            const int  base  = (int) q4_lane(it) & ~15;
            uint32_t * dst32 = reinterpret_cast<uint32_t *>(row);
            uint32_t   c_val = 0u;
            int        off   = 0;
            int        wblk  = 0;
            for (int b = 0; b < nb; b += 2) {
                const float * xb0   = buf + b * 32;
                float         amax0 = 0.0f;
                Q4_UNROLL
                for (int j = 0; j < 32; ++j) {
                    const float v = q4_fabsf(xb0[j]);
                    amax0         = amax0 > v ? amax0 : v;
                }
                const float    d0  = amax0 / 127.0f;
                const float    id0 = d0 != 0.0f ? 1.0f / d0 : 0.0f;
                const uint32_t h0  = q4_f32_to_f16(d0);
                const uint32_t q00 = (uint32_t) q4k_trunc_i32(q4x_roundf(xb0[2 * l] * id0)) & 0xffu;
                const uint32_t q01 = (uint32_t) q4k_trunc_i32(q4x_roundf(xb0[2 * l + 1] * id0)) & 0xffu;
                const uint32_t p0  = q00 | (q01 << 8);

                const float * xb1   = xb0 + 32;
                float         amax1 = 0.0f;
                Q4_UNROLL
                for (int j = 0; j < 32; ++j) {
                    const float v = q4_fabsf(xb1[j]);
                    amax1         = amax1 > v ? amax1 : v;
                }
                const float    d1  = amax1 / 127.0f;
                const float    id1 = d1 != 0.0f ? 1.0f / d1 : 0.0f;
                const uint32_t h1  = q4_f32_to_f16(d1);
                const uint32_t q10 = (uint32_t) q4k_trunc_i32(q4x_roundf(xb1[2 * l] * id1)) & 0xffu;
                const uint32_t q11 = (uint32_t) q4k_trunc_i32(q4x_roundf(xb1[2 * l + 1] * id1)) & 0xffu;
                const uint32_t p1  = q10 | (q11 << 8);

                const uint32_t p0_lo = q4_shfl(it, p0, base + (l == 0 ? 0 : (l <= 7 ? (2 * l - 1) : 15)));
                const uint32_t p0_hi = q4_shfl(it, p0, base + (l <= 7 ? (2 * l) : 0));
                const uint32_t p1_lo = q4_shfl(it, p1, base + (l >= 9 ? (2 * (l - 9)) : 14));
                const uint32_t p1_hi = q4_shfl(it, p1, base + (l >= 9 ? (2 * (l - 9) + 1) : 15));
                const uint32_t w_in  = (l == 0) ? (h0 | (p0_hi << 16))
                                     : (l < 8)  ? (p0_lo | (p0_hi << 16))
                                     : (l == 8) ? (p0_lo | (h1 << 16))
                                                : (p1_lo | (p1_hi << 16));
                const uint32_t w_ex  = p1_lo | (p1_hi << 16);

                const uint32_t sh_in  = q4_shfl(it, w_in, base + (l >= off ? l - off : 0));
                const uint32_t sh_rem = q4_shfl(it, w_in, base + (l < off ? 16 - off + l : 0));
                const uint32_t sh_ex  = q4_shfl(it, w_ex, base);
                dst32[wblk * 16 + l]  = (l < off) ? c_val : sh_in;
                ++wblk;
                c_val = (l < off) ? sh_rem : (l == off ? sh_ex : c_val);
                ++off;
                if (off == 16) {
                    dst32[wblk * 16 + l] = c_val;
                    ++wblk;
                    off = 0;
                }
            }
            if (off > 0 && l < off) {
                dst32[wblk * 16 + l] = c_val;
            }
            return;
        }
#    endif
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
#    if defined(Q4_GPU_HIP)
            if (((uintptr_t) bp & 1u) == 0u) {
                uint16_t * bp16 = reinterpret_cast<uint16_t *>(bp);
                if (l == 0) {
                    bp16[0] = q4_f32_to_f16(d);
                }
                const uint32_t q0 = (uint32_t) q4k_trunc_i32(q4x_roundf(xb[2 * l] * id)) & 0xffu;
                const uint32_t q1 = (uint32_t) q4k_trunc_i32(q4x_roundf(xb[2 * l + 1] * id)) & 0xffu;
                bp16[1 + l]       = (uint16_t) (q0 | (q1 << 8));
            } else {
                if (l == 0) {
                    const uint16_t h = q4_f32_to_f16(d);
                    bp[0]            = (uint8_t) (h & 0xffu);
                    bp[1]            = (uint8_t) (h >> 8);
                }
                bp[2 + l]      = (uint8_t) ((uint32_t) q4k_trunc_i32(q4x_roundf(xb[l] * id)) & 0xffu);
                bp[2 + 16 + l] = (uint8_t) ((uint32_t) q4k_trunc_i32(q4x_roundf(xb[16 + l] * id)) & 0xffu);
            }
#    else
            if (l == 0) {
                const uint16_t h = q4_f32_to_f16(d);
                bp[0]            = (uint8_t) (h & 0xffu);
                bp[1]            = (uint8_t) (h >> 8);
            }
            bp[2 + l]      = (uint8_t) ((uint32_t) q4k_trunc_i32(q4x_roundf(xb[l] * id)) & 0xffu);
            bp[2 + 16 + l] = (uint8_t) ((uint32_t) q4k_trunc_i32(q4x_roundf(xb[16 + l] * id)) & 0xffu);
#    endif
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
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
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
        const int n_half = n_rot / 2;
        for (int ic = l; ic < n_half; ic += 16) {
            const float c = rope[2 * ic], s = rope[2 * ic + 1];
            const float x0 = buf[ic], x1 = buf[ic + n_half];
            const float a0 = x0 * c, a1 = x1 * s, b0 = x0 * s, b1 = x1 * c;
            buf[ic]        = a0 - a1;
            buf[ic + n_half] = b0 + b1;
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

// Q4_0 uses the signed first extremum as scale and pairs the two halves of a block.
Q4_DEV void q4k_pack_q4(const q4_item & it, const float * x, uint8_t * dst, int n) {
    for (int b = q4_lane16(it); b < n / 32; b += 16) {
        const float * v = x + b * 32;
        uint8_t * out = dst + b * 18;
        float peak = 0;
        for (int i = 0; i < 32; ++i) {
            if (q4_fabsf(v[i]) > q4_fabsf(peak)) peak = v[i];
        }
        const float d = peak / -8.f, id = d == 0.f ? 0.f : 1.f / d;
        const uint16_t scale = q4_f32_to_f16(d);
        out[0] = uint8_t(scale);
        out[1] = uint8_t(scale >> 8);
        for (int i = 0; i < 16; ++i) {
            const int lo = q4k_trunc_i32(v[i] * id + 8.5f);
            const int hi = q4k_trunc_i32(v[i + 16] * id + 8.5f);
            out[2 + i] = uint8_t((lo > 15 ? 15 : lo) | ((hi > 15 ? 15 : hi) * 16));
        }
    }
}

template <int NT, bool Packed = false> Q4_DEV void q4k_attn_prep(const q4_item & it, unsigned char * lds, const q4a_attn_prep & a) {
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
    } else if (kind == 1 || kind == 2) {
        const bool value = kind == 2;
        const int cell = st.n0 + t;
        if constexpr (Packed) {
            if (a.kv.ring_cells) {
                uint16_t * dst = q4a_ring_row(a.kv, st.slot, cell, h, value);
                if ((hd & 31) == 0 && (reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) {
                    uint32_t * dst32 = reinterpret_cast<uint32_t *>(dst);
                    for (int i = l; i < (hd >> 1); i += 16) {
                        const uint32_t h0 = (uint32_t) q4_f32_to_f16(buf[2 * i]);
                        const uint32_t h1 = (uint32_t) q4_f32_to_f16(buf[2 * i + 1]);
                        dst32[i]          = h0 | (h1 << 16);
                    }
                } else {
                    for (int i = l; i < hd; i += 16) dst[i] = q4_f32_to_f16(buf[i]);
                }
            }
            if (a.kv.k_bits) return;  // a separate launch seals complete groups
        }
        uint8_t * row;
        if (Packed && a.dma_k) {
            const uint32_t type = (value ? a.kv.v_q4 : a.kv.k_q4) ? q4a_kv_q4_0 : a.kv.kv_type;
            row = (value ? a.dma_v : a.dma_k) + (uint64_t(t) * a.kv.nkv + h) * q4a_kv_row_bytes(type, hd);
        } else {
            row = value ? q4a_v_row(a.kv, st.slot, cell, h) : q4a_k_row(a.kv, st.slot, cell, h);
        }
        if (Packed && (value ? a.kv.v_q4 : a.kv.k_q4)) {
            q4k_pack_q4(it, buf, row, hd);
        } else {
            q4k_kv_store(it, buf, row, a.kv.kv_type, hd);
        }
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
                } else {
                    const int32_t * cp = q4a_cell_pos(a.kv, st.slot, e);
                    const bool      masked =
                        cp[0] > pin[0] || (cp[0] == pin[0] && (cp[1] > pin[1] || (cp[1] == pin[1] && cp[2] > pin[2])));
                    cell = masked ? -1 : e;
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

#if !defined(__METAL_VERSION__)  // the host side: the Metal compiler reads only the kernels above
// host: the launchers' shape checks (q4::error before anything is queued); they return the group-local bytes
inline bool q4k_packed(const q4a_kv & kv) {
    return kv.k_bits || kv.k_q4 || kv.v_q4 || kv.tail || kv.clock_base;
}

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
    if (a.nh < 0 || a.n_rot < 0 || a.n_rot > a.kv.hd || a.n_rot % 2 != 0 ||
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
void q4g_attn_prep(q4g_stream_t s, const q4a_attn_prep & a);
void q4g_attn(q4g_stream_t s, const q4a_attn & a, int ta = q4a_attn_ta);
void q4g_attn_check();
#endif
#endif  // !__METAL_VERSION__
