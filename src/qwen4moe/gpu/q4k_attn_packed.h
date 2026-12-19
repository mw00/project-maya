// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
#pragma once

#include "q4k_attn.h"
#include "q4k_kvarn.h"

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
namespace q4::kvarn {

Q4_DEV void seal_group(const q4_item & it, unsigned char * lds, const q4a_attn_prep & a) {
    const auto & st = *a.seq.step;
    const int cell = (st.n0 / width + it.by()) * width;
    if (cell + width > st.n0 + st.T) return;
    const bool value = it.bz() != 0;
    const int slices = a.kv.hd / width, h = it.bx() / slices, i = it.bx() % slices;
    seal(it, lds, q4a_ring_row(a.kv, st.slot, cell, h, value) + i * width, a.kv.hd * a.kv.nkv,
         q4a_kv_tile(a.kv, st.slot, cell, h, i, value), value ? a.kv.v_bits : a.kv.k_bits, a.kv.fit_iters);
}

// Each logical group of 32 lanes owns a head. Its four registers per slice
// are spaced 32 channels apart, in the same order used by the encoder.
Q4_DEV void transform(const q4_item & it, float * x) {
    Q4_UNROLL
    for (int i = 0; i < 4; ++i) {
        Q4_UNROLL
        for (int s = 1; s < 32; s *= 2) {
            const float other = q4_shfl_xor(it, x[i], s);
            x[i] = it.tid() & s ? other - x[i] : x[i] + other;
        }
    }
    const float a = x[0] + x[1], b = x[0] - x[1], c = x[2] + x[3], d = x[2] - x[3];
    x[0] = (a + c) * inv_sqrt_width;
    x[1] = (b + d) * inv_sqrt_width;
    x[2] = (a - c) * inv_sqrt_width;
    x[3] = (b - d) * inv_sqrt_width;
}

template<int Bits, bool Value>
Q4_DEV void load(const q4a_kv & kv, int slot, int cell, int head, int lane, bool tail, float * x) {
    if (tail) {
        const auto * row = q4a_ring_row(kv, slot, cell, head, Value);
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) x[j] = q4_f16_to_f32(row[32 * j + lane]);
    } else if constexpr (Bits != 0) {
        const int r = cell % width;
        const auto * base = q4a_kv_tile(kv, slot, cell, head, 0, Value);
        Q4_UNROLL
        for (int i = 0; i < 2; ++i) {
            const auto * tile = base + i * tile_bytes(Bits);
            const auto * meta = reinterpret_cast<const uint16_t *>(tile);
            const float minimum = q4_f16_to_f32(meta[width + r]), step = q4_f16_to_f32(meta[2 * width + r]);
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                int code = 0;
                Q4_UNROLL
                for (int p = 0; p < Bits; ++p) {
                    const auto * plane = reinterpret_cast<const uint32_t *>(tile + plane_offset(Bits, r, p));
                    code |= ((plane[j] >> lane) & 1u) << p;
                }
                x[4 * i + j] = reconstruct(code, q4_f16_to_f32(meta[j * 32 + lane]), minimum, step);
            }
        }
    } else {
        const auto * row = Value ? q4a_v_row(kv, slot, cell, head) : q4a_k_row(kv, slot, cell, head);
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) {
            if (Value ? kv.v_q4 : kv.k_q4) {
                const auto * b = row + 18 * j;
                const int code = (b[2 + lane % 16] >> (lane < 16 ? 0 : 4)) & 15;
                x[j] = (code - 8) * q4_f16_to_f32(uint16_t(b[0] | (b[1] << 8)));
            } else {
                x[j] = q4k_kv_get(kv.kv_type, row, j * 32 + lane);
            }
        }
    }
}

Q4_DEV int selected(const q4a_attn & a, int t, int rank, int e) {
    if (a.kp > 0) {
        const int full = a.n_sel[t] * a.kp;
        if (e < full) return a.pools[int64_t(t) * a.ld_pools + e / a.kp] * a.kp + e % a.kp;
        return rank + 1 - (rank + 1) % a.kp + e - full;
    }
    const auto * pos = q4a_cell_pos(a.kv, a.seq.step->slot, e);
    const auto * pin = q4a_pin(a.seq) + int64_t(t) * 4;
    for (int i = 0; i < 3; ++i) {
        if (pos[i] != pin[i]) return pos[i] > pin[i] ? -1 : e;
    }
    return e;
}

// Fold scores from the original and transformed bases in the same softmax.
// Only the transformed subtotal needs an inverse Hadamard before the usual merge.
template<int K, int V>
Q4_DEV void partial(const q4_item & it, const q4a_attn & a) {
    const auto & st = *a.seq.step;
    const int s = it.bx(), y = it.bz(), t = a.t0 + y;
    if (t >= st.T) return;
    const int rank = st.n0 + t, kept = q4k_attn_kept(a, t, rank), ns = q4a_attn_ns(kept);
    if (s >= ns) return;
    const int h0 = it.by() * 2 + it.tid() / 32;
    const int h = h0 < a.nh ? h0 : 0, head = h / (a.nh / a.kv.nkv), lane = it.tid() % 32;
    const float * src = a.q + (int64_t(t) * a.nh + h) * 256;
    float q[8], rq[8], raw[8] = {}, rot[8] = {};
    Q4_UNROLL
    for (int i = 0; i < 8; ++i) rq[i] = q[i] = src[32 * i + lane];
    if constexpr (K) {
        transform(it, rq);
        transform(it, rq + 4);
    }
    float m = q4k_ninf(), sum = 0.f;
    for (int base = s * 64; base < kept; base += ns * 64) {
        const int end = base + 64 < kept ? base + 64 : kept;
        for (int e = base; e < end; ++e) {
            const int cell = selected(a, t, rank, e);
            if (cell < 0) continue;
            const bool tail = q4a_in_tail(a.kv, rank, cell);
            float key[8], val[8];
            load<K, false>(a.kv, st.slot, cell, head, lane, tail, key);
            load<V, true>(a.kv, st.slot, cell, head, lane, tail, val);
            float dot = 0.f;
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) dot = q4x_fma(tail ? q[i] : rq[i], key[i], dot);
            Q4_UNROLL
            for (int d = 16; d; d /= 2) dot += q4_shfl_xor(it, dot, d);
            const float score = dot * a.scale, next = fmaxf(m, score);
            const float old = q4x_expf(m - next), w = q4x_expf(score - next);
            sum = q4x_fma(sum, old, w);
            m = next;
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                raw[i] = q4x_fma(raw[i], old, !K || tail ? val[i] * w : 0.f);
                if constexpr (K) rot[i] = q4x_fma(rot[i], old, tail ? 0.f : val[i] * w);
            }
        }
    }
    if constexpr (K) {
        transform(it, rot);
        transform(it, rot + 4);
    }
    if (h0 >= a.nh) return;
    auto * out = a.part + ((int64_t(y) * a.nh + h) * q4a_attn_slots + s) * 258;
    Q4_UNROLL
    for (int i = 0; i < 8; ++i) out[i * 32 + lane] = raw[i] + rot[i];
    if (!lane) {
        out[256] = m;
        out[257] = sum;
    }
}

}  // namespace q4::kvarn
#endif
