// Spec: docs/maya-core/spec/blobs.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "q4k_attn.h"
#include "q4k_kvarn.h"

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
namespace q4::kvarn {

Q4_DEV kv_clock::cache residency(const q4a_kv & kv, int slot) {
    return kv_clock::cache(kv.clock_layout, kv.clock_base + slot * kv.clock_slot_bytes);
}

// The backing pages are authoritative. A seal can change the scale of
// every channel, including channels in pools preceding a rejected suffix.
Q4_DEV void invalidate(const q4a_attn_prep & a) {
    const auto & st = *a.seq.step;
    auto cache = residency(a.kv, st.slot);
    const int end = st.n0 + st.T;
    const int limit = a.kv.k_bits ? end / width : (end + width - 1) / width;
    for (int i = st.n0 / width; i < limit; ++i) cache.invalidate_tile(i);
}

// Plan a sub-batch without a device-to-host round trip. The query list
// itself is never modified, even for duplicate or over-capacity requests.
Q4_DEV void plan(const q4a_attn & a, int n) {
    const auto & st = *a.seq.step;
    auto cache = residency(a.kv, st.slot);
    cache.begin();
    const int complete = a.kv.k_bits ? (st.n0 + st.T) / width * 32 : (st.n0 + st.T) / 4;
    for (int pass = 0; pass < 2; ++pass) {
        for (int t = a.t0; t < st.T && t < a.t0 + n; ++t) {
            for (int j = 0; j < a.n_sel[t]; ++j) {
                const int p = a.pools[int64_t(t) * a.ld_pools + j];
                if (p < 0 || p >= complete) continue;
                if (!a.kv.clock_prefetch && q4a_in_tail(a.kv, st.n0 + t, p * 4)) continue;
                if (pass) cache.request(p);
                else cache.pin(p);
            }
        }
    }
}

Q4_DEV void gather(const q4_item & it, const q4a_attn & a, int blocks) {
    const int slot = a.seq.step->slot;
    const auto & kv = a.kv;
    auto cache = residency(kv, slot);
    for (int i = it.bx(); i < cache.pending_count(); i += blocks) {
        const int f = cache.pending(i), cell = cache.pool(f) * 4;
        for (int v = 0; v < 2; ++v) {
            auto * dst = cache.rows(f, v != 0);
            const int bits = v ? kv.v_bits : kv.k_bits;
            if (!bits) {
                const bool q4 = v ? kv.v_q4 : kv.k_q4;
                const int bytes = 4 * kv.nkv * (q4 ? 144 : 272);
                const auto * src = v ? q4a_v_row(kv, slot, cell, 0) : q4a_k_row(kv, slot, cell, 0);
                for (int j = it.tid(); j < bytes / 4; j += 128)
                    reinterpret_cast<uint32_t *>(dst)[j] = reinterpret_cast<const uint32_t *>(src)[j];
                continue;
            }
            const int row = cell % width;
            const size_t slice_stride = (size_t) 16 + (size_t) 64 * (size_t) bits;
            for (int s = 0; s < 2 * kv.nkv; ++s) {
                const auto * src = q4a_kv_tile(kv, slot, cell, s / 2, s % 2, v != 0);
                auto * slice = dst + (size_t) s * slice_stride;
                if (cache.fill_channels(f) && it.tid() < 64) {
                    auto * channels = cache.channels(f, v != 0) + (size_t) s * 256u;
                    reinterpret_cast<uint32_t *>(channels)[it.tid()] = reinterpret_cast<const uint32_t *>(src)[it.tid()];
                }
                if (it.tid() < 4) {
                    const int offset = width * (1 + it.tid() / 2) + row + (it.tid() % 2) * 2;
                    reinterpret_cast<uint32_t *>(slice)[it.tid()] = reinterpret_cast<const uint32_t *>(src)[offset / 2];
                }
                if (it.tid() < 16 * bits)
                    reinterpret_cast<uint32_t *>(slice + 16)[it.tid()] =
                        reinterpret_cast<const uint32_t *>(src + plane_offset(bits, row, 0))[it.tid()];
            }
        }
        // Publication is observed only by later kernels on this stream.
        q4_sync(it);
        if (!it.tid()) cache.publish(f);
    }
}

Q4_DEV void seal_group(const q4_item & it, unsigned char * lds, const q4a_attn_prep & a) {
    const auto & st = *a.seq.step;
    const int cell = (st.n0 / width + it.by()) * width;
    if (cell + width > st.n0 + st.T) return;
    const bool value = it.bz() != 0;
    const int slices = a.kv.hd / width, h = it.bx() / slices, i = it.bx() % slices;
    const int bits = value ? a.kv.v_bits : a.kv.k_bits;
    uint8_t * dst = a.dma_k ? (value ? a.dma_v : a.dma_k) +
                    (uint64_t(it.by()) * a.kv.nkv * slices + it.bx()) * tile_bytes(bits)
                    : q4a_kv_tile(a.kv, st.slot, cell, h, i, value);
    seal(it, lds, q4a_ring_row(a.kv, st.slot, cell, h, value) + i * width, a.kv.hd * a.kv.nkv,
         dst, bits, a.kv.fit_iters);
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
Q4_DEV void load(const q4a_kv & kv, int slot, int cell, int head, int lane, bool tail, float * x,
                 int frame) {
    if (tail) {
        const auto * row = q4a_ring_row(kv, slot, cell, head, Value);
        Q4_UNROLL
        for (int j = 0; j < 8; ++j) x[j] = q4_f16_to_f32(row[32 * j + lane]);
    } else if constexpr (Bits != 0) {
        const int rows = frame >= 0 ? 4 : width, r = cell % rows;
        const int stride = frame >= 0 ? 16 + 64 * Bits : tile_bytes(Bits);
        const auto * base = frame >= 0 ? residency(kv, slot).rows(frame, Value) + head * 2 * stride
                                       : q4a_kv_tile(kv, slot, cell, head, 0, Value);
        Q4_UNROLL
        for (int i = 0; i < 2; ++i) {
            const auto * tile = base + i * stride;
            const auto * channels = frame >= 0 ? residency(kv, slot).channels(frame, Value) + (head * 2 + i) * 256 : tile;
            const auto * meta = reinterpret_cast<const uint16_t *>(tile + (frame >= 0 ? 0 : 256));
            const float minimum = q4_f16_to_f32(meta[r]), step = q4_f16_to_f32(meta[rows + r]);
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                int code = 0;
                Q4_UNROLL
                for (int p = 0; p < Bits; ++p) {
                    const auto * plane = reinterpret_cast<const uint32_t *>(meta + 2 * rows) + 4 * (r * Bits + p);
                    code |= ((plane[j] >> lane) & 1u) << p;
                }
                const auto * factors = reinterpret_cast<const uint16_t *>(channels);
                x[4 * i + j] = reconstruct(code, q4_f16_to_f32(factors[j * 32 + lane]), minimum, step);
            }
        }
    } else {
        const int stride = (Value ? kv.v_q4 : kv.k_q4) ? 144 : 272;
        const auto * row = frame >= 0 ? residency(kv, slot).rows(frame, Value) + (cell % 4 * kv.nkv + head) * stride
            : Value ? q4a_v_row(kv, slot, cell, head) : q4a_k_row(kv, slot, cell, head);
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
template<int NT, int K, int V>
Q4_DEV void partial(const q4_item & it, const q4a_attn & a, float * scratch) {
    const auto & st = *a.seq.step;
    const int s = it.bx(), y = it.bz(), t = a.t0 + y;
    if (t >= st.T) return;
    const int rank = st.n0 + t, kept = q4k_attn_kept(a, t, rank), ns = q4a_attn_ns(kept);
    if (s >= ns) return;
    // For short batches split 64-row chunks among eight warps and reuse
    // their unpacked rows across two heads of the same GQA group.
    const int warp = it.tid() / 32;
    constexpr bool split = NT == 256;
    constexpr int heads = split ? 2 : 1;
    const int h0 = it.by() * 2 + (split ? 0 : warp);
    const int h = h0 < a.nh ? h0 : 0, head = h / (a.nh / a.kv.nkv), lane = it.tid() % 32;
    const float * src = a.q + (int64_t(t) * a.nh + h) * 256;
    struct state {
        float q[8], rq[8], raw[8], rot[8];
        float m, sum;
    };
    state acc[heads] = {};
    Q4_UNROLL
    for (int j = 0; j < heads; ++j) {
        auto & z = acc[j];
        z.m = q4k_ninf();
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) z.rq[i] = z.q[i] = src[j * 256 + 32 * i + lane];
        if constexpr (K) {
            transform(it, z.rq);
            transform(it, z.rq + 4);
        }
    }
    for (int base = s * 64; base < kept; base += ns * 64) {
        const int end = base + 64 < kept ? base + 64 : kept;
        for (int e = base + (split ? warp : 0); e < end; e += split ? 8 : 1) {
            const int cell = selected(a, t, rank, e);
            if (cell < 0) continue;
            const bool tail = q4a_in_tail(a.kv, rank, cell);
            float key[8], val[8];
            const int frame = a.kv.clock_base && !tail ? residency(a.kv, st.slot).lookup(cell / 4) : -1;
            load<K, false>(a.kv, st.slot, cell, head, lane, tail, key, frame);
            load<V, true>(a.kv, st.slot, cell, head, lane, tail, val, frame);
            Q4_UNROLL
            for (int j = 0; j < heads; ++j) {
                auto & z = acc[j];
                float dot = 0.f;
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) dot = q4x_fma(tail ? z.q[i] : z.rq[i], key[i], dot);
                Q4_UNROLL
                for (int d = 16; d; d /= 2) dot += q4_shfl_xor(it, dot, d);
                const float score = dot * a.scale, next = fmaxf(z.m, score);
                const float old = q4x_expf(z.m - next), w = q4x_expf(score - next);
                z.sum = q4x_fma(z.sum, old, w);
                z.m = next;
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    z.raw[i] = q4x_fma(z.raw[i], old, !K || tail ? val[i] * w : 0.f);
                    if constexpr (K) z.rot[i] = q4x_fma(z.rot[i], old, tail ? 0.f : val[i] * w);
                }
            }
        }
    }
    Q4_UNROLL
    for (int j = 0; j < heads; ++j) {
        auto & z = acc[j];
        if constexpr (K) {
            transform(it, z.rot);
            transform(it, z.rot + 4);
        }
        if (h0 >= a.nh) return;
        auto * out = a.part + ((int64_t(y) * a.nh + h + j) * q4a_attn_slots + s) * 258;
        if constexpr (split) {
            if (j) q4_sync(it);
            float * maxima = scratch + 8 * 256;
            float * sums = maxima + 8;
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) scratch[warp * 256 + i * 32 + lane] = z.raw[i] + z.rot[i];
            if (!lane) {
                maxima[warp] = z.m;
                sums[warp] = z.sum;
            }
            q4_sync(it);
            float peak = q4k_ninf();
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) peak = fmaxf(peak, maxima[i]);
            float total = 0.f, value = 0.f;
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                const float w = sums[i] > 0.f ? q4x_expf(maxima[i] - peak) : 0.f;
                value = q4x_fma(scratch[i * 256 + it.tid()], w, value);
                total = q4x_fma(sums[i], w, total);
            }
            out[it.tid()] = value;
            if (!it.tid()) {
                out[256] = peak;
                out[257] = total;
            }
        } else {
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) out[i * 32 + lane] = z.raw[i] + z.rot[i];
            if (!lane) {
                out[256] = z.m;
                out[257] = z.sum;
            }
        }
    }
}

}  // namespace q4::kvarn
#endif
