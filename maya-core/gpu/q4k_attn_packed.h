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

// Sol-Attn2 Linear Offset & Channel-Scale Folding for Packed KVarN tiles:
// Loads per-tile channel scales once per 128-row tile (eliminating 127/128ths of channel
// metadata loads) and folds channel_c & minimum_r out of both Q*K and P*V inner loops
// (100% algebraically lossless).
template<int Bits, bool Value>
Q4_DEV void load_tile_channels(const q4a_kv & kv, int slot, int cell, int head, int lane, int frame, float * ch) {
    const int stride = frame >= 0 ? 16 + 64 * Bits : tile_bytes(Bits);
    const auto * base = frame >= 0 ? residency(kv, slot).rows(frame, Value) + head * 2 * stride
                                   : q4a_kv_tile(kv, slot, cell, head, 0, Value);
    Q4_UNROLL
    for (int i = 0; i < 2; ++i) {
        const auto * tile = base + i * stride;
        const auto * channels = frame >= 0 ? residency(kv, slot).channels(frame, Value) + (head * 2 + i) * 256 : tile;
        const auto * factors = reinterpret_cast<const uint16_t *>(channels);
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) ch[4 * i + j] = q4_f16_to_f32(factors[j * 32 + lane]);
    }
}

template<int Bits, bool Value>
Q4_DEV void load_packed_codes(const q4a_kv & kv, int slot, int cell, int head, int lane, int frame,
                              float * codes, float * lo_out, float * step_out) {
    const int rows = frame >= 0 ? 4 : width, r = cell % rows;
    const int stride = frame >= 0 ? 16 + 64 * Bits : tile_bytes(Bits);
    const auto * base = frame >= 0 ? residency(kv, slot).rows(frame, Value) + head * 2 * stride
                                   : q4a_kv_tile(kv, slot, cell, head, 0, Value);
    Q4_UNROLL
    for (int i = 0; i < 2; ++i) {
        const auto * tile = base + i * stride;
        const auto * meta = reinterpret_cast<const uint16_t *>(tile + (frame >= 0 ? 0 : 256));
        lo_out[i]   = q4_f16_to_f32(meta[r]);
        step_out[i] = q4_f16_to_f32(meta[rows + r]);
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            int code = 0;
            Q4_UNROLL
            for (int p = 0; p < Bits; ++p) {
                const auto * plane = reinterpret_cast<const uint32_t *>(meta + 2 * rows) + 4 * (r * Bits + p);
                code |= ((plane[j] >> lane) & 1u) << p;
            }
            codes[4 * i + j] = (float) code;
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
    if constexpr (K > 0 && V > 0) {
        int   cur_tile_key = -1;
        float ch_v[8] = {};
        float q_ch[heads][8] = {};
        float q_sum[heads][2] = {};
        float v_min_acc[heads][2] = {};
        float v_code_acc[heads][8] = {};

        auto flush_tile = [&]() {
            if (cur_tile_key < 0) return;
            Q4_UNROLL
            for (int j = 0; j < heads; ++j) {
                auto & z = acc[j];
                Q4_UNROLL
                for (int i = 0; i < 4; ++i)
                    z.rot[i] = q4x_fma(ch_v[i], v_min_acc[j][0] + v_code_acc[j][i], z.rot[i]);
                Q4_UNROLL
                for (int i = 4; i < 8; ++i)
                    z.rot[i] = q4x_fma(ch_v[i], v_min_acc[j][1] + v_code_acc[j][i], z.rot[i]);
                v_min_acc[j][0] = v_min_acc[j][1] = 0.f;
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) v_code_acc[j][i] = 0.f;
            }
            cur_tile_key = -1;
        };

        for (int base = s * 64; base < kept; base += ns * 64) {
            const int end = base + 64 < kept ? base + 64 : kept;
            for (int e = base + (split ? warp : 0); e < end; e += split ? 8 : 1) {
                const int cell = selected(a, t, rank, e);
                if (cell < 0) continue;
                const bool tail = q4a_in_tail(a.kv, rank, cell);
                if (tail) {
                    flush_tile();
                    float key[8], val[8];
                    load<K, false>(a.kv, st.slot, cell, head, lane, true, key, -1);
                    load<V, true>(a.kv, st.slot, cell, head, lane, true, val, -1);
                    Q4_UNROLL
                    for (int j = 0; j < heads; ++j) {
                        auto & z = acc[j];
                        float dot = 0.f;
                        Q4_UNROLL
                        for (int i = 0; i < 8; ++i) dot = q4x_fma(z.q[i], key[i], dot);
                        Q4_UNROLL
                        for (int d = 16; d; d /= 2) dot += q4_shfl_xor(it, dot, d);
                        const float score = dot * a.scale, next = fmaxf(z.m, score);
                        const float old = q4x_expf(z.m - next), w = q4x_expf(score - next);
                        z.sum = q4x_fma(z.sum, old, w);
                        z.m = next;
                        Q4_UNROLL
                        for (int i = 0; i < 8; ++i) {
                            z.raw[i] = q4x_fma(z.raw[i], old, val[i] * w);
                            z.rot[i] *= old;
                        }
                    }
                    continue;
                }
                const int frame = a.kv.clock_base ? residency(a.kv, st.slot).lookup(cell / 4) : -1;
                const int tile_key = frame >= 0 ? (frame | 0x40000000) : (cell / width);
                if (tile_key != cur_tile_key) {
                    flush_tile();
                    float ch_k[8];
                    load_tile_channels<K, false>(a.kv, st.slot, cell, head, lane, frame, ch_k);
                    load_tile_channels<V, true>(a.kv, st.slot, cell, head, lane, frame, ch_v);
                    Q4_UNROLL
                    for (int j = 0; j < heads; ++j) {
                        float s0 = 0.f, s1 = 0.f;
                        Q4_UNROLL
                        for (int i = 0; i < 4; ++i) { q_ch[j][i] = acc[j].rq[i] * ch_k[i]; s0 += q_ch[j][i]; }
                        Q4_UNROLL
                        for (int i = 4; i < 8; ++i) { q_ch[j][i] = acc[j].rq[i] * ch_k[i]; s1 += q_ch[j][i]; }
                        Q4_UNROLL
                        for (int d = 16; d; d /= 2) {
                            s0 += q4_shfl_xor(it, s0, d);
                            s1 += q4_shfl_xor(it, s1, d);
                        }
                        q_sum[j][0] = s0;
                        q_sum[j][1] = s1;
                    }
                    cur_tile_key = tile_key;
                }
                float ck[8], cv[8], lo_k[2], step_k[2], lo_v[2], step_v[2];
                load_packed_codes<K, false>(a.kv, st.slot, cell, head, lane, frame, ck, lo_k, step_k);
                load_packed_codes<V, true>(a.kv, st.slot, cell, head, lane, frame, cv, lo_v, step_v);
                Q4_UNROLL
                for (int j = 0; j < heads; ++j) {
                    auto & z = acc[j];
                    float d0 = 0.f, d1 = 0.f;
                    Q4_UNROLL
                    for (int i = 0; i < 4; ++i) d0 = q4x_fma(ck[i], q_ch[j][i], d0);
                    Q4_UNROLL
                    for (int i = 4; i < 8; ++i) d1 = q4x_fma(ck[i], q_ch[j][i], d1);
                    Q4_UNROLL
                    for (int d = 16; d; d /= 2) {
                        d0 += q4_shfl_xor(it, d0, d);
                        d1 += q4_shfl_xor(it, d1, d);
                    }
                    const float dot = q4x_fma(lo_k[0], q_sum[j][0], step_k[0] * d0) +
                                      q4x_fma(lo_k[1], q_sum[j][1], step_k[1] * d1);
                    const float score = dot * a.scale, next = fmaxf(z.m, score);
                    const float old = q4x_expf(z.m - next), w = q4x_expf(score - next);
                    z.sum = q4x_fma(z.sum, old, w);
                    z.m = next;
                    if (old != 1.f) {
                        Q4_UNROLL
                        for (int i = 0; i < 8; ++i) {
                            z.raw[i] *= old;
                            z.rot[i] *= old;
                            v_code_acc[j][i] *= old;
                        }
                        v_min_acc[j][0] *= old;
                        v_min_acc[j][1] *= old;
                    }
                    v_min_acc[j][0] = q4x_fma(w, lo_v[0], v_min_acc[j][0]);
                    v_min_acc[j][1] = q4x_fma(w, lo_v[1], v_min_acc[j][1]);
                    const float ws0 = w * step_v[0], ws1 = w * step_v[1];
                    Q4_UNROLL
                    for (int i = 0; i < 4; ++i) v_code_acc[j][i] = q4x_fma(ws0, cv[i], v_code_acc[j][i]);
                    Q4_UNROLL
                    for (int i = 4; i < 8; ++i) v_code_acc[j][i] = q4x_fma(ws1, cv[i], v_code_acc[j][i]);
                }
            }
        }
        flush_tile();
    } else {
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
