// Project Maya - qwen4moe
//
// gpu/q4k_tp_mailbox.h - Zero-copy 2-GPU mapped pinned host mailbox kernels (4-slot ring per direction,
// per-block release/acquire ready flags + last-block consumption ACK, device-side monotonic sequence counters so
// captured CUDA graphs replay cleanly across arbitrary steps). Uses only q4_gpu.h primitives (no raw CUDA/HIP calls,
// no __global__).
#pragma once

#include "q4_gpu.h"
#include "q4a_fast.h"

constexpr size_t q4kf_tp_mb_lds = 16u;  // 4 uint32s: {poison, seq, bad, pad}

#if defined(Q4_CUDA_MMA_SM80)

template <bool SysSrc>
Q4_DEV void q4kf_tp_copy_bytes(uint8_t * dst, const uint8_t * src, uint64_t n, uint64_t index, uint64_t stride) {
    const uint64_t al = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | n;
    if ((al & 15u) == 0u) {
        const uint64_t packs = n >> 4;
        for (uint64_t i = index; i < packs; i += stride) {
            const q4_u4 v = SysSrc ? q4_ld_relaxed_sys_u4(src + (i << 4)) : q4_ld_u4(src + (i << 4));
            q4_st_u4(dst + (i << 4), v);
        }
    } else if ((al & 3u) == 0u) {
        const uint64_t words = n >> 2;
        const uint32_t * sp  = reinterpret_cast<const uint32_t *>(src);
        uint32_t *       dp  = reinterpret_cast<uint32_t *>(dst);
        for (uint64_t i = index; i < words; i += stride) {
            dp[i] = SysSrc ? q4_ld_relaxed_sys_u32(sp + i) : sp[i];
        }
    } else {
        for (uint64_t i = index; i < n; i += stride) {
            dst[i] = static_cast<uint8_t>(SysSrc ? q4_ld_relaxed_sys_u8(src + i) : src[i]);
        }
    }
}

Q4_DEV void q4kf_tp_add_f32(uint8_t * dst_b, const uint8_t * peer_b, uint64_t n, uint64_t index, uint64_t stride) {
    const uint64_t al = reinterpret_cast<uint64_t>(dst_b) | reinterpret_cast<uint64_t>(peer_b) | n;
    if ((al & 15u) == 0u) {
        const uint64_t packs = n >> 4;
        for (uint64_t i = index; i < packs; i += stride) {
            const q4_f4 m = q4_ld_f4(reinterpret_cast<const float *>(dst_b + (i << 4)));
            const q4_u4 p = q4_ld_relaxed_sys_u4(peer_b + (i << 4));
            const q4_f4 r{ m.x + q4_as_f32(p.x), m.y + q4_as_f32(p.y), m.z + q4_as_f32(p.z),
                           m.w + q4_as_f32(p.w) };
            q4_st_f4(reinterpret_cast<float *>(dst_b + (i << 4)), r);
        }
    } else {
        const uint64_t   words = n >> 2;
        float *          dp    = reinterpret_cast<float *>(dst_b);
        const uint32_t * pp    = reinterpret_cast<const uint32_t *>(peer_b);
        for (uint64_t i = index; i < words; i += stride) {
            dp[i] = dp[i] + q4_as_f32(q4_ld_relaxed_sys_u32(pp + i));
        }
    }
}

Q4_DEV void q4kf_tp_recv_rows_sys(uint8_t * dst, uint64_t out_pitch, uint64_t run_bytes, uint64_t run_stride,
                                  uint32_t n_runs, const uint8_t * src, uint64_t n, uint64_t index, uint64_t stride) {
    const uint64_t row_in = run_bytes * (uint64_t) n_runs;
    const uint64_t al     = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | out_pitch |
                        run_bytes | run_stride | n;
    if ((al & 15u) == 0u) {
        const uint64_t per_run = run_bytes >> 4;
        const uint64_t per_row = row_in >> 4;
        const uint64_t packs   = n >> 4;
        for (uint64_t i = index; i < packs; i += stride) {
            const uint64_t tok  = i / per_row;
            const uint64_t rem  = i - tok * per_row;
            const uint64_t run  = n_runs == 1u ? 0u : (rem / per_run);
            const uint64_t col  = (rem - run * per_run) << 4;
            const q4_u4    v    = q4_ld_relaxed_sys_u4(src + (i << 4));
            q4_st_u4(dst + tok * out_pitch + run * run_stride + col, v);
        }
    } else if ((al & 3u) == 0u) {
        const uint64_t   per_run = run_bytes >> 2;
        const uint64_t   per_row = row_in >> 2;
        const uint64_t   words   = n >> 2;
        const uint32_t * sp      = reinterpret_cast<const uint32_t *>(src);
        for (uint64_t i = index; i < words; i += stride) {
            const uint64_t tok = i / per_row;
            const uint64_t rem = i - tok * per_row;
            const uint64_t run = n_runs == 1u ? 0u : (rem / per_run);
            const uint64_t col = (rem - run * per_run) << 2;
            *reinterpret_cast<uint32_t *>(dst + tok * out_pitch + run * run_stride + col) =
                q4_ld_relaxed_sys_u32(sp + i);
        }
    } else {
        for (uint64_t i = index; i < n; i += stride) {
            const uint64_t tok = i / row_in;
            const uint64_t rem = i - tok * row_in;
            const uint64_t run = n_runs == 1u ? 0u : (rem / run_bytes);
            const uint64_t col = rem - run * run_bytes;
            dst[tok * out_pitch + run * run_stride + col] = static_cast<uint8_t>(q4_ld_relaxed_sys_u8(src + i));
        }
    }
}

Q4_DEV void q4kf_tp_send_bf16(uint8_t * dst_bf16, const uint8_t * src_f32, uint64_t f32_bytes, uint64_t index,
                              uint64_t stride) {
    const uint64_t packs = f32_bytes >> 5;  // 8 floats (32 B) -> 8 bf16 (16 B)
    const float *  sp    = reinterpret_cast<const float *>(src_f32);
    for (uint64_t i = index; i < packs; i += stride) {
        const q4_f4 f0 = q4_ld_f4(sp + (i << 3));
        const q4_f4 f1 = q4_ld_f4(sp + (i << 3) + 4u);
        q4_u4       pk;
        pk.x = q4_pack_bf16x2_fast(f0.x, f0.y);
        pk.y = q4_pack_bf16x2_fast(f0.z, f0.w);
        pk.z = q4_pack_bf16x2_fast(f1.x, f1.y);
        pk.w = q4_pack_bf16x2_fast(f1.z, f1.w);
        q4_st_u4(dst_bf16 + (i << 4), pk);
    }
}

Q4_DEV void q4kf_tp_recv_bf16_copy(uint8_t * dst_f32, const uint8_t * src_bf16, uint64_t f32_bytes, uint64_t index,
                                   uint64_t stride) {
    const uint64_t packs = f32_bytes >> 5;
    float *        dp    = reinterpret_cast<float *>(dst_f32);
    for (uint64_t i = index; i < packs; i += stride) {
        const q4_u4 p = q4_ld_relaxed_sys_u4(src_bf16 + (i << 4));
        q4_st_f4(dp + (i << 3),
                 q4_f4{ q4_bf16_lo(p.x), q4_bf16_hi(p.x), q4_bf16_lo(p.y), q4_bf16_hi(p.y) });
        q4_st_f4(dp + (i << 3) + 4u,
                 q4_f4{ q4_bf16_lo(p.z), q4_bf16_hi(p.z), q4_bf16_lo(p.w), q4_bf16_hi(p.w) });
    }
}

template <bool SYM_ROUND>
Q4_DEV void q4kf_tp_recv_bf16_add(uint8_t * dst_f32, const uint8_t * src_bf16, uint64_t f32_bytes, uint64_t index,
                                  uint64_t stride) {
    const uint64_t packs = f32_bytes >> 5;
    float *        dp    = reinterpret_cast<float *>(dst_f32);
    for (uint64_t i = index; i < packs; i += stride) {
        const q4_f4 m0 = q4_ld_f4(dp + (i << 3));
        const q4_f4 m1 = q4_ld_f4(dp + (i << 3) + 4u);
        const q4_u4 p  = q4_ld_relaxed_sys_u4(src_bf16 + (i << 4));
        if constexpr (SYM_ROUND) {
            const uint32_t l0 = q4_pack_bf16x2_fast(m0.x, m0.y);
            const uint32_t l1 = q4_pack_bf16x2_fast(m0.z, m0.w);
            const uint32_t l2 = q4_pack_bf16x2_fast(m1.x, m1.y);
            const uint32_t l3 = q4_pack_bf16x2_fast(m1.z, m1.w);
            q4_st_f4(dp + (i << 3), q4_f4{ q4_bf16_lo(l0) + q4_bf16_lo(p.x), q4_bf16_hi(l0) + q4_bf16_hi(p.x),
                                           q4_bf16_lo(l1) + q4_bf16_lo(p.y), q4_bf16_hi(l1) + q4_bf16_hi(p.y) });
            q4_st_f4(dp + (i << 3) + 4u, q4_f4{ q4_bf16_lo(l2) + q4_bf16_lo(p.z), q4_bf16_hi(l2) + q4_bf16_hi(p.z),
                                                q4_bf16_lo(l3) + q4_bf16_lo(p.w), q4_bf16_hi(l3) + q4_bf16_hi(p.w) });
        } else {
            q4_st_f4(dp + (i << 3), q4_f4{ m0.x + q4_bf16_lo(p.x), m0.y + q4_bf16_hi(p.x), m0.z + q4_bf16_lo(p.y),
                                           m0.w + q4_bf16_hi(p.y) });
            q4_st_f4(dp + (i << 3) + 4u, q4_f4{ m1.x + q4_bf16_lo(p.z), m1.y + q4_bf16_hi(p.z), m1.z + q4_bf16_lo(p.w),
                                                m1.w + q4_bf16_hi(p.w) });
        }
    }
}

Q4_DEV void q4kf_tp_recv_bf16_rows(uint8_t * dst_f32, uint64_t out_pitch, uint64_t run_bytes, uint64_t run_stride,
                                   uint32_t n_runs, const uint8_t * src_bf16, uint64_t f32_bytes, uint64_t index,
                                   uint64_t stride) {
    const uint64_t row_in  = run_bytes * (uint64_t) n_runs;
    const uint64_t per_run = run_bytes >> 5;
    const uint64_t per_row = row_in >> 5;
    const uint64_t packs   = f32_bytes >> 5;
    for (uint64_t i = index; i < packs; i += stride) {
        const uint64_t tok = i / per_row;
        const uint64_t rem = i - tok * per_row;
        const uint64_t run = n_runs == 1u ? 0u : (rem / per_run);
        const uint64_t col = (rem - run * per_run) << 5;
        const q4_u4    p   = q4_ld_relaxed_sys_u4(src_bf16 + (i << 4));
        float *        dp  = reinterpret_cast<float *>(dst_f32 + tok * out_pitch + run * run_stride + col);
        q4_st_f4(dp, q4_f4{ q4_bf16_lo(p.x), q4_bf16_hi(p.x), q4_bf16_lo(p.y), q4_bf16_hi(p.y) });
        q4_st_f4(dp + 4u, q4_f4{ q4_bf16_lo(p.z), q4_bf16_hi(p.z), q4_bf16_lo(p.w), q4_bf16_hi(p.w) });
    }
}

Q4_DEV bool q4kf_tp_wait_eq(const uint32_t * flag, uint32_t seq, const uint32_t * ctrl, uint64_t timeout_ns) {
    const uint64_t t0    = q4_globaltimer_ns();
    uint32_t       polls = 0u;
    while (true) {
        if (q4_ld_acquire_sys_u32(flag) == seq) {
            return true;
        }
        if ((++polls & 63u) == 0u) {
            const uint64_t now     = q4_globaltimer_ns();
            const bool     aborted = ctrl != nullptr && q4_ld_relaxed_sys_u32(ctrl) != 0u;
            const bool     late    = now > t0 && (now - t0) > timeout_ns;
            if (aborted || late) {
                return q4_ld_acquire_sys_u32(flag) == seq;
            }
        }
    }
}

Q4_DEV bool q4kf_tp_wait_ack(const uint32_t * ack_flag, uint32_t need_seq, const uint32_t * ctrl, uint64_t timeout_ns) {
    const uint64_t t0    = q4_globaltimer_ns();
    uint32_t       polls = 0u;
    while (true) {
        const uint32_t v = q4_ld_acquire_sys_u32(ack_flag);
        if ((int32_t) (v - need_seq) >= 0) {
            return true;
        }
        if ((++polls & 63u) == 0u) {
            const uint64_t now     = q4_globaltimer_ns();
            const bool     aborted = ctrl != nullptr && q4_ld_relaxed_sys_u32(ctrl) != 0u;
            const bool     late    = now > t0 && (now - t0) > timeout_ns;
            if (aborted || late) {
                return (int32_t) (q4_ld_acquire_sys_u32(ack_flag) - need_seq) >= 0;
            }
        }
    }
}

template <int NT>
Q4_DEV void q4k_tp_send(const q4_item & it, unsigned char * lds, const q4a_tp_send & a) {
    uint32_t *     sh     = reinterpret_cast<uint32_t *>(lds);
    const uint32_t tid    = (uint32_t) it.tid();
    const uint32_t bx     = (uint32_t) it.bx();
    const uint32_t gdim   = (uint32_t) it.nbx();
    const uint64_t index  = (uint64_t) bx * (uint64_t) NT + (uint64_t) tid;
    const uint64_t stride = (uint64_t) gdim * (uint64_t) NT;

    if (tid == 0u) {
        sh[0] = q4_ld_relaxed_gpu_u32(a.state + 2);
        sh[1] = q4_ld_relaxed_gpu_u32(a.state) + 1u;
        sh[2] = 0u;
    }
    q4_sync(it);
    if (sh[0] != 0u) {
        return;
    }
    const uint32_t seq  = sh[1];
    const uint64_t slot = (uint64_t) (seq & (q4_tp_mb_slots - 1u));

    // Backpressure: ensure receiver has consumed the slot from 4 messages ago
    if (seq > q4_tp_mb_slots) {
        if (tid == 0u) {
            if (!q4kf_tp_wait_ack(a.ack_flag, seq - q4_tp_mb_slots, a.ctrl, a.timeout_ns)) {
                sh[2] = 1u;
                (void) q4_atom_cas_gpu_u32(a.state + 2, 0u, 1u);
            }
        }
        q4_sync(it);
    }

    if (sh[2] == 0u) {
        uint8_t * dst_base = a.slots + slot * a.slot_bytes;
        if (a.len[0] > 0u) {
            if (a.bf16_0 != 0u) {
                q4kf_tp_send_bf16(dst_base + a.off[0], a.src[0], a.len[0], index, stride);
            } else {
                q4kf_tp_copy_bytes<false>(dst_base + a.off[0], a.src[0], a.len[0], index, stride);
            }
        }
        if (a.len[1] > 0u) {
            q4kf_tp_copy_bytes<false>(dst_base + a.off[1], a.src[1], a.len[1], index, stride);
        }
        if (a.len[2] > 0u) {
            q4kf_tp_copy_bytes<false>(dst_base + a.off[2], a.src[2], a.len[2], index, stride);
        }
        q4_sync(it);
        if (tid == 0u) {
            const uint64_t flag_at = (slot * (uint64_t) q4_tp_mb_max_blocks + (uint64_t) bx) *
                                     (uint64_t) q4_tp_mb_flag_stride;
            q4_st_release_sys_u32(a.data_flags + flag_at, seq);
        }
    }

    q4_sync(it);
    if (tid == 0u) {
        const bool last = gdim == 1u || q4_arrive_acq_rel_u32(a.state + 1, 1u) == gdim - 1u;
        const bool ok   = gdim == 1u ? (sh[2] == 0u) : (q4_ld_relaxed_gpu_u32(a.state + 2) == 0u);
        if (last && gdim > 1u) {
            q4_st_release_gpu_u32(a.state + 1, 0u);
        }
        if (last && ok) {
            q4_st_release_gpu_u32(a.state, seq);
        }
    }
}

template <int NT>
Q4_DEV void q4k_tp_recv(const q4_item & it, unsigned char * lds, const q4a_tp_recv & a) {
    uint32_t *     sh     = reinterpret_cast<uint32_t *>(lds);
    const uint32_t tid    = (uint32_t) it.tid();
    const uint32_t bx     = (uint32_t) it.bx();
    const uint32_t gdim   = (uint32_t) it.nbx();
    const uint64_t index  = (uint64_t) bx * (uint64_t) NT + (uint64_t) tid;
    const uint64_t stride = (uint64_t) gdim * (uint64_t) NT;

    if (tid == 0u) {
        sh[0] = q4_ld_relaxed_gpu_u32(a.state + 2);
        sh[1] = q4_ld_relaxed_gpu_u32(a.state) + 1u;
        sh[2] = 0u;
    }
    q4_sync(it);
    if (sh[0] != 0u) {
        return;
    }
    const uint32_t seq     = sh[1];
    const uint64_t slot    = (uint64_t) (seq & (q4_tp_mb_slots - 1u));
    const uint64_t flag_at = (slot * (uint64_t) q4_tp_mb_max_blocks + (uint64_t) bx) *
                             (uint64_t) q4_tp_mb_flag_stride;

    if (tid == 0u) {
        if (!q4kf_tp_wait_eq(a.data_flags + flag_at, seq, a.ctrl, a.timeout_ns)) {
            sh[2] = 1u;
            (void) q4_atom_cas_gpu_u32(a.state + 2, 0u, 1u);
        }
    }
    q4_sync(it);

    if (sh[2] == 0u) {
        const uint8_t * inbox = a.slots + slot * a.slot_bytes;
        if (a.mode == q4_tp_recv_copy) {
            if (a.len[0] > 0u) {
                if (a.bf16_0 != 0u) {
                    q4kf_tp_recv_bf16_copy(a.dst[0], inbox + a.off[0], a.len[0], index, stride);
                } else {
                    q4kf_tp_copy_bytes<true>(a.dst[0], inbox + a.off[0], a.len[0], index, stride);
                }
            }
            if (a.len[1] > 0u) {
                q4kf_tp_copy_bytes<true>(a.dst[1], inbox + a.off[1], a.len[1], index, stride);
            }
            if (a.len[2] > 0u) {
                q4kf_tp_copy_bytes<true>(a.dst[2], inbox + a.off[2], a.len[2], index, stride);
            }
        } else if (a.mode == q4_tp_recv_add_f32) {
            if (a.bf16_0 == 2u) {
                q4kf_tp_recv_bf16_add<true>(a.dst[0], inbox, a.len[0], index, stride);
            } else if (a.bf16_0 != 0u) {
                q4kf_tp_recv_bf16_add<false>(a.dst[0], inbox, a.len[0], index, stride);
            } else {
                q4kf_tp_add_f32(a.dst[0], inbox, a.len[0], index, stride);
            }
        } else {
            if (a.bf16_0 != 0u) {
                q4kf_tp_recv_bf16_rows(a.dst[0], a.out_pitch, a.run_bytes, a.run_stride, a.n_runs, inbox, a.len[0],
                                       index, stride);
            } else {
                q4kf_tp_recv_rows_sys(a.dst[0], a.out_pitch, a.run_bytes, a.run_stride, a.n_runs, inbox, a.len[0],
                                      index, stride);
            }
        }
    }

    q4_sync(it);
    if (tid == 0u) {
        q4_fence_acq_rel_sys();
        const bool last = gdim == 1u || q4_arrive_acq_rel_u32(a.state + 1, 1u) == gdim - 1u;
        const bool ok   = gdim == 1u ? (sh[2] == 0u) : (q4_ld_relaxed_gpu_u32(a.state + 2) == 0u);
        if (last && gdim > 1u) {
            q4_st_release_gpu_u32(a.state + 1, 0u);
        }
        if (last && ok) {
            q4_st_release_gpu_u32(a.state, seq);
            q4_st_release_sys_u32(a.ack_flag, seq);
        }
    }
}

Q4_DEV void q4kf_tp_store_bf16_row(uint8_t * dst_f32, uint64_t out_pitch, uint64_t run_bytes, uint64_t run_stride,
                                   uint32_t n_runs, uint64_t i, q4_u4 p) {
    const uint64_t per_run = run_bytes >> 5;
    const uint64_t per_row = per_run * (uint64_t) n_runs;
    const uint64_t tok     = i / per_row;
    const uint64_t rem     = i - tok * per_row;
    const uint64_t run     = n_runs == 1u ? 0u : (rem / per_run);
    const uint64_t col     = (rem - run * per_run) << 5;
    float *        dp      = reinterpret_cast<float *>(dst_f32 + tok * out_pitch + run * run_stride + col);
    q4_st_f4(dp, q4_f4{ q4_bf16_lo(p.x), q4_bf16_hi(p.x), q4_bf16_lo(p.y), q4_bf16_hi(p.y) });
    q4_st_f4(dp + 4u, q4_f4{ q4_bf16_lo(p.z), q4_bf16_hi(p.z), q4_bf16_lo(p.w), q4_bf16_hi(p.w) });
}

Q4_DEV void q4kf_tp_store_bf16_sym_add(float * dp, const float * sp, uint64_t i, q4_u4 p) {
    const q4_f4    m0 = q4_ld_f4(sp + (i << 3));
    const q4_f4    m1 = q4_ld_f4(sp + (i << 3) + 4u);
    const uint32_t l0 = q4_pack_bf16x2_fast(m0.x, m0.y);
    const uint32_t l1 = q4_pack_bf16x2_fast(m0.z, m0.w);
    const uint32_t l2 = q4_pack_bf16x2_fast(m1.x, m1.y);
    const uint32_t l3 = q4_pack_bf16x2_fast(m1.z, m1.w);
    q4_st_f4(dp + (i << 3), q4_f4{ q4_bf16_lo(l0) + q4_bf16_lo(p.x), q4_bf16_hi(l0) + q4_bf16_hi(p.x),
                                   q4_bf16_lo(l1) + q4_bf16_lo(p.y), q4_bf16_hi(l1) + q4_bf16_hi(p.y) });
    q4_st_f4(dp + (i << 3) + 4u, q4_f4{ q4_bf16_lo(l2) + q4_bf16_lo(p.z), q4_bf16_hi(l2) + q4_bf16_hi(p.z),
                                        q4_bf16_lo(l3) + q4_bf16_lo(p.w), q4_bf16_hi(l3) + q4_bf16_hi(p.w) });
}

// Multi-block wave-pipelined full-duplex BF16 exchange:
//   bx <  n_tx (TX): streams n_waves contiguous slices from src -> slots_out (and optional local_dst),
//                    publishing per-(wave, block) ready flags so RX starts after wave 0.
//   bx >= n_tx (RX): polls matching peer per-(wave, block) flags and streams 2x-unrolled PCIe reads from
//                    slots_in -> dst in full-duplex overlap with peer TX across n_tx SMs.
template <int NT>
Q4_DEV void q4k_tp_xchg(const q4_item & it, unsigned char * lds, const q4a_tp_xchg & a) {
    uint32_t *     sh      = reinterpret_cast<uint32_t *>(lds);
    const uint32_t tid     = (uint32_t) it.tid();
    const uint32_t bx      = (uint32_t) it.bx();
    const uint64_t packs   = a.len >> 5;
    const uint32_t n_tx    = a.n_tx > 0u ? a.n_tx : 1u;
    const uint32_t n_waves = a.n_waves > 0u ? a.n_waves : 1u;

    if (bx < n_tx) {
        const uint32_t b = bx;
        if (tid == 0u) {
            sh[0] = q4_ld_relaxed_gpu_u32(a.state_s + 2) | q4_ld_relaxed_gpu_u32(a.state_r + 2);
            sh[1] = q4_ld_relaxed_gpu_u32(a.state_s) + 1u;
            sh[2] = 0u;
        }
        q4_sync(it);
        if (sh[0] != 0u) {
            return;
        }
        const uint32_t seq_out  = sh[1];
        const uint64_t slot_out = (uint64_t) (seq_out & (q4_tp_mb_slots - 1u));
        if (tid == 0u && seq_out > q4_tp_mb_slots) {
            if (!q4kf_tp_wait_ack(a.ack_out, seq_out - q4_tp_mb_slots, a.ctrl, a.timeout_ns)) {
                sh[2] = 1u;
                (void) q4_atom_cas_gpu_u32(a.state_s + 2, 0u, 1u);
            }
        }
        q4_sync(it);
        if (sh[2] == 0u) {
            uint8_t *     out_base = a.slots_out + slot_out * a.slot_bytes;
            const float * sp       = reinterpret_cast<const float *>(a.src);
            const bool    do_loc   = a.mode == q4_tp_recv_rows && a.local_dst != nullptr;
            for (uint32_t w = 0u; w < n_waves; ++w) {
                uint64_t i_beg = 0u;
                uint64_t i_end = packs;
                if (n_tx > 1u || n_waves > 1u) {
                    const uint64_t w_beg = (packs * (uint64_t) w) / (uint64_t) n_waves;
                    const uint64_t w_end = (packs * (uint64_t) (w + 1u)) / (uint64_t) n_waves;
                    const uint64_t w_n   = w_end - w_beg;
                    i_beg                = w_beg + (w_n * (uint64_t) b) / (uint64_t) n_tx;
                    i_end                = w_beg + (w_n * (uint64_t) (b + 1u)) / (uint64_t) n_tx;
                }
                for (uint64_t i = i_beg + (uint64_t) tid; i < i_end; i += (uint64_t) NT) {
                    const q4_f4 f0 = q4_ld_f4(sp + (i << 3));
                    const q4_f4 f1 = q4_ld_f4(sp + (i << 3) + 4u);
                    q4_u4       pk;
                    pk.x = q4_pack_bf16x2_fast(f0.x, f0.y);
                    pk.y = q4_pack_bf16x2_fast(f0.z, f0.w);
                    pk.z = q4_pack_bf16x2_fast(f1.x, f1.y);
                    pk.w = q4_pack_bf16x2_fast(f1.z, f1.w);
                    q4_st_u4(out_base + (i << 4), pk);
                    if (do_loc) {
                        q4kf_tp_store_bf16_row(a.local_dst, a.out_pitch, a.run_bytes, a.run_stride, a.n_runs, i, pk);
                    }
                }
                q4_sync(it);
                if (tid == 0u) {
                    const uint64_t fidx    = (uint64_t) w * (uint64_t) n_tx + (uint64_t) b;
                    const uint64_t flag_at = (slot_out * (uint64_t) q4_tp_mb_max_blocks + fidx) *
                                             (uint64_t) q4_tp_mb_flag_stride;
                    q4_st_release_sys_u32(a.flags_out + flag_at, seq_out);
                }
            }
        }
        q4_sync(it);
        if (tid == 0u) {
            const bool last = n_tx == 1u || q4_arrive_acq_rel_u32(a.state_s + 1, 1u) == n_tx - 1u;
            const bool ok   = n_tx == 1u ? (sh[2] == 0u) : (q4_ld_relaxed_gpu_u32(a.state_s + 2) == 0u);
            if (last && n_tx > 1u) {
                q4_st_release_gpu_u32(a.state_s + 1, 0u);
            }
            if (last && ok) {
                q4_st_release_gpu_u32(a.state_s, seq_out);
            }
        }
        return;
    }

    if (bx < 2u * n_tx) {
        const uint32_t b = bx - n_tx;
        if (tid == 0u) {
            sh[0] = q4_ld_relaxed_gpu_u32(a.state_s + 2) | q4_ld_relaxed_gpu_u32(a.state_r + 2);
            sh[1] = q4_ld_relaxed_gpu_u32(a.state_r) + 1u;
            sh[2] = 0u;
        }
        q4_sync(it);
        if (sh[0] != 0u) {
            return;
        }
        const uint32_t  seq_in  = sh[1];
        const uint64_t  slot_in = (uint64_t) (seq_in & (q4_tp_mb_slots - 1u));
        const uint8_t * in_base = a.slots_in + slot_in * a.slot_bytes;
        float *         dp      = reinterpret_cast<float *>(a.dst);
        const float *   sp      = reinterpret_cast<const float *>(a.src);

        for (uint32_t w = 0u; w < n_waves; ++w) {
            const uint64_t fidx    = (uint64_t) w * (uint64_t) n_tx + (uint64_t) b;
            const uint64_t flag_at = (slot_in * (uint64_t) q4_tp_mb_max_blocks + fidx) *
                                     (uint64_t) q4_tp_mb_flag_stride;
            if (tid == 0u) {
                if (!q4kf_tp_wait_eq(a.flags_in + flag_at, seq_in, a.ctrl, a.timeout_ns)) {
                    sh[2] = 1u;
                    (void) q4_atom_cas_gpu_u32(a.state_r + 2, 0u, 1u);
                }
            }
            q4_sync(it);
            if (sh[2] != 0u) {
                break;
            }
            uint64_t i_beg = 0u;
            uint64_t i_end = packs;
            if (n_tx > 1u || n_waves > 1u) {
                const uint64_t w_beg = (packs * (uint64_t) w) / (uint64_t) n_waves;
                const uint64_t w_end = (packs * (uint64_t) (w + 1u)) / (uint64_t) n_waves;
                const uint64_t w_n   = w_end - w_beg;
                i_beg                = w_beg + (w_n * (uint64_t) b) / (uint64_t) n_tx;
                i_end                = w_beg + (w_n * (uint64_t) (b + 1u)) / (uint64_t) n_tx;
            }
            uint64_t i = i_beg + (uint64_t) tid;
            if (a.mode == q4_tp_recv_add_f32) {
                for (; i + (uint64_t) NT < i_end; i += (uint64_t) NT * 2u) {
                    const q4_u4 p0 = q4_ld_relaxed_sys_u4(in_base + (i << 4));
                    const q4_u4 p1 = q4_ld_relaxed_sys_u4(in_base + ((i + (uint64_t) NT) << 4));
                    q4kf_tp_store_bf16_sym_add(dp, sp, i, p0);
                    q4kf_tp_store_bf16_sym_add(dp, sp, i + (uint64_t) NT, p1);
                }
                if (i < i_end) {
                    const q4_u4 p0 = q4_ld_relaxed_sys_u4(in_base + (i << 4));
                    q4kf_tp_store_bf16_sym_add(dp, sp, i, p0);
                }
            } else {
                for (; i + (uint64_t) NT < i_end; i += (uint64_t) NT * 2u) {
                    const q4_u4 p0 = q4_ld_relaxed_sys_u4(in_base + (i << 4));
                    const q4_u4 p1 = q4_ld_relaxed_sys_u4(in_base + ((i + (uint64_t) NT) << 4));
                    q4kf_tp_store_bf16_row(a.dst, a.out_pitch, a.run_bytes, a.run_stride, a.n_runs, i, p0);
                    q4kf_tp_store_bf16_row(a.dst, a.out_pitch, a.run_bytes, a.run_stride, a.n_runs, i + (uint64_t) NT, p1);
                }
                if (i < i_end) {
                    const q4_u4 p0 = q4_ld_relaxed_sys_u4(in_base + (i << 4));
                    q4kf_tp_store_bf16_row(a.dst, a.out_pitch, a.run_bytes, a.run_stride, a.n_runs, i, p0);
                }
            }
            q4_sync(it);
        }
        if (tid == 0u) {
            q4_fence_acq_rel_sys();
            const bool last = n_tx == 1u || q4_arrive_acq_rel_u32(a.state_r + 1, 1u) == n_tx - 1u;
            const bool ok   = n_tx == 1u ? (sh[2] == 0u) : (q4_ld_relaxed_gpu_u32(a.state_r + 2) == 0u);
            if (last && n_tx > 1u) {
                q4_st_release_gpu_u32(a.state_r + 1, 0u);
            }
            if (last && ok) {
                q4_st_release_gpu_u32(a.state_r, seq_in);
                q4_st_release_sys_u32(a.ack_in, seq_in);
            }
        }
    }
}

#else

template <int NT>
Q4_DEV void q4k_tp_send(const q4_item & it, unsigned char * lds, const q4a_tp_send & a) {
    (void) it; (void) lds; (void) a;
}

template <int NT>
Q4_DEV void q4k_tp_recv(const q4_item & it, unsigned char * lds, const q4a_tp_recv & a) {
    (void) it; (void) lds; (void) a;
}

template <int NT>
Q4_DEV void q4k_tp_xchg(const q4_item & it, unsigned char * lds, const q4a_tp_xchg & a) {
    (void) it; (void) lds; (void) a;
}

#endif
