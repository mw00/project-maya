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
        Q4_UNROLL
        for (int p = 0; p < 3; ++p) {
            if (a.len[p] > 0u) {
                q4kf_tp_copy_bytes<false>(dst_base + a.off[p], a.src[p], a.len[p], index, stride);
            }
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
            Q4_UNROLL
            for (int p = 0; p < 3; ++p) {
                if (a.len[p] > 0u) {
                    q4kf_tp_copy_bytes<true>(a.dst[p], inbox + a.off[p], a.len[p], index, stride);
                }
            }
        } else if (a.mode == q4_tp_recv_add_f32) {
            q4kf_tp_add_f32(a.dst[0], inbox, a.len[0], index, stride);
        } else {
            q4kf_tp_recv_rows_sys(a.dst[0], a.out_pitch, a.run_bytes, a.run_stride, a.n_runs, inbox, a.len[0], index,
                                  stride);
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

#else

template <int NT>
Q4_DEV void q4k_tp_send(const q4_item & it, unsigned char * lds, const q4a_tp_send & a) {
    (void) it; (void) lds; (void) a;
}

template <int NT>
Q4_DEV void q4k_tp_recv(const q4_item & it, unsigned char * lds, const q4a_tp_recv & a) {
    (void) it; (void) lds; (void) a;
}

#endif
