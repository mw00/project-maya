// Project Maya - Maya-Core
//
// q4g_elem.cu - the CUDA / HIP / emulation entry points and launcher of the elementwise kernels (gpu/q4k_elem.h,
// docs/maya-core/GPU_DESIGN.md 4.7 q4k_swiglu and the other q4_elem_* ops). The SYCL twin is sycl/q4s_elem.cpp.
//
//   void q4g_elem(q4g_stream_t s, const q4a_elem & a);   q4_dev_ops::elem: the instance of a.op
//   void q4g_steer(q4g_stream_t s, const q4a_steer & a); q4_dev_ops::steer: the refusal-direction projection
//   void q4g_elem_check();                               at context creation (rule R4): every instance runs NT threads
//
// The launcher queues the kernel on the stream and checks the launch (Q4G_CHECK on the last error); a bad argument
// throws q4::error before anything is queued. Nothing is launched for zero rows or zero values (or a scale of 0).

#include "q4k_elem.h"

#define Q4G_ELEM_OPS(X) X(copy) X(scale) X(add) X(mul) X(silu) X(sigmoid) X(swiglu) X(mul_sigmoid)

template <int NT, int OP> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_elem_entry(const q4a_elem a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_elem<NT, OP>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_steer_entry(const q4a_steer a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_steer<NT>(q4_item(), lds, a);
}

void q4g_steer(q4g_stream_t s, const q4a_steer & a) {
    q4a_check_steer(a);
    if (a.rows == 0 || a.n == 0 || a.scale == 0.0f) {
        return;
    }
    void (*k)(const q4a_steer) = &q4k_steer_entry<q4k_steer_nt>;
    Q4_LAUNCH(k, dim3(q4a_steer_groups(a), 1u, 1u), dim3((unsigned) q4k_steer_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_elem(q4g_stream_t s, const q4a_elem & a) {
    q4a_check_elem(a);
    if (a.rows == 0 || a.n == 0) {
        return;
    }
    void (*k)(const q4a_elem) = nullptr;
    switch (a.op) {
#define Q4_CASE(O)                                          \
    case q4_elem_##O:                                       \
        k = &q4k_elem_entry<q4k_elem_nt, q4_elem_##O>;     \
        break;
        Q4G_ELEM_OPS(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_elem: unknown op " + std::to_string(a.op));
    }
    Q4_LAUNCH(k, dim3(q4a_elem_groups_x(a), q4a_elem_groups_y(a), 1u), dim3((unsigned) q4k_elem_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_elem_check() {
#define Q4_CASE(O) q4g_check_kernel(&q4k_elem_entry<q4k_elem_nt, q4_elem_##O>, q4k_elem_nt, "q4k_elem<256, " #O ">");
    Q4G_ELEM_OPS(Q4_CASE)
#undef Q4_CASE
    q4g_check_kernel(&q4k_steer_entry<q4k_steer_nt>, q4k_steer_nt, "q4k_steer<64>");
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
#include "../q4_dev_hcfast.h"

namespace {
constexpr int q4k_winc_nt = 256;

__global__ void Q4_LAUNCH_BOUNDS(q4k_winc_nt) q4k_win_copy_slot_hip_entry(const q4a_win_commit a) {
    const int32_t * const toks  = reinterpret_cast<const int32_t *>(a.rec + a.off_tok);
    int32_t               k_dev = a.T - 1;
    for (int32_t j = 0; j + 1 < a.T; ++j) {
        const int32_t pred = a.argmax_in[j];
        if (pred < 0 || pred != toks[j + 1]) {
            k_dev = j;
            break;
        }
    }
    const int32_t keep = k_dev + 1;
    const q4_item it   = q4_item();
    const int     tid  = it.tid();
    const int     bid  = it.bx();
    if (bid == 0) {
        if (tid < a.T) {
            a.out_buf[tid] = a.argmax_in[tid];
        } else if (tid == a.T) {
            a.out_buf[a.T] = keep;
        }
    }
    if (k_dev >= a.T - 1) {
        return;
    }
    const uint8_t * const src = a.win_base + (uint64_t) k_dev * a.slot_bytes;
    uint8_t * const       dst = a.slot_dst;
    const uint64_t        gid = (uint64_t) bid * (uint64_t) q4k_winc_nt + (uint64_t) tid;
    const uint64_t        str = (uint64_t) it.nbx() * (uint64_t) q4k_winc_nt;
    if ((((uintptr_t) src | (uintptr_t) dst) & 15u) == 0u) {
        const uint64_t      n16 = a.slot_bytes >> 4;
        const uint4 * const s16 = reinterpret_cast<const uint4 *>(src);
        uint4 * const       d16 = reinterpret_cast<uint4 *>(dst);
        for (uint64_t i = gid; i < n16; i += str) {
            d16[i] = s16[i];
        }
        const uint64_t tail0 = n16 << 4;
        if (bid == 0 && tail0 + (uint64_t) tid < a.slot_bytes) {
            dst[tail0 + (uint64_t) tid] = src[tail0 + (uint64_t) tid];
        }
    } else {
        for (uint64_t i = gid; i < a.slot_bytes; i += str) {
            dst[i] = src[i];
        }
    }
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_winc_nt) q4k_win_fix_qsa_hip_entry(const q4a_win_commit a) {
    const int32_t keep = a.out_buf[a.T];
    if (keep >= a.T) {
        return;
    }
    const int32_t len0 = reinterpret_cast<const int32_t *>(a.rec)[1];  // q4_step::n0
    const int64_t len  = (int64_t) len0 + (int64_t) keep;
    const int64_t r    = a.kpool > 0 ? (len % (int64_t) a.kpool) : 0;
    if (r <= 0) {
        return;
    }
    const q4_item it = q4_item();
    const int     q  = it.bx();
    if (q >= a.n_qsa) {
        return;
    }
    const uint64_t        rb    = (uint64_t) a.kraw_row_bytes;
    const uint64_t        bytes = (uint64_t) r * rb;
    const uint8_t * const src   = a.kraw_base[q] + (uint64_t) (len - r) * rb;
    uint8_t * const       dst   = a.slot_dst + a.pool_off[q];
    const int             tid   = it.tid();
    if ((((uintptr_t) src | (uintptr_t) dst) & 3u) == 0u) {
        const uint64_t         n4 = bytes >> 2;
        const uint32_t * const s4 = reinterpret_cast<const uint32_t *>(src);
        uint32_t * const       d4 = reinterpret_cast<uint32_t *>(dst);
        for (uint64_t i = (uint64_t) tid; i < n4; i += (uint64_t) q4k_winc_nt) {
            d4[i] = s4[i];
        }
        const uint64_t tail0 = n4 << 2;
        if (tail0 + (uint64_t) tid < bytes) {
            dst[tail0 + (uint64_t) tid] = src[tail0 + (uint64_t) tid];
        }
    } else {
        for (uint64_t i = (uint64_t) tid; i < bytes; i += (uint64_t) q4k_winc_nt) {
            dst[i] = src[i];
        }
    }
}
}  // namespace

void q4g_window_commit_hip(q4g_stream_t s, const q4a_win_commit & a) {
    if (a.T < 2 || a.T > 16 || a.rec == nullptr || a.argmax_in == nullptr || a.out_buf == nullptr ||
        a.slot_dst == nullptr || a.win_base == nullptr || a.slot_bytes == 0) {
        return;
    }
    void (*kc)(const q4a_win_commit) = &q4k_win_copy_slot_hip_entry;
    Q4_LAUNCH(kc, dim3(192u, 1u, 1u), dim3((unsigned) q4k_winc_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
    if (a.n_qsa > 0 && a.kpool > 0) {
        void (*kq)(const q4a_win_commit) = &q4k_win_fix_qsa_hip_entry;
        Q4_LAUNCH(kq, dim3((unsigned) a.n_qsa, 1u, 1u), dim3((unsigned) q4k_winc_nt), 0, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
}
#endif
