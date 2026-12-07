// Project Maya - qwen4moe
//
// q4g_hc.cu - the CUDA / HIP / emulation entry points and launchers of the hyper-connection kernels
// (gpu/q4k_hc.h, docs/qwen4moe/GPU_DESIGN.md 4.6). The SYCL twin is sycl/q4s_hc.cpp.
//
//   void q4g_hc_up_mix(q4g_stream_t s, const q4a_hc_mix & a);      the stream mixer; grid (ceil(n_embd/16), T), or, on
//                                                                  the AMD body (gpu/q4k_hc_amd.h: a gate row read
//                                                                  once for 16 tokens), grid (ceil(n_embd/16), ceil(T/16))
//   q4g_hc_combine: the residual scatter, including the four-stream vectorized CUDA prompt path
//   void q4g_hc_check();                                           at context creation (rule R4): every instance the
//                                                                  launchers use runs NT threads on this device
//
// The launchers check their arguments, queue the kernel on the stream and check the launch (Q4G_CHECK on the last
// error); a type without a decoder or a bad shape throws q4::error before anything is queued.

#include "q4k_hc.h"
#include "q4k_hc_amd.h"  // the AMD body of the stream mixer (a HIP build only; nothing else sees it)

#include <cstdlib>
#include <cstring>
#include <string>

// the work-group size of every hyper-connection launch (rule R4: the launchers launch exactly NT threads). 256 gives
// the mixer sixteen 16-lane groups, one output element each (design 4.6 step 3).
constexpr int q4g_hc_mix_nt     = 256;
constexpr int q4g_hc_combine_nt = 256;

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_up_mix_entry(const q4a_hc_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix<NT, TYPE>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_combine_entry(const q4a_hc_combine a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_combine<NT>(q4_item(), lds, a);
}

#if defined(Q4_HCA)
template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_up_mix_b_entry(const q4a_hc_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_b<NT, TYPE>(q4_item(), lds, a);
}
#endif

void q4g_hc_up_mix(q4g_stream_t s, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
#if defined(Q4_HCA)
    // The AMD body (gpu/q4k_hc_amd.h): a gate row read once for 16 tokens, bit for bit the canonical result. It needs
    // the 16-segments-of-16 rank and a chunk of at least 16 tokens; a shorter chunk keeps the canonical body, where the
    // row is read once a token anyway and there is nothing to share. MAYA_Q4_GPU_HC16=0: the canonical body everywhere.
    static const bool b16 = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_HC16");
        return e == nullptr || (std::strcmp(e, "0") != 0 && std::strcmp(e, "old") != 0);
    }();
    if (b16 && a.w_up.n_in == Q4_HCA_K && a.ldl % 4 == 0 && a.T >= Q4_HCA_T) {
        void (*kb)(const q4a_hc_mix) = nullptr;
        switch (a.w_up.type) {
#define Q4_CASE_B(T)                                          \
    case q4::T_##T:                                           \
        kb = &q4k_hc_up_mix_b_entry<q4g_hc_mix_nt, q4::T_##T>; \
        break;
            Q4_WTYPES(Q4_CASE_B)
#undef Q4_CASE_B
            default:
                break;
        }
        if (kb != nullptr) {
            const unsigned gx = (unsigned) ((a.n_embd + 15) / 16);
            const unsigned gy = (unsigned) ((a.T + Q4_HCA_T - 1) / Q4_HCA_T);
            Q4_LAUNCH(kb, dim3(gx, gy, 1u), dim3((unsigned) q4g_hc_mix_nt), 0, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
    }
#endif
    void (*k)(const q4a_hc_mix) = nullptr;
    switch (a.w_up.type) {
#define Q4_CASE(T)                                                \
    case q4::T_##T:                                               \
        k = &q4k_hc_up_mix_entry<q4g_hc_mix_nt, q4::T_##T>;       \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_hc_up_mix: no decoder for type " + std::to_string(a.w_up.type));
    }
    const unsigned gx = (unsigned) ((a.n_embd + 15) / 16);
    Q4_LAUNCH(k, dim3(gx, (unsigned) a.T, 1u), dim3((unsigned) q4g_hc_mix_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_combine4_entry(const q4a_hc_combine a) {
    q4k_hc_combine4<NT>(q4_item(), a);
}
#endif

void q4g_hc_combine(q4g_stream_t s, const q4a_hc_combine & a, bool prompt_fast) {
    q4a_check_hc_combine(a);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (prompt_fast && a.hc == 4 && a.T >= 128 && a.T <= 65535 && ((a.n_embd | a.ldr | a.ldb) & 3) == 0 &&
        (((uintptr_t) a.blk | (uintptr_t) a.res) & 15) == 0) {
        const unsigned tiles = (unsigned) ((a.n_embd / 4 + q4g_hc_combine_nt - 1) / q4g_hc_combine_nt);
        auto * k = &q4k_hc_combine4_entry<q4g_hc_combine_nt>;
        Q4_LAUNCH(k, dim3(tiles, (unsigned) a.T), dim3(q4g_hc_combine_nt), 0, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
    (void) prompt_fast;
    const int64_t  n  = (int64_t) a.T * a.hc * a.n_embd;
    const unsigned gx = (unsigned) ((n + q4g_hc_combine_nt - 1) / q4g_hc_combine_nt);
    auto *         k  = &q4k_hc_combine_entry<q4g_hc_combine_nt>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4g_hc_combine_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_hc_check() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_hc_combine4_entry<q4g_hc_combine_nt>, q4g_hc_combine_nt, "q4k_hc_combine4<256>");
#endif
#define Q4_CASE(T)                                                                                             \
    q4g_check_kernel(&q4k_hc_up_mix_entry<q4g_hc_mix_nt, q4::T_##T>, q4g_hc_mix_nt,                            \
                     "q4k_hc_up_mix<256, " #T ">");
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
#if defined(Q4_HCA)
#    define Q4_CASE_B(T)                                                                                       \
        q4g_check_kernel(&q4k_hc_up_mix_b_entry<q4g_hc_mix_nt, q4::T_##T>, q4g_hc_mix_nt,                    \
                         "q4k_hc_up_mix_b<256, " #T ">");
    Q4_WTYPES(Q4_CASE_B)
#    undef Q4_CASE_B
#endif
    q4g_check_kernel(&q4k_hc_combine_entry<q4g_hc_combine_nt>, q4g_hc_combine_nt, "q4k_hc_combine<256>");
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_repack_up_entry(const q4a_hc_repack a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_repack_up<NT>(q4_item(), lds, a);
}

template <int NT, int UNROLL, int RB, bool FOLD_APPLY>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_gr_dots_entry(const q4a_hc_fused a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_gr_dots<NT, UNROLL, RB, FOLD_APPLY>(q4_item(), lds, a);
}

template <int NT, int UNROLL, int RB, bool FOLD_APPLY>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_gr_fin_entry(const q4a_hc_fused a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_gr_finalize<NT, UNROLL, RB, FOLD_APPLY>(q4_item(), lds, a);
}

template <int NT, bool FOLD_APPLY>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_prefill_norm_entry(const q4a_hc_fused a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_prefill_norm<NT, FOLD_APPLY>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_prefill_down_tc_entry(const q4a_hc_fused a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_prefill_down_tc<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_prefill_up_tc_entry(const q4a_hc_fused a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_prefill_up_tc<NT>(q4_item(), lds, a);
}

template <int NT, bool FOLD_APPLY>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_norm_i8_entry(const q4a_hc_fused a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_norm_i8<NT, FOLD_APPLY>(q4_item(), lds, a);
}

template <int NT, int RB>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_gr_dots_i8_entry(const q4a_hc_fused a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_gr_dots_i8<NT, RB>(q4_item(), lds, a);
}

template <int NT, int RB>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_gr_fin_i8_entry(const q4a_hc_fused a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_gr_fin_i8<NT, RB>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_prefill_down_i8_entry(const q4a_hc_fused a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_prefill_down_i8<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_prefill_up_i8_entry(const q4a_hc_fused a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_prefill_up_i8<NT>(q4_item(), lds, a);
}

namespace {

bool q4g_hc_tc_supported() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (std::getenv("MAYA_Q4_NO_TC_PREFILL") != nullptr) {
        return false;
    }
    int dev = 0, maj = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success)) {
        return false;
    }
    if (Q4G(DeviceGetAttribute)(&maj, Q4G(DevAttrComputeCapabilityMajor), dev) != Q4G(Success)) {
        return false;
    }
    return maj >= 7;
#else
    return false;
#endif
}

bool q4g_hc_imma_supported() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (std::getenv("MAYA_Q4_NO_TC_PREFILL") != nullptr) {
        return false;
    }
    int dev = 0, maj = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success)) {
        return false;
    }
    if (Q4G(DeviceGetAttribute)(&maj, Q4G(DevAttrComputeCapabilityMajor), dev) != Q4G(Success)) {
        return false;
    }
    return maj >= 8;
#else
    return false;
#endif
}

}  // namespace

void q4g_hc_repack_up(q4g_stream_t s, const q4a_hc_repack & a) {
    if (a.hc <= 0 || a.n_embd <= 0 || (a.n_embd & 3) != 0 || a.n_rank <= 0 || a.src == nullptr || a.dst == nullptr) {
        throw q4::error("q4g_hc_repack_up: bad shape or null pointer");
    }
    const int64_t  total = (int64_t) a.hc * (int64_t) a.n_embd * (int64_t) a.n_rank;
    const unsigned gx    = (unsigned) ((total + q4k_hc_repack_nt - 1) / q4k_hc_repack_nt);
    auto *         k     = &q4k_hc_repack_up_entry<q4k_hc_repack_nt>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_hc_repack_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_hc_fused(q4g_stream_t s, const q4a_hc_fused & a) {
    if (a.T <= 0) {
        return;
    }
    if (a.n_embd <= 0 || (a.n_embd & 7) != 0 || a.n_rank <= 0 || (a.n_rank & 1) != 0 || a.res == nullptr ||
        a.norm_w == nullptr || a.down == nullptr || a.up_t == nullptr || a.dots == nullptr || a.mixed == nullptr) {
        throw q4::error("q4g_hc_fused: bad shape or null buffer");
    }
    const int M = a.n_rank + (a.has_inj ? 4 : 0);
    if (a.is_i8 != 0) {
        if ((a.n_embd & 63) != 0 || (a.n_rank & 63) != 0 || a.down_rows < a.n_rank) {
            throw q4::error("q4g_hc_fused(i8): bad shape");
        }
        if (a.T >= 16 && a.n_rank <= 4 * a.n_embd && q4g_hc_imma_supported()) {
            if (a.fold_apply) {
                auto * kn = &q4k_hc_norm_i8_entry<q4k_hc_tc_nt, true>;
                Q4_LAUNCH(kn, dim3(4u, (unsigned) a.T, 1u), dim3((unsigned) q4k_hc_tc_nt), 16u * sizeof(float), s, a);
            } else {
                auto * kn = &q4k_hc_norm_i8_entry<q4k_hc_tc_nt, false>;
                Q4_LAUNCH(kn, dim3(4u, (unsigned) a.T, 1u), dim3((unsigned) q4k_hc_tc_nt), 16u * sizeof(float), s, a);
            }
            Q4G_CHECK(Q4G(GetLastError)());
            auto * kd = &q4k_hc_prefill_down_i8_entry<q4k_hc_tc_nt>;
            Q4_LAUNCH(kd, dim3((unsigned) ((a.n_rank + 127) / 128), (unsigned) ((a.T + 63) / 64), 1u),
                      dim3((unsigned) q4k_hc_tc_nt), q4k_hc_i8_down_lds(), s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            auto * ku = &q4k_hc_prefill_up_i8_entry<q4k_hc_tc_nt>;
            Q4_LAUNCH(ku, dim3((unsigned) (a.n_embd / 64), (unsigned) ((a.T + 63) / 64), 1u),
                      dim3((unsigned) q4k_hc_tc_nt), q4k_hc_i8_up_lds(), s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
            const int32_t tn = a.T - t0 < 8 ? a.T - t0 : 8;
            q4a_hc_fused  c  = a;
            c.T              = tn;
            c.res            = a.res + (size_t) t0 * 4u * (size_t) a.n_embd;
            if (a.fold_apply) {
                c.y_prev   = a.y_prev + (size_t) t0 * (size_t) a.n_embd;
                c.inj_prev = a.inj_prev + (size_t) t0 * 4u;
            }
            if (a.inject != nullptr) {
                c.inject = a.inject + (size_t) t0 * 4u;
            }
            c.mixed = a.mixed + (size_t) t0 * (size_t) a.n_embd;

            if (a.fold_apply) {
                auto * kn = &q4k_hc_norm_i8_entry<q4k_hc_tc_nt, true>;
                Q4_LAUNCH(kn, dim3(4u, (unsigned) tn, 1u), dim3((unsigned) q4k_hc_tc_nt), 16u * sizeof(float), s, c);
            } else {
                auto * kn = &q4k_hc_norm_i8_entry<q4k_hc_tc_nt, false>;
                Q4_LAUNCH(kn, dim3(4u, (unsigned) tn, 1u), dim3((unsigned) q4k_hc_tc_nt), 16u * sizeof(float), s, c);
            }
            Q4G_CHECK(Q4G(GetLastError)());

            const int      rb    = tn <= 1 ? 1 : tn <= 2 ? 2 : tn <= 3 ? 3 : tn <= 4 ? 4 : 8;
            const unsigned gx_d  = (unsigned) ((M + q4k_hc_gr_dots_i8_jtile - 1) / q4k_hc_gr_dots_i8_jtile);
            const unsigned gx_f  = (unsigned) (a.n_embd / 8);
            const size_t   lds_d = q4k_hc_gr_dots_i8_lds(rb);
            const size_t   lds_f = q4k_hc_gr_fin_i8_lds(rb, a.n_rank);
            auto launch_pair     = [&](auto * kd, auto * kf) {
                Q4_LAUNCH(kd, dim3(gx_d, 1u, 1u), dim3((unsigned) q4k_hc_gr_dots_i8_nt), lds_d, s, c);
                Q4G_CHECK(Q4G(GetLastError)());
                Q4_LAUNCH(kf, dim3(gx_f, 1u, 1u), dim3((unsigned) q4k_hc_gr_fin_i8_nt), lds_f, s, c);
                Q4G_CHECK(Q4G(GetLastError)());
            };
            switch (rb) {
                case 1:
                    launch_pair(&q4k_hc_gr_dots_i8_entry<q4k_hc_gr_dots_i8_nt, 1>,
                                &q4k_hc_gr_fin_i8_entry<q4k_hc_gr_fin_i8_nt, 1>);
                    break;
                case 2:
                    launch_pair(&q4k_hc_gr_dots_i8_entry<q4k_hc_gr_dots_i8_nt, 2>,
                                &q4k_hc_gr_fin_i8_entry<q4k_hc_gr_fin_i8_nt, 2>);
                    break;
                case 3:
                    launch_pair(&q4k_hc_gr_dots_i8_entry<q4k_hc_gr_dots_i8_nt, 3>,
                                &q4k_hc_gr_fin_i8_entry<q4k_hc_gr_fin_i8_nt, 3>);
                    break;
                case 4:
                    launch_pair(&q4k_hc_gr_dots_i8_entry<q4k_hc_gr_dots_i8_nt, 4>,
                                &q4k_hc_gr_fin_i8_entry<q4k_hc_gr_fin_i8_nt, 4>);
                    break;
                default:
                    launch_pair(&q4k_hc_gr_dots_i8_entry<q4k_hc_gr_dots_i8_nt, 8>,
                                &q4k_hc_gr_fin_i8_entry<q4k_hc_gr_fin_i8_nt, 8>);
                    break;
            }
        }
        return;
    }
    if (a.T >= 16 && (a.n_embd & 63) == 0 && (a.n_rank & 15) == 0 && a.n_rank <= 4 * a.n_embd &&
        q4g_hc_tc_supported()) {
        if (a.fold_apply) {
            auto * kn = &q4k_hc_prefill_norm_entry<q4k_hc_tc_nt, true>;
            Q4_LAUNCH(kn, dim3(4u, (unsigned) a.T, 1u), dim3((unsigned) q4k_hc_tc_nt), 16u * sizeof(float), s, a);
        } else {
            auto * kn = &q4k_hc_prefill_norm_entry<q4k_hc_tc_nt, false>;
            Q4_LAUNCH(kn, dim3(4u, (unsigned) a.T, 1u), dim3((unsigned) q4k_hc_tc_nt), 16u * sizeof(float), s, a);
        }
        Q4G_CHECK(Q4G(GetLastError)());
        auto * kd = &q4k_hc_prefill_down_tc_entry<q4k_hc_tc_nt>;
        Q4_LAUNCH(kd, dim3((unsigned) ((M + 31) / 32), (unsigned) ((a.T + 63) / 64), 1u),
                  dim3((unsigned) q4k_hc_tc_nt), q4k_hc_tc_down_lds(), s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        auto * ku = &q4k_hc_prefill_up_tc_entry<q4k_hc_tc_nt>;
        Q4_LAUNCH(ku, dim3((unsigned) (a.n_embd / 64), (unsigned) ((a.T + 63) / 64), 1u),
                  dim3((unsigned) q4k_hc_tc_nt), q4k_hc_tc_up_lds(), s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
        const int32_t tn = a.T - t0 < 8 ? a.T - t0 : 8;
        q4a_hc_fused  c  = a;
        c.T              = tn;
        c.res            = a.res + (size_t) t0 * 4u * (size_t) a.n_embd;
        if (a.fold_apply) {
            c.y_prev   = a.y_prev + (size_t) t0 * (size_t) a.n_embd;
            c.inj_prev = a.inj_prev + (size_t) t0 * 4u;
        }
        if (a.inject != nullptr) {
            c.inject = a.inject + (size_t) t0 * 4u;
        }
        c.mixed = a.mixed + (size_t) t0 * (size_t) a.n_embd;

        const int      rb    = tn <= 1 ? 1 : tn <= 2 ? 2 : tn <= 3 ? 3 : tn <= 4 ? 4 : 8;
        const unsigned gx_d  = (unsigned) (((M + q4k_hc_gr_jtile - 1) / q4k_hc_gr_jtile) * 4 + 4);
        const unsigned gx_f  = (unsigned) (a.n_embd / (4 * q4k_hc_gr_ctile));
        const size_t   lds_d = q4k_hc_gr_dots_lds(rb);
        const size_t   lds_f = q4k_hc_gr_fin_lds(rb, a.n_rank);
        auto launch_pair     = [&](auto * kd, auto * kf) {
            Q4_LAUNCH(kd, dim3(gx_d, 1u, 1u), dim3((unsigned) q4k_hc_gr_dots_nt), lds_d, s, c);
            Q4G_CHECK(Q4G(GetLastError)());
            Q4_LAUNCH(kf, dim3(gx_f, 1u, 1u), dim3((unsigned) q4k_hc_gr_fin_nt), lds_f, s, c);
            Q4G_CHECK(Q4G(GetLastError)());
        };
        if (a.fold_apply) {
            switch (rb) {
                case 1:
                    launch_pair(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 2, 1, true>,
                                &q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 1, true>);
                    break;
                case 2:
                    launch_pair(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 2, 2, true>,
                                &q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 2, true>);
                    break;
                case 3:
                    launch_pair(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 2, 3, true>,
                                &q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 3, true>);
                    break;
                case 4:
                    launch_pair(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 2, 4, true>,
                                &q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 4, true>);
                    break;
                default:
                    launch_pair(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 1, 8, true>,
                                &q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 8, true>);
                    break;
            }
        } else {
            switch (rb) {
                case 1:
                    launch_pair(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 2, 1, false>,
                                &q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 1, false>);
                    break;
                case 2:
                    launch_pair(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 2, 2, false>,
                                &q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 2, false>);
                    break;
                case 3:
                    launch_pair(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 2, 3, false>,
                                &q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 3, false>);
                    break;
                case 4:
                    launch_pair(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 2, 4, false>,
                                &q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 4, false>);
                    break;
                default:
                    launch_pair(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 1, 8, false>,
                                &q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 8, false>);
                    break;
            }
        }
    }
}

void q4g_hc_fused_check() {
    q4g_check_kernel(&q4k_hc_repack_up_entry<q4k_hc_repack_nt>, q4k_hc_repack_nt, "q4k_hc_repack_up<256>");
    q4g_check_kernel(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 2, 1, false>, q4k_hc_gr_dots_nt, "q4k_hc_gr_dots<1,0>");
    q4g_check_kernel(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 2, 2, false>, q4k_hc_gr_dots_nt, "q4k_hc_gr_dots<2,0>");
    q4g_check_kernel(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 2, 3, false>, q4k_hc_gr_dots_nt, "q4k_hc_gr_dots<3,0>");
    q4g_check_kernel(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 2, 4, false>, q4k_hc_gr_dots_nt, "q4k_hc_gr_dots<4,0>");
    q4g_check_kernel(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 1, 8, false>, q4k_hc_gr_dots_nt, "q4k_hc_gr_dots<8,0>");
    q4g_check_kernel(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 2, 1, true>, q4k_hc_gr_dots_nt, "q4k_hc_gr_dots<1,1>");
    q4g_check_kernel(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 2, 2, true>, q4k_hc_gr_dots_nt, "q4k_hc_gr_dots<2,1>");
    q4g_check_kernel(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 2, 3, true>, q4k_hc_gr_dots_nt, "q4k_hc_gr_dots<3,1>");
    q4g_check_kernel(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 2, 4, true>, q4k_hc_gr_dots_nt, "q4k_hc_gr_dots<4,1>");
    q4g_check_kernel(&q4k_hc_gr_dots_entry<q4k_hc_gr_dots_nt, 1, 8, true>, q4k_hc_gr_dots_nt, "q4k_hc_gr_dots<8,1>");
    q4g_check_kernel(&q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 1, false>, q4k_hc_gr_fin_nt, "q4k_hc_gr_fin<1,0>");
    q4g_check_kernel(&q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 2, false>, q4k_hc_gr_fin_nt, "q4k_hc_gr_fin<2,0>");
    q4g_check_kernel(&q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 3, false>, q4k_hc_gr_fin_nt, "q4k_hc_gr_fin<3,0>");
    q4g_check_kernel(&q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 4, false>, q4k_hc_gr_fin_nt, "q4k_hc_gr_fin<4,0>");
    q4g_check_kernel(&q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 8, false>, q4k_hc_gr_fin_nt, "q4k_hc_gr_fin<8,0>");
    q4g_check_kernel(&q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 1, true>, q4k_hc_gr_fin_nt, "q4k_hc_gr_fin<1,1>");
    q4g_check_kernel(&q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 2, true>, q4k_hc_gr_fin_nt, "q4k_hc_gr_fin<2,1>");
    q4g_check_kernel(&q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 3, true>, q4k_hc_gr_fin_nt, "q4k_hc_gr_fin<3,1>");
    q4g_check_kernel(&q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 4, true>, q4k_hc_gr_fin_nt, "q4k_hc_gr_fin<4,1>");
    q4g_check_kernel(&q4k_hc_gr_fin_entry<q4k_hc_gr_fin_nt, 1, 8, true>, q4k_hc_gr_fin_nt, "q4k_hc_gr_fin<8,1>");
    q4g_check_kernel(&q4k_hc_prefill_norm_entry<q4k_hc_tc_nt, false>, q4k_hc_tc_nt, "q4k_hc_prefill_norm<0>");
    q4g_check_kernel(&q4k_hc_prefill_norm_entry<q4k_hc_tc_nt, true>, q4k_hc_tc_nt, "q4k_hc_prefill_norm<1>");
    q4g_check_kernel(&q4k_hc_prefill_down_tc_entry<q4k_hc_tc_nt>, q4k_hc_tc_nt, "q4k_hc_prefill_down_tc");
    q4g_check_kernel(&q4k_hc_prefill_up_tc_entry<q4k_hc_tc_nt>, q4k_hc_tc_nt, "q4k_hc_prefill_up_tc");
    q4g_prefer_smem(&q4k_hc_prefill_up_tc_entry<q4k_hc_tc_nt>);
    q4g_check_kernel(&q4k_hc_norm_i8_entry<q4k_hc_tc_nt, false>, q4k_hc_tc_nt, "q4k_hc_norm_i8<0>");
    q4g_check_kernel(&q4k_hc_norm_i8_entry<q4k_hc_tc_nt, true>, q4k_hc_tc_nt, "q4k_hc_norm_i8<1>");
    q4g_check_kernel(&q4k_hc_gr_dots_i8_entry<q4k_hc_gr_dots_i8_nt, 1>, q4k_hc_gr_dots_i8_nt, "q4k_hc_gr_dots_i8<1>");
    q4g_check_kernel(&q4k_hc_gr_dots_i8_entry<q4k_hc_gr_dots_i8_nt, 2>, q4k_hc_gr_dots_i8_nt, "q4k_hc_gr_dots_i8<2>");
    q4g_check_kernel(&q4k_hc_gr_dots_i8_entry<q4k_hc_gr_dots_i8_nt, 3>, q4k_hc_gr_dots_i8_nt, "q4k_hc_gr_dots_i8<3>");
    q4g_check_kernel(&q4k_hc_gr_dots_i8_entry<q4k_hc_gr_dots_i8_nt, 4>, q4k_hc_gr_dots_i8_nt, "q4k_hc_gr_dots_i8<4>");
    q4g_check_kernel(&q4k_hc_gr_dots_i8_entry<q4k_hc_gr_dots_i8_nt, 8>, q4k_hc_gr_dots_i8_nt, "q4k_hc_gr_dots_i8<8>");
    q4g_check_kernel(&q4k_hc_gr_fin_i8_entry<q4k_hc_gr_fin_i8_nt, 1>, q4k_hc_gr_fin_i8_nt, "q4k_hc_gr_fin_i8<1>");
    q4g_check_kernel(&q4k_hc_gr_fin_i8_entry<q4k_hc_gr_fin_i8_nt, 2>, q4k_hc_gr_fin_i8_nt, "q4k_hc_gr_fin_i8<2>");
    q4g_check_kernel(&q4k_hc_gr_fin_i8_entry<q4k_hc_gr_fin_i8_nt, 3>, q4k_hc_gr_fin_i8_nt, "q4k_hc_gr_fin_i8<3>");
    q4g_check_kernel(&q4k_hc_gr_fin_i8_entry<q4k_hc_gr_fin_i8_nt, 4>, q4k_hc_gr_fin_i8_nt, "q4k_hc_gr_fin_i8<4>");
    q4g_check_kernel(&q4k_hc_gr_fin_i8_entry<q4k_hc_gr_fin_i8_nt, 8>, q4k_hc_gr_fin_i8_nt, "q4k_hc_gr_fin_i8<8>");
    q4g_check_kernel(&q4k_hc_prefill_down_i8_entry<q4k_hc_tc_nt>, q4k_hc_tc_nt, "q4k_hc_prefill_down_i8");
    q4g_check_kernel(&q4k_hc_prefill_up_i8_entry<q4k_hc_tc_nt>, q4k_hc_tc_nt, "q4k_hc_prefill_up_i8");
    q4g_prefer_smem(&q4k_hc_prefill_down_i8_entry<q4k_hc_tc_nt>);
    q4g_prefer_smem(&q4k_hc_prefill_up_i8_entry<q4k_hc_tc_nt>);
}
