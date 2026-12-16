// Project Maya - qwen4moe
//
// gpu/q4g_pf_tc.cu - CUDA/HIP entry points and launchers for grouped MoE Tensor Core GEMM (gpu/q4k_pf_tc.h).

#include "q4k_pf_tc.h"
#include "q4k_pfil.h"

#include <string>

namespace {

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_x_entry(const q4a_tc_x a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_x_to_f16<NT, false>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_x_512_entry(const q4a_tc_x a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pftc_x_512<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_x_2048_entry(const q4a_tc_x a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pftc_x_2048<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_x_8192_entry(const q4a_tc_x a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pftc_x_8192<NT>(q4_item(), lds, a);
}

#if !defined(Q4_GPU_CUDA) || defined(Q4_GPU_EMU)
template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_wmma_entry(const q4a_pf_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pf_tc_wmma<NT, TYPE>(q4_item(), lds, a);
}
#endif

template <int NT, int BM, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_ampere_entry(const q4a_pf_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    q4k_pf_tc_ampere<NT, BM, TYPE>(q4_item(), lds, a);
#else
    (void) lds;
    (void) a;
#endif
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <int NT, int BM, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_volta_entry(const q4a_pf_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    q4k_pf_tc_volta<NT, BM, TYPE>(q4_item(), lds, a);
#else
    (void) lds;
    (void) a;
#endif
}

bool q4g_pf_tc_ampere_ready() {
    static q4g_cuda_cap_cache c;
    return c.query(&q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_IQ4_XS>, 80);
}
#endif

}  // namespace

bool q4g_pf_tc_supported() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    static q4g_cuda_cap_cache c_volta;
    return q4g_pf_tc_ampere_ready() ||
           c_volta.query(&q4k_pftc_volta_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_IQ1_S>, 70);
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success)) {
        return false;
    }
    static int8_t cache[64] = {};
    if (dev >= 0 && dev < 64 && cache[dev] != 0) {
        return cache[dev] == 2;
    }
    q4g_device_prop_t p{};
    const bool        ok = Q4G(GetDeviceProperties)(&p, dev) == Q4G(Success) && q4k_wmma_amd_arch(p.gcnArchName);
    if (dev >= 0 && dev < 64) {
        cache[dev] = ok ? 2 : 1;
    }
    return ok;
#else
    return false;
#endif
}

void q4g_pf_tc(q4g_stream_t s, const q4a_mm & a, const q4g_tc_bufs & b, bool reuse_x, int32_t x_div, bool fuse_swiglu,
               int32_t x_rows) {
    q4a_check_pf_gemm(a, "gemm_pf_tc");
    if (a.w.n_out <= 0) {
        return;
    }
    const int32_t ldk  = q4k_tc_ldk(a.w.n_in);
    const int32_t n_xr = (x_rows > 0) ? x_rows : ((x_div > 1) ? ((a.T + x_div - 1) / x_div) : a.T);
    // Stage 1: pre-convert X[n_xr, n_in] -> X_f16[n_xr, ldk] + inv_cs[n_xr] ONCE (skipped when reuse_x is true)
    if (!reuse_x) {
        q4a_tc_x xa{};
        xa.x      = a.x;
        xa.ldx    = a.ldx;
        xa.n_in   = a.w.n_in;
        xa.ldk    = ldk;
        xa.T      = n_xr;
        xa.x16    = b.x16;
        xa.x16_lo = nullptr;
        xa.inv_cs = b.inv_cs;
        auto *   kx  = &q4k_pftc_x_entry<Q4_TC_NT>;
        unsigned gx  = (unsigned) n_xr;
        size_t   lds = 16 * sizeof(float);
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
        if ((a.w.n_in & 7) == 0 && (ldk & 7) == 0) {
            if (a.w.n_in <= 512) {
                kx  = &q4k_pftc_x_512_entry<Q4_TC_NT>;
                gx  = (unsigned) ((n_xr + 7) / 8);
                lds = 0;
            } else if (a.w.n_in <= 2048) {
                kx = &q4k_pftc_x_2048_entry<Q4_TC_NT>;
                gx = (unsigned) ((n_xr + 1) / 2);
            } else if (a.w.n_in <= 8192) {
                kx = &q4k_pftc_x_8192_entry<Q4_TC_NT>;
                gx = (unsigned) n_xr;
            }
        }
#endif
        Q4_LAUNCH(kx, dim3(gx, 1u, 1u), dim3((unsigned) Q4_TC_NT), lds, s, xa);
        Q4G_CHECK(Q4G(GetLastError)());
    }
    // Stage 2: grouped MoE Tensor Core GEMM
    q4a_pf_tc pa{};
    pa.mm          = a;
    pa.x16         = b.x16;
    pa.inv_cs      = b.inv_cs;
    pa.ldk         = ldk;
    pa.is_f8       = (a.w.type == q4::T_F8_E4M3) ? 1 : 0;
    pa.x_div       = x_div > 1 ? x_div : 1;
    pa.fuse_swiglu = fuse_swiglu ? 1 : 0;

    void (*k)(const q4a_pf_tc) = nullptr;
    int    nt  = Q4_PFTC_NT;
    int    bm  = Q4_PFTC_BM;
#if defined(Q4_GPU_HIP)
    size_t lds = q4k_pf_tc_amd_lds();
#else
    size_t lds = q4k_pf_tc_lds();
#endif

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    const bool use_ampere = q4g_pf_tc_ampere_ready();
    if (use_ampere) {
        if (a.w.n_out <= 512) {
            nt = 128;
            bm = 64;
            switch (a.w.type) {
#    define Q4_CASE(T)                                                         \
        case q4::T_##T:                                                        \
            k   = &q4k_pftc_ampere_entry<128, 64, q4::T_##T>;                  \
            lds = q4k_pf_tc_ampere_lds<64, q4::T_##T>();                       \
            break;
                Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
                default:
                    throw q4::error("q4g_pf_tc: no decoder for type " + std::to_string(a.w.type));
            }
        } else {
            nt = Q4_PFTC_NT;
            bm = Q4_PFTC_A_BM;
            switch (a.w.type) {
#    define Q4_CASE(T)                                                         \
        case q4::T_##T:                                                        \
            k   = &q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_##T>; \
            lds = q4k_pf_tc_ampere_lds<Q4_PFTC_A_BM, q4::T_##T>();             \
            break;
                Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
                default:
                    throw q4::error("q4g_pf_tc: no decoder for type " + std::to_string(a.w.type));
            }
        }
    } else {
        if (a.w.n_out <= 512) {
            nt = 128;
            bm = 64;
            switch (a.w.type) {
#    define Q4_CASE(T)                                                         \
        case q4::T_##T:                                                        \
            k   = &q4k_pftc_volta_entry<128, 64, q4::T_##T>;                   \
            lds = q4k_pf_tc_volta_lds<128, 64, q4::T_##T>();                   \
            break;
                Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
                default:
                    throw q4::error("q4g_pf_tc: no decoder for type " + std::to_string(a.w.type));
            }
        } else {
            nt = Q4_PFTC_NT;
            bm = Q4_PFTC_A_BM;
            switch (a.w.type) {
#    define Q4_CASE(T)                                                         \
        case q4::T_##T:                                                        \
            k   = &q4k_pftc_volta_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_##T>;  \
            lds = q4k_pf_tc_volta_lds<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_##T>();  \
            break;
                Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
                default:
                    throw q4::error("q4g_pf_tc: no decoder for type " + std::to_string(a.w.type));
            }
        }
    }
#else
    {
        switch (a.w.type) {
#define Q4_CASE(T)                                            \
    case q4::T_##T:                                           \
        k = &q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_##T>;      \
        break;
            Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
            default:
                throw q4::error("q4g_pf_tc: no decoder for type " + std::to_string(a.w.type));
        }
    }
#endif
    const dim3 grid((unsigned) ((a.w.n_out + bm - 1) / bm), (unsigned) a.n_tiles, 1u);
    Q4_LAUNCH(k, grid, dim3((unsigned) nt), lds, s, pa);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_pf_tc_check() {
    q4g_check_kernel(&q4k_pftc_x_entry<Q4_TC_NT>, Q4_TC_NT, "q4k_pftc_x_to_f16<256>");
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_pftc_x_512_entry<Q4_TC_NT>, Q4_TC_NT, "q4k_pftc_x_512<256>");
    q4g_check_kernel(&q4k_pftc_x_2048_entry<Q4_TC_NT>, Q4_TC_NT, "q4k_pftc_x_2048<256>");
    q4g_check_kernel(&q4k_pftc_x_8192_entry<Q4_TC_NT>, Q4_TC_NT, "q4k_pftc_x_8192<256>");
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    define Q4_CHECK_SET(T)                                                                                            \
        (void) Q4G(FuncSetAttribute)((const void *) &q4k_pftc_volta_entry<128, 64, q4::T_##T>,                         \
                                     Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);                            \
        (void) Q4G(FuncSetAttribute)((const void *) &q4k_pftc_volta_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_##T>,        \
                                     Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);                            \
        (void) Q4G(FuncSetAttribute)((const void *) &q4k_pftc_ampere_entry<128, 64, q4::T_##T>,                        \
                                     Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);                            \
        (void) Q4G(FuncSetAttribute)((const void *) &q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_##T>,       \
                                     Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    Q4_WTYPES(Q4_CHECK_SET)
#    undef Q4_CHECK_SET
    if (q4g_pf_tc_ampere_ready()) {
        q4g_check_kernel(&q4k_pftc_ampere_entry<128, 64, q4::T_IQ4_XS>, 128, "q4k_pf_tc_ampere<128, 64, IQ4_XS>");
        q4g_check_kernel(&q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_IQ4_XS>, Q4_PFTC_NT,
                         "q4k_pf_tc_ampere<256, 128, IQ4_XS>");
        q4g_check_kernel(&q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_Q4_K>, Q4_PFTC_NT,
                         "q4k_pf_tc_ampere<256, 128, Q4_K>");
        q4g_check_kernel(&q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_IQ3_S>, Q4_PFTC_NT,
                         "q4k_pf_tc_ampere<256, 128, IQ3_S>");
    } else if (q4g_pf_tc_supported()) {
        q4g_check_kernel(&q4k_pftc_volta_entry<128, 64, q4::T_IQ1_S>, 128, "q4k_pf_tc_volta<128, 64, IQ1_S>");
        q4g_check_kernel(&q4k_pftc_volta_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_IQ2_XXS>, Q4_PFTC_NT,
                         "q4k_pf_tc_volta<256, 128, IQ2_XXS>");
        q4g_check_kernel(&q4k_pftc_volta_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_Q4_K>, Q4_PFTC_NT,
                         "q4k_pf_tc_volta<256, 128, Q4_K>");
    }
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (q4g_pf_tc_supported()) {
        q4g_check_kernel(&q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_IQ1_S>, Q4_PFTC_NT, "q4k_pf_tc_wmma<256, IQ1_S>");
        q4g_check_kernel(&q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_IQ2_XXS>, Q4_PFTC_NT, "q4k_pf_tc_wmma<256, IQ2_XXS>");
        q4g_check_kernel(&q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_Q4_K>, Q4_PFTC_NT, "q4k_pf_tc_wmma<256, Q4_K>");
    }
#endif
}
