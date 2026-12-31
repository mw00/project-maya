// Project Maya - Maya-Core
//
// gpu/q4g_gemvx.cu - the CUDA / HIP / emulation entry points and launcher of the exact fast GEMV (gpu/q4k_gemvx.h).
//
//   void q4g_gemv_exact(q4g_stream_t s, const q4a_mm & a, int force_g = 0, int force_nck = 0,
//                       bool tiled_decode = false)
//        T = 1 to 8, a type of Q4_XTYPES, FP32 x directly (no quantised activation rows); force_g / force_nck pin the
//        plan (tests)
//   bool q4g_gemv_exact_supported(uint32_t type)
//   void q4g_gemv_exact_check()   at context creation (rule R4): every instance runs NT threads on this device
//
// A bad launch (q4x_check) throws q4::error before anything is queued. Grid and group-local memory: the plan's
// (q4f_plan_of), one tile of 16 / G rows per work-group, NT = 256.

#include "q4k_gemvx.h"

#include <string>

template <int NT, uint32_t TYPE, int TC>
__global__ void Q4_CUDA_LB(NT, TC <= 4 ? 2 : 1) q4k_gemvx_entry(const q4a_gemvf a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemvx<NT, TYPE, TC>(q4_item(), lds, a);
}

template <int NT, int G32>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemvx_q6k_t1_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemvx_q6k_t1<NT, G32>(q4_item(), lds, a);
}

template <int NT, int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemvx_q4k_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemvx_q4k<NT, G32, TC>(q4_item(), lds, a);
}

#if defined(Q4_GPU_HIP)
template <int NT, int G8, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemvx_q4k_hip_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemvx_q4k_hip<NT, G8, TC>(q4_item(), lds, a);
}
#elif defined(Q4_GPU_CUDA)
template <int NT, int G16, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemvx_q4k_hw16_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemvx_q4k_hw16<NT, G16, TC>(q4_item(), lds, a);
}
#endif

template <int NT, int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemvx_q8_0_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemvx_q8_0<NT, G32, TC>(q4_item(), lds, a);
}

namespace {

template <uint32_t TYPE> void q4g_gemvx_t(q4g_stream_t s, const q4a_gemvf & g, int lds, int grid) {
    void (*k)(const q4a_gemvf) = nullptr;
    switch (q4_gemv_tc(g.mm.T)) {
        case 1: k = &q4k_gemvx_entry<Q4_GEMV_NT, TYPE, 1>; break;
        case 2: k = &q4k_gemvx_entry<Q4_GEMV_NT, TYPE, 2>; break;
        case 4: k = &q4k_gemvx_entry<Q4_GEMV_NT, TYPE, 4>; break;
        default: k = &q4k_gemvx_entry<Q4_GEMV_NT, TYPE, 8>; break;
    }
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) Q4_GEMV_NT), (size_t) lds, s, g);
}

#if defined(Q4_GPU_CUDA)
__device__ __forceinline__ void q4x_acc4(float4 & sum, float4 w, float4 x) {
    sum.x = q4_fma(w.x, x.x, sum.x);
    sum.y = q4_fma(w.y, x.y, sum.y);
    sum.z = q4_fma(w.z, x.z, sum.z);
    sum.w = q4_fma(w.w, x.w, sum.w);
}

// One or two half-warps per row, following the exact GEMV plan. Load adjacent weight
// rows together and permute input vectors across shared-memory banks by segment.
// A second verify column shares the packed weight tile and its decoded float4 values.
template <uint32_t Type, int K, int Groups, int TC = 1>
__global__ void Q4_LAUNCH_BOUNDS(128) q4k_gemvx_tiled_entry(const q4a_mm a) {
    constexpr int rows = 8 / Groups;
    constexpr int rb = (K / 256) * q4d<Type>::BYTES;
    __shared__ float partial[TC][8], levels[16];
    __shared__ uint4 tile[rows * rb / sizeof(uint4)];
    __shared__ float4 xs[TC][K / 4];
    const int tid = threadIdx.x, lane = tid % 16;
    const uint4 * src = reinterpret_cast<const uint4 *>(a.w.data + (uint64_t) blockIdx.x * rows * rb);
    const int t0 = blockIdx.y * TC;
    for (int i = tid; i < (int) (sizeof(tile) / sizeof(uint4)); i += 128) {
        tile[i] = src[i];
    }
    for (int i = tid; i < K / 4; i += 128) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int column = t0 + t < a.T ? t0 + t : t0;
            const float4 * x = reinterpret_cast<const float4 *>(a.x + (int64_t) column * a.ldx);
            xs[t][i ^ ((i / 8) % 8)] = x[i];
        }
    }
    if constexpr (Type == q4::T_IQ4_XS) {
        if (tid < 16) {
            levels[tid] = (float) mq::grids.curveLevels[tid];
        }
    }
    __syncthreads();
    const uint8_t * row = reinterpret_cast<const uint8_t *>(tile) + (tid / (16 * Groups)) * rb;
    float acc[TC] = {};
    Q4_UNROLL
    for (int seg = tid % (16 * Groups); seg < K / 32; seg += 16 * Groups) {
        const uint8_t * b = row + (seg / 8) * q4d<Type>::BYTES;
        const int ib = seg % 8;
        float4 dots[TC] = {};
        if constexpr (Type == q4::T_Q5_K) {
            int sc, mn;
            q4d_k4_scale_min(b + 4, ib, sc, mn);
            const float scale = q4f_h16(b) * (float) sc, offset = q4f_h16(b + 2) * (float) mn;
            const uint32_t * hi = reinterpret_cast<const uint32_t *>(b + 16);
            const uint32_t * lo = reinterpret_cast<const uint32_t *>(b + 48 + (ib / 2) * 32);
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                const uint32_t codes = ((lo[j] >> (4 * (ib % 2))) & 0x0f0f0f0fu) |
                                       (((hi[j] >> ib) & 0x01010101u) << 4);
                const float4 w = make_float4(scale * (float) (codes & 31) - offset,
                                             scale * (float) ((codes >> 8) & 31) - offset,
                                             scale * (float) ((codes >> 16) & 31) - offset,
                                             scale * (float) ((codes >> 24) & 31) - offset);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    const float4 x = xs[t][seg * 8 + (j ^ (seg % 8))];
                    q4x_acc4(dots[t], w, x);
                }
            }
        } else {
            const int high = (q4q_ld16(b + 2) >> (2 * ib)) & 3;
            const int low  = (b[4 + ib / 2] >> (4 * (ib % 2))) & 15;
            const float scale = q4f_h16(b) * (float) (16 * high + low - 32);
            const uint32_t * codes = reinterpret_cast<const uint32_t *>(b + 8 + 16 * ib);
            Q4_UNROLL
            for (int j = 0; j < 8; ++j) {
                const uint32_t code = codes[j % 4] >> (4 * (j / 4));
                const float4 w = make_float4(scale * levels[code & 15],
                                             scale * levels[(code >> 8) & 15],
                                             scale * levels[(code >> 16) & 15],
                                             scale * levels[(code >> 24) & 15]);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    const float4 x = xs[t][seg * 8 + (j ^ (seg % 8))];
                    q4x_acc4(dots[t], w, x);
                }
            }
        }
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            acc[t] = (acc[t] + (dots[t].x + dots[t].y)) + (dots[t].z + dots[t].w);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = q4_sum16(q4_item(), acc[t]);
        if constexpr (Groups == 2) {
            if (lane == 0) {
                partial[t][tid / 16] = acc[t];
            }
        }
    }
    if constexpr (Groups == 2) {
        __syncthreads();
    }
    if (tid % (16 * Groups) == 0) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if constexpr (Groups == 2) {
                acc[t] += partial[t][tid / 16 + 1];
            }
            if (t0 + t < a.T) {
                q4k_mm_store<Type>(a, blockIdx.x * rows + tid / (16 * Groups), t0 + t, acc[t]);
            }
        }
    }
}

template <int K, int Groups>
void q4g_gemvx_tiled(q4g_stream_t s, const q4a_mm & a) {
    constexpr int rows = 8 / Groups;
    void (*kernel)(const q4a_mm);
    if (a.w.type == q4::T_Q5_K) {
        kernel = a.T == 1 ? &q4k_gemvx_tiled_entry<q4::T_Q5_K, K, Groups, 1>
                          : &q4k_gemvx_tiled_entry<q4::T_Q5_K, K, Groups, 2>;
    } else {
        kernel = a.T == 1 ? &q4k_gemvx_tiled_entry<q4::T_IQ4_XS, K, Groups, 1>
                          : &q4k_gemvx_tiled_entry<q4::T_IQ4_XS, K, Groups, 2>;
    }
    Q4_LAUNCH(kernel, dim3(a.w.n_out / rows, (a.T + 1) / 2), dim3(128), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

// Two weight rows of 128 Q8_0 blocks fit in a CTA's tile. Staging them together
// turns the two-byte block headers and signed bytes into consecutive global
// loads. The four warp chains and eight final partial sums match the exact GEMV.
__global__ void Q4_LAUNCH_BOUNDS(256) q4k_gemvx_q8_4096_entry(const q4a_mm a) {
    constexpr int row_bytes = 128 * q4d<q4::T_Q8_0>::BYTES;
    __shared__ uint4 tile[2 * row_bytes / sizeof(uint4)];
    __shared__ float sums[16];
    const int tid = threadIdx.x, row = tid / 128, warp = (tid / 32) % 4, lane = tid % 32;
    const uint4 * src = reinterpret_cast<const uint4 *>(a.w.data + (uint64_t) blockIdx.x * 2 * row_bytes);
    for (int i = tid; i < (int) (sizeof(tile) / sizeof(uint4)); i += 256) {
        tile[i] = src[i];
    }
    __syncthreads();
    const uint8_t * w = reinterpret_cast<const uint8_t *>(tile) + row * row_bytes;
    const float * x = a.x + (int64_t) blockIdx.y * a.ldx;
    float acc = 0.0f;
#pragma unroll 8
    for (int i = warp; i < 128; i += 4) {
        const uint8_t * b = w + 34 * i;
        const float v = q4f_h16(b) * (int8_t) b[2 + lane];
        acc = q4_fma(v, x[32 * i + lane], acc);
    }
    const float part = q4_sum16(q4_item(), acc);
    if (tid % 16 == 0) {
        sums[tid / 16] = part;
    }
    __syncthreads();
    if (tid % 128 == 0) {
        float v = sums[row * 8];
        Q4_UNROLL
        for (int i = 1; i < 8; ++i) {
            v += sums[row * 8 + i];
        }
        q4k_mm_store<q4::T_Q8_0>(a, blockIdx.x * 2 + row, blockIdx.y, v);
    }
}

#endif

// Unit-count-adaptive warp-group planners for exact decode GEMVs (v1.2.6 cutoffs when scale_cu <= 80).
inline int q4g_gemvx_qk_g(int n_out, int nb, int scale_cu) {
    if (scale_cu > 80) {
#if defined(Q4_GPU_HIP)
        const int target = 2 * scale_cu;
#else
        const int target = 4 * scale_cu;
#endif
        return (n_out + 7) / 8 >= target ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
    }
    return n_out >= 4096 ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
}

#if defined(Q4_GPU_HIP)
inline int q4g_gemvx_q4k_hip_g8(int n_out, int nb, int scale_cu) {
    if (scale_cu > 80) {
        return (n_out + 7) / 8 >= 2 * scale_cu ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
    }
    return (n_out < 512 && nb >= 16) ? 4 : ((n_out < 1024 && nb >= 8) ? 2 : 1);
}
#endif

inline int q4g_gemvx_q8_g(int n_out, int nb, int scale_cu) {
    if (scale_cu > 80) {
#if defined(Q4_GPU_HIP)
        const int target = 2 * scale_cu;
#else
        const int target = 4 * scale_cu;
#endif
        if ((n_out + 1) / 2 < target && nb >= 8) {
            return 8;
        }
        if ((n_out + 7) / 8 < target && nb >= 4) {
            return 4;
        }
        return 1;
    }
    return (n_out <= 256 && nb >= 8) ? 8 : (n_out < 4096 && nb >= 4 ? 4 : 1);
}

}  // namespace

bool q4g_gemv_exact_supported(uint32_t type) {
    return q4x_has(type);
}

void q4g_gemv_exact(q4g_stream_t s, const q4a_mm & a, int force_g, int force_nck, bool tiled_decode, int scale_cu) {
    const q4f_plan p = q4f_plan_of(a, q4_gemv_tc(a.T), force_g, force_nck, 0, scale_cu);
    q4x_check(a, "gemvx", &p);
    if (a.w.n_out == 0) {
        return;
    }
#if defined(Q4_GPU_CUDA)
    if (tiled_decode && force_g == 0 && force_nck == 0 && a.cols == nullptr && a.w.experts == nullptr &&
        a.w.data != nullptr && (reinterpret_cast<uintptr_t>(a.w.data) & 15u) == 0) {
        // Each canonical chunk must contain whole rounds of the lanes assigned to a row.
        // Then tiling the complete row leaves every lane's chain and the final reduction intact.
        if ((a.w.type == q4::T_Q5_K || a.w.type == q4::T_IQ4_XS) && a.w.n_out % 8 == 0 &&
            (reinterpret_cast<uintptr_t>(a.x) & 15u) == 0 && a.ldx % 4 == 0) {
            if (a.w.n_in == 2048 && a.w.n_out >= 4096 && p.G == 1 && 64 % (16 * p.nck) == 0) {
                q4g_gemvx_tiled<2048, 1>(s, a);
                return;
            }
            if (a.w.n_in == 4096 && a.w.n_out == 2048 && p.G == 2 && 128 % (32 * p.nck) == 0) {
                q4g_gemvx_tiled<4096, 2>(s, a);
                return;
            }
        }
        if (a.w.type == q4::T_Q8_0 && a.w.n_in == 4096 && a.w.n_out == 2048) {
            Q4_LAUNCH(q4k_gemvx_q8_4096_entry, dim3(a.w.n_out / 2, a.T), dim3(256), 0, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
    }
#else
    (void) tiled_decode;
#endif
    // A verify column uses the same Q6_K reduction as one ordinary decode.
    if (force_g == 0 && force_nck == 0 && a.w.type == q4::T_Q6_K && a.T >= 1 && a.T <= 8 && a.w.n_in <= 8192 &&
        a.w.n_in % 256 == 0) {
        const int    nb   = a.w.n_in / 256;
        const int    g32  = q4g_gemvx_qk_g(a.w.n_out, nb, scale_cu);
        const int    rpb  = 8 / g32;
        const int    grid = (a.w.n_out + rpb - 1) / rpb;
        const size_t lds  = (size_t) (a.w.n_in + 16) * sizeof(float);
        void (*k)(const q4a_mm) = g32 == 1 ? &q4k_gemvx_q6k_t1_entry<Q4_GEMV_NT, 1>
                                : g32 == 2 ? &q4k_gemvx_q6k_t1_entry<Q4_GEMV_NT, 2>
                                           : &q4k_gemvx_q6k_t1_entry<Q4_GEMV_NT, 4>;
        Q4_LAUNCH(k, dim3((unsigned) grid, a.T), dim3((unsigned) Q4_GEMV_NT), lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    if (force_g == 0 && force_nck == 0 && a.cols == nullptr && a.w.type == q4::T_Q4_K && a.T >= 1 && a.T <= 8 && a.w.n_in % 256 == 0) {
#if defined(Q4_GPU_HIP)
        const int    tc   = q4_gemv_tc(a.T);
        const int    nb   = a.w.n_in / 256;
        const int    g8   = q4g_gemvx_q4k_hip_g8(a.w.n_out, nb, scale_cu);
        const int    rpb  = 8 / g8;
        const int    grid = (a.w.n_out + rpb - 1) / rpb;
        const size_t lds  = g8 == 1 ? 0u : (size_t) (8 * tc) * sizeof(float);
        void (*k)(const q4a_mm) = nullptr;
#define Q4_PICK_Q4K_HIP(TC)                                                         \
    k = g8 == 1 ? &q4k_gemvx_q4k_hip_entry<Q4_GEMV_NT, 1, TC>                       \
      : g8 == 2 ? &q4k_gemvx_q4k_hip_entry<Q4_GEMV_NT, 2, TC>                       \
                : &q4k_gemvx_q4k_hip_entry<Q4_GEMV_NT, 4, TC>;
        switch (tc) {
            case 1: Q4_PICK_Q4K_HIP(1); break;
            case 2: Q4_PICK_Q4K_HIP(2); break;
            case 4: Q4_PICK_Q4K_HIP(4); break;
            default: Q4_PICK_Q4K_HIP(8); break;
        }
#undef Q4_PICK_Q4K_HIP
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) Q4_GEMV_NT), lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
#elif defined(Q4_GPU_CUDA)
        const int tc = q4_gemv_tc(a.T);
        const int nb = a.w.n_in / 256;
        if (tc == 1) {
            const int    g16  = q4g_gemvx_qk_g(a.w.n_out, nb, scale_cu);
            const int    nt   = g16 == 1 ? 64 : 128;
            const int    rpb  = (nt / 16) / g16;
            const int    grid = (a.w.n_out + rpb - 1) / rpb;
            const size_t lds  = g16 == 1 ? 0u : 16u * sizeof(float);
            void (*k)(const q4a_mm) = g16 == 1 ? &q4k_gemvx_q4k_hw16_entry<64, 1, 1>
                                    : g16 == 2 ? &q4k_gemvx_q4k_hw16_entry<128, 2, 1>
                                               : &q4k_gemvx_q4k_hw16_entry<128, 4, 1>;
            Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), lds, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        const int    g32  = q4g_gemvx_qk_g(a.w.n_out, nb, scale_cu);
        const int    rpb  = 8 / g32;
        const int    grid = (a.w.n_out + rpb - 1) / rpb;
        const size_t lds  = (g32 == 1 ? (size_t) (256 * tc) : (size_t) (16 * tc)) * sizeof(float);
        void (*k)(const q4a_mm) = nullptr;
#define Q4_PICK_Q4K_CU(TC)                                                          \
    k = g32 == 1 ? &q4k_gemvx_q4k_entry<Q4_GEMV_NT, 1, TC>                          \
      : g32 == 2 ? &q4k_gemvx_q4k_entry<Q4_GEMV_NT, 2, TC>                          \
                 : &q4k_gemvx_q4k_entry<Q4_GEMV_NT, 4, TC>;
        switch (tc) {
            case 2: Q4_PICK_Q4K_CU(2); break;
            case 4: Q4_PICK_Q4K_CU(4); break;
            default: Q4_PICK_Q4K_CU(8); break;
        }
#undef Q4_PICK_Q4K_CU
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) Q4_GEMV_NT), lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
#else
        const int    tc   = q4_gemv_tc(a.T);
        const int    nb   = a.w.n_in / 256;
        const int    g32  = q4g_gemvx_qk_g(a.w.n_out, nb, scale_cu);
        const int    rpb  = 8 / g32;
        const int    grid = (a.w.n_out + rpb - 1) / rpb;
        const size_t lds  = (g32 == 1 ? (size_t) (256 * tc) : (size_t) (16 * tc)) * sizeof(float);
        void (*k)(const q4a_mm) = nullptr;
#define Q4_PICK_Q4K(TC)                                                             k = g32 == 1 ? &q4k_gemvx_q4k_entry<Q4_GEMV_NT, 1, TC>                           : g32 == 2 ? &q4k_gemvx_q4k_entry<Q4_GEMV_NT, 2, TC>                                      : &q4k_gemvx_q4k_entry<Q4_GEMV_NT, 4, TC>;
        switch (tc) {
            case 1: Q4_PICK_Q4K(1); break;
            case 2: Q4_PICK_Q4K(2); break;
            case 4: Q4_PICK_Q4K(4); break;
            default: Q4_PICK_Q4K(8); break;
        }
#undef Q4_PICK_Q4K
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) Q4_GEMV_NT), lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
#endif
    }
    if (force_g == 0 && force_nck == 0 && a.w.type == q4::T_Q8_0 && a.T >= 1 && a.T <= 8 && a.w.n_in % 32 == 0 &&
        (a.T > 1 || a.w.n_in <= 8192)) {
        const int    tc   = q4_gemv_tc(a.T);
        const int    nb   = a.w.n_in / 32;
        const int    g32  = q4g_gemvx_q8_g(a.w.n_out, nb, scale_cu);
        const int    rpb  = 8 / g32;
        const int    grid = (a.w.n_out + rpb - 1) / rpb;
        const size_t lds  = (tc == 1 ? (size_t) (a.w.n_in + 16) : (size_t) (16 * tc)) * sizeof(float);
        void (*k)(const q4a_mm) = nullptr;
#define Q4_PICK_Q8(TC)                                                              k = g32 == 1 ? &q4k_gemvx_q8_0_entry<Q4_GEMV_NT, 1, TC>                          : g32 == 4 ? &q4k_gemvx_q8_0_entry<Q4_GEMV_NT, 4, TC>                                     : &q4k_gemvx_q8_0_entry<Q4_GEMV_NT, 8, TC>;
        switch (tc) {
            case 1: Q4_PICK_Q8(1); break;
            case 2: Q4_PICK_Q8(2); break;
            case 4: Q4_PICK_Q8(4); break;
            default: Q4_PICK_Q8(8); break;
        }
#undef Q4_PICK_Q8
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) Q4_GEMV_NT), lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    q4a_gemvf g;
    g.mm    = a;
    g.G     = p.G;
    g.nck   = p.nck;
    g.stage = p.stage;
    g.tpw   = p.tpw;
    switch (a.w.type) {
#define Q4_CASE(T) case q4::T_##T: q4g_gemvx_t<q4::T_##T>(s, g, p.lds, p.grid); break;
        Q4_XTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_gemv_exact: no exact fast GEMV for type " + std::to_string(a.w.type));
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gemv_exact_check() {
#if defined(Q4_GPU_CUDA)
    q4g_check_kernel(&q4k_gemvx_tiled_entry<q4::T_Q5_K, 2048, 1>, 128, "q4k_gemvx_Q5_K_2048");
    q4g_check_kernel(&q4k_gemvx_tiled_entry<q4::T_Q5_K, 2048, 1, 2>, 128, "q4k_gemvx_Q5_K_2048_t2");
    q4g_check_kernel(&q4k_gemvx_tiled_entry<q4::T_Q5_K, 4096, 2>, 128, "q4k_gemvx_Q5_K_4096");
    q4g_check_kernel(&q4k_gemvx_tiled_entry<q4::T_Q5_K, 4096, 2, 2>, 128, "q4k_gemvx_Q5_K_4096_t2");
    q4g_check_kernel(&q4k_gemvx_tiled_entry<q4::T_IQ4_XS, 2048, 1>, 128, "q4k_gemvx_IQ4_XS_2048");
    q4g_check_kernel(&q4k_gemvx_tiled_entry<q4::T_IQ4_XS, 2048, 1, 2>, 128, "q4k_gemvx_IQ4_XS_2048_t2");
    q4g_check_kernel(&q4k_gemvx_tiled_entry<q4::T_IQ4_XS, 4096, 2>, 128, "q4k_gemvx_IQ4_XS_4096");
    q4g_check_kernel(&q4k_gemvx_tiled_entry<q4::T_IQ4_XS, 4096, 2, 2>, 128, "q4k_gemvx_IQ4_XS_4096_t2");
    q4g_check_kernel(&q4k_gemvx_q8_4096_entry, 256, "q4k_gemvx_q8_4096");
#endif
    q4g_check_kernel(&q4k_gemvx_q6k_t1_entry<Q4_GEMV_NT, 1>, Q4_GEMV_NT, "q4k_gemvx_q6k_t1<256, 1>");
    q4g_check_kernel(&q4k_gemvx_q6k_t1_entry<Q4_GEMV_NT, 2>, Q4_GEMV_NT, "q4k_gemvx_q6k_t1<256, 2>");
    q4g_check_kernel(&q4k_gemvx_q6k_t1_entry<Q4_GEMV_NT, 4>, Q4_GEMV_NT, "q4k_gemvx_q6k_t1<256, 4>");
#define Q4_CHK_Q4K(G)                                                                                      q4g_check_kernel(&q4k_gemvx_q4k_entry<Q4_GEMV_NT, G, 1>, Q4_GEMV_NT, "q4k_gemvx_q4k<256, " #G ", 1>");     q4g_check_kernel(&q4k_gemvx_q4k_entry<Q4_GEMV_NT, G, 2>, Q4_GEMV_NT, "q4k_gemvx_q4k<256, " #G ", 2>");     q4g_check_kernel(&q4k_gemvx_q4k_entry<Q4_GEMV_NT, G, 4>, Q4_GEMV_NT, "q4k_gemvx_q4k<256, " #G ", 4>");     q4g_check_kernel(&q4k_gemvx_q4k_entry<Q4_GEMV_NT, G, 8>, Q4_GEMV_NT, "q4k_gemvx_q4k<256, " #G ", 8>");
    Q4_CHK_Q4K(1) Q4_CHK_Q4K(2) Q4_CHK_Q4K(4)
#undef Q4_CHK_Q4K
#if defined(Q4_GPU_HIP)
#define Q4_CHK_Q4K_HIP(G)                                                                                  \
    q4g_check_kernel(&q4k_gemvx_q4k_hip_entry<Q4_GEMV_NT, G, 1>, Q4_GEMV_NT, "q4k_gemvx_q4k_hip<256," #G ",1>"); \
    q4g_check_kernel(&q4k_gemvx_q4k_hip_entry<Q4_GEMV_NT, G, 2>, Q4_GEMV_NT, "q4k_gemvx_q4k_hip<256," #G ",2>"); \
    q4g_check_kernel(&q4k_gemvx_q4k_hip_entry<Q4_GEMV_NT, G, 4>, Q4_GEMV_NT, "q4k_gemvx_q4k_hip<256," #G ",4>"); \
    q4g_check_kernel(&q4k_gemvx_q4k_hip_entry<Q4_GEMV_NT, G, 8>, Q4_GEMV_NT, "q4k_gemvx_q4k_hip<256," #G ",8>");
    Q4_CHK_Q4K_HIP(1) Q4_CHK_Q4K_HIP(2) Q4_CHK_Q4K_HIP(4)
#undef Q4_CHK_Q4K_HIP
#elif defined(Q4_GPU_CUDA)
    q4g_check_kernel(&q4k_gemvx_q4k_hw16_entry<64, 1, 1>, 64, "q4k_gemvx_q4k_hw16<64,1,1>");
    q4g_check_kernel(&q4k_gemvx_q4k_hw16_entry<128, 2, 1>, 128, "q4k_gemvx_q4k_hw16<128,2,1>");
    q4g_check_kernel(&q4k_gemvx_q4k_hw16_entry<128, 4, 1>, 128, "q4k_gemvx_q4k_hw16<128,4,1>");
#endif
#define Q4_CHK_Q8(G)                                                                                        q4g_check_kernel(&q4k_gemvx_q8_0_entry<Q4_GEMV_NT, G, 1>, Q4_GEMV_NT, "q4k_gemvx_q8_0<256, " #G ", 1>");     q4g_check_kernel(&q4k_gemvx_q8_0_entry<Q4_GEMV_NT, G, 2>, Q4_GEMV_NT, "q4k_gemvx_q8_0<256, " #G ", 2>");     q4g_check_kernel(&q4k_gemvx_q8_0_entry<Q4_GEMV_NT, G, 4>, Q4_GEMV_NT, "q4k_gemvx_q8_0<256, " #G ", 4>");     q4g_check_kernel(&q4k_gemvx_q8_0_entry<Q4_GEMV_NT, G, 8>, Q4_GEMV_NT, "q4k_gemvx_q8_0<256, " #G ", 8>");
    Q4_CHK_Q8(1) Q4_CHK_Q8(4) Q4_CHK_Q8(8)
#undef Q4_CHK_Q8
#define Q4_CHECK_TC(T, TC)                                                                      \
    q4g_check_kernel(&q4k_gemvx_entry<Q4_GEMV_NT, q4::T_##T, TC>, Q4_GEMV_NT,                  \
                     "q4k_gemvx<256, " #T ", " #TC ">");
#define Q4_CASE(T) Q4_CHECK_TC(T, 1) Q4_CHECK_TC(T, 2) Q4_CHECK_TC(T, 4) Q4_CHECK_TC(T, 8)
    Q4_XTYPES(Q4_CASE)
#undef Q4_CASE
#undef Q4_CHECK_TC
}
