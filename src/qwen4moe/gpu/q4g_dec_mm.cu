// Project Maya - qwen4moe
//
// gpu/q4g_dec_mm.cu - CUDA / HIP / emulation entry points and launchers for coalesced T = 1..8 exact FP32 dense
// decode GEMVs (F32, BF16, Q5_K, Q8_0) and fused Q5_K shared-expert gate+up+SwiGLU (gpu/q4k_dec_mm.h).
//
#include "q4k_dec_mm.h"

template <int G32, int TC> __global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_f32_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_f32<G32, TC>(q4_item(), lds, a, 0);
}

template <int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_dec_f32_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_f32_multi<G32, TC>(q4_item(), lds, a, b, c, s0, s1);
}

template <int G32, int TC> __global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_bf16_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_bf16<G32, TC>(q4_item(), lds, a, 0);
}

template <int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_dec_bf16_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_bf16_multi<G32, TC>(q4_item(), lds, a, b, c, s0, s1);
}

template <int NT, int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dec_bf16_v2_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_bf16_v2<NT, G32, TC>(q4_item(), lds, a, 0);
}

template <int NT, int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_bf16_v2_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, const q4a_mm d, int s0, int s1, int s2) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_bf16_v2_multi<NT, G32, TC>(q4_item(), lds, a, b, c, d, s0, s1, s2);
}

template <int NT, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_bf16_v2_swiglu_entry(const q4a_mm a, const float * shgu, int32_t ld_shgu) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_bf16_v2_swiglu<NT, TC>(q4_item(), lds, a, shgu, ld_shgu);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_quant_i8g128_entry(const float * x, int32_t ldx, int32_t T, int32_t n_in, uint8_t * y, uint64_t row_bytes) {
    q4k_quant_i8g128<NT>(q4_item(), x, ldx, T, n_in, y, row_bytes);
}

template <int NT, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dec_i8g128_entry(const q4a_mm a, const uint8_t * xq, uint64_t xq_rb) {
    q4k_dec_i8g128<NT, TC>(q4_item(), a, xq, xq_rb, 0);
}

template <int NT, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_i8g128_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, const q4a_mm d, const uint8_t * xq,
                               uint64_t xq_rb, int s0, int s1, int s2) {
    q4k_dec_i8g128_multi<NT, TC>(q4_item(), a, b, c, d, xq, xq_rb, s0, s1, s2);
}

template <int NT, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_i8g128_swiglu_entry(const q4a_mm a, const float * shgu, int32_t ld_shgu) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_i8g128_swiglu<NT, TC>(q4_item(), lds, a, shgu, ld_shgu);
}

template <int NT, int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dec_i8g128_f32x_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_i8g128_f32x<NT, G32, TC>(q4_item(), lds, a, 0);
}

template <int NT, int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_mixed_v2_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, const q4a_mm d, int s0, int s1, int s2) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_mixed_v2_multi<NT, G32, TC>(q4_item(), lds, a, b, c, d, s0, s1, s2);
}

template <int NT, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_i8g128_swiglu_f32_entry(const q4a_mm a, const float * shgu, int32_t ld_shgu) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_i8g128_swiglu_f32<NT, TC>(q4_item(), lds, a, shgu, ld_shgu);
}

template <int G32, int TC> __global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_q8_0_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q8_0<G32, TC>(q4_item(), lds, a, 0);
}

template <int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_dec_q8_0_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q8_0_multi<G32, TC>(q4_item(), lds, a, b, c, s0, s1);
}

template <int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_shexp_gu_swiglu_q5k_entry(const q4a_mm gate, const q4a_mm up, float * y) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_shexp_gu_swiglu_q5k<G32, TC>(q4_item(), lds, gate, up, y);
}

template <int G32, int TC> __global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_q5k_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q5k<G32, TC>(q4_item(), lds, a, 0);
}

template <int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_dec_q5k_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q5k_multi<G32, TC>(q4_item(), lds, a, b, c, s0, s1);
}

template <int G32, int TC> __global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_q4k_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q4k<G32, TC>(q4_item(), lds, a, 0);
}

template <int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_dec_q4k_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q4k_multi<G32, TC>(q4_item(), lds, a, b, c, s0, s1);
}

#if defined(Q4_GPU_CUDA)
template <int NT, int G16, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dec_q4k_hw16_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q4k_hw16<NT, G16, TC>(q4_item(), lds, a, 0);
}

template <int NT, int G16, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_q4k_multi_hw16_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q4k_multi_hw16<NT, G16, TC>(q4_item(), lds, a, b, c, s0, s1);
}

template <int NT, int G16, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dec_q5k_hw16_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q5k_hw16<NT, G16, TC>(q4_item(), lds, a, 0);
}

template <int NT, int G16, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_q5k_multi_hw16_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q5k_multi_hw16<NT, G16, TC>(q4_item(), lds, a, b, c, s0, s1);
}
#endif

namespace {

// Unit-count-adaptive warp-group planners for decode GEMVs: return v1.2.6 cutoffs when scale_cu <= 80
// (including scale_cu == 0 when MAYA_Q4_GPU_SCALE=off), and target >= 2 * scale_cu CTAs on >80-unit GPUs.
// Independent of T so T = 1 and verify windows (T = 2..8) share identical lane-group reduction trees.
inline int q4g_dec_f32_g32(int n_out, int scale_cu) {
    if (scale_cu > 80) {
        const int target = 2 * scale_cu;
        if ((n_out + 7) / 8 >= target) {
            return 1;
        }
        if ((n_out + 1) / 2 >= target) {
            return 4;
        }
        return 8;
    }
#if defined(Q4_GPU_HIP)
    return n_out < 64 ? 8 : (n_out >= 2048 ? 1 : 4);
#else
    return n_out >= 2048 ? 1 : 4;
#endif
}

inline int q4g_dec_qk_g(int n_out, int nb, int scale_cu) {
    if (scale_cu > 80) {
        const int target = 2 * scale_cu;
        return (n_out + 7) / 8 >= target ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
    }
#if defined(Q4_GPU_HIP)
    return (n_out < 512 && nb >= 16) ? 4 : ((n_out < 1024 && nb >= 8) ? 2 : 1);
#else
    return n_out >= 4096 ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
#endif
}

inline int q4g_shexp_g32(int n_out, int scale_cu) {
    if (scale_cu > 80) {
        return (n_out + 3) / 4 >= 2 * scale_cu ? 2 : 4;
    }
#if defined(Q4_GPU_HIP)
    return 2;
#else
    return 4;
#endif
}

// Shape-only G32 planner for rebuilt BF16 decode (invariant to n_cu and T so reduction order never changes),
// paired with a caps-driven NT planner (128 vs 256) that preserves identical per-row reduction trees.
inline int q4g_dec_bf16_v2_g32(int n_in, int tot_out) {
    if (n_in >= 4096 && tot_out <= 512) {
        return 8;
    }
    if (n_in >= 1024 && tot_out <= 1536) {
        return 4;
    }
    return 1;
}

inline int q4g_dec_bf16_v2_nt(int g32, int tot_out, int n_cu) {
    if (g32 == 8) {
        return 256;
    }
    const int rpb256 = 8 / g32;
    const int g256   = (tot_out + rpb256 - 1) / rpb256;
    const int want   = n_cu > 0 ? 2 * n_cu : 0;
    return (want > 0 && g256 < want) ? 128 : 256;
}

}  // namespace

void q4g_dec_bf16_v2(q4g_stream_t s, const q4a_mm & a, int n_cu) {
    q4a_check_mm(a, "gemv");
    const int    tc   = q4_gemv_tc(a.T);
    const int    g32  = q4g_dec_bf16_v2_g32(a.w.n_in, a.w.n_out);
    const int    nt   = q4g_dec_bf16_v2_nt(g32, a.w.n_out, n_cu);
    const int    rpb  = (nt / 32) / g32;
    const int    grid = (a.w.n_out + rpb - 1) / rpb;
    const size_t qlds = g32 == 1 ? 0u : (size_t) ((nt / 16) * tc) * sizeof(float);
    void (*k)(const q4a_mm) = nullptr;
#define Q4_DEC_BF16V2_PICK(TC)                                                                      \
    k = g32 == 1 ? (nt == 128 ? &q4k_dec_bf16_v2_entry<128, 1, TC> : &q4k_dec_bf16_v2_entry<256, 1, TC>) \
      : g32 == 4 ? (nt == 128 ? &q4k_dec_bf16_v2_entry<128, 4, TC> : &q4k_dec_bf16_v2_entry<256, 4, TC>) \
                 : &q4k_dec_bf16_v2_entry<256, 8, TC>;
    switch (tc) {
        case 1: Q4_DEC_BF16V2_PICK(1); break;
        case 2: Q4_DEC_BF16V2_PICK(2); break;
        case 4: Q4_DEC_BF16V2_PICK(4); break;
        default: Q4_DEC_BF16V2_PICK(8); break;
    }
#undef Q4_DEC_BF16V2_PICK
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), qlds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dec_bf16_v2_multi(q4g_stream_t s, const q4a_mm * a, int n, int n_cu) {
    q4a_mm b[4]    = {};
    int    tot_out = 0;
    for (int i = 0; i < n; ++i) {
        q4a_check_mm(a[i], "gemv");
        b[i] = a[i];
        tot_out += a[i].w.n_out;
    }
    const int    tc   = q4_gemv_tc(a[0].T);
    const int    g32  = q4g_dec_bf16_v2_g32(a[0].w.n_in, tot_out);
    const int    nt   = q4g_dec_bf16_v2_nt(g32, tot_out, n_cu);
    const int    rpb  = (nt / 32) / g32;
    const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
    const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
    const int    s2   = n >= 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
    const int    s3   = n >= 4 ? (b[3].w.n_out + rpb - 1) / rpb : 0;
    const size_t qlds = g32 == 1 ? 0u : (size_t) ((nt / 16) * tc) * sizeof(float);
    void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, const q4a_mm, int, int, int) = nullptr;
#define Q4_DEC_BF16V2M_PICK(TC)                                                                                     \
    k = g32 == 1 ? (nt == 128 ? &q4k_dec_bf16_v2_multi_entry<128, 1, TC> : &q4k_dec_bf16_v2_multi_entry<256, 1, TC>) \
      : g32 == 4 ? (nt == 128 ? &q4k_dec_bf16_v2_multi_entry<128, 4, TC> : &q4k_dec_bf16_v2_multi_entry<256, 4, TC>) \
                 : &q4k_dec_bf16_v2_multi_entry<256, 8, TC>;
    switch (tc) {
        case 1: Q4_DEC_BF16V2M_PICK(1); break;
        case 2: Q4_DEC_BF16V2M_PICK(2); break;
        case 4: Q4_DEC_BF16V2M_PICK(4); break;
        default: Q4_DEC_BF16V2M_PICK(8); break;
    }
#undef Q4_DEC_BF16V2M_PICK
    Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2 + s3)), dim3((unsigned) nt), qlds, s, b[0], b[1], b[2], b[3], s0, s1,
              s2);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dec_bf16_v2_swiglu(q4g_stream_t s, const q4a_mm & a, const float * shgu, int32_t ld_shgu, int n_cu) {
    q4a_check_mm(a, "gemv");
    const int    tc   = q4_gemv_tc(a.T);
    const int    nt   = q4g_dec_bf16_v2_nt(1, a.w.n_out, n_cu);
    const int    rpb  = nt / 32;
    const int    grid = (a.w.n_out + rpb - 1) / rpb;
    const size_t qlds = (size_t) tc * (size_t) a.w.n_in * sizeof(float);
    void (*k)(const q4a_mm, const float *, int32_t) = nullptr;
#define Q4_DEC_BF16V2SW_PICK(TC)                                                                        \
    k = (nt == 128) ? &q4k_dec_bf16_v2_swiglu_entry<128, TC> : &q4k_dec_bf16_v2_swiglu_entry<256, TC>;
    switch (tc) {
        case 1: Q4_DEC_BF16V2SW_PICK(1); break;
        case 2: Q4_DEC_BF16V2SW_PICK(2); break;
        case 4: Q4_DEC_BF16V2SW_PICK(4); break;
        default: Q4_DEC_BF16V2SW_PICK(8); break;
    }
#undef Q4_DEC_BF16V2SW_PICK
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), qlds, s, a, shgu, ld_shgu);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_quant_i8g128(q4g_stream_t s, const float * x, int32_t ldx, int32_t T, int32_t n_in, uint8_t * y) {
    const uint64_t rb = q4_i8g128_row_bytes(n_in);
    const dim3     gr((unsigned) (n_in / 128), (unsigned) ((T + 7) / 8), 1u);
    auto *         k = &q4k_quant_i8g128_entry<q4k_dec_nt>;
    Q4_LAUNCH(k, gr, dim3((unsigned) q4k_dec_nt), 0u, s, x, ldx, T, n_in, y, rb);
    Q4G_CHECK(Q4G(GetLastError)());
}

namespace {

inline int q4g_dec_i8g128_nt(int tot_out, int n_cu) {
    const int want = n_cu > 0 ? 2 * n_cu : 0;
    if (want > 0) {
        if ((tot_out + 7) / 8 >= want) {
            return 256;
        }
        if ((tot_out + 3) / 4 >= want) {
            return 128;
        }
        return 64;
    }
    return tot_out >= 1024 ? 256 : 128;
}

inline void q4a_check_i8g128(const q4a_mm & a, const char * what, bool need_x = true) {
    if (a.w.type != q4::T_I8G128 || a.w.n_in <= 0 || (a.w.n_in % 128) != 0 || a.w.n_out < 0 ||
        a.w.row_bytes != q4_i8g128_row_bytes(a.w.n_in) || a.T < 1 || a.T > 8 || a.w.data == nullptr ||
        a.y == nullptr || (need_x && (a.x == nullptr || a.ldx < a.w.n_in))) {
        throw q4::error(std::string(what) + ": invalid T_I8G128 launch arguments");
    }
}

}  // namespace

void q4g_dec_i8g128(q4g_stream_t s, const q4a_mm & a, const uint8_t * xq, int n_cu) {
    q4a_check_i8g128(a, "dec_i8g128");
    const int      tc   = q4_gemv_tc(a.T);
    const int      nt   = q4g_dec_i8g128_nt(a.w.n_out, n_cu);
    const int      rpb  = nt / 32;
    const int      grid = (a.w.n_out + rpb - 1) / rpb;
    const uint64_t rb   = q4_i8g128_row_bytes(a.w.n_in);
    void (*k)(const q4a_mm, const uint8_t *, uint64_t) = nullptr;
#define Q4_DEC_I8_PICK(TC)                                                                         \
    k = nt == 64  ? &q4k_dec_i8g128_entry<64, TC>                                                  \
      : nt == 128 ? &q4k_dec_i8g128_entry<128, TC>                                                 \
                  : &q4k_dec_i8g128_entry<256, TC>;
    switch (tc) {
        case 1: Q4_DEC_I8_PICK(1); break;
        case 2: Q4_DEC_I8_PICK(2); break;
        case 4: Q4_DEC_I8_PICK(4); break;
        default: Q4_DEC_I8_PICK(8); break;
    }
#undef Q4_DEC_I8_PICK
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), 0u, s, a, xq, rb);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dec_i8g128_multi(q4g_stream_t s, const q4a_mm * a, int n, const uint8_t * xq, int n_cu) {
    q4a_mm b[4]    = {};
    int    tot_out = 0;
    for (int i = 0; i < n; ++i) {
        q4a_check_i8g128(a[i], "dec_i8g128_multi");
        b[i] = a[i];
        tot_out += a[i].w.n_out;
    }
    const int      tc  = q4_gemv_tc(a[0].T);
    const int      nt  = q4g_dec_i8g128_nt(tot_out, n_cu);
    const int      rpb = nt / 32;
    const int      s0  = (b[0].w.n_out + rpb - 1) / rpb;
    const int      s1  = (b[1].w.n_out + rpb - 1) / rpb;
    const int      s2  = n >= 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
    const int      s3  = n >= 4 ? (b[3].w.n_out + rpb - 1) / rpb : 0;
    const uint64_t rb  = q4_i8g128_row_bytes(a[0].w.n_in);
    void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, const q4a_mm, const uint8_t *, uint64_t, int, int, int) =
        nullptr;
#define Q4_DEC_I8M_PICK(TC)                                                                        \
    k = nt == 64  ? &q4k_dec_i8g128_multi_entry<64, TC>                                            \
      : nt == 128 ? &q4k_dec_i8g128_multi_entry<128, TC>                                           \
                  : &q4k_dec_i8g128_multi_entry<256, TC>;
    switch (tc) {
        case 1: Q4_DEC_I8M_PICK(1); break;
        case 2: Q4_DEC_I8M_PICK(2); break;
        case 4: Q4_DEC_I8M_PICK(4); break;
        default: Q4_DEC_I8M_PICK(8); break;
    }
#undef Q4_DEC_I8M_PICK
    Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2 + s3)), dim3((unsigned) nt), 0u, s, b[0], b[1], b[2], b[3], xq, rb, s0,
              s1, s2);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dec_i8g128_swiglu(q4g_stream_t s, const q4a_mm & a, const float * shgu, int32_t ld_shgu, int n_cu) {
    q4a_check_i8g128(a, "dec_i8g128_swiglu", false);
    const int    tc   = q4_gemv_tc(a.T);
    const int    nt   = q4g_dec_bf16_v2_nt(1, a.w.n_out, n_cu);
    const int    rpb  = nt / 32;
    const int    grid = (a.w.n_out + rpb - 1) / rpb;
    const size_t qlds = (size_t) tc * (size_t) q4_i8g128_row_bytes(a.w.n_in);
    void (*k)(const q4a_mm, const float *, int32_t) = nullptr;
#define Q4_DEC_I8SW_PICK(TC)                                                                       \
    k = (nt == 128) ? &q4k_dec_i8g128_swiglu_entry<128, TC> : &q4k_dec_i8g128_swiglu_entry<256, TC>;
    switch (tc) {
        case 1: Q4_DEC_I8SW_PICK(1); break;
        case 2: Q4_DEC_I8SW_PICK(2); break;
        case 4: Q4_DEC_I8SW_PICK(4); break;
        default: Q4_DEC_I8SW_PICK(8); break;
    }
#undef Q4_DEC_I8SW_PICK
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), qlds, s, a, shgu, ld_shgu);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dec_i8g128_f32x(q4g_stream_t s, const q4a_mm & a, int n_cu) {
    q4a_check_i8g128(a, "dec_i8g128_f32x");
    const int    tc   = q4_gemv_tc(a.T);
    const int    g32  = q4g_dec_bf16_v2_g32(a.w.n_in, a.w.n_out);
    const int    nt   = q4g_dec_bf16_v2_nt(g32, a.w.n_out, n_cu);
    const int    rpb  = (nt / 32) / g32;
    const int    grid = (a.w.n_out + rpb - 1) / rpb;
    const size_t qlds = g32 == 1 ? 0u : (size_t) ((nt / 16) * tc) * sizeof(float);
    void (*k)(const q4a_mm) = nullptr;
#define Q4_DEC_I8F32_PICK(TC)                                                                           \
    k = g32 == 1 ? (nt == 128 ? &q4k_dec_i8g128_f32x_entry<128, 1, TC> : &q4k_dec_i8g128_f32x_entry<256, 1, TC>) \
      : g32 == 4 ? (nt == 128 ? &q4k_dec_i8g128_f32x_entry<128, 4, TC> : &q4k_dec_i8g128_f32x_entry<256, 4, TC>) \
                 : &q4k_dec_i8g128_f32x_entry<256, 8, TC>;
    switch (tc) {
        case 1: Q4_DEC_I8F32_PICK(1); break;
        case 2: Q4_DEC_I8F32_PICK(2); break;
        case 4: Q4_DEC_I8F32_PICK(4); break;
        default: Q4_DEC_I8F32_PICK(8); break;
    }
#undef Q4_DEC_I8F32_PICK
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), qlds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dec_mixed_v2_multi(q4g_stream_t s, const q4a_mm * a, int n, int n_cu) {
    q4a_mm b[4]    = {};
    int    tot_out = 0;
    for (int i = 0; i < n; ++i) {
        if (a[i].w.type == q4::T_I8G128) {
            q4a_check_i8g128(a[i], "dec_mixed_v2_multi");
        } else {
            q4a_check_mm(a[i], "gemv");
        }
        b[i] = a[i];
        tot_out += a[i].w.n_out;
    }
    const int    tc   = q4_gemv_tc(a[0].T);
    const int    g32  = q4g_dec_bf16_v2_g32(a[0].w.n_in, tot_out);
    const int    nt   = q4g_dec_bf16_v2_nt(g32, tot_out, n_cu);
    const int    rpb  = (nt / 32) / g32;
    const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
    const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
    const int    s2   = n >= 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
    const int    s3   = n >= 4 ? (b[3].w.n_out + rpb - 1) / rpb : 0;
    const size_t qlds = g32 == 1 ? 0u : (size_t) ((nt / 16) * tc) * sizeof(float);
    void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, const q4a_mm, int, int, int) = nullptr;
#define Q4_DEC_MIXV2M_PICK(TC)                                                                                        \
    k = g32 == 1 ? (nt == 128 ? &q4k_dec_mixed_v2_multi_entry<128, 1, TC> : &q4k_dec_mixed_v2_multi_entry<256, 1, TC>) \
      : g32 == 4 ? (nt == 128 ? &q4k_dec_mixed_v2_multi_entry<128, 4, TC> : &q4k_dec_mixed_v2_multi_entry<256, 4, TC>) \
                 : &q4k_dec_mixed_v2_multi_entry<256, 8, TC>;
    switch (tc) {
        case 1: Q4_DEC_MIXV2M_PICK(1); break;
        case 2: Q4_DEC_MIXV2M_PICK(2); break;
        case 4: Q4_DEC_MIXV2M_PICK(4); break;
        default: Q4_DEC_MIXV2M_PICK(8); break;
    }
#undef Q4_DEC_MIXV2M_PICK
    Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2 + s3)), dim3((unsigned) nt), qlds, s, b[0], b[1], b[2], b[3], s0, s1,
              s2);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dec_i8g128_swiglu_f32(q4g_stream_t s, const q4a_mm & a, const float * shgu, int32_t ld_shgu, int n_cu) {
    q4a_check_i8g128(a, "dec_i8g128_swiglu_f32", false);
    const int    tc   = q4_gemv_tc(a.T);
    const int    nt   = q4g_dec_bf16_v2_nt(1, a.w.n_out, n_cu);
    const int    rpb  = nt / 32;
    const int    grid = (a.w.n_out + rpb - 1) / rpb;
    const size_t qlds = (size_t) tc * (size_t) a.w.n_in * sizeof(float);
    void (*k)(const q4a_mm, const float *, int32_t) = nullptr;
#define Q4_DEC_I8SWF32_PICK(TC)                                                                         \
    k = (nt == 128) ? &q4k_dec_i8g128_swiglu_f32_entry<128, TC> : &q4k_dec_i8g128_swiglu_f32_entry<256, TC>;
    switch (tc) {
        case 1: Q4_DEC_I8SWF32_PICK(1); break;
        case 2: Q4_DEC_I8SWF32_PICK(2); break;
        case 4: Q4_DEC_I8SWF32_PICK(4); break;
        default: Q4_DEC_I8SWF32_PICK(8); break;
    }
#undef Q4_DEC_I8SWF32_PICK
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), qlds, s, a, shgu, ld_shgu);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dec_mm(q4g_stream_t s, const q4a_mm & a, int scale_cu) {
    q4a_check_mm(a, "gemv");
    const int    tc  = q4_gemv_tc(a.T);
    const size_t lds = (size_t) (16 * tc) * sizeof(float);
    if (a.w.type == q4::T_F32) {
        const int g32 = q4g_dec_f32_g32(a.w.n_out, scale_cu);
#if defined(Q4_GPU_HIP)
        const size_t qlds = g32 == 1 ? 0u : lds;
#else
        const size_t qlds = lds;
#endif
        const int rpb  = 8 / g32;
        const int grid = (a.w.n_out + rpb - 1) / rpb;
        void (*k)(const q4a_mm) = nullptr;
#define Q4_DEC_F32_PICK(TC)                                                                         \
    k = g32 == 1 ? &q4k_dec_f32_entry<1, TC>                                                        \
      : g32 == 4 ? &q4k_dec_f32_entry<4, TC>                                                        \
                 : &q4k_dec_f32_entry<8, TC>;
        switch (tc) {
            case 1: Q4_DEC_F32_PICK(1); break;
            case 2: Q4_DEC_F32_PICK(2); break;
            case 4: Q4_DEC_F32_PICK(4); break;
            default: Q4_DEC_F32_PICK(8); break;
        }
#undef Q4_DEC_F32_PICK
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) q4k_dec_nt), qlds, s, a);
    } else if (a.w.type == q4::T_BF16) {
        const int g32 = q4g_dec_f32_g32(a.w.n_out, scale_cu);
#if defined(Q4_GPU_HIP)
        const size_t qlds = g32 == 1 ? 0u : lds;
#else
        const size_t qlds = lds;
#endif
        const int rpb  = 8 / g32;
        const int grid = (a.w.n_out + rpb - 1) / rpb;
        void (*k)(const q4a_mm) = nullptr;
#define Q4_DEC_BF16_PICK(TC)                                                                        \
    k = g32 == 1 ? &q4k_dec_bf16_entry<1, TC>                                                       \
      : g32 == 4 ? &q4k_dec_bf16_entry<4, TC>                                                       \
                 : &q4k_dec_bf16_entry<8, TC>;
        switch (tc) {
            case 1: Q4_DEC_BF16_PICK(1); break;
            case 2: Q4_DEC_BF16_PICK(2); break;
            case 4: Q4_DEC_BF16_PICK(4); break;
            default: Q4_DEC_BF16_PICK(8); break;
        }
#undef Q4_DEC_BF16_PICK
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) q4k_dec_nt), qlds, s, a);
    } else if (a.w.type == q4::T_Q4_K) {
        const int nb = a.w.n_in / 256;
#if defined(Q4_GPU_CUDA)
        if (tc == 1) {
            const int    g16  = q4g_dec_qk_g(a.w.n_out, nb, scale_cu);
            const int    nt   = g16 == 1 ? 64 : 128;
            const int    rpb  = (nt / 16) / g16;
            const int    grid = (a.w.n_out + rpb - 1) / rpb;
            const size_t qlds = g16 == 1 ? 0u : 16u * sizeof(float);
            void (*k)(const q4a_mm) = g16 == 1 ? &q4k_dec_q4k_hw16_entry<64, 1, 1>
                                    : g16 == 2 ? &q4k_dec_q4k_hw16_entry<128, 2, 1>
                                               : &q4k_dec_q4k_hw16_entry<128, 4, 1>;
            Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), qlds, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
#endif
        const int g32 = q4g_dec_qk_g(a.w.n_out, nb, scale_cu);
#if defined(Q4_GPU_HIP)
        const size_t qlds = g32 == 1 ? 0u : lds;
#else
        const size_t qlds = (g32 == 1 ? (size_t) (256 * tc) : (size_t) (16 * tc)) * sizeof(float);
#endif
        const int    rpb   = 8 / g32;
        const int    grid  = (a.w.n_out + rpb - 1) / rpb;
        void (*k)(const q4a_mm) = nullptr;
#define Q4_DEC_Q4K_PICK(TC)                                                                         \
    k = g32 == 1 ? &q4k_dec_q4k_entry<1, TC>                                                        \
      : g32 == 2 ? &q4k_dec_q4k_entry<2, TC>                                                        \
                 : &q4k_dec_q4k_entry<4, TC>;
        switch (tc) {
            case 1: Q4_DEC_Q4K_PICK(1); break;
            case 2: Q4_DEC_Q4K_PICK(2); break;
            case 4: Q4_DEC_Q4K_PICK(4); break;
            default: Q4_DEC_Q4K_PICK(8); break;
        }
#undef Q4_DEC_Q4K_PICK
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) q4k_dec_nt), qlds, s, a);
    } else if (a.w.type == q4::T_Q5_K) {
        const int nb = a.w.n_in / 256;
#if defined(Q4_GPU_CUDA)
        if (tc == 1) {
            const int    g16  = q4g_dec_qk_g(a.w.n_out, nb, scale_cu);
            const int    nt   = g16 == 1 ? 64 : 128;
            const int    rpb  = (nt / 16) / g16;
            const int    grid = (a.w.n_out + rpb - 1) / rpb;
            const size_t qlds = g16 == 1 ? 0u : 16u * sizeof(float);
            void (*k)(const q4a_mm) = g16 == 1 ? &q4k_dec_q5k_hw16_entry<64, 1, 1>
                                    : g16 == 2 ? &q4k_dec_q5k_hw16_entry<128, 2, 1>
                                               : &q4k_dec_q5k_hw16_entry<128, 4, 1>;
            Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), qlds, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
#endif
        const int g32 = q4g_dec_qk_g(a.w.n_out, nb, scale_cu);
#if defined(Q4_GPU_HIP)
        const size_t qlds = g32 == 1 ? 0u : lds;
#else
        const size_t qlds = lds;
#endif
        const int rpb  = 8 / g32;
        const int grid = (a.w.n_out + rpb - 1) / rpb;
        void (*k)(const q4a_mm) = nullptr;
#define Q4_DEC_Q5K_PICK(TC)                                                                         \
    k = g32 == 1 ? &q4k_dec_q5k_entry<1, TC>                                                        \
      : g32 == 2 ? &q4k_dec_q5k_entry<2, TC>                                                        \
                 : &q4k_dec_q5k_entry<4, TC>;
        switch (tc) {
            case 1: Q4_DEC_Q5K_PICK(1); break;
            case 2: Q4_DEC_Q5K_PICK(2); break;
            case 4: Q4_DEC_Q5K_PICK(4); break;
            default: Q4_DEC_Q5K_PICK(8); break;
        }
#undef Q4_DEC_Q5K_PICK
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) q4k_dec_nt), qlds, s, a);
    } else if (a.w.type == q4::T_Q8_0) {
        void (*k)(const q4a_mm) = nullptr;
        switch (tc) {
            case 1: k = &q4k_dec_q8_0_entry<8, 1>; break;
            case 2: k = &q4k_dec_q8_0_entry<8, 2>; break;
            case 4: k = &q4k_dec_q8_0_entry<8, 4>; break;
            default: k = &q4k_dec_q8_0_entry<8, 8>; break;
        }
        Q4_LAUNCH(k, dim3((unsigned) a.w.n_out), dim3((unsigned) q4k_dec_nt), lds, s, a);
    } else {
        throw q4::error("q4g_dec_mm: unsupported type");
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dec_mm_multi(q4g_stream_t s, const q4a_mm * a, int n, int scale_cu) {
    q4a_mm b[3]    = {};
    int    tot_out = 0;
    for (int i = 0; i < n; ++i) {
        q4a_check_mm(a[i], "gemv");
        b[i] = a[i];
        tot_out += a[i].w.n_out;
    }
    const uint32_t ty  = a[0].w.type;
    const int      tc  = q4_gemv_tc(a[0].T);
    const size_t   lds = (size_t) (16 * tc) * sizeof(float);
    if (ty == q4::T_F32) {
        const int g32 = q4g_dec_f32_g32(tot_out, scale_cu);
#if defined(Q4_GPU_HIP)
        const size_t qlds = g32 == 1 ? 0u : lds;
#else
        const size_t qlds = lds;
#endif
        const int rpb = 8 / g32;
        const int s0  = (b[0].w.n_out + rpb - 1) / rpb;
        const int s1  = (b[1].w.n_out + rpb - 1) / rpb;
        const int s2  = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) = nullptr;
#define Q4_DEC_F32M_PICK(TC)                                                                        \
    k = g32 == 1 ? &q4k_dec_f32_multi_entry<1, TC>                                                  \
      : g32 == 4 ? &q4k_dec_f32_multi_entry<4, TC>                                                  \
                 : &q4k_dec_f32_multi_entry<8, TC>;
        switch (tc) {
            case 1: Q4_DEC_F32M_PICK(1); break;
            case 2: Q4_DEC_F32M_PICK(2); break;
            case 4: Q4_DEC_F32M_PICK(4); break;
            default: Q4_DEC_F32M_PICK(8); break;
        }
#undef Q4_DEC_F32M_PICK
        Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) q4k_dec_nt), qlds, s, b[0], b[1], b[2], s0, s1);
    } else if (ty == q4::T_BF16) {
        const int g32 = q4g_dec_f32_g32(tot_out, scale_cu);
#if defined(Q4_GPU_HIP)
        const size_t qlds = g32 == 1 ? 0u : lds;
#else
        const size_t qlds = lds;
#endif
        const int rpb = 8 / g32;
        const int s0  = (b[0].w.n_out + rpb - 1) / rpb;
        const int s1  = (b[1].w.n_out + rpb - 1) / rpb;
        const int s2  = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) = nullptr;
#define Q4_DEC_BF16M_PICK(TC)                                                                       \
    k = g32 == 1 ? &q4k_dec_bf16_multi_entry<1, TC>                                                 \
      : g32 == 4 ? &q4k_dec_bf16_multi_entry<4, TC>                                                 \
                 : &q4k_dec_bf16_multi_entry<8, TC>;
        switch (tc) {
            case 1: Q4_DEC_BF16M_PICK(1); break;
            case 2: Q4_DEC_BF16M_PICK(2); break;
            case 4: Q4_DEC_BF16M_PICK(4); break;
            default: Q4_DEC_BF16M_PICK(8); break;
        }
#undef Q4_DEC_BF16M_PICK
        Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) q4k_dec_nt), qlds, s, b[0], b[1], b[2], s0, s1);
    } else if (ty == q4::T_Q4_K) {
        const int nb = a[0].w.n_in / 256;
#if defined(Q4_GPU_CUDA)
        if (tc == 1) {
            const int    g16  = q4g_dec_qk_g(tot_out, nb, scale_cu);
            const int    nt   = g16 == 1 ? 64 : 128;
            const int    rpb  = (nt / 16) / g16;
            const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
            const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
            const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
            const size_t qlds = g16 == 1 ? 0u : 16u * sizeof(float);
            void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) =
                g16 == 1 ? &q4k_dec_q4k_multi_hw16_entry<64, 1, 1>
              : g16 == 2 ? &q4k_dec_q4k_multi_hw16_entry<128, 2, 1>
                         : &q4k_dec_q4k_multi_hw16_entry<128, 4, 1>;
            Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) nt), qlds, s, b[0], b[1], b[2], s0, s1);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
#endif
        const int g32 = q4g_dec_qk_g(tot_out, nb, scale_cu);
#if defined(Q4_GPU_HIP)
        const size_t qlds = g32 == 1 ? 0u : lds;
#else
        const size_t qlds = (g32 == 1 ? (size_t) (256 * tc) : (size_t) (16 * tc)) * sizeof(float);
#endif
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) = nullptr;
#define Q4_DEC_Q4KM_PICK(TC)                                                                        \
    k = g32 == 1 ? &q4k_dec_q4k_multi_entry<1, TC>                                                  \
      : g32 == 2 ? &q4k_dec_q4k_multi_entry<2, TC>                                                  \
                 : &q4k_dec_q4k_multi_entry<4, TC>;
        switch (tc) {
            case 1: Q4_DEC_Q4KM_PICK(1); break;
            case 2: Q4_DEC_Q4KM_PICK(2); break;
            case 4: Q4_DEC_Q4KM_PICK(4); break;
            default: Q4_DEC_Q4KM_PICK(8); break;
        }
#undef Q4_DEC_Q4KM_PICK
        Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) q4k_dec_nt), qlds, s, b[0], b[1], b[2], s0, s1);
    } else if (ty == q4::T_Q5_K) {
        const int nb = a[0].w.n_in / 256;
#if defined(Q4_GPU_CUDA)
        if (tc == 1) {
            const int    g16  = q4g_dec_qk_g(tot_out, nb, scale_cu);
            const int    nt   = g16 == 1 ? 64 : 128;
            const int    rpb  = (nt / 16) / g16;
            const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
            const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
            const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
            const size_t qlds = g16 == 1 ? 0u : 16u * sizeof(float);
            void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) =
                g16 == 1 ? &q4k_dec_q5k_multi_hw16_entry<64, 1, 1>
              : g16 == 2 ? &q4k_dec_q5k_multi_hw16_entry<128, 2, 1>
                         : &q4k_dec_q5k_multi_hw16_entry<128, 4, 1>;
            Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) nt), qlds, s, b[0], b[1], b[2], s0, s1);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
#endif
        const int g32 = q4g_dec_qk_g(tot_out, nb, scale_cu);
#if defined(Q4_GPU_HIP)
        const size_t qlds = g32 == 1 ? 0u : lds;
#else
        const size_t qlds = lds;
#endif
        const int rpb = 8 / g32;
        const int s0  = (b[0].w.n_out + rpb - 1) / rpb;
        const int s1  = (b[1].w.n_out + rpb - 1) / rpb;
        const int s2  = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) = nullptr;
#define Q4_DEC_Q5KM_PICK(TC)                                                                        \
    k = g32 == 1 ? &q4k_dec_q5k_multi_entry<1, TC>                                                  \
      : g32 == 2 ? &q4k_dec_q5k_multi_entry<2, TC>                                                  \
                 : &q4k_dec_q5k_multi_entry<4, TC>;
        switch (tc) {
            case 1: Q4_DEC_Q5KM_PICK(1); break;
            case 2: Q4_DEC_Q5KM_PICK(2); break;
            case 4: Q4_DEC_Q5KM_PICK(4); break;
            default: Q4_DEC_Q5KM_PICK(8); break;
        }
#undef Q4_DEC_Q5KM_PICK
        Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) q4k_dec_nt), qlds, s, b[0], b[1], b[2], s0, s1);
    } else if (ty == q4::T_Q8_0) {
        const int s0 = b[0].w.n_out;
        const int s1 = b[1].w.n_out;
        const int s2 = n == 3 ? b[2].w.n_out : 0;
        void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) = nullptr;
        switch (tc) {
            case 1: k = &q4k_dec_q8_0_multi_entry<8, 1>; break;
            case 2: k = &q4k_dec_q8_0_multi_entry<8, 2>; break;
            case 4: k = &q4k_dec_q8_0_multi_entry<8, 4>; break;
            default: k = &q4k_dec_q8_0_multi_entry<8, 8>; break;
        }
        Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) q4k_dec_nt), lds, s, b[0], b[1], b[2], s0, s1);
    } else {
        throw q4::error("q4g_dec_mm_multi: unsupported type");
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_shexp_gu_swiglu(q4g_stream_t s, const q4a_mm & gate, const q4a_mm & up, float * y, int scale_cu) {
    q4a_check_mm(gate, "gemv");
    q4a_check_mm(up, "gemv");
    const int tc  = q4_gemv_tc(gate.T);
    const int g32 = q4g_shexp_g32(gate.w.n_out, scale_cu);
    const int    rpb  = 8 / g32;
    const int    grid = (gate.w.n_out + rpb - 1) / rpb;
    const size_t lds  = (size_t) (32 * tc) * sizeof(float);
    void (*k)(const q4a_mm, const q4a_mm, float *) = nullptr;
#define Q4_SH_PICK(TC) k = g32 == 2 ? &q4k_shexp_gu_swiglu_q5k_entry<2, TC> : &q4k_shexp_gu_swiglu_q5k_entry<4, TC>;
    switch (tc) {
        case 1: Q4_SH_PICK(1); break;
        case 2: Q4_SH_PICK(2); break;
        case 4: Q4_SH_PICK(4); break;
        default: Q4_SH_PICK(8); break;
    }
#undef Q4_SH_PICK
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) q4k_dec_nt), lds, s, gate, up, y);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dec_mm_check() {
#define Q4_DEC_CHK_TC(FN, G, NAME)                                                                  \
    q4g_check_kernel(&FN<G, 1>, q4k_dec_nt, NAME "<" #G ", 1>");                                    \
    q4g_check_kernel(&FN<G, 2>, q4k_dec_nt, NAME "<" #G ", 2>");                                    \
    q4g_check_kernel(&FN<G, 4>, q4k_dec_nt, NAME "<" #G ", 4>");                                    \
    q4g_check_kernel(&FN<G, 8>, q4k_dec_nt, NAME "<" #G ", 8>");
    Q4_DEC_CHK_TC(q4k_dec_f32_entry, 1, "q4k_dec_f32")
    Q4_DEC_CHK_TC(q4k_dec_f32_entry, 4, "q4k_dec_f32")
    Q4_DEC_CHK_TC(q4k_dec_f32_entry, 8, "q4k_dec_f32")
    Q4_DEC_CHK_TC(q4k_dec_f32_multi_entry, 1, "q4k_dec_f32_multi")
    Q4_DEC_CHK_TC(q4k_dec_f32_multi_entry, 4, "q4k_dec_f32_multi")
    Q4_DEC_CHK_TC(q4k_dec_f32_multi_entry, 8, "q4k_dec_f32_multi")
    Q4_DEC_CHK_TC(q4k_dec_bf16_entry, 1, "q4k_dec_bf16")
    Q4_DEC_CHK_TC(q4k_dec_bf16_entry, 4, "q4k_dec_bf16")
    Q4_DEC_CHK_TC(q4k_dec_bf16_entry, 8, "q4k_dec_bf16")
    Q4_DEC_CHK_TC(q4k_dec_bf16_multi_entry, 1, "q4k_dec_bf16_multi")
    Q4_DEC_CHK_TC(q4k_dec_bf16_multi_entry, 4, "q4k_dec_bf16_multi")
    Q4_DEC_CHK_TC(q4k_dec_bf16_multi_entry, 8, "q4k_dec_bf16_multi")
    Q4_DEC_CHK_TC(q4k_dec_q4k_entry, 1, "q4k_dec_q4k")
    Q4_DEC_CHK_TC(q4k_dec_q4k_entry, 2, "q4k_dec_q4k")
    Q4_DEC_CHK_TC(q4k_dec_q4k_entry, 4, "q4k_dec_q4k")
    Q4_DEC_CHK_TC(q4k_dec_q4k_multi_entry, 1, "q4k_dec_q4k_multi")
    Q4_DEC_CHK_TC(q4k_dec_q4k_multi_entry, 2, "q4k_dec_q4k_multi")
    Q4_DEC_CHK_TC(q4k_dec_q4k_multi_entry, 4, "q4k_dec_q4k_multi")
    Q4_DEC_CHK_TC(q4k_dec_q5k_entry, 1, "q4k_dec_q5k")
    Q4_DEC_CHK_TC(q4k_dec_q5k_entry, 2, "q4k_dec_q5k")
    Q4_DEC_CHK_TC(q4k_dec_q5k_entry, 4, "q4k_dec_q5k")
    Q4_DEC_CHK_TC(q4k_dec_q5k_multi_entry, 1, "q4k_dec_q5k_multi")
    Q4_DEC_CHK_TC(q4k_dec_q5k_multi_entry, 2, "q4k_dec_q5k_multi")
    Q4_DEC_CHK_TC(q4k_dec_q5k_multi_entry, 4, "q4k_dec_q5k_multi")
    Q4_DEC_CHK_TC(q4k_dec_q8_0_entry, 8, "q4k_dec_q8_0")
    Q4_DEC_CHK_TC(q4k_dec_q8_0_multi_entry, 8, "q4k_dec_q8_0_multi")
    Q4_DEC_CHK_TC(q4k_shexp_gu_swiglu_q5k_entry, 2, "q4k_shexp_gu_swiglu_q5k")
    Q4_DEC_CHK_TC(q4k_shexp_gu_swiglu_q5k_entry, 4, "q4k_shexp_gu_swiglu_q5k")
#undef Q4_DEC_CHK_TC
#define Q4_DEC_CHK_V2(FN, NT, G, NAME)                                                              \
    q4g_check_kernel(&FN<NT, G, 1>, NT, NAME "<" #NT ", " #G ", 1>");                               \
    q4g_check_kernel(&FN<NT, G, 2>, NT, NAME "<" #NT ", " #G ", 2>");                               \
    q4g_check_kernel(&FN<NT, G, 4>, NT, NAME "<" #NT ", " #G ", 4>");                               \
    q4g_check_kernel(&FN<NT, G, 8>, NT, NAME "<" #NT ", " #G ", 8>");
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_entry, 128, 1, "q4k_dec_bf16_v2")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_entry, 256, 1, "q4k_dec_bf16_v2")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_entry, 128, 4, "q4k_dec_bf16_v2")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_entry, 256, 4, "q4k_dec_bf16_v2")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_entry, 256, 8, "q4k_dec_bf16_v2")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_multi_entry, 128, 1, "q4k_dec_bf16_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_multi_entry, 256, 1, "q4k_dec_bf16_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_multi_entry, 128, 4, "q4k_dec_bf16_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_multi_entry, 256, 4, "q4k_dec_bf16_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_multi_entry, 256, 8, "q4k_dec_bf16_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_i8g128_f32x_entry, 128, 1, "q4k_dec_i8g128_f32x")
    Q4_DEC_CHK_V2(q4k_dec_i8g128_f32x_entry, 256, 1, "q4k_dec_i8g128_f32x")
    Q4_DEC_CHK_V2(q4k_dec_i8g128_f32x_entry, 128, 4, "q4k_dec_i8g128_f32x")
    Q4_DEC_CHK_V2(q4k_dec_i8g128_f32x_entry, 256, 4, "q4k_dec_i8g128_f32x")
    Q4_DEC_CHK_V2(q4k_dec_i8g128_f32x_entry, 256, 8, "q4k_dec_i8g128_f32x")
    Q4_DEC_CHK_V2(q4k_dec_mixed_v2_multi_entry, 128, 1, "q4k_dec_mixed_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_mixed_v2_multi_entry, 256, 1, "q4k_dec_mixed_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_mixed_v2_multi_entry, 128, 4, "q4k_dec_mixed_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_mixed_v2_multi_entry, 256, 4, "q4k_dec_mixed_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_mixed_v2_multi_entry, 256, 8, "q4k_dec_mixed_v2_multi")
#undef Q4_DEC_CHK_V2
    q4g_check_kernel(&q4k_dec_bf16_v2_swiglu_entry<128, 1>, 128, "q4k_dec_bf16_v2_swiglu<128, 1>");
    q4g_check_kernel(&q4k_dec_bf16_v2_swiglu_entry<128, 2>, 128, "q4k_dec_bf16_v2_swiglu<128, 2>");
    q4g_check_kernel(&q4k_dec_bf16_v2_swiglu_entry<128, 4>, 128, "q4k_dec_bf16_v2_swiglu<128, 4>");
    q4g_check_kernel(&q4k_dec_bf16_v2_swiglu_entry<128, 8>, 128, "q4k_dec_bf16_v2_swiglu<128, 8>");
    q4g_check_kernel(&q4k_dec_bf16_v2_swiglu_entry<256, 1>, 256, "q4k_dec_bf16_v2_swiglu<256, 1>");
    q4g_check_kernel(&q4k_dec_bf16_v2_swiglu_entry<256, 2>, 256, "q4k_dec_bf16_v2_swiglu<256, 2>");
    q4g_check_kernel(&q4k_dec_bf16_v2_swiglu_entry<256, 4>, 256, "q4k_dec_bf16_v2_swiglu<256, 4>");
    q4g_check_kernel(&q4k_dec_bf16_v2_swiglu_entry<256, 8>, 256, "q4k_dec_bf16_v2_swiglu<256, 8>");
    q4g_check_kernel(&q4k_quant_i8g128_entry<q4k_dec_nt>, q4k_dec_nt, "q4k_quant_i8g128<256>");
#define Q4_DEC_CHK_I8(FN, NT, NAME)                                                                 \
    q4g_check_kernel(&FN<NT, 1>, NT, NAME "<" #NT ", 1>");                                          \
    q4g_check_kernel(&FN<NT, 2>, NT, NAME "<" #NT ", 2>");                                          \
    q4g_check_kernel(&FN<NT, 4>, NT, NAME "<" #NT ", 4>");                                          \
    q4g_check_kernel(&FN<NT, 8>, NT, NAME "<" #NT ", 8>");
    Q4_DEC_CHK_I8(q4k_dec_i8g128_entry, 64, "q4k_dec_i8g128")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_entry, 128, "q4k_dec_i8g128")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_entry, 256, "q4k_dec_i8g128")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_multi_entry, 64, "q4k_dec_i8g128_multi")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_multi_entry, 128, "q4k_dec_i8g128_multi")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_multi_entry, 256, "q4k_dec_i8g128_multi")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_swiglu_entry, 128, "q4k_dec_i8g128_swiglu")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_swiglu_entry, 256, "q4k_dec_i8g128_swiglu")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_swiglu_f32_entry, 128, "q4k_dec_i8g128_swiglu_f32")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_swiglu_f32_entry, 256, "q4k_dec_i8g128_swiglu_f32")
#undef Q4_DEC_CHK_I8
#if defined(Q4_GPU_CUDA)
    q4g_check_kernel(&q4k_dec_q4k_hw16_entry<64, 1, 1>, 64, "q4k_dec_q4k_hw16<64, 1, 1>");
    q4g_check_kernel(&q4k_dec_q4k_hw16_entry<128, 2, 1>, 128, "q4k_dec_q4k_hw16<128, 2, 1>");
    q4g_check_kernel(&q4k_dec_q4k_hw16_entry<128, 4, 1>, 128, "q4k_dec_q4k_hw16<128, 4, 1>");
    q4g_check_kernel(&q4k_dec_q4k_multi_hw16_entry<64, 1, 1>, 64, "q4k_dec_q4k_multi_hw16<64, 1, 1>");
    q4g_check_kernel(&q4k_dec_q4k_multi_hw16_entry<128, 2, 1>, 128, "q4k_dec_q4k_multi_hw16<128, 2, 1>");
    q4g_check_kernel(&q4k_dec_q4k_multi_hw16_entry<128, 4, 1>, 128, "q4k_dec_q4k_multi_hw16<128, 4, 1>");
    q4g_check_kernel(&q4k_dec_q5k_hw16_entry<64, 1, 1>, 64, "q4k_dec_q5k_hw16<64, 1, 1>");
    q4g_check_kernel(&q4k_dec_q5k_hw16_entry<128, 2, 1>, 128, "q4k_dec_q5k_hw16<128, 2, 1>");
    q4g_check_kernel(&q4k_dec_q5k_hw16_entry<128, 4, 1>, 128, "q4k_dec_q5k_hw16<128, 4, 1>");
    q4g_check_kernel(&q4k_dec_q5k_multi_hw16_entry<64, 1, 1>, 64, "q4k_dec_q5k_multi_hw16<64, 1, 1>");
    q4g_check_kernel(&q4k_dec_q5k_multi_hw16_entry<128, 2, 1>, 128, "q4k_dec_q5k_multi_hw16<128, 2, 1>");
    q4g_check_kernel(&q4k_dec_q5k_multi_hw16_entry<128, 4, 1>, 128, "q4k_dec_q5k_multi_hw16<128, 4, 1>");
#endif
}
