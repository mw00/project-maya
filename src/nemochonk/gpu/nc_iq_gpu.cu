// Project Maya - nemochonk
//
// Single-source CUDA / HIP / SYCL IQ and K-quant GPU kernels for NemoChonk.
// Block layouts and lattice tables come from third_party/ggml/ggml-common.h (MIT).
// Decoding uses exact int8x4 weights + __dp4a against block-32 Q8_0 activations (matching
// maya-ds4's exact dp4a scheme) with shared-memory codebook staging, grouped multi-token
// weight reuse, HIP RDNA3/3.5/4 BF16 WMMA prefill, and FP16 dequant for SYCL oneMKL/XMX.
#include "nc_iq_gpu.h"
#include "nc_gguf.h"

#include <mutex>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
#include <mma.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
[[maybe_unused]] __device__ __forceinline__ int nc_iq_dp4a_sm60(int a, int b, int c) {
    int r = c;
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b2, %2.b2, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b3, %2.b3, %0;"
        : "+r"(r) : "r"(a), "r"(b));
    return r;
}
[[maybe_unused]] __device__ __forceinline__ unsigned nc_iq_dp4a_sm60(unsigned a, unsigned b, unsigned c) {
    unsigned r = c;
    asm("vmad.u32.u32.u32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b1, %2.b1, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b2, %2.b2, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b3, %2.b3, %0;"
        : "+r"(r) : "r"(a), "r"(b));
    return r;
}
#define __dp4a(a, b, c) nc_iq_dp4a_sm60((a), (b), (c))
#endif
#endif

#if defined(MAYA_USE_SYCL)
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_SYCL
#elif defined(MAYA_USE_HIP)
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_HIP
#else
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#endif
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace nc {
namespace {

#define NC_IQ_CK(call)                                                                                 \
    do {                                                                                               \
        cudaError_t _e = (call);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            throw nc::error(std::string(#call " failed: ") + cudaGetErrorString(_e));                  \
        }                                                                                              \
    } while (0)

static inline int iq_grid_for(int n, int block) { return (n + block - 1) / block; }

// PR-4 Volta IQ kernel opt-ins. Each env var is read exactly once (function-local static, thread-safe
// initialization) so there is zero per-launch getenv overhead. All default OFF (legacy behavior):
//   MAYA_NC_IQ_VEC_UNPACK    vectorized Q3_K/Q4_K unpack loads in decode8 (R7, bit-identical math)
//   MAYA_NC_IQ_SMALL_T       (default ON, =0 off) grouped dp4a dispatch on actual T, not max_u cap (R4, bit-identical math):
//                            a decode step of 13+ rows has more than 128 expert groups, nearly all of one row
//   MAYA_NC_IQ_WMMA_DB       register-prefetched double-buffered CUDA WMMA grouped kernel (R2)
//   MAYA_NC_IQ_FAST_M1       (default OFF since 2026-12-20; =1 opt-in) dedicated m<=2 Q3_K/Q4_K grouped dp4a path
//   MAYA_NC_MOE_MARLIN       (default OFF opt-in; =1 enables) MARLIN-GEMV-DP4A repacked persistent grouped MoE (Q3_K/Q4_K)
static bool nc_iq_env_on(const char * name) {
    const char * v = std::getenv(name);
    if (!v || !*v) { return false; }
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "no") != 0;
}

static bool nc_iq_vec_unpack_enabled() {
    static const int on = nc_iq_env_on("MAYA_NC_IQ_VEC_UNPACK") ? 1 : 0;
    return on != 0;
}

static bool nc_iq_small_t_enabled() {
    static const bool on = [] {
        const char * v = std::getenv("MAYA_NC_IQ_SMALL_T");
        return v == nullptr || *v == '\0' || nc_iq_env_on("MAYA_NC_IQ_SMALL_T");
    }();
    return on;
}

static bool nc_iq_wmma_db_enabled() {
    static const int on = nc_iq_env_on("MAYA_NC_IQ_WMMA_DB") ? 1 : 0;
    return on != 0;
}

// MAYA_NC_IQ_FAST_M1: default OFF (unset/empty = off, flipped 2026-12-20 after a measured -20.6%
// regression at B=16 PP=3; see marlin-pp3-b16-spec.md SS1). "0"/"off"/"false"/"no" = legacy dispatch;
// any other non-empty value enables the fastm1 kernels.
static bool nc_iq_fast_m1_enabled() {
    static const int on = [] {
        const char * v = std::getenv("MAYA_NC_IQ_FAST_M1");
        if (!v || !*v) { return 0; }
        return nc_iq_env_on("MAYA_NC_IQ_FAST_M1") ? 1 : 0;
    }();
    return on != 0;
}

// MAYA_NC_MOE_MARLIN: default OFF (opt-in for safe A/B); any non-empty value except
// "0"/"off"/"false"/"no" enables the MARLIN-GEMV-DP4A backend wiring.
static bool nc_iq_marlin_enabled() {
    static const int on = nc_iq_env_on("MAYA_NC_MOE_MARLIN") ? 1 : 0;
    return on != 0;
}

// MAYA_NC_MOE_MARLIN_LOAD: default OFF; any non-empty value except "0"/"off"/"false"/"no"
// enables load-time MARLIN repack of VRAM-resident Q3_K/Q4_K experts (backend) plus the
// direct fast launch path over them. Independent of MAYA_NC_MOE_MARLIN: LOAD=1 alone turns
// on both repack and dispatch (single-knob A/B).
static bool nc_iq_marlin_load_enabled() {
    static const int on = nc_iq_env_on("MAYA_NC_MOE_MARLIN_LOAD") ? 1 : 0;
    return on != 0;
}

// MAYA_NC_DENSE_MARLIN: default OFF; any non-empty value except "0"/"off"/"false"/"no" enables
// the load-time dense MARLIN repack + MARLIN-DENSE-DP4A dispatch in the backend (nc_gpu_backend.cu).
// The nc_iq_gpu launchers below always attempt when called (like the MoE marlin-load ones);
// the env gate lives with the backend's layout decision so a repacked buffer is never produced
// unless every reader of that tensor is marlin-aware.
static bool nc_iq_dense_marlin_enabled() {
    static const int on = nc_iq_env_on("MAYA_NC_DENSE_MARLIN") ? 1 : 0;
    return on != 0;
}

// MAYA_NC_DENSE_MARLIN_WMMA: when MAYA_NC_DENSE_MARLIN is on, the fused FP16 WMMA dense
// kernel (5 <= T <= 16) is the default dispatch; an explicit value overrides ("0"/"off"/... = dp4a,
// any other non-empty value = WMMA, unset/empty = inherit MAYA_NC_DENSE_MARLIN).
static bool nc_iq_dense_marlin_wmma_enabled() {
    static const int on = [] {
        const char * v = std::getenv("MAYA_NC_DENSE_MARLIN_WMMA");
        if (!v || !*v) { return nc_iq_dense_marlin_enabled() ? 1 : 0; }
        return nc_iq_env_on("MAYA_NC_DENSE_MARLIN_WMMA") ? 1 : 0;
    }();
    return on != 0;
}

// MARLIN table-mode diagnostic (MAYA_NC_PP_TIMING=1 or MAYA_NC_MOE_MARLIN=1 enabled): per-call
// host-side outcome counters for launch_marlin_impl, printed every 512 calls. hit = the MARLIN
// kernel was enqueued (caller does NOT fall back); tbl/dir split table vs contiguous modes;
// repack = calls that enqueued a repack kernel (every table-mode call enqueues the persistent
// repack kernel; direct mode only when host-known dirty experts exist); pool_miss = ring/pool
// budget refusals; legacy_fb = pool_miss + other host fallbacks (the caller then runs the legacy
// grouped dispatch). Per-expert legacy handling INSIDE the table-mode kernel (ring overflow) is
// not host-visible and is not counted here. Zero cost when off: note() returns on the cached flag.
static bool nc_iq_marlin_diag_enabled() {
    static const int on = (nc_iq_env_on("MAYA_NC_MOE_MARLIN") || nc_iq_env_on("MAYA_NC_MOE_MARLIN_LOAD") ||
                           nc_iq_env_on("MAYA_NC_PP_TIMING")) ? 1 : 0;
    return on != 0;
}

enum MarlinDiagKind {
    MARLIN_DIAG_HIT_DIR = 0,
    MARLIN_DIAG_HIT_DIR_REPACK = 1,
    MARLIN_DIAG_HIT_TBL_REPACK = 2,
    MARLIN_DIAG_POOL_MISS = 3,
    MARLIN_DIAG_OTHER_FB = 4,
    MARLIN_DIAG_LOAD_HIT = 5,
    MARLIN_DIAG_WMMA_LOAD_HIT = 6,
};

struct MarlinDiag {
    uint64_t calls = 0;
    uint64_t hit = 0;
    uint64_t tbl = 0;
    uint64_t dir = 0;
    uint64_t repack = 0;
    uint64_t pool_miss = 0;
    uint64_t other_fb = 0;
    uint64_t load_hit = 0;
    uint64_t wmma_load_hit = 0;
};

static MarlinDiag g_marlin_diag;

static void marlin_diag_note(int kind) {
    if (!nc_iq_marlin_diag_enabled()) { return; }
    MarlinDiag & d = g_marlin_diag;
    ++d.calls;
    switch (kind) {
        case MARLIN_DIAG_HIT_DIR:        ++d.hit; ++d.dir; break;
        case MARLIN_DIAG_HIT_DIR_REPACK: ++d.hit; ++d.dir; ++d.repack; break;
        case MARLIN_DIAG_HIT_TBL_REPACK: ++d.hit; ++d.tbl; ++d.repack; break;
        case MARLIN_DIAG_POOL_MISS:      ++d.pool_miss; break;
        case MARLIN_DIAG_LOAD_HIT:       ++d.hit; ++d.load_hit; break;
        case MARLIN_DIAG_WMMA_LOAD_HIT:  ++d.hit; ++d.load_hit; ++d.wmma_load_hit; break;
        default:                         ++d.other_fb; break;
    }
    if ((d.calls % 512u) == 0u) {
        std::fprintf(stderr,
                     "[marlin-diag] calls=%llu hit=%llu tbl=%llu dir=%llu repack=%llu pool_miss=%llu legacy_fb=%llu load_hit=%llu wmma_load_hit=%llu\n",
                     (unsigned long long) d.calls, (unsigned long long) d.hit, (unsigned long long) d.tbl,
                     (unsigned long long) d.dir, (unsigned long long) d.repack,
                     (unsigned long long) d.pool_miss, (unsigned long long) (d.pool_miss + d.other_fb),
                     (unsigned long long) d.load_hit, (unsigned long long) d.wmma_load_hit);
        std::fflush(stderr);
    }
}

// Vec (R7) applies only to the two types whose qs words are contiguous 8 B chunks per lane.
static bool nc_iq_vec_type(uint32_t type) { return type == T_Q3_K || type == T_Q4_K; }

__device__ __forceinline__ float iq_load_f16(const uint8_t * p) {
    const uint16_t h = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
    return __half2float(*reinterpret_cast<const __half *>(&h));
}

__device__ __forceinline__ uint16_t iq_ld_u16(const uint8_t * p) {
    return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
}

__device__ __forceinline__ uint32_t iq_ld_u32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

// 7 sign bits -> 8 sign bits (bit 7 = parity), identical to ggml's ksigns_iq2xs.
__device__ __forceinline__ uint32_t iq_ksigns8(uint32_t v) {
    v &= 127u;
    return v | (((uint32_t) __popc(v) & 1u) << 7);
}

// Apply 4 sign bits (bits 0..3 of b) to 4 nonzero bytes in g (all grid bytes are in [1..62], so no carry).
__device__ __forceinline__ int32_t iq_sgn4(uint32_t g, uint32_t b) {
    const uint32_t lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return (int32_t) ((g ^ (lo * 255u)) + lo);
}

__device__ __forceinline__ float iq_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_down_sync(0xffffffffu, v, off); }
    return __shfl_sync(0xffffffffu, v, 0);
}

__device__ __forceinline__ float iq_clamped_relu2(float v) {
    const float tv = 16.0f * tanhf(v / 16.0f);
    const float rv = fmaxf(tv, 0.0f);
    return rv * rv;
}

__device__ __forceinline__ void iq_q4k_scale_min(const uint8_t * q, int j, int & d, int & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Per-type compile-time metadata (all 256-value super-blocks).
template <uint32_t TYPE>
struct IqTraits;

template <> struct IqTraits<T_IQ2_XXS> { static constexpr int B = 66;  static constexpr int TAB = 512;  static constexpr bool HAS_MIN = false; };
template <> struct IqTraits<T_IQ2_XS>  { static constexpr int B = 74;  static constexpr int TAB = 1024; static constexpr bool HAS_MIN = false; };
template <> struct IqTraits<T_IQ2_S>   { static constexpr int B = 82;  static constexpr int TAB = 2048; static constexpr bool HAS_MIN = false; };
template <> struct IqTraits<T_IQ3_XXS> { static constexpr int B = 98;  static constexpr int TAB = 256;  static constexpr bool HAS_MIN = false; };
template <> struct IqTraits<T_IQ3_S>   { static constexpr int B = 110; static constexpr int TAB = 512;  static constexpr bool HAS_MIN = false; };
template <> struct IqTraits<T_IQ4_XS>  { static constexpr int B = 136; static constexpr int TAB = 4;    static constexpr bool HAS_MIN = false; };
template <> struct IqTraits<T_Q2_K>    { static constexpr int B = 84;  static constexpr int TAB = 1;    static constexpr bool HAS_MIN = true;  };
template <> struct IqTraits<T_Q3_K>    { static constexpr int B = 110; static constexpr int TAB = 1;    static constexpr bool HAS_MIN = false; };
template <> struct IqTraits<T_Q4_K>    { static constexpr int B = 144; static constexpr int TAB = 1;    static constexpr bool HAS_MIN = true;  };
template <> struct IqTraits<T_Q6_K>    { static constexpr int B = 210; static constexpr int TAB = 1;    static constexpr bool HAS_MIN = false; };

__device__ __forceinline__ uint32_t iq_ldg_u32(const uint32_t * p) {
#if defined(MAYA_USE_SYCL)
    return *p;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint2 iq_ldg_u32x2(const uint64_t * p) {
#if defined(MAYA_USE_SYCL)
    const uint64_t v = *p;
    return make_uint2((uint32_t) v, (uint32_t) (v >> 32));
#else
    return __ldg(reinterpret_cast<const uint2 *>(p));
#endif
}

template <uint32_t TYPE, bool UseSmemTab>
__device__ __forceinline__ void iq_load_tab_nosync(uint32_t * s_tab) {
    if constexpr (!UseSmemTab || IqTraits<TYPE>::TAB <= 1) {
        (void) s_tab;
        return;
    } else if constexpr (TYPE == T_IQ2_XXS) {
        for (int i = (int) threadIdx.x; i < 256; i += (int) blockDim.x) {
            const uint2 v = iq_ldg_u32x2(&iq2xxs_grid[i]);
            s_tab[2 * i]     = v.x;
            s_tab[2 * i + 1] = v.y;
        }
    } else if constexpr (TYPE == T_IQ2_XS) {
        for (int i = (int) threadIdx.x; i < 512; i += (int) blockDim.x) {
            const uint2 v = iq_ldg_u32x2(&iq2xs_grid[i]);
            s_tab[2 * i]     = v.x;
            s_tab[2 * i + 1] = v.y;
        }
    } else if constexpr (TYPE == T_IQ2_S) {
        for (int i = (int) threadIdx.x; i < 1024; i += (int) blockDim.x) {
            const uint2 v = iq_ldg_u32x2(&iq2s_grid[i]);
            s_tab[2 * i]     = v.x;
            s_tab[2 * i + 1] = v.y;
        }
    } else if constexpr (TYPE == T_IQ3_XXS) {
        for (int i = (int) threadIdx.x; i < 256; i += (int) blockDim.x) { s_tab[i] = iq_ldg_u32(&iq3xxs_grid[i]); }
    } else if constexpr (TYPE == T_IQ3_S) {
        for (int i = (int) threadIdx.x; i < 512; i += (int) blockDim.x) { s_tab[i] = iq_ldg_u32(&iq3s_grid[i]); }
    } else if constexpr (TYPE == T_IQ4_XS) {
        if (threadIdx.x < 4) {
            const int b = 4 * (int) threadIdx.x;
            s_tab[threadIdx.x] = (uint32_t) (uint8_t) kvalues_iq4nl[b] |
                                 ((uint32_t) (uint8_t) kvalues_iq4nl[b + 1] << 8) |
                                 ((uint32_t) (uint8_t) kvalues_iq4nl[b + 2] << 16) |
                                 ((uint32_t) (uint8_t) kvalues_iq4nl[b + 3] << 24);
        }
    }
}

template <uint32_t TYPE, bool UseSmemTab>
__device__ __forceinline__ void iq_load_tab(uint32_t * s_tab) {
    if constexpr (!UseSmemTab || IqTraits<TYPE>::TAB <= 1) {
        (void) s_tab;
        return;
    }
    iq_load_tab_nosync<TYPE, UseSmemTab>(s_tab);
    __syncthreads();
}

// Warp-broadcast helper: lane 0 loads the per-superblock FP16 scale(s) once per warp.
template <uint32_t TYPE>
__device__ __forceinline__ float iq_warp_load_d(const uint8_t * __restrict__ blk, int lane) {
    float d0 = 0.0f;
    if (lane == 0) {
        if constexpr (TYPE == T_Q2_K)      { d0 = iq_load_f16(blk + 80); }
        else if constexpr (TYPE == T_Q3_K) { d0 = iq_load_f16(blk + 108); }
        else if constexpr (TYPE == T_Q6_K) { d0 = iq_load_f16(blk + 208); }
        else                               { d0 = iq_load_f16(blk); }
    }
    return __shfl_sync(0xffffffffu, d0, 0);
}

template <uint32_t TYPE>
__device__ __forceinline__ float iq_warp_load_dmin(const uint8_t * __restrict__ blk, int lane) {
    if constexpr (!IqTraits<TYPE>::HAS_MIN) {
        (void) blk; (void) lane;
        return 0.0f;
    } else {
        float m0 = 0.0f;
        if (lane == 0) {
            if constexpr (TYPE == T_Q2_K) { m0 = iq_load_f16(blk + 82); }
            else                          { m0 = iq_load_f16(blk + 2); }
        }
        return __shfl_sync(0xffffffffu, m0, 0);
    }
}

// Q4_K qs words for one lane (R7): Vec loads the 8 contiguous qs bytes as one aligned uint2.
// Split out so the grouped warp kernels can hoist sc/mn per ib (shuffle from l==0) and reuse this.
template <bool Vec>
__device__ __forceinline__ void iq_q4k_unpack8(const uint8_t * __restrict__ blk, int ib, int l,
                                               int32_t & wlo, int32_t & whi) {
    const uint8_t * qs = blk + 16 + 32 * (ib >> 1) + 8 * l;
    const int       sh = (ib & 1) ? 4 : 0;
    uint32_t u0 = 0u, u1 = 0u;
    bool vec_done = false;
    if constexpr (Vec) {
        if ((reinterpret_cast<size_t>(qs) & 7u) == 0u) {
            const uint2 qv = iq_ldg_u32x2(reinterpret_cast<const uint64_t *>(qs));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                u0 |= ((uint32_t) (((qv.x >> (8 * j)) & 255u) >> sh) & 15u) << (8 * j);
                u1 |= ((uint32_t) (((qv.y >> (8 * j)) & 255u) >> sh) & 15u) << (8 * j);
            }
            vec_done = true;
        }
    }
    if (!vec_done) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            u0 |= ((uint32_t) ((qs[j]     >> sh) & 15u)) << (8 * j);
            u1 |= ((uint32_t) ((qs[j + 4] >> sh) & 15u)) << (8 * j);
        }
    }
    wlo = (int32_t) u0;
    whi = (int32_t) u1;
}

// Decode 8 consecutive weights (sub-block ib in 0..7, group l in 0..3 -> elements 32*ib + 8*l .. +7)
// into two packed int8x4 words (wlo, whi), float scale db, and optional subtracted min_v (0 for IQ/Q3_K/Q6_K).
// Exact weight value j is: db * (float)((int8_t)w[j]) - min_v.
// Vec=true (R7, MAYA_NC_IQ_VEC_UNPACK): Q3_K/Q4_K qs (and Q3_K hm) are 8 contiguous bytes per lane, so one
// aligned uint2 load replaces 8 scalar byte loads. 8 B super-block strides (110/144 B) do not guarantee
// 8 B alignment for every row/block, so the vector path is taken only when the lane pointer is 8 B aligned
// (uniform per super-block); otherwise the scalar loop runs. Math is bit-identical either way.
template <uint32_t TYPE, bool UseSmemTab = true, bool Vec = false>
__device__ __forceinline__ void iq_decode8_d(const uint8_t * __restrict__ blk, const uint32_t * __restrict__ s_tab,
                                             float d_raw, float dmin_raw,
                                             int ib, int l, int32_t & wlo, int32_t & whi, float & db, float & min_v) {
    min_v = 0.0f;
    if constexpr (TYPE == T_IQ2_XXS) {
        const float     d   = d_raw * 0.125f;
        const uint8_t * g   = blk + 2 + 8 * ib;
        const uint32_t  aux = iq_ld_u32(g + 4);
        db = d * (float) (2 * (int) (aux >> 28) + 1);
        const uint32_t idx = g[l];
        uint32_t glo, ghi;
        if constexpr (UseSmemTab) {
            glo = s_tab[2u * idx];
            ghi = s_tab[2u * idx + 1u];
        } else {
            const uint2 gv = iq_ldg_u32x2(&iq2xxs_grid[idx]);
            glo = gv.x; ghi = gv.y;
        }
        const uint32_t sgn = iq_ksigns8(aux >> (7 * l));
        wlo = iq_sgn4(glo, sgn);
        whi = iq_sgn4(ghi, sgn >> 4);
    } else if constexpr (TYPE == T_IQ2_XS) {
        const float    d  = d_raw * 0.125f;
        const uint32_t sc = blk[66 + ib];
        const int      s  = (l & 2) ? (int) (sc >> 4) : (int) (sc & 15u);
        db = d * (float) (2 * s + 1);
        const uint32_t v   = iq_ld_u16(blk + 2 + 2 * (4 * ib + l));
        const uint32_t idx = v & 511u;
        uint32_t glo, ghi;
        if constexpr (UseSmemTab) {
            glo = s_tab[2u * idx];
            ghi = s_tab[2u * idx + 1u];
        } else {
            const uint2 gv = iq_ldg_u32x2(&iq2xs_grid[idx]);
            glo = gv.x; ghi = gv.y;
        }
        const uint32_t sgn = iq_ksigns8(v >> 9);
        wlo = iq_sgn4(glo, sgn);
        whi = iq_sgn4(ghi, sgn >> 4);
    } else if constexpr (TYPE == T_IQ2_S) {
        const float    d  = d_raw * 0.125f;
        const uint32_t sc = blk[74 + ib];
        const int      s  = (l & 2) ? (int) (sc >> 4) : (int) (sc & 15u);
        db = d * (float) (2 * s + 1);
        const uint32_t idx = (uint32_t) blk[2 + 4 * ib + l] | (((uint32_t) blk[66 + ib] << (8 - 2 * l)) & 0x300u);
        uint32_t glo, ghi;
        if constexpr (UseSmemTab) {
            glo = s_tab[2u * idx];
            ghi = s_tab[2u * idx + 1u];
        } else {
            const uint2 gv = iq_ldg_u32x2(&iq2s_grid[idx]);
            glo = gv.x; ghi = gv.y;
        }
        const uint32_t sgn = blk[34 + 4 * ib + l];
        wlo = iq_sgn4(glo, sgn);
        whi = iq_sgn4(ghi, sgn >> 4);
    } else if constexpr (TYPE == T_IQ3_XXS) {
        const float    d   = d_raw * 0.25f;
        const uint32_t aux = iq_ld_u32(blk + 66 + 4 * ib);
        db = d * (float) (2 * (int) (aux >> 28) + 1);
        const uint32_t sgn = iq_ksigns8(aux >> (7 * l));
        const uint32_t i0  = blk[2 + 8 * ib + 2 * l];
        const uint32_t i1  = blk[2 + 8 * ib + 2 * l + 1];
        const uint32_t g0  = UseSmemTab ? s_tab[i0] : iq_ldg_u32(&iq3xxs_grid[i0]);
        const uint32_t g1  = UseSmemTab ? s_tab[i1] : iq_ldg_u32(&iq3xxs_grid[i1]);
        wlo = iq_sgn4(g0, sgn);
        whi = iq_sgn4(g1, sgn >> 4);
    } else if constexpr (TYPE == T_IQ3_S) {
        const uint32_t sc  = blk[106 + (ib >> 1)];
        const int      s   = (ib & 1) ? (int) (sc >> 4) : (int) (sc & 15u);
        db = d_raw * (float) (1 + 2 * s);
        const uint32_t q2  = iq_ld_u16(blk + 2 + 8 * ib + 2 * l);
        const uint32_t hb  = blk[66 + ib];
        const uint32_t sgn = blk[74 + 4 * ib + l];
        const uint32_t i0  = (q2 & 255u) | ((hb << (8 - 2 * l)) & 256u);
        const uint32_t i1  = (q2 >> 8)   | ((hb << (7 - 2 * l)) & 256u);
        const uint32_t g0  = UseSmemTab ? s_tab[i0] : iq_ldg_u32(&iq3s_grid[i0]);
        const uint32_t g1  = UseSmemTab ? s_tab[i1] : iq_ldg_u32(&iq3s_grid[i1]);
        wlo = iq_sgn4(g0, sgn);
        whi = iq_sgn4(g1, sgn >> 4);
    } else if constexpr (TYPE == T_IQ4_XS) {
        const uint32_t shi = iq_ld_u16(blk + 2);
        const int      ls  = (int) (((blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) | (((shi >> (2 * ib)) & 3u) << 4));
        db = d_raw * (float) (ls - 32);
        const uint8_t * q   = blk + 8 + 16 * ib + (l & 1) * 8;
        const int       sh  = (l & 2) ? 4 : 0;
        uint32_t u0 = 0u, u1 = 0u;
        if constexpr (UseSmemTab) {
            const uint8_t * lut = reinterpret_cast<const uint8_t *>(s_tab);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                u0 |= (uint32_t) lut[(q[j]     >> sh) & 15u] << (8 * j);
                u1 |= (uint32_t) lut[(q[j + 4] >> sh) & 15u] << (8 * j);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                u0 |= (uint32_t) (uint8_t) kvalues_iq4nl[(q[j]     >> sh) & 15u] << (8 * j);
                u1 |= (uint32_t) (uint8_t) kvalues_iq4nl[(q[j + 4] >> sh) & 15u] << (8 * j);
            }
        }
        wlo = (int32_t) u0;
        whi = (int32_t) u1;
    } else if constexpr (TYPE == T_Q2_K) {
        const int      hf   = ib >> 2;
        const int      qt   = ib & 3;
        const uint8_t  sc   = blk[8 * hf + 2 * qt + (l >> 1)];
        db    = d_raw    * (float) (sc & 15u);
        min_v = dmin_raw * (float) (sc >> 4);
        const uint8_t * qs  = blk + 16 + 32 * hf + 8 * l;
        const int       sh  = 2 * qt;
        uint32_t u0 = 0u, u1 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            u0 |= ((uint32_t) ((qs[j]     >> sh) & 3u)) << (8 * j);
            u1 |= ((uint32_t) ((qs[j + 4] >> sh) & 3u)) << (8 * j);
        }
        wlo = (int32_t) u0;
        whi = (int32_t) u1;
    } else if constexpr (TYPE == T_Q3_K) {
        const int   hf = ib >> 2;
        const int   qt = ib & 3;
        const int   is = 8 * hf + 2 * qt + (l >> 1);
        const int   lo = (is < 8) ? (int) (blk[96 + is] & 15u) : (int) (blk[96 + is - 8] >> 4);
        const int   hi = (int) ((blk[96 + 8 + (is & 3)] >> (2 * (is >> 2))) & 3u);
        db = d_raw * (float) ((lo | (hi << 4)) - 32);
        const uint8_t * qs   = blk + 32 + 32 * hf + 8 * l;
        const uint8_t * hm   = blk + 8 * l;
        const int       qsh  = 2 * qt;
        const uint8_t   hbit = (uint8_t) (1u << (4 * hf + qt));
        uint32_t u0 = 0u, u1 = 0u;
        bool vec_done = false;
        if constexpr (Vec) {
            if ((reinterpret_cast<size_t>(qs) & 7u) == 0u) {  // qs/hm offsets are multiples of 8 from blk
                const uint2 qv = iq_ldg_u32x2(reinterpret_cast<const uint64_t *>(qs));
                const uint2 hv = iq_ldg_u32x2(reinterpret_cast<const uint64_t *>(hm));
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t qb0 = (qv.x >> (8 * j)) & 255u;
                    const uint32_t qb1 = (qv.y >> (8 * j)) & 255u;
                    const uint32_t mb0 = (hv.x >> (8 * j)) & 255u;
                    const uint32_t mb1 = (hv.y >> (8 * j)) & 255u;
                    const int8_t v0 = (int8_t) ((int) ((qb0 >> qsh) & 3u) - ((mb0 & hbit) ? 0 : 4));
                    const int8_t v1 = (int8_t) ((int) ((qb1 >> qsh) & 3u) - ((mb1 & hbit) ? 0 : 4));
                    u0 |= ((uint32_t) (uint8_t) v0) << (8 * j);
                    u1 |= ((uint32_t) (uint8_t) v1) << (8 * j);
                }
                vec_done = true;
            }
        }
        if (!vec_done) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int8_t v0 = (int8_t) (((qs[j]     >> qsh) & 3) - ((hm[j]     & hbit) ? 0 : 4));
                const int8_t v1 = (int8_t) (((qs[j + 4] >> qsh) & 3) - ((hm[j + 4] & hbit) ? 0 : 4));
                u0 |= ((uint32_t) (uint8_t) v0) << (8 * j);
                u1 |= ((uint32_t) (uint8_t) v1) << (8 * j);
            }
        }
        wlo = (int32_t) u0;
        whi = (int32_t) u1;
    } else if constexpr (TYPE == T_Q4_K) {
        int sc = 0, mn = 0;
        iq_q4k_scale_min(blk + 4, ib, sc, mn);
        db    = d_raw    * (float) sc;
        min_v = dmin_raw * (float) mn;
        iq_q4k_unpack8<Vec>(blk, ib, l, wlo, whi);
    } else if constexpr (TYPE == T_Q6_K) {
        const int   hf = ib >> 2;
        const int   qt = ib & 3;
        const int   sc = (int) (int8_t) blk[192 + 8 * hf + 2 * qt + (l >> 1)];
        db = d_raw * (float) sc;
        const uint8_t * ql    = blk + 64 * hf + 32 * (qt & 1) + 8 * l;
        const uint8_t * qh    = blk + 128 + 32 * hf + 8 * l;
        const int       ql_sh = (qt & 2) ? 4 : 0;
        const int       qh_sh = 2 * qt;
        uint32_t u0 = 0u, u1 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int8_t v0 = (int8_t) ((((ql[j]     >> ql_sh) & 15) | (((qh[j]     >> qh_sh) & 3) << 4)) - 32);
            const int8_t v1 = (int8_t) ((((ql[j + 4] >> ql_sh) & 15) | (((qh[j + 4] >> qh_sh) & 3) << 4)) - 32);
            u0 |= ((uint32_t) (uint8_t) v0) << (8 * j);
            u1 |= ((uint32_t) (uint8_t) v1) << (8 * j);
        }
        wlo = (int32_t) u0;
        whi = (int32_t) u1;
    }
    (void) s_tab; (void) dmin_raw;
}

template <uint32_t TYPE, bool UseSmemTab = true, bool Vec = false>
__device__ __forceinline__ void iq_decode8(const uint8_t * __restrict__ blk, const uint32_t * __restrict__ s_tab,
                                           int ib, int l, int32_t & wlo, int32_t & whi, float & db, float & min_v) {
    float d_raw = 0.0f, dmin_raw = 0.0f;
    if constexpr (TYPE == T_Q2_K)      { d_raw = iq_load_f16(blk + 80); dmin_raw = iq_load_f16(blk + 82); }
    else if constexpr (TYPE == T_Q3_K) { d_raw = iq_load_f16(blk + 108); }
    else if constexpr (TYPE == T_Q4_K) { d_raw = iq_load_f16(blk);      dmin_raw = iq_load_f16(blk + 2); }
    else if constexpr (TYPE == T_Q6_K) { d_raw = iq_load_f16(blk + 208); }
    else                               { d_raw = iq_load_f16(blk); }
    iq_decode8_d<TYPE, UseSmemTab, Vec>(blk, s_tab, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
}

// Warp-mapped variant (lane = ib*4 + l, ib = lane>>2, l = lane&3; every lane converged at the call):
// with Vec, Q4_K sc/mn depend only on ib, so lane l==0 computes them once and __shfl_sync broadcasts
// to the other three lanes of the same ib instead of each lane re-decoding 2-4 scale bytes (R7).
template <uint32_t TYPE, bool UseSmemTab, bool Vec>
__device__ __forceinline__ void iq_decode8_warp_d(const uint8_t * __restrict__ blk, const uint32_t * __restrict__ s_tab,
                                                  float d_raw, float dmin_raw, int ib, int l,
                                                  int32_t & wlo, int32_t & whi, float & db, float & min_v) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if constexpr (Vec && TYPE == T_Q4_K) {
        int sc = 0, mn = 0;
        if (l == 0) { iq_q4k_scale_min(blk + 4, ib, sc, mn); }
        sc = __shfl_sync(0xffffffffu, sc, ib * 4);
        mn = __shfl_sync(0xffffffffu, mn, ib * 4);
        db    = d_raw    * (float) sc;
        min_v = dmin_raw * (float) mn;
        iq_q4k_unpack8<true>(blk, ib, l, wlo, whi);
        (void) s_tab;
        return;
    }
#endif
    iq_decode8_d<TYPE, UseSmemTab, Vec>(blk, s_tab, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
}

template <bool HAS_MIN>
__device__ __forceinline__ float iq_dot8_dp4a(int32_t wlo, int32_t whi, float db, float min_v,
                                              int32_t xlo, int32_t xhi, float xsc) {
    int32_t dp = __dp4a(wlo, xlo, 0);
    dp         = __dp4a(whi, xhi, dp);
    float res  = (db * xsc) * (float) dp;
    if constexpr (HAS_MIN) {
        int32_t xs = __dp4a(0x01010101, xlo, 0);
        xs         = __dp4a(0x01010101, xhi, xs);
        res -= (min_v * xsc) * (float) xs;
    }
    return res;
}

// ================================================================================================
// 1. Decode / verify-window MoE kernels (T = 1..8) — LDS codebook + RP=2 on up (no ds_bpermute)
// ================================================================================================

template <uint32_t TYPE, int TAB_WORDS, bool Vec = false>
__global__ void moe_up_iq_dp4a_kernel(const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
                                      uint64_t expert_stride, int n_in, int n_out,
                                      const int32_t * __restrict__ ids, int k,
                                      const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                      float * __restrict__ y) {
    const int slot = (int) blockIdx.y;
    const int t    = (int) blockIdx.z;
    if (slot >= k) { return; }

    const int32_t   eid      = ids[(size_t) t * (size_t) k + (size_t) slot];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    constexpr int  RP = 1;
    constexpr bool USE_SMEM = false;
    const uint32_t * s_tab = nullptr;
#else
    constexpr int  RP = 2;  // 2 passes x 8 warps = 16 rows/block (halves LDS codebook copy overhead, zero extra LDS)
    constexpr bool USE_SMEM = true;
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE, true>(s_tab);
#endif

    const int       warp   = (int) threadIdx.x >> 5;
    const int       lane   = (int) threadIdx.x & 31;
    const int       nb     = n_in >> 8;
    const int       ib     = lane >> 2;
    const int       l      = lane & 3;
    const size_t    rb     = (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int32_t * xqt    = reinterpret_cast<const int32_t *>(xq + (size_t) t * (size_t) n_in);
    const float *   xdt    = xd + (size_t) t * (size_t) (n_in >> 5);
    const size_t    y_base = ((size_t) t * (size_t) k + (size_t) slot) * (size_t) n_out;

    #pragma unroll
    for (int p = 0; p < RP; ++p) {
        const int row = ((int) blockIdx.x * RP + p) * 8 + warp;
        if (row >= n_out) { break; }
        const uint8_t * r = exp_base + (size_t) row * rb;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
            const float     d_raw    = iq_warp_load_d<TYPE>(blk, lane);
            const float     dmin_raw = iq_warp_load_dmin<TYPE>(blk, lane);
            int32_t wlo = 0, whi = 0;
            float   db = 0.0f, min_v = 0.0f;
            iq_decode8_warp_d<TYPE, USE_SMEM, Vec>(blk, s_tab, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
            const int     bi  = b * 8 + ib;
            const int32_t xlo = __ldg(&xqt[(size_t) bi * 8u + (size_t) (2 * l)]);
            const int32_t xhi = __ldg(&xqt[(size_t) bi * 8u + (size_t) (2 * l + 1)]);
            const float   xsc = __ldg(&xdt[bi]);
            acc += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xlo, xhi, xsc);
        }
        acc = iq_warp_sum(acc);
        if (lane == 0) {
            y[y_base + (size_t) row] = iq_clamped_relu2(acc);
        }
    }
}

template <uint32_t TYPE, int TAB_WORDS, bool Vec = false>
__global__ void moe_down_slot_iq_dp4a_kernel(const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
                                             uint64_t expert_stride, int n_in, int n_out,
                                             const int32_t * __restrict__ ids, const float * __restrict__ wts, int k,
                                             const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                             float * __restrict__ slot_out) {
    const int slot = (int) blockIdx.y;
    const int t    = (int) blockIdx.z;
    if (slot >= k) { return; }

    const size_t    pair     = (size_t) t * (size_t) k + (size_t) slot;
    const int32_t   eid      = ids[pair];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    constexpr int  RP = 1;
    constexpr bool USE_SMEM = false;
    const uint32_t * s_tab = nullptr;
#else
    constexpr int  RP = 2;
    constexpr bool USE_SMEM = true;
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE, true>(s_tab);
#endif

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const float     wt  = wts[pair];
    const int       nb  = n_in >> 8;
    const int       ib  = lane >> 2;
    const int       l   = lane & 3;
    const size_t    rb  = (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int32_t * xqp = reinterpret_cast<const int32_t *>(xq + pair * (size_t) n_in);
    const float *   xdp = xd + pair * (size_t) (n_in >> 5);

    #pragma unroll
    for (int p = 0; p < RP; ++p) {
        const int row = ((int) blockIdx.x * RP + p) * 8 + warp;
        if (row >= n_out) { break; }
        const uint8_t * r = exp_base + (size_t) row * rb;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
            const float     d_raw    = iq_warp_load_d<TYPE>(blk, lane);
            const float     dmin_raw = iq_warp_load_dmin<TYPE>(blk, lane);
            int32_t wlo = 0, whi = 0;
            float   db = 0.0f, min_v = 0.0f;
            iq_decode8_warp_d<TYPE, USE_SMEM, Vec>(blk, s_tab, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
            const int     bi  = b * 8 + ib;
            const int32_t xlo = __ldg(&xqp[(size_t) bi * 8u + (size_t) (2 * l)]);
            const int32_t xhi = __ldg(&xqp[(size_t) bi * 8u + (size_t) (2 * l + 1)]);
            const float   xsc = __ldg(&xdp[bi]);
            acc += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xlo, xhi, xsc);
        }
        acc = iq_warp_sum(acc);
        if (lane == 0) {
            slot_out[pair * (size_t) n_out + (size_t) row] = wt * acc;
        }
    }
}

// ================================================================================================
// 2. Grouped multi-token MoE kernels (dp4a, T >= 2 up to C = 2048/4096) — LDS codebook + RP=2 on up
// ================================================================================================

template <uint32_t TYPE, int CM, bool UseSmemTab = true, bool Vec = false>
__device__ __forceinline__ void iq_moe_up_chunk(const uint8_t * __restrict__ r, const uint32_t * __restrict__ s_tab,
                                                int nb, int row, int n_out, int k,
                                                const int32_t * __restrict__ sorted_pairs, int c0, int m,
                                                int ib, int l, int lane, int n_in,
                                                const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                float * __restrict__ y, bool wave_local) {
    int32_t pairs[CM];
    int32_t toks[CM];
    float   acc[CM];
    #pragma unroll
    for (int c = 0; c < CM; ++c) {
        const int32_t pr = (c < m) ? sorted_pairs[c0 + c] : 0;
        pairs[c] = pr;
        toks[c]  = (c < m) ? (pr / k) : 0;
        acc[c]   = 0.0f;
    }
    const int32_t * xq_i32 = reinterpret_cast<const int32_t *>(xq);
    const size_t    xq_st  = (size_t) (n_in >> 2);
    const size_t    xd_st  = (size_t) (n_in >> 5);
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
        const float     d_raw    = iq_warp_load_d<TYPE>(blk, lane);
        const float     dmin_raw = iq_warp_load_dmin<TYPE>(blk, lane);
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8_warp_d<TYPE, UseSmemTab, Vec>(blk, s_tab, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
        const int    bi    = b * 8 + ib;
        const size_t q_off = (size_t) bi * 8u + (size_t) (2 * l);
        #pragma unroll
        for (int c = 0; c < CM; ++c) {
            if (c < m) {
                const int32_t * xqt = xq_i32 + (size_t) toks[c] * xq_st;
                const float *   xdt = xd + (size_t) toks[c] * xd_st;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
                const int2      x2  = __ldg(reinterpret_cast<const int2 *>(&xqt[q_off]));
                const int32_t   xlo = x2.x;
                const int32_t   xhi = x2.y;
#else
                const int32_t   xlo = __ldg(&xqt[q_off]);
                const int32_t   xhi = __ldg(&xqt[q_off + 1u]);
#endif
                const float     xsc = __ldg(&xdt[bi]);
                acc[c] += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xlo, xhi, xsc);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < CM; ++c) {
        if (c < m) {
            const float v = iq_warp_sum(acc[c]);
            if (lane == 0) {
                const size_t out_idx = wave_local ? (size_t) (c0 + c) : (size_t) pairs[c];
                y[out_idx * (size_t) n_out + (size_t) row] = iq_clamped_relu2(v);
            }
        }
    }
}

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
// Ultra-lean T=1 (max_u <= 16) CUDA grouped IQ up kernel: zero CM>1 register arrays, zero SMEM, 100% occupancy.
template <uint32_t TYPE, bool Vec = false>
__global__ void moe_up_iq_grouped_dp4a_t1_kernel(const uint8_t * __restrict__ W,
                                                 const uint8_t * const * __restrict__ table,
                                                 uint64_t expert_stride, int n_in, int n_out, int k,
                                                 const int32_t * __restrict__ uniq_eids,
                                                 const int32_t * __restrict__ exp_off,
                                                 const int32_t * __restrict__ sorted_pairs,
                                                 const int32_t * __restrict__ d_n_uniq,
                                                 const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                 float * __restrict__ y, bool wave_local) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * 8 + warp;
    if (row >= n_out) { return; }

    const int    nb = n_in >> 8;
    const int    ib = lane >> 2;
    const int    l  = lane & 3;
    const size_t rb = (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const uint8_t * r = exp_base + (size_t) row * rb;
    const int p0 = exp_off[u];
    const int p1 = exp_off[u + 1];

    for (int c0 = p0; c0 < p1; ++c0) {
        iq_moe_up_chunk<TYPE, 1, false, Vec>(r, nullptr, nb, row, n_out, k, sorted_pairs, c0, 1, ib, l, lane, n_in, xq, xd, y, wave_local);
    }
}

// Low-register, zero-SMEM CUDA grouped IQ up kernel for MTP verify (T = 2..8):
// uses CM<=2 with __launch_bounds__(256, 4) (<=64 regs, 50-67% occupancy) instead of CM=4/16 register bloat.
template <uint32_t TYPE, bool Vec = false>
__global__ __launch_bounds__(256, 4) void moe_up_iq_grouped_dp4a_small_kernel(
                                                    const uint8_t * __restrict__ W,
                                                    const uint8_t * const * __restrict__ table,
                                                    uint64_t expert_stride, int n_in, int n_out, int k,
                                                    const int32_t * __restrict__ uniq_eids,
                                                    const int32_t * __restrict__ exp_off,
                                                    const int32_t * __restrict__ sorted_pairs,
                                                    const int32_t * __restrict__ d_n_uniq,
                                                    const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                    float * __restrict__ y, bool wave_local) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * 8 + warp;
    if (row >= n_out) { return; }

    const int    nb = n_in >> 8;
    const int    ib = lane >> 2;
    const int    l  = lane & 3;
    const size_t rb = (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const uint8_t * r = exp_base + (size_t) row * rb;
    const int p0 = exp_off[u];
    const int p1 = exp_off[u + 1];

    for (int c0 = p0; c0 < p1; ) {
        const int rem = p1 - c0;
        if (rem >= 3) {
            const int m = (rem < 4) ? rem : 4;
            iq_moe_up_chunk<TYPE, 4, false, Vec>(r, nullptr, nb, row, n_out, k, sorted_pairs, c0, m, ib, l, lane, n_in, xq, xd, y, wave_local);
            c0 += m;
        } else if (rem == 2) {
            iq_moe_up_chunk<TYPE, 2, false, Vec>(r, nullptr, nb, row, n_out, k, sorted_pairs, c0, 2, ib, l, lane, n_in, xq, xd, y, wave_local);
            c0 += 2;
        } else {
            iq_moe_up_chunk<TYPE, 1, false, Vec>(r, nullptr, nb, row, n_out, k, sorted_pairs, c0, 1, ib, l, lane, n_in, xq, xd, y, wave_local);
            c0 += 1;
        }
    }
}
#endif

template <uint32_t TYPE, int TAB_WORDS, bool Vec = false>
__global__ void moe_up_iq_grouped_dp4a_kernel(const uint8_t * __restrict__ W,
                                              const uint8_t * const * __restrict__ table,
                                              uint64_t expert_stride, int n_in, int n_out, int k,
                                              const int32_t * __restrict__ uniq_eids,
                                              const int32_t * __restrict__ exp_off,
                                              const int32_t * __restrict__ sorted_pairs,
                                              const int32_t * __restrict__ d_n_uniq,
                                              const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                              float * __restrict__ y, bool wave_local) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    constexpr int  RP = 1;
    constexpr bool USE_SMEM = false;
    const uint32_t * s_tab = nullptr;
#else
    constexpr int  RP = 2;
    constexpr bool USE_SMEM = true;
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE, true>(s_tab);
#endif

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int nb   = n_in >> 8;
    const int ib   = lane >> 2;
    const int l    = lane & 3;
    const size_t rb = (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int p0   = exp_off[u];
    const int p1   = exp_off[u + 1];

    #pragma unroll
    for (int p = 0; p < RP; ++p) {
        const int row = ((int) blockIdx.x * RP + p) * 8 + warp;
        if (row >= n_out) { break; }
        const uint8_t * r = exp_base + (size_t) row * rb;
        for (int c0 = p0; c0 < p1; c0 += 16) {
            const int m = (p1 - c0 < 16) ? (p1 - c0) : 16;
            if (m == 1) {
                iq_moe_up_chunk<TYPE, 1, USE_SMEM, Vec>(r, s_tab, nb, row, n_out, k, sorted_pairs, c0, m, ib, l, lane, n_in, xq, xd, y, wave_local);
            } else if (m == 2) {
                iq_moe_up_chunk<TYPE, 2, USE_SMEM, Vec>(r, s_tab, nb, row, n_out, k, sorted_pairs, c0, m, ib, l, lane, n_in, xq, xd, y, wave_local);
            } else if (m <= 4) {
                iq_moe_up_chunk<TYPE, 4, USE_SMEM, Vec>(r, s_tab, nb, row, n_out, k, sorted_pairs, c0, m, ib, l, lane, n_in, xq, xd, y, wave_local);
            } else if (m <= 8) {
                iq_moe_up_chunk<TYPE, 8, USE_SMEM, Vec>(r, s_tab, nb, row, n_out, k, sorted_pairs, c0, m, ib, l, lane, n_in, xq, xd, y, wave_local);
            } else {
                iq_moe_up_chunk<TYPE, 16, USE_SMEM, Vec>(r, s_tab, nb, row, n_out, k, sorted_pairs, c0, m, ib, l, lane, n_in, xq, xd, y, wave_local);
            }
        }
    }
}

template <uint32_t TYPE, int CM, bool UseSmemTab = true, bool Vec = false>
__device__ __forceinline__ void iq_moe_down_chunk(const uint8_t * __restrict__ r, const uint32_t * __restrict__ s_tab,
                                                  int nb, int row, int n_out,
                                                  const int32_t * __restrict__ sorted_pairs,
                                                  const float * __restrict__ wts, int c0, int m,
                                                  int ib, int l, int lane, int n_in,
                                                  const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                  float * __restrict__ slot_out, bool wave_local) {
    int32_t pairs[CM];
    float   w_arr[CM];
    float   acc[CM];
    #pragma unroll
    for (int c = 0; c < CM; ++c) {
        const int32_t pr = (c < m) ? sorted_pairs[c0 + c] : 0;
        pairs[c] = pr;
        w_arr[c] = (c < m) ? wts[pr] : 0.0f;
        acc[c]   = 0.0f;
    }
    const int32_t * xq_i32 = reinterpret_cast<const int32_t *>(xq);
    const size_t    xq_st  = (size_t) (n_in >> 2);
    const size_t    xd_st  = (size_t) (n_in >> 5);
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
        const float     d_raw    = iq_warp_load_d<TYPE>(blk, lane);
        const float     dmin_raw = iq_warp_load_dmin<TYPE>(blk, lane);
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8_warp_d<TYPE, UseSmemTab, Vec>(blk, s_tab, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
        const int    bi    = b * 8 + ib;
        const size_t q_off = (size_t) bi * 8u + (size_t) (2 * l);
        #pragma unroll
        for (int c = 0; c < CM; ++c) {
            if (c < m) {
                const size_t    in_idx = wave_local ? (size_t) (c0 + c) : (size_t) pairs[c];
                const int32_t * xqp    = xq_i32 + in_idx * xq_st;
                const float *   xdp    = xd + in_idx * xd_st;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
                const int2      x2     = __ldg(reinterpret_cast<const int2 *>(&xqp[q_off]));
                const int32_t   xlo    = x2.x;
                const int32_t   xhi    = x2.y;
#else
                const int32_t   xlo    = __ldg(&xqp[q_off]);
                const int32_t   xhi    = __ldg(&xqp[q_off + 1u]);
#endif
                const float     xsc    = __ldg(&xdp[bi]);
                acc[c] += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xlo, xhi, xsc);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < CM; ++c) {
        if (c < m) {
            const float v = iq_warp_sum(acc[c]);
            if (lane == 0) {
                slot_out[(size_t) pairs[c] * (size_t) n_out + (size_t) row] = w_arr[c] * v;
            }
        }
    }
}

// ================================================================================================
// 2b. FAST_M1 scalar m<=2 points (CUDA Q3_K/Q4_K only): same decode/dot/warp-sum math as
// iq_moe_up_chunk/iq_moe_down_chunk with CM=1/2, but scalar accs (no register arrays), the token's
// xq/xd row pointers hoisted out of the block loop, one aligned int2 xq load per block, and Vec=true
// decode (uint2 qs loads; Q4_K sc/mn lane-0 shuffle hoist). Bit-identical: per-block accumulation
// order and every arithmetic op match the chunk versions exactly. The launcher gates on 8 B-aligned
// xq (row stride is a multiple of 256 B, q_off a multiple of 8 B), so the int2 load is always aligned.
template <uint32_t TYPE>
__device__ __forceinline__ void iq_moe_up_fastm1_m1(const uint8_t * __restrict__ r, int nb, int row, int n_out,
                                                     int k, const int32_t * __restrict__ sorted_pairs, int c0,
                                                     int ib, int l, int lane, int n_in,
                                                     const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                     float * __restrict__ y, bool wave_local) {
    const int32_t pr  = sorted_pairs[c0];
    const int32_t tok = pr / k;
    const int32_t * xqt = reinterpret_cast<const int32_t *>(xq) + (size_t) tok * (size_t) (n_in >> 2);
    const float *   xdt = xd + (size_t) tok * (size_t) (n_in >> 5);
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
        const float     d_raw    = iq_warp_load_d<TYPE>(blk, lane);
        const float     dmin_raw = iq_warp_load_dmin<TYPE>(blk, lane);
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8_warp_d<TYPE, false, true>(blk, nullptr, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
        const int     bi    = b * 8 + ib;
        const size_t  q_off = (size_t) bi * 8u + (size_t) (2 * l);
        const int2    xv    = __ldg(reinterpret_cast<const int2 *>(xqt + q_off));
        const float   xsc   = __ldg(&xdt[bi]);
        acc += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xv.x, xv.y, xsc);
    }
    const float v = iq_warp_sum(acc);
    if (lane == 0) {
        const size_t out_idx = wave_local ? (size_t) c0 : (size_t) pr;
        y[out_idx * (size_t) n_out + (size_t) row] = iq_clamped_relu2(v);
    }
}

template <uint32_t TYPE>
__device__ __forceinline__ void iq_moe_up_fastm1_m2(const uint8_t * __restrict__ r, int nb, int row, int n_out,
                                                     int k, const int32_t * __restrict__ sorted_pairs, int c0,
                                                     int ib, int l, int lane, int n_in,
                                                     const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                     float * __restrict__ y, bool wave_local) {
    const int32_t pr0  = sorted_pairs[c0];
    const int32_t pr1  = sorted_pairs[c0 + 1];
    const int32_t tok0 = pr0 / k;
    const int32_t tok1 = pr1 / k;
    const int32_t * xq0 = reinterpret_cast<const int32_t *>(xq) + (size_t) tok0 * (size_t) (n_in >> 2);
    const int32_t * xq1 = reinterpret_cast<const int32_t *>(xq) + (size_t) tok1 * (size_t) (n_in >> 2);
    const float * xd0 = xd + (size_t) tok0 * (size_t) (n_in >> 5);
    const float * xd1 = xd + (size_t) tok1 * (size_t) (n_in >> 5);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
        const float     d_raw    = iq_warp_load_d<TYPE>(blk, lane);
        const float     dmin_raw = iq_warp_load_dmin<TYPE>(blk, lane);
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8_warp_d<TYPE, false, true>(blk, nullptr, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
        const int    bi    = b * 8 + ib;
        const size_t q_off = (size_t) bi * 8u + (size_t) (2 * l);
        const int2   xv0   = __ldg(reinterpret_cast<const int2 *>(xq0 + q_off));
        const int2   xv1   = __ldg(reinterpret_cast<const int2 *>(xq1 + q_off));
        acc0 += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xv0.x, xv0.y, __ldg(&xd0[bi]));
        acc1 += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xv1.x, xv1.y, __ldg(&xd1[bi]));
    }
    const float v0 = iq_warp_sum(acc0);
    const float v1 = iq_warp_sum(acc1);
    if (lane == 0) {
        const size_t o0 = wave_local ? (size_t) c0 : (size_t) pr0;
        const size_t o1 = wave_local ? (size_t) (c0 + 1) : (size_t) pr1;
        y[o0 * (size_t) n_out + (size_t) row] = iq_clamped_relu2(v0);
        y[o1 * (size_t) n_out + (size_t) row] = iq_clamped_relu2(v1);
    }
}

template <uint32_t TYPE>
__device__ __forceinline__ void iq_moe_down_fastm1_m1(const uint8_t * __restrict__ r, int nb, int row, int n_out,
                                                       const int32_t * __restrict__ sorted_pairs,
                                                       const float * __restrict__ wts, int c0,
                                                       int ib, int l, int lane, int n_in,
                                                       const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                       float * __restrict__ slot_out, bool wave_local) {
    const int32_t pr     = sorted_pairs[c0];
    const float   w      = wts[pr];
    const size_t  in_idx = wave_local ? (size_t) c0 : (size_t) pr;
    const int32_t * xqt  = reinterpret_cast<const int32_t *>(xq) + in_idx * (size_t) (n_in >> 2);
    const float *   xdt  = xd + in_idx * (size_t) (n_in >> 5);
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
        const float     d_raw    = iq_warp_load_d<TYPE>(blk, lane);
        const float     dmin_raw = iq_warp_load_dmin<TYPE>(blk, lane);
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8_warp_d<TYPE, false, true>(blk, nullptr, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
        const int    bi    = b * 8 + ib;
        const size_t q_off = (size_t) bi * 8u + (size_t) (2 * l);
        const int2   xv    = __ldg(reinterpret_cast<const int2 *>(xqt + q_off));
        const float  xsc   = __ldg(&xdt[bi]);
        acc += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xv.x, xv.y, xsc);
    }
    const float v = iq_warp_sum(acc);
    if (lane == 0) { slot_out[(size_t) pr * (size_t) n_out + (size_t) row] = w * v; }
}

template <uint32_t TYPE>
__device__ __forceinline__ void iq_moe_down_fastm1_m2(const uint8_t * __restrict__ r, int nb, int row, int n_out,
                                                       const int32_t * __restrict__ sorted_pairs,
                                                       const float * __restrict__ wts, int c0,
                                                       int ib, int l, int lane, int n_in,
                                                       const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                       float * __restrict__ slot_out, bool wave_local) {
    const int32_t pr0 = sorted_pairs[c0];
    const int32_t pr1 = sorted_pairs[c0 + 1];
    const float   w0  = wts[pr0];
    const float   w1  = wts[pr1];
    const size_t  i0  = wave_local ? (size_t) c0 : (size_t) pr0;
    const size_t  i1  = wave_local ? (size_t) (c0 + 1) : (size_t) pr1;
    const int32_t * xq0 = reinterpret_cast<const int32_t *>(xq) + i0 * (size_t) (n_in >> 2);
    const int32_t * xq1 = reinterpret_cast<const int32_t *>(xq) + i1 * (size_t) (n_in >> 2);
    const float * xd0 = xd + i0 * (size_t) (n_in >> 5);
    const float * xd1 = xd + i1 * (size_t) (n_in >> 5);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
        const float     d_raw    = iq_warp_load_d<TYPE>(blk, lane);
        const float     dmin_raw = iq_warp_load_dmin<TYPE>(blk, lane);
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8_warp_d<TYPE, false, true>(blk, nullptr, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
        const int    bi    = b * 8 + ib;
        const size_t q_off = (size_t) bi * 8u + (size_t) (2 * l);
        const int2   xv0   = __ldg(reinterpret_cast<const int2 *>(xq0 + q_off));
        const int2   xv1   = __ldg(reinterpret_cast<const int2 *>(xq1 + q_off));
        acc0 += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xv0.x, xv0.y, __ldg(&xd0[bi]));
        acc1 += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xv1.x, xv1.y, __ldg(&xd1[bi]));
    }
    const float v0 = iq_warp_sum(acc0);
    const float v1 = iq_warp_sum(acc1);
    if (lane == 0) {
        slot_out[(size_t) pr0 * (size_t) n_out + (size_t) row] = w0 * v0;
        slot_out[(size_t) pr1 * (size_t) n_out + (size_t) row] = w1 * v1;
    }
}

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
template <uint32_t TYPE>
__global__ __launch_bounds__(256, 4) void moe_up_iq_grouped_dp4a_fastm1_kernel(
                                                    const uint8_t * __restrict__ W,
                                                    const uint8_t * const * __restrict__ table,
                                                    uint64_t expert_stride, int n_in, int n_out, int k,
                                                    const int32_t * __restrict__ uniq_eids,
                                                    const int32_t * __restrict__ exp_off,
                                                    const int32_t * __restrict__ sorted_pairs,
                                                    const int32_t * __restrict__ d_n_uniq,
                                                    const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                    float * __restrict__ y, bool wave_local) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * 8 + warp;
    if (row >= n_out) { return; }
    const int    nb = n_in >> 8;
    const int    ib = lane >> 2;
    const int    l  = lane & 3;
    const size_t rb = (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const uint8_t * r = exp_base + (size_t) row * rb;
    const int p0 = exp_off[u];
    const int p1 = exp_off[u + 1];
    for (int c0 = p0; c0 < p1; c0 += 2) {
        if (p1 - c0 == 1) {
            iq_moe_up_fastm1_m1<TYPE>(r, nb, row, n_out, k, sorted_pairs, c0, ib, l, lane, n_in, xq, xd, y, wave_local);
        } else {
            iq_moe_up_fastm1_m2<TYPE>(r, nb, row, n_out, k, sorted_pairs, c0, ib, l, lane, n_in, xq, xd, y, wave_local);
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256, 4) void moe_down_slot_iq_grouped_dp4a_fastm1_kernel(
                                                           const uint8_t * __restrict__ W,
                                                           const uint8_t * const * __restrict__ table,
                                                           uint64_t expert_stride, int n_in, int n_out,
                                                           const int32_t * __restrict__ uniq_eids,
                                                           const int32_t * __restrict__ exp_off,
                                                           const int32_t * __restrict__ sorted_pairs,
                                                           const int32_t * __restrict__ d_n_uniq,
                                                           const float * __restrict__ wts,
                                                           const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                           float * __restrict__ slot_out, bool wave_local) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }
    const int       nb = n_in >> 8;
    const int       ib = lane >> 2;
    const int       l  = lane & 3;
    const uint8_t * r  = exp_base + (size_t) row * (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int       p0 = exp_off[u];
    const int       p1 = exp_off[u + 1];
    for (int c0 = p0; c0 < p1; c0 += 2) {
        if (p1 - c0 == 1) {
            iq_moe_down_fastm1_m1<TYPE>(r, nb, row, n_out, sorted_pairs, wts, c0, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
        } else {
            iq_moe_down_fastm1_m2<TYPE>(r, nb, row, n_out, sorted_pairs, wts, c0, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
        }
    }
}
#endif

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
template <uint32_t TYPE, bool Vec = false>
__global__ void moe_down_slot_iq_grouped_dp4a_t1_kernel(const uint8_t * __restrict__ W,
                                                        const uint8_t * const * __restrict__ table,
                                                        uint64_t expert_stride, int n_in, int n_out,
                                                        const int32_t * __restrict__ uniq_eids,
                                                        const int32_t * __restrict__ exp_off,
                                                        const int32_t * __restrict__ sorted_pairs,
                                                        const int32_t * __restrict__ d_n_uniq,
                                                        const float * __restrict__ wts,
                                                        const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                        float * __restrict__ slot_out, bool wave_local) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }

    const int       nb = n_in >> 8;
    const int       ib = lane >> 2;
    const int       l  = lane & 3;
    const uint8_t * r  = exp_base + (size_t) row * (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int       p0 = exp_off[u];
    const int       p1 = exp_off[u + 1];

    for (int c0 = p0; c0 < p1; ++c0) {
        iq_moe_down_chunk<TYPE, 1, false, Vec>(r, nullptr, nb, row, n_out, sorted_pairs, wts, c0, 1, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
    }
}

template <uint32_t TYPE, bool Vec = false>
__global__ __launch_bounds__(256, 4) void moe_down_slot_iq_grouped_dp4a_small_kernel(
                                                           const uint8_t * __restrict__ W,
                                                           const uint8_t * const * __restrict__ table,
                                                           uint64_t expert_stride, int n_in, int n_out,
                                                           const int32_t * __restrict__ uniq_eids,
                                                           const int32_t * __restrict__ exp_off,
                                                           const int32_t * __restrict__ sorted_pairs,
                                                           const int32_t * __restrict__ d_n_uniq,
                                                           const float * __restrict__ wts,
                                                           const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                           float * __restrict__ slot_out, bool wave_local) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }

    const int       nb = n_in >> 8;
    const int       ib = lane >> 2;
    const int       l  = lane & 3;
    const uint8_t * r  = exp_base + (size_t) row * (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int       p0 = exp_off[u];
    const int       p1 = exp_off[u + 1];

    for (int c0 = p0; c0 < p1; ) {
        const int rem = p1 - c0;
        if (rem >= 3) {
            const int m = (rem < 4) ? rem : 4;
            iq_moe_down_chunk<TYPE, 4, false, Vec>(r, nullptr, nb, row, n_out, sorted_pairs, wts, c0, m, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
            c0 += m;
        } else if (rem == 2) {
            iq_moe_down_chunk<TYPE, 2, false, Vec>(r, nullptr, nb, row, n_out, sorted_pairs, wts, c0, 2, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
            c0 += 2;
        } else {
            iq_moe_down_chunk<TYPE, 1, false, Vec>(r, nullptr, nb, row, n_out, sorted_pairs, wts, c0, 1, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
            c0 += 1;
        }
    }
}
#endif

// ================================================================================================
// 2c. MARLIN-GEMV-DP4A (CUDA sm_70+, Q3_K/Q4_K): persistent CTAs over an offline-repacked weight
// layout, SMEM double-buffered __ldcs uint4 streaming, thread-per-row word-wise unpack + dp4a.
// Repack layout per expert: [b][rowtile][128 rows][SBPAD bytes] (SBPAD 112 Q3_K / 144 Q4_K, zero
// padded, 16 B aligned), so cooperative 16 B loads are 100% coalesced and alignment is structural.
// The repack is cached per tensor identity (bounded by MAYA_NC_MOE_MARLIN_BUDGET_MB, default
// 2048 MiB, idle entries evicted; allocation/budget failure falls back to the legacy kernels
// before anything is enqueued; allocation failures are retryable, never poison the entry).
// Two steady-state shapes, both with NO per-call repack/prepare kernel once warm:
//   contiguous (table == nullptr; TP shards): host snapshots the routed ids once per call
//     (sync memcpy, the pre-regression design), repacks only never-seen experts into DIRECT
//     eid-indexed slots (slot == eid, no table2 indirection), then launches ONLY the fast
//     gemv kernel (LEGACY_FB=false: lean registers/stack, no legacy fallback code).
//   table (VRAM expert pool; PP): a parallel 256-thread prepare kernel revalidates live table
//     pointers on-device, a persistent repack kernel (fixed grid, atomic work counter) repacks
//     only dirty experts, and the gemv runs the LEGACY_FB=true instantiation whose in-kernel
//     legacy fallback covers experts without a ring slot under pool pressure.
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)

template <uint32_t TYPE>
struct MarlinTraits;
template <> struct MarlinTraits<T_Q3_K> { static constexpr int SBPAD = 112; };
template <> struct MarlinTraits<T_Q4_K> { static constexpr int SBPAD = 144; };

template <uint32_t TYPE>
struct MarlinSmem {
    static constexpr int SBPAD = MarlinTraits<TYPE>::SBPAD;
    __align__(16) uint8_t sW[2][128][SBPAD];  // double-buffered weight tile: 128 rows x SBPAD
    __align__(16) int32_t sX[2][1024];        // token-pair activations as int32 words (n_in <= 4096)
    __align__(16) float   sXd[2][128];        // per-32 scales (nb*8 <= 128)
    __align__(16) int32_t sXs[2][128];        // per-32 activation byte sums (Q4_K min term)
};

// Repack one expert (or a dirty list of experts) from the legacy row-major layout
// [row][b][B bytes] into [b][rowtile][128 rows][SBPAD] at its assigned slot. One block per
// (expert, b, rowtile); byte-wise copy (source rows are not 16 B aligned), destination was zeroed.
// Copy one (b, rt) tile of one expert into its repacked slot (byte copy; pad columns zeroed,
// so the destination slot needs no pre-clearing memset).
template <uint32_t TYPE>
__device__ __forceinline__ void marlin_repack_tile(const uint8_t * __restrict__ exp_base,
                                                   uint8_t * __restrict__ dbase, int nb, int b, int rt) {
    constexpr int B = IqTraits<TYPE>::B;
    constexpr int SBPAD = MarlinTraits<TYPE>::SBPAD;
    const size_t rb = (size_t) nb * (size_t) B;
    const uint8_t * sbase = exp_base + (size_t) (rt * 128) * rb + (size_t) b * (size_t) B;
    const int total = 128 * B;
    for (int off = (int) threadIdx.x; off < total; off += (int) blockDim.x) {
        const int row = off / B;
        const int col = off % B;
        dbase[(size_t) row * (size_t) SBPAD + (size_t) col] = sbase[(size_t) row * rb + (size_t) col];
    }
    if constexpr (SBPAD > B) {  // zero the padding columns (pool slots are reused unzeroed)
        const int pad = SBPAD - B;
        const int ptotal = 128 * pad;
        for (int off = (int) threadIdx.x; off < ptotal; off += (int) blockDim.x) {
            const int row = off / pad;
            const int col = B + (off % pad);
            dbase[(size_t) row * (size_t) SBPAD + (size_t) col] = 0;
        }
    }
}

// Contiguous direct repack: exact grid (host knows the dirty count), slot == eid.
template <uint32_t TYPE>
__global__ __launch_bounds__(256) void moe_iq_marlin_repack_direct_kernel(
        const uint8_t * __restrict__ W, uint64_t expert_stride, uint8_t * __restrict__ dst,
        const int32_t * __restrict__ eids, uint64_t rep_stride, int nb, int rtiles) {
    constexpr int SBPAD = MarlinTraits<TYPE>::SBPAD;
    const int per = rtiles * nb;
    const int32_t eid = eids[(int) blockIdx.x / (unsigned) per];
    const int rem = (int) blockIdx.x % (unsigned) per;
    const uint8_t * exp_base = W + (uint64_t) (uint32_t) eid * expert_stride;
    uint8_t * dbase = dst + (uint64_t) (uint32_t) eid * rep_stride +
                      ((size_t) (rem / rtiles) * (size_t) rtiles + (size_t) (rem % rtiles)) * (size_t) (128 * SBPAD);
    marlin_repack_tile<TYPE>(exp_base, dbase, nb, rem / rtiles, rem % rtiles);
}

// Load-time pool repack: slot-indexed (blockIdx.x / per == pool slot), used to transpose a whole
// legacy VRAM pool (or contiguous tensor) into MARLIN layout once at load. Each block repacks one
// (slot, b, rowtile) tile; source and destination pools are distinct allocations.
template <uint32_t TYPE>
__global__ __launch_bounds__(256) void moe_iq_marlin_repack_pool_kernel(
        const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
        uint64_t src_stride, uint64_t rep_stride, int nb, int rtiles) {
    constexpr int SBPAD = MarlinTraits<TYPE>::SBPAD;
    const int per = rtiles * nb;
    const int slot = (int) blockIdx.x / (unsigned) per;
    const int rem = (int) blockIdx.x % (unsigned) per;
    const uint8_t * exp_base = src + (uint64_t) (uint32_t) slot * src_stride;
    uint8_t * dbase = dst + (uint64_t) (uint32_t) slot * rep_stride +
                      ((size_t) (rem / rtiles) * (size_t) rtiles + (size_t) (rem % rtiles)) * (size_t) (128 * SBPAD);
    marlin_repack_tile<TYPE>(exp_base, dbase, nb, rem / rtiles, rem % rtiles);
}

// Table-mode persistent repack: fixed grid walks (dirty expert, b, rowtile) work items through an
// atomic counter (reset by prepare). Steady state (dirty_n == 0) costs one atomic per block and
// exits — no max_u-sized empty grid.
template <uint32_t TYPE>
__global__ __launch_bounds__(256) void moe_iq_marlin_repack_persistent_kernel(
        const uint8_t * const * __restrict__ table, uint8_t * __restrict__ dst,
        const int32_t * __restrict__ eids, const int32_t * __restrict__ slots,
        const int32_t * __restrict__ dirty_n, int32_t * __restrict__ work,
        uint64_t rep_stride, int nb, int rtiles) {
    constexpr int SBPAD = MarlinTraits<TYPE>::SBPAD;
    const int per = rtiles * nb;
    const int total = (*dirty_n) * per;
    __shared__ int s_item;
    while (true) {
        if ((int) threadIdx.x == 0) { s_item = atomicAdd(work, 1); }
        __syncthreads();
        const int item = s_item;
        if (item >= total) { break; }
        const int32_t eid = eids[item / per];
        const int32_t slot = (eid >= 0) ? slots[eid] : -1;
        if (slot >= 0) {
            const uint8_t * exp_base = table[eid];
            if (exp_base) {
                const int rem = item % per;
                uint8_t * dbase = dst + (uint64_t) (uint32_t) slot * rep_stride +
                                  ((size_t) (rem / rtiles) * (size_t) rtiles + (size_t) (rem % rtiles)) *
                                      (size_t) (128 * SBPAD);
                marlin_repack_tile<TYPE>(exp_base, dbase, nb, rem / rtiles, rem % rtiles);
            }
        }
        __syncthreads();
    }
}

template <int CHUNKS, int LOAD_ITERS>
__device__ __forceinline__ void marlin_load_regs(const uint8_t * __restrict__ src, int tid, uint4 (&regs)[LOAD_ITERS]) {
    #pragma unroll
    for (int it = 0; it < LOAD_ITERS; ++it) {
        const int idx = tid + 256 * it;
        if (idx < CHUNKS) {
            regs[it] = __ldcs(reinterpret_cast<const uint4 *>(__builtin_assume_aligned(src + 16 * idx, 16)));
        }
    }
}

template <int CHUNKS, int LOAD_ITERS>
__device__ __forceinline__ void marlin_store_regs(uint8_t * __restrict__ dst, int tid, const uint4 (&regs)[LOAD_ITERS]) {
    #pragma unroll
    for (int it = 0; it < LOAD_ITERS; ++it) {
        const int idx = tid + 256 * it;
        if (idx < CHUNKS) { *reinterpret_cast<uint4 *>(dst + 16 * idx) = regs[it]; }
    }
}

__device__ __forceinline__ const uint8_t * marlin_tile_ptr(const uint8_t * ep, int b, int rt, int rtiles,
                                                           size_t tile_bytes) {
    return ep + ((size_t) b * (size_t) rtiles + (size_t) rt) * tile_bytes;
}

// MARLIN-GEMV-DP4A grouped kernel. Persistent grid (2 CTAs/SM): tile index walks (uniq expert,
// 128-row tile) pairs read on-device. DIRECT=true reads pool + eid*rep_stride (contiguous tensors,
// host-guaranteed packed); DIRECT=false reads table2[eid]. LEGACY_FB=true (table mode only) adds
// the in-kernel legacy-layout fallback for experts without a ring slot — kept in a separate
// instantiation so the DIRECT fast kernel carries no fallback code (registers/stack stay lean).
template <uint32_t TYPE, bool IS_UP, bool DIRECT, bool LEGACY_FB>
__global__ __launch_bounds__(256, 2) void moe_iq_marlin_gemv_dp4a_kernel(
        const uint8_t * __restrict__ pool, const uint8_t * const * __restrict__ table2,
        int n_in, int n_out, int k,
        const int32_t * __restrict__ uniq_eids, const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ sorted_pairs, const int32_t * __restrict__ d_n_uniq,
        const float * __restrict__ wts, const int8_t * __restrict__ xq, const float * __restrict__ xd,
        float * __restrict__ y, bool wave_local, uint64_t rep_stride, int cap_exp, int u_cap,
        const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
        uint64_t expert_stride) {
    constexpr int SBPAD = MarlinTraits<TYPE>::SBPAD;
    constexpr int NW4 = SBPAD / 16;                    // uint4 chunks per padded super-block (7 / 9)
    constexpr int CHUNKS = 128 * SBPAD / 16;           // uint4 chunks per weight tile (896 / 1152)
    constexpr int LOAD_ITERS = (CHUNKS + 255) / 256;   // per-thread staging registers (4 / 5)
    const int tid = (int) threadIdx.x;
    const int nb = n_in >> 8;
    const int rtiles = n_out >> 7;
    const int32_t * xq32 = reinterpret_cast<const int32_t *>(xq);
    const size_t xq_st = (size_t) (n_in >> 2);
    const size_t xd_st = (size_t) (n_in >> 5);
    __shared__ MarlinSmem<TYPE> sm;
    const int n_uniq = *d_n_uniq;
    const int tiles = n_uniq * rtiles;

    for (int t = (int) blockIdx.x; t < tiles; t += (int) gridDim.x) {
        const int u = t / rtiles;
        const int rt = t % rtiles;
        const int32_t eid = uniq_eids[u];
        if (eid < 0) { continue; }
        const uint8_t * ep = nullptr;
        if (eid < cap_exp && u < u_cap) {
            if constexpr (DIRECT) {
                ep = pool + (uint64_t) (uint32_t) eid * rep_stride;
            } else {
                (void) pool; (void) rep_stride;
                ep = table2[eid];
            }
        }
        const uint8_t * legacy_base = nullptr;
        if constexpr (LEGACY_FB) {
            legacy_base = ep ? nullptr : (table ? table[eid] : (W + (uint64_t) (uint32_t) eid * expert_stride));
        } else {
            (void) W; (void) table; (void) expert_stride; (void) table2;
            if (!ep) { continue; }  // DIRECT steady state: host guarantees every routed eid is packed
        }
        if (!ep && !legacy_base) { continue; }
        const int p0 = exp_off[u];
        const int p1 = exp_off[u + 1];
        if (p1 <= p0) { continue; }
        const size_t tile_bytes = (size_t) (128 * SBPAD);
        uint4 next_regs[LOAD_ITERS];
        __syncthreads();
        if (ep) {
            marlin_load_regs<CHUNKS, LOAD_ITERS>(marlin_tile_ptr(ep, 0, rt, rtiles, tile_bytes), tid, next_regs);
            marlin_store_regs<CHUNKS, LOAD_ITERS>(&sm.sW[0][0][0], tid, next_regs);
        }
        __syncthreads();

        for (int pp = p0; pp < p1; pp += 2) {
            const int m = (p1 - pp < 2) ? 1 : 2;
            const int32_t pr0 = sorted_pairs[pp];
            const int32_t pr1 = (m == 2) ? sorted_pairs[pp + 1] : 0;
            int32_t in0 = 0, in1 = 0;
            float wt0 = 0.0f, wt1 = 0.0f;
            if constexpr (IS_UP) {
                in0 = pr0 / k;
                in1 = pr1 / k;
            } else {
                in0 = wave_local ? pp : pr0;
                in1 = wave_local ? (pp + 1) : pr1;
                wt0 = wts[pr0];
                wt1 = (m == 2) ? wts[pr1] : 0.0f;
            }
            // Cooperative activation staging: sX/sXd for both tokens of the pair.
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                if (c < m) {
                    const int32_t in_idx = (c == 0) ? in0 : in1;
                    const int32_t * srcx = xq32 + (size_t) in_idx * xq_st;
                    for (int w = tid; w < (n_in >> 2); w += 256) { sm.sX[c][w] = __ldg(srcx + w); }
                    const float * srcd = xd + (size_t) in_idx * xd_st;
                    for (int bi = tid; bi < nb * 8; bi += 256) { sm.sXd[c][bi] = __ldg(srcd + bi); }
                }
            }
            __syncthreads();
            if constexpr (TYPE == T_Q4_K) {
                // Per-superblock activation byte sums, computed once per pair (replaces the per-row
                // 0x01010101 dp4a of iq_dot8_dp4a's HAS_MIN term).
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    if (c < m) {
                        for (int bi = tid; bi < nb * 8; bi += 256) {
                            int32_t s = 0;
                            #pragma unroll
                            for (int w = 0; w < 8; ++w) { s = __dp4a(0x01010101, sm.sX[c][bi * 8 + w], s); }
                            sm.sXs[c][bi] = s;
                        }
                    }
                }
                __syncthreads();
            }

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            const bool have0 = (tid < 128);
            const int row = (rt << 7) + tid;
            const bool active = have0 && (row < n_out);

            if (ep) {
            for (int b = 0; b < nb; ++b) {
                const int buf = b & 1;
                if (b + 1 < nb) {
                    marlin_load_regs<CHUNKS, LOAD_ITERS>(marlin_tile_ptr(ep, b + 1, rt, rtiles, tile_bytes), tid, next_regs);
                }
                if (active) {
                    const uint8_t * rowp = &sm.sW[buf][tid][0];
                    uint4 rv[NW4];
                    #pragma unroll
                    for (int j = 0; j < NW4; ++j) {
                        rv[j] = *reinterpret_cast<const uint4 *>(rowp + 16 * j);
                    }
                    uint32_t wv[NW4 * 4];
                    #pragma unroll
                    for (int j = 0; j < NW4; ++j) {
                        wv[4 * j + 0] = rv[j].x;
                        wv[4 * j + 1] = rv[j].y;
                        wv[4 * j + 2] = rv[j].z;
                        wv[4 * j + 3] = rv[j].w;
                    }
                    if constexpr (TYPE == T_Q4_K) {
                        const float d_raw = iq_load_f16(rowp);
                        const float dmin_raw = iq_load_f16(rowp + 2);
                        #pragma unroll
                        for (int ib = 0; ib < 8; ++ib) {
                            int sc = 0, mn = 0;
                            iq_q4k_scale_min(rowp + 4, ib, sc, mn);
                            const float db = d_raw * (float) sc;
                            const float minv = dmin_raw * (float) mn;
                            int32_t dp0 = 0, dp1 = 0;
                            // Word-wise form of iq_q4k_unpack8 (blk+16+32*hf+8*l, sh=(ib&1)*4):
                            // lane-group l reads qs words [4+8*hf+2*l] (elems 8l..8l+3) and
                            // [5+8*hf+2*l] (elems 8l+4..8l+7) of the 32 B half hf=ib>>1;
                            // nibble plane sh selects subblock ib within the half.
                            #pragma unroll
                            for (int jw = 0; jw < 4; ++jw) {
                                const int      hf = ib >> 1;
                                const uint32_t qa = wv[4 + 8 * hf + 2 * jw];
                                const uint32_t qb = wv[5 + 8 * hf + 2 * jw];
                                const uint32_t we = (ib & 1) ? ((qa >> 4) & 0x0F0F0F0Fu) : (qa & 0x0F0F0F0Fu);
                                const uint32_t wo = (ib & 1) ? ((qb >> 4) & 0x0F0F0F0Fu) : (qb & 0x0F0F0F0Fu);
                                const int xw = b * 64 + ib * 8 + 2 * jw;
                                dp0 = __dp4a((int32_t) we, sm.sX[0][xw], dp0);
                                dp0 = __dp4a((int32_t) wo, sm.sX[0][xw + 1], dp0);
                                if (m == 2) {
                                    dp1 = __dp4a((int32_t) we, sm.sX[1][xw], dp1);
                                    dp1 = __dp4a((int32_t) wo, sm.sX[1][xw + 1], dp1);
                                }
                            }
                            const int bi = b * 8 + ib;
                            const float xsc0 = sm.sXd[0][bi];
                            float res0 = (db * xsc0) * (float) dp0;
                            res0 -= (minv * xsc0) * (float) sm.sXs[0][bi];
                            acc0 += res0;
                            if (m == 2) {
                                const float xsc1 = sm.sXd[1][bi];
                                float res1 = (db * xsc1) * (float) dp1;
                                res1 -= (minv * xsc1) * (float) sm.sXs[1][bi];
                                acc1 += res1;
                            }
                        }
                    } else {
                        const float d_raw = iq_load_f16(rowp + 108);
                        #pragma unroll
                        for (int ib = 0; ib < 8; ++ib) {
                            const int hf = ib >> 2;
                            const int qt = ib & 3;
                            #pragma unroll
                            for (int l = 0; l < 4; ++l) {
                                const int is = 8 * hf + 2 * qt + (l >> 1);
                                const int slo = (is < 8) ? (int) (rowp[96 + is] & 15u) : (int) (rowp[96 + is - 8] >> 4);
                                const int shi = (int) ((rowp[96 + 8 + (is & 3)] >> (2 * (is >> 2))) & 3u);
                                const float db = d_raw * (float) ((slo | (shi << 4)) - 32);
                                const int qsh = 2 * qt;
                                const int hb = 4 * hf + qt;
                                const uint32_t q0w = wv[8 + 8 * hf + 2 * l];
                                const uint32_t q1w = wv[9 + 8 * hf + 2 * l];
                                const uint32_t h0w = wv[2 * l];
                                const uint32_t h1w = wv[2 * l + 1];
                                const uint32_t wb0 = ((q0w >> qsh) & 0x03030303u) +
                                    (((~(h0w >> hb)) & 0x01010101u) * 0xFCu);
                                const uint32_t wb1 = ((q1w >> qsh) & 0x03030303u) +
                                    (((~(h1w >> hb)) & 0x01010101u) * 0xFCu);
                                const int bi = b * 8 + ib;
                                const int xw = b * 64 + ib * 8 + 2 * l;
                                int32_t dp0 = __dp4a((int32_t) wb0, sm.sX[0][xw], 0);
                                dp0 = __dp4a((int32_t) wb1, sm.sX[0][xw + 1], dp0);
                                acc0 += (db * sm.sXd[0][bi]) * (float) dp0;
                                if (m == 2) {
                                    int32_t dp1 = __dp4a((int32_t) wb0, sm.sX[1][xw], 0);
                                    dp1 = __dp4a((int32_t) wb1, sm.sX[1][xw + 1], dp1);
                                    acc1 += (db * sm.sXd[1][bi]) * (float) dp1;
                                }
                            }
                        }
                    }
                }
                if (b + 1 < nb) {
                    __syncthreads();
                    marlin_store_regs<CHUNKS, LOAD_ITERS>(&sm.sW[buf ^ 1][0][0], tid, next_regs);
                    __syncthreads();
                }
            }
            } else if constexpr (LEGACY_FB) { if (active) {
                // Legacy-layout fallback (no repacked slot): thread-per-row iq_decode8 + dp4a
                // against the staged activations. Same blocks/scales/order as the legacy kernels.
                const size_t rb = (size_t) nb * (size_t) IqTraits<TYPE>::B;
                const uint8_t * rbase = legacy_base + (size_t) row * rb;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t * blk = rbase + (size_t) b * (size_t) IqTraits<TYPE>::B;
                    #pragma unroll
                    for (int ib = 0; ib < 8; ++ib) {
                        const int bi = b * 8 + ib;
                        #pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            int32_t wlo = 0, whi = 0;
                            float db = 0.0f, min_v = 0.0f;
                            iq_decode8<TYPE, false, false>(blk, nullptr, ib, l, wlo, whi, db, min_v);
                            const int xw = b * 64 + ib * 8 + 2 * l;
                            acc0 += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v,
                                                                          sm.sX[0][xw], sm.sX[0][xw + 1],
                                                                          sm.sXd[0][bi]);
                            if (m == 2) {
                                acc1 += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v,
                                                                              sm.sX[1][xw], sm.sX[1][xw + 1],
                                                                              sm.sXd[1][bi]);
                            }
                        }
                    }
                }
                }
            }

            if (active) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    if (c < m) {
                        const float v = (c == 0) ? acc0 : acc1;
                        const int32_t pr = (c == 0) ? pr0 : pr1;
                        const float wt = (c == 0) ? wt0 : wt1;
                        if constexpr (IS_UP) {
                            const size_t out_idx = wave_local ? (size_t) (pp + c) : (size_t) pr;
                            y[out_idx * (size_t) n_out + (size_t) row] = iq_clamped_relu2(v);
                        } else {
                            y[(size_t) pr * (size_t) n_out + (size_t) row] = wt * v;
                        }
                    }
                }
            }
            if (ep && pp + 2 < p1) {
                __syncthreads();
                marlin_load_regs<CHUNKS, LOAD_ITERS>(marlin_tile_ptr(ep, 0, rt, rtiles, tile_bytes), tid, next_regs);
                marlin_store_regs<CHUNKS, LOAD_ITERS>(&sm.sW[0][0][0], tid, next_regs);
                __syncthreads();
            }
        }
    }
}

// ---- MARLIN-DENSE-DP4A -------------------------------------------------------------------------
// Dense counterpart of the grouped kernel above over ONE contiguous repacked matrix
// [n_out, n_in] (n_out % 128 == 0, n_in % 256 == 0, no n_in cap). One block owns a 128-row tile
// and a contiguous super-block (b) range [b0, b1) — a split-K partition chosen by the launcher
// so rtiles*kchunks blocks fill the GPU (a single 3072-row matrix is only 24 row tiles). Each
// block streams its weight tiles exactly ONCE (SMEM double-buffered __ldcs uint4, like the MoE
// kernel); the 128 row threads hold acc[NT] for all T tokens at once, and the per-b activation
// slice (64 int32 words + 8 scales per token) is re-staged per super-block into SMEM, so weights
// are never re-read per token (the legacy tile kernel also reads once per NT pass, but decodes
// with per-lane scalar byte gathers and a warp reduction per token — ~31 GB/s measured).
// __launch_bounds__(256, 2) caps registers at 128 (no local-memory spill target); the Q3_K/Q4_K
// inner loops read packed words on demand from SMEM instead of materialising the MoE kernel's
// wv[] array, which at NT=16 would cost 36 registers on top of acc[16]. Accumulation order
// matches the legacy kernel per (b, ib, l) — split-K partials (kchunks > 1) reassociate only
// at super-block boundaries in the reduction kernel.
// Contrast with the legacy gemm_iq_dp4a_tile_kernel (section 5 below): warp-per-row, each lane
// decodes 8 values via iq_decode8_warp_d (byte gathers from one 112/144 B block, no vectorised
// loads, no SMEM staging), re-reads activations per row, and pays iq_warp_sum per token at the
// end. That is the whole 31 GB/s story: it is latency/gather bound, not DRAM bound.
template <uint32_t TYPE, int NT>
struct DenseMarlinSmem {
    static constexpr int SBPAD = MarlinTraits<TYPE>::SBPAD;
    __align__(16) uint8_t sW[2][128][SBPAD];  // double-buffered weight tile: 128 rows x SBPAD
    __align__(16) int32_t sX[NT][64];         // one super-block slice (256 elems) per token
    __align__(16) float   sXd[NT][8];         // per-32 scales for the slice
    __align__(16) int32_t sXs[NT][32];        // Q4_K only: per-(sub-block, lane-group) byte sums
};

// Stage the activation slice for super-block b (all NT tokens, t < T) cooperatively.
template <uint32_t TYPE, int NT>
__device__ __forceinline__ void dense_marlin_stage_act(DenseMarlinSmem<TYPE, NT> & sm, int tid, int b,
                                                       const int32_t * __restrict__ xq32,
                                                       const float * __restrict__ xd, int T, int n_in) {
    const size_t xq_st = (size_t) (n_in >> 2);
    const size_t xd_st = (size_t) (n_in >> 5);
    for (int idx = tid; idx < NT * 64; idx += 256) {
        const int t = idx >> 6;
        if (t < T) { sm.sX[t][idx & 63] = __ldg(xq32 + (size_t) t * xq_st + (size_t) b * 64 + (idx & 63)); }
    }
    for (int idx = tid; idx < NT * 8; idx += 256) {
        const int t = idx >> 3;
        if (t < T) { sm.sXd[t][idx & 7] = __ldg(xd + (size_t) t * xd_st + (size_t) b * 8 + (idx & 7)); }
    }
}

// Q4_K per-(sub-block, lane-group) activation byte sums for the staged slice (HAS_MIN term of
// iq_dot8_dp4a, evaluated per lane-group so the float accumulation order matches legacy).
template <int NT>
__device__ __forceinline__ void dense_marlin_stage_q4_sums(DenseMarlinSmem<T_Q4_K, NT> & sm, int tid, int T) {
    for (int idx = tid; idx < NT * 32; idx += 256) {
        const int t = idx >> 5;
        if (t < T) {
            const int w0 = ((idx & 31) >> 2) * 8 + ((idx & 3) * 2);
            int32_t s = __dp4a(0x01010101, sm.sX[t][w0], 0);
            s = __dp4a(0x01010101, sm.sX[t][w0 + 1], s);
            sm.sXs[t][idx & 31] = s;
        }
    }
}

template <uint32_t TYPE, int NT, bool RELU2, bool DIRECT_OUT>
__global__ __launch_bounds__(256, 2) void dense_iq_marlin_gemv_dp4a_kernel(
        const uint8_t * __restrict__ Wrep, const int8_t * __restrict__ xq, const float * __restrict__ xd,
        float * __restrict__ y, float * __restrict__ partials, int y_stride, int n_out, int n_in, int T,
        int kchunks) {
    constexpr int SBPAD = MarlinTraits<TYPE>::SBPAD;
    constexpr int CHUNKS = 128 * SBPAD / 16;           // uint4 chunks per weight tile (896 / 1152)
    constexpr int LOAD_ITERS = (CHUNKS + 255) / 256;   // per-thread staging registers (4 / 5)
    const int tid = (int) threadIdx.x;
    const int nb = n_in >> 8;
    const int rtiles = n_out >> 7;
    const int kc = (int) blockIdx.x / rtiles;
    const int rt = (int) blockIdx.x % rtiles;
    const int sbs = (nb + kchunks - 1) / kchunks;
    const int b0 = kc * sbs;
    const int b1 = min(nb, b0 + sbs);
    if (b0 >= b1) {
        // Empty split-K chunk (sbs = ceil(nb/kchunks) overshoots when kchunks does not divide
        // evenly, e.g. nb=12/kchunks=5 -> sbs=3 -> chunk 4 empty): the block must still write
        // its zero partials slice, otherwise the reducer sums stale scratch (which is only
        // zero on a fresh allocation — the grow-only partials cache reuses prior buffers).
        // The launcher now also clamps kchunks to the effective count; this is belt-and-braces.
        if constexpr (!DIRECT_OUT) {
            if (tid < 128) {
                const int zrow = (rt << 7) + tid;
                for (int t = 0; t < NT && t < T; ++t) {
                    partials[((size_t) kc * (size_t) T + (size_t) t) * (size_t) n_out + (size_t) zrow] = 0.0f;
                }
            }
        }
        return;
    }
    const size_t tile_bytes = (size_t) (128 * SBPAD);
    const int32_t * xq32 = reinterpret_cast<const int32_t *>(xq);
    __shared__ DenseMarlinSmem<TYPE, NT> sm;

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = 0.0f; }

    uint4 next_regs[LOAD_ITERS];
    marlin_load_regs<CHUNKS, LOAD_ITERS>(Wrep + ((size_t) b0 * (size_t) rtiles + (size_t) rt) * tile_bytes, tid, next_regs);
    marlin_store_regs<CHUNKS, LOAD_ITERS>(&sm.sW[0][0][0], tid, next_regs);
    __syncthreads();
    dense_marlin_stage_act<TYPE, NT>(sm, tid, b0, xq32, xd, T, n_in);
    __syncthreads();
    if constexpr (TYPE == T_Q4_K) { dense_marlin_stage_q4_sums<NT>(sm, tid, T); __syncthreads(); }

    const bool active = (tid < 128);
    const int row = (rt << 7) + tid;
    for (int b = b0; b < b1; ++b) {
        const int buf = (b - b0) & 1;
        if (b + 1 < b1) {
            marlin_load_regs<CHUNKS, LOAD_ITERS>(
                Wrep + ((size_t) (b + 1) * (size_t) rtiles + (size_t) rt) * tile_bytes, tid, next_regs);
        }
        if (active) {
            const uint8_t * rowp = &sm.sW[buf][tid][0];
            const uint32_t * rowu = reinterpret_cast<const uint32_t *>(rowp);
            if constexpr (TYPE == T_Q4_K) {
                const float d_raw = iq_load_f16(rowp);
                const float dmin_raw = iq_load_f16(rowp + 2);
                #pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    int sc = 0, mn = 0;
                    iq_q4k_scale_min(rowp + 4, ib, sc, mn);
                    const float db = d_raw * (float) sc;
                    const float minv = dmin_raw * (float) mn;
                    const int hf = ib >> 1;
                    const int bi = ib;  // slice-local sub-block index (sX/sXd hold one super-block)
                    #pragma unroll
                    for (int jw = 0; jw < 4; ++jw) {
                        const uint32_t qa = rowu[4 + 8 * hf + 2 * jw];
                        const uint32_t qb = rowu[5 + 8 * hf + 2 * jw];
                        const uint32_t we = (ib & 1) ? ((qa >> 4) & 0x0F0F0F0Fu) : (qa & 0x0F0F0F0Fu);
                        const uint32_t wo = (ib & 1) ? ((qb >> 4) & 0x0F0F0F0Fu) : (qb & 0x0F0F0F0Fu);
                        const int xw = ib * 8 + 2 * jw;
                        #pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (t < T) {
                                int32_t dp = __dp4a((int32_t) we, sm.sX[t][xw], 0);
                                dp = __dp4a((int32_t) wo, sm.sX[t][xw + 1], dp);
                                const float xsc = sm.sXd[t][bi];
                                float res = (db * xsc) * (float) dp;
                                res -= (minv * xsc) * (float) sm.sXs[t][bi * 4 + jw];
                                acc[t] += res;
                            }
                        }
                    }
                }
            } else {
                const float d_raw = iq_load_f16(rowp + 108);
                #pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const int hf = ib >> 2;
                    const int qt = ib & 3;
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int is = 8 * hf + 2 * qt + (l >> 1);
                        const int slo = (is < 8) ? (int) (rowp[96 + is] & 15u) : (int) (rowp[96 + is - 8] >> 4);
                        const int shi = (int) ((rowp[96 + 8 + (is & 3)] >> (2 * (is >> 2))) & 3u);
                        const float db = d_raw * (float) ((slo | (shi << 4)) - 32);
                        const int qsh = 2 * qt;
                        const int hb = 4 * hf + qt;
                        const uint32_t q0w = rowu[8 + 8 * hf + 2 * l];
                        const uint32_t q1w = rowu[9 + 8 * hf + 2 * l];
                        const uint32_t h0w = rowu[2 * l];
                        const uint32_t h1w = rowu[2 * l + 1];
                        const uint32_t wb0 = ((q0w >> qsh) & 0x03030303u) +
                            (((~(h0w >> hb)) & 0x01010101u) * 0xFCu);
                        const uint32_t wb1 = ((q1w >> qsh) & 0x03030303u) +
                            (((~(h1w >> hb)) & 0x01010101u) * 0xFCu);
                        const int xw = ib * 8 + 2 * l;
                        #pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            if (t < T) {
                                int32_t dp = __dp4a((int32_t) wb0, sm.sX[t][xw], 0);
                                dp = __dp4a((int32_t) wb1, sm.sX[t][xw + 1], dp);
                                acc[t] += (db * sm.sXd[t][ib]) * (float) dp;
                            }
                        }
                    }
                }
            }
        }
        if (b + 1 < b1) {
            __syncthreads();
            marlin_store_regs<CHUNKS, LOAD_ITERS>(&sm.sW[buf ^ 1][0][0], tid, next_regs);
            __syncthreads();
            dense_marlin_stage_act<TYPE, NT>(sm, tid, b + 1, xq32, xd, T, n_in);
            __syncthreads();
            if constexpr (TYPE == T_Q4_K) { dense_marlin_stage_q4_sums<NT>(sm, tid, T); __syncthreads(); }
        }
    }

    if (active) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < T) {
                if constexpr (DIRECT_OUT) {
                    float v = acc[t];
                    if constexpr (RELU2) { v = iq_clamped_relu2(v); }
                    y[(size_t) t * (size_t) y_stride + (size_t) row] = v;
                } else {
                    partials[((size_t) kc * (size_t) T + (size_t) t) * (size_t) n_out + (size_t) row] = acc[t];
                }
            }
        }
    }
}

// Split-K reduction: partials are [kchunks][T][n_out] in ascending b order; one thread per
// (t, row) sums them in index order and applies the fused activation epilogue.
template <bool RELU2>
__global__ void dense_iq_marlin_reduce_kernel(const float * __restrict__ partials, float * __restrict__ y,
                                               int y_stride, int n_out, int T, int kchunks) {
    const int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (idx >= T * n_out) { return; }
    const int t = idx / n_out;
    const int row = idx - t * n_out;
    float v = partials[(size_t) t * (size_t) n_out + (size_t) row];
    for (int kc = 1; kc < kchunks; ++kc) {
        v += partials[((size_t) kc * (size_t) T + (size_t) t) * (size_t) n_out + (size_t) row];
    }
    if constexpr (RELU2) { v = iq_clamped_relu2(v); }
    y[(size_t) t * (size_t) y_stride + (size_t) row] = v;
}

// ---- MARLIN-DENSE-WMMA (5 <= T <= 16) ----------------------------------------------------------
// Fused FP16 Tensor-Core counterpart of the dp4a dense kernel above, over the SAME repacked
// MARLIN bytes. At T=16 the dp4a path does 16 integer dots per weight word (T=16 reuses each
// unpacked weight 16x): V100 __dp4a peaks at ~28 TOPS while FP16 Tensor Cores peak at 125 TFLOPS,
// and m=16 is exactly one wmma::mma_sync<16,16,16> tile — zero padding waste at T=16. For
// 5 <= T < 16 (e.g. PP C=12) the same tile runs with rows t >= T zero-filled in SMEM and only
// rows t < T stored: identical weight streaming/dequant and tile count (padding waste is MMA
// rows only, and MMA is a few percent of this kernel's wall time — see the C=12 report).
// (That is why the dp4a dense kernel stalls at ~73 GB/s on [3072,9216] while the MoE MARLIN
// dp4a kernel, at m<=2, reaches ~508 GB/s: at m=16 it is dp4a-COMPUTE bound, not bandwidth bound.)
// Each block owns one 128-row tile and a split-K super-block range [b0, b1) (same partitioning,
// partials scratch and reducer as the dp4a kernel). Per super-block: the raw MARLIN tile is
// streamed into SMEM exactly ONCE with coalesced __ldcs uint4 loads (next tile issued into
// registers at the top of the current super-block, so the global loads overlap the whole
// super-block's dequant+MMA; stored into the single raw buffer after the last slab's dequant
// readers are done — single buffer keeps static SMEM at 39 KB, under Volta's 48 KB limit,
// where a double buffer + FP16 tiles would not fit). Per BK=64 slab the weights are dequantized
// into SMEM FP16 (same decode math as iq_unpack_16_to_f16_d / the MARLIN dequantizer:
// db*q - minv in FP32, rounded to FP16) and the Q8_0 activations are converted fused into SMEM
// FP16 (q8 * xd per 32-block) — no global FP16 weight or activation writeback, no cuBLAS launch.
// Warp w computes output rows [w*16, w*16+16) x all 16 tokens: A = X[t][k] (row-major),
// B = W^T[k][n] read col-major from the [n][k] SMEM tile. Launch requires 5 <= T <= 16;
// rows T <= t < 16 are zero-filled in SMEM and never stored (output or partials).
template <uint32_t TYPE>
struct DenseMarlinWmmaSmem {
    static constexpr int SBPAD = MarlinTraits<TYPE>::SBPAD;
    __align__(16) uint8_t sWraw[128][SBPAD];  // one raw super-block tile: 128 rows x SBPAD
    __align__(16) __half  sWf[128][72];       // dequantized weights [row][k], BK=64 slab
    __align__(16) __half  sXf[16][72];        // fused FP16 activations [t][k], BK=64 slab
};

// 16 consecutive weights of sub-block ib (elements ib*32 + hb*16 ..) -> FP16, identical math to
// iq_unpack_16_to_f16_d (defined with the grouped WMMA kernels below): two iq_decode8_d groups
// (l = hb*2, hb*2+1), values db*q - minv rounded to FP16.
template <uint32_t TYPE>
__device__ __forceinline__ void dense_marlin_unpack16_f16(const uint8_t * __restrict__ blk, float d_raw,
                                                          float dmin_raw, int ib, int hb, __half * dst16) {
    uint4 * dst4 = reinterpret_cast<uint4 *>(dst16);
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8_d<TYPE, false, false>(blk, nullptr, d_raw, dmin_raw, ib, hb * 2 + g, wlo, whi, db, min_v);
        alignas(16) __half2 h2[4];
        if constexpr (IqTraits<TYPE>::HAS_MIN) {
            h2[0] = __floats2half2_rn(db * (float) (int8_t) (wlo)       - min_v, db * (float) (int8_t) (wlo >> 8)  - min_v);
            h2[1] = __floats2half2_rn(db * (float) (int8_t) (wlo >> 16) - min_v, db * (float) (int8_t) (wlo >> 24) - min_v);
            h2[2] = __floats2half2_rn(db * (float) (int8_t) (whi)       - min_v, db * (float) (int8_t) (whi >> 8)  - min_v);
            h2[3] = __floats2half2_rn(db * (float) (int8_t) (whi >> 16) - min_v, db * (float) (int8_t) (whi >> 24) - min_v);
        } else {
            h2[0] = __floats2half2_rn(db * (float) (int8_t) (wlo),        db * (float) (int8_t) (wlo >> 8));
            h2[1] = __floats2half2_rn(db * (float) (int8_t) (wlo >> 16),  db * (float) (int8_t) (wlo >> 24));
            h2[2] = __floats2half2_rn(db * (float) (int8_t) (whi),        db * (float) (int8_t) (whi >> 8));
            h2[3] = __floats2half2_rn(db * (float) (int8_t) (whi >> 16),  db * (float) (int8_t) (whi >> 24));
        }
        dst4[g] = *reinterpret_cast<const uint4 *>(h2);
    }
}

template <uint32_t TYPE, bool RELU2, bool DIRECT_OUT>
__global__ __launch_bounds__(256) void dense_iq_marlin_wmma_t16_kernel(
        const uint8_t * __restrict__ Wrep, const int8_t * __restrict__ xq, const float * __restrict__ xd,
        float * __restrict__ y, float * __restrict__ partials, int y_stride, int n_out, int n_in, int T,
        int kchunks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int SBPAD = MarlinTraits<TYPE>::SBPAD;
    constexpr int CHUNKS = 128 * SBPAD / 16;           // uint4 chunks per weight tile (896 / 1152)
    constexpr int LOAD_ITERS = (CHUNKS + 255) / 256;   // per-thread staging registers (4 / 5)
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = n_in >> 8;
    const int rtiles = n_out >> 7;
    const int kc = (int) blockIdx.x / rtiles;
    const int rt = (int) blockIdx.x % rtiles;
    const int sbs = (nb + kchunks - 1) / kchunks;
    const int b0 = kc * sbs;
    const int b1 = min(nb, b0 + sbs);
    if (b0 >= b1) {  // empty split-K chunk: write the zero partials slice (see dp4a kernel)
        if constexpr (!DIRECT_OUT) {
            if (tid < 128) {
                const int zrow = (rt << 7) + tid;
                for (int t = 0; t < 16 && t < T; ++t) {
                    partials[((size_t) kc * (size_t) T + (size_t) t) * (size_t) n_out + (size_t) zrow] = 0.0f;
                }
            }
        }
        return;
    }
    const size_t tile_bytes = (size_t) (128 * SBPAD);
    const int32_t * xq32 = reinterpret_cast<const int32_t *>(xq);
    const size_t xq_st = (size_t) (n_in >> 2);
    const size_t xd_st = (size_t) (n_in >> 5);
    // Epilogue accumulator scratch overlays the tiles (like the grouped WMMA kernels' union):
    // safe because the last slab's closing __syncthreads() leaves every warp past its final
    // MMA read of sWf/sXf before any warp stores its fragment.
    __shared__ __align__(16) union {
        DenseMarlinWmmaSmem<TYPE> t;
        float warpC[8 * 256];
    } smu;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int rr = tid >> 1;   // 0..127 weight rows (dequant thread row)
    const int hb = tid & 1;    // 0..1 half sub-block (16 elems)

    uint4 next_regs[LOAD_ITERS];
    marlin_load_regs<CHUNKS, LOAD_ITERS>(Wrep + ((size_t) b0 * (size_t) rtiles + (size_t) rt) * tile_bytes, tid, next_regs);
    marlin_store_regs<CHUNKS, LOAD_ITERS>(&smu.t.sWraw[0][0], tid, next_regs);
    __syncthreads();

    for (int b = b0; b < b1; ++b) {
        if (b + 1 < b1) {
            // Issue the next super-block's coalesced loads into registers now; they stay in
            // flight across this super-block's dequant+MMA and land in SMEM below.
            marlin_load_regs<CHUNKS, LOAD_ITERS>(
                Wrep + ((size_t) (b + 1) * (size_t) rtiles + (size_t) rt) * tile_bytes, tid, next_regs);
        }
        const uint8_t * rowp = &smu.t.sWraw[rr][0];
        float d_raw = 0.0f, dmin_raw = 0.0f;
        if constexpr (TYPE == T_Q4_K) {
            d_raw = iq_load_f16(rowp);
            dmin_raw = iq_load_f16(rowp + 2);
        } else {
            d_raw = iq_load_f16(rowp + 108);
        }
        #pragma unroll
        for (int slab = 0; slab < 4; ++slab) {  // 4 BK=64 slabs per 256-element super-block
            #pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                dense_marlin_unpack16_f16<TYPE>(rowp, d_raw, dmin_raw, slab * 2 + bi, hb,
                                                &smu.t.sWf[rr][bi * 32 + hb * 16]);
            }
            if (tid < 128) {  // fused Q8_0 -> FP16 activation slice: [16][64], xd folded in
                const int t = tid >> 3;
                const int kc8 = (tid & 7) * 8;
                alignas(16) __half hv[8];
                if (t < T) {
                    const int kbase = b * 256 + slab * 64 + kc8;
                    const uint2 xv = iq_ldg_u32x2(reinterpret_cast<const uint64_t *>(
                        xq32 + (size_t) t * xq_st + (size_t) (kbase >> 2)));
                    const float sc0 = __ldg(xd + (size_t) t * xd_st + (size_t) (b * 8 + slab * 2));
                    const float sc1 = __ldg(xd + (size_t) t * xd_st + (size_t) (b * 8 + slab * 2 + 1));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t word = (j < 4) ? xv.x : xv.y;
                        const int q = (int) (int8_t) ((word >> (8 * (j & 3))) & 0xffu);
                        hv[j] = __float2half_rn((float) q * ((kc8 + j < 32) ? sc0 : sc1));
                    }
                } else {
                    // Padding rows (T <= t < 16): the MMA tile is always 16 rows, so zero-fill
                    // SMEM instead of loading X rows that do not exist (xq/xd hold only T rows).
                    // The epilogue stores only rows t < T, so these rows are pure padding waste.
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) { hv[j] = __float2half_rn(0.0f); }
                }
                *reinterpret_cast<uint4 *>(&smu.t.sXf[t][kc8]) = *reinterpret_cast<const uint4 *>(hv);
            }
            __syncthreads();
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::load_matrix_sync(fa, &smu.t.sXf[0][kk], 72);
                wmma::load_matrix_sync(fb, &smu.t.sWf[warp * 16][kk], 72);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            __syncthreads();
        }
        if (b + 1 < b1) {  // last slab's dequant readers are done (sync above): land next tile
            marlin_store_regs<CHUNKS, LOAD_ITERS>(&smu.t.sWraw[0][0], tid, next_regs);
            __syncthreads();
        }
    }

    // Fragment C is [t][n] (rows = tokens, cols = output rows); mem_col_major index = n*16 + t.
    float * warp_C = smu.warpC + warp * 256;
    wmma::store_matrix_sync(warp_C, acc, 16, wmma::mem_col_major);
    __syncwarp();
    const int row0 = (rt << 7) + warp * 16;
    for (int e = lane; e < 256; e += 32) {
        const int t = e & 15;
        const int row = row0 + (e >> 4);
        if (t < T) {
            float v = warp_C[e];
            if constexpr (DIRECT_OUT) {
                if constexpr (RELU2) { v = iq_clamped_relu2(v); }
                y[(size_t) t * (size_t) y_stride + (size_t) row] = v;
            } else {
                partials[((size_t) kc * (size_t) T + (size_t) t) * (size_t) n_out + (size_t) row] = v;
            }
        }
    }
#else
    (void) Wrep; (void) xq; (void) xd; (void) y; (void) partials; (void) y_stride;
    (void) n_out; (void) n_in; (void) T; (void) kchunks;
#endif
}

struct MarlinMulti4 {
    const uint8_t * Wrep[4];
    float * y[4];
    int n_out[4];
    int y_stride[4];
    int rt_off[5];   // cumulative rtiles: rt_off[0]=0 .. rt_off[n_mats]=tot_rtiles
    int row_off[5];  // cumulative rows: row_off[0]=0 .. row_off[n_mats]=tot_out
    int n_mats;
};

// Fused multi-matrix MARLIN-DENSE-WMMA (2..4 same-type matrices sharing xq/xd, e.g. GDP wq+wk+wv+wgate).
// Combines rtiles across all matrices into one full-occupancy WMMA launch + one scatter-reduce.
template <uint32_t TYPE>
__global__ __launch_bounds__(256) void dense_iq_marlin_wmma_t16_multi4_kernel(
        MarlinMulti4 p, const int8_t * __restrict__ xq, const float * __restrict__ xd,
        float * __restrict__ partials, int n_in, int T, int kchunks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr int SBPAD = MarlinTraits<TYPE>::SBPAD;
    constexpr int CHUNKS = 128 * SBPAD / 16;
    constexpr int LOAD_ITERS = (CHUNKS + 255) / 256;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = n_in >> 8;
    const int tot_rt = p.rt_off[p.n_mats];
    const int tot_out = p.row_off[p.n_mats];
    const int kc = (int) blockIdx.x / tot_rt;
    const int rt_g = (int) blockIdx.x % tot_rt;
    int m = 0;
    while (m + 1 < p.n_mats && rt_g >= p.rt_off[m + 1]) { ++m; }
    const int rt = rt_g - p.rt_off[m];
    const int rtiles_m = p.n_out[m] >> 7;
    const uint8_t * Wrep = p.Wrep[m];
    const int sbs = (nb + kchunks - 1) / kchunks;
    const int b0 = kc * sbs;
    const int b1 = min(nb, b0 + sbs);
    if (b0 >= b1) {
        if (tid < 128) {
            const int zrow = (rt_g << 7) + tid;
            for (int t = 0; t < 16 && t < T; ++t) {
                partials[((size_t) kc * (size_t) T + (size_t) t) * (size_t) tot_out + (size_t) zrow] = 0.0f;
            }
        }
        return;
    }
    const size_t tile_bytes = (size_t) (128 * SBPAD);
    const int32_t * xq32 = reinterpret_cast<const int32_t *>(xq);
    const size_t xq_st = (size_t) (n_in >> 2);
    const size_t xd_st = (size_t) (n_in >> 5);
    __shared__ __align__(16) union {
        DenseMarlinWmmaSmem<TYPE> t;
        float warpC[8 * 256];
    } smu;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int rr = tid >> 1;
    const int hb = tid & 1;

    uint4 next_regs[LOAD_ITERS];
    marlin_load_regs<CHUNKS, LOAD_ITERS>(Wrep + ((size_t) b0 * (size_t) rtiles_m + (size_t) rt) * tile_bytes, tid, next_regs);
    marlin_store_regs<CHUNKS, LOAD_ITERS>(&smu.t.sWraw[0][0], tid, next_regs);
    __syncthreads();

    for (int b = b0; b < b1; ++b) {
        if (b + 1 < b1) {
            marlin_load_regs<CHUNKS, LOAD_ITERS>(
                Wrep + ((size_t) (b + 1) * (size_t) rtiles_m + (size_t) rt) * tile_bytes, tid, next_regs);
        }
        const uint8_t * rowp = &smu.t.sWraw[rr][0];
        float d_raw = 0.0f, dmin_raw = 0.0f;
        if constexpr (TYPE == T_Q4_K) {
            d_raw = iq_load_f16(rowp);
            dmin_raw = iq_load_f16(rowp + 2);
        } else {
            d_raw = iq_load_f16(rowp + 108);
        }
        #pragma unroll
        for (int slab = 0; slab < 4; ++slab) {
            #pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                dense_marlin_unpack16_f16<TYPE>(rowp, d_raw, dmin_raw, slab * 2 + bi, hb,
                                                &smu.t.sWf[rr][bi * 32 + hb * 16]);
            }
            if (tid < 128) {
                const int t = tid >> 3;
                const int kc8 = (tid & 7) * 8;
                alignas(16) __half hv[8];
                if (t < T) {
                    const int kbase = b * 256 + slab * 64 + kc8;
                    const uint2 xv = iq_ldg_u32x2(reinterpret_cast<const uint64_t *>(
                        xq32 + (size_t) t * xq_st + (size_t) (kbase >> 2)));
                    const float sc0 = __ldg(xd + (size_t) t * xd_st + (size_t) (b * 8 + slab * 2));
                    const float sc1 = __ldg(xd + (size_t) t * xd_st + (size_t) (b * 8 + slab * 2 + 1));
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t word = (j < 4) ? xv.x : xv.y;
                        const int q = (int) (int8_t) ((word >> (8 * (j & 3))) & 0xffu);
                        hv[j] = __float2half_rn((float) q * ((kc8 + j < 32) ? sc0 : sc1));
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) { hv[j] = __float2half_rn(0.0f); }
                }
                *reinterpret_cast<uint4 *>(&smu.t.sXf[t][kc8]) = *reinterpret_cast<const uint4 *>(hv);
            }
            __syncthreads();
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::load_matrix_sync(fa, &smu.t.sXf[0][kk], 72);
                wmma::load_matrix_sync(fb, &smu.t.sWf[warp * 16][kk], 72);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            __syncthreads();
        }
        if (b + 1 < b1) {
            marlin_store_regs<CHUNKS, LOAD_ITERS>(&smu.t.sWraw[0][0], tid, next_regs);
            __syncthreads();
        }
    }

    float * warp_C = smu.warpC + warp * 256;
    wmma::store_matrix_sync(warp_C, acc, 16, wmma::mem_col_major);
    __syncwarp();
    const int row0 = (rt_g << 7) + warp * 16;
    for (int e = lane; e < 256; e += 32) {
        const int t = e & 15;
        const int row = row0 + (e >> 4);
        if (t < T) {
            partials[((size_t) kc * (size_t) T + (size_t) t) * (size_t) tot_out + (size_t) row] = warp_C[e];
        }
    }
#else
    (void) p; (void) xq; (void) xd; (void) partials; (void) n_in; (void) T; (void) kchunks;
#endif
}

__global__ void dense_iq_marlin_reduce_multi4_kernel(MarlinMulti4 p, const float * __restrict__ partials,
                                                     int T, int kchunks) {
    const int tot_out = p.row_off[p.n_mats];
    const int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (idx >= T * tot_out) { return; }
    const int t = idx / tot_out;
    const int r = idx - t * tot_out;
    float sum = 0.0f;
    const size_t slice = (size_t) T * (size_t) tot_out;
    for (int kc = 0; kc < kchunks; ++kc) {
        sum += partials[(size_t) kc * slice + (size_t) idx];
    }
    int m = 0;
    while (m + 1 < p.n_mats && r >= p.row_off[m + 1]) { ++m; }
    const int rl = r - p.row_off[m];
    p.y[m][(size_t) t * (size_t) p.y_stride[m] + (size_t) rl] = sum;
}

// MARLIN-layout dequantize-to-FP16 (prefill TC path over repacked dense matrices): identical
// decode/store to dequant_iq_to_f16_kernel, but the super-block pointer is formed in MARLIN
// addressing [b][rowtile][128 rows][SBPAD] (the padded row holds the legacy block bytes first).
// Any row0 chunk is supported; n_out (the full matrix row count) fixes the row-tile pitch.
template <uint32_t TYPE, bool Vec = false>
__global__ void dequant_iq_to_f16_marlin_kernel(const uint8_t * __restrict__ W, __half * __restrict__ dst,
                                                int row0, int n_rows, int n_in, int n_out, float w_scale) {
    constexpr int SBPAD = MarlinTraits<TYPE>::SBPAD;
    const int nb256 = n_in >> 8;
    const int rtiles = n_out >> 7;
    const int warp  = (int) threadIdx.x >> 5;
    const int lane  = (int) threadIdx.x & 31;
    const int blk_g = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    const int tot_b = n_rows * nb256;
    if (blk_g >= tot_b) { return; }

    const int lr  = blk_g / nb256;
    const int b   = blk_g - lr * nb256;
    const int gr  = row0 + lr;
    const int ib  = lane >> 2;
    const int l   = lane & 3;
    const uint8_t * blk = W + ((size_t) b * (size_t) rtiles + (size_t) (gr >> 7)) * (size_t) (128 * SBPAD) +
                              (size_t) (gr & 127) * (size_t) SBPAD;

    const float d0  = iq_warp_load_d<TYPE>(blk, lane);
    const float dm0 = iq_warp_load_dmin<TYPE>(blk, lane);
    int32_t wlo = 0, whi = 0;
    float   db = 0.0f, min_v = 0.0f;
    iq_decode8_warp_d<TYPE, false, Vec>(blk, nullptr, d0, dm0, ib, l, wlo, whi, db, min_v);

    const float sc_db = db * w_scale;
    alignas(16) __half h[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float q0 = (float) (int8_t) ((wlo >> (8 * j)) & 0xff);
        const float q1 = (float) (int8_t) ((whi >> (8 * j)) & 0xff);
        if constexpr (IqTraits<TYPE>::HAS_MIN) {
            const float sc_min = min_v * w_scale;
            h[j]     = __float2half(sc_db * q0 - sc_min);
            h[j + 4] = __float2half(sc_db * q1 - sc_min);
        } else {
            h[j]     = __float2half(sc_db * q0);
            h[j + 4] = __float2half(sc_db * q1);
        }
    }
    __half * out = dst + (size_t) lr * (size_t) n_in + (size_t) b * 256u + (size_t) lane * 8u;
    *reinterpret_cast<uint4 *>(out) = *reinterpret_cast<const uint4 *>(h);
}

// Grow-only split-K partials scratch, per-device (reused across calls/shapes and safe under
// CUDA Graph capture once pre-allocated). On first non-captured use on a device, allocate at
// least 4M floats (16 MiB) so subsequent captured TP=4 graphs (up to kchunks=16, T=16,
// n_out=16384) reuse the buffer with full split-K occupancy instead of falling back to kchunks=1.
static float * g_dense_marlin_partials[16] = {nullptr};
static size_t g_dense_marlin_partials_cap[16] = {0};
static std::mutex g_dense_marlin_partials_mu;

static float * dense_marlin_partials_ensure(int dev, size_t elems, bool allow_alloc) {
    if (dev < 0 || dev >= 16) { return nullptr; }
    std::lock_guard<std::mutex> lk(g_dense_marlin_partials_mu);
    if (g_dense_marlin_partials[dev] && elems <= g_dense_marlin_partials_cap[dev]) {
        return g_dense_marlin_partials[dev];
    }
    if (!allow_alloc) { return nullptr; }
    const size_t min_elems = (size_t) 4 * 1024 * 1024;
    const size_t alloc_elems = elems > min_elems ? elems : min_elems;
    (void) cudaSetDevice(dev);
    if (g_dense_marlin_partials[dev]) {
        (void) cudaFree(g_dense_marlin_partials[dev]);
        g_dense_marlin_partials[dev] = nullptr;
        g_dense_marlin_partials_cap[dev] = 0;
    }
    float * p = nullptr;
    if (cudaMalloc(&p, alloc_elems * sizeof(float)) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
    g_dense_marlin_partials[dev] = p;
    g_dense_marlin_partials_cap[dev] = alloc_elems;
    return p;
}

// Effective split-K chunk count for sbs = ceil(nb / kchunks): when kchunks does not divide
// nb evenly the trailing chunks are empty (nb=12, kchunks=5 -> sbs=3 -> chunk 4 covers
// nothing). Clamping to ceil(nb/sbs) launches/reduces only chunks that write partials.
static int dense_marlin_eff_kchunks(int nb, int kchunks) {
    if (kchunks < 1) { kchunks = 1; }
    if (kchunks > nb) { kchunks = nb; }
    const int sbs = (nb + kchunks - 1) / kchunks;
    const int eff = (nb + sbs - 1) / sbs;
    return eff < kchunks ? eff : kchunks;
}

template <uint32_t TYPE, int NT>
static bool launch_dense_marlin_nt(const uint8_t * Wrep, const int8_t * xq, const float * xd, float * y,
                                   float * partials, int y_stride, int n_out, int n_in, int T, bool relu2,
                                   int kchunks, cudaStream_t st) {
    const unsigned blocks = (unsigned) ((n_out >> 7) * kchunks);
    if (partials) {
        if (relu2) {
            dense_iq_marlin_gemv_dp4a_kernel<TYPE, NT, true, false><<<blocks, 256, 0, st>>>(
                Wrep, xq, xd, y, partials, y_stride, n_out, n_in, T, kchunks);
        } else {
            dense_iq_marlin_gemv_dp4a_kernel<TYPE, NT, false, false><<<blocks, 256, 0, st>>>(
                Wrep, xq, xd, y, partials, y_stride, n_out, n_in, T, kchunks);
        }
        if (cudaGetLastError() != cudaSuccess) { return false; }
        const unsigned rblocks = (unsigned) iq_grid_for(T * n_out, 256);
        if (relu2) {
            dense_iq_marlin_reduce_kernel<true><<<rblocks, 256, 0, st>>>(partials, y, y_stride, n_out, T, kchunks);
        } else {
            dense_iq_marlin_reduce_kernel<false><<<rblocks, 256, 0, st>>>(partials, y, y_stride, n_out, T, kchunks);
        }
    } else {
        if (relu2) {
            dense_iq_marlin_gemv_dp4a_kernel<TYPE, NT, true, true><<<blocks, 256, 0, st>>>(
                Wrep, xq, xd, y, nullptr, y_stride, n_out, n_in, T, kchunks);
        } else {
            dense_iq_marlin_gemv_dp4a_kernel<TYPE, NT, false, true><<<blocks, 256, 0, st>>>(
                Wrep, xq, xd, y, nullptr, y_stride, n_out, n_in, T, kchunks);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

template <uint32_t TYPE>
static bool launch_dense_marlin_impl(const uint8_t * Wrep, const int8_t * xq, const float * xd, float * y,
                                     int y_stride, int n_out, int n_in, int T, bool relu2, cudaStream_t st) {
    const int rtiles = n_out >> 7;
    const int nb = n_in >> 8;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    static int sm_counts[16] = {0};
    int n_sm = 80;
    if (dev >= 0 && dev < 16) {
        if (sm_counts[dev] <= 0) {
            int v = 0;
            if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && v > 0) { sm_counts[dev] = v; }
        }
        if (sm_counts[dev] > 0) { n_sm = sm_counts[dev]; }
    }
    // Split-K only far enough to fill ~2 CTAs/SM; every weight super-block is read exactly once.
    int kchunks = ((2 * n_sm) + rtiles - 1) / rtiles;
    kchunks = dense_marlin_eff_kchunks(nb, kchunks);
    float * partials = nullptr;
    if (kchunks > 1) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const bool capturing = cudaStreamIsCapturing(st, &cap_status) == cudaSuccess &&
                               cap_status != cudaStreamCaptureStatusNone;
        partials = dense_marlin_partials_ensure(dev, (size_t) kchunks * (size_t) T * (size_t) n_out, !capturing);
        if (!partials) { kchunks = 1; }
    }
    if (T == 1) {
        return launch_dense_marlin_nt<TYPE, 1>(Wrep, xq, xd, y, partials, y_stride, n_out, n_in, T, relu2, kchunks, st);
    }
    if (T == 2) {
        return launch_dense_marlin_nt<TYPE, 2>(Wrep, xq, xd, y, partials, y_stride, n_out, n_in, T, relu2, kchunks, st);
    }
    if (T == 3) {
        return launch_dense_marlin_nt<TYPE, 3>(Wrep, xq, xd, y, partials, y_stride, n_out, n_in, T, relu2, kchunks, st);
    }
    if (T == 4) {
        return launch_dense_marlin_nt<TYPE, 4>(Wrep, xq, xd, y, partials, y_stride, n_out, n_in, T, relu2, kchunks, st);
    }
    if (T <= 8) {
        return launch_dense_marlin_nt<TYPE, 8>(Wrep, xq, xd, y, partials, y_stride, n_out, n_in, T, relu2, kchunks, st);
    }
    return launch_dense_marlin_nt<TYPE, 16>(Wrep, xq, xd, y, partials, y_stride, n_out, n_in, T, relu2, kchunks, st);
}

// MARLIN-DENSE-WMMA launcher (5 <= T <= 16): same split-K policy as the dp4a impl (target ~2
// CTAs/SM so rtiles*kchunks fills the GPU: [3072,9216] -> 24 rtiles -> eff 6 chunks = 144
// blocks; [4096,3072] -> 32 rtiles -> eff 4 chunks = 128 blocks on an 80-SM V100), same
// grow-only partials scratch and reducer. Under stream capture (or if the scratch allocation
// fails) kchunks falls back to 1 with direct output, exactly like the dp4a impl.
template <uint32_t TYPE>
static bool launch_dense_marlin_wmma_impl(const uint8_t * Wrep, const int8_t * xq, const float * xd, float * y,
                                          int y_stride, int n_out, int n_in, int T, bool relu2, cudaStream_t st) {
    const int rtiles = n_out >> 7;
    const int nb = n_in >> 8;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    static int sm_counts[16] = {0};
    int n_sm = 80;
    if (dev >= 0 && dev < 16) {
        if (sm_counts[dev] <= 0) {
            int v = 0;
            if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && v > 0) { sm_counts[dev] = v; }
        }
        if (sm_counts[dev] > 0) { n_sm = sm_counts[dev]; }
    }
    int kchunks = ((2 * n_sm) + rtiles - 1) / rtiles;
    kchunks = dense_marlin_eff_kchunks(nb, kchunks);
    float * partials = nullptr;
    if (kchunks > 1) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const bool capturing = cudaStreamIsCapturing(st, &cap_status) == cudaSuccess &&
                               cap_status != cudaStreamCaptureStatusNone;
        partials = dense_marlin_partials_ensure(dev, (size_t) kchunks * (size_t) T * (size_t) n_out, !capturing);
        if (!partials) { kchunks = 1; }
    }
    const unsigned blocks = (unsigned) (rtiles * kchunks);
    if (partials) {
        if (relu2) {
            dense_iq_marlin_wmma_t16_kernel<TYPE, true, false><<<blocks, 256, 0, st>>>(
                Wrep, xq, xd, y, partials, y_stride, n_out, n_in, T, kchunks);
        } else {
            dense_iq_marlin_wmma_t16_kernel<TYPE, false, false><<<blocks, 256, 0, st>>>(
                Wrep, xq, xd, y, partials, y_stride, n_out, n_in, T, kchunks);
        }
        if (cudaGetLastError() != cudaSuccess) { return false; }
        const unsigned rblocks = (unsigned) iq_grid_for(T * n_out, 256);
        if (relu2) {
            dense_iq_marlin_reduce_kernel<true><<<rblocks, 256, 0, st>>>(partials, y, y_stride, n_out, T, kchunks);
        } else {
            dense_iq_marlin_reduce_kernel<false><<<rblocks, 256, 0, st>>>(partials, y, y_stride, n_out, T, kchunks);
        }
    } else {
        if (relu2) {
            dense_iq_marlin_wmma_t16_kernel<TYPE, true, true><<<blocks, 256, 0, st>>>(
                Wrep, xq, xd, y, nullptr, y_stride, n_out, n_in, T, kchunks);
        } else {
            dense_iq_marlin_wmma_t16_kernel<TYPE, false, true><<<blocks, 256, 0, st>>>(
                Wrep, xq, xd, y, nullptr, y_stride, n_out, n_in, T, kchunks);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

// ---- Host-side repack cache (one entry per tensor identity per device) -------------------------
// Contiguous (table == nullptr): direct eid-indexed pool (slot == eid), host packed_of[] dirty
// tracking from a per-call routed-id snapshot; steady state launches ONLY the fast gemv kernel.
// Table mode: device arrays + ring slots driven by the parallel prepare kernel and a persistent
// repack kernel. Pool sizing is host-side from max_u subject to budget (the previous pinned
// cursor-mirror growth check could never fire: the device cursor wraps modulo cap_slots).
struct MarlinEntry {
    int dev = 0;
    uint32_t type = 0;
    const uint8_t * W = nullptr;
    const uint8_t * const * table = nullptr;
    uint64_t expert_stride = 0;
    int n_in = 0;
    int n_out = 0;
    uint64_t rep_stride = 0;
    bool failed = false;             // device-array allocation failed: legacy for this tensor
    bool arrays_ready = false;
    bool need_array_reset = true;    // slots/srcs/table2/state/counters must be (re)zeroed on stream
    int cap_exp = 16384;             // table mode: eid-indexed device arrays; larger eids use fallback
    int32_t * slots_d = nullptr;     // [cap_exp] slot per eid, -1 = none
    const uint8_t ** srcs_d = nullptr;   // [cap_exp] source pointer at repack time (table mode)
    const uint8_t ** table2_d = nullptr; // [cap_exp] repacked base per eid (null = legacy fallback)
    int32_t * state_d = nullptr;     // [cap_exp] gen<<2 | routed state, written by prepare
    int32_t * owner_d = nullptr;     // [cap_slots] eid owning each pool slot (table ring)
    uint8_t * pool = nullptr;        // table: cap_slots ring slots; direct: cap_exp_direct eid slots
    int cap_slots = 0;               // table-mode ring capacity (slots)
    int pool_elems = 0;              // allocated rep_stride slots in pool (mode-specific count)
    int32_t * dirty_d = nullptr;     // [dirty_cap] dirty eid list
    int dirty_cap = 0;
    int32_t * counters_d = nullptr;  // [0]=ring cursor [1]=dirty_n [2]=prepare gen [3]=repack work
    int cap_exp_direct = 0;          // direct mode: pool indexed by eid < cap_exp_direct (slot == eid)
    std::vector<char> packed_of;     // direct mode: [cap_exp_direct] host packed flags
    uint64_t last_use = 0;
};

static std::vector<MarlinEntry> g_marlin_cache;
static uint64_t g_marlin_use_counter = 0;

static uint64_t marlin_budget_bytes() {
    static const uint64_t bytes = [] {
        uint64_t mb = 2048ull;  // pre-regression default; allocation failure is retryable (never poisons)
        const char * v = std::getenv("MAYA_NC_MOE_MARLIN_BUDGET_MB");
        if (v && *v) {
            const long parsed = std::atol(v);
            if (parsed > 0) { mb = (uint64_t) parsed; }
        }
        return mb * 1024ull * 1024ull;
    }();
    return bytes;
}

static int marlin_pow2_at_least(int n, int minv) {
    int c = minv;
    while (c < n) { c <<= 1; }
    return c;
}

static uint64_t marlin_pool_total_bytes() {
    uint64_t t = 0;
    for (const MarlinEntry & e : g_marlin_cache) {
        if (e.pool) { t += (uint64_t) e.pool_elems * e.rep_stride; }
    }
    return t;
}

// Free an entry's pool (slot data becomes unreachable; the entry re-inits on next use). Device
// arrays survive unless the caller also resets them (done lazily via need_array_reset).
static void marlin_evict_entry(MarlinEntry & e) {
    if (e.pool) { (void) cudaFree(e.pool); }
    if (e.owner_d) { (void) cudaFree(e.owner_d); }
    e.pool = nullptr;
    e.owner_d = nullptr;
    e.cap_slots = 0;
    e.pool_elems = 0;
    e.cap_exp_direct = 0;
    e.packed_of.clear();
    e.need_array_reset = true;
}

// Evict least-recently-used same-device entries idle for >64 marlin calls (about a PP round of
// up/down calls) until `need` more pool bytes fit the budget. Recently-used entries are never
// evicted, so a layer walk cannot thrash entries it is about to reuse this round.
static bool marlin_evict_to_fit(int keep_idx, int dev, uint64_t need) {
    const uint64_t budget = marlin_budget_bytes();
    while (marlin_pool_total_bytes() + need > budget) {
        int victim = -1;
        uint64_t oldest = ~0ull;
        for (int i = 0; i < (int) g_marlin_cache.size(); ++i) {
            if (i == keep_idx) { continue; }
            MarlinEntry & e = g_marlin_cache[(size_t) i];
            if (e.dev != dev || e.failed || !e.pool) { continue; }
            if (g_marlin_use_counter - e.last_use <= 64ull) { continue; }
            if (e.last_use < oldest) { oldest = e.last_use; victim = i; }
        }
        if (victim < 0) { return false; }
        marlin_evict_entry(g_marlin_cache[(size_t) victim]);
    }
    return true;
}

static int marlin_sm_count(int dev) {
    static int cache[64] = {};
    static bool ready[64] = {};
    if (dev < 0 || dev >= 64) { return 80; }
    if (!ready[dev]) {
        cudaDeviceProp prop{};
        cache[dev] = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.multiProcessorCount > 0)
                         ? prop.multiProcessorCount : 80;
        ready[dev] = true;
    }
    return cache[dev];
}

// Device-side prepare (1 block x 256 threads): phase 1 (parallel over routed experts) stamps
// routed state and collects the dirty list via atomic append; phase 2 (thread 0) assigns ring
// slots (owners not routed this call preferred; owners routed-and-clean protected last-resort).
// Experts without a slot keep table2 == nullptr and take the in-kernel legacy fallback.
__global__ __launch_bounds__(256) void marlin_prepare_kernel(const int32_t * __restrict__ uniq_eids,
                                       const int32_t * __restrict__ d_n_uniq, int max_u,
                                       const uint8_t * __restrict__ W,
                                       const uint8_t * const * __restrict__ table, uint64_t expert_stride,
                                       int32_t * __restrict__ slots, const uint8_t ** __restrict__ srcs,
                                       const uint8_t ** __restrict__ table2, int32_t * __restrict__ state,
                                       int32_t * __restrict__ owner, int32_t * __restrict__ dirty,
                                       int32_t * __restrict__ counters, int cap_exp, int cap_slots,
                                       int dirty_cap, uint8_t * __restrict__ pool, uint64_t rep_stride) {
    if ((int) blockIdx.x != 0) { return; }
    const int tid = (int) threadIdx.x;
    __shared__ int s_gen;
    if (tid == 0) {
        counters[1] = 0;  // dirty_n
        counters[3] = 0;  // persistent repack work counter
        counters[2] += 1;
        s_gen = counters[2];
    }
    __syncthreads();
    const int gen = s_gen;
    const int nu = *d_n_uniq;
    const int nproc = nu < max_u ? nu : max_u;
    for (int u = tid; u < nproc; u += (int) blockDim.x) {
        const int32_t eid = uniq_eids[u];
        if (eid < 0 || eid >= cap_exp) { continue; }
        const uint8_t * src = table ? table[eid] : (W + (uint64_t) (uint32_t) eid * expert_stride);
        if (!src) {
            slots[eid] = -1;
            srcs[eid] = nullptr;
            table2[eid] = nullptr;
            state[eid] = gen * 4 + 1;
            continue;
        }
        if (slots[eid] >= 0 && !(table && srcs[eid] != src)) {
            state[eid] = gen * 4 + 1;  // routed, clean, keeps its slot (evictable last)
            table2[eid] = pool + (uint64_t) (uint32_t) slots[eid] * rep_stride;
        } else {
            table2[eid] = nullptr;  // until phase 2 assigns a fresh slot (also covers dirty overflow)
            const int di = atomicAdd(&counters[1], 1);
            if (di < dirty_cap) { dirty[di] = eid; }
            srcs[eid] = src;
            state[eid] = gen * 4 + ((slots[eid] >= 0) ? 2 : 3);  // 2 = keeps slot, 3 = needs slot
        }
    }
    __syncthreads();
    if (tid != 0) { return; }
    int cursor = counters[0];
    const int ndirty = counters[1] < dirty_cap ? counters[1] : dirty_cap;
    for (int di = 0; di < ndirty; ++di) {
        const int32_t eid = dirty[di];
        if (slots[eid] >= 0) {
            table2[eid] = pool + (uint64_t) (uint32_t) slots[eid] * rep_stride;
            continue;
        }
        int chosen = -1;
        int fallback_slot = -1;
        for (int probe = 0; probe < cap_slots; ++probe) {
            const int slot = (cursor + probe) % cap_slots;
            const int32_t old = owner[slot];
            if (old < 0 || old == eid) { chosen = slot; break; }
            if (old >= cap_exp) { chosen = slot; break; }
            const int32_t ost = state[old];
            const bool old_routed = (ost >> 2) == gen;
            const bool old_protected = old_routed && ((ost & 3) == 2);
            if (!old_routed) { chosen = slot; break; }
            if (!old_protected && fallback_slot < 0) { fallback_slot = slot; }
        }
        if (chosen < 0) { chosen = fallback_slot; }
        if (chosen < 0) {  // every slot protected this call: leave unassigned (legacy fallback)
            table2[eid] = nullptr;
            continue;
        }
        const int32_t old = owner[chosen];
        if (old >= 0 && old != eid && old < cap_exp) {
            slots[old] = -1;
            srcs[old] = nullptr;
            table2[old] = nullptr;
        }
        owner[chosen] = eid;
        slots[eid] = chosen;
        state[eid] = gen * 4 + 2;
        cursor = chosen + 1;
        table2[eid] = pool + (uint64_t) (uint32_t) chosen * rep_stride;
    }
    counters[0] = cursor;
}

template <uint32_t TYPE, bool IS_UP>
static bool launch_marlin_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                               int n_in, int n_out, int k, int max_u,
                               const int32_t * uniq_eids, const int32_t * exp_off,
                               const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                               const float * wts, const int8_t * xq, const float * xd,
                               float * y, bool wave_local, cudaStream_t st) {
    if (max_u <= 0 || n_out <= 0 || n_in <= 0 || !uniq_eids || !exp_off || !sorted_pairs || !d_n_uniq || !xq || !xd || !y) {
        marlin_diag_note(MARLIN_DIAG_OTHER_FB);
        return false;
    }
    if ((n_out & 127) != 0 || (n_in & 255) != 0 || n_in > 4096) { marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
    if constexpr (!IS_UP) {
        if (!wts) { marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
    } else {
        if (k <= 0) { marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
    constexpr int SBPAD = MarlinTraits<TYPE>::SBPAD;
    const int nb = n_in >> 8;
    const int rtiles = n_out >> 7;
    const uint64_t rep_stride = (uint64_t) nb * (uint64_t) rtiles * (uint64_t) (128 * SBPAD);

    // Find or create the cache entry for this tensor identity.
    int eidx = -1;
    for (int i = 0; i < (int) g_marlin_cache.size(); ++i) {
        const MarlinEntry & e = g_marlin_cache[(size_t) i];
        if (e.dev == dev && e.type == TYPE && e.W == W && e.table == table &&
            e.expert_stride == expert_stride && e.n_in == n_in && e.n_out == n_out) {
            eidx = i;
            break;
        }
    }
    if (eidx < 0) {
        MarlinEntry e;
        e.dev = dev;
        e.type = TYPE;
        e.W = W;
        e.table = table;
        e.expert_stride = expert_stride;
        e.n_in = n_in;
        e.n_out = n_out;
        e.rep_stride = rep_stride;
        g_marlin_cache.push_back(std::move(e));
        eidx = (int) g_marlin_cache.size() - 1;
    }
    MarlinEntry & ent = g_marlin_cache[(size_t) eidx];
    if (ent.failed) { marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
    ent.last_use = ++g_marlin_use_counter;

    const int sm_count = marlin_sm_count(dev);

    if (!table) {
        // ---- Contiguous tensor (TP shards, standalone tests): host-snapshot direct mode. ----
        // Sync the caller's stream so the routed-id snapshot is coherent; experts never seen
        // before are repacked once into eid-indexed slots (slot == eid). Steady state (all
        // routed eids packed) launches ONLY the fast gemv kernel — no prepare, no repack.
        if (cudaStreamSynchronize(st) != cudaSuccess) { (void) cudaGetLastError(); marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
        int32_t h_nuniq = 0;
        if (cudaMemcpy(&h_nuniq, d_n_uniq, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            marlin_diag_note(MARLIN_DIAG_OTHER_FB);
            return false;
        }
        const int nu = (h_nuniq > 0 && h_nuniq < max_u) ? (int) h_nuniq : max_u;
        if (nu <= 0) { marlin_diag_note(MARLIN_DIAG_HIT_DIR); return true; }
        std::vector<int32_t> h_uniq((size_t) nu);
        if (cudaMemcpy(h_uniq.data(), uniq_eids, (size_t) nu * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            marlin_diag_note(MARLIN_DIAG_OTHER_FB);
            return false;
        }
        int max_eid = 0;
        for (int32_t e : h_uniq) {
            if (e < 0) { marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
            if (e > max_eid) { max_eid = e; }
        }
        const int need_cap = max_eid + 1;
        if ((int) ent.packed_of.size() < need_cap) { ent.packed_of.resize((size_t) need_cap, 0); }
        std::vector<int32_t> dirty;
        for (int32_t e : h_uniq) {
            if (!ent.packed_of[(size_t) e]) { dirty.push_back(e); }
        }
        if (need_cap > ent.cap_exp_direct) {
            const uint64_t extra = (uint64_t) (need_cap - ent.pool_elems) * rep_stride;
            if (marlin_pool_total_bytes() + extra > marlin_budget_bytes() &&
                !marlin_evict_to_fit(eidx, dev, extra)) {
                marlin_diag_note(MARLIN_DIAG_POOL_MISS);
                return false;  // budget: legacy path, nothing enqueued yet
            }
            uint8_t * np = nullptr;
            if (cudaMalloc(&np, (size_t) need_cap * rep_stride) != cudaSuccess) {
                (void) cudaGetLastError();
                marlin_diag_note(MARLIN_DIAG_OTHER_FB);
                return false;  // retryable: a transient OOM must not poison the entry
            }
            if (ent.pool && cudaMemcpyAsync(np, ent.pool, (size_t) ent.pool_elems * rep_stride,
                                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                (void) cudaGetLastError();
                (void) cudaFree(np);
                marlin_diag_note(MARLIN_DIAG_OTHER_FB);
                return false;
            }
            if (ent.pool) { (void) cudaFree(ent.pool); }
            ent.pool = np;
            ent.pool_elems = need_cap;
            ent.cap_exp_direct = need_cap;
        }
        if (!dirty.empty()) {
            if ((int) dirty.size() > ent.dirty_cap) {
                int32_t * nd = nullptr;
                const int ndc = marlin_pow2_at_least((int) dirty.size(), 16);
                if (cudaMalloc(&nd, (size_t) ndc * sizeof(int32_t)) != cudaSuccess) {
                    (void) cudaGetLastError();
                    marlin_diag_note(MARLIN_DIAG_OTHER_FB);
                    return false;
                }
                if (ent.dirty_d) { (void) cudaFree(ent.dirty_d); }
                ent.dirty_d = nd;
                ent.dirty_cap = ndc;
            }
            if (cudaMemcpyAsync(ent.dirty_d, dirty.data(), dirty.size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st) != cudaSuccess) {
                (void) cudaGetLastError();
                marlin_diag_note(MARLIN_DIAG_OTHER_FB);
                return false;
            }
            const unsigned blocks = (unsigned) dirty.size() * (unsigned) rtiles * (unsigned) nb;
            moe_iq_marlin_repack_direct_kernel<TYPE><<<blocks, 256, 0, st>>>(
                W, expert_stride, ent.pool, ent.dirty_d, rep_stride, nb, rtiles);
            if (cudaGetLastError() != cudaSuccess) { (void) cudaGetLastError(); marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
            for (int32_t e : dirty) { ent.packed_of[(size_t) e] = 1; }
        }
        static const bool carveout_once = [] {
            (void) cudaFuncSetAttribute((const void *) &moe_iq_marlin_gemv_dp4a_kernel<TYPE, IS_UP, true, false>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            return true;
        }();
        (void) carveout_once;
        int grid = 2 * sm_count;
        const int grid_cap = nu * rtiles;
        if (grid > grid_cap) { grid = grid_cap; }
        if (grid <= 0) { marlin_diag_note(!dirty.empty() ? MARLIN_DIAG_HIT_DIR_REPACK : MARLIN_DIAG_HIT_DIR); return true; }
        moe_iq_marlin_gemv_dp4a_kernel<TYPE, IS_UP, true, false><<<(unsigned) grid, 256, 0, st>>>(
            ent.pool, nullptr, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, y,
            wave_local, rep_stride, ent.cap_exp_direct, nu, W, table, expert_stride);
        if (cudaGetLastError() != cudaSuccess) { (void) cudaGetLastError(); marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
        marlin_diag_note(!dirty.empty() ? MARLIN_DIAG_HIT_DIR_REPACK : MARLIN_DIAG_HIT_DIR);
        return true;
    }

    // ---- Table mode (VRAM resident expert pool): device-driven prepare + persistent repack. ----
    if (!ent.arrays_ready) {
        const size_t ce = (size_t) ent.cap_exp;
        if (cudaMalloc(&ent.slots_d, ce * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&ent.srcs_d, ce * sizeof(const uint8_t *)) != cudaSuccess ||
            cudaMalloc(&ent.table2_d, ce * sizeof(const uint8_t *)) != cudaSuccess ||
            cudaMalloc(&ent.state_d, ce * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&ent.counters_d, 4 * sizeof(int32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            ent.failed = true;
            marlin_diag_note(MARLIN_DIAG_OTHER_FB);
            return false;
        }
        ent.arrays_ready = true;
        ent.need_array_reset = true;
    }
    if (ent.dirty_cap < max_u) {
        int32_t * nd = nullptr;
        const int ndc = marlin_pow2_at_least(max_u, 16);
        if (cudaMalloc(&nd, (size_t) ndc * sizeof(int32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            marlin_diag_note(MARLIN_DIAG_OTHER_FB);
            return false;
        }
        if (ent.dirty_d) { (void) cudaFree(ent.dirty_d); }
        ent.dirty_d = nd;
        ent.dirty_cap = ndc;
    }

    // Ring pool sizing (host-side from max_u, budget-bounded; experts beyond the ring take the
    // in-kernel legacy fallback). Allocation failure is retryable (no entry poisoning).
    const int want_cap = marlin_pow2_at_least(max_u, 32);
    if (!ent.pool) {
        int cap0 = want_cap;
        uint64_t need = (uint64_t) cap0 * rep_stride;
        if (marlin_pool_total_bytes() + need > marlin_budget_bytes()) {
            (void) marlin_evict_to_fit(eidx, dev, need);
        }
        while (cap0 > 32 && marlin_pool_total_bytes() + (uint64_t) cap0 * rep_stride > marlin_budget_bytes()) {
            cap0 >>= 1;
        }
        need = (uint64_t) cap0 * rep_stride;
        if (marlin_pool_total_bytes() + need > marlin_budget_bytes()) { marlin_diag_note(MARLIN_DIAG_POOL_MISS); return false; }
        uint8_t * np = nullptr;
        int32_t * no = nullptr;
        if (cudaMalloc(&np, (size_t) need) != cudaSuccess ||
            cudaMalloc(&no, (size_t) cap0 * sizeof(int32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            if (np) { (void) cudaFree(np); }
            if (no) { (void) cudaFree(no); }
            marlin_diag_note(MARLIN_DIAG_OTHER_FB);
            return false;
        }
        ent.pool = np;
        ent.owner_d = no;
        ent.cap_slots = cap0;
        ent.pool_elems = cap0;
        if (cudaMemsetAsync(ent.owner_d, 0xFF, (size_t) cap0 * sizeof(int32_t), st) != cudaSuccess) {
            (void) cudaGetLastError();
            marlin_diag_note(MARLIN_DIAG_OTHER_FB);
            return false;
        }
        if (ent.need_array_reset) {
            const size_t ce = (size_t) ent.cap_exp;
            if (cudaMemsetAsync(ent.slots_d, 0xFF, ce * sizeof(int32_t), st) != cudaSuccess ||
                cudaMemsetAsync(ent.srcs_d, 0, ce * sizeof(const uint8_t *), st) != cudaSuccess ||
                cudaMemsetAsync(ent.table2_d, 0, ce * sizeof(const uint8_t *), st) != cudaSuccess ||
                cudaMemsetAsync(ent.state_d, 0, ce * sizeof(int32_t), st) != cudaSuccess ||
                cudaMemsetAsync(ent.counters_d, 0, 4 * sizeof(int32_t), st) != cudaSuccess) {
                (void) cudaGetLastError();
                marlin_diag_note(MARLIN_DIAG_OTHER_FB);
                return false;
            }
            ent.need_array_reset = false;
        }
    } else if (ent.cap_slots < want_cap) {
        const uint64_t extra = (uint64_t) (want_cap - ent.cap_slots) * rep_stride;
        if (marlin_pool_total_bytes() + extra <= marlin_budget_bytes() ||
            marlin_evict_to_fit(eidx, dev, extra)) {
            uint8_t * np = nullptr;
            int32_t * no = nullptr;
            const bool ok = cudaMalloc(&np, (size_t) want_cap * rep_stride) == cudaSuccess &&
                            cudaMalloc(&no, (size_t) want_cap * sizeof(int32_t)) == cudaSuccess &&
                            cudaMemcpyAsync(np, ent.pool, (size_t) ent.cap_slots * rep_stride,
                                            cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
                            cudaMemcpyAsync(no, ent.owner_d, (size_t) ent.cap_slots * sizeof(int32_t),
                                            cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
                            cudaMemsetAsync(no + ent.cap_slots, 0xFF,
                                            (size_t) (want_cap - ent.cap_slots) * sizeof(int32_t), st) == cudaSuccess;
            if (ok) {
                (void) cudaFree(ent.pool);
                (void) cudaFree(ent.owner_d);
                ent.pool = np;
                ent.owner_d = no;
                ent.cap_slots = want_cap;
                ent.pool_elems = want_cap;
            } else {
                (void) cudaGetLastError();
                if (np) { (void) cudaFree(np); }
                if (no) { (void) cudaFree(no); }
                // Growth is optional (ring reuse + in-kernel fallback stay correct): keep the old pool.
            }
        }
    }

    // Parallel prepare (1 block x 256 threads) -> persistent repack (dirty only) -> marlin gemv
    // with in-kernel legacy fallback. All on `st`, zero host sync, zero per-call memcpys.
    marlin_prepare_kernel<<<1, 256, 0, st>>>(uniq_eids, d_n_uniq, max_u, W, table, expert_stride,
                                             ent.slots_d, ent.srcs_d, ent.table2_d, ent.state_d,
                                             ent.owner_d, ent.dirty_d, ent.counters_d, ent.cap_exp,
                                             ent.cap_slots, ent.dirty_cap, ent.pool, rep_stride);
    if (cudaGetLastError() != cudaSuccess) { (void) cudaGetLastError(); marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
    {
        int rep_grid = 2 * sm_count;
        if (rep_grid <= 0) { rep_grid = 1; }
        moe_iq_marlin_repack_persistent_kernel<TYPE><<<(unsigned) rep_grid, 256, 0, st>>>(
            table, ent.pool, ent.dirty_d, ent.slots_d, ent.counters_d + 1, ent.counters_d + 3,
            rep_stride, nb, rtiles);
        if (cudaGetLastError() != cudaSuccess) { (void) cudaGetLastError(); marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
    }
    static const bool carveout_once = [] {
        (void) cudaFuncSetAttribute((const void *) &moe_iq_marlin_gemv_dp4a_kernel<TYPE, IS_UP, false, true>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void) carveout_once;
    int grid = 2 * sm_count;
    const int grid_cap = max_u * rtiles;
    if (grid > grid_cap) { grid = grid_cap; }
    if (grid <= 0) { marlin_diag_note(MARLIN_DIAG_HIT_TBL_REPACK); return true; }
    moe_iq_marlin_gemv_dp4a_kernel<TYPE, IS_UP, false, true><<<(unsigned) grid, 256, 0, st>>>(
        ent.pool, ent.table2_d, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, y,
        wave_local, rep_stride, ent.cap_exp, max_u, W, table, expert_stride);
    if (cudaGetLastError() != cudaSuccess) { (void) cudaGetLastError(); marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
    marlin_diag_note(MARLIN_DIAG_HIT_TBL_REPACK);
    return true;
}

// ---- Load-time repack fast path -------------------------------------------------------------
// Buffers were transposed once at load (iq_gpu_marlin_repack_pool), so the steady state is a
// single lean gemv launch: no prepare kernel, no repack kernel, no ring pool, no host sync.
// table == nullptr: contiguous eid-indexed tensor at W (DIRECT=true, pitch rep_stride).
// table != nullptr: device table of repacked slot pointers (DIRECT=false via table2; a null
// entry means the expert is not VRAM-resident here and its outputs stay untouched, exactly
// like the legacy grouped kernels). LEGACY_FB=false in both shapes.
template <uint32_t TYPE, bool IS_UP>
static bool launch_marlin_load_impl(const uint8_t * W, const uint8_t * const * table, uint64_t rep_stride,
                                    int n_in, int n_out, int k, int max_u,
                                    const int32_t * uniq_eids, const int32_t * exp_off,
                                    const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                    const float * wts, const int8_t * xq, const float * xd,
                                    float * y, bool wave_local, cudaStream_t st, int cap_exp) {
    if (max_u <= 0 || n_out <= 0 || n_in <= 0 || rep_stride == 0 || !uniq_eids || !exp_off || !sorted_pairs ||
        !d_n_uniq || !xq || !xd || !y || wave_local) {
        marlin_diag_note(MARLIN_DIAG_OTHER_FB);
        return false;
    }
    if ((n_out & 127) != 0 || (n_in & 255) != 0 || n_in > 4096) { marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
    if (!table && !W) { marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
    if constexpr (!IS_UP) {
        if (!wts) { marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
    } else {
        if (k <= 0) { marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
    const int ucap = cap_exp > 0 ? cap_exp : (1 << 30);
    int grid = 2 * marlin_sm_count(dev);
    if (grid <= 0) { grid = 1; }
    if (!table) {
        static const bool carveout_once = [] {
            (void) cudaFuncSetAttribute((const void *) &moe_iq_marlin_gemv_dp4a_kernel<TYPE, IS_UP, true, false>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            return true;
        }();
        (void) carveout_once;
        moe_iq_marlin_gemv_dp4a_kernel<TYPE, IS_UP, true, false><<<(unsigned) grid, 256, 0, st>>>(
            W, nullptr, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, y,
            false, rep_stride, ucap, max_u, nullptr, nullptr, 0);
    } else {
        static const bool carveout_once = [] {
            (void) cudaFuncSetAttribute((const void *) &moe_iq_marlin_gemv_dp4a_kernel<TYPE, IS_UP, false, false>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            return true;
        }();
        (void) carveout_once;
        moe_iq_marlin_gemv_dp4a_kernel<TYPE, IS_UP, false, false><<<(unsigned) grid, 256, 0, st>>>(
            nullptr, table, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, y,
            false, rep_stride, ucap, max_u, nullptr, nullptr, 0);
    }
    if (cudaGetLastError() != cudaSuccess) { (void) cudaGetLastError(); marlin_diag_note(MARLIN_DIAG_OTHER_FB); return false; }
    marlin_diag_note(MARLIN_DIAG_LOAD_HIT);
    return true;
}

template <uint32_t TYPE>
static bool marlin_repack_pool_impl(const uint8_t * src, uint8_t * dst, uint32_t n_slots, uint64_t src_stride,
                                    int n_in, int n_out, cudaStream_t st) {
    const int nb = n_in >> 8;
    const int rtiles = n_out >> 7;
    constexpr int SBPAD = MarlinTraits<TYPE>::SBPAD;
    const uint64_t rep_stride = (uint64_t) nb * (uint64_t) rtiles * (uint64_t) (128 * SBPAD);
    const unsigned blocks = n_slots * (unsigned) (nb * rtiles);
    if (blocks == 0) { return true; }
    moe_iq_marlin_repack_pool_kernel<TYPE><<<blocks, 256, 0, st>>>(src, dst, src_stride, rep_stride, nb, rtiles);
    if (cudaGetLastError() != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return true;
}

#endif  // !MAYA_USE_HIP && !MAYA_USE_SYCL

template <uint32_t TYPE, int TAB_WORDS, bool Vec = false>
__global__ void moe_down_slot_iq_grouped_dp4a_kernel(const uint8_t * __restrict__ W,
                                                     const uint8_t * const * __restrict__ table,
                                                     uint64_t expert_stride, int n_in, int n_out,
                                                     const int32_t * __restrict__ uniq_eids,
                                                     const int32_t * __restrict__ exp_off,
                                                     const int32_t * __restrict__ sorted_pairs,
                                                     const int32_t * __restrict__ d_n_uniq,
                                                     const float * __restrict__ wts,
                                                     const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                     float * __restrict__ slot_out, bool wave_local) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    constexpr bool USE_SMEM = false;
    const uint32_t * s_tab = nullptr;
#else
    constexpr bool USE_SMEM = true;
    __shared__ uint32_t s_tab[TAB_WORDS];
    iq_load_tab<TYPE, true>(s_tab);
#endif

#if defined(MAYA_USE_HIP)
    constexpr int RP = 2;
#else
    constexpr int RP = 1;
#endif
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int nb   = n_in >> 8;
    const int ib   = lane >> 2;
    const int l    = lane & 3;
    const size_t rb = (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int p0   = exp_off[u];
    const int p1   = exp_off[u + 1];

    #pragma unroll
    for (int p = 0; p < RP; ++p) {
        const int row = ((int) blockIdx.x * RP + p) * 8 + warp;
        if (row >= n_out) { break; }
        const uint8_t * r = exp_base + (size_t) row * rb;
        for (int c0 = p0; c0 < p1; c0 += 16) {
            const int m = (p1 - c0 < 16) ? (p1 - c0) : 16;
            if (m == 1) {
                iq_moe_down_chunk<TYPE, 1, USE_SMEM, Vec>(r, s_tab, nb, row, n_out, sorted_pairs, wts, c0, m, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
            } else if (m == 2) {
                iq_moe_down_chunk<TYPE, 2, USE_SMEM, Vec>(r, s_tab, nb, row, n_out, sorted_pairs, wts, c0, m, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
            } else if (m <= 4) {
                iq_moe_down_chunk<TYPE, 4, USE_SMEM, Vec>(r, s_tab, nb, row, n_out, sorted_pairs, wts, c0, m, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
            } else if (m <= 8) {
                iq_moe_down_chunk<TYPE, 8, USE_SMEM, Vec>(r, s_tab, nb, row, n_out, sorted_pairs, wts, c0, m, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
            } else {
                iq_moe_down_chunk<TYPE, 16, USE_SMEM, Vec>(r, s_tab, nb, row, n_out, sorted_pairs, wts, c0, m, ib, l, lane, n_in, xq, xd, slot_out, wave_local);
            }
        }
    }
}

// ================================================================================================
// 3. HIP RDNA3/3.5/4 BF16 WMMA Grouped Prefill Kernels (BK=64, 128x64 & 64x32, 2 WGs/CU)
// ================================================================================================

#if defined(MAYA_USE_HIP)
#if defined(__GFX12__)
inline constexpr int kIqHipFragElems = 8;
#else
inline constexpr int kIqHipFragElems = 16;
#endif
using iq_hip_bf16v = short __attribute__((ext_vector_type(kIqHipFragElems)));
using iq_hip_f8v   = float __attribute__((ext_vector_type(8)));

template <class V>
__device__ __forceinline__ void iq_hip_load_frag(V * dst, const void * src) {
#if defined(__GFX12__)
    const int half = ((int) (threadIdx.x & 31) >> 4) * 16;
    __builtin_memcpy(dst, static_cast<const char *>(src) + half, 16);
#else
    __builtin_memcpy(dst, src, 32);
#endif
}

__device__ __forceinline__ void iq_hip_lds_sync() {
#if defined(__GFX11__) || defined(__GFX12__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ short iq_f32_to_bf16_s(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (short) (u >> 16);
}

__device__ __forceinline__ iq_hip_f8v iq_hip_wmma_bf16(iq_hip_bf16v a, iq_hip_bf16v b, iq_hip_f8v c) {
#if defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#elif defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ int iq_hip_wmma_row(int i, int hi) {
#if defined(__GFX12__)
    return 8 * hi + i;
#else
    return 2 * i + hi;
#endif
}

// Unpack 8 weights (l in 0..3) into packed uint4 (8 BF16 shorts).
template <uint32_t TYPE, bool UseSmemTab>
__device__ __forceinline__ uint4 iq_unpack_8_to_bf16_u4(const uint8_t * __restrict__ blk,
                                                        const uint32_t * __restrict__ s_tab,
                                                        float d_raw, float dmin_raw, int ib, int l) {
    int32_t wlo = 0, whi = 0;
    float   db = 0.0f, min_v = 0.0f;
    iq_decode8_d<TYPE, UseSmemTab>(blk, s_tab, d_raw, dmin_raw, ib, l, wlo, whi, db, min_v);
    short h[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float q0 = (float) (int8_t) ((wlo >> (8 * j)) & 0xff);
        const float q1 = (float) (int8_t) ((whi >> (8 * j)) & 0xff);
        if constexpr (IqTraits<TYPE>::HAS_MIN) {
            h[j]     = iq_f32_to_bf16_s(db * q0 - min_v);
            h[j + 4] = iq_f32_to_bf16_s(db * q1 - min_v);
        } else {
            h[j]     = iq_f32_to_bf16_s(db * q0);
            h[j + 4] = iq_f32_to_bf16_s(db * q1);
        }
    }
    uint4 out;
    __builtin_memcpy(&out, h, 16);
    return out;
}

template <uint32_t TYPE, bool UseSmemTab>
__device__ __forceinline__ void iq_unpack_32_to_bf16(const uint8_t * __restrict__ blk,
                                                     const uint32_t * __restrict__ s_tab,
                                                     int ib, short * dst32) {
    float d_raw = 0.0f, dmin_raw = 0.0f;
    if constexpr (TYPE == T_Q2_K)      { d_raw = iq_load_f16(blk + 80); dmin_raw = iq_load_f16(blk + 82); }
    else if constexpr (TYPE == T_Q3_K) { d_raw = iq_load_f16(blk + 108); }
    else if constexpr (TYPE == T_Q4_K) { d_raw = iq_load_f16(blk);      dmin_raw = iq_load_f16(blk + 2); }
    else if constexpr (TYPE == T_Q6_K) { d_raw = iq_load_f16(blk + 208); }
    else                               { d_raw = iq_load_f16(blk); }
    uint4 * dst4 = reinterpret_cast<uint4 *>(dst32);
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        dst4[l] = iq_unpack_8_to_bf16_u4<TYPE, UseSmemTab>(blk, s_tab, d_raw, dmin_raw, ib, l);
    }
}

__device__ __forceinline__ uint4 iq_load_x_f32_to_bf16_u4(const float * __restrict__ src8) {
    const float4 f0 = *reinterpret_cast<const float4 *>(src8);
    const float4 f1 = *reinterpret_cast<const float4 *>(src8 + 4);
    short h[8];
    h[0] = iq_f32_to_bf16_s(f0.x); h[1] = iq_f32_to_bf16_s(f0.y);
    h[2] = iq_f32_to_bf16_s(f0.z); h[3] = iq_f32_to_bf16_s(f0.w);
    h[4] = iq_f32_to_bf16_s(f1.x); h[5] = iq_f32_to_bf16_s(f1.y);
    h[6] = iq_f32_to_bf16_s(f1.z); h[7] = iq_f32_to_bf16_s(f1.w);
    uint4 out;
    __builtin_memcpy(&out, h, 16);
    return out;
}

// High-throughput RDNA3/3.5/4 BF16 WMMA grouped IQ/K MoE kernel (128 W-rows x 64 tokens x 64 K, 256 threads).
// Mirrors moe_mxfp4_grouped_wmma_128x64_k64_kernel: <= 30.5 KiB LDS -> 2 WGs/CU for all 10 IQ/K types,
// adaptive small_m (m <= 32 keeps all 8 warps active and halves X traffic), pipelined X loads, iq_hip_lds_sync().
template <uint32_t TYPE, int TAB_WORDS, bool IS_UP>
__global__ __launch_bounds__(256, 2) void moe_iq_grouped_wmma_128x64_k64_kernel(
        const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
        uint64_t expert_stride, int n_in, int n_out, int k,
        const int32_t * __restrict__ uniq_eids, const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ sorted_pairs, const int32_t * __restrict__ d_n_uniq,
        const float * __restrict__ wts, const float * __restrict__ latent_d,
        const short * __restrict__ x_bf16, short * __restrict__ y_bf16, float * __restrict__ slot_out) {
    constexpr bool USE_TAB = (IqTraits<TYPE>::TAB > 1 && IqTraits<TYPE>::TAB <= 512);
    __shared__ uint32_t s_tab[USE_TAB ? TAB_WORDS : 1];
    iq_load_tab<TYPE, USE_TAB>(s_tab);

    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int row0 = (int) blockIdx.x * 128;
    if (row0 >= n_out) { return; }

    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    alignas(16) __shared__ short sm_W[128 * 72];
    alignas(16) __shared__ short sm_X[64 * 72];
    __shared__ int32_t sh_pairs[64];
    __shared__ int32_t sh_src[64];
    __shared__ float   sh_wt[64];

    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    const int w_row  = warp & 3;         // 0..3 -> 4 x 32 = 128 W rows
    const int w_col  = warp >> 2;        // 0..1 -> 2 x 16 (small_m) or 2 x 32 (full) tokens
    const int nb32   = n_in >> 5;
    const int nb256  = n_in >> 8;
    const size_t rbytes = (size_t) nb256 * (size_t) IqTraits<TYPE>::B;

    const int w_ld_r  = tid >> 1;        // 0..127 W rows
    const int w_ld_b2 = tid & 1;         // 0..1 sub-block of 32 elems within BK=64
    const int gr_ld   = row0 + w_ld_r;
    const bool ok_w   = (gr_ld < n_out);
    const uint8_t * w_row_ptr = ok_w ? (exp_base + (size_t) gr_ld * rbytes) : nullptr;

    const int x_ld_t = tid >> 3;         // 0..31
    const int x_ld_k = (tid & 7) << 3;   // 0,8,16,24,32,40,48,56

    const int p0 = exp_off[u];
    const int p1 = exp_off[u + 1];

    for (int c0 = p0; c0 < p1; c0 += 64) {
        const int m = (p1 - c0 < 64) ? (p1 - c0) : 64;
        if (tid < m) {
            const int32_t pr = sorted_pairs[c0 + tid];
            sh_pairs[tid] = pr;
            sh_src[tid]   = IS_UP ? (pr / k) : pr;
            if (!IS_UP) { sh_wt[tid] = wts[pr]; }
        }
        __syncthreads();

        const bool small_m = (m <= 32);
        const int  c_base  = small_m ? (w_col * 16) : (w_col * 32);
        const bool do0     = (c_base < m);
        const bool do1     = (!small_m) && (c_base + 16 < m);

        iq_hip_f8v fc00 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        iq_hip_f8v fc01 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        iq_hip_f8v fc10 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        iq_hip_f8v fc11 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        const short * xp0 = (x_bf16 && x_ld_t < m)
            ? (x_bf16 + (size_t) sh_src[x_ld_t] * (size_t) n_in + x_ld_k) : nullptr;
        const short * xp1 = (x_bf16 && !small_m && x_ld_t + 32 < m)
            ? (x_bf16 + (size_t) sh_src[x_ld_t + 32] * (size_t) n_in + x_ld_k) : nullptr;
        const float * fp0 = (!x_bf16 && IS_UP && x_ld_t < m)
            ? (latent_d + (size_t) sh_src[x_ld_t] * (size_t) n_in + x_ld_k) : nullptr;
        const float * fp1 = (!x_bf16 && IS_UP && !small_m && x_ld_t + 32 < m)
            ? (latent_d + (size_t) sh_src[x_ld_t + 32] * (size_t) n_in + x_ld_k) : nullptr;

        uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);
        if (nb32 >= 2) {
            if (xp0)      { xv0 = *reinterpret_cast<const uint4 *>(xp0); }
            else if (fp0) { xv0 = iq_load_x_f32_to_bf16_u4(fp0); }
            if (xp1)      { xv1 = *reinterpret_cast<const uint4 *>(xp1); }
            else if (fp1) { xv1 = iq_load_x_f32_to_bf16_u4(fp1); }
        }

        for (int b = 0; b < nb32; b += 2) {
            short * w_dst = &sm_W[w_ld_r * 72 + w_ld_b2 * 32];
            if (ok_w) {
                const uint8_t * blk = w_row_ptr + (size_t) (b >> 3) * (size_t) IqTraits<TYPE>::B;
                iq_unpack_32_to_bf16<TYPE, USE_TAB>(blk, s_tab, (b & 7) + w_ld_b2, w_dst);
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                uint4 * d4 = reinterpret_cast<uint4 *>(w_dst);
                d4[0] = z4; d4[1] = z4; d4[2] = z4; d4[3] = z4;
            }
            *reinterpret_cast<uint4 *>(&sm_X[x_ld_t * 72 + x_ld_k]) = xv0;
            if (!small_m) {
                *reinterpret_cast<uint4 *>(&sm_X[(x_ld_t + 32) * 72 + x_ld_k]) = xv1;
            }
            iq_hip_lds_sync();

            if (b + 2 < nb32) {
                const size_t nxt = (size_t) (b + 2) * 32u;
                if (xp0)      { xv0 = *reinterpret_cast<const uint4 *>(xp0 + nxt); }
                else if (fp0) { xv0 = iq_load_x_f32_to_bf16_u4(fp0 + nxt); }
                if (xp1)      { xv1 = *reinterpret_cast<const uint4 *>(xp1 + nxt); }
                else if (fp1) { xv1 = iq_load_x_f32_to_bf16_u4(fp1 + nxt); }
            }

            if (do0) {
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    iq_hip_bf16v a0, a1, b0;
                    iq_hip_load_frag(&b0, &sm_X[(c_base + l16) * 72 + kk]);
                    iq_hip_load_frag(&a0, &sm_W[(w_row * 32 + l16) * 72 + kk]);
                    iq_hip_load_frag(&a1, &sm_W[(w_row * 32 + 16 + l16) * 72 + kk]);
                    __builtin_amdgcn_sched_barrier(0);
                    fc00 = iq_hip_wmma_bf16(a0, b0, fc00);
                    fc10 = iq_hip_wmma_bf16(a1, b0, fc10);
                    if (do1) {
                        iq_hip_bf16v b1;
                        iq_hip_load_frag(&b1, &sm_X[(c_base + 16 + l16) * 72 + kk]);
                        fc01 = iq_hip_wmma_bf16(a0, b1, fc01);
                        fc11 = iq_hip_wmma_bf16(a1, b1, fc11);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            iq_hip_lds_sync();
        }

        const int gc_a = c_base + l16;
        if (do0 && gc_a < m) {
            const size_t prow = (size_t) sh_pairs[gc_a] * (size_t) n_out;
            const float  wtv  = IS_UP ? 1.0f : sh_wt[gc_a];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr_a = row0 + w_row * 32 + iq_hip_wmma_row(i, hi);
                const int gr_b = gr_a + 16;
                if constexpr (IS_UP) {
                    if (gr_a < n_out) { y_bf16[prow + gr_a] = iq_f32_to_bf16_s(iq_clamped_relu2(fc00[i])); }
                    if (gr_b < n_out) { y_bf16[prow + gr_b] = iq_f32_to_bf16_s(iq_clamped_relu2(fc10[i])); }
                } else {
                    if (gr_a < n_out) { slot_out[prow + gr_a] = wtv * fc00[i]; }
                    if (gr_b < n_out) { slot_out[prow + gr_b] = wtv * fc10[i]; }
                }
            }
        }
        const int gc_b = c_base + 16 + l16;
        if (do1 && gc_b < m) {
            const size_t prow = (size_t) sh_pairs[gc_b] * (size_t) n_out;
            const float  wtv  = IS_UP ? 1.0f : sh_wt[gc_b];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr_a = row0 + w_row * 32 + iq_hip_wmma_row(i, hi);
                const int gr_b = gr_a + 16;
                if constexpr (IS_UP) {
                    if (gr_a < n_out) { y_bf16[prow + gr_a] = iq_f32_to_bf16_s(iq_clamped_relu2(fc01[i])); }
                    if (gr_b < n_out) { y_bf16[prow + gr_b] = iq_f32_to_bf16_s(iq_clamped_relu2(fc11[i])); }
                } else {
                    if (gr_a < n_out) { slot_out[prow + gr_a] = wtv * fc01[i]; }
                    if (gr_b < n_out) { slot_out[prow + gr_b] = wtv * fc11[i]; }
                }
            }
        }
        if (c0 + 64 < p1) { __syncthreads(); }
    }
}
#endif

// ================================================================================================
// 3b. CUDA sm_70+ FP16 WMMA Tensor Core Grouped Prefill Kernels (BK=64, adaptive small_m, union smem)
// ================================================================================================
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
template <uint32_t TYPE>
__device__ __forceinline__ void iq_load_sb_scales(const uint8_t * __restrict__ blk, float & d_raw, float & dmin_raw) {
    dmin_raw = 0.0f;
    if constexpr (TYPE == T_Q2_K)      { d_raw = iq_load_f16(blk + 80); dmin_raw = iq_load_f16(blk + 82); }
    else if constexpr (TYPE == T_Q3_K) { d_raw = iq_load_f16(blk + 108); }
    else if constexpr (TYPE == T_Q4_K) { d_raw = iq_load_f16(blk);      dmin_raw = iq_load_f16(blk + 2); }
    else if constexpr (TYPE == T_Q6_K) { d_raw = iq_load_f16(blk + 208); }
    else                               { d_raw = iq_load_f16(blk); }
}

template <uint32_t TYPE, bool UseSmemTab, bool Vec = false>
__device__ __forceinline__ void iq_unpack_16_to_f16_d(const uint8_t * __restrict__ blk,
                                                      const uint32_t * __restrict__ s_tab,
                                                      float d_raw, float dmin_raw,
                                                      int ib, int hb, __half * dst16) {
    uint4 * dst4 = reinterpret_cast<uint4 *>(dst16);
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8_d<TYPE, UseSmemTab, Vec>(blk, s_tab, d_raw, dmin_raw, ib, hb * 2 + g, wlo, whi, db, min_v);
        alignas(16) __half2 h2[4];
        if constexpr (IqTraits<TYPE>::HAS_MIN) {
            h2[0] = __floats2half2_rn(db * (float) (int8_t) (wlo)       - min_v, db * (float) (int8_t) (wlo >> 8)  - min_v);
            h2[1] = __floats2half2_rn(db * (float) (int8_t) (wlo >> 16) - min_v, db * (float) (int8_t) (wlo >> 24) - min_v);
            h2[2] = __floats2half2_rn(db * (float) (int8_t) (whi)       - min_v, db * (float) (int8_t) (whi >> 8)  - min_v);
            h2[3] = __floats2half2_rn(db * (float) (int8_t) (whi >> 16) - min_v, db * (float) (int8_t) (whi >> 24) - min_v);
        } else {
            h2[0] = __floats2half2_rn(db * (float) (int8_t) (wlo),        db * (float) (int8_t) (wlo >> 8));
            h2[1] = __floats2half2_rn(db * (float) (int8_t) (wlo >> 16),  db * (float) (int8_t) (wlo >> 24));
            h2[2] = __floats2half2_rn(db * (float) (int8_t) (whi),        db * (float) (int8_t) (whi >> 8));
            h2[3] = __floats2half2_rn(db * (float) (int8_t) (whi >> 16),  db * (float) (int8_t) (whi >> 24));
        }
        dst4[g] = *reinterpret_cast<const uint4 *>(h2);
    }
}

template <uint32_t TYPE, bool UseSmemTab, bool Vec = false>
__device__ __forceinline__ void iq_unpack_16_to_f16(const uint8_t * __restrict__ blk,
                                                    const uint32_t * __restrict__ s_tab,
                                                    int ib, int hb, __half * dst16) {
    float d_raw = 0.0f, dmin_raw = 0.0f;
    iq_load_sb_scales<TYPE>(blk, d_raw, dmin_raw);
    iq_unpack_16_to_f16_d<TYPE, UseSmemTab, Vec>(blk, s_tab, d_raw, dmin_raw, ib, hb, dst16);
}

// MARLIN_LAYOUT=true: expert buffers are load-time-repacked MARLIN tiles [b256][rowtile][128 rows]
// [SBPAD] (TYPE must be Q3_K/Q4_K); expert_stride then carries rep_stride and each super-block is
// addressed as exp_base + ((b256*rtiles + (row>>7)) * 128*SBPAD + (row&127)*SBPAD), row = gr_w.
// The super-block bytes themselves are verbatim legacy bytes in the first B of SBPAD, so the
// existing scale/decode helpers are reused unchanged. Requires n_out % 128 == 0 (host-gated).
template <uint32_t TYPE, int TAB_WORDS, bool IS_UP, bool Vec = false, bool MARLIN_LAYOUT = false>
__global__ __launch_bounds__(256, 2) void moe_iq_grouped_cuda_wmma_k64_kernel(
        const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
        uint64_t expert_stride, int n_in, int n_out, int k,
        const int32_t * __restrict__ uniq_eids, const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ sorted_pairs, const int32_t * __restrict__ d_n_uniq,
        const float * __restrict__ wts, const __half * __restrict__ x16,
        const float * __restrict__ x16_scale, __half * __restrict__ y_h, float * __restrict__ slot_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int row0 = (int) blockIdx.x * 64;
    if (row0 >= n_out) { return; }

    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    (void) TAB_WORDS;
    constexpr bool USE_TAB = false;

    __shared__ __align__(16) union {
        struct {
            __half W[64 * 72];
            __half X[128 * 72];
        } ab;
        float C[8 * 256];
    } sm;
    __shared__ int32_t s_pairs[128];
    __shared__ int32_t s_src[128];
    __shared__ float   s_sc[128];

    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int w_row4 = warp & 3;   // 4x2 warp grid for m <= 64
    const int w_col4 = warp >> 2;
    const int w_row2 = warp & 1;   // 2x4 warp grid for 65..128 (2x2 WMMA tiles/warp -> 64x128)
    const int w_col2 = warp >> 1;
    const int nb32   = n_in >> 5;
    const int nb256  = n_in >> 8;
    const size_t rbytes = (size_t) nb256 * (size_t) IqTraits<TYPE>::B;
    const int p0     = exp_off[u];
    const int p1     = exp_off[u + 1];

    const int rr   = tid >> 2;         // 0..63 W rows
    const int bi   = (tid >> 1) & 1;   // 0..1 sub-block within BK=64
    const int hb   = tid & 1;          // 0..1 half sub-block (16 elems)
    const int gr_w = row0 + rr;
    const bool w_ok = (gr_w < n_out);
    const uint8_t * w_row_ptr = w_ok ? (exp_base + (size_t) gr_w * rbytes) : nullptr;
    constexpr int SBPAD_W = MARLIN_LAYOUT ? ((TYPE == T_Q3_K) ? MarlinTraits<T_Q3_K>::SBPAD
                                                             : MarlinTraits<T_Q4_K>::SBPAD)
                                          : 0;
    const int rtiles_w = MARLIN_LAYOUT ? (n_out >> 7) : 0;
    (void) rtiles_w;
    (void) w_row_ptr;
    auto w_blk = [&](int b) -> const uint8_t * {
        if constexpr (MARLIN_LAYOUT) {
            return exp_base + (((size_t) (b >> 3) * (size_t) rtiles_w + (size_t) (gr_w >> 7)) *
                                   (size_t) (128 * SBPAD_W) +
                               (size_t) (gr_w & 127) * (size_t) SBPAD_W);
        } else {
            return w_row_ptr + (size_t) (b >> 3) * (size_t) IqTraits<TYPE>::B;
        }
    };
    __half * wd = sm.ab.W + rr * 72 + bi * 32 + hb * 16;

    const int xt = tid >> 3;           // 0..31
    const int xc = (tid & 7) << 3;     // 0, 8, ..., 56

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fc[2][2];

    for (int c0 = p0; c0 < p1; c0 += 128) {
        const int m = (p1 - c0 < 128) ? (p1 - c0) : 128;
        if (tid < 128) {
            if (tid < m) {
                const int32_t pr = sorted_pairs[c0 + tid];
                s_pairs[tid] = pr;
                if constexpr (IS_UP) {
                    const int32_t tk = pr / k;
                    s_src[tid] = tk;
                    s_sc[tid]  = __ldg(&x16_scale[tk]);
                } else {
                    s_src[tid] = pr;
                    s_sc[tid]  = __ldg(&wts[pr]);
                }
            } else {
                s_pairs[tid] = 0; s_src[tid] = 0; s_sc[tid] = 0.0f;
            }
        }
        __syncthreads();
        const bool big_m   = (m > 64);
        const bool small_m = (m <= 32);
        wmma::fill_fragment(fc[0][0], 0.0f);
        if (!small_m) { wmma::fill_fragment(fc[0][1], 0.0f); }
        if (big_m) {
            wmma::fill_fragment(fc[1][0], 0.0f);
            wmma::fill_fragment(fc[1][1], 0.0f);
        }
        const bool do0 = big_m ? (w_col2 * 32 < m) : (small_m ? (w_col4 * 16 < m) : (w_col4 * 32 < m));
        const bool do1 = big_m ? (w_col2 * 32 + 16 < m) : ((!small_m) && (w_col4 * 32 + 16 < m));

        float d_raw = 0.0f, dmin_raw = 0.0f;
        for (int b = 0; b < nb32; b += 2) {
            if (w_ok) {
                const uint8_t * blk = w_blk(b);
                if ((b & 7) == 0) {
                    iq_load_sb_scales<TYPE>(blk, d_raw, dmin_raw);
                }
                iq_unpack_16_to_f16_d<TYPE, USE_TAB, Vec>(blk, nullptr, d_raw, dmin_raw, (b & 7) + bi, hb, wd);
            } else {
                uint4 * dst4 = reinterpret_cast<uint4 *>(wd);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
            const size_t k_off = (size_t) b * 32u + (size_t) xc;
            *reinterpret_cast<uint4 *>(sm.ab.X + xt * 72 + xc) = (xt < m)
                ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) s_src[xt] * (size_t) n_in + k_off))
                : make_uint4(0u, 0u, 0u, 0u);
            if (!small_m) {
                const int tt1 = xt + 32;
                *reinterpret_cast<uint4 *>(sm.ab.X + tt1 * 72 + xc) = (tt1 < m)
                    ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) s_src[tt1] * (size_t) n_in + k_off))
                    : make_uint4(0u, 0u, 0u, 0u);
                if (big_m) {
                    const int tt2 = xt + 64;
                    *reinterpret_cast<uint4 *>(sm.ab.X + tt2 * 72 + xc) = (tt2 < m)
                        ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) s_src[tt2] * (size_t) n_in + k_off))
                        : make_uint4(0u, 0u, 0u, 0u);
                    if (m > 96) {
                        const int tt3 = xt + 96;
                        *reinterpret_cast<uint4 *>(sm.ab.X + tt3 * 72 + xc) = (tt3 < m)
                            ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) s_src[tt3] * (size_t) n_in + k_off))
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            __syncthreads();

            if (big_m) {
                if (do0) {
                    #pragma unroll
                    for (int kk = 0; kk < 64; kk += 16) {
                        wmma::load_matrix_sync(fa[0], sm.ab.W + (w_row2 * 32 + 0)  * 72 + kk, 72);
                        wmma::load_matrix_sync(fa[1], sm.ab.W + (w_row2 * 32 + 16) * 72 + kk, 72);
                        wmma::load_matrix_sync(fb[0], sm.ab.X + (w_col2 * 32 + 0)  * 72 + kk, 72);
                        wmma::mma_sync(fc[0][0], fa[0], fb[0], fc[0][0]);
                        wmma::mma_sync(fc[1][0], fa[1], fb[0], fc[1][0]);
                        if (do1) {
                            wmma::load_matrix_sync(fb[1], sm.ab.X + (w_col2 * 32 + 16) * 72 + kk, 72);
                            wmma::mma_sync(fc[0][1], fa[0], fb[1], fc[0][1]);
                            wmma::mma_sync(fc[1][1], fa[1], fb[1], fc[1][1]);
                        }
                    }
                }
            } else if (small_m) {
                if (do0) {
                    #pragma unroll
                    for (int kk = 0; kk < 64; kk += 16) {
                        wmma::load_matrix_sync(fa[0], sm.ab.W + w_row4 * 16 * 72 + kk, 72);
                        wmma::load_matrix_sync(fb[0], sm.ab.X + w_col4 * 16 * 72 + kk, 72);
                        wmma::mma_sync(fc[0][0], fa[0], fb[0], fc[0][0]);
                    }
                }
            } else if (do0) {
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    wmma::load_matrix_sync(fa[0], sm.ab.W + w_row4 * 16 * 72 + kk, 72);
                    wmma::load_matrix_sync(fb[0], sm.ab.X + (w_col4 * 32 + 0) * 72 + kk, 72);
                    wmma::mma_sync(fc[0][0], fa[0], fb[0], fc[0][0]);
                    if (do1) {
                        wmma::load_matrix_sync(fb[1], sm.ab.X + (w_col4 * 32 + 16) * 72 + kk, 72);
                        wmma::mma_sync(fc[0][1], fa[0], fb[1], fc[0][1]);
                    }
                }
            }
            __syncthreads();
        }

        float * warp_C = sm.C + warp * 256;
        auto store_tile = [&](const wmma::fragment<wmma::accumulator, 16, 16, 16, float> & fr,
                              int r_off, int c_off) {
            wmma::store_matrix_sync(warp_C, fr, 16, wmma::mem_col_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lc = c_off + (e >> 4);
                const int lr = e & 15;
                const int gr = row0 + r_off + lr;
                if (gr < n_out && lc < m) {
                    const float v = warp_C[e] * s_sc[lc];
                    if constexpr (IS_UP) {
                        y_h[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = __float2half_rn(iq_clamped_relu2(v));
                    } else {
                        slot_out[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = v;
                    }
                }
            }
            __syncwarp();
        };
        if (big_m) {
            if (do0) {
                store_tile(fc[0][0], w_row2 * 32 + 0,  w_col2 * 32 + 0);
                store_tile(fc[1][0], w_row2 * 32 + 16, w_col2 * 32 + 0);
            }
            if (do1) {
                store_tile(fc[0][1], w_row2 * 32 + 0,  w_col2 * 32 + 16);
                store_tile(fc[1][1], w_row2 * 32 + 16, w_col2 * 32 + 16);
            }
        } else {
            const int c_base = small_m ? (w_col4 * 16) : (w_col4 * 32);
            if (do0) { store_tile(fc[0][0], w_row4 * 16, c_base); }
            if (do1) { store_tile(fc[0][1], w_row4 * 16, c_base + 16); }
        }
        if (c0 + 128 < p1) { __syncthreads(); }
    }
#else
    (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) k;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) wts; (void) x16; (void) x16_scale; (void) y_h; (void) slot_out;
#endif
}

// R2 (MAYA_NC_IQ_WMMA_DB): register-prefetched double-buffered variant of the kernel above. Volta has no
// cp.async, so (mirroring the tiled dp4a fetch-ahead at moe_iq_tiled_dp4a_kernel) the next BK=64 slab's
// W unpack (16 halves) and X loads (uint4s) are issued into registers before the current slab's WMMA loop;
// the register loads are then in flight while the tensor cores work, instead of the single-buffered
// load->barrier->MMA->barrier serialization. The store of the prefetched slab to smem happens only after
// the post-MMA barrier, so the single smem tile is never overwritten early. Same math/order as the original.
// MARLIN_LAYOUT: see moe_iq_grouped_cuda_wmma_k64_kernel.
template <uint32_t TYPE, int TAB_WORDS, bool IS_UP, bool Vec = false, bool MARLIN_LAYOUT = false>
__global__ __launch_bounds__(256, 2) void moe_iq_grouped_cuda_wmma_k64_db_kernel(
        const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
        uint64_t expert_stride, int n_in, int n_out, int k,
        const int32_t * __restrict__ uniq_eids, const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ sorted_pairs, const int32_t * __restrict__ d_n_uniq,
        const float * __restrict__ wts, const __half * __restrict__ x16,
        const float * __restrict__ x16_scale, __half * __restrict__ y_h, float * __restrict__ slot_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int row0 = (int) blockIdx.x * 64;
    if (row0 >= n_out) { return; }

    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    (void) TAB_WORDS;
    constexpr bool USE_TAB = false;

    __shared__ __align__(16) union {
        struct {
            __half W[64 * 72];
            __half X[128 * 72];
        } ab;
        float C[8 * 256];
    } sm;
    __shared__ int32_t s_pairs[128];
    __shared__ int32_t s_src[128];
    __shared__ float   s_sc[128];

    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int w_row4 = warp & 3;
    const int w_col4 = warp >> 2;
    const int w_row2 = warp & 1;
    const int w_col2 = warp >> 1;
    const int nb32   = n_in >> 5;
    const int nb256  = n_in >> 8;
    const size_t rbytes = (size_t) nb256 * (size_t) IqTraits<TYPE>::B;
    const int p0     = exp_off[u];
    const int p1     = exp_off[u + 1];

    const int rr   = tid >> 2;
    const int bi   = (tid >> 1) & 1;
    const int hb   = tid & 1;
    const int gr_w = row0 + rr;
    const bool w_ok = (gr_w < n_out);
    const uint8_t * w_row_ptr = w_ok ? (exp_base + (size_t) gr_w * rbytes) : nullptr;
    constexpr int SBPAD_W = MARLIN_LAYOUT ? ((TYPE == T_Q3_K) ? MarlinTraits<T_Q3_K>::SBPAD
                                                             : MarlinTraits<T_Q4_K>::SBPAD)
                                          : 0;
    const int rtiles_w = MARLIN_LAYOUT ? (n_out >> 7) : 0;
    (void) rtiles_w;
    (void) w_row_ptr;
    auto w_blk = [&](int b) -> const uint8_t * {
        if constexpr (MARLIN_LAYOUT) {
            return exp_base + (((size_t) (b >> 3) * (size_t) rtiles_w + (size_t) (gr_w >> 7)) *
                                   (size_t) (128 * SBPAD_W) +
                               (size_t) (gr_w & 127) * (size_t) SBPAD_W);
        } else {
            return w_row_ptr + (size_t) (b >> 3) * (size_t) IqTraits<TYPE>::B;
        }
    };
    __half * wd = sm.ab.W + rr * 72 + bi * 32 + hb * 16;

    const int xt = tid >> 3;
    const int xc = (tid & 7) << 3;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fc[2][2];

    // Register staging for one prefetched slab: 16 W halves (8 regs) + up to 4 X uint4s (16 regs).
    alignas(16) __half wreg[16];
    uint4 xreg[4] = {};

    for (int c0 = p0; c0 < p1; c0 += 128) {
        const int m = (p1 - c0 < 128) ? (p1 - c0) : 128;
        if (tid < 128) {
            if (tid < m) {
                const int32_t pr = sorted_pairs[c0 + tid];
                s_pairs[tid] = pr;
                if constexpr (IS_UP) {
                    const int32_t tk = pr / k;
                    s_src[tid] = tk;
                    s_sc[tid]  = __ldg(&x16_scale[tk]);
                } else {
                    s_src[tid] = pr;
                    s_sc[tid]  = __ldg(&wts[pr]);
                }
            } else {
                s_pairs[tid] = 0; s_src[tid] = 0; s_sc[tid] = 0.0f;
            }
        }
        __syncthreads();
        const bool big_m   = (m > 64);
        const bool small_m = (m <= 32);
        wmma::fill_fragment(fc[0][0], 0.0f);
        if (!small_m) { wmma::fill_fragment(fc[0][1], 0.0f); }
        if (big_m) {
            wmma::fill_fragment(fc[1][0], 0.0f);
            wmma::fill_fragment(fc[1][1], 0.0f);
        }
        const bool do0 = big_m ? (w_col2 * 32 < m) : (small_m ? (w_col4 * 16 < m) : (w_col4 * 32 < m));
        const bool do1 = big_m ? (w_col2 * 32 + 16 < m) : ((!small_m) && (w_col4 * 32 + 16 < m));

        float d_raw = 0.0f, dmin_raw = 0.0f;
        auto fetch_reg = [&](int b) {
            if (w_ok) {
                const uint8_t * blk = w_blk(b);
                if ((b & 7) == 0) {
                    iq_load_sb_scales<TYPE>(blk, d_raw, dmin_raw);
                }
                iq_unpack_16_to_f16_d<TYPE, USE_TAB, Vec>(blk, nullptr, d_raw, dmin_raw, (b & 7) + bi, hb, wreg);
            } else {
                uint4 * dst4 = reinterpret_cast<uint4 *>(wreg);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
            const size_t k_off = (size_t) b * 32u + (size_t) xc;
            xreg[0] = (xt < m)
                ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) s_src[xt] * (size_t) n_in + k_off))
                : make_uint4(0u, 0u, 0u, 0u);
            if (!small_m) {
                const int tt1 = xt + 32;
                xreg[1] = (tt1 < m)
                    ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) s_src[tt1] * (size_t) n_in + k_off))
                    : make_uint4(0u, 0u, 0u, 0u);
                if (big_m) {
                    const int tt2 = xt + 64;
                    xreg[2] = (tt2 < m)
                        ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) s_src[tt2] * (size_t) n_in + k_off))
                        : make_uint4(0u, 0u, 0u, 0u);
                    if (m > 96) {
                        const int tt3 = xt + 96;
                        xreg[3] = (tt3 < m)
                            ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) s_src[tt3] * (size_t) n_in + k_off))
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        };
        auto store_reg = [&]() {
            uint4 * wd4 = reinterpret_cast<uint4 *>(wd);
            const uint4 * wr4 = reinterpret_cast<const uint4 *>(wreg);
            wd4[0] = wr4[0];
            wd4[1] = wr4[1];
            *reinterpret_cast<uint4 *>(sm.ab.X + xt * 72 + xc) = xreg[0];
            if (!small_m) {
                const int tt1 = xt + 32;
                *reinterpret_cast<uint4 *>(sm.ab.X + tt1 * 72 + xc) = xreg[1];
                if (big_m) {
                    const int tt2 = xt + 64;
                    *reinterpret_cast<uint4 *>(sm.ab.X + tt2 * 72 + xc) = xreg[2];
                    if (m > 96) {
                        const int tt3 = xt + 96;
                        *reinterpret_cast<uint4 *>(sm.ab.X + tt3 * 72 + xc) = xreg[3];
                    }
                }
            }
        };

        fetch_reg(0);
        store_reg();
        __syncthreads();
        for (int b = 0; b < nb32; b += 2) {
            const bool has_next = (b + 2 < nb32);
            if (has_next) { fetch_reg(b + 2); }  // next slab into registers; loads overlap the MMA below

            if (big_m) {
                if (do0) {
                    #pragma unroll
                    for (int kk = 0; kk < 64; kk += 16) {
                        wmma::load_matrix_sync(fa[0], sm.ab.W + (w_row2 * 32 + 0)  * 72 + kk, 72);
                        wmma::load_matrix_sync(fa[1], sm.ab.W + (w_row2 * 32 + 16) * 72 + kk, 72);
                        wmma::load_matrix_sync(fb[0], sm.ab.X + (w_col2 * 32 + 0)  * 72 + kk, 72);
                        wmma::mma_sync(fc[0][0], fa[0], fb[0], fc[0][0]);
                        wmma::mma_sync(fc[1][0], fa[1], fb[0], fc[1][0]);
                        if (do1) {
                            wmma::load_matrix_sync(fb[1], sm.ab.X + (w_col2 * 32 + 16) * 72 + kk, 72);
                            wmma::mma_sync(fc[0][1], fa[0], fb[1], fc[0][1]);
                            wmma::mma_sync(fc[1][1], fa[1], fb[1], fc[1][1]);
                        }
                    }
                }
            } else if (small_m) {
                if (do0) {
                    #pragma unroll
                    for (int kk = 0; kk < 64; kk += 16) {
                        wmma::load_matrix_sync(fa[0], sm.ab.W + w_row4 * 16 * 72 + kk, 72);
                        wmma::load_matrix_sync(fb[0], sm.ab.X + w_col4 * 16 * 72 + kk, 72);
                        wmma::mma_sync(fc[0][0], fa[0], fb[0], fc[0][0]);
                    }
                }
            } else if (do0) {
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    wmma::load_matrix_sync(fa[0], sm.ab.W + w_row4 * 16 * 72 + kk, 72);
                    wmma::load_matrix_sync(fb[0], sm.ab.X + (w_col4 * 32 + 0) * 72 + kk, 72);
                    wmma::mma_sync(fc[0][0], fa[0], fb[0], fc[0][0]);
                    if (do1) {
                        wmma::load_matrix_sync(fb[1], sm.ab.X + (w_col4 * 32 + 16) * 72 + kk, 72);
                        wmma::mma_sync(fc[0][1], fa[0], fb[1], fc[0][1]);
                    }
                }
            }
            __syncthreads();
            if (!has_next) { break; }
            store_reg();
            __syncthreads();
        }

        float * warp_C = sm.C + warp * 256;
        auto store_tile = [&](const wmma::fragment<wmma::accumulator, 16, 16, 16, float> & fr,
                              int r_off, int c_off) {
            wmma::store_matrix_sync(warp_C, fr, 16, wmma::mem_col_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lc = c_off + (e >> 4);
                const int lr = e & 15;
                const int gr = row0 + r_off + lr;
                if (gr < n_out && lc < m) {
                    const float v = warp_C[e] * s_sc[lc];
                    if constexpr (IS_UP) {
                        y_h[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = __float2half_rn(iq_clamped_relu2(v));
                    } else {
                        slot_out[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = v;
                    }
                }
            }
            __syncwarp();
        };
        if (big_m) {
            if (do0) {
                store_tile(fc[0][0], w_row2 * 32 + 0,  w_col2 * 32 + 0);
                store_tile(fc[1][0], w_row2 * 32 + 16, w_col2 * 32 + 0);
            }
            if (do1) {
                store_tile(fc[0][1], w_row2 * 32 + 0,  w_col2 * 32 + 16);
                store_tile(fc[1][1], w_row2 * 32 + 16, w_col2 * 32 + 16);
            }
        } else {
            const int c_base = small_m ? (w_col4 * 16) : (w_col4 * 32);
            if (do0) { store_tile(fc[0][0], w_row4 * 16, c_base); }
            if (do1) { store_tile(fc[0][1], w_row4 * 16, c_base + 16); }
        }
        if (c0 + 128 < p1) { __syncthreads(); }
    }
#else
    (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) k;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) wts; (void) x16; (void) x16_scale; (void) y_h; (void) slot_out;
#endif
}
#endif

// ================================================================================================
// 4. Dequantize IQ / K-quant rows to FP16 (SYCL oneMKL / XMX prefill + dense Q6_K) — 0 LDS, uint4 stores
// ================================================================================================

template <uint32_t TYPE, bool Vec = false>
__global__ void dequant_iq_to_f16_kernel(const uint8_t * __restrict__ W, __half * __restrict__ dst,
                                         int row0, int n_rows, int n_in, float w_scale) {
    const int nb256 = n_in >> 8;
    const int warp  = (int) threadIdx.x >> 5;
    const int lane  = (int) threadIdx.x & 31;
    const int blk_g = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    const int tot_b = n_rows * nb256;
    if (blk_g >= tot_b) { return; }

    const int lr  = blk_g / nb256;
    const int b   = blk_g - lr * nb256;
    const int gr  = row0 + lr;
    const int ib  = lane >> 2;
    const int l   = lane & 3;
    const uint8_t * blk = W + ((size_t) gr * (size_t) nb256 + (size_t) b) * (size_t) IqTraits<TYPE>::B;

    const float d0  = iq_warp_load_d<TYPE>(blk, lane);
    const float dm0 = iq_warp_load_dmin<TYPE>(blk, lane);
    int32_t wlo = 0, whi = 0;
    float   db = 0.0f, min_v = 0.0f;
    iq_decode8_warp_d<TYPE, false, Vec>(blk, nullptr, d0, dm0, ib, l, wlo, whi, db, min_v);

    const float sc_db = db * w_scale;
    alignas(16) __half h[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float q0 = (float) (int8_t) ((wlo >> (8 * j)) & 0xff);
        const float q1 = (float) (int8_t) ((whi >> (8 * j)) & 0xff);
        if constexpr (IqTraits<TYPE>::HAS_MIN) {
            const float sc_min = min_v * w_scale;
            h[j]     = __float2half(sc_db * q0 - sc_min);
            h[j + 4] = __float2half(sc_db * q1 - sc_min);
        } else {
            h[j]     = __float2half(sc_db * q0);
            h[j + 4] = __float2half(sc_db * q1);
        }
    }
    __half * out = dst + (size_t) lr * (size_t) n_in + (size_t) b * 256u + (size_t) lane * 8u;
    *reinterpret_cast<uint4 *>(out) = *reinterpret_cast<const uint4 *>(h);
}

// ================================================================================================
// 5. Dense / single-matrix dp4a GEMM (NT<=16; callers pass T<=16 single-pass) and Q6_K embedding lookup
// ================================================================================================

template <uint32_t TYPE, int NT, bool RELU2, bool Vec = false>
__global__ void gemm_iq_dp4a_tile_kernel(const uint8_t * __restrict__ W,
                                         const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                         float * __restrict__ y, int y_stride, int n_out, int n_in, int T) {
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }

    const int       nb     = n_in >> 8;
    const int       ib     = lane >> 2;
    const int       l      = lane & 3;
    const uint8_t * r      = W + (size_t) row * (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int32_t * xq_i32 = reinterpret_cast<const int32_t *>(xq);
    const size_t    xq_st  = (size_t) (n_in >> 2);
    const size_t    xd_st  = (size_t) (n_in >> 5);

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = 0.0f; }

    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
        const float     d0  = iq_warp_load_d<TYPE>(blk, lane);
        const float     dm0 = iq_warp_load_dmin<TYPE>(blk, lane);
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8_warp_d<TYPE, false, Vec>(blk, nullptr, d0, dm0, ib, l, wlo, whi, db, min_v);
        const int    bi    = b * 8 + ib;
        const size_t q_off = (size_t) bi * 8u + (size_t) (2 * l);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < T) {
                const int32_t * xqt = xq_i32 + (size_t) t * xq_st;
                const float *   xdt = xd + (size_t) t * xd_st;
                const int32_t   xlo = __ldg(&xqt[q_off]);
                const int32_t   xhi = __ldg(&xqt[q_off + 1u]);
                const float     xsc = __ldg(&xdt[bi]);
                acc[t] += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xlo, xhi, xsc);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < T) {
            float v = iq_warp_sum(acc[t]);
            if (lane == 0) {
                if constexpr (RELU2) { v = iq_clamped_relu2(v); }
                y[(size_t) t * (size_t) y_stride + (size_t) row] = v;
            }
        }
    }
}

// Split-K variant of gemm_iq_dp4a_tile_kernel for tiny-n_out matrices (e.g. ssm_alpha/beta
// n_out=8..24, idx_k n_out=128) where gridX=1..16 otherwise leaves 80-98% of V100 SMs idle.
// Writes deterministic FP32 partials reduced by dense_iq_marlin_reduce_kernel<false>.
template <uint32_t TYPE, int NT, bool Vec = false>
__global__ void gemm_iq_dp4a_tile_splitk_kernel(const uint8_t * __restrict__ W,
                                                const int8_t * __restrict__ xq, const float * __restrict__ xd,
                                                float * __restrict__ partials, int n_out, int n_in, int T) {
    const int warp    = (int) threadIdx.x >> 5;
    const int lane    = (int) threadIdx.x & 31;
    const int row     = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }

    const int       nb      = n_in >> 8;
    const int       kc      = (int) blockIdx.y;
    const int       kchunks = (int) gridDim.y;
    const int       sbs     = (nb + kchunks - 1) / kchunks;
    const int       b0      = kc * sbs;
    const int       b1      = (b0 + sbs < nb) ? (b0 + sbs) : nb;
    const int       ib      = lane >> 2;
    const int       l       = lane & 3;
    const uint8_t * r       = W + (size_t) row * (size_t) nb * (size_t) IqTraits<TYPE>::B;
    const int32_t * xq_i32  = reinterpret_cast<const int32_t *>(xq);
    const size_t    xq_st   = (size_t) (n_in >> 2);
    const size_t    xd_st   = (size_t) (n_in >> 5);

    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = 0.0f; }

    for (int b = b0; b < b1; ++b) {
        const uint8_t * blk = r + (size_t) b * (size_t) IqTraits<TYPE>::B;
        const float     d0  = iq_warp_load_d<TYPE>(blk, lane);
        const float     dm0 = iq_warp_load_dmin<TYPE>(blk, lane);
        int32_t wlo = 0, whi = 0;
        float   db = 0.0f, min_v = 0.0f;
        iq_decode8_warp_d<TYPE, false, Vec>(blk, nullptr, d0, dm0, ib, l, wlo, whi, db, min_v);
        const int    bi    = b * 8 + ib;
        const size_t q_off = (size_t) bi * 8u + (size_t) (2 * l);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < T) {
                const int32_t * xqt = xq_i32 + (size_t) t * xq_st;
                const float *   xdt = xd + (size_t) t * xd_st;
                const int32_t   xlo = __ldg(&xqt[q_off]);
                const int32_t   xhi = __ldg(&xqt[q_off + 1u]);
                const float     xsc = __ldg(&xdt[bi]);
                acc[t] += iq_dot8_dp4a<IqTraits<TYPE>::HAS_MIN>(wlo, whi, db, min_v, xlo, xhi, xsc);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < T) {
            const float v = iq_warp_sum(acc[t]);
            if (lane == 0) {
                partials[((size_t) kc * (size_t) T + (size_t) t) * (size_t) n_out + (size_t) row] = v;
            }
        }
    }
}

__global__ void embed_q6_k_kernel(const uint8_t * __restrict__ row, float * __restrict__ dst, int E, int S) {
    const int nb256 = E >> 8;
    const int tid   = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int b     = tid >> 5;
    const int lane  = tid & 31;
    if (b >= nb256) { return; }
    const int ib = lane >> 2;
    const int l  = lane & 3;
    int32_t wlo = 0, whi = 0;
    float   db = 0.0f, min_v = 0.0f;
    uint32_t dummy = 0u;
    iq_decode8<T_Q6_K>(row + (size_t) b * 210u, &dummy, ib, l, wlo, whi, db, min_v);
    const int base = b * 256 + lane * 8;
    for (int s = 0; s < S; ++s) {
        float * out = dst + (size_t) s * (size_t) E + (size_t) base;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[j]     = db * (float) (int8_t) ((wlo >> (8 * j)) & 0xff);
            out[j + 4] = db * (float) (int8_t) ((whi >> (8 * j)) & 0xff);
        }
    }
}

__global__ void embed_tokens_q6_k_kernel(const uint8_t * __restrict__ table, uint64_t rb,
                                         const int32_t * __restrict__ d_tokens,
                                         float * __restrict__ dst, int E, int S) {
    const int t     = (int) blockIdx.y;
    const int nb256 = E >> 8;
    const int tid   = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int b     = tid >> 5;
    const int lane  = tid & 31;
    if (b >= nb256) { return; }
    const uint8_t * row = table + (size_t) d_tokens[t] * (size_t) rb;
    const int ib = lane >> 2;
    const int l  = lane & 3;
    int32_t wlo = 0, whi = 0;
    float   db = 0.0f, min_v = 0.0f;
    uint32_t dummy = 0u;
    iq_decode8<T_Q6_K>(row + (size_t) b * 210u, &dummy, ib, l, wlo, whi, db, min_v);
    const int base = b * 256 + lane * 8;
    for (int s = 0; s < S; ++s) {
        float * out = dst + ((size_t) t * (size_t) S + (size_t) s) * (size_t) E + (size_t) base;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[j]     = db * (float) (int8_t) ((wlo >> (8 * j)) & 0xff);
            out[j + 4] = db * (float) (int8_t) ((whi >> (8 * j)) & 0xff);
        }
    }
}

// ================================================================================================
// 6. Standalone unit-test helpers (Q8_0 activation quant + CSR grouping)
// ================================================================================================

__global__ void iq_test_quant_x_q8_kernel(const float * __restrict__ x, int x_stride,
                                          int8_t * __restrict__ xq, float * __restrict__ xd, int n_in) {
    const int row  = (int) blockIdx.y;
    const int b    = (int) blockIdx.x * ((int) blockDim.x >> 5) + ((int) threadIdx.x >> 5);
    const int lane = (int) threadIdx.x & 31;
    const int nb   = n_in >> 5;
    if (b >= nb) { return; }
    const float v = x[(size_t) row * (size_t) x_stride + (size_t) b * 32u + (size_t) lane];
    float am = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) { am = fmaxf(am, __shfl_down_sync(0xffffffffu, am, off)); }
    am = __shfl_sync(0xffffffffu, am, 0);
    const float d   = am / 127.0f;
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int q = __float2int_rn(v * inv);
    if (q > 127) { q = 127; } else if (q < -127) { q = -127; }
    xq[(size_t) row * (size_t) n_in + (size_t) b * 32u + (size_t) lane] = (int8_t) q;
    if (lane == 0) { xd[(size_t) row * (size_t) nb + (size_t) b] = d; }
}

__global__ void iq_test_group_pairs_kernel(const int32_t * __restrict__ ids, int n_pairs, int n_exp,
                                           int32_t * __restrict__ uniq_eids, int32_t * __restrict__ exp_off,
                                           int32_t * __restrict__ sorted_pairs, int32_t * __restrict__ d_n_uniq) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    const int tid = (int) threadIdx.x;
    for (int e = tid; e < n_exp; e += (int) blockDim.x) { s_cnt[e] = 0; }
    __syncthreads();
    for (int i = tid; i < n_pairs; i += (int) blockDim.x) {
        const int32_t eid = ids[i];
        if (eid >= 0 && eid < n_exp) { atomicAdd(&s_cnt[eid], 1); }
    }
    __syncthreads();
    if (tid == 0) {
        int u = 0, off = 0;
        for (int e = 0; e < n_exp; ++e) {
            const int c = s_cnt[e];
            s_cur[e] = off;
            if (c > 0) {
                uniq_eids[u] = e;
                exp_off[u]   = off;
                ++u;
                off += c;
            }
        }
        exp_off[u] = off;
        *d_n_uniq  = u;
    }
    __syncthreads();
    for (int i = tid; i < n_pairs; i += (int) blockDim.x) {
        const int32_t eid = ids[i];
        if (eid >= 0 && eid < n_exp) {
            const int pos = atomicAdd(&s_cur[eid], 1);
            sorted_pairs[pos] = i;
        }
    }
}


// ================================================================================================
// 3. Tiled grouped MoE kernels (dp4a): prompt reading on CUDA GPUs without WMMA (Pascal)
// ================================================================================================
// A block takes 16 * RM output rows of one expert and that expert's (token, expert) pairs in tiles of 16 * PN, and
// walks the dot product in 64-value slices. Each slice's weight rows are decoded to int8 in shared memory once and
// the tile's int8 activations are staged once (gathered through sorted_pairs); each thread accumulates an RM-row x
// PN-pair block in registers across the whole dot product, with no warp reductions. The slices are double-buffered:
// a thread issues its global loads for slice s + 1 into registers (IQ3_S's scale, grid-index, high-bit and sign
// bytes, two words a row, and its share of the activations) before computing slice s from shared memory, then
// decodes them into the other buffer, so one barrier a slice and the loads overlap the dp4a work. The grouped
// kernels above give each output row a warp and re-read every pair's activations for every row.
//
// IQ3_S only for now: one scale per 32 values (db in iq_decode8 depends on ib alone), so a 32-value sub-block is 8
// dp4a and one scaled add. Thread tx owns rows tx + 16 i, so a warp's 16 consecutive rows write one 64-byte run per
// pair. Routing is skewed (Mistral 5 Nano, a 2K prompt: 12% of the experts take half the pairs, a quarter take 8 or
// fewer), so the launcher runs this twice, a narrow tile for the experts with few pairs and a wide one for the rest;
// a block whose expert is in the other class returns at once.
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
constexpr int kTiKS = 64;                  // int8 values a slice

template <uint32_t TYPE, int TAB_WORDS, int RM, int PN, bool DOWN>
__global__ __launch_bounds__(256) void moe_iq_tiled_dp4a_kernel(
        const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table, uint64_t expert_stride,
        int n_in, int n_out, int k, const int32_t * __restrict__ uniq_eids, const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ sorted_pairs, const int32_t * __restrict__ d_n_uniq,
        const float * __restrict__ wts, const int8_t * __restrict__ xq, const float * __restrict__ xd,
        float * __restrict__ y, bool wave_local, int min_pairs, int max_pairs) {
    static_assert(TYPE == T_IQ3_S, "the tiled kernel assumes one scale per 32 values and IQ3_S's block layout");
    constexpr int BM    = 16 * RM;             // output rows a block
    constexpr int BN    = 16 * PN;             // pairs a tile
    constexpr int KW    = kTiKS / 4;           // int32 words a staged row
    constexpr int SW    = KW + 1;              // + 1 against bank conflicts
    constexpr int NS    = kTiKS / 32;          // 32-value sub-blocks a slice
    constexpr int SPB   = 256 / kTiKS;         // slices a super-block
    constexpr int LPR   = 32 / SPB;            // lanes that decode one row's slice (8 values each)
    constexpr int NPASS = BM / (8 * SPB);      // rows a lane decodes a slice
    constexpr int XW    = (BN * KW + 255) / 256;
    constexpr int XD    = (BN * NS + 255) / 256;
    constexpr int B     = IqTraits<TYPE>::B;
    static_assert(BM % (8 * SPB) == 0, "a block's rows divide into warp passes");
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int p0 = exp_off[u], p1 = exp_off[u + 1];
    if (p1 - p0 < min_pairs || p1 - p0 > max_pairs) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    __shared__ uint32_t s_tab[TAB_WORDS];
    __shared__ int32_t  sW[2][BM * SW];
    __shared__ int32_t  sX[2][BN * SW];
    __shared__ float    sWd[2][BM * NS];
    __shared__ float    sXd[2][BN * NS];
    __shared__ int32_t  sIn[BN];
    __shared__ int32_t  sOut[BN];
    __shared__ float    sWt[BN];
    iq_load_tab<TYPE, true>(s_tab);

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int dr   = lane / LPR, q = lane % LPR, l = q & 3, qb = q >> 2;
    const int tx   = tid & 15, ty = tid >> 4;
    const int row0 = (int) blockIdx.x * BM;
    const int nb   = n_in >> 8, nst = nb * SPB;
    const size_t rb = (size_t) nb * (size_t) B;
    const int32_t * xq32 = reinterpret_cast<const int32_t *>(xq);
    const size_t xq_w  = (size_t) (n_in >> 2);
    const size_t xd_st = (size_t) (n_in >> 5);

    for (int c0 = p0; c0 < p1; c0 += BN) {
        const int m = min(BN, p1 - c0);
        __syncthreads();
        for (int c = tid; c < BN; c += 256) {
            int32_t in_i = 0, out_i = 0;
            float   wt   = 0.0f;
            if (c < m) {
                const int32_t pr = sorted_pairs[c0 + c];
                if constexpr (DOWN) {
                    in_i  = wave_local ? (c0 + c) : pr;
                    out_i = pr;
                    wt    = wts[pr];
                } else {
                    in_i  = pr / k;
                    out_i = wave_local ? (c0 + c) : pr;
                }
            }
            sIn[c] = in_i; sOut[c] = out_i; sWt[c] = wt;
        }
        __syncthreads();
        uint32_t ra[NPASS], rbits[NPASS];
        int32_t  xr[XW];
        float    xdr[XD];
        auto fetch = [&](int st) {
            const int b = st / SPB, h = st % SPB, ib = h * NS + qb;
            #pragma unroll
            for (int n = 0; n < NPASS; ++n) {
                const int row = row0 + warp * SPB + dr + n * 8 * SPB;
                uint32_t A = 0u, Bb = 0u;
                if (row < n_out) {
                    const uint8_t * blk = exp_base + (size_t) row * rb + (size_t) b * (size_t) B;
                    const uint32_t d16 = (uint32_t) __ldg(blk) | ((uint32_t) __ldg(blk + 1) << 8);
                    const uint32_t q2  = (uint32_t) __ldg(blk + 2 + 8 * ib + 2 * l) |
                                         ((uint32_t) __ldg(blk + 3 + 8 * ib + 2 * l) << 8);
                    A  = d16 | (q2 << 16);
                    Bb = (uint32_t) __ldg(blk + 106 + (ib >> 1)) | ((uint32_t) __ldg(blk + 66 + ib) << 8) |
                         ((uint32_t) __ldg(blk + 74 + 4 * ib + l) << 16);
                }
                ra[n] = A; rbits[n] = Bb;
            }
            #pragma unroll
            for (int n = 0; n < XW; ++n) {
                const int e = tid + 256 * n, c = e / KW, wd = e % KW;
                xr[n] = (e < BN * KW && c < m)
                    ? __ldg(&xq32[(size_t) sIn[c] * xq_w + (size_t) b * 64u + (size_t) (h * KW + wd)]) : 0;
            }
            #pragma unroll
            for (int n = 0; n < XD; ++n) {
                const int e = tid + 256 * n, c = e / NS, sb = e % NS;
                xdr[n] = (e < BN * NS && c < m)
                    ? __ldg(&xd[(size_t) sIn[c] * xd_st + (size_t) b * 8u + (size_t) (h * NS + sb)]) : 0.0f;
            }
        };
        auto store = [&](int st, int buf) {         // IQ3_S's decode (iq_decode8) on the fetched bytes
            const int ib = (st % SPB) * NS + qb;
            #pragma unroll
            for (int n = 0; n < NPASS; ++n) {
                const int rr = warp * SPB + dr + n * 8 * SPB;
                const uint32_t A = ra[n], Bb = rbits[n];
                const float    d   = __half2float(__ushort_as_half((unsigned short) (A & 0xffffu)));
                const uint32_t q2  = A >> 16, sc = Bb & 255u, hb = (Bb >> 8) & 255u, sgn = (Bb >> 16) & 255u;
                const int      s   = (ib & 1) ? (int) (sc >> 4) : (int) (sc & 15u);
                const uint32_t i0  = (q2 & 255u) | ((hb << (8 - 2 * l)) & 256u);
                const uint32_t i1  = (q2 >> 8)   | ((hb << (7 - 2 * l)) & 256u);
                const int      lw  = qb * 8 + 2 * l;
                sW[buf][rr * SW + lw]     = iq_sgn4(s_tab[i0], sgn);
                sW[buf][rr * SW + lw + 1] = iq_sgn4(s_tab[i1], sgn >> 4);
                if (l == 0) { sWd[buf][rr * NS + qb] = d * (float) (1 + 2 * s); }
            }
            #pragma unroll
            for (int n = 0; n < XW; ++n) {
                const int e = tid + 256 * n;
                if (e < BN * KW) { sX[buf][(e / KW) * SW + e % KW] = xr[n]; }
            }
            #pragma unroll
            for (int n = 0; n < XD; ++n) {
                const int e = tid + 256 * n;
                if (e < BN * NS) { sXd[buf][(e / NS) * NS + e % NS] = xdr[n]; }
            }
        };
        float facc[RM][PN];
        #pragma unroll
        for (int i = 0; i < RM; ++i) {
            #pragma unroll
            for (int j = 0; j < PN; ++j) { facc[i][j] = 0.0f; }
        }
        fetch(0);
        store(0, 0);
        __syncthreads();
        for (int st = 0; st < nst; ++st) {
            const int buf = st & 1;
            if (st + 1 < nst) { fetch(st + 1); }
            #pragma unroll
            for (int sb = 0; sb < NS; ++sb) {
                int32_t acc[RM][PN];
                #pragma unroll
                for (int i = 0; i < RM; ++i) {
                    #pragma unroll
                    for (int j = 0; j < PN; ++j) { acc[i][j] = 0; }
                }
                #pragma unroll
                for (int wd = 0; wd < 8; ++wd) {
                    int32_t wv[RM], xv[PN];
                    #pragma unroll
                    for (int i = 0; i < RM; ++i) { wv[i] = sW[buf][(tx + 16 * i) * SW + sb * 8 + wd]; }
                    #pragma unroll
                    for (int j = 0; j < PN; ++j) { xv[j] = sX[buf][(ty * PN + j) * SW + sb * 8 + wd]; }
                    #pragma unroll
                    for (int i = 0; i < RM; ++i) {
                        #pragma unroll
                        for (int j = 0; j < PN; ++j) { acc[i][j] = __dp4a(wv[i], xv[j], acc[i][j]); }
                    }
                }
                #pragma unroll
                for (int i = 0; i < RM; ++i) {
                    const float wd_s = sWd[buf][(tx + 16 * i) * NS + sb];
                    #pragma unroll
                    for (int j = 0; j < PN; ++j) { facc[i][j] += (wd_s * sXd[buf][(ty * PN + j) * NS + sb]) * (float) acc[i][j]; }
                }
            }
            if (st + 1 < nst) { store(st + 1, buf ^ 1); }
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j < PN; ++j) {
            const int c = ty * PN + j;
            if (c >= m) { continue; }
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                const int row = row0 + tx + 16 * i;
                if (row >= n_out) { continue; }
                const float v = facc[i][j];
                y[(size_t) sOut[c] * (size_t) n_out + (size_t) row] = DOWN ? sWt[c] * v : iq_clamped_relu2(v);
            }
        }
    }
}
#endif

// Dispatch macro across all 10 supported IQ/K super-block types.
#define NC_IQ_DISPATCH(TYPE, FN, ...)                                          \
    switch (TYPE) {                                                            \
        case T_IQ2_XXS: FN<T_IQ2_XXS, IqTraits<T_IQ2_XXS>::TAB>(__VA_ARGS__); break; \
        case T_IQ2_XS:  FN<T_IQ2_XS,  IqTraits<T_IQ2_XS>::TAB>(__VA_ARGS__);  break; \
        case T_IQ2_S:   FN<T_IQ2_S,   IqTraits<T_IQ2_S>::TAB>(__VA_ARGS__);   break; \
        case T_IQ3_XXS: FN<T_IQ3_XXS, IqTraits<T_IQ3_XXS>::TAB>(__VA_ARGS__); break; \
        case T_IQ3_S:   FN<T_IQ3_S,   IqTraits<T_IQ3_S>::TAB>(__VA_ARGS__);   break; \
        case T_IQ4_XS:  FN<T_IQ4_XS,  IqTraits<T_IQ4_XS>::TAB>(__VA_ARGS__);  break; \
        case T_Q2_K:    FN<T_Q2_K,    IqTraits<T_Q2_K>::TAB>(__VA_ARGS__);    break; \
        case T_Q3_K:    FN<T_Q3_K,    IqTraits<T_Q3_K>::TAB>(__VA_ARGS__);    break; \
        case T_Q4_K:    FN<T_Q4_K,    IqTraits<T_Q4_K>::TAB>(__VA_ARGS__);    break; \
        case T_Q6_K:    FN<T_Q6_K,    IqTraits<T_Q6_K>::TAB>(__VA_ARGS__);    break; \
        default:                                                               \
            throw nc::error("nc_iq_gpu: unsupported quant type " + std::string(type_name(TYPE))); \
    }

// Same dispatch with the R7 Vec=true kernel instantiations (only selected for Q3_K/Q4_K at runtime).
#define NC_IQ_DISPATCH_VEC(TYPE, FN, ...)                                      \
    switch (TYPE) {                                                            \
        case T_IQ2_XXS: FN<T_IQ2_XXS, IqTraits<T_IQ2_XXS>::TAB, true>(__VA_ARGS__); break; \
        case T_IQ2_XS:  FN<T_IQ2_XS,  IqTraits<T_IQ2_XS>::TAB, true>(__VA_ARGS__);  break; \
        case T_IQ2_S:   FN<T_IQ2_S,   IqTraits<T_IQ2_S>::TAB, true>(__VA_ARGS__);   break; \
        case T_IQ3_XXS: FN<T_IQ3_XXS, IqTraits<T_IQ3_XXS>::TAB, true>(__VA_ARGS__); break; \
        case T_IQ3_S:   FN<T_IQ3_S,   IqTraits<T_IQ3_S>::TAB, true>(__VA_ARGS__);   break; \
        case T_IQ4_XS:  FN<T_IQ4_XS,  IqTraits<T_IQ4_XS>::TAB, true>(__VA_ARGS__);  break; \
        case T_Q2_K:    FN<T_Q2_K,    IqTraits<T_Q2_K>::TAB, true>(__VA_ARGS__);    break; \
        case T_Q3_K:    FN<T_Q3_K,    IqTraits<T_Q3_K>::TAB, true>(__VA_ARGS__);    break; \
        case T_Q4_K:    FN<T_Q4_K,    IqTraits<T_Q4_K>::TAB, true>(__VA_ARGS__);    break; \
        case T_Q6_K:    FN<T_Q6_K,    IqTraits<T_Q6_K>::TAB, true>(__VA_ARGS__);    break; \
        default:                                                               \
            throw nc::error("nc_iq_gpu: unsupported quant type " + std::string(type_name(TYPE))); \
    }

template <uint32_t TYPE, int TAB_WORDS, bool Vec = false>
void launch_up_dp4a_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                         int n_in, int n_out, const int32_t * ids, int k, int T,
                         const int8_t * xq, const float * xd, float * y, cudaStream_t st) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    const dim3 grid((unsigned) iq_grid_for(n_out, 8), (unsigned) k, (unsigned) T);
#else
    const dim3 grid((unsigned) iq_grid_for(n_out, 16), (unsigned) k, (unsigned) T);
#endif
    moe_up_iq_dp4a_kernel<TYPE, TAB_WORDS, Vec><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, ids, k, xq, xd, y);
    NC_IQ_CK(cudaGetLastError());
}

template <uint32_t TYPE, int TAB_WORDS, bool Vec = false>
void launch_down_dp4a_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                           int n_in, int n_out, const int32_t * ids, const float * wts, int k, int T,
                           const int8_t * xq, const float * xd, float * slot_out, cudaStream_t st) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    const dim3 grid((unsigned) iq_grid_for(n_out, 8), (unsigned) k, (unsigned) T);
#else
    const dim3 grid((unsigned) iq_grid_for(n_out, 16), (unsigned) k, (unsigned) T);
#endif
    moe_down_slot_iq_dp4a_kernel<TYPE, TAB_WORDS, Vec><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, ids, wts, k, xq, xd, slot_out);
    NC_IQ_CK(cudaGetLastError());
}

template <uint32_t TYPE, int TAB_WORDS, bool Vec = false>
void launch_up_grouped_dp4a_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                 int n_in, int n_out, int k, int max_u,
                                 const int32_t * uniq_eids, const int32_t * exp_off,
                                 const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                 const int8_t * xq, const float * xd, float * y,
                                 bool wave_local, cudaStream_t st, int T = 0) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    const dim3 grid((unsigned) iq_grid_for(n_out, 8), (unsigned) max_u, 1u);
    // FAST_M1 (MAYA_NC_IQ_FAST_M1, default OFF): dedicated m<=2 Q3_K/Q4_K kernel for small-T decode
    // (T <= 32, where most experts serve 1-2 tokens). Forces the Vec decode path and needs 8 B-aligned
    // xq for the int2 loads; anything else falls through to the legacy dispatch below.
    if constexpr (TYPE == T_Q3_K || TYPE == T_Q4_K) {
        if (nc_iq_fast_m1_enabled() && T > 0 && T <= 32 &&
            (reinterpret_cast<uintptr_t>(xq) & 7u) == 0u) {
            moe_up_iq_grouped_dp4a_fastm1_kernel<TYPE><<<grid, 256, 0, st>>>(
                W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, xq, xd, y, wave_local);
            NC_IQ_CK(cudaGetLastError());
            return;
        }
    }
    // R4 (MAYA_NC_IQ_SMALL_T): dispatch on actual T, not the max_u cap. max_u is min(n_exp, T*k) at call
    // sites, so (T*k)/max_u is 1 when T*k <= n_exp and the true avg pairs/expert otherwise. At T <= 32
    // with avg <= 2 the register-fat CM=16 kernel only decodes/predicates for tokens that are not there;
    // the CM<=2 small kernel (correct for any m) is strictly leaner. T=0 (unknown) keeps legacy dispatch.
    const bool small_t = nc_iq_small_t_enabled() && T > 0 && T <= 32 && max_u > 0 && k > 0 &&
                         ((float) (T * k) / (float) max_u) <= 2.0f;
    if (max_u <= 16) {
        moe_up_iq_grouped_dp4a_t1_kernel<TYPE, Vec><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, xq, xd, y, wave_local);
    } else if (max_u <= 128 || small_t) {
        moe_up_iq_grouped_dp4a_small_kernel<TYPE, Vec><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, xq, xd, y, wave_local);
    } else {
        moe_up_iq_grouped_dp4a_kernel<TYPE, TAB_WORDS, Vec><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, xq, xd, y, wave_local);
    }
#else
    (void) T;
    const dim3 grid((unsigned) iq_grid_for(n_out, 16), (unsigned) max_u, 1u);
    moe_up_iq_grouped_dp4a_kernel<TYPE, TAB_WORDS, Vec><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, xq, xd, y, wave_local);
#endif
    NC_IQ_CK(cudaGetLastError());
}

template <uint32_t TYPE, int TAB_WORDS, bool Vec = false>
void launch_down_grouped_dp4a_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                   int n_in, int n_out, int max_u,
                                   const int32_t * uniq_eids, const int32_t * exp_off,
                                   const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                   const float * wts, const int8_t * xq, const float * xd,
                                   float * slot_out, bool wave_local, cudaStream_t st, int T = 0) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    const dim3 grid((unsigned) iq_grid_for(n_out, 8), (unsigned) max_u, 1u);
    // FAST_M1 (MAYA_NC_IQ_FAST_M1, default OFF): see the up launcher. Down keys on T directly.
    if constexpr (TYPE == T_Q3_K || TYPE == T_Q4_K) {
        if (nc_iq_fast_m1_enabled() && T > 0 && T <= 32 &&
            (reinterpret_cast<uintptr_t>(xq) & 7u) == 0u) {
            moe_down_slot_iq_grouped_dp4a_fastm1_kernel<TYPE><<<grid, 256, 0, st>>>(
                W, table, expert_stride, n_in, n_out, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, slot_out, wave_local);
            NC_IQ_CK(cudaGetLastError());
            return;
        }
    }
    // R4 (MAYA_NC_IQ_SMALL_T): the down launcher has no k, so key on T directly (T <= 32 => avg m small for
    // the 512-expert layout; the CM<=2 small kernel is correct for any m regardless). T=0 keeps legacy.
    const bool small_t = nc_iq_small_t_enabled() && T > 0 && T <= 32;
    if (max_u <= 16) {
        moe_down_slot_iq_grouped_dp4a_t1_kernel<TYPE, Vec><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, slot_out, wave_local);
    } else if (max_u <= 128 || small_t) {
        moe_down_slot_iq_grouped_dp4a_small_kernel<TYPE, Vec><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, slot_out, wave_local);
    } else {
        moe_down_slot_iq_grouped_dp4a_kernel<TYPE, TAB_WORDS, Vec><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, slot_out, wave_local);
    }
#elif defined(MAYA_USE_HIP)
    (void) T;
    const dim3 grid((unsigned) iq_grid_for(n_out, 16), (unsigned) max_u, 1u);
    moe_down_slot_iq_grouped_dp4a_kernel<TYPE, TAB_WORDS, Vec><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, slot_out, wave_local);
#else
    (void) T;
    const dim3 grid((unsigned) iq_grid_for(n_out, 8), (unsigned) max_u, 1u);
    moe_down_slot_iq_grouped_dp4a_kernel<TYPE, TAB_WORDS, Vec><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, slot_out, wave_local);
#endif
    NC_IQ_CK(cudaGetLastError());
}

#if defined(MAYA_USE_HIP)
template <uint32_t TYPE, int TAB_WORDS>
void launch_up_grouped_wmma_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                 int n_in, int n_out, int k, int max_u,
                                 const int32_t * uniq_eids, const int32_t * exp_off,
                                 const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                 const float * latent_d, const short * latent_bf16,
                                 short * y_bf16, cudaStream_t st) {
    const dim3 grid((unsigned) iq_grid_for(n_out, 128), (unsigned) max_u, 1u);
    moe_iq_grouped_wmma_128x64_k64_kernel<TYPE, TAB_WORDS, true><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
        nullptr, latent_d, latent_bf16, y_bf16, nullptr);
    NC_IQ_CK(cudaGetLastError());
}

template <uint32_t TYPE, int TAB_WORDS>
void launch_down_grouped_wmma_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                   int n_in, int n_out, int max_u,
                                   const int32_t * uniq_eids, const int32_t * exp_off,
                                   const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                   const float * wts, const short * x_bf16,
                                   float * slot_out, cudaStream_t st) {
    const dim3 grid((unsigned) iq_grid_for(n_out, 128), (unsigned) max_u, 1u);
    moe_iq_grouped_wmma_128x64_k64_kernel<TYPE, TAB_WORDS, false><<<grid, 256, 0, st>>>(
        W, table, expert_stride, n_in, n_out, 1, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
        wts, nullptr, x_bf16, nullptr, slot_out);
    NC_IQ_CK(cudaGetLastError());
}
#endif

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
template <uint32_t TYPE, int TAB_WORDS, bool Vec = false, bool MARLIN_LAYOUT = false>
void launch_up_grouped_cuda_wmma_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                      int n_in, int n_out, int k, int max_u,
                                      const int32_t * uniq_eids, const int32_t * exp_off,
                                      const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                      const __half * x16, const float * x16_scale,
                                      __half * y_h, cudaStream_t st) {
    const dim3 grid((unsigned) iq_grid_for(n_out, 64), (unsigned) max_u, 1u);
    if (nc_iq_wmma_db_enabled()) {
        // R2: register-prefetched double-buffered variant (Volta has no cp.async). Set the smem carveout
        // once per instantiation so the 28.6 KiB static tile fits 2 CTAs/SM on sm_70's 96 KiB/SM.
        static const int db_attr_once = [](const void * fn) {
            (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            return 1;
        }((const void *) &moe_iq_grouped_cuda_wmma_k64_db_kernel<TYPE, TAB_WORDS, true, Vec, MARLIN_LAYOUT>);
        (void) db_attr_once;
        moe_iq_grouped_cuda_wmma_k64_db_kernel<TYPE, TAB_WORDS, true, Vec, MARLIN_LAYOUT><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
            nullptr, x16, x16_scale, y_h, nullptr);
    } else {
        moe_iq_grouped_cuda_wmma_k64_kernel<TYPE, TAB_WORDS, true, Vec, MARLIN_LAYOUT><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
            nullptr, x16, x16_scale, y_h, nullptr);
    }
    NC_IQ_CK(cudaGetLastError());
}

template <uint32_t TYPE, int TAB_WORDS, bool Vec = false, bool MARLIN_LAYOUT = false>
void launch_down_grouped_cuda_wmma_impl(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                        int n_in, int n_out, int max_u,
                                        const int32_t * uniq_eids, const int32_t * exp_off,
                                        const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                        const float * wts, const __half * x_h,
                                        float * slot_out, cudaStream_t st) {
    const dim3 grid((unsigned) iq_grid_for(n_out, 64), (unsigned) max_u, 1u);
    if (nc_iq_wmma_db_enabled()) {
        static const int db_attr_once = [](const void * fn) {
            (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            return 1;
        }((const void *) &moe_iq_grouped_cuda_wmma_k64_db_kernel<TYPE, TAB_WORDS, false, Vec, MARLIN_LAYOUT>);
        (void) db_attr_once;
        moe_iq_grouped_cuda_wmma_k64_db_kernel<TYPE, TAB_WORDS, false, Vec, MARLIN_LAYOUT><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, 1, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
            wts, x_h, nullptr, nullptr, slot_out);
    } else {
        moe_iq_grouped_cuda_wmma_k64_kernel<TYPE, TAB_WORDS, false, Vec, MARLIN_LAYOUT><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, 1, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
            wts, x_h, nullptr, nullptr, slot_out);
    }
    NC_IQ_CK(cudaGetLastError());
}
#endif

template <uint32_t TYPE, int TAB_WORDS, bool Vec = false>
void launch_dequant_f16_impl(const uint8_t * W, __half * dst, int row0, int n_rows, int n_in,
                             float w_scale, cudaStream_t st) {
    (void) TAB_WORDS;
    const int tot_b = n_rows * (n_in >> 8);
    if (tot_b <= 0) { return; }
    dequant_iq_to_f16_kernel<TYPE, Vec><<<(unsigned) iq_grid_for(tot_b, 8), 256, 0, st>>>(
        W, dst, row0, n_rows, n_in, w_scale);
    NC_IQ_CK(cudaGetLastError());
}

template <uint32_t TYPE, int TAB_WORDS, bool Vec = false>
void launch_dense_dp4a_impl(const uint8_t * W, const int8_t * xq, const float * xd,
                            float * y, int y_stride, int n_out, int n_in, int T,
                            bool relu2, cudaStream_t st) {
    (void) TAB_WORDS;
    // NT=16 register guard (ptxas-verified sm_70): gemm_iq_dp4a_tile_kernel<TYPE,16> uses
    // 151 regs (Q4_K), 149 (Q4_K Vec) and 147 (Q2_K) per thread on 256-thread blocks =
    // very low occupancy. For those types with 9 <= T <= 16, split into an NT=8 pass over
    // the first 8 tokens plus an NT<=8 pass over the rest (NT=8: 48-55 regs): weights are
    // read twice, but registers stay bounded and results are identical (per-token rows are
    // independent). MARLIN-DENSE-DP4A (above) avoids the trade-off entirely when enabled.
    if constexpr (TYPE == T_Q4_K || TYPE == T_Q2_K) {
        if (T > 8 && T <= 16) {
            launch_dense_dp4a_impl<TYPE, TAB_WORDS, Vec>(W, xq, xd, y, y_stride, n_out, n_in, 8, relu2, st);
            launch_dense_dp4a_impl<TYPE, TAB_WORDS, Vec>(W, xq + (size_t) 8 * (size_t) n_in,
                                                         xd + (size_t) 8 * (size_t) (n_in >> 5),
                                                         y + (size_t) 8 * (size_t) y_stride, y_stride, n_out, n_in,
                                                         T - 8, relu2, st);
            return;
        }
    }
    if (T > 16) {  // chunk into NT=8 passes (the NT=8 kernel guards t < T per chunk)
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int b = (T - t0 < 8) ? (T - t0) : 8;
            launch_dense_dp4a_impl<TYPE, TAB_WORDS, Vec>(W, xq + (size_t) t0 * (size_t) n_in,
                                                         xd + (size_t) t0 * (size_t) (n_in >> 5),
                                                         y + (size_t) t0 * (size_t) y_stride, y_stride, n_out, n_in,
                                                         b, relu2, st);
        }
        return;
    }
    const int blocks = iq_grid_for(n_out, 8);
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    const int nb = n_in >> 8;
    if (!relu2 && blocks <= 16 && nb >= 4) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            const int kchunks = dense_marlin_eff_kchunks(nb, (160 + blocks - 1) / blocks);
            if (kchunks > 1) {
                cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                const bool capturing = cudaStreamIsCapturing(st, &cap_status) == cudaSuccess &&
                                       cap_status != cudaStreamCaptureStatusNone;
                float * partials = dense_marlin_partials_ensure(dev, (size_t) kchunks * (size_t) T * (size_t) n_out, !capturing);
                if (partials) {
                    const dim3 grid((unsigned) blocks, (unsigned) kchunks, 1u);
                    if (T == 1)      { gemm_iq_dp4a_tile_splitk_kernel<TYPE, 1, Vec><<<grid, 256, 0, st>>>(W, xq, xd, partials, n_out, n_in, 1); }
                    else if (T == 2) { gemm_iq_dp4a_tile_splitk_kernel<TYPE, 2, Vec><<<grid, 256, 0, st>>>(W, xq, xd, partials, n_out, n_in, 2); }
                    else if (T == 3) { gemm_iq_dp4a_tile_splitk_kernel<TYPE, 3, Vec><<<grid, 256, 0, st>>>(W, xq, xd, partials, n_out, n_in, 3); }
                    else if (T == 4) { gemm_iq_dp4a_tile_splitk_kernel<TYPE, 4, Vec><<<grid, 256, 0, st>>>(W, xq, xd, partials, n_out, n_in, 4); }
                    else if (T <= 8)  { gemm_iq_dp4a_tile_splitk_kernel<TYPE, 8, Vec><<<grid, 256, 0, st>>>(W, xq, xd, partials, n_out, n_in, T); }
                    else if (T <= 16) { gemm_iq_dp4a_tile_splitk_kernel<TYPE, 16, Vec><<<grid, 256, 0, st>>>(W, xq, xd, partials, n_out, n_in, T); }
                    else              { gemm_iq_dp4a_tile_splitk_kernel<TYPE, 8, Vec><<<grid, 256, 0, st>>>(W, xq, xd, partials, n_out, n_in, T); }
                    const unsigned rblocks = (unsigned) iq_grid_for(T * n_out, 256);
                    dense_iq_marlin_reduce_kernel<false><<<rblocks, 256, 0, st>>>(partials, y, y_stride, n_out, T, kchunks);
                    NC_IQ_CK(cudaGetLastError());
                    return;
                }
            }
        }
    }
#endif
    // NT is accumulator capacity (kernel guards t < T): 9..16 take NT=16 so a T=16 call reads each
    // weight block ONCE for all 16 tokens instead of two NT=8 passes re-reading the matrix.
    if (relu2) {
        if (T == 1)      { gemm_iq_dp4a_tile_kernel<TYPE, 1, true, Vec><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 1); }
        else if (T == 2) { gemm_iq_dp4a_tile_kernel<TYPE, 2, true, Vec><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 2); }
        else if (T == 3) { gemm_iq_dp4a_tile_kernel<TYPE, 3, true, Vec><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 3); }
        else if (T == 4) { gemm_iq_dp4a_tile_kernel<TYPE, 4, true, Vec><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 4); }
        else if (T <= 8)  { gemm_iq_dp4a_tile_kernel<TYPE, 8, true, Vec><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, T); }
        else if (T <= 16) { gemm_iq_dp4a_tile_kernel<TYPE, 16, true, Vec><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, T); }
        else             { gemm_iq_dp4a_tile_kernel<TYPE, 8, true, Vec><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, T); }
    } else {
        if (T == 1)      { gemm_iq_dp4a_tile_kernel<TYPE, 1, false, Vec><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 1); }
        else if (T == 2) { gemm_iq_dp4a_tile_kernel<TYPE, 2, false, Vec><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 2); }
        else if (T == 3) { gemm_iq_dp4a_tile_kernel<TYPE, 3, false, Vec><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 3); }
        else if (T == 4) { gemm_iq_dp4a_tile_kernel<TYPE, 4, false, Vec><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, 4); }
        else if (T <= 8)  { gemm_iq_dp4a_tile_kernel<TYPE, 8, false, Vec><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, T); }
        else if (T <= 16) { gemm_iq_dp4a_tile_kernel<TYPE, 16, false, Vec><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, T); }
        else             { gemm_iq_dp4a_tile_kernel<TYPE, 8, false, Vec><<<blocks, 256, 0, st>>>(W, xq, xd, y, y_stride, n_out, n_in, T); }
    }
    NC_IQ_CK(cudaGetLastError());
}


#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
template <uint32_t TYPE, int TAB_WORDS, int RM, int PN>
void launch_tiled_class(bool down, const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                        int n_in, int n_out, int k, int max_u, const int32_t * uniq_eids, const int32_t * exp_off,
                        const int32_t * sorted_pairs, const int32_t * d_n_uniq, const float * wts,
                        const int8_t * xq, const float * xd, float * y, bool wave_local, int min_pairs, int max_pairs,
                        cudaStream_t st) {
    const dim3 grid((unsigned) iq_grid_for(n_out, 16 * RM), (unsigned) max_u, 1u);
    if (down) {
        moe_iq_tiled_dp4a_kernel<TYPE, TAB_WORDS, RM, PN, true><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, y,
            wave_local, min_pairs, max_pairs);
    } else {
        moe_iq_tiled_dp4a_kernel<TYPE, TAB_WORDS, RM, PN, false><<<grid, 256, 0, st>>>(
            W, table, expert_stride, n_in, n_out, k, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, y,
            wave_local, min_pairs, max_pairs);
    }
    NC_IQ_CK(cudaGetLastError());
}

// Two classes by an expert's pairs (measured on a Tesla P40 with Mistral 5 Nano's recorded routing): 64 rows x 32
// pairs for up to 32 pairs, 64 x 64 above.
template <uint32_t TYPE, int TAB_WORDS>
void launch_tiled_dp4a_impl(bool down, const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                            int n_in, int n_out, int k, int max_u, const int32_t * uniq_eids, const int32_t * exp_off,
                            const int32_t * sorted_pairs, const int32_t * d_n_uniq, const float * wts,
                            const int8_t * xq, const float * xd, float * y, bool wave_local, cudaStream_t st) {
    if constexpr (TYPE == T_IQ3_S) {
        constexpr int kNarrow = 32;
        launch_tiled_class<TYPE, TAB_WORDS, 4, 2>(down, W, table, expert_stride, n_in, n_out, k, max_u, uniq_eids,
            exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, y, wave_local, 1, kNarrow, st);
        launch_tiled_class<TYPE, TAB_WORDS, 4, 4>(down, W, table, expert_stride, n_in, n_out, k, max_u, uniq_eids,
            exp_off, sorted_pairs, d_n_uniq, wts, xq, xd, y, wave_local, kNarrow + 1, 1 << 30, st);
    } else {
        (void) down; (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) k; (void) max_u;
        (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq; (void) wts; (void) xq; (void) xd;
        (void) y; (void) wave_local; (void) st;
        throw nc::error("nc_iq_gpu: the tiled grouped kernels take IQ3_S only");
    }
}
#endif

}  // namespace

bool iq_gpu_is_iq_or_k(uint32_t type) {
    switch (type) {
        case T_IQ2_XXS:
        case T_IQ2_XS:
        case T_IQ2_S:
        case T_IQ3_XXS:
        case T_IQ3_S:
        case T_IQ4_XS:
        case T_Q2_K:
        case T_Q3_K:
        case T_Q4_K:
        case T_Q6_K:
            return true;
        default:
            return false;
    }
}

bool iq_gpu_expert_supported(uint32_t type) {
    return type == T_MXFP4 || iq_gpu_is_iq_or_k(type);
}

bool iq_gpu_wmma_supported(uint32_t type) {
#if defined(MAYA_USE_HIP)
    return iq_gpu_is_iq_or_k(type);
#else
    (void) type;
    return false;
#endif
}

void iq_gpu_launch_moe_up_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                               uint64_t expert_stride, int n_in, int n_out,
                               const int32_t * ids, int k, int T,
                               const void * xq, const float * xd, float * y, void * stream) {
    if (T <= 0 || k <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (nc_iq_vec_unpack_enabled() && nc_iq_vec_type(type)) {
        NC_IQ_DISPATCH_VEC(type, launch_up_dp4a_impl, W, table, expert_stride, n_in, n_out, ids, k, T,
                           reinterpret_cast<const int8_t *>(xq), xd, y, st);
    } else {
        NC_IQ_DISPATCH(type, launch_up_dp4a_impl, W, table, expert_stride, n_in, n_out, ids, k, T,
                       reinterpret_cast<const int8_t *>(xq), xd, y, st);
    }
}

void iq_gpu_launch_moe_down_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                 uint64_t expert_stride, int n_in, int n_out,
                                 const int32_t * ids, const float * wts, int k, int T,
                                 const void * xq, const float * xd, float * slot_out, void * stream) {
    if (T <= 0 || k <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (nc_iq_vec_unpack_enabled() && nc_iq_vec_type(type)) {
        NC_IQ_DISPATCH_VEC(type, launch_down_dp4a_impl, W, table, expert_stride, n_in, n_out, ids, wts, k, T,
                           reinterpret_cast<const int8_t *>(xq), xd, slot_out, st);
    } else {
        NC_IQ_DISPATCH(type, launch_down_dp4a_impl, W, table, expert_stride, n_in, n_out, ids, wts, k, T,
                       reinterpret_cast<const int8_t *>(xq), xd, slot_out, st);
    }
}

void iq_gpu_launch_moe_up_grouped_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                       uint64_t expert_stride, int n_in, int n_out, int k, int max_u,
                                       const int32_t * uniq_eids, const int32_t * exp_off,
                                       const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                       const void * xq, const float * xd, float * y,
                                       bool wave_local, void * stream, int T) {
    if (max_u <= 0 || k <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for grouped IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (nc_iq_vec_unpack_enabled() && nc_iq_vec_type(type)) {
        NC_IQ_DISPATCH_VEC(type, launch_up_grouped_dp4a_impl, W, table, expert_stride, n_in, n_out, k, max_u,
                           uniq_eids, exp_off, sorted_pairs, d_n_uniq,
                           reinterpret_cast<const int8_t *>(xq), xd, y, wave_local, st, T);
    } else {
        NC_IQ_DISPATCH(type, launch_up_grouped_dp4a_impl, W, table, expert_stride, n_in, n_out, k, max_u,
                       uniq_eids, exp_off, sorted_pairs, d_n_uniq,
                       reinterpret_cast<const int8_t *>(xq), xd, y, wave_local, st, T);
    }
}

void iq_gpu_launch_moe_down_grouped_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                         uint64_t expert_stride, int n_in, int n_out, int max_u,
                                         const int32_t * uniq_eids, const int32_t * exp_off,
                                         const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                         const float * wts, const void * xq, const float * xd,
                                         float * slot_out, bool wave_local, void * stream, int T) {
    if (max_u <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for grouped IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (nc_iq_vec_unpack_enabled() && nc_iq_vec_type(type)) {
        NC_IQ_DISPATCH_VEC(type, launch_down_grouped_dp4a_impl, W, table, expert_stride, n_in, n_out, max_u,
                           uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts,
                           reinterpret_cast<const int8_t *>(xq), xd, slot_out, wave_local, st, T);
    } else {
        NC_IQ_DISPATCH(type, launch_down_grouped_dp4a_impl, W, table, expert_stride, n_in, n_out, max_u,
                       uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts,
                       reinterpret_cast<const int8_t *>(xq), xd, slot_out, wave_local, st, T);
    }
}

bool iq_gpu_marlin_enabled() { return nc_iq_marlin_enabled(); }

bool iq_gpu_marlin_load_enabled() { return nc_iq_marlin_load_enabled(); }

bool iq_gpu_marlin_load_supported(uint32_t type, int n_in, int n_out) {
    if (type != T_Q3_K && type != T_Q4_K) { return false; }
    if (n_in < 256 || (n_in & 255) != 0 || n_in > 4096) { return false; }
    if (n_out <= 0 || (n_out & 127) != 0) { return false; }
#if defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
    return false;
#else
    return true;
#endif
}

uint64_t iq_gpu_marlin_rep_stride(uint32_t type, int n_in, int n_out) {
    if (!iq_gpu_marlin_load_supported(type, n_in, n_out)) { return 0; }
#if defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
    return 0;
#else
    constexpr int sbpad_q3 = MarlinTraits<T_Q3_K>::SBPAD;
    constexpr int sbpad_q4 = MarlinTraits<T_Q4_K>::SBPAD;
    const int sbpad = (type == T_Q3_K) ? sbpad_q3 : sbpad_q4;
    return (uint64_t) (n_in >> 8) * (uint64_t) (n_out >> 7) * (uint64_t) (128 * sbpad);
#endif
}

bool iq_gpu_marlin_repack_pool(uint32_t type, const uint8_t * src, uint8_t * dst, uint32_t n_slots,
                               uint64_t src_stride, int n_in, int n_out, void * stream) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (!src || !dst || n_slots == 0 || src_stride == 0) { return false; }
    if (!iq_gpu_marlin_load_supported(type, n_in, n_out)) { return false; }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (type == T_Q3_K) { return marlin_repack_pool_impl<T_Q3_K>(src, dst, n_slots, src_stride, n_in, n_out, st); }
    return marlin_repack_pool_impl<T_Q4_K>(src, dst, n_slots, src_stride, n_in, n_out, st);
#else
    (void) type; (void) src; (void) dst; (void) n_slots; (void) src_stride; (void) n_in; (void) n_out; (void) stream;
    return false;
#endif
}

bool iq_gpu_dense_marlin_enabled() { return nc_iq_dense_marlin_enabled(); }

bool iq_gpu_dense_marlin_wmma_enabled() { return nc_iq_dense_marlin_wmma_enabled(); }

bool iq_gpu_dense_marlin_supported(uint32_t type, int n_in, int n_out) {
    if (type != T_Q3_K && type != T_Q4_K) { return false; }
    if (n_in < 256 || (n_in & 255) != 0) { return false; }
    if (n_out <= 0 || (n_out & 127) != 0) { return false; }
#if defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
    return false;
#else
    return true;
#endif
}

uint64_t iq_gpu_dense_marlin_rep_stride(uint32_t type, int n_in, int n_out) {
    if (!iq_gpu_dense_marlin_supported(type, n_in, n_out)) { return 0; }
#if defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
    return 0;
#else
    constexpr int sbpad_q3 = MarlinTraits<T_Q3_K>::SBPAD;
    constexpr int sbpad_q4 = MarlinTraits<T_Q4_K>::SBPAD;
    const int sbpad = (type == T_Q3_K) ? sbpad_q3 : sbpad_q4;
    return (uint64_t) (n_in >> 8) * (uint64_t) (n_out >> 7) * (uint64_t) (128 * sbpad);
#endif
}

bool iq_gpu_dense_marlin_repack(uint32_t type, const uint8_t * src, uint8_t * dst, uint64_t src_stride,
                                int n_in, int n_out, void * stream) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (!src || !dst || src_stride == 0) { return false; }
    if (!iq_gpu_dense_marlin_supported(type, n_in, n_out)) { return false; }
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        (void) dense_marlin_partials_ensure(dev, (size_t) 4 * 1024 * 1024, true);
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (type == T_Q3_K) { return marlin_repack_pool_impl<T_Q3_K>(src, dst, 1, src_stride, n_in, n_out, st); }
    return marlin_repack_pool_impl<T_Q4_K>(src, dst, 1, src_stride, n_in, n_out, st);
#else
    (void) type; (void) src; (void) dst; (void) src_stride; (void) n_in; (void) n_out; (void) stream;
    return false;
#endif
}

bool iq_gpu_launch_moe_up_grouped_marlin_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                              uint64_t expert_stride, int n_in, int n_out, int k, int max_u,
                                              const int32_t * uniq_eids, const int32_t * exp_off,
                                              const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                              const void * xq, const float * xd, float * y,
                                              bool wave_local, void * stream) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (max_u <= 0 || k <= 0 || n_out <= 0 || n_in <= 0) { return false; }
    if ((n_in & 255) != 0) { return false; }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (type == T_Q3_K) {
        return launch_marlin_impl<T_Q3_K, true>(W, table, expert_stride, n_in, n_out, k, max_u, uniq_eids,
                                                exp_off, sorted_pairs, d_n_uniq, nullptr,
                                                reinterpret_cast<const int8_t *>(xq), xd, y, wave_local, st);
    }
    if (type == T_Q4_K) {
        return launch_marlin_impl<T_Q4_K, true>(W, table, expert_stride, n_in, n_out, k, max_u, uniq_eids,
                                                exp_off, sorted_pairs, d_n_uniq, nullptr,
                                                reinterpret_cast<const int8_t *>(xq), xd, y, wave_local, st);
    }
    return false;
#else
    (void) type; (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) k; (void) max_u;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) xq; (void) xd; (void) y; (void) wave_local; (void) stream;
    return false;
#endif
}

bool iq_gpu_launch_moe_down_grouped_marlin_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                                uint64_t expert_stride, int n_in, int n_out, int max_u,
                                                const int32_t * uniq_eids, const int32_t * exp_off,
                                                const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                                const float * wts, const void * xq, const float * xd,
                                                float * slot_out, bool wave_local, void * stream) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (max_u <= 0 || n_out <= 0 || n_in <= 0) { return false; }
    if ((n_in & 255) != 0) { return false; }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (type == T_Q3_K) {
        return launch_marlin_impl<T_Q3_K, false>(W, table, expert_stride, n_in, n_out, 0, max_u, uniq_eids,
                                                 exp_off, sorted_pairs, d_n_uniq, wts,
                                                 reinterpret_cast<const int8_t *>(xq), xd, slot_out, wave_local, st);
    }
    if (type == T_Q4_K) {
        return launch_marlin_impl<T_Q4_K, false>(W, table, expert_stride, n_in, n_out, 0, max_u, uniq_eids,
                                                 exp_off, sorted_pairs, d_n_uniq, wts,
                                                 reinterpret_cast<const int8_t *>(xq), xd, slot_out, wave_local, st);
    }
    return false;
#else
    (void) type; (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) max_u;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) wts; (void) xq; (void) xd; (void) slot_out; (void) wave_local; (void) stream;
    return false;
#endif
}

bool iq_gpu_launch_moe_up_grouped_marlin_load_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                                  uint64_t rep_stride, int n_in, int n_out, int k, int max_u,
                                                  const int32_t * uniq_eids, const int32_t * exp_off,
                                                  const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                                  const void * xq, const float * xd, float * y,
                                                  bool wave_local, void * stream, int cap_exp) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (max_u <= 0 || k <= 0 || n_out <= 0 || n_in <= 0) { return false; }
    if ((n_in & 255) != 0) { return false; }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (type == T_Q3_K) {
        return launch_marlin_load_impl<T_Q3_K, true>(W, table, rep_stride, n_in, n_out, k, max_u, uniq_eids,
                                                     exp_off, sorted_pairs, d_n_uniq, nullptr,
                                                     reinterpret_cast<const int8_t *>(xq), xd, y, wave_local, st, cap_exp);
    }
    if (type == T_Q4_K) {
        return launch_marlin_load_impl<T_Q4_K, true>(W, table, rep_stride, n_in, n_out, k, max_u, uniq_eids,
                                                     exp_off, sorted_pairs, d_n_uniq, nullptr,
                                                     reinterpret_cast<const int8_t *>(xq), xd, y, wave_local, st, cap_exp);
    }
    return false;
#else
    (void) type; (void) W; (void) table; (void) rep_stride; (void) n_in; (void) n_out; (void) k; (void) max_u;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) xq; (void) xd; (void) y; (void) wave_local; (void) stream; (void) cap_exp;
    return false;
#endif
}

bool iq_gpu_launch_moe_down_grouped_marlin_load_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                                    uint64_t rep_stride, int n_in, int n_out, int max_u,
                                                    const int32_t * uniq_eids, const int32_t * exp_off,
                                                    const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                                    const float * wts, const void * xq, const float * xd,
                                                    float * slot_out, bool wave_local, void * stream, int cap_exp) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (max_u <= 0 || n_out <= 0 || n_in <= 0) { return false; }
    if ((n_in & 255) != 0) { return false; }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (type == T_Q3_K) {
        return launch_marlin_load_impl<T_Q3_K, false>(W, table, rep_stride, n_in, n_out, 0, max_u, uniq_eids,
                                                      exp_off, sorted_pairs, d_n_uniq, wts,
                                                      reinterpret_cast<const int8_t *>(xq), xd, slot_out, wave_local, st, cap_exp);
    }
    if (type == T_Q4_K) {
        return launch_marlin_load_impl<T_Q4_K, false>(W, table, rep_stride, n_in, n_out, 0, max_u, uniq_eids,
                                                      exp_off, sorted_pairs, d_n_uniq, wts,
                                                      reinterpret_cast<const int8_t *>(xq), xd, slot_out, wave_local, st, cap_exp);
    }
    return false;
#else
    (void) type; (void) W; (void) table; (void) rep_stride; (void) n_in; (void) n_out; (void) max_u;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) wts; (void) xq; (void) xd; (void) slot_out; (void) wave_local; (void) stream; (void) cap_exp;
    return false;
#endif
}

void iq_gpu_launch_moe_up_grouped_wmma(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                       uint64_t expert_stride, int n_in, int n_out, int k, int max_u,
                                       const int32_t * uniq_eids, const int32_t * exp_off,
                                       const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                       const float * latent_d, const short * latent_bf16,
                                       short * y_bf16, void * stream) {
#if defined(MAYA_USE_HIP)
    if (max_u <= 0 || k <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for WMMA IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    NC_IQ_DISPATCH(type, launch_up_grouped_wmma_impl, W, table, expert_stride, n_in, n_out, k, max_u,
                   uniq_eids, exp_off, sorted_pairs, d_n_uniq, latent_d, latent_bf16, y_bf16, st);
#else
    (void) type; (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) k; (void) max_u;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) latent_d; (void) latent_bf16; (void) y_bf16; (void) stream;
    throw nc::error("nc_iq_gpu: HIP WMMA grouped IQ kernel called on non-HIP backend");
#endif
}

void iq_gpu_launch_moe_down_grouped_wmma(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                         uint64_t expert_stride, int n_in, int n_out, int max_u,
                                         const int32_t * uniq_eids, const int32_t * exp_off,
                                         const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                         const float * wts, const short * x_bf16,
                                         float * slot_out, void * stream) {
#if defined(MAYA_USE_HIP)
    if (max_u <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for WMMA IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    NC_IQ_DISPATCH(type, launch_down_grouped_wmma_impl, W, table, expert_stride, n_in, n_out, max_u,
                   uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts, x_bf16, slot_out, st);
#else
    (void) type; (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) max_u;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) wts; (void) x_bf16; (void) slot_out; (void) stream;
    throw nc::error("nc_iq_gpu: HIP WMMA grouped IQ kernel called on non-HIP backend");
#endif
}

void iq_gpu_launch_moe_up_grouped_cuda_wmma(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                            uint64_t expert_stride, int n_in, int n_out, int k, int max_u,
                                            const int32_t * uniq_eids, const int32_t * exp_off,
                                            const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                            const void * x16, const float * x16_scale,
                                            void * y_h, void * stream) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (max_u <= 0 || k <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for CUDA WMMA IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (nc_iq_vec_unpack_enabled() && nc_iq_vec_type(type)) {
        NC_IQ_DISPATCH_VEC(type, launch_up_grouped_cuda_wmma_impl, W, table, expert_stride, n_in, n_out, k, max_u,
                           uniq_eids, exp_off, sorted_pairs, d_n_uniq,
                           reinterpret_cast<const __half *>(x16), x16_scale,
                           reinterpret_cast<__half *>(y_h), st);
    } else {
        NC_IQ_DISPATCH(type, launch_up_grouped_cuda_wmma_impl, W, table, expert_stride, n_in, n_out, k, max_u,
                       uniq_eids, exp_off, sorted_pairs, d_n_uniq,
                       reinterpret_cast<const __half *>(x16), x16_scale,
                       reinterpret_cast<__half *>(y_h), st);
    }
#else
    (void) type; (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) k; (void) max_u;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) x16; (void) x16_scale; (void) y_h; (void) stream;
    throw nc::error("nc_iq_gpu: CUDA WMMA grouped IQ kernel called on non-CUDA backend");
#endif
}

void iq_gpu_launch_moe_down_grouped_cuda_wmma(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                              uint64_t expert_stride, int n_in, int n_out, int max_u,
                                              const int32_t * uniq_eids, const int32_t * exp_off,
                                              const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                              const float * wts, const void * x_h,
                                              float * slot_out, void * stream) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (max_u <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for CUDA WMMA IQ/K experts"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (nc_iq_vec_unpack_enabled() && nc_iq_vec_type(type)) {
        NC_IQ_DISPATCH_VEC(type, launch_down_grouped_cuda_wmma_impl, W, table, expert_stride, n_in, n_out, max_u,
                           uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts,
                           reinterpret_cast<const __half *>(x_h), slot_out, st);
    } else {
        NC_IQ_DISPATCH(type, launch_down_grouped_cuda_wmma_impl, W, table, expert_stride, n_in, n_out, max_u,
                       uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts,
                       reinterpret_cast<const __half *>(x_h), slot_out, st);
    }
#else
    (void) type; (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) max_u;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) wts; (void) x_h; (void) slot_out; (void) stream;
    throw nc::error("nc_iq_gpu: CUDA WMMA grouped IQ kernel called on non-CUDA backend");
#endif
}

// Load-time MARLIN WMMA (prefill T >= 32 over repacked Q3_K/Q4_K experts): same FP16 WMMA grouped
// kernels with MARLIN_LAYOUT=true; rep_stride is validated against the canonical pitch so a legacy
// buffer can never be misread through this entry. cap_exp is accepted for symmetry with the dp4a
// marlin-load launchers (the WMMA kernels trust uniq_eids < cap_exp, guaranteed by the caller's
// moe_group_kernel bound, and skip null table entries exactly like the legacy WMMA kernels).
static bool marlin_wmma_validate(uint32_t type, uint64_t rep_stride, int n_in, int n_out) {
    if (type != T_Q3_K && type != T_Q4_K) { return false; }
    if (n_in <= 0 || (n_in & 255) != 0 || n_out <= 0 || (n_out & 127) != 0) { return false; }
    return rep_stride != 0 && rep_stride == iq_gpu_marlin_rep_stride(type, n_in, n_out);
}

bool iq_gpu_launch_moe_up_grouped_cuda_wmma_marlin_load(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                                       uint64_t rep_stride, int n_in, int n_out, int k, int max_u,
                                                       const int32_t * uniq_eids, const int32_t * exp_off,
                                                       const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                                       const void * x16, const float * x16_scale,
                                                       void * y_h, void * stream, int cap_exp) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    (void) cap_exp;
    if (max_u <= 0 || k <= 0 || n_out <= 0 || n_in <= 0) { return false; }
    if (!marlin_wmma_validate(type, rep_stride, n_in, n_out)) { return false; }
    if (!table && !W) { return false; }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const bool vec = nc_iq_vec_unpack_enabled();
    if (type == T_Q3_K) {
        if (vec) {
            launch_up_grouped_cuda_wmma_impl<T_Q3_K, IqTraits<T_Q3_K>::TAB, true, true>(
                W, table, rep_stride, n_in, n_out, k, max_u, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
                reinterpret_cast<const __half *>(x16), x16_scale, reinterpret_cast<__half *>(y_h), st);
        } else {
            launch_up_grouped_cuda_wmma_impl<T_Q3_K, IqTraits<T_Q3_K>::TAB, false, true>(
                W, table, rep_stride, n_in, n_out, k, max_u, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
                reinterpret_cast<const __half *>(x16), x16_scale, reinterpret_cast<__half *>(y_h), st);
        }
    } else {
        if (vec) {
            launch_up_grouped_cuda_wmma_impl<T_Q4_K, IqTraits<T_Q4_K>::TAB, true, true>(
                W, table, rep_stride, n_in, n_out, k, max_u, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
                reinterpret_cast<const __half *>(x16), x16_scale, reinterpret_cast<__half *>(y_h), st);
        } else {
            launch_up_grouped_cuda_wmma_impl<T_Q4_K, IqTraits<T_Q4_K>::TAB, false, true>(
                W, table, rep_stride, n_in, n_out, k, max_u, uniq_eids, exp_off, sorted_pairs, d_n_uniq,
                reinterpret_cast<const __half *>(x16), x16_scale, reinterpret_cast<__half *>(y_h), st);
        }
    }
    marlin_diag_note(MARLIN_DIAG_WMMA_LOAD_HIT);
    return true;
#else
    (void) type; (void) W; (void) table; (void) rep_stride; (void) n_in; (void) n_out; (void) k; (void) max_u;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) x16; (void) x16_scale; (void) y_h; (void) stream; (void) cap_exp;
    return false;
#endif
}

bool iq_gpu_launch_moe_down_grouped_cuda_wmma_marlin_load(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                                         uint64_t rep_stride, int n_in, int n_out, int max_u,
                                                         const int32_t * uniq_eids, const int32_t * exp_off,
                                                         const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                                         const float * wts, const void * x_h,
                                                         float * slot_out, void * stream, int cap_exp) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    (void) cap_exp;
    if (max_u <= 0 || n_out <= 0 || n_in <= 0) { return false; }
    if (!marlin_wmma_validate(type, rep_stride, n_in, n_out)) { return false; }
    if (!table && !W) { return false; }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const bool vec = nc_iq_vec_unpack_enabled();
    if (type == T_Q3_K) {
        if (vec) {
            launch_down_grouped_cuda_wmma_impl<T_Q3_K, IqTraits<T_Q3_K>::TAB, true, true>(
                W, table, rep_stride, n_in, n_out, max_u, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts,
                reinterpret_cast<const __half *>(x_h), slot_out, st);
        } else {
            launch_down_grouped_cuda_wmma_impl<T_Q3_K, IqTraits<T_Q3_K>::TAB, false, true>(
                W, table, rep_stride, n_in, n_out, max_u, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts,
                reinterpret_cast<const __half *>(x_h), slot_out, st);
        }
    } else {
        if (vec) {
            launch_down_grouped_cuda_wmma_impl<T_Q4_K, IqTraits<T_Q4_K>::TAB, true, true>(
                W, table, rep_stride, n_in, n_out, max_u, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts,
                reinterpret_cast<const __half *>(x_h), slot_out, st);
        } else {
            launch_down_grouped_cuda_wmma_impl<T_Q4_K, IqTraits<T_Q4_K>::TAB, false, true>(
                W, table, rep_stride, n_in, n_out, max_u, uniq_eids, exp_off, sorted_pairs, d_n_uniq, wts,
                reinterpret_cast<const __half *>(x_h), slot_out, st);
        }
    }
    marlin_diag_note(MARLIN_DIAG_WMMA_LOAD_HIT);
    return true;
#else
    (void) type; (void) W; (void) table; (void) rep_stride; (void) n_in; (void) n_out; (void) max_u;
    (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq;
    (void) wts; (void) x_h; (void) slot_out; (void) stream; (void) cap_exp;
    return false;
#endif
}

void iq_gpu_dequant_to_f16(uint32_t type, const uint8_t * W, void * dst_f16,
                           int row0, int n_rows, int n_in, float w_scale, void * stream) {
    if (n_rows <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for FP16 dequant"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    __half * dst = reinterpret_cast<__half *>(dst_f16);
    if (nc_iq_vec_unpack_enabled() && nc_iq_vec_type(type)) {
        NC_IQ_DISPATCH_VEC(type, launch_dequant_f16_impl, W, dst, row0, n_rows, n_in, w_scale, st);
    } else {
        NC_IQ_DISPATCH(type, launch_dequant_f16_impl, W, dst, row0, n_rows, n_in, w_scale, st);
    }
}

void iq_gpu_launch_dense_dp4a(uint32_t type, const uint8_t * W, const void * xq, const float * xd,
                              float * y, int y_stride, int n_out, int n_in, int T,
                              bool relu2, void * stream) {
    if (T <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for dense IQ/K GEMM"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (nc_iq_vec_unpack_enabled() && nc_iq_vec_type(type)) {
        NC_IQ_DISPATCH_VEC(type, launch_dense_dp4a_impl, W, reinterpret_cast<const int8_t *>(xq), xd, y, y_stride, n_out, n_in, T, relu2, st);
    } else {
        NC_IQ_DISPATCH(type, launch_dense_dp4a_impl, W, reinterpret_cast<const int8_t *>(xq), xd, y, y_stride, n_out, n_in, T, relu2, st);
    }
}

bool iq_gpu_launch_dense_marlin_dp4a(uint32_t type, const uint8_t * Wrep, const void * xq, const float * xd,
                                     float * y, int y_stride, int n_out, int n_in, int T,
                                     bool relu2, void * stream) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (!Wrep || !xq || !xd || !y) { return false; }
    if (T <= 0 || T > 16 || n_out <= 0 || n_in <= 0 || y_stride < n_out) { return false; }
    if (!iq_gpu_dense_marlin_supported(type, n_in, n_out)) { return false; }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (type == T_Q3_K) {
        return launch_dense_marlin_impl<T_Q3_K>(Wrep, reinterpret_cast<const int8_t *>(xq), xd, y, y_stride,
                                                n_out, n_in, T, relu2, st);
    }
    if (type == T_Q4_K) {
        return launch_dense_marlin_impl<T_Q4_K>(Wrep, reinterpret_cast<const int8_t *>(xq), xd, y, y_stride,
                                                n_out, n_in, T, relu2, st);
    }
    return false;
#else
    (void) type; (void) Wrep; (void) xq; (void) xd; (void) y; (void) y_stride; (void) n_out; (void) n_in;
    (void) T; (void) relu2; (void) stream;
    return false;
#endif
}

// Fused MARLIN-layout dense FP16 WMMA GEMM (5 <= T <= 16, CUDA sm_70+): same repacked buffers and
// Q8_0 activation inputs as iq_gpu_launch_dense_marlin_dp4a, but dequantizes weights and
// activations to FP16 in SMEM and feeds wmma::mma_sync<16,16,16,__half> directly (no global
// FP16 writeback, no cuBLAS). Rows T <= t < 16 are zero-filled padding (never stored), so
// T=12 runs the identical tile/streaming work as T=16. Returns false with zero side effects
// on unsupported type/shape/T or a pre-Volta device — callers fall back to the dp4a kernel.
bool iq_gpu_launch_dense_marlin_wmma(uint32_t type, const uint8_t * Wrep, const void * xq, const float * xd,
                                     float * y, int y_stride, int n_out, int n_in, int T,
                                     bool relu2, void * stream) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (!Wrep || !xq || !xd || !y) { return false; }
    if (T < 5 || T > 16 || n_out <= 0 || n_in <= 0 || y_stride < n_out) { return false; }
    if (!iq_gpu_dense_marlin_supported(type, n_in, n_out)) { return false; }
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (major < 7) { return false; }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (type == T_Q3_K) {
        return launch_dense_marlin_wmma_impl<T_Q3_K>(Wrep, reinterpret_cast<const int8_t *>(xq), xd, y, y_stride,
                                                     n_out, n_in, T, relu2, st);
    }
    if (type == T_Q4_K) {
        return launch_dense_marlin_wmma_impl<T_Q4_K>(Wrep, reinterpret_cast<const int8_t *>(xq), xd, y, y_stride,
                                                     n_out, n_in, T, relu2, st);
    }
    return false;
#else
    (void) type; (void) Wrep; (void) xq; (void) xd; (void) y; (void) y_stride; (void) n_out; (void) n_in;
    (void) T; (void) relu2; (void) stream;
    return false;
#endif
}

bool iq_gpu_launch_dense_marlin_wmma_multi(uint32_t type, int n_mats, const uint8_t * const * Wreps,
                                           float * const * ys, const int * n_outs, const int * y_strides,
                                           const void * xq, const float * xd, int n_in, int T, void * stream) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (!iq_gpu_dense_marlin_wmma_enabled()) { return false; }
    if (n_mats < 2 || n_mats > 4 || !Wreps || !ys || !n_outs || !y_strides || !xq || !xd) { return false; }
    if (T < 5 || T > 16 || n_in < 256 || (n_in & 255) != 0) { return false; }
    if (type != T_Q3_K && type != T_Q4_K) { return false; }
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || major < 7) {
        (void) cudaGetLastError();
        return false;
    }
    MarlinMulti4 p{};
    p.n_mats = n_mats;
    p.rt_off[0] = 0;
    p.row_off[0] = 0;
    for (int i = 0; i < n_mats; ++i) {
        if (!Wreps[i] || !ys[i] || n_outs[i] <= 0 || (n_outs[i] & 127) != 0 || y_strides[i] < n_outs[i]) {
            return false;
        }
        p.Wrep[i] = Wreps[i];
        p.y[i] = ys[i];
        p.n_out[i] = n_outs[i];
        p.y_stride[i] = y_strides[i];
        p.rt_off[i + 1] = p.rt_off[i] + (n_outs[i] >> 7);
        p.row_off[i + 1] = p.row_off[i] + n_outs[i];
    }
    const int tot_rt = p.rt_off[n_mats];
    const int tot_out = p.row_off[n_mats];
    const int nb = n_in >> 8;
    int kchunks = dense_marlin_eff_kchunks(nb, (160 + tot_rt - 1) / tot_rt);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = cudaStreamIsCapturing(st, &cap_status) == cudaSuccess &&
                           cap_status != cudaStreamCaptureStatusNone;
    float * partials = dense_marlin_partials_ensure(dev, (size_t) kchunks * (size_t) T * (size_t) tot_out, !capturing);
    if (!partials) { return false; }
    const unsigned blocks = (unsigned) (tot_rt * kchunks);
    if (type == T_Q3_K) {
        dense_iq_marlin_wmma_t16_multi4_kernel<T_Q3_K><<<blocks, 256, 0, st>>>(
            p, reinterpret_cast<const int8_t *>(xq), xd, partials, n_in, T, kchunks);
    } else {
        dense_iq_marlin_wmma_t16_multi4_kernel<T_Q4_K><<<blocks, 256, 0, st>>>(
            p, reinterpret_cast<const int8_t *>(xq), xd, partials, n_in, T, kchunks);
    }
    if (cudaGetLastError() != cudaSuccess) { return false; }
    const unsigned rblocks = (unsigned) iq_grid_for(T * tot_out, 256);
    dense_iq_marlin_reduce_multi4_kernel<<<rblocks, 256, 0, st>>>(p, partials, T, kchunks);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) type; (void) n_mats; (void) Wreps; (void) ys; (void) n_outs; (void) y_strides;
    (void) xq; (void) xd; (void) n_in; (void) T; (void) stream;
    return false;
#endif
}

bool iq_gpu_dequant_to_f16_marlin(uint32_t type, const uint8_t * Wrep, void * dst_f16,
                                  int row0, int n_rows, int n_in, int n_out, float w_scale, void * stream) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (!Wrep || !dst_f16) { return false; }
    if (n_rows <= 0 || row0 < 0 || row0 + n_rows > n_out) { return false; }
    if (!iq_gpu_dense_marlin_supported(type, n_in, n_out)) { return false; }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    __half * dst = reinterpret_cast<__half *>(dst_f16);
    const int tot_b = n_rows * (n_in >> 8);
    const unsigned blocks = (unsigned) iq_grid_for(tot_b, 8);
    const bool vec = nc_iq_vec_unpack_enabled();
    if (type == T_Q3_K) {
        if (vec) {
            dequant_iq_to_f16_marlin_kernel<T_Q3_K, true><<<blocks, 256, 0, st>>>(Wrep, dst, row0, n_rows, n_in, n_out, w_scale);
        } else {
            dequant_iq_to_f16_marlin_kernel<T_Q3_K, false><<<blocks, 256, 0, st>>>(Wrep, dst, row0, n_rows, n_in, n_out, w_scale);
        }
    } else {
        if (vec) {
            dequant_iq_to_f16_marlin_kernel<T_Q4_K, true><<<blocks, 256, 0, st>>>(Wrep, dst, row0, n_rows, n_in, n_out, w_scale);
        } else {
            dequant_iq_to_f16_marlin_kernel<T_Q4_K, false><<<blocks, 256, 0, st>>>(Wrep, dst, row0, n_rows, n_in, n_out, w_scale);
        }
    }
    if (cudaGetLastError() != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return true;
#else
    (void) type; (void) Wrep; (void) dst_f16; (void) row0; (void) n_rows; (void) n_in; (void) n_out;
    (void) w_scale; (void) stream;
    return false;
#endif
}

void iq_gpu_launch_embed_q6_k(const uint8_t * row_d, float * dst, int E, int S, void * stream) {
    if (E <= 0 || S <= 0) { return; }
    if ((E & 255) != 0) { throw nc::error("nc_iq_gpu: E must be a multiple of 256 for Q6_K embedding"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int n_threads = (E >> 8) * 32;
    embed_q6_k_kernel<<<iq_grid_for(n_threads, 256), 256, 0, st>>>(row_d, dst, E, S);
    NC_IQ_CK(cudaGetLastError());
}

void iq_gpu_launch_embed_tokens_q6_k(const uint8_t * table_d, uint64_t rb, const int32_t * d_tokens,
                                     float * dst, int E, int S, int T, void * stream) {
    if (E <= 0 || S <= 0 || T <= 0) { return; }
    if ((E & 255) != 0) { throw nc::error("nc_iq_gpu: E must be a multiple of 256 for Q6_K embedding"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int n_threads = (E >> 8) * 32;
    embed_tokens_q6_k_kernel<<<dim3((unsigned) iq_grid_for(n_threads, 256), (unsigned) T, 1u), 256, 0, st>>>(
        table_d, rb, d_tokens, dst, E, S);
    NC_IQ_CK(cudaGetLastError());
}

void iq_gpu_quant_x_q8(const float * x, int x_stride, int8_t * xq, float * xd,
                       int n_in, int rows, void * stream) {
    if (rows <= 0 || n_in <= 0) { return; }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    iq_test_quant_x_q8_kernel<<<dim3((unsigned) iq_grid_for(n_in >> 5, 8), (unsigned) rows, 1u), 256, 0, st>>>(
        x, x_stride, xq, xd, n_in);
    NC_IQ_CK(cudaGetLastError());
}

void iq_gpu_group_pairs(const int32_t * ids, int n_pairs, int n_exp,
                        int32_t * uniq_eids, int32_t * exp_off, int32_t * sorted_pairs,
                        int32_t * d_n_uniq, void * stream) {
    if (n_pairs <= 0 || n_exp <= 0) { return; }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    iq_test_group_pairs_kernel<<<1, 256, 0, st>>>(ids, n_pairs, n_exp, uniq_eids, exp_off, sorted_pairs, d_n_uniq);
    NC_IQ_CK(cudaGetLastError());
}

bool iq_gpu_device_has_hip_wmma(int runtime_dev) {
#if defined(MAYA_USE_HIP)
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, runtime_dev) != cudaSuccess) { return false; }
    const std::string arch(prop.gcnArchName);
    return (arch.find("gfx11") != std::string::npos || arch.find("gfx12") != std::string::npos);
#else
    (void) runtime_dev;
    return false;
#endif
}

bool iq_gpu_device_has_cuda_wmma(int runtime_dev) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, runtime_dev) != cudaSuccess) { return false; }
    return prop.major >= 7;
#else
    (void) runtime_dev;
    return false;
#endif
}

int iq_gpu_device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { return 0; }
    return n;
}

void iq_gpu_set_device(int dev) { NC_IQ_CK(cudaSetDevice(dev)); }

void * iq_gpu_alloc(size_t bytes) {
    void * p = nullptr;
    NC_IQ_CK(cudaMalloc(&p, bytes ? bytes : 16u));
    return p;
}

void iq_gpu_free(void * ptr) {
    if (ptr) { (void) cudaFree(ptr); }
}

void iq_gpu_h2d(void * dst, const void * src, size_t bytes) {
    if (bytes) { NC_IQ_CK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice)); }
}

void iq_gpu_d2h(void * dst, const void * src, size_t bytes) {
    if (bytes) { NC_IQ_CK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost)); }
}

void iq_gpu_sync() { NC_IQ_CK(cudaDeviceSynchronize()); }


bool iq_gpu_tiled_supported(uint32_t type) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    return type == T_IQ3_S;
#else
    (void) type;
    return false;
#endif
}

void iq_gpu_launch_moe_grouped_tiled_dp4a(uint32_t type, bool down, const uint8_t * W, const uint8_t * const * table,
                                          uint64_t expert_stride, int n_in, int n_out, int k, int max_u,
                                          const int32_t * uniq_eids, const int32_t * exp_off,
                                          const int32_t * sorted_pairs, const int32_t * d_n_uniq, const float * wts,
                                          const void * xq, const float * xd, float * y, bool wave_local,
                                          void * stream) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    if (max_u <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if ((n_in & 255) != 0) { throw nc::error("nc_iq_gpu: n_in must be a multiple of 256 for the tiled kernels"); }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    NC_IQ_DISPATCH(type, launch_tiled_dp4a_impl, down, W, table, expert_stride, n_in, n_out, k, max_u, uniq_eids,
                   exp_off, sorted_pairs, d_n_uniq, wts, reinterpret_cast<const int8_t *>(xq), xd, y, wave_local, st);
#else
    (void) type; (void) down; (void) W; (void) table; (void) expert_stride; (void) n_in; (void) n_out; (void) k;
    (void) max_u; (void) uniq_eids; (void) exp_off; (void) sorted_pairs; (void) d_n_uniq; (void) wts;
    (void) xq; (void) xd; (void) y; (void) wave_local; (void) stream;
    throw nc::error("nc_iq_gpu: the tiled grouped kernels are CUDA only");
#endif
}

}  // namespace nc
