// Project Maya - qwen4moe
//
// q4g_gemm.cu - the CUDA / HIP / emulation entry points and launchers of the GEMM kernels (gpu/q4k_gemm.h,
// docs/qwen4moe/GPU_DESIGN.md 4.3). The SYCL twin is sycl/q4s_gemm.cpp.
//
//   void q4g_gemm(q4g_stream_t s, const q4a_mm & a);      canonical: every type of Q4_WTYPES, T >= 1, bit for bit the
//                                                         GEMV's column (tile 16 rows x 16 columns)
//   void q4g_gemm_f16(q4g_stream_t s, const q4a_mm & a);  the F16 fast path (repeatable off): F(2e-3) against it
//   void q4g_gemm_mma(q4g_stream_t s, const q4a_mm & a);  the matrix-unit path where the compiled target has one
//                                                         (gpu/q4k_mma_nv.h, gpu/q4k_mma_amd.h), else q4k_gemm_f16;
//                                                         same tile (64 rows x 64 columns), same bar
//   bool q4g_gemm_supported(uint32_t type);               a canonical GEMM for the type
//   bool q4g_gemm_mma_supported();                        the current device runs a matrix-unit body (sm_70+ code,
//                                                         gfx90a/942/950, gfx11, gfx1200/1201)
//   void q4g_gemm_check();                                at context creation (rule R4): every instance the launchers
//                                                         use runs NT threads on this device
//
// The launchers queue the kernel on the stream and check the launch (Q4G_CHECK on the last error); a bad launch
// (q4a_check_gemm) throws q4::error before anything is queued. NT = 256 for every path.

#include "q4k_gemm.h"

#include "q4k_mma_amd.h"
#include "q4k_mma_amd_w.h"
#include "q4k_mma_nv.h"

#include <cstdlib>
#include <cstring>
#include <string>

template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemm_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemm<NT, TYPE>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemm_f16_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemm_f16<NT, TYPE>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemm_mma_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
#if defined(Q4_GPU_HIP)
    q4k_gemm_mma_amd<NT, TYPE>(q4_item(), lds, a);
#else
    q4k_gemm_mma_nv<NT, TYPE>(q4_item(), lds, a);
#endif
}

template <int NT, bool IS_F16> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemm_thin_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemm_thin<NT, IS_F16>(q4_item(), lds, a);
}

#if defined(Q4_GPU_HIP)
// the wide matrix-unit body of a HIP build (gpu/q4k_mma_amd_w.h): 64 rows by 256 columns a work-group
template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemm_mma_w_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemm_mma_amd_w<NT, TYPE>(q4_item(), lds, a);
}
#endif

// the activation columns' scales (gpu/q4k_gemm.h's q4k_csx_body): grid ceil(T / (NT / 16)), NT threads
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_csx_entry(const q4a_mm a) {
    q4k_csx_body<NT>(q4_item(), a);
}

namespace {

// the tiles of the paths: the canonical one of q4k_gemm.h, and the design's 64 x 64 for the F16 and matrix-unit bodies
constexpr int q4g_gemm_rows = 16;
constexpr int q4g_gemm_big  = 64;

// group-local bytes of a launch: the canonical round's x tile (16 columns of q4k_gemm_xcol(Lr) floats), and the F16
// body's two staged tiles plus its two scale arrays and their partial maxima
size_t q4g_gemm_lds(int n_in) {
    return (size_t) 16 * (size_t) q4k_gemm_xcol(q4_seg_len(n_in)) * sizeof(float);
}

constexpr size_t q4g_gemm_f16_lds =
    (size_t) 2 * 64 * (Q4_GEMM_F16_R + 2) * sizeof(uint16_t) + (size_t) (2 * 64 + Q4_GEMM_NT) * sizeof(float);

// the matrix-unit bodies: the larger of q4k_gemm_mma_nv's 34.5 KiB (plus the 32-byte alignment of its carves) and the
// F16 body it falls back to on a target without matrix units
constexpr size_t q4g_gemm_mma_lds =
    (size_t) 2 * 64 * Q4_MMA_NV_STRIDE * sizeof(uint16_t) + (size_t) 2 * 64 * sizeof(float) +
    (size_t) 8 * Q4_MMA_NV_TILES * 256 * sizeof(float) + 64;

template <uint32_t TYPE> void q4g_gemm_t(q4g_stream_t s, const q4a_mm & a) {
    auto * k = &q4k_gemm_entry<Q4_GEMM_NT, TYPE>;
    // a grouped launch (4.7) has one work-group per 16-column block of every tile (<= 64 columns: four blocks)
    const unsigned gy = a.tiles != nullptr ? (unsigned) (4 * a.n_tiles)
                                           : (unsigned) ((a.T + q4g_gemm_rows - 1) / q4g_gemm_rows);
    Q4_LAUNCH(k, dim3((unsigned) ((a.w.n_out + q4g_gemm_rows - 1) / q4g_gemm_rows), gy),
              dim3((unsigned) Q4_GEMM_NT), q4g_gemm_lds(a.w.n_in), s, a);
}

template <uint32_t TYPE> void q4g_gemm_f16_t(q4g_stream_t s, const q4a_mm & a) {
    auto * k = &q4k_gemm_f16_entry<Q4_GEMM_NT, TYPE>;
    Q4_LAUNCH(k, dim3((unsigned) ((a.w.n_out + q4g_gemm_big - 1) / q4g_gemm_big),
                      (unsigned) ((a.T + q4g_gemm_big - 1) / q4g_gemm_big)),
              dim3((unsigned) Q4_GEMM_NT), q4g_gemm_f16_lds, s, a);
}

template <uint32_t TYPE> void q4g_gemm_mma_t(q4g_stream_t s, const q4a_mm & a) {
#if defined(Q4_GPU_HIP)
    // the wide body of a HIP build, on a device whose compilation carries the matrix units (4.3): a grouped launch
    // is the dispatch's, not this body's. MAYA_Q4_GPU_GEMMW=0 keeps the 64 x 64 body (the A/B of the two).
    static const bool wide = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_GEMMW");
        return e == nullptr || (std::strcmp(e, "0") != 0 && std::strcmp(e, "old") != 0);
    }();
    // the wide tile needs enough work-groups to fill the card: 384 of them at the attn_qkv projection of a 512-input
    // chunk, 8 at the narrow 8192 x 256 one, where the 64 x 64 body is the faster of the two (measured on gfx1151:
    // 3.73 vs 4.60 ms for 2048 x 12288, 0.62 vs 1.70 ms for 8192 x 256)
    const bool big = (int64_t) a.w.n_out * (int64_t) a.T >= 4000000 && a.T >= 256;
    if (wide && big && a.tiles == nullptr && q4g_gemm_mma_supported()) {
        auto * k = &q4k_gemm_mma_w_entry<Q4_GEMM_NT, TYPE>;
        Q4_LAUNCH(k, dim3((unsigned) ((a.w.n_out + Q4W_M - 1) / Q4W_M), (unsigned) ((a.T + Q4W_N - 1) / Q4W_N)),
                  dim3((unsigned) Q4_GEMM_NT), q4g_gemm_mma_w_lds(), s, a);
        return;
    }
#endif
    auto * k = &q4k_gemm_mma_entry<Q4_GEMM_NT, TYPE>;
    Q4_LAUNCH(k, dim3((unsigned) ((a.w.n_out + q4g_gemm_big - 1) / q4g_gemm_big),
                      (unsigned) ((a.T + q4g_gemm_big - 1) / q4g_gemm_big)),
              dim3((unsigned) Q4_GEMM_NT), q4g_gemm_mma_lds, s, a);
}

}  // namespace

bool q4g_gemm_supported(uint32_t type) {
    int qk = 0, bytes = 0;
    return q4d_block_of(type, qk, bytes);
}

bool q4g_gemm_mma_supported() {
    // q4k_mma_nv.h compiles its WMMA body for __CUDA_ARCH__ >= 700 and q4k_mma_amd.h its MFMA / WMMA bodies for the
    // architectures of q4k_mma_amd_arch; every other target runs the F16 twin of q4k_gemm.h through the same entry. The
    // flag is the current device's.
#if defined(Q4_GPU_CUDA)
    // the code a launch runs on this device: a build without sm_70+ code JIT-compiles compute_6x PTX here, whose
    // __CUDA_ARCH__ < 700 selects the F16 twin, so the entry's own virtual architecture decides (ptxVersion = 70 for
    // compute_70)
    Q4G(FuncAttributes) f{};
    if (Q4G(FuncGetAttributes)(&f, (const void *) &q4k_gemm_mma_entry<Q4_GEMM_NT, q4::T_F32>) != Q4G(Success)) {
        return false;
    }
    return f.ptxVersion >= 70;
#elif defined(Q4_GPU_HIP)
    // HIP code objects are per architecture (no JIT): the device's architecture names the body
    int dev = 0;
    q4g_device_prop_t p{};
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || Q4G(GetDeviceProperties)(&p, dev) != Q4G(Success)) {
        return false;
    }
    return q4k_mma_amd_arch(p.gcnArchName);  // "gfx90a:sramecc+:xnack-"
#else
    return false;  // the emulation has no matrix units: q4g_gemm_mma is the F16 twin there
#endif
}

void q4g_gemm(q4g_stream_t s, const q4a_mm & a) {
    q4a_check_gemm(a, "gemm");
    if (a.w.n_out == 0) {
        return;
    }
    switch (a.w.type) {
#define Q4_CASE(T)                   \
    case q4::T_##T:                  \
        q4g_gemm_t<q4::T_##T>(s, a); \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_gemm: no decoder for type " + std::to_string(a.w.type));
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gemm_f16(q4g_stream_t s, const q4a_mm & a) {
    q4a_check_gemm(a, "gemm_f16");
    if (a.w.n_out == 0) {
        return;
    }
    switch (a.w.type) {
#define Q4_CASE(T)                       \
    case q4::T_##T:                      \
        q4g_gemm_f16_t<q4::T_##T>(s, a); \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_gemm_f16: no decoder for type " + std::to_string(a.w.type));
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gemm_mma(q4g_stream_t s, const q4a_mm & a) {
    q4a_check_gemm(a, "gemm_mma");
    if (a.w.n_out == 0) {
        return;
    }
    switch (a.w.type) {
#define Q4_CASE(T)                       \
    case q4::T_##T:                      \
        q4g_gemm_mma_t<q4::T_##T>(s, a); \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_gemm_mma: no decoder for type " + std::to_string(a.w.type));
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gemm_thin(q4g_stream_t s, const q4a_mm & a) {
    if (a.T <= 0 || a.w.n_out <= 0) {
        return;
    }
    const unsigned gx = (unsigned) ((a.T + 7) / 8);
    if (a.w.type == q4::T_F16) {
        auto * k = &q4k_gemm_thin_entry<Q4_GEMM_NT, true>;
        Q4_LAUNCH(k, dim3(gx, (unsigned) a.w.n_out, 1u), dim3((unsigned) Q4_GEMM_NT), 16u * sizeof(float), s, a);
    } else {
        auto * k = &q4k_gemm_thin_entry<Q4_GEMM_NT, false>;
        Q4_LAUNCH(k, dim3(gx, (unsigned) a.w.n_out, 1u), dim3((unsigned) Q4_GEMM_NT), 16u * sizeof(float), s, a);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

// The activation columns' scales of a launch (see q4k_csx_entry): a.y must be T floats, ldy is not read.
void q4g_csx(q4g_stream_t s, const q4a_mm & a) {
    constexpr int NC = Q4_GEMM_NT / 16;  // the columns a work-group computes: one 16-lane group each
    if (a.T <= 0 || a.y == nullptr) {
        return;
    }
    auto * k = &q4k_csx_entry<Q4_GEMM_NT>;
    Q4_LAUNCH(k, dim3((unsigned) ((a.T + NC - 1) / NC)), dim3((unsigned) Q4_GEMM_NT), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gemm_check() {
    q4g_check_kernel(&q4k_csx_entry<Q4_GEMM_NT>, Q4_GEMM_NT, "q4k_csx<256>");
#define Q4_CHECK(T) \
    q4g_check_kernel(&q4k_gemm_entry<Q4_GEMM_NT, q4::T_##T>, Q4_GEMM_NT, "q4k_gemm<256, " #T ">");
    Q4_WTYPES(Q4_CHECK)
#undef Q4_CHECK
#define Q4_CHECK(T) \
    q4g_check_kernel(&q4k_gemm_f16_entry<Q4_GEMM_NT, q4::T_##T>, Q4_GEMM_NT, "q4k_gemm_f16<256, " #T ">");
    Q4_WTYPES(Q4_CHECK)
#undef Q4_CHECK
#define Q4_CHECK(T)                                                                                       \
    q4g_check_kernel(&q4k_gemm_mma_entry<Q4_GEMM_NT, q4::T_##T>, Q4_GEMM_NT, "q4k_gemm_mma<256, " #T ">"); \
    q4g_prefer_smem(&q4k_gemm_mma_entry<Q4_GEMM_NT, q4::T_##T>);
    Q4_WTYPES(Q4_CHECK)
#undef Q4_CHECK
    q4g_check_kernel(&q4k_gemm_thin_entry<Q4_GEMM_NT, true>, Q4_GEMM_NT, "q4k_gemm_thin<256, F16>");
    q4g_check_kernel(&q4k_gemm_thin_entry<Q4_GEMM_NT, false>, Q4_GEMM_NT, "q4k_gemm_thin<256, F32>");
#if defined(Q4_GPU_HIP)
#define Q4_CHECK(T) \
    q4g_check_kernel(&q4k_gemm_mma_w_entry<Q4_GEMM_NT, q4::T_##T>, Q4_GEMM_NT, "q4k_gemm_mma_w<256, " #T ">");
    Q4_WTYPES(Q4_CHECK)
#undef Q4_CHECK
#endif
}
