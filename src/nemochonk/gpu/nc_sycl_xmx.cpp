// Native Intel SYCL (sub-group 16) kernels for maya-nemochonk.
// Zero FP64, zero CUDA/HIP dependencies.

#include "nc_sycl_xmx.h"
#include "nc_gguf.h"

#include <sycl/sycl.hpp>
#if defined(NC_SYCL_XMX)
#    include <sycl/ext/oneapi/bfloat16.hpp>
#    include <sycl/ext/oneapi/matrix/matrix.hpp>
#endif

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_SYCL
#include "ggml-common.h"

#include <algorithm>
#include <cstdint>

namespace {

using lds_acc_t = sycl::local_accessor<sycl::float4, 1>;

inline sycl::range<1> lds_range_bytes(size_t bytes) {
    return sycl::range<1>((bytes + sizeof(sycl::float4) - 1u) / sizeof(sycl::float4) + 1u);
}

inline unsigned char * lds_raw_ptr(const lds_acc_t & a) {
    return reinterpret_cast<unsigned char *>(a.get_multi_ptr<sycl::access::decorated::no>().get());
}

inline sycl::nd_range<3> make_range3(size_t gx, size_t gy, size_t gz, size_t nt) {
    return sycl::nd_range<3>(sycl::range<3>(gz, gy, gx * nt), sycl::range<3>(1, 1, nt));
}

template <class T>
inline sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::no>
nc_lptr(T * p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}

// Bit-identical to nc_gpu_backend.cu::nc_e2m1_x2 and nc_e8m0_half (branchless LUT).
inline float nc_sycl_e2m1_x2(int code) {
    static constexpr float kLut[16] = {
         0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
         0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
    };
    return kLut[code & 15];
}

inline float nc_sycl_e8m0_half(uint8_t c) {
    const uint32_t bits = (c >= 2u) ? ((uint32_t) (c - 1u) << 23) : (1u << (21u + c));
    return sycl::bit_cast<float>(bits);
}

inline float nc_sycl_clamped_relu2(float v) {
    const float tv = 16.0f * sycl::tanh(v * (1.0f / 16.0f));
    const float rv = sycl::fmax(tv, 0.0f);
    return rv * rv;
}

inline uint16_t nc_sycl_f32_to_bf16_u16(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline uint32_t nc_sycl_pack2_bf16(float a, float b) {
    return (uint32_t) nc_sycl_f32_to_bf16_u16(a) | ((uint32_t) nc_sycl_f32_to_bf16_u16(b) << 16);
}

inline float nc_bf16_u4_dot_f32(sycl::uint4 w, sycl::float4 x0, sycl::float4 x1, float acc) {
    acc = sycl::fma(sycl::bit_cast<float>((w.x() & 0xFFFFu) << 16), x0.x(), acc);
    acc = sycl::fma(sycl::bit_cast<float>( w.x() & 0xFFFF0000u),    x0.y(), acc);
    acc = sycl::fma(sycl::bit_cast<float>((w.y() & 0xFFFFu) << 16), x0.z(), acc);
    acc = sycl::fma(sycl::bit_cast<float>( w.y() & 0xFFFF0000u),    x0.w(), acc);
    acc = sycl::fma(sycl::bit_cast<float>((w.z() & 0xFFFFu) << 16), x1.x(), acc);
    acc = sycl::fma(sycl::bit_cast<float>( w.z() & 0xFFFF0000u),    x1.y(), acc);
    acc = sycl::fma(sycl::bit_cast<float>((w.w() & 0xFFFFu) << 16), x1.z(), acc);
    acc = sycl::fma(sycl::bit_cast<float>( w.w() & 0xFFFF0000u),    x1.w(), acc);
    return acc;
}

inline float nc_q8_dot4_f32_sycl(int32_t w, sycl::float4 x) {
    float s = (float) (int8_t) (w & 0xff) * x.x();
    s = sycl::fma((float) (int8_t) ((w >> 8) & 0xff), x.y(), s);
    s = sycl::fma((float) (int8_t) ((w >> 16) & 0xff), x.z(), s);
    return sycl::fma((float) (int8_t) (w >> 24), x.w(), s);
}

template <bool RELU2> class nc_sycl_k_xmx_gemm_bf16;
template <bool RELU2> class nc_sycl_k_xmx_gemm_q8;
template <bool RELU2> class nc_sycl_k_gemv_bf16_t1_2r;
template <bool RELU2> class nc_sycl_k_gemv_bf16_t1_1r;
template <int TB, bool RELU2> class nc_sycl_k_gemv_bf16_tn;
template <int TB, bool RELU2> class nc_sycl_k_gemv_bf16_tn_2r;
class nc_sycl_k_gemv_bf16_multi_t1;
template <int TB> class nc_sycl_k_gemv_bf16_multi_tn;
template <int TB> class nc_sycl_k_gemv_bf16_multi_tn_2r;
template <bool RELU2> class nc_sycl_k_gemv_q8_t1_2r;
template <bool RELU2> class nc_sycl_k_gemv_q8_t1_1r;
template <int TB, bool RELU2> class nc_sycl_k_gemv_q8_tn;
template <int TB, bool RELU2> class nc_sycl_k_gemv_q8_tn_2r;
class nc_sycl_k_gemv_q8_multi_t1;
template <int TB> class nc_sycl_k_gemv_q8_multi_tn;
template <int TB> class nc_sycl_k_gemv_q8_multi_tn_2r;
class nc_sycl_k_xmx_moe_up;
class nc_sycl_k_xmx_moe_dn;
class nc_sycl_k_fp32_moe_up_t1;
class nc_sycl_k_fp32_moe_dn_t1;
class nc_sycl_k_fp32_moe_up_grp;
class nc_sycl_k_fp32_moe_dn_grp;

#if defined(NC_SYCL_XMX)
template <bool RELU2>
void launch_xmx_gemm_bf16_impl(sycl::queue & q,
                               const uint16_t * W, const float * x, int x_stride,
                               float * y, int y_stride, int n_out, int n_in, int T) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using bf16_t = sycl::ext::oneapi::bfloat16;

    constexpr int NT   = 256;  // 16 sub-groups of 16 -> 4x4 grid of 16x16 tiles (64x64 output)
    constexpr int BM   = 64;
    constexpr int BN   = 64;
    constexpr int WSTR = 40;   // 32 + 8 bf16 padding (16B aligned, bank-conflict-free)
    constexpr int XSTR = 40;
    constexpr size_t kSmWBytes = (size_t) BM * WSTR * sizeof(bf16_t);  // 5120 B
    constexpr size_t kSmXBytes = (size_t) BN * XSTR * sizeof(bf16_t);  // 5120 B
    constexpr size_t kLdsBytes = kSmWBytes + kSmXBytes;                // 10240 B (>= 16*128*4 = 8192 B wb)

    const size_t gx = (size_t) ((n_out + BM - 1) / BM);
    const size_t gy = (size_t) ((T + BN - 1) / BN);
    const bool w_aligned = (((uintptr_t) W & 15u) == 0u) && ((n_in & 7) == 0);
    const bool x_aligned = (((uintptr_t) x & 15u) == 0u) && ((x_stride & 3) == 0);

    q.submit([&](sycl::handler & cgh) {
        lds_acc_t lds(lds_range_bytes(kLdsBytes), cgh);
        cgh.parallel_for<nc_sycl_k_xmx_gemm_bf16<RELU2>>(
            make_range3(gx, gy, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT)]] {
                const int row0 = (int) ndi.get_group(2) * BM;
                const int col0 = (int) ndi.get_group(1) * BN;
                const int tid  = (int) ndi.get_local_id(2);
                const int sgi  = tid >> 4;   // 0..15
                const int ln   = tid & 15;   // 0..15
                const sycl::sub_group sg = ndi.get_sub_group();

                unsigned char * raw = lds_raw_ptr(lds);
                uint16_t * smW_u = reinterpret_cast<uint16_t *>(raw);
                uint16_t * smX_u = reinterpret_cast<uint16_t *>(raw + kSmWBytes);
                bf16_t *   smW   = reinterpret_cast<bf16_t *>(raw);
                bf16_t *   smX   = reinterpret_cast<bf16_t *>(raw + kSmWBytes);

                const int rr = tid >> 2;         // 0..63
                const int c8 = (tid & 3) * 8;    // 0, 8, 16, 24
                const int gr_ld = row0 + rr;
                const int gc_ld = col0 + rr;

                const int sg_m = sgi >> 2;  // 0..3 -> 16 rows each
                const int sg_n = sgi & 3;   // 0..3 -> 16 tokens each
                const int y0   = sg_m * 16;
                const int x0   = sg_n * 16;

                mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::a, 8, 16, mx::layout::row_major>        fa;
                mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::b, 16, 16, mx::layout::col_major>       fb;
                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> d0, d1;
                mx::joint_matrix_fill(sg, d0, 0.0f);
                mx::joint_matrix_fill(sg, d1, 0.0f);

                for (int k0 = 0; k0 < n_in; k0 += 32) {
                    sycl::uint4 * dstW = reinterpret_cast<sycl::uint4 *>(smW_u + rr * WSTR + c8);
                    if (gr_ld < n_out) {
                        const uint16_t * srcW = W + (size_t) gr_ld * (size_t) n_in + (size_t) (k0 + c8);
                        if (w_aligned) {
                            *dstW = *reinterpret_cast<const sycl::uint4 *>(srcW);
                        } else {
                            *dstW = sycl::uint4(
                                (uint32_t) srcW[0] | ((uint32_t) srcW[1] << 16),
                                (uint32_t) srcW[2] | ((uint32_t) srcW[3] << 16),
                                (uint32_t) srcW[4] | ((uint32_t) srcW[5] << 16),
                                (uint32_t) srcW[6] | ((uint32_t) srcW[7] << 16));
                        }
                    } else {
                        *dstW = sycl::uint4(0u, 0u, 0u, 0u);
                    }

                    sycl::uint4 * dstX = reinterpret_cast<sycl::uint4 *>(smX_u + rr * XSTR + c8);
                    if (gc_ld < T) {
                        const float * srcX = x + (size_t) gc_ld * (size_t) x_stride + (size_t) (k0 + c8);
                        if (x_aligned) {
                            const sycl::float4 x0v = reinterpret_cast<const sycl::float4 *>(srcX)[0];
                            const sycl::float4 x1v = reinterpret_cast<const sycl::float4 *>(srcX)[1];
                            *dstX = sycl::uint4(
                                nc_sycl_pack2_bf16(x0v.x(), x0v.y()),
                                nc_sycl_pack2_bf16(x0v.z(), x0v.w()),
                                nc_sycl_pack2_bf16(x1v.x(), x1v.y()),
                                nc_sycl_pack2_bf16(x1v.z(), x1v.w()));
                        } else {
                            *dstX = sycl::uint4(
                                nc_sycl_pack2_bf16(srcX[0], srcX[1]),
                                nc_sycl_pack2_bf16(srcX[2], srcX[3]),
                                nc_sycl_pack2_bf16(srcX[4], srcX[5]),
                                nc_sycl_pack2_bf16(srcX[6], srcX[7]));
                        }
                    } else {
                        *dstX = sycl::uint4(0u, 0u, 0u, 0u);
                    }
                    sycl::group_barrier(ndi.get_group());

                    #pragma unroll
                    for (int ks = 0; ks < 32; ks += 16) {
                        mx::joint_matrix_load(sg, fb, nc_lptr(smX + x0 * XSTR + ks), XSTR);
                        mx::joint_matrix_load(sg, fa, nc_lptr(smW + (y0 + 0) * WSTR + ks), WSTR);
                        mx::joint_matrix_mad(sg, d0, fa, fb, d0);
                        mx::joint_matrix_load(sg, fa, nc_lptr(smW + (y0 + 8) * WSTR + ks), WSTR);
                        mx::joint_matrix_mad(sg, d1, fa, fb, d1);
                    }
                    sycl::group_barrier(ndi.get_group());
                }

                // Coalesced col-major epilogue reusing smW+smX (8192 B <= 10240 B)
                float * wb = reinterpret_cast<float *>(raw) + (size_t) sgi * 128u;
                const int r_l  = ln & 7;
                const int c_hi = ln >> 3;

                mx::joint_matrix_store(sg, d0, nc_lptr(wb), 8, mx::layout::col_major);
                sycl::group_barrier(sg);
                {
                    const int gr = row0 + y0 + r_l;
                    if (gr < n_out) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int c_l = 2 * j + c_hi;
                            const int gc  = col0 + x0 + c_l;
                            if (gc < T) {
                                float v = wb[c_l * 8 + r_l];
                                if constexpr (RELU2) { v = nc_sycl_clamped_relu2(v); }
                                y[(size_t) gc * (size_t) y_stride + (size_t) gr] = v;
                            }
                        }
                    }
                }
                sycl::group_barrier(sg);

                mx::joint_matrix_store(sg, d1, nc_lptr(wb), 8, mx::layout::col_major);
                sycl::group_barrier(sg);
                {
                    const int gr = row0 + y0 + 8 + r_l;
                    if (gr < n_out) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int c_l = 2 * j + c_hi;
                            const int gc  = col0 + x0 + c_l;
                            if (gc < T) {
                                float v = wb[c_l * 8 + r_l];
                                if constexpr (RELU2) { v = nc_sycl_clamped_relu2(v); }
                                y[(size_t) gc * (size_t) y_stride + (size_t) gr] = v;
                            }
                        }
                    }
                }
            });
    });
}

template <bool RELU2>
void launch_xmx_gemm_q8_0_impl(sycl::queue & q,
                               const uint8_t * W_raw, const int32_t * Wq_packed, const uint16_t * Wd_packed,
                               const float * x, int x_stride,
                               float * y, int y_stride, int n_out, int n_in, int T) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using bf16_t = sycl::ext::oneapi::bfloat16;

    constexpr int NT   = 256;
    constexpr int BM   = 64;
    constexpr int BN   = 64;
    constexpr int WSTR = 40;
    constexpr int XSTR = 40;
    constexpr size_t kSmWBytes = (size_t) BM * WSTR * sizeof(bf16_t);
    constexpr size_t kSmXBytes = (size_t) BN * XSTR * sizeof(bf16_t);
    constexpr size_t kLdsBytes = kSmWBytes + kSmXBytes;

    const int nb = n_in >> 5;
    const size_t gx = (size_t) ((n_out + BM - 1) / BM);
    const size_t gy = (size_t) ((T + BN - 1) / BN);
    const bool use_packed = (Wq_packed != nullptr && Wd_packed != nullptr);
    const bool x_aligned  = (((uintptr_t) x & 15u) == 0u) && ((x_stride & 3) == 0);

    q.submit([&](sycl::handler & cgh) {
        lds_acc_t lds(lds_range_bytes(kLdsBytes), cgh);
        cgh.parallel_for<nc_sycl_k_xmx_gemm_q8<RELU2>>(
            make_range3(gx, gy, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT),
                                        sycl::device_has(sycl::aspect::fp16)]] {
                const int row0 = (int) ndi.get_group(2) * BM;
                const int col0 = (int) ndi.get_group(1) * BN;
                const int tid  = (int) ndi.get_local_id(2);
                const int sgi  = tid >> 4;
                const int ln   = tid & 15;
                const sycl::sub_group sg = ndi.get_sub_group();

                unsigned char * raw = lds_raw_ptr(lds);
                uint16_t * smW_u = reinterpret_cast<uint16_t *>(raw);
                uint16_t * smX_u = reinterpret_cast<uint16_t *>(raw + kSmWBytes);
                bf16_t *   smW   = reinterpret_cast<bf16_t *>(raw);
                bf16_t *   smX   = reinterpret_cast<bf16_t *>(raw + kSmWBytes);

                const int rr = tid >> 2;
                const int q8 = tid & 3;
                const int c8 = q8 * 8;
                const int gr_ld = row0 + rr;
                const int gc_ld = col0 + rr;

                const int sg_m = sgi >> 2;
                const int sg_n = sgi & 3;
                const int y0   = sg_m * 16;
                const int x0   = sg_n * 16;

                mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::a, 8, 16, mx::layout::row_major>        fa;
                mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::b, 16, 16, mx::layout::col_major>       fb;
                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> d0, d1;
                mx::joint_matrix_fill(sg, d0, 0.0f);
                mx::joint_matrix_fill(sg, d1, 0.0f);

                for (int b = 0; b < nb; ++b) {
                    sycl::uint4 * dstW = reinterpret_cast<sycl::uint4 *>(smW_u + rr * WSTR + c8);
                    if (gr_ld < n_out) {
                        float d = 0.0f;
                        int32_t q0 = 0, q1 = 0;
                        if (use_packed) {
                            const size_t bi = (size_t) gr_ld * (size_t) nb + (size_t) b;
                            d  = static_cast<float>(sycl::bit_cast<sycl::half>(Wd_packed[bi]));
                            q0 = Wq_packed[bi * 8u + (size_t) q8 * 2u + 0u];
                            q1 = Wq_packed[bi * 8u + (size_t) q8 * 2u + 1u];
                        } else {
                            const uint8_t * blk = W_raw + ((size_t) gr_ld * (size_t) nb + (size_t) b) * 34u;
                            const uint16_t dh = (uint16_t) ((uint32_t) blk[0] | ((uint32_t) blk[1] << 8));
                            d = static_cast<float>(sycl::bit_cast<sycl::half>(dh));
                            const uint8_t * qp = blk + 2 + c8;
                            q0 = (int32_t) ((uint32_t) qp[0] | ((uint32_t) qp[1] << 8) |
                                            ((uint32_t) qp[2] << 16) | ((uint32_t) qp[3] << 24));
                            q1 = (int32_t) ((uint32_t) qp[4] | ((uint32_t) qp[5] << 8) |
                                            ((uint32_t) qp[6] << 16) | ((uint32_t) qp[7] << 24));
                        }
                        *dstW = sycl::uint4(
                            nc_sycl_pack2_bf16(d * (float) (int8_t) (q0 & 0xff),
                                               d * (float) (int8_t) ((q0 >> 8) & 0xff)),
                            nc_sycl_pack2_bf16(d * (float) (int8_t) ((q0 >> 16) & 0xff),
                                               d * (float) (int8_t) (q0 >> 24)),
                            nc_sycl_pack2_bf16(d * (float) (int8_t) (q1 & 0xff),
                                               d * (float) (int8_t) ((q1 >> 8) & 0xff)),
                            nc_sycl_pack2_bf16(d * (float) (int8_t) ((q1 >> 16) & 0xff),
                                               d * (float) (int8_t) (q1 >> 24)));
                    } else {
                        *dstW = sycl::uint4(0u, 0u, 0u, 0u);
                    }

                    sycl::uint4 * dstX = reinterpret_cast<sycl::uint4 *>(smX_u + rr * XSTR + c8);
                    if (gc_ld < T) {
                        const float * srcX = x + (size_t) gc_ld * (size_t) x_stride + (size_t) b * 32u + (size_t) c8;
                        if (x_aligned) {
                            const sycl::float4 x0v = reinterpret_cast<const sycl::float4 *>(srcX)[0];
                            const sycl::float4 x1v = reinterpret_cast<const sycl::float4 *>(srcX)[1];
                            *dstX = sycl::uint4(
                                nc_sycl_pack2_bf16(x0v.x(), x0v.y()),
                                nc_sycl_pack2_bf16(x0v.z(), x0v.w()),
                                nc_sycl_pack2_bf16(x1v.x(), x1v.y()),
                                nc_sycl_pack2_bf16(x1v.z(), x1v.w()));
                        } else {
                            *dstX = sycl::uint4(
                                nc_sycl_pack2_bf16(srcX[0], srcX[1]),
                                nc_sycl_pack2_bf16(srcX[2], srcX[3]),
                                nc_sycl_pack2_bf16(srcX[4], srcX[5]),
                                nc_sycl_pack2_bf16(srcX[6], srcX[7]));
                        }
                    } else {
                        *dstX = sycl::uint4(0u, 0u, 0u, 0u);
                    }
                    sycl::group_barrier(ndi.get_group());

                    #pragma unroll
                    for (int ks = 0; ks < 32; ks += 16) {
                        mx::joint_matrix_load(sg, fb, nc_lptr(smX + x0 * XSTR + ks), XSTR);
                        mx::joint_matrix_load(sg, fa, nc_lptr(smW + (y0 + 0) * WSTR + ks), WSTR);
                        mx::joint_matrix_mad(sg, d0, fa, fb, d0);
                        mx::joint_matrix_load(sg, fa, nc_lptr(smW + (y0 + 8) * WSTR + ks), WSTR);
                        mx::joint_matrix_mad(sg, d1, fa, fb, d1);
                    }
                    sycl::group_barrier(ndi.get_group());
                }

                float * wb = reinterpret_cast<float *>(raw) + (size_t) sgi * 128u;
                const int r_l  = ln & 7;
                const int c_hi = ln >> 3;

                mx::joint_matrix_store(sg, d0, nc_lptr(wb), 8, mx::layout::col_major);
                sycl::group_barrier(sg);
                {
                    const int gr = row0 + y0 + r_l;
                    if (gr < n_out) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int c_l = 2 * j + c_hi;
                            const int gc  = col0 + x0 + c_l;
                            if (gc < T) {
                                float v = wb[c_l * 8 + r_l];
                                if constexpr (RELU2) { v = nc_sycl_clamped_relu2(v); }
                                y[(size_t) gc * (size_t) y_stride + (size_t) gr] = v;
                            }
                        }
                    }
                }
                sycl::group_barrier(sg);

                mx::joint_matrix_store(sg, d1, nc_lptr(wb), 8, mx::layout::col_major);
                sycl::group_barrier(sg);
                {
                    const int gr = row0 + y0 + 8 + r_l;
                    if (gr < n_out) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int c_l = 2 * j + c_hi;
                            const int gc  = col0 + x0 + c_l;
                            if (gc < T) {
                                float v = wb[c_l * 8 + r_l];
                                if constexpr (RELU2) { v = nc_sycl_clamped_relu2(v); }
                                y[(size_t) gc * (size_t) y_stride + (size_t) gr] = v;
                            }
                        }
                    }
                }
            });
    });
}
#endif

template <bool RELU2>
void launch_fp32_gemv_bf16_t1_impl(sycl::queue & q, const uint16_t * W, const float * x,
                                   float * y, int n_out, int n_in) {
    const int n_u4 = n_in >> 3;
    const bool x_aligned = (((uintptr_t) x & 15u) == 0u);
    if (n_out >= 1024) {
        constexpr int NT = 256;  // 16 SGs x 2 rows = 32 rows/WG
        const size_t gx = (size_t) ((n_out + 31) / 32);
        q.submit([&](sycl::handler & cgh) {
            cgh.parallel_for<nc_sycl_k_gemv_bf16_t1_2r<RELU2>>(
                make_range3(gx, 1u, 1u, (size_t) NT),
                [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT)]] {
                    const int tid  = (int) ndi.get_local_id(2);
                    const int sgi  = tid >> 4;
                    const int ln   = tid & 15;
                    const int row0 = (int) ndi.get_group(2) * 32 + sgi * 2;
                    if (row0 >= n_out) { return; }
                    const bool has1 = (row0 + 1 < n_out);
                    const sycl::sub_group sg = ndi.get_sub_group();
                    const sycl::uint4 * r0 = reinterpret_cast<const sycl::uint4 *>(W + (size_t) row0 * (size_t) n_in);
                    const sycl::uint4 * r1 = has1
                        ? reinterpret_cast<const sycl::uint4 *>(W + (size_t) (row0 + 1) * (size_t) n_in)
                        : r0;
                    float acc0 = 0.0f, acc1 = 0.0f;
                    if (x_aligned) {
                        const sycl::float4 * xf4 = reinterpret_cast<const sycl::float4 *>(x);
                        for (int k8 = ln; k8 < n_u4; k8 += 16) {
                            const sycl::float4 x0 = xf4[(size_t) k8 * 2u + 0u];
                            const sycl::float4 x1 = xf4[(size_t) k8 * 2u + 1u];
                            acc0 = nc_bf16_u4_dot_f32(r0[k8], x0, x1, acc0);
                            if (has1) { acc1 = nc_bf16_u4_dot_f32(r1[k8], x0, x1, acc1); }
                        }
                    } else {
                        for (int k8 = ln; k8 < n_u4; k8 += 16) {
                            const float * xp = x + (size_t) k8 * 8u;
                            const sycl::float4 x0(xp[0], xp[1], xp[2], xp[3]);
                            const sycl::float4 x1(xp[4], xp[5], xp[6], xp[7]);
                            acc0 = nc_bf16_u4_dot_f32(r0[k8], x0, x1, acc0);
                            if (has1) { acc1 = nc_bf16_u4_dot_f32(r1[k8], x0, x1, acc1); }
                        }
                    }
                    float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
                    float s1 = has1 ? sycl::reduce_over_group(sg, acc1, sycl::plus<float>()) : 0.0f;
                    if (ln == 0) {
                        if constexpr (RELU2) { s0 = nc_sycl_clamped_relu2(s0); }
                        y[row0] = s0;
                        if (has1) {
                            if constexpr (RELU2) { s1 = nc_sycl_clamped_relu2(s1); }
                            y[row0 + 1] = s1;
                        }
                    }
                });
        });
    } else {
        constexpr int NT = 128;  // 8 SGs x 1 row = 8 rows/WG (higher occupancy for small n_out)
        const size_t gx = (size_t) ((n_out + 7) / 8);
        q.submit([&](sycl::handler & cgh) {
            cgh.parallel_for<nc_sycl_k_gemv_bf16_t1_1r<RELU2>>(
                make_range3(gx, 1u, 1u, (size_t) NT),
                [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT)]] {
                    const int tid = (int) ndi.get_local_id(2);
                    const int sgi = tid >> 4;
                    const int ln  = tid & 15;
                    const int row = (int) ndi.get_group(2) * 8 + sgi;
                    if (row >= n_out) { return; }
                    const sycl::sub_group sg = ndi.get_sub_group();
                    const sycl::uint4 * r0 = reinterpret_cast<const sycl::uint4 *>(W + (size_t) row * (size_t) n_in);
                    float acc0 = 0.0f;
                    if (x_aligned) {
                        const sycl::float4 * xf4 = reinterpret_cast<const sycl::float4 *>(x);
                        for (int k8 = ln; k8 < n_u4; k8 += 16) {
                            acc0 = nc_bf16_u4_dot_f32(r0[k8], xf4[(size_t) k8 * 2u], xf4[(size_t) k8 * 2u + 1u], acc0);
                        }
                    } else {
                        for (int k8 = ln; k8 < n_u4; k8 += 16) {
                            const float * xp = x + (size_t) k8 * 8u;
                            acc0 = nc_bf16_u4_dot_f32(r0[k8], sycl::float4(xp[0], xp[1], xp[2], xp[3]),
                                                      sycl::float4(xp[4], xp[5], xp[6], xp[7]), acc0);
                        }
                    }
                    float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
                    if (ln == 0) {
                        if constexpr (RELU2) { s0 = nc_sycl_clamped_relu2(s0); }
                        y[row] = s0;
                    }
                });
        });
    }
}

template <int TB, bool RELU2>
void launch_fp32_gemv_bf16_tn_impl(sycl::queue & q, const uint16_t * W, const float * x, int x_stride,
                                   float * y, int y_stride, int n_out, int n_in) {
    constexpr int NT = 256;
    const int n_u4 = n_in >> 3;
    const bool x_aligned = (((uintptr_t) x & 15u) == 0u) && ((x_stride & 3) == 0);

    if (n_out >= 1024 && (n_out & 1) == 0 && TB <= 4) {
        const size_t gx = (size_t) ((n_out + 31) / 32);
        q.submit([&](sycl::handler & cgh) {
            cgh.parallel_for<nc_sycl_k_gemv_bf16_tn_2r<TB, RELU2>>(
                make_range3(gx, 1u, 1u, (size_t) NT),
                [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT)]] {
                    const int tid  = (int) ndi.get_local_id(2);
                    const int sgi  = tid >> 4;
                    const int ln   = tid & 15;
                    const int row0 = (int) ndi.get_group(2) * 32 + sgi * 2;
                    if (row0 >= n_out) { return; }
                    const sycl::sub_group sg = ndi.get_sub_group();
                    const sycl::uint4 * r0 = reinterpret_cast<const sycl::uint4 *>(W + (size_t) row0 * (size_t) n_in);
                    const sycl::uint4 * r1 = reinterpret_cast<const sycl::uint4 *>(W + (size_t) (row0 + 1) * (size_t) n_in);
                    float acc0[TB], acc1[TB];
                    #pragma unroll
                    for (int t = 0; t < TB; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

                    if (x_aligned) {
                        const int x_str4 = x_stride >> 2;
                        const sycl::float4 * xf4 = reinterpret_cast<const sycl::float4 *>(x);
                        for (int k8 = ln; k8 < n_u4; k8 += 16) {
                            const sycl::uint4 w0 = r0[k8];
                            const sycl::uint4 w1 = r1[k8];
                            #pragma unroll
                            for (int t = 0; t < TB; ++t) {
                                const size_t off = (size_t) t * (size_t) x_str4 + (size_t) k8 * 2u;
                                const sycl::float4 x0 = xf4[off];
                                const sycl::float4 x1 = xf4[off + 1u];
                                acc0[t] = nc_bf16_u4_dot_f32(w0, x0, x1, acc0[t]);
                                acc1[t] = nc_bf16_u4_dot_f32(w1, x0, x1, acc1[t]);
                            }
                        }
                    } else {
                        for (int k8 = ln; k8 < n_u4; k8 += 16) {
                            const sycl::uint4 w0 = r0[k8];
                            const sycl::uint4 w1 = r1[k8];
                            #pragma unroll
                            for (int t = 0; t < TB; ++t) {
                                const float * xp = x + (size_t) t * (size_t) x_stride + (size_t) k8 * 8u;
                                const sycl::float4 x0(xp[0], xp[1], xp[2], xp[3]);
                                const sycl::float4 x1(xp[4], xp[5], xp[6], xp[7]);
                                acc0[t] = nc_bf16_u4_dot_f32(w0, x0, x1, acc0[t]);
                                acc1[t] = nc_bf16_u4_dot_f32(w1, x0, x1, acc1[t]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < TB; ++t) {
                        float s0 = sycl::reduce_over_group(sg, acc0[t], sycl::plus<float>());
                        float s1 = sycl::reduce_over_group(sg, acc1[t], sycl::plus<float>());
                        if (ln == 0) {
                            if constexpr (RELU2) {
                                s0 = nc_sycl_clamped_relu2(s0);
                                s1 = nc_sycl_clamped_relu2(s1);
                            }
                            y[(size_t) t * (size_t) y_stride + (size_t) row0]     = s0;
                            y[(size_t) t * (size_t) y_stride + (size_t) row0 + 1] = s1;
                        }
                    }
                });
        });
        return;
    }

    const size_t gx = (size_t) ((n_out + 15) / 16);
    q.submit([&](sycl::handler & cgh) {
        cgh.parallel_for<nc_sycl_k_gemv_bf16_tn<TB, RELU2>>(
            make_range3(gx, 1u, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT)]] {
                const int tid = (int) ndi.get_local_id(2);
                const int sgi = tid >> 4;
                const int ln  = tid & 15;
                const int row = (int) ndi.get_group(2) * 16 + sgi;
                if (row >= n_out) { return; }
                const sycl::sub_group sg = ndi.get_sub_group();
                const sycl::uint4 * r0 = reinterpret_cast<const sycl::uint4 *>(W + (size_t) row * (size_t) n_in);
                float acc[TB];
                #pragma unroll
                for (int t = 0; t < TB; ++t) { acc[t] = 0.0f; }

                if (x_aligned) {
                    const int x_str4 = x_stride >> 2;
                    const sycl::float4 * xf4 = reinterpret_cast<const sycl::float4 *>(x);
                    for (int k8 = ln; k8 < n_u4; k8 += 16) {
                        const sycl::uint4 wv = r0[k8];
                        #pragma unroll
                        for (int t = 0; t < TB; ++t) {
                            const size_t off = (size_t) t * (size_t) x_str4 + (size_t) k8 * 2u;
                            acc[t] = nc_bf16_u4_dot_f32(wv, xf4[off], xf4[off + 1u], acc[t]);
                        }
                    }
                } else {
                    for (int k8 = ln; k8 < n_u4; k8 += 16) {
                        const sycl::uint4 wv = r0[k8];
                        #pragma unroll
                        for (int t = 0; t < TB; ++t) {
                            const float * xp = x + (size_t) t * (size_t) x_stride + (size_t) k8 * 8u;
                            acc[t] = nc_bf16_u4_dot_f32(wv, sycl::float4(xp[0], xp[1], xp[2], xp[3]),
                                                        sycl::float4(xp[4], xp[5], xp[6], xp[7]), acc[t]);
                        }
                    }
                }
                #pragma unroll
                for (int t = 0; t < TB; ++t) {
                    float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                    if (ln == 0) {
                        if constexpr (RELU2) { s = nc_sycl_clamped_relu2(s); }
                        y[(size_t) t * (size_t) y_stride + (size_t) row] = s;
                    }
                }
            });
    });
}

template <int TB>
void launch_fp32_gemv_bf16_multi_tn_impl(sycl::queue & q, const nc_sycl::Bf16MultiDesc & desc,
                                         const float * x, int x_stride, int n_in) {
    const int tot = desc.cum_out[desc.n_mats];
    if (tot <= 0) { return; }
    constexpr int NT = 256;
    const int n_u4 = n_in >> 3;
    const bool x_aligned = (((uintptr_t) x & 15u) == 0u) && ((x_stride & 3) == 0);
    bool all_even = (tot >= 1024 && TB <= 4);
    for (int i = 0; all_even && i < desc.n_mats; ++i) {
        if ((desc.n_out[i] & 1) != 0) { all_even = false; }
    }
    if (all_even) {
        const size_t gx = (size_t) ((tot + 31) / 32);
        q.submit([&](sycl::handler & cgh) {
            cgh.parallel_for<nc_sycl_k_gemv_bf16_multi_tn_2r<TB>>(
                make_range3(gx, 1u, 1u, (size_t) NT),
                [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT)]] {
                    const int tid   = (int) ndi.get_local_id(2);
                    const int sgi   = tid >> 4;
                    const int ln    = tid & 15;
                    const int grow0 = (int) ndi.get_group(2) * 32 + sgi * 2;
                    if (grow0 >= tot) { return; }
                    int m = 0;
                    while (m + 1 < desc.n_mats && grow0 >= desc.cum_out[m + 1]) { ++m; }
                    const int row0 = grow0 - desc.cum_out[m];
                    const sycl::sub_group sg = ndi.get_sub_group();
                    const sycl::uint4 * r0 = reinterpret_cast<const sycl::uint4 *>(desc.W[m] + (size_t) row0 * (size_t) n_in);
                    const sycl::uint4 * r1 = reinterpret_cast<const sycl::uint4 *>(desc.W[m] + (size_t) (row0 + 1) * (size_t) n_in);
                    float acc0[TB], acc1[TB];
                    #pragma unroll
                    for (int t = 0; t < TB; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

                    if (x_aligned) {
                        const int x_str4 = x_stride >> 2;
                        const sycl::float4 * xf4 = reinterpret_cast<const sycl::float4 *>(x);
                        for (int k8 = ln; k8 < n_u4; k8 += 16) {
                            const sycl::uint4 w0 = r0[k8];
                            const sycl::uint4 w1 = r1[k8];
                            #pragma unroll
                            for (int t = 0; t < TB; ++t) {
                                const size_t off = (size_t) t * (size_t) x_str4 + (size_t) k8 * 2u;
                                const sycl::float4 x0 = xf4[off];
                                const sycl::float4 x1 = xf4[off + 1u];
                                acc0[t] = nc_bf16_u4_dot_f32(w0, x0, x1, acc0[t]);
                                acc1[t] = nc_bf16_u4_dot_f32(w1, x0, x1, acc1[t]);
                            }
                        }
                    } else {
                        for (int k8 = ln; k8 < n_u4; k8 += 16) {
                            const sycl::uint4 w0 = r0[k8];
                            const sycl::uint4 w1 = r1[k8];
                            #pragma unroll
                            for (int t = 0; t < TB; ++t) {
                                const float * xp = x + (size_t) t * (size_t) x_stride + (size_t) k8 * 8u;
                                const sycl::float4 x0(xp[0], xp[1], xp[2], xp[3]);
                                const sycl::float4 x1(xp[4], xp[5], xp[6], xp[7]);
                                acc0[t] = nc_bf16_u4_dot_f32(w0, x0, x1, acc0[t]);
                                acc1[t] = nc_bf16_u4_dot_f32(w1, x0, x1, acc1[t]);
                            }
                        }
                    }
                    float * ym = desc.y[m];
                    const int ysm = desc.y_stride[m];
                    #pragma unroll
                    for (int t = 0; t < TB; ++t) {
                        const float s0 = sycl::reduce_over_group(sg, acc0[t], sycl::plus<float>());
                        const float s1 = sycl::reduce_over_group(sg, acc1[t], sycl::plus<float>());
                        if (ln == 0) {
                            ym[(size_t) t * (size_t) ysm + (size_t) row0]     = s0;
                            ym[(size_t) t * (size_t) ysm + (size_t) row0 + 1] = s1;
                        }
                    }
                });
        });
        return;
    }
    const size_t gx = (size_t) ((tot + 15) / 16);

    q.submit([&](sycl::handler & cgh) {
        cgh.parallel_for<nc_sycl_k_gemv_bf16_multi_tn<TB>>(
            make_range3(gx, 1u, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT)]] {
                const int tid  = (int) ndi.get_local_id(2);
                const int sgi  = tid >> 4;
                const int ln   = tid & 15;
                const int grow = (int) ndi.get_group(2) * 16 + sgi;
                if (grow >= tot) { return; }
                int m = 0;
                while (m + 1 < desc.n_mats && grow >= desc.cum_out[m + 1]) { ++m; }
                const int row = grow - desc.cum_out[m];
                const sycl::sub_group sg = ndi.get_sub_group();
                const sycl::uint4 * r0 = reinterpret_cast<const sycl::uint4 *>(desc.W[m] + (size_t) row * (size_t) n_in);
                float acc[TB];
                #pragma unroll
                for (int t = 0; t < TB; ++t) { acc[t] = 0.0f; }

                if (x_aligned) {
                    const int x_str4 = x_stride >> 2;
                    const sycl::float4 * xf4 = reinterpret_cast<const sycl::float4 *>(x);
                    for (int k8 = ln; k8 < n_u4; k8 += 16) {
                        const sycl::uint4 wv = r0[k8];
                        #pragma unroll
                        for (int t = 0; t < TB; ++t) {
                            const size_t off = (size_t) t * (size_t) x_str4 + (size_t) k8 * 2u;
                            acc[t] = nc_bf16_u4_dot_f32(wv, xf4[off], xf4[off + 1u], acc[t]);
                        }
                    }
                } else {
                    for (int k8 = ln; k8 < n_u4; k8 += 16) {
                        const sycl::uint4 wv = r0[k8];
                        #pragma unroll
                        for (int t = 0; t < TB; ++t) {
                            const float * xp = x + (size_t) t * (size_t) x_stride + (size_t) k8 * 8u;
                            acc[t] = nc_bf16_u4_dot_f32(wv, sycl::float4(xp[0], xp[1], xp[2], xp[3]),
                                                        sycl::float4(xp[4], xp[5], xp[6], xp[7]), acc[t]);
                        }
                    }
                }
                float * ym = desc.y[m];
                const int ysm = desc.y_stride[m];
                #pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                    if (ln == 0) { ym[(size_t) t * (size_t) ysm + (size_t) row] = s; }
                }
            });
    });
}

template <bool RELU2>
void launch_fp32_gemv_q8_0_t1_impl(sycl::queue & q, const int32_t * Wq, const uint16_t * Wd,
                                   const float * x, float * y, int n_out, int n_in) {
    constexpr int NT = 256;
    const int nb = n_in >> 5;
    const bool x_aligned = (((uintptr_t) x & 15u) == 0u);
    const sycl::int4 * Wq4 = reinterpret_cast<const sycl::int4 *>(Wq);

    if (n_out >= 1024 && (n_out & 1) == 0) {
        const size_t gx = (size_t) ((n_out + 31) / 32);
        q.submit([&](sycl::handler & cgh) {
            cgh.parallel_for<nc_sycl_k_gemv_q8_t1_2r<RELU2>>(
                make_range3(gx, 1u, 1u, (size_t) NT),
                [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT),
                                            sycl::device_has(sycl::aspect::fp16)]] {
                    const int tid  = (int) ndi.get_local_id(2);
                    const int sgi  = tid >> 4;
                    const int ln   = tid & 15;
                    const int row0 = (int) ndi.get_group(2) * 32 + sgi * 2;
                    if (row0 >= n_out) { return; }
                    const sycl::sub_group sg = ndi.get_sub_group();
                    const sycl::int4 * rq0 = Wq4 + (size_t) row0 * (size_t) (nb * 2);
                    const sycl::int4 * rq1 = rq0 + (size_t) (nb * 2);
                    const uint16_t *   rd0 = Wd + (size_t) row0 * (size_t) nb;
                    const uint16_t *   rd1 = rd0 + (size_t) nb;
                    const int blk_off = ln >> 1;
                    const int half_b  = ln & 1;
                    float acc0 = 0.0f, acc1 = 0.0f;
                    if (x_aligned) {
                        const sycl::float4 * xf4 = reinterpret_cast<const sycl::float4 *>(x);
                        for (int b = 0; b < nb; b += 8) {
                            const int bi = b + blk_off;
                            if (bi < nb) {
                                const size_t x4 = (size_t) bi * 8u + (size_t) half_b * 4u;
                                const sycl::float4 x0 = xf4[x4 + 0u];
                                const sycl::float4 x1 = xf4[x4 + 1u];
                                const sycl::float4 x2 = xf4[x4 + 2u];
                                const sycl::float4 x3 = xf4[x4 + 3u];
                                const size_t wi = (size_t) bi * 2u + (size_t) half_b;
                                const float dw0 = static_cast<float>(sycl::bit_cast<sycl::half>(rd0[bi]));
                                const sycl::int4 w0 = rq0[wi];
                                float p0 = nc_q8_dot4_f32_sycl(w0.x(), x0);
                                p0      += nc_q8_dot4_f32_sycl(w0.y(), x1);
                                p0      += nc_q8_dot4_f32_sycl(w0.z(), x2);
                                p0      += nc_q8_dot4_f32_sycl(w0.w(), x3);
                                acc0     = sycl::fma(dw0, p0, acc0);
                                const float dw1 = static_cast<float>(sycl::bit_cast<sycl::half>(rd1[bi]));
                                const sycl::int4 w1 = rq1[wi];
                                float p1 = nc_q8_dot4_f32_sycl(w1.x(), x0);
                                p1      += nc_q8_dot4_f32_sycl(w1.y(), x1);
                                p1      += nc_q8_dot4_f32_sycl(w1.z(), x2);
                                p1      += nc_q8_dot4_f32_sycl(w1.w(), x3);
                                acc1     = sycl::fma(dw1, p1, acc1);
                            }
                        }
                    } else {
                        for (int b = 0; b < nb; b += 8) {
                            const int bi = b + blk_off;
                            if (bi < nb) {
                                const float * xp = x + (size_t) bi * 32u + (size_t) half_b * 16u;
                                const sycl::float4 x0(xp[0], xp[1], xp[2], xp[3]);
                                const sycl::float4 x1(xp[4], xp[5], xp[6], xp[7]);
                                const sycl::float4 x2(xp[8], xp[9], xp[10], xp[11]);
                                const sycl::float4 x3(xp[12], xp[13], xp[14], xp[15]);
                                const size_t wi = (size_t) bi * 2u + (size_t) half_b;
                                const float dw0 = static_cast<float>(sycl::bit_cast<sycl::half>(rd0[bi]));
                                const sycl::int4 w0 = rq0[wi];
                                float p0 = nc_q8_dot4_f32_sycl(w0.x(), x0);
                                p0      += nc_q8_dot4_f32_sycl(w0.y(), x1);
                                p0      += nc_q8_dot4_f32_sycl(w0.z(), x2);
                                p0      += nc_q8_dot4_f32_sycl(w0.w(), x3);
                                acc0     = sycl::fma(dw0, p0, acc0);
                                const float dw1 = static_cast<float>(sycl::bit_cast<sycl::half>(rd1[bi]));
                                const sycl::int4 w1 = rq1[wi];
                                float p1 = nc_q8_dot4_f32_sycl(w1.x(), x0);
                                p1      += nc_q8_dot4_f32_sycl(w1.y(), x1);
                                p1      += nc_q8_dot4_f32_sycl(w1.z(), x2);
                                p1      += nc_q8_dot4_f32_sycl(w1.w(), x3);
                                acc1     = sycl::fma(dw1, p1, acc1);
                            }
                        }
                    }
                    float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
                    float s1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
                    if (ln == 0) {
                        if constexpr (RELU2) {
                            s0 = nc_sycl_clamped_relu2(s0);
                            s1 = nc_sycl_clamped_relu2(s1);
                        }
                        y[row0]     = s0;
                        y[row0 + 1] = s1;
                    }
                });
        });
    } else {
        const size_t gx = (size_t) ((n_out + 15) / 16);
        q.submit([&](sycl::handler & cgh) {
            cgh.parallel_for<nc_sycl_k_gemv_q8_t1_1r<RELU2>>(
                make_range3(gx, 1u, 1u, (size_t) NT),
                [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT),
                                            sycl::device_has(sycl::aspect::fp16)]] {
                    const int tid = (int) ndi.get_local_id(2);
                    const int sgi = tid >> 4;
                    const int ln  = tid & 15;
                    const int row = (int) ndi.get_group(2) * 16 + sgi;
                    if (row >= n_out) { return; }
                    const sycl::sub_group sg = ndi.get_sub_group();
                    const sycl::int4 * rq0 = Wq4 + (size_t) row * (size_t) (nb * 2);
                    const uint16_t *   rd0 = Wd + (size_t) row * (size_t) nb;
                    const int blk_off = ln >> 1;
                    const int half_b  = ln & 1;
                    float acc0 = 0.0f;
                    if (x_aligned) {
                        const sycl::float4 * xf4 = reinterpret_cast<const sycl::float4 *>(x);
                        for (int b = 0; b < nb; b += 8) {
                            const int bi = b + blk_off;
                            if (bi < nb) {
                                const size_t x4 = (size_t) bi * 8u + (size_t) half_b * 4u;
                                const float dw0 = static_cast<float>(sycl::bit_cast<sycl::half>(rd0[bi]));
                                const sycl::int4 w0 = rq0[(size_t) bi * 2u + (size_t) half_b];
                                float p0 = nc_q8_dot4_f32_sycl(w0.x(), xf4[x4 + 0u]);
                                p0      += nc_q8_dot4_f32_sycl(w0.y(), xf4[x4 + 1u]);
                                p0      += nc_q8_dot4_f32_sycl(w0.z(), xf4[x4 + 2u]);
                                p0      += nc_q8_dot4_f32_sycl(w0.w(), xf4[x4 + 3u]);
                                acc0     = sycl::fma(dw0, p0, acc0);
                            }
                        }
                    } else {
                        for (int b = 0; b < nb; b += 8) {
                            const int bi = b + blk_off;
                            if (bi < nb) {
                                const float * xp = x + (size_t) bi * 32u + (size_t) half_b * 16u;
                                const float dw0 = static_cast<float>(sycl::bit_cast<sycl::half>(rd0[bi]));
                                const sycl::int4 w0 = rq0[(size_t) bi * 2u + (size_t) half_b];
                                float p0 = nc_q8_dot4_f32_sycl(w0.x(), sycl::float4(xp[0], xp[1], xp[2], xp[3]));
                                p0      += nc_q8_dot4_f32_sycl(w0.y(), sycl::float4(xp[4], xp[5], xp[6], xp[7]));
                                p0      += nc_q8_dot4_f32_sycl(w0.z(), sycl::float4(xp[8], xp[9], xp[10], xp[11]));
                                p0      += nc_q8_dot4_f32_sycl(w0.w(), sycl::float4(xp[12], xp[13], xp[14], xp[15]));
                                acc0     = sycl::fma(dw0, p0, acc0);
                            }
                        }
                    }
                    float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
                    if (ln == 0) {
                        if constexpr (RELU2) { s0 = nc_sycl_clamped_relu2(s0); }
                        y[row] = s0;
                    }
                });
        });
    }
}

template <int TB, bool RELU2>
void launch_fp32_gemv_q8_0_tn_impl(sycl::queue & q, const int32_t * Wq, const uint16_t * Wd,
                                   const float * x, int x_stride,
                                   float * y, int y_stride, int n_out, int n_in) {
    constexpr int NT = 256;
    const int nb = n_in >> 5;
    const bool x_aligned = (((uintptr_t) x & 15u) == 0u) && ((x_stride & 3) == 0);
    const sycl::int4 * Wq4 = reinterpret_cast<const sycl::int4 *>(Wq);

    // 2 rows per sub-group halves L1 x-vector traffic for T=2..4 (bit-exact FP32, +43%..+75% on Arc B580).
    if (n_out >= 1024 && (n_out & 1) == 0 && TB <= 4) {
        const size_t gx = (size_t) ((n_out + 31) / 32);
        q.submit([&](sycl::handler & cgh) {
            cgh.parallel_for<nc_sycl_k_gemv_q8_tn_2r<TB, RELU2>>(
                make_range3(gx, 1u, 1u, (size_t) NT),
                [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT),
                                            sycl::device_has(sycl::aspect::fp16)]] {
                    const int tid  = (int) ndi.get_local_id(2);
                    const int sgi  = tid >> 4;
                    const int ln   = tid & 15;
                    const int row0 = (int) ndi.get_group(2) * 32 + sgi * 2;
                    if (row0 >= n_out) { return; }
                    const sycl::sub_group sg = ndi.get_sub_group();
                    const sycl::int4 * rq0 = Wq4 + (size_t) row0 * (size_t) (nb * 2);
                    const sycl::int4 * rq1 = rq0 + (size_t) (nb * 2);
                    const uint16_t *   rd0 = Wd + (size_t) row0 * (size_t) nb;
                    const uint16_t *   rd1 = rd0 + (size_t) nb;
                    const int blk_off = ln >> 1;
                    const int half_b  = ln & 1;
                    float acc0[TB], acc1[TB];
                    #pragma unroll
                    for (int t = 0; t < TB; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

                    if (x_aligned) {
                        const int x_str4 = x_stride >> 2;
                        const sycl::float4 * xf4 = reinterpret_cast<const sycl::float4 *>(x);
                        for (int b = 0; b < nb; b += 8) {
                            const int bi = b + blk_off;
                            if (bi < nb) {
                                const float dw0 = static_cast<float>(sycl::bit_cast<sycl::half>(rd0[bi]));
                                const float dw1 = static_cast<float>(sycl::bit_cast<sycl::half>(rd1[bi]));
                                const size_t wi = (size_t) bi * 2u + (size_t) half_b;
                                const sycl::int4 w0 = rq0[wi];
                                const sycl::int4 w1 = rq1[wi];
                                const size_t x4_base = (size_t) bi * 8u + (size_t) half_b * 4u;
                                #pragma unroll
                                for (int t = 0; t < TB; ++t) {
                                    const size_t off = (size_t) t * (size_t) x_str4 + x4_base;
                                    const sycl::float4 x0 = xf4[off + 0u];
                                    const sycl::float4 x1 = xf4[off + 1u];
                                    const sycl::float4 x2 = xf4[off + 2u];
                                    const sycl::float4 x3 = xf4[off + 3u];
                                    float p0 = nc_q8_dot4_f32_sycl(w0.x(), x0);
                                    p0      += nc_q8_dot4_f32_sycl(w0.y(), x1);
                                    p0      += nc_q8_dot4_f32_sycl(w0.z(), x2);
                                    p0      += nc_q8_dot4_f32_sycl(w0.w(), x3);
                                    acc0[t]  = sycl::fma(dw0, p0, acc0[t]);
                                    float p1 = nc_q8_dot4_f32_sycl(w1.x(), x0);
                                    p1      += nc_q8_dot4_f32_sycl(w1.y(), x1);
                                    p1      += nc_q8_dot4_f32_sycl(w1.z(), x2);
                                    p1      += nc_q8_dot4_f32_sycl(w1.w(), x3);
                                    acc1[t]  = sycl::fma(dw1, p1, acc1[t]);
                                }
                            }
                        }
                    } else {
                        for (int b = 0; b < nb; b += 8) {
                            const int bi = b + blk_off;
                            if (bi < nb) {
                                const float dw0 = static_cast<float>(sycl::bit_cast<sycl::half>(rd0[bi]));
                                const float dw1 = static_cast<float>(sycl::bit_cast<sycl::half>(rd1[bi]));
                                const size_t wi = (size_t) bi * 2u + (size_t) half_b;
                                const sycl::int4 w0 = rq0[wi];
                                const sycl::int4 w1 = rq1[wi];
                                const size_t x_col = (size_t) bi * 32u + (size_t) half_b * 16u;
                                #pragma unroll
                                for (int t = 0; t < TB; ++t) {
                                    const float * xp = x + (size_t) t * (size_t) x_stride + x_col;
                                    const sycl::float4 x0(xp[0], xp[1], xp[2], xp[3]);
                                    const sycl::float4 x1(xp[4], xp[5], xp[6], xp[7]);
                                    const sycl::float4 x2(xp[8], xp[9], xp[10], xp[11]);
                                    const sycl::float4 x3(xp[12], xp[13], xp[14], xp[15]);
                                    float p0 = nc_q8_dot4_f32_sycl(w0.x(), x0);
                                    p0      += nc_q8_dot4_f32_sycl(w0.y(), x1);
                                    p0      += nc_q8_dot4_f32_sycl(w0.z(), x2);
                                    p0      += nc_q8_dot4_f32_sycl(w0.w(), x3);
                                    acc0[t]  = sycl::fma(dw0, p0, acc0[t]);
                                    float p1 = nc_q8_dot4_f32_sycl(w1.x(), x0);
                                    p1      += nc_q8_dot4_f32_sycl(w1.y(), x1);
                                    p1      += nc_q8_dot4_f32_sycl(w1.z(), x2);
                                    p1      += nc_q8_dot4_f32_sycl(w1.w(), x3);
                                    acc1[t]  = sycl::fma(dw1, p1, acc1[t]);
                                }
                            }
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < TB; ++t) {
                        float s0 = sycl::reduce_over_group(sg, acc0[t], sycl::plus<float>());
                        float s1 = sycl::reduce_over_group(sg, acc1[t], sycl::plus<float>());
                        if (ln == 0) {
                            if constexpr (RELU2) {
                                s0 = nc_sycl_clamped_relu2(s0);
                                s1 = nc_sycl_clamped_relu2(s1);
                            }
                            y[(size_t) t * (size_t) y_stride + (size_t) row0]     = s0;
                            y[(size_t) t * (size_t) y_stride + (size_t) row0 + 1] = s1;
                        }
                    }
                });
        });
        return;
    }

    const size_t gx = (size_t) ((n_out + 15) / 16);
    q.submit([&](sycl::handler & cgh) {
        cgh.parallel_for<nc_sycl_k_gemv_q8_tn<TB, RELU2>>(
            make_range3(gx, 1u, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT),
                                        sycl::device_has(sycl::aspect::fp16)]] {
                const int tid = (int) ndi.get_local_id(2);
                const int sgi = tid >> 4;
                const int ln  = tid & 15;
                const int row = (int) ndi.get_group(2) * 16 + sgi;
                if (row >= n_out) { return; }
                const sycl::sub_group sg = ndi.get_sub_group();
                const sycl::int4 * rq0 = Wq4 + (size_t) row * (size_t) (nb * 2);
                const uint16_t *   rd0 = Wd + (size_t) row * (size_t) nb;
                const int blk_off = ln >> 1;
                const int half_b  = ln & 1;
                float acc[TB];
                #pragma unroll
                for (int t = 0; t < TB; ++t) { acc[t] = 0.0f; }

                if (x_aligned) {
                    const int x_str4 = x_stride >> 2;
                    const sycl::float4 * xf4 = reinterpret_cast<const sycl::float4 *>(x);
                    for (int b = 0; b < nb; b += 8) {
                        const int bi = b + blk_off;
                        if (bi < nb) {
                            const float dw = static_cast<float>(sycl::bit_cast<sycl::half>(rd0[bi]));
                            const sycl::int4 w4 = rq0[(size_t) bi * 2u + (size_t) half_b];
                            const size_t x4_base = (size_t) bi * 8u + (size_t) half_b * 4u;
                            #pragma unroll
                            for (int t = 0; t < TB; ++t) {
                                const size_t off = (size_t) t * (size_t) x_str4 + x4_base;
                                float p = nc_q8_dot4_f32_sycl(w4.x(), xf4[off + 0u]);
                                p      += nc_q8_dot4_f32_sycl(w4.y(), xf4[off + 1u]);
                                p      += nc_q8_dot4_f32_sycl(w4.z(), xf4[off + 2u]);
                                p      += nc_q8_dot4_f32_sycl(w4.w(), xf4[off + 3u]);
                                acc[t]  = sycl::fma(dw, p, acc[t]);
                            }
                        }
                    }
                } else {
                    for (int b = 0; b < nb; b += 8) {
                        const int bi = b + blk_off;
                        if (bi < nb) {
                            const float dw = static_cast<float>(sycl::bit_cast<sycl::half>(rd0[bi]));
                            const sycl::int4 w4 = rq0[(size_t) bi * 2u + (size_t) half_b];
                            const size_t x_col = (size_t) bi * 32u + (size_t) half_b * 16u;
                            #pragma unroll
                            for (int t = 0; t < TB; ++t) {
                                const float * xp = x + (size_t) t * (size_t) x_stride + x_col;
                                float p = nc_q8_dot4_f32_sycl(w4.x(), sycl::float4(xp[0], xp[1], xp[2], xp[3]));
                                p      += nc_q8_dot4_f32_sycl(w4.y(), sycl::float4(xp[4], xp[5], xp[6], xp[7]));
                                p      += nc_q8_dot4_f32_sycl(w4.z(), sycl::float4(xp[8], xp[9], xp[10], xp[11]));
                                p      += nc_q8_dot4_f32_sycl(w4.w(), sycl::float4(xp[12], xp[13], xp[14], xp[15]));
                                acc[t]  = sycl::fma(dw, p, acc[t]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (int t = 0; t < TB; ++t) {
                    float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                    if (ln == 0) {
                        if constexpr (RELU2) { s = nc_sycl_clamped_relu2(s); }
                        y[(size_t) t * (size_t) y_stride + (size_t) row] = s;
                    }
                }
            });
    });
}

template <int TB>
void launch_fp32_gemv_q8_0_multi_tn_impl(sycl::queue & q, const nc_sycl::Q8MultiDesc & desc,
                                         const float * x, int x_stride, int n_in) {
    const int tot = desc.cum_out[desc.n_mats];
    if (tot <= 0) { return; }
    constexpr int NT = 256;
    const int nb = n_in >> 5;
    const bool x_aligned = (((uintptr_t) x & 15u) == 0u) && ((x_stride & 3) == 0);
    bool all_even = (tot >= 1024 && TB <= 4);
    for (int i = 0; all_even && i < desc.n_mats; ++i) {
        if ((desc.n_out[i] & 1) != 0) { all_even = false; }
    }
    if (all_even) {
        const size_t gx = (size_t) ((tot + 31) / 32);
        q.submit([&](sycl::handler & cgh) {
            cgh.parallel_for<nc_sycl_k_gemv_q8_multi_tn_2r<TB>>(
                make_range3(gx, 1u, 1u, (size_t) NT),
                [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT),
                                            sycl::device_has(sycl::aspect::fp16)]] {
                    const int tid   = (int) ndi.get_local_id(2);
                    const int sgi   = tid >> 4;
                    const int ln    = tid & 15;
                    const int grow0 = (int) ndi.get_group(2) * 32 + sgi * 2;
                    if (grow0 >= tot) { return; }
                    int m = 0;
                    while (m + 1 < desc.n_mats && grow0 >= desc.cum_out[m + 1]) { ++m; }
                    const int row0 = grow0 - desc.cum_out[m];
                    const sycl::sub_group sg = ndi.get_sub_group();
                    const sycl::int4 * rq0 = reinterpret_cast<const sycl::int4 *>(desc.Wq[m]) + (size_t) row0 * (size_t) (nb * 2);
                    const sycl::int4 * rq1 = rq0 + (size_t) (nb * 2);
                    const uint16_t *   rd0 = desc.Wd[m] + (size_t) row0 * (size_t) nb;
                    const uint16_t *   rd1 = rd0 + (size_t) nb;
                    const int blk_off = ln >> 1;
                    const int half_b  = ln & 1;
                    float acc0[TB], acc1[TB];
                    #pragma unroll
                    for (int t = 0; t < TB; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

                    if (x_aligned) {
                        const int x_str4 = x_stride >> 2;
                        const sycl::float4 * xf4 = reinterpret_cast<const sycl::float4 *>(x);
                        for (int b = 0; b < nb; b += 8) {
                            const int bi = b + blk_off;
                            if (bi < nb) {
                                const float dw0 = static_cast<float>(sycl::bit_cast<sycl::half>(rd0[bi]));
                                const float dw1 = static_cast<float>(sycl::bit_cast<sycl::half>(rd1[bi]));
                                const size_t wi = (size_t) bi * 2u + (size_t) half_b;
                                const sycl::int4 w0 = rq0[wi];
                                const sycl::int4 w1 = rq1[wi];
                                const size_t x4_base = (size_t) bi * 8u + (size_t) half_b * 4u;
                                #pragma unroll
                                for (int t = 0; t < TB; ++t) {
                                    const size_t off = (size_t) t * (size_t) x_str4 + x4_base;
                                    const sycl::float4 x0 = xf4[off + 0u];
                                    const sycl::float4 x1 = xf4[off + 1u];
                                    const sycl::float4 x2 = xf4[off + 2u];
                                    const sycl::float4 x3 = xf4[off + 3u];
                                    float p0 = nc_q8_dot4_f32_sycl(w0.x(), x0);
                                    p0      += nc_q8_dot4_f32_sycl(w0.y(), x1);
                                    p0      += nc_q8_dot4_f32_sycl(w0.z(), x2);
                                    p0      += nc_q8_dot4_f32_sycl(w0.w(), x3);
                                    acc0[t]  = sycl::fma(dw0, p0, acc0[t]);
                                    float p1 = nc_q8_dot4_f32_sycl(w1.x(), x0);
                                    p1      += nc_q8_dot4_f32_sycl(w1.y(), x1);
                                    p1      += nc_q8_dot4_f32_sycl(w1.z(), x2);
                                    p1      += nc_q8_dot4_f32_sycl(w1.w(), x3);
                                    acc1[t]  = sycl::fma(dw1, p1, acc1[t]);
                                }
                            }
                        }
                    } else {
                        for (int b = 0; b < nb; b += 8) {
                            const int bi = b + blk_off;
                            if (bi < nb) {
                                const float dw0 = static_cast<float>(sycl::bit_cast<sycl::half>(rd0[bi]));
                                const float dw1 = static_cast<float>(sycl::bit_cast<sycl::half>(rd1[bi]));
                                const size_t wi = (size_t) bi * 2u + (size_t) half_b;
                                const sycl::int4 w0 = rq0[wi];
                                const sycl::int4 w1 = rq1[wi];
                                const size_t x_col = (size_t) bi * 32u + (size_t) half_b * 16u;
                                #pragma unroll
                                for (int t = 0; t < TB; ++t) {
                                    const float * xp = x + (size_t) t * (size_t) x_stride + x_col;
                                    const sycl::float4 x0(xp[0], xp[1], xp[2], xp[3]);
                                    const sycl::float4 x1(xp[4], xp[5], xp[6], xp[7]);
                                    const sycl::float4 x2(xp[8], xp[9], xp[10], xp[11]);
                                    const sycl::float4 x3(xp[12], xp[13], xp[14], xp[15]);
                                    float p0 = nc_q8_dot4_f32_sycl(w0.x(), x0);
                                    p0      += nc_q8_dot4_f32_sycl(w0.y(), x1);
                                    p0      += nc_q8_dot4_f32_sycl(w0.z(), x2);
                                    p0      += nc_q8_dot4_f32_sycl(w0.w(), x3);
                                    acc0[t]  = sycl::fma(dw0, p0, acc0[t]);
                                    float p1 = nc_q8_dot4_f32_sycl(w1.x(), x0);
                                    p1      += nc_q8_dot4_f32_sycl(w1.y(), x1);
                                    p1      += nc_q8_dot4_f32_sycl(w1.z(), x2);
                                    p1      += nc_q8_dot4_f32_sycl(w1.w(), x3);
                                    acc1[t]  = sycl::fma(dw1, p1, acc1[t]);
                                }
                            }
                        }
                    }
                    float * ym = desc.y[m];
                    const int ysm = desc.y_stride[m];
                    #pragma unroll
                    for (int t = 0; t < TB; ++t) {
                        const float s0 = sycl::reduce_over_group(sg, acc0[t], sycl::plus<float>());
                        const float s1 = sycl::reduce_over_group(sg, acc1[t], sycl::plus<float>());
                        if (ln == 0) {
                            ym[(size_t) t * (size_t) ysm + (size_t) row0]     = s0;
                            ym[(size_t) t * (size_t) ysm + (size_t) row0 + 1] = s1;
                        }
                    }
                });
        });
        return;
    }

    const size_t gx = (size_t) ((tot + 15) / 16);
    q.submit([&](sycl::handler & cgh) {
        cgh.parallel_for<nc_sycl_k_gemv_q8_multi_tn<TB>>(
            make_range3(gx, 1u, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT),
                                        sycl::device_has(sycl::aspect::fp16)]] {
                const int tid  = (int) ndi.get_local_id(2);
                const int sgi  = tid >> 4;
                const int ln   = tid & 15;
                const int grow = (int) ndi.get_group(2) * 16 + sgi;
                if (grow >= tot) { return; }
                int m = 0;
                while (m + 1 < desc.n_mats && grow >= desc.cum_out[m + 1]) { ++m; }
                const int row = grow - desc.cum_out[m];
                const sycl::sub_group sg = ndi.get_sub_group();
                const sycl::int4 * rq0 = reinterpret_cast<const sycl::int4 *>(desc.Wq[m]) + (size_t) row * (size_t) (nb * 2);
                const uint16_t *   rd0 = desc.Wd[m] + (size_t) row * (size_t) nb;
                const int blk_off = ln >> 1;
                const int half_b  = ln & 1;
                float acc[TB];
                #pragma unroll
                for (int t = 0; t < TB; ++t) { acc[t] = 0.0f; }

                if (x_aligned) {
                    const int x_str4 = x_stride >> 2;
                    const sycl::float4 * xf4 = reinterpret_cast<const sycl::float4 *>(x);
                    for (int b = 0; b < nb; b += 8) {
                        const int bi = b + blk_off;
                        if (bi < nb) {
                            const float dw = static_cast<float>(sycl::bit_cast<sycl::half>(rd0[bi]));
                            const sycl::int4 w4 = rq0[(size_t) bi * 2u + (size_t) half_b];
                            const size_t x4_base = (size_t) bi * 8u + (size_t) half_b * 4u;
                            #pragma unroll
                            for (int t = 0; t < TB; ++t) {
                                const size_t off = (size_t) t * (size_t) x_str4 + x4_base;
                                float p = nc_q8_dot4_f32_sycl(w4.x(), xf4[off + 0u]);
                                p      += nc_q8_dot4_f32_sycl(w4.y(), xf4[off + 1u]);
                                p      += nc_q8_dot4_f32_sycl(w4.z(), xf4[off + 2u]);
                                p      += nc_q8_dot4_f32_sycl(w4.w(), xf4[off + 3u]);
                                acc[t]  = sycl::fma(dw, p, acc[t]);
                            }
                        }
                    }
                } else {
                    for (int b = 0; b < nb; b += 8) {
                        const int bi = b + blk_off;
                        if (bi < nb) {
                            const float dw = static_cast<float>(sycl::bit_cast<sycl::half>(rd0[bi]));
                            const sycl::int4 w4 = rq0[(size_t) bi * 2u + (size_t) half_b];
                            const size_t x_col = (size_t) bi * 32u + (size_t) half_b * 16u;
                            #pragma unroll
                            for (int t = 0; t < TB; ++t) {
                                const float * xp = x + (size_t) t * (size_t) x_stride + x_col;
                                float p = nc_q8_dot4_f32_sycl(w4.x(), sycl::float4(xp[0], xp[1], xp[2], xp[3]));
                                p      += nc_q8_dot4_f32_sycl(w4.y(), sycl::float4(xp[4], xp[5], xp[6], xp[7]));
                                p      += nc_q8_dot4_f32_sycl(w4.z(), sycl::float4(xp[8], xp[9], xp[10], xp[11]));
                                p      += nc_q8_dot4_f32_sycl(w4.w(), sycl::float4(xp[12], xp[13], xp[14], xp[15]));
                                acc[t]  = sycl::fma(dw, p, acc[t]);
                            }
                        }
                    }
                }
                float * ym = desc.y[m];
                const int ysm = desc.y_stride[m];
                #pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                    if (ln == 0) { ym[(size_t) t * (size_t) ysm + (size_t) row] = s; }
                }
            });
    });
}

}  // namespace

namespace nc_sycl {

bool xmx_moe_supported(sycl::queue & q) {
#if defined(NC_SYCL_XMX) && defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
    namespace ex = sycl::ext::oneapi::experimental;
    try {
        sycl::device d = q.get_device();
        if (!d.is_gpu() || !d.has(sycl::aspect::fp16)) {
            return false;
        }
        const ex::architecture a = d.get_info<ex::info::device::architecture>();
        switch (a) {
            case ex::architecture::intel_gpu_bmg_g21:
            case ex::architecture::intel_gpu_bmg_g31:
            case ex::architecture::intel_gpu_lnl_m:
            case ex::architecture::intel_gpu_pvc:
                return true;
            default:
                return false;
        }
    } catch (...) {
        return false;
    }
#else
    (void) q;
    return false;
#endif
}

void launch_xmx_gemm_bf16(sycl::queue & q,
                          const uint16_t * W, const float * x, int x_stride,
                          float * y, int y_stride, int n_out, int n_in, int T, bool relu2) {
#if defined(NC_SYCL_XMX)
    if (T <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if (relu2) { launch_xmx_gemm_bf16_impl<true>(q, W, x, x_stride, y, y_stride, n_out, n_in, T); }
    else       { launch_xmx_gemm_bf16_impl<false>(q, W, x, x_stride, y, y_stride, n_out, n_in, T); }
#else
    (void) q; (void) W; (void) x; (void) x_stride; (void) y; (void) y_stride;
    (void) n_out; (void) n_in; (void) T; (void) relu2;
#endif
}

void launch_xmx_gemm_q8_0(sycl::queue & q,
                          const uint8_t * W_raw, const int32_t * Wq_packed, const uint16_t * Wd_packed,
                          const float * x, int x_stride,
                          float * y, int y_stride, int n_out, int n_in, int T, bool relu2) {
#if defined(NC_SYCL_XMX)
    if (T <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if (relu2) { launch_xmx_gemm_q8_0_impl<true>(q, W_raw, Wq_packed, Wd_packed, x, x_stride, y, y_stride, n_out, n_in, T); }
    else       { launch_xmx_gemm_q8_0_impl<false>(q, W_raw, Wq_packed, Wd_packed, x, x_stride, y, y_stride, n_out, n_in, T); }
#else
    (void) q; (void) W_raw; (void) Wq_packed; (void) Wd_packed; (void) x; (void) x_stride;
    (void) y; (void) y_stride; (void) n_out; (void) n_in; (void) T; (void) relu2;
#endif
}

void launch_fp32_gemv_bf16(sycl::queue & q,
                           const uint16_t * W, const float * x, int x_stride,
                           float * y, int y_stride, int n_out, int n_in, int T, bool relu2) {
    if (T <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if (T == 1) {
        if (relu2) { launch_fp32_gemv_bf16_t1_impl<true>(q, W, x, y, n_out, n_in); }
        else       { launch_fp32_gemv_bf16_t1_impl<false>(q, W, x, y, n_out, n_in); }
        return;
    }
    if (relu2) {
        switch (T) {
            case 2: launch_fp32_gemv_bf16_tn_impl<2, true>(q, W, x, x_stride, y, y_stride, n_out, n_in); break;
            case 3: launch_fp32_gemv_bf16_tn_impl<3, true>(q, W, x, x_stride, y, y_stride, n_out, n_in); break;
            case 4: launch_fp32_gemv_bf16_tn_impl<4, true>(q, W, x, x_stride, y, y_stride, n_out, n_in); break;
            case 5: launch_fp32_gemv_bf16_tn_impl<5, true>(q, W, x, x_stride, y, y_stride, n_out, n_in); break;
            case 6: launch_fp32_gemv_bf16_tn_impl<6, true>(q, W, x, x_stride, y, y_stride, n_out, n_in); break;
            case 7: launch_fp32_gemv_bf16_tn_impl<7, true>(q, W, x, x_stride, y, y_stride, n_out, n_in); break;
            default: launch_fp32_gemv_bf16_tn_impl<8, true>(q, W, x, x_stride, y, y_stride, n_out, n_in); break;
        }
    } else {
        switch (T) {
            case 2: launch_fp32_gemv_bf16_tn_impl<2, false>(q, W, x, x_stride, y, y_stride, n_out, n_in); break;
            case 3: launch_fp32_gemv_bf16_tn_impl<3, false>(q, W, x, x_stride, y, y_stride, n_out, n_in); break;
            case 4: launch_fp32_gemv_bf16_tn_impl<4, false>(q, W, x, x_stride, y, y_stride, n_out, n_in); break;
            case 5: launch_fp32_gemv_bf16_tn_impl<5, false>(q, W, x, x_stride, y, y_stride, n_out, n_in); break;
            case 6: launch_fp32_gemv_bf16_tn_impl<6, false>(q, W, x, x_stride, y, y_stride, n_out, n_in); break;
            case 7: launch_fp32_gemv_bf16_tn_impl<7, false>(q, W, x, x_stride, y, y_stride, n_out, n_in); break;
            default: launch_fp32_gemv_bf16_tn_impl<8, false>(q, W, x, x_stride, y, y_stride, n_out, n_in); break;
        }
    }
}

void launch_fp32_gemv_bf16_multi(sycl::queue & q,
                                 const Bf16MultiDesc & desc, const float * x, int x_stride,
                                 int n_in, int T) {
    const int tot = desc.cum_out[desc.n_mats];
    if (T <= 0 || tot <= 0 || n_in <= 0) { return; }
    if (T == 1) {
        constexpr int NT = 256;  // 16 SGs x 2 rows = 32 rows/WG (caller ensures all n_out[m] even)
        const int n_u4 = n_in >> 3;
        const size_t gx = (size_t) ((tot + 31) / 32);
        const bool x_aligned = (((uintptr_t) x & 15u) == 0u);
        q.submit([&](sycl::handler & cgh) {
            cgh.parallel_for<nc_sycl_k_gemv_bf16_multi_t1>(
                make_range3(gx, 1u, 1u, (size_t) NT),
                [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT)]] {
                    const int tid   = (int) ndi.get_local_id(2);
                    const int sgi   = tid >> 4;
                    const int ln    = tid & 15;
                    const int grow0 = (int) ndi.get_group(2) * 32 + sgi * 2;
                    if (grow0 >= tot) { return; }
                    int m = 0;
                    while (m + 1 < desc.n_mats && grow0 >= desc.cum_out[m + 1]) { ++m; }
                    const int row0 = grow0 - desc.cum_out[m];
                    const sycl::sub_group sg = ndi.get_sub_group();
                    const sycl::uint4 * r0 = reinterpret_cast<const sycl::uint4 *>(desc.W[m] + (size_t) row0 * (size_t) n_in);
                    const sycl::uint4 * r1 = reinterpret_cast<const sycl::uint4 *>(desc.W[m] + (size_t) (row0 + 1) * (size_t) n_in);
                    float acc0 = 0.0f, acc1 = 0.0f;
                    if (x_aligned) {
                        const sycl::float4 * xf4 = reinterpret_cast<const sycl::float4 *>(x);
                        for (int k8 = ln; k8 < n_u4; k8 += 16) {
                            const sycl::float4 x0 = xf4[(size_t) k8 * 2u + 0u];
                            const sycl::float4 x1 = xf4[(size_t) k8 * 2u + 1u];
                            acc0 = nc_bf16_u4_dot_f32(r0[k8], x0, x1, acc0);
                            acc1 = nc_bf16_u4_dot_f32(r1[k8], x0, x1, acc1);
                        }
                    } else {
                        for (int k8 = ln; k8 < n_u4; k8 += 16) {
                            const float * xp = x + (size_t) k8 * 8u;
                            const sycl::float4 x0(xp[0], xp[1], xp[2], xp[3]);
                            const sycl::float4 x1(xp[4], xp[5], xp[6], xp[7]);
                            acc0 = nc_bf16_u4_dot_f32(r0[k8], x0, x1, acc0);
                            acc1 = nc_bf16_u4_dot_f32(r1[k8], x0, x1, acc1);
                        }
                    }
                    const float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
                    const float s1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
                    if (ln == 0) {
                        desc.y[m][row0]     = s0;
                        desc.y[m][row0 + 1] = s1;
                    }
                });
        });
        return;
    }
    switch (T) {
        case 2: launch_fp32_gemv_bf16_multi_tn_impl<2>(q, desc, x, x_stride, n_in); break;
        case 3: launch_fp32_gemv_bf16_multi_tn_impl<3>(q, desc, x, x_stride, n_in); break;
        case 4: launch_fp32_gemv_bf16_multi_tn_impl<4>(q, desc, x, x_stride, n_in); break;
        case 5: launch_fp32_gemv_bf16_multi_tn_impl<5>(q, desc, x, x_stride, n_in); break;
        case 6: launch_fp32_gemv_bf16_multi_tn_impl<6>(q, desc, x, x_stride, n_in); break;
        case 7: launch_fp32_gemv_bf16_multi_tn_impl<7>(q, desc, x, x_stride, n_in); break;
        default: launch_fp32_gemv_bf16_multi_tn_impl<8>(q, desc, x, x_stride, n_in); break;
    }
}

void launch_fp32_gemv_q8_0(sycl::queue & q,
                           const int32_t * Wq, const uint16_t * Wd,
                           const float * x, int x_stride,
                           float * y, int y_stride, int n_out, int n_in, int T, bool relu2) {
    if (T <= 0 || n_out <= 0 || n_in <= 0) { return; }
    if (T == 1) {
        if (relu2) { launch_fp32_gemv_q8_0_t1_impl<true>(q, Wq, Wd, x, y, n_out, n_in); }
        else       { launch_fp32_gemv_q8_0_t1_impl<false>(q, Wq, Wd, x, y, n_out, n_in); }
        return;
    }
    if (relu2) {
        switch (T) {
            case 2: launch_fp32_gemv_q8_0_tn_impl<2, true>(q, Wq, Wd, x, x_stride, y, y_stride, n_out, n_in); break;
            case 3: launch_fp32_gemv_q8_0_tn_impl<3, true>(q, Wq, Wd, x, x_stride, y, y_stride, n_out, n_in); break;
            case 4: launch_fp32_gemv_q8_0_tn_impl<4, true>(q, Wq, Wd, x, x_stride, y, y_stride, n_out, n_in); break;
            case 5: launch_fp32_gemv_q8_0_tn_impl<5, true>(q, Wq, Wd, x, x_stride, y, y_stride, n_out, n_in); break;
            case 6: launch_fp32_gemv_q8_0_tn_impl<6, true>(q, Wq, Wd, x, x_stride, y, y_stride, n_out, n_in); break;
            case 7: launch_fp32_gemv_q8_0_tn_impl<7, true>(q, Wq, Wd, x, x_stride, y, y_stride, n_out, n_in); break;
            default: launch_fp32_gemv_q8_0_tn_impl<8, true>(q, Wq, Wd, x, x_stride, y, y_stride, n_out, n_in); break;
        }
    } else {
        switch (T) {
            case 2: launch_fp32_gemv_q8_0_tn_impl<2, false>(q, Wq, Wd, x, x_stride, y, y_stride, n_out, n_in); break;
            case 3: launch_fp32_gemv_q8_0_tn_impl<3, false>(q, Wq, Wd, x, x_stride, y, y_stride, n_out, n_in); break;
            case 4: launch_fp32_gemv_q8_0_tn_impl<4, false>(q, Wq, Wd, x, x_stride, y, y_stride, n_out, n_in); break;
            case 5: launch_fp32_gemv_q8_0_tn_impl<5, false>(q, Wq, Wd, x, x_stride, y, y_stride, n_out, n_in); break;
            case 6: launch_fp32_gemv_q8_0_tn_impl<6, false>(q, Wq, Wd, x, x_stride, y, y_stride, n_out, n_in); break;
            case 7: launch_fp32_gemv_q8_0_tn_impl<7, false>(q, Wq, Wd, x, x_stride, y, y_stride, n_out, n_in); break;
            default: launch_fp32_gemv_q8_0_tn_impl<8, false>(q, Wq, Wd, x, x_stride, y, y_stride, n_out, n_in); break;
        }
    }
}

void launch_fp32_gemv_q8_0_multi(sycl::queue & q,
                                 const Q8MultiDesc & desc, const float * x, int x_stride,
                                 int n_in, int T) {
    const int tot = desc.cum_out[desc.n_mats];
    if (T <= 0 || tot <= 0 || n_in <= 0) { return; }
    if (T == 1) {
        constexpr int NT = 256;
        const int nb = n_in >> 5;
        const size_t gx = (size_t) ((tot + 31) / 32);
        const bool x_aligned = (((uintptr_t) x & 15u) == 0u);
        q.submit([&](sycl::handler & cgh) {
            cgh.parallel_for<nc_sycl_k_gemv_q8_multi_t1>(
                make_range3(gx, 1u, 1u, (size_t) NT),
                [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT),
                                            sycl::device_has(sycl::aspect::fp16)]] {
                    const int tid   = (int) ndi.get_local_id(2);
                    const int sgi   = tid >> 4;
                    const int ln    = tid & 15;
                    const int grow0 = (int) ndi.get_group(2) * 32 + sgi * 2;
                    if (grow0 >= tot) { return; }
                    int m = 0;
                    while (m + 1 < desc.n_mats && grow0 >= desc.cum_out[m + 1]) { ++m; }
                    const int row0 = grow0 - desc.cum_out[m];
                    const sycl::sub_group sg = ndi.get_sub_group();
                    const sycl::int4 * rq0 = reinterpret_cast<const sycl::int4 *>(desc.Wq[m]) + (size_t) row0 * (size_t) (nb * 2);
                    const sycl::int4 * rq1 = rq0 + (size_t) (nb * 2);
                    const uint16_t *   rd0 = desc.Wd[m] + (size_t) row0 * (size_t) nb;
                    const uint16_t *   rd1 = rd0 + (size_t) nb;
                    const int blk_off = ln >> 1;
                    const int half_b  = ln & 1;
                    float acc0 = 0.0f, acc1 = 0.0f;
                    if (x_aligned) {
                        const sycl::float4 * xf4 = reinterpret_cast<const sycl::float4 *>(x);
                        for (int b = 0; b < nb; b += 8) {
                            const int bi = b + blk_off;
                            if (bi < nb) {
                                const size_t x4 = (size_t) bi * 8u + (size_t) half_b * 4u;
                                const sycl::float4 x0 = xf4[x4 + 0u];
                                const sycl::float4 x1 = xf4[x4 + 1u];
                                const sycl::float4 x2 = xf4[x4 + 2u];
                                const sycl::float4 x3 = xf4[x4 + 3u];
                                const size_t wi = (size_t) bi * 2u + (size_t) half_b;
                                const float dw0 = static_cast<float>(sycl::bit_cast<sycl::half>(rd0[bi]));
                                const sycl::int4 w0 = rq0[wi];
                                float p0 = nc_q8_dot4_f32_sycl(w0.x(), x0);
                                p0      += nc_q8_dot4_f32_sycl(w0.y(), x1);
                                p0      += nc_q8_dot4_f32_sycl(w0.z(), x2);
                                p0      += nc_q8_dot4_f32_sycl(w0.w(), x3);
                                acc0     = sycl::fma(dw0, p0, acc0);
                                const float dw1 = static_cast<float>(sycl::bit_cast<sycl::half>(rd1[bi]));
                                const sycl::int4 w1 = rq1[wi];
                                float p1 = nc_q8_dot4_f32_sycl(w1.x(), x0);
                                p1      += nc_q8_dot4_f32_sycl(w1.y(), x1);
                                p1      += nc_q8_dot4_f32_sycl(w1.z(), x2);
                                p1      += nc_q8_dot4_f32_sycl(w1.w(), x3);
                                acc1     = sycl::fma(dw1, p1, acc1);
                            }
                        }
                    } else {
                        for (int b = 0; b < nb; b += 8) {
                            const int bi = b + blk_off;
                            if (bi < nb) {
                                const float * xp = x + (size_t) bi * 32u + (size_t) half_b * 16u;
                                const sycl::float4 x0(xp[0], xp[1], xp[2], xp[3]);
                                const sycl::float4 x1(xp[4], xp[5], xp[6], xp[7]);
                                const sycl::float4 x2(xp[8], xp[9], xp[10], xp[11]);
                                const sycl::float4 x3(xp[12], xp[13], xp[14], xp[15]);
                                const size_t wi = (size_t) bi * 2u + (size_t) half_b;
                                const float dw0 = static_cast<float>(sycl::bit_cast<sycl::half>(rd0[bi]));
                                const sycl::int4 w0 = rq0[wi];
                                float p0 = nc_q8_dot4_f32_sycl(w0.x(), x0);
                                p0      += nc_q8_dot4_f32_sycl(w0.y(), x1);
                                p0      += nc_q8_dot4_f32_sycl(w0.z(), x2);
                                p0      += nc_q8_dot4_f32_sycl(w0.w(), x3);
                                acc0     = sycl::fma(dw0, p0, acc0);
                                const float dw1 = static_cast<float>(sycl::bit_cast<sycl::half>(rd1[bi]));
                                const sycl::int4 w1 = rq1[wi];
                                float p1 = nc_q8_dot4_f32_sycl(w1.x(), x0);
                                p1      += nc_q8_dot4_f32_sycl(w1.y(), x1);
                                p1      += nc_q8_dot4_f32_sycl(w1.z(), x2);
                                p1      += nc_q8_dot4_f32_sycl(w1.w(), x3);
                                acc1     = sycl::fma(dw1, p1, acc1);
                            }
                        }
                    }
                    const float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
                    const float s1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
                    if (ln == 0) {
                        desc.y[m][row0]     = s0;
                        desc.y[m][row0 + 1] = s1;
                    }
                });
        });
        return;
    }
    switch (T) {
        case 2: launch_fp32_gemv_q8_0_multi_tn_impl<2>(q, desc, x, x_stride, n_in); break;
        case 3: launch_fp32_gemv_q8_0_multi_tn_impl<3>(q, desc, x, x_stride, n_in); break;
        case 4: launch_fp32_gemv_q8_0_multi_tn_impl<4>(q, desc, x, x_stride, n_in); break;
        case 5: launch_fp32_gemv_q8_0_multi_tn_impl<5>(q, desc, x, x_stride, n_in); break;
        case 6: launch_fp32_gemv_q8_0_multi_tn_impl<6>(q, desc, x, x_stride, n_in); break;
        case 7: launch_fp32_gemv_q8_0_multi_tn_impl<7>(q, desc, x, x_stride, n_in); break;
        default: launch_fp32_gemv_q8_0_multi_tn_impl<8>(q, desc, x, x_stride, n_in); break;
    }
}

void launch_xmx_moe_up_grouped(sycl::queue & q,
                               const uint8_t * const * up_ptrs_d,
                               const XmxTile * tiles_d,
                               const int32_t * wave_pairs_d,
                               const void * x16_d,
                               const float * x16_scale_d,
                               void * exp_up16_d,
                               int n_in, int n_out, int k, int n_tiles) {
#if defined(NC_SYCL_XMX)
    if (n_tiles <= 0 || n_out <= 0 || n_in <= 0) { return; }
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using half_t = sycl::half;

    constexpr int NT   = 256;  // 16 sub-groups of 16 -> 4x4 grid of 16x16 tiles (64 rows x 64 tokens)
    constexpr int BM   = 64;
    constexpr int BN   = 64;
    constexpr int WSTR = 36;   // 32 + 4 half padding (8B aligned, bank-conflict-free)
    constexpr int XSTR = 36;
    constexpr size_t kSmWBytes = (size_t) BM * WSTR * sizeof(half_t);  // 4608 B
    constexpr size_t kSmXBytes = (size_t) BN * XSTR * sizeof(half_t);  // 4608 B
    constexpr size_t kMetaOff  = kSmWBytes + kSmXBytes;                // 9216 B (>= 16 * 128 * 4 = 8192 B wb)
    constexpr size_t kLdsBytes = kMetaOff + (size_t) BN * sizeof(int32_t) + (size_t) BN * sizeof(float);  // 9728 B

    const int nb = n_in >> 5;
    const size_t gx = (size_t) ((n_out + BM - 1) / BM);
    const half_t * x16      = reinterpret_cast<const half_t *>(x16_d);
    half_t *       exp_up16 = reinterpret_cast<half_t *>(exp_up16_d);

    q.submit([&](sycl::handler & cgh) {
        lds_acc_t lds(lds_range_bytes(kLdsBytes), cgh);
        cgh.parallel_for<nc_sycl_k_xmx_moe_up>(
            make_range3(gx, (size_t) n_tiles, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT),
                                        sycl::device_has(sycl::aspect::fp16)]] {
                const int row0     = (int) ndi.get_group(2) * BM;
                const int tile_idx = (int) ndi.get_group(1);
                const int tid      = (int) ndi.get_local_id(2);
                const int sgi      = tid >> 4;   // 0..15
                const int ln       = tid & 15;   // 0..15
                const sycl::sub_group sg = ndi.get_sub_group();

                const XmxTile tile = tiles_d[tile_idx];
                const uint8_t * exp_base = up_ptrs_d[tile.u];
                if (!exp_base || tile.m_tile <= 0) { return; }

                unsigned char * raw = lds_raw_ptr(lds);
                half_t *  smW    = reinterpret_cast<half_t *>(raw);
                half_t *  smX    = reinterpret_cast<half_t *>(raw + kSmWBytes);
                int32_t * s_toks = reinterpret_cast<int32_t *>(raw + kMetaOff);
                float *   s_xsc  = reinterpret_cast<float *>(raw + kMetaOff + (size_t) BN * sizeof(int32_t));

                if (tid < BN) {
                    if (tid < tile.m_tile) {
                        const int32_t pair = wave_pairs_d[tile.p0 + tile.n0 + tid];
                        const int32_t tok  = pair / k;
                        s_toks[tid] = tok;
                        s_xsc[tid]  = x16_scale_d[tok] * (1.0f / 64.0f);
                    } else {
                        s_toks[tid] = 0;
                        s_xsc[tid]  = 0.0f;
                    }
                }
                sycl::group_barrier(ndi.get_group());

                const int sg_m = sgi >> 2;  // 0..3 -> 16 rows each
                const int sg_n = sgi & 3;   // 0..3 -> 16 tokens each
                const int y0   = sg_m * 16;
                const int x0   = sg_n * 16;

                mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        fa;
                mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::col_major>       fb;
                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> d0, d1;
                mx::joint_matrix_fill(sg, d0, 0.0f);
                mx::joint_matrix_fill(sg, d1, 0.0f);

                for (int b = 0; b < nb; ++b) {
                    #pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        const int r_loc = sgi * 4 + ri;
                        const int gr    = row0 + r_loc;
                        if (gr < n_out) {
                            const uint8_t * blk = exp_base + ((size_t) gr * (size_t) nb + (size_t) b) * 17u;
                            const float   d  = nc_sycl_e8m0_half(blk[0]) * 64.0f;
                            const uint8_t v  = blk[1 + ln];
                            float v0 = d * nc_sycl_e2m1_x2(v & 15);
                            float v1 = d * nc_sycl_e2m1_x2(v >> 4);
                            v0 = sycl::fmin(sycl::fmax(v0, -65504.0f), 65504.0f);
                            v1 = sycl::fmin(sycl::fmax(v1, -65504.0f), 65504.0f);
                            smW[r_loc * WSTR + ln]      = static_cast<half_t>(v0);
                            smW[r_loc * WSTR + 16 + ln] = static_cast<half_t>(v1);
                        } else {
                            smW[r_loc * WSTR + ln]      = half_t(0.0f);
                            smW[r_loc * WSTR + 16 + ln] = half_t(0.0f);
                        }
                    }
                    #pragma unroll
                    for (int ti = 0; ti < 4; ++ti) {
                        const int t_loc = sgi * 4 + ti;
                        if (t_loc < tile.m_tile) {
                            const half_t * xr = x16 + (size_t) s_toks[t_loc] * (size_t) n_in + (size_t) b * 32u;
                            smX[t_loc * XSTR + ln]      = xr[ln];
                            smX[t_loc * XSTR + 16 + ln] = xr[16 + ln];
                        } else {
                            smX[t_loc * XSTR + ln]      = half_t(0.0f);
                            smX[t_loc * XSTR + 16 + ln] = half_t(0.0f);
                        }
                    }
                    sycl::group_barrier(ndi.get_group());

                    #pragma unroll
                    for (int ks = 0; ks < 32; ks += 16) {
                        mx::joint_matrix_load(sg, fb, nc_lptr(smX + x0 * XSTR + ks), XSTR);
                        mx::joint_matrix_load(sg, fa, nc_lptr(smW + (y0 + 0) * WSTR + ks), WSTR);
                        mx::joint_matrix_mad(sg, d0, fa, fb, d0);
                        mx::joint_matrix_load(sg, fa, nc_lptr(smW + (y0 + 8) * WSTR + ks), WSTR);
                        mx::joint_matrix_mad(sg, d1, fa, fb, d1);
                    }
                    sycl::group_barrier(ndi.get_group());
                }

                float * wb = reinterpret_cast<float *>(raw) + (size_t) sgi * 128u;
                const int r_l  = ln & 7;
                const int c_hi = ln >> 3;
                const int p_base = tile.p0 + tile.n0;

                mx::joint_matrix_store(sg, d0, nc_lptr(wb), 8, mx::layout::col_major);
                sycl::group_barrier(sg);
                {
                    const int gr = row0 + y0 + r_l;
                    if (gr < n_out) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int c_l   = 2 * j + c_hi;
                            const int t_loc = x0 + c_l;
                            if (t_loc < tile.m_tile) {
                                const float v = wb[c_l * 8 + r_l] * s_xsc[t_loc];
                                exp_up16[(size_t) (p_base + t_loc) * (size_t) n_out + (size_t) gr] =
                                    static_cast<half_t>(nc_sycl_clamped_relu2(v));
                            }
                        }
                    }
                }
                sycl::group_barrier(sg);

                mx::joint_matrix_store(sg, d1, nc_lptr(wb), 8, mx::layout::col_major);
                sycl::group_barrier(sg);
                {
                    const int gr = row0 + y0 + 8 + r_l;
                    if (gr < n_out) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int c_l   = 2 * j + c_hi;
                            const int t_loc = x0 + c_l;
                            if (t_loc < tile.m_tile) {
                                const float v = wb[c_l * 8 + r_l] * s_xsc[t_loc];
                                exp_up16[(size_t) (p_base + t_loc) * (size_t) n_out + (size_t) gr] =
                                    static_cast<half_t>(nc_sycl_clamped_relu2(v));
                            }
                        }
                    }
                }
            });
    });
#else
    (void) q; (void) up_ptrs_d; (void) tiles_d; (void) wave_pairs_d;
    (void) x16_d; (void) x16_scale_d; (void) exp_up16_d;
    (void) n_in; (void) n_out; (void) k; (void) n_tiles;
#endif
}

void launch_xmx_moe_down_grouped(sycl::queue & q,
                                 const uint8_t * const * dn_ptrs_d,
                                 const XmxTile * tiles_d,
                                 const int32_t * wave_pairs_d,
                                 const float * router_wts_d,
                                 const void * exp_up16_d,
                                 float * buf_a_d,
                                 int n_in, int n_out, int n_tiles) {
#if defined(NC_SYCL_XMX)
    if (n_tiles <= 0 || n_out <= 0 || n_in <= 0) { return; }
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using half_t = sycl::half;

    constexpr int NT   = 256;
    constexpr int BM   = 64;
    constexpr int BN   = 64;
    constexpr int WSTR = 36;
    constexpr int XSTR = 36;
    constexpr size_t kSmWBytes = (size_t) BM * WSTR * sizeof(half_t);
    constexpr size_t kSmXBytes = (size_t) BN * XSTR * sizeof(half_t);
    constexpr size_t kMetaOff  = kSmWBytes + kSmXBytes;
    constexpr size_t kLdsBytes = kMetaOff + (size_t) BN * sizeof(int32_t) + (size_t) BN * sizeof(float);

    const int nb = n_in >> 5;
    const size_t gx = (size_t) ((n_out + BM - 1) / BM);
    const half_t * exp_up16 = reinterpret_cast<const half_t *>(exp_up16_d);

    q.submit([&](sycl::handler & cgh) {
        lds_acc_t lds(lds_range_bytes(kLdsBytes), cgh);
        cgh.parallel_for<nc_sycl_k_xmx_moe_dn>(
            make_range3(gx, (size_t) n_tiles, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT),
                                        sycl::device_has(sycl::aspect::fp16)]] {
                const int row0     = (int) ndi.get_group(2) * BM;
                const int tile_idx = (int) ndi.get_group(1);
                const int tid      = (int) ndi.get_local_id(2);
                const int sgi      = tid >> 4;
                const int ln       = tid & 15;
                const sycl::sub_group sg = ndi.get_sub_group();

                const XmxTile tile = tiles_d[tile_idx];
                const uint8_t * exp_base = dn_ptrs_d[tile.u];
                if (!exp_base || tile.m_tile <= 0) { return; }

                unsigned char * raw = lds_raw_ptr(lds);
                half_t *  smW     = reinterpret_cast<half_t *>(raw);
                half_t *  smX     = reinterpret_cast<half_t *>(raw + kSmWBytes);
                int32_t * s_pairs = reinterpret_cast<int32_t *>(raw + kMetaOff);
                float *   s_wts   = reinterpret_cast<float *>(raw + kMetaOff + (size_t) BN * sizeof(int32_t));

                const int p_base = tile.p0 + tile.n0;
                if (tid < BN) {
                    if (tid < tile.m_tile) {
                        const int32_t pair = wave_pairs_d[p_base + tid];
                        s_pairs[tid] = pair;
                        s_wts[tid]   = router_wts_d[pair] * (1.0f / 64.0f);
                    } else {
                        s_pairs[tid] = 0;
                        s_wts[tid]   = 0.0f;
                    }
                }
                sycl::group_barrier(ndi.get_group());

                const int sg_m = sgi >> 2;
                const int sg_n = sgi & 3;
                const int y0   = sg_m * 16;
                const int x0   = sg_n * 16;

                mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        fa;
                mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::col_major>       fb;
                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> d0, d1;
                mx::joint_matrix_fill(sg, d0, 0.0f);
                mx::joint_matrix_fill(sg, d1, 0.0f);

                for (int b = 0; b < nb; ++b) {
                    #pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        const int r_loc = sgi * 4 + ri;
                        const int gr    = row0 + r_loc;
                        if (gr < n_out) {
                            const uint8_t * blk = exp_base + ((size_t) gr * (size_t) nb + (size_t) b) * 17u;
                            const float   d  = nc_sycl_e8m0_half(blk[0]) * 64.0f;
                            const uint8_t v  = blk[1 + ln];
                            float v0 = d * nc_sycl_e2m1_x2(v & 15);
                            float v1 = d * nc_sycl_e2m1_x2(v >> 4);
                            v0 = sycl::fmin(sycl::fmax(v0, -65504.0f), 65504.0f);
                            v1 = sycl::fmin(sycl::fmax(v1, -65504.0f), 65504.0f);
                            smW[r_loc * WSTR + ln]      = static_cast<half_t>(v0);
                            smW[r_loc * WSTR + 16 + ln] = static_cast<half_t>(v1);
                        } else {
                            smW[r_loc * WSTR + ln]      = half_t(0.0f);
                            smW[r_loc * WSTR + 16 + ln] = half_t(0.0f);
                        }
                    }
                    #pragma unroll
                    for (int ti = 0; ti < 4; ++ti) {
                        const int t_loc = sgi * 4 + ti;
                        if (t_loc < tile.m_tile) {
                            const half_t * xr = exp_up16 + (size_t) (p_base + t_loc) * (size_t) n_in + (size_t) b * 32u;
                            smX[t_loc * XSTR + ln]      = xr[ln];
                            smX[t_loc * XSTR + 16 + ln] = xr[16 + ln];
                        } else {
                            smX[t_loc * XSTR + ln]      = half_t(0.0f);
                            smX[t_loc * XSTR + 16 + ln] = half_t(0.0f);
                        }
                    }
                    sycl::group_barrier(ndi.get_group());

                    #pragma unroll
                    for (int ks = 0; ks < 32; ks += 16) {
                        mx::joint_matrix_load(sg, fb, nc_lptr(smX + x0 * XSTR + ks), XSTR);
                        mx::joint_matrix_load(sg, fa, nc_lptr(smW + (y0 + 0) * WSTR + ks), WSTR);
                        mx::joint_matrix_mad(sg, d0, fa, fb, d0);
                        mx::joint_matrix_load(sg, fa, nc_lptr(smW + (y0 + 8) * WSTR + ks), WSTR);
                        mx::joint_matrix_mad(sg, d1, fa, fb, d1);
                    }
                    sycl::group_barrier(ndi.get_group());
                }

                float * wb = reinterpret_cast<float *>(raw) + (size_t) sgi * 128u;
                const int r_l  = ln & 7;
                const int c_hi = ln >> 3;

                mx::joint_matrix_store(sg, d0, nc_lptr(wb), 8, mx::layout::col_major);
                sycl::group_barrier(sg);
                {
                    const int gr = row0 + y0 + r_l;
                    if (gr < n_out) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int c_l   = 2 * j + c_hi;
                            const int t_loc = x0 + c_l;
                            if (t_loc < tile.m_tile) {
                                buf_a_d[(size_t) s_pairs[t_loc] * (size_t) n_out + (size_t) gr] =
                                    wb[c_l * 8 + r_l] * s_wts[t_loc];
                            }
                        }
                    }
                }
                sycl::group_barrier(sg);

                mx::joint_matrix_store(sg, d1, nc_lptr(wb), 8, mx::layout::col_major);
                sycl::group_barrier(sg);
                {
                    const int gr = row0 + y0 + 8 + r_l;
                    if (gr < n_out) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int c_l   = 2 * j + c_hi;
                            const int t_loc = x0 + c_l;
                            if (t_loc < tile.m_tile) {
                                buf_a_d[(size_t) s_pairs[t_loc] * (size_t) n_out + (size_t) gr] =
                                    wb[c_l * 8 + r_l] * s_wts[t_loc];
                            }
                        }
                    }
                }
            });
    });
#else
    (void) q; (void) dn_ptrs_d; (void) tiles_d; (void) wave_pairs_d;
    (void) router_wts_d; (void) exp_up16_d; (void) buf_a_d;
    (void) n_in; (void) n_out; (void) n_tiles;
#endif
}

// --- Portable SG=16 native FP32 FMA MXFP4 decode & small-batch (T=1..8 MTP) kernels ---

void launch_fp32_moe_up_t1(sycl::queue & q,
                           const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                           int n_in, int n_out, const int32_t * ids_d, int k,
                           const float * x_d, float * y_d) {
    if (k <= 0 || n_out <= 0 || n_in <= 0) { return; }
    constexpr int NT = 256;
    const int nb = n_in >> 5;
    const size_t gx = (size_t) ((n_out + 15) / 16);
    const bool use_slm = (n_in <= 4096);
    const size_t slm_bytes = use_slm ? ((size_t) n_in * sizeof(float)) : 16u;

    q.submit([&](sycl::handler & cgh) {
        lds_acc_t lds(lds_range_bytes(slm_bytes), cgh);
        cgh.parallel_for<nc_sycl_k_fp32_moe_up_t1>(
            make_range3(gx, (size_t) k, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT)]] {
                const int tid  = (int) ndi.get_local_id(2);
                const int sgi  = tid >> 4;
                const int ln   = tid & 15;
                const int slot = (int) ndi.get_group(1);
                const int row  = (int) ndi.get_group(2) * 16 + sgi;
                const sycl::sub_group sg = ndi.get_sub_group();

                const int32_t eid = ids_d[slot];
                const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
                if (!exp_base) { return; }

                float * sx = use_slm ? reinterpret_cast<float *>(lds_raw_ptr(lds)) : nullptr;
                if (use_slm) {
                    for (int i = tid; i < n_in; i += NT) { sx[i] = x_d[i]; }
                    sycl::group_barrier(ndi.get_group());
                }
                if (row >= n_out) { return; }

                const uint8_t * r = exp_base + (size_t) row * (size_t) nb * 17u;
                float acc = 0.0f;
                if (use_slm) {
                    for (int b = 0; b < nb; ++b) {
                        const uint8_t * blk = r + (size_t) b * 17u;
                        const float   d = nc_sycl_e8m0_half(blk[0]);
                        const uint8_t v = blk[1 + ln];
                        const int base = b * 32 + ln;
                        acc += (d * nc_sycl_e2m1_x2(v & 15)) * sx[base] +
                               (d * nc_sycl_e2m1_x2(v >> 4)) * sx[base + 16];
                    }
                } else {
                    for (int b = 0; b < nb; ++b) {
                        const uint8_t * blk = r + (size_t) b * 17u;
                        const float   d = nc_sycl_e8m0_half(blk[0]);
                        const uint8_t v = blk[1 + ln];
                        const int base = b * 32 + ln;
                        acc += (d * nc_sycl_e2m1_x2(v & 15)) * x_d[base] +
                               (d * nc_sycl_e2m1_x2(v >> 4)) * x_d[base + 16];
                    }
                }
                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (ln == 0) {
                    y_d[(size_t) slot * (size_t) n_out + (size_t) row] = nc_sycl_clamped_relu2(sum);
                }
            });
    });
}

void launch_fp32_moe_down_t1(sycl::queue & q,
                             const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                             int n_in, int n_out, const int32_t * ids_d, const float * wts_d, int k,
                             const float * xup_d, float * slot_out_d) {
    if (k <= 0 || n_out <= 0 || n_in <= 0) { return; }
    constexpr int NT = 256;
    const int nb = n_in >> 5;
    const size_t gx = (size_t) ((n_out + 15) / 16);
    const bool use_slm = (n_in <= 4096);
    const size_t slm_bytes = use_slm ? ((size_t) n_in * sizeof(float)) : 16u;

    q.submit([&](sycl::handler & cgh) {
        lds_acc_t lds(lds_range_bytes(slm_bytes), cgh);
        cgh.parallel_for<nc_sycl_k_fp32_moe_dn_t1>(
            make_range3(gx, (size_t) k, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT)]] {
                const int tid  = (int) ndi.get_local_id(2);
                const int sgi  = tid >> 4;
                const int ln   = tid & 15;
                const int slot = (int) ndi.get_group(1);
                const int row  = (int) ndi.get_group(2) * 16 + sgi;
                const sycl::sub_group sg = ndi.get_sub_group();

                const int32_t eid = ids_d[slot];
                const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
                if (!exp_base) { return; }

                const float * x_slot = xup_d + (size_t) slot * (size_t) n_in;
                float * sx = use_slm ? reinterpret_cast<float *>(lds_raw_ptr(lds)) : nullptr;
                if (use_slm) {
                    for (int i = tid; i < n_in; i += NT) { sx[i] = x_slot[i]; }
                    sycl::group_barrier(ndi.get_group());
                }
                if (row >= n_out) { return; }

                const float wt = wts_d[slot];
                const uint8_t * r = exp_base + (size_t) row * (size_t) nb * 17u;
                float acc = 0.0f;
                if (use_slm) {
                    for (int b = 0; b < nb; ++b) {
                        const uint8_t * blk = r + (size_t) b * 17u;
                        const float   d = nc_sycl_e8m0_half(blk[0]);
                        const uint8_t v = blk[1 + ln];
                        const int base = b * 32 + ln;
                        acc += (d * nc_sycl_e2m1_x2(v & 15)) * sx[base] +
                               (d * nc_sycl_e2m1_x2(v >> 4)) * sx[base + 16];
                    }
                } else {
                    for (int b = 0; b < nb; ++b) {
                        const uint8_t * blk = r + (size_t) b * 17u;
                        const float   d = nc_sycl_e8m0_half(blk[0]);
                        const uint8_t v = blk[1 + ln];
                        const int base = b * 32 + ln;
                        acc += (d * nc_sycl_e2m1_x2(v & 15)) * x_slot[base] +
                               (d * nc_sycl_e2m1_x2(v >> 4)) * x_slot[base + 16];
                    }
                }
                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (ln == 0) {
                    slot_out_d[(size_t) slot * (size_t) n_out + (size_t) row] = sum * wt;
                }
            });
    });
}

void launch_fp32_moe_up_grouped(sycl::queue & q,
                                const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                int n_in, int n_out, int k,
                                const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                const float * x_d, float * y_d, bool compact_up) {
    if (max_u <= 0 || n_out <= 0 || n_in <= 0) { return; }
    constexpr int NT = 256;
    constexpr int MB = 4;
    const int nb = n_in >> 5;
    const size_t gx = (size_t) ((n_out + 15) / 16);
    const bool use_slm = (n_in <= 2048);
    const size_t slm_bytes = use_slm ? ((size_t) MB * (size_t) n_in * sizeof(float)) : 16u;

    q.submit([&](sycl::handler & cgh) {
        lds_acc_t lds(lds_range_bytes(slm_bytes), cgh);
        cgh.parallel_for<nc_sycl_k_fp32_moe_up_grp>(
            make_range3(gx, (size_t) max_u, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT)]] {
                const int u = (int) ndi.get_group(1);
                if (u >= n_uniq_d[0]) { return; }
                const int32_t eid = uniq_eids_d[u];
                const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
                if (!exp_base) { return; }

                const int p0 = exp_off_d[u];
                const int m  = exp_off_d[u + 1] - p0;
                if (m <= 0) { return; }

                const int tid = (int) ndi.get_local_id(2);
                const int sgi = tid >> 4;
                const int ln  = tid & 15;
                const int row = (int) ndi.get_group(2) * 16 + sgi;
                const sycl::sub_group sg = ndi.get_sub_group();

                float * sx = use_slm ? reinterpret_cast<float *>(lds_raw_ptr(lds)) : nullptr;
                const uint8_t * r = (row < n_out) ? (exp_base + (size_t) row * (size_t) nb * 17u) : nullptr;

                for (int j0 = 0; j0 < m; j0 += MB) {
                    const int c = (m - j0 < MB) ? (m - j0) : MB;
                    int32_t pairs[MB];
                    const float * xptrs[MB];
                    for (int jj = 0; jj < c; ++jj) {
                        pairs[jj] = sorted_pairs_d[p0 + j0 + jj];
                        xptrs[jj] = x_d + (size_t) (pairs[jj] / k) * (size_t) n_in;
                    }
                    if (use_slm) {
                        for (int jj = 0; jj < c; ++jj) {
                            float * dst = sx + (size_t) jj * (size_t) n_in;
                            const float * src = xptrs[jj];
                            for (int i = tid; i < n_in; i += NT) { dst[i] = src[i]; }
                        }
                        sycl::group_barrier(ndi.get_group());
                    }

                    if (r != nullptr) {
                        float acc[MB] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int b = 0; b < nb; ++b) {
                            const uint8_t * blk = r + (size_t) b * 17u;
                            const float   d  = nc_sycl_e8m0_half(blk[0]);
                            const uint8_t v  = blk[1 + ln];
                            const float   w0 = d * nc_sycl_e2m1_x2(v & 15);
                            const float   w1 = d * nc_sycl_e2m1_x2(v >> 4);
                            const int base   = b * 32 + ln;
                            if (use_slm) {
                                #pragma unroll
                                for (int jj = 0; jj < MB; ++jj) {
                                    if (jj < c) {
                                        const float * xs = sx + (size_t) jj * (size_t) n_in;
                                        acc[jj] += w0 * xs[base] + w1 * xs[base + 16];
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (int jj = 0; jj < MB; ++jj) {
                                    if (jj < c) {
                                        const float * xs = xptrs[jj];
                                        acc[jj] += w0 * xs[base] + w1 * xs[base + 16];
                                    }
                                }
                            }
                        }
                        #pragma unroll
                        for (int jj = 0; jj < MB; ++jj) {
                            if (jj < c) {
                                const float sum = sycl::reduce_over_group(sg, acc[jj], sycl::plus<float>());
                                if (ln == 0) {
                                    const size_t out_idx = compact_up ? (size_t) (p0 + j0 + jj) : (size_t) pairs[jj];
                                    y_d[out_idx * (size_t) n_out + (size_t) row] = nc_sycl_clamped_relu2(sum);
                                }
                            }
                        }
                    }
                    if (use_slm && j0 + MB < m) {
                        sycl::group_barrier(ndi.get_group());
                    }
                }
            });
    });
}

void launch_fp32_moe_down_grouped(sycl::queue & q,
                                  const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                  int n_in, int n_out,
                                  const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                  const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                  const float * wts_d, const float * xup_d, float * slot_out_d,
                                  bool compact_up) {
    if (max_u <= 0 || n_out <= 0 || n_in <= 0) { return; }
    constexpr int NT = 256;
    constexpr int MB = 2;
    const int nb = n_in >> 5;
    const size_t gx = (size_t) ((n_out + 15) / 16);
    const bool use_slm = (n_in <= 4096);
    const size_t slm_bytes = use_slm ? ((size_t) MB * (size_t) n_in * sizeof(float)) : 16u;

    q.submit([&](sycl::handler & cgh) {
        lds_acc_t lds(lds_range_bytes(slm_bytes), cgh);
        cgh.parallel_for<nc_sycl_k_fp32_moe_dn_grp>(
            make_range3(gx, (size_t) max_u, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT)]] {
                const int u = (int) ndi.get_group(1);
                if (u >= n_uniq_d[0]) { return; }
                const int32_t eid = uniq_eids_d[u];
                const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
                if (!exp_base) { return; }

                const int p0 = exp_off_d[u];
                const int m  = exp_off_d[u + 1] - p0;
                if (m <= 0) { return; }

                const int tid = (int) ndi.get_local_id(2);
                const int sgi = tid >> 4;
                const int ln  = tid & 15;
                const int row = (int) ndi.get_group(2) * 16 + sgi;
                const sycl::sub_group sg = ndi.get_sub_group();

                float * sx = use_slm ? reinterpret_cast<float *>(lds_raw_ptr(lds)) : nullptr;
                const uint8_t * r = (row < n_out) ? (exp_base + (size_t) row * (size_t) nb * 17u) : nullptr;

                for (int j0 = 0; j0 < m; j0 += MB) {
                    const int c = (m - j0 < MB) ? (m - j0) : MB;
                    int32_t pairs[MB];
                    float   wts[MB];
                    const float * xptrs[MB];
                    for (int jj = 0; jj < c; ++jj) {
                        pairs[jj] = sorted_pairs_d[p0 + j0 + jj];
                        wts[jj]   = wts_d[pairs[jj]];
                        const size_t in_idx = compact_up ? (size_t) (p0 + j0 + jj) : (size_t) pairs[jj];
                        xptrs[jj] = xup_d + in_idx * (size_t) n_in;
                    }
                    if (use_slm) {
                        for (int jj = 0; jj < c; ++jj) {
                            float * dst = sx + (size_t) jj * (size_t) n_in;
                            const float * src = xptrs[jj];
                            for (int i = tid; i < n_in; i += NT) { dst[i] = src[i]; }
                        }
                        sycl::group_barrier(ndi.get_group());
                    }

                    if (r != nullptr) {
                        float acc[MB] = {0.0f, 0.0f};
                        for (int b = 0; b < nb; ++b) {
                            const uint8_t * blk = r + (size_t) b * 17u;
                            const float   d  = nc_sycl_e8m0_half(blk[0]);
                            const uint8_t v  = blk[1 + ln];
                            const float   w0 = d * nc_sycl_e2m1_x2(v & 15);
                            const float   w1 = d * nc_sycl_e2m1_x2(v >> 4);
                            const int base   = b * 32 + ln;
                            if (use_slm) {
                                #pragma unroll
                                for (int jj = 0; jj < MB; ++jj) {
                                    if (jj < c) {
                                        const float * xs = sx + (size_t) jj * (size_t) n_in;
                                        acc[jj] += w0 * xs[base] + w1 * xs[base + 16];
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (int jj = 0; jj < MB; ++jj) {
                                    if (jj < c) {
                                        const float * xs = xptrs[jj];
                                        acc[jj] += w0 * xs[base] + w1 * xs[base + 16];
                                    }
                                }
                            }
                        }
                        #pragma unroll
                        for (int jj = 0; jj < MB; ++jj) {
                            if (jj < c) {
                                const float sum = sycl::reduce_over_group(sg, acc[jj], sycl::plus<float>());
                                if (ln == 0) {
                                    slot_out_d[(size_t) pairs[jj] * (size_t) n_out + (size_t) row] = sum * wts[jj];
                                }
                            }
                        }
                    }
                    if (use_slm && j0 + MB < m) {
                        sycl::group_barrier(ndi.get_group());
                    }
                }
            });
    });
}

// ================================================================================================
// Native SYCL IQ MoE kernels: Xe2 XMX grouped prefill + SG=16 FP32 FMA decode (T=1 & T=2..8)
// Covers IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS (Maya-M & Maya-S).
// ================================================================================================

namespace {

inline uint16_t sycl_iq_ld_u16(const uint8_t * p) {
    return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
}

inline uint32_t sycl_iq_ld_u32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

inline float sycl_iq_load_f16(const uint8_t * p) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(sycl_iq_ld_u16(p)));
}

inline uint32_t sycl_iq_ksigns8(uint32_t v) {
    v &= 127u;
    return v | (((uint32_t) sycl::popcount(v) & 1u) << 7);
}

inline int32_t sycl_iq_sgn4(uint32_t g, uint32_t b) {
    const uint32_t lo = (((b & 15u) * 0x10204080u) & 0x80808080u) >> 7;
    return (int32_t) ((g ^ (lo * 255u)) + lo);
}

template <uint32_t TYPE>
struct SyclIqTraits;
template <> struct SyclIqTraits<nc::T_IQ2_XXS> { static constexpr size_t B = 66;  };
template <> struct SyclIqTraits<nc::T_IQ2_XS>  { static constexpr size_t B = 74;  };
template <> struct SyclIqTraits<nc::T_IQ2_S>   { static constexpr size_t B = 82;  };
template <> struct SyclIqTraits<nc::T_IQ3_XXS> { static constexpr size_t B = 98;  };
template <> struct SyclIqTraits<nc::T_IQ3_S>   { static constexpr size_t B = 110; };

template <uint32_t TYPE>
inline void sycl_iq_decode8(const uint8_t * blk, float d_raw, int ib, int l,
                            int32_t & wlo, int32_t & whi, float & db) {
    if constexpr (TYPE == nc::T_IQ2_XXS) {
        const float     d   = d_raw * 0.125f;
        const uint8_t * g   = blk + 2 + 8 * ib;
        const uint32_t  aux = sycl_iq_ld_u32(g + 4);
        db = d * (float) (2 * (int) (aux >> 28) + 1);
        const uint64_t gv  = iq2xxs_grid[g[l]];
        const uint32_t sgn = sycl_iq_ksigns8(aux >> (7 * l));
        wlo = sycl_iq_sgn4((uint32_t) gv, sgn);
        whi = sycl_iq_sgn4((uint32_t) (gv >> 32), sgn >> 4);
    } else if constexpr (TYPE == nc::T_IQ2_XS) {
        const float    d   = d_raw * 0.125f;
        const uint32_t sc  = blk[66 + ib];
        const int      s   = (l & 2) ? (int) (sc >> 4) : (int) (sc & 15u);
        db = d * (float) (2 * s + 1);
        const uint32_t v   = sycl_iq_ld_u16(blk + 2 + 2 * (4 * ib + l));
        const uint64_t gv  = iq2xs_grid[v & 511u];
        const uint32_t sgn = sycl_iq_ksigns8(v >> 9);
        wlo = sycl_iq_sgn4((uint32_t) gv, sgn);
        whi = sycl_iq_sgn4((uint32_t) (gv >> 32), sgn >> 4);
    } else if constexpr (TYPE == nc::T_IQ2_S) {
        const float    d   = d_raw * 0.125f;
        const uint32_t sc  = blk[74 + ib];
        const int      s   = (l & 2) ? (int) (sc >> 4) : (int) (sc & 15u);
        db = d * (float) (2 * s + 1);
        const uint32_t idx = (uint32_t) blk[2 + 4 * ib + l] | (((uint32_t) blk[66 + ib] << (8 - 2 * l)) & 0x300u);
        const uint64_t gv  = iq2s_grid[idx];
        const uint32_t sgn = blk[34 + 4 * ib + l];
        wlo = sycl_iq_sgn4((uint32_t) gv, sgn);
        whi = sycl_iq_sgn4((uint32_t) (gv >> 32), sgn >> 4);
    } else if constexpr (TYPE == nc::T_IQ3_XXS) {
        const float    d   = d_raw * 0.25f;
        const uint32_t aux = sycl_iq_ld_u32(blk + 66 + 4 * ib);
        db = d * (float) (2 * (int) (aux >> 28) + 1);
        const uint32_t sgn = sycl_iq_ksigns8(aux >> (7 * l));
        const uint32_t g0  = iq3xxs_grid[blk[2 + 8 * ib + 2 * l]];
        const uint32_t g1  = iq3xxs_grid[blk[2 + 8 * ib + 2 * l + 1]];
        wlo = sycl_iq_sgn4(g0, sgn);
        whi = sycl_iq_sgn4(g1, sgn >> 4);
    } else if constexpr (TYPE == nc::T_IQ3_S) {
        const uint32_t sc  = blk[106 + (ib >> 1)];
        const int      s   = (ib & 1) ? (int) (sc >> 4) : (int) (sc & 15u);
        db = d_raw * (float) (1 + 2 * s);
        const uint8_t * q   = blk + 2 + 8 * ib;
        const uint32_t  hb  = blk[66 + ib];
        const uint32_t  sgn = blk[74 + 4 * ib + l];
        const uint32_t  g0  = iq3s_grid[(uint32_t) q[2 * l]     | ((hb << (8 - 2 * l)) & 256u)];
        const uint32_t  g1  = iq3s_grid[(uint32_t) q[2 * l + 1] | ((hb << (7 - 2 * l)) & 256u)];
        wlo = sycl_iq_sgn4(g0, sgn);
        whi = sycl_iq_sgn4(g1, sgn >> 4);
    }
}

inline float sycl_iq_dot8_f32(int32_t wlo, int32_t whi, float db, const float * x8) {
    float s = (float) (int8_t) (wlo & 0xff)        * x8[0]
            + (float) (int8_t) ((wlo >> 8) & 0xff) * x8[1]
            + (float) (int8_t) ((wlo >> 16) & 0xff)* x8[2]
            + (float) (int8_t) (wlo >> 24)         * x8[3]
            + (float) (int8_t) (whi & 0xff)        * x8[4]
            + (float) (int8_t) ((whi >> 8) & 0xff) * x8[5]
            + (float) (int8_t) ((whi >> 16) & 0xff)* x8[6]
            + (float) (int8_t) (whi >> 24)         * x8[7];
    return db * s;
}

template <uint32_t TYPE> struct nc_sycl_k_xmx_iq_up {};
template <uint32_t TYPE> struct nc_sycl_k_xmx_iq_dn {};
template <uint32_t TYPE> struct nc_sycl_k_fp32_iq_up_t1 {};
template <uint32_t TYPE> struct nc_sycl_k_fp32_iq_dn_t1 {};
template <uint32_t TYPE> struct nc_sycl_k_fp32_iq_up_grp {};
template <uint32_t TYPE> struct nc_sycl_k_fp32_iq_dn_grp {};

template <uint32_t TYPE>
void launch_xmx_iq_moe_up_impl(sycl::queue & q,
                               const uint8_t * const * up_ptrs_d,
                               const XmxTile * tiles_d,
                               const int32_t * wave_pairs_d,
                               const void * x16_d,
                               const float * x16_scale_d,
                               void * exp_up16_d,
                               int n_in, int n_out, int k, int n_tiles) {
#if defined(NC_SYCL_XMX)
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using half_t = sycl::half;

    constexpr int NT   = 256;
    constexpr int BM   = 64;
    constexpr int BN   = 64;
    constexpr int WSTR = 36;
    constexpr int XSTR = 36;
    constexpr size_t kSmWBytes  = (size_t) BM * WSTR * sizeof(half_t);
    constexpr size_t kSmXBytes  = (size_t) BN * XSTR * sizeof(half_t);
    constexpr size_t kMetaOff   = kSmWBytes + kSmXBytes;
    constexpr size_t kGridOff   = kMetaOff + (size_t) BN * sizeof(int32_t) + (size_t) BN * sizeof(float);
    constexpr size_t kGridBytes = (TYPE == nc::T_IQ3_S) ? (512u * sizeof(uint32_t))
                                : (TYPE == nc::T_IQ3_XXS) ? (256u * sizeof(uint32_t))
                                : 0u;
    constexpr size_t kLdsBytes  = kGridOff + kGridBytes;

    const int nb256 = n_in >> 8;
    const size_t rbytes = (size_t) nb256 * SyclIqTraits<TYPE>::B;
    const size_t gx = (size_t) ((n_out + BM - 1) / BM);
    const half_t * x16      = reinterpret_cast<const half_t *>(x16_d);
    half_t *       exp_up16 = reinterpret_cast<half_t *>(exp_up16_d);

    q.submit([&](sycl::handler & cgh) {
        lds_acc_t lds(lds_range_bytes(kLdsBytes), cgh);
        cgh.parallel_for<nc_sycl_k_xmx_iq_up<TYPE>>(
            make_range3(gx, (size_t) n_tiles, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT),
                                        sycl::device_has(sycl::aspect::fp16)]] {
                const int row0     = (int) ndi.get_group(2) * BM;
                const int tile_idx = (int) ndi.get_group(1);
                const int tid      = (int) ndi.get_local_id(2);
                const int sgi      = tid >> 4;
                const int ln       = tid & 15;
                const sycl::sub_group sg = ndi.get_sub_group();

                const XmxTile tile = tiles_d[tile_idx];
                const uint8_t * exp_base = up_ptrs_d[tile.u];
                if (!exp_base || tile.m_tile <= 0) { return; }

                unsigned char * raw = lds_raw_ptr(lds);
                half_t *  smW    = reinterpret_cast<half_t *>(raw);
                half_t *  smX    = reinterpret_cast<half_t *>(raw + kSmWBytes);
                int32_t * s_toks = reinterpret_cast<int32_t *>(raw + kMetaOff);
                float *   s_xsc  = reinterpret_cast<float *>(raw + kMetaOff + (size_t) BN * sizeof(int32_t));
                uint32_t * smGrid = reinterpret_cast<uint32_t *>(raw + kGridOff);

                if constexpr (TYPE == nc::T_IQ3_S) {
                    smGrid[tid]       = iq3s_grid[tid];
                    smGrid[tid + 256] = iq3s_grid[tid + 256];
                } else if constexpr (TYPE == nc::T_IQ3_XXS) {
                    smGrid[tid]       = iq3xxs_grid[tid];
                }
                if (tid < BN) {
                    if (tid < tile.m_tile) {
                        const int32_t pair = wave_pairs_d[tile.p0 + tile.n0 + tid];
                        const int32_t tok  = pair / k;
                        s_toks[tid] = tok;
                        s_xsc[tid]  = x16_scale_d[tok] * (1.0f / 16.0f);
                    } else {
                        s_toks[tid] = 0;
                        s_xsc[tid]  = 0.0f;
                    }
                }
                sycl::group_barrier(ndi.get_group());

                const int sg_m = sgi >> 2;
                const int sg_n = sgi & 3;
                const int y0   = sg_m * 16;
                const int x0   = sg_n * 16;
                const int w_r0 = tid >> 2;   // 0..63 (1 row per 4 threads!)
                const int w_l  = tid & 3;    // 0..3 (8 elems)
                const int w_gr = row0 + w_r0;
                const bool w_ok = (w_gr < n_out);
                const uint8_t * w_row_base = w_ok ? (exp_base + (size_t) w_gr * rbytes) : nullptr;
                half_t * wd = smW + w_r0 * WSTR + w_l * 8;

                mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        fa;
                mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::col_major>       fb;
                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> d0, d1;
                mx::joint_matrix_fill(sg, d0, 0.0f);
                mx::joint_matrix_fill(sg, d1, 0.0f);

                for (int sb = 0; sb < nb256; ++sb) {
                    const uint8_t * blk = w_ok ? (w_row_base + (size_t) sb * SyclIqTraits<TYPE>::B) : nullptr;
                    const float d_raw = w_ok ? sycl_iq_load_f16(blk) : 0.0f;
                    uint32_t sc_all = 0u, hb_lo = 0u, hb_hi = 0u;
                    if constexpr (TYPE == nc::T_IQ3_S) {
                        if (w_ok) {
                            sc_all = sycl_iq_ld_u32(blk + 106);
                            hb_lo  = sycl_iq_ld_u32(blk + 66);
                            hb_hi  = sycl_iq_ld_u32(blk + 70);
                        }
                    }
                    for (int ib = 0; ib < 8; ++ib) {
                        const int b = sb * 8 + ib;
                        if (w_ok) {
                            int32_t wlo = 0, whi = 0;
                            float   db = 0.0f;
                            if constexpr (TYPE == nc::T_IQ3_S) {
                                const int      s   = (int) ((sc_all >> (4 * ib)) & 15u);
                                db = d_raw * (float) (1 + 2 * s);
                                const uint32_t hb  = ((ib < 4 ? hb_lo : hb_hi) >> (8 * (ib & 3))) & 0xffu;
                                const uint16_t q2  = sycl_iq_ld_u16(blk + 2 + 8 * ib + 2 * w_l);
                                const uint32_t sgn = blk[74 + 4 * ib + w_l];
                                const uint32_t g0  = smGrid[(q2 & 0xffu) | ((hb << (8 - 2 * w_l)) & 256u)];
                                const uint32_t g1  = smGrid[(q2 >> 8)    | ((hb << (7 - 2 * w_l)) & 256u)];
                                wlo = sycl_iq_sgn4(g0, sgn);
                                whi = sycl_iq_sgn4(g1, sgn >> 4);
                            } else if constexpr (TYPE == nc::T_IQ3_XXS) {
                                const float    d   = d_raw * 0.25f;
                                const uint32_t aux = sycl_iq_ld_u32(blk + 66 + 4 * ib);
                                db = d * (float) (2 * (int) (aux >> 28) + 1);
                                const uint32_t sgn = sycl_iq_ksigns8(aux >> (7 * w_l));
                                const uint16_t q2  = sycl_iq_ld_u16(blk + 2 + 8 * ib + 2 * w_l);
                                const uint32_t g0  = smGrid[q2 & 0xffu];
                                const uint32_t g1  = smGrid[q2 >> 8];
                                wlo = sycl_iq_sgn4(g0, sgn);
                                whi = sycl_iq_sgn4(g1, sgn >> 4);
                            } else {
                                sycl_iq_decode8<TYPE>(blk, d_raw, ib, w_l, wlo, whi, db);
                            }
                            const float d16 = db * 16.0f;
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float v0 = sycl::fmin(sycl::fmax(d16 * (float) (int8_t) ((wlo >> (8 * j)) & 0xff), -65504.0f), 65504.0f);
                                const float v1 = sycl::fmin(sycl::fmax(d16 * (float) (int8_t) ((whi >> (8 * j)) & 0xff), -65504.0f), 65504.0f);
                                wd[j]     = static_cast<half_t>(v0);
                                wd[j + 4] = static_cast<half_t>(v1);
                            }
                        } else {
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) { wd[j] = half_t(0.0f); }
                        }
                        #pragma unroll
                        for (int ti = 0; ti < 4; ++ti) {
                            const int t_loc = sgi * 4 + ti;
                            if (t_loc < tile.m_tile) {
                                const half_t * xr = x16 + (size_t) s_toks[t_loc] * (size_t) n_in + (size_t) b * 32u;
                                smX[t_loc * XSTR + ln]      = xr[ln];
                                smX[t_loc * XSTR + 16 + ln] = xr[16 + ln];
                            } else {
                                smX[t_loc * XSTR + ln]      = half_t(0.0f);
                                smX[t_loc * XSTR + 16 + ln] = half_t(0.0f);
                            }
                        }
                        sycl::group_barrier(ndi.get_group());

                        #pragma unroll
                        for (int ks = 0; ks < 32; ks += 16) {
                            mx::joint_matrix_load(sg, fb, nc_lptr(smX + x0 * XSTR + ks), XSTR);
                            mx::joint_matrix_load(sg, fa, nc_lptr(smW + (y0 + 0) * WSTR + ks), WSTR);
                            mx::joint_matrix_mad(sg, d0, fa, fb, d0);
                            mx::joint_matrix_load(sg, fa, nc_lptr(smW + (y0 + 8) * WSTR + ks), WSTR);
                            mx::joint_matrix_mad(sg, d1, fa, fb, d1);
                        }
                        sycl::group_barrier(ndi.get_group());
                    }
                }

                float * wb = reinterpret_cast<float *>(raw) + (size_t) sgi * 128u;
                const int r_l  = ln & 7;
                const int c_hi = ln >> 3;
                const int p_base = tile.p0 + tile.n0;

                mx::joint_matrix_store(sg, d0, nc_lptr(wb), 8, mx::layout::col_major);
                sycl::group_barrier(sg);
                {
                    const int gr = row0 + y0 + r_l;
                    if (gr < n_out) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int c_l   = 2 * j + c_hi;
                            const int t_loc = x0 + c_l;
                            if (t_loc < tile.m_tile) {
                                const float v = wb[c_l * 8 + r_l] * s_xsc[t_loc];
                                exp_up16[(size_t) (p_base + t_loc) * (size_t) n_out + (size_t) gr] =
                                    static_cast<half_t>(nc_sycl_clamped_relu2(v));
                            }
                        }
                    }
                }
                sycl::group_barrier(sg);

                mx::joint_matrix_store(sg, d1, nc_lptr(wb), 8, mx::layout::col_major);
                sycl::group_barrier(sg);
                {
                    const int gr = row0 + y0 + 8 + r_l;
                    if (gr < n_out) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int c_l   = 2 * j + c_hi;
                            const int t_loc = x0 + c_l;
                            if (t_loc < tile.m_tile) {
                                const float v = wb[c_l * 8 + r_l] * s_xsc[t_loc];
                                exp_up16[(size_t) (p_base + t_loc) * (size_t) n_out + (size_t) gr] =
                                    static_cast<half_t>(nc_sycl_clamped_relu2(v));
                            }
                        }
                    }
                }
            });
    });
#else
    (void) q; (void) up_ptrs_d; (void) tiles_d; (void) wave_pairs_d;
    (void) x16_d; (void) x16_scale_d; (void) exp_up16_d;
    (void) n_in; (void) n_out; (void) k; (void) n_tiles;
#endif
}

template <uint32_t TYPE>
void launch_xmx_iq_moe_down_impl(sycl::queue & q,
                                 const uint8_t * const * dn_ptrs_d,
                                 const XmxTile * tiles_d,
                                 const int32_t * wave_pairs_d,
                                 const float * router_wts_d,
                                 const void * exp_up16_d,
                                 float * buf_a_d,
                                 int n_in, int n_out, int n_tiles) {
#if defined(NC_SYCL_XMX)
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using half_t = sycl::half;

    constexpr int NT   = 256;
    constexpr int BM   = 64;
    constexpr int BN   = 64;
    constexpr int WSTR = 36;
    constexpr int XSTR = 36;
    constexpr size_t kSmWBytes  = (size_t) BM * WSTR * sizeof(half_t);
    constexpr size_t kSmXBytes  = (size_t) BN * XSTR * sizeof(half_t);
    constexpr size_t kMetaOff   = kSmWBytes + kSmXBytes;
    constexpr size_t kGridOff   = kMetaOff + (size_t) BN * sizeof(int32_t) + (size_t) BN * sizeof(float);
    constexpr size_t kGridBytes = (TYPE == nc::T_IQ3_S) ? (512u * sizeof(uint32_t))
                                : (TYPE == nc::T_IQ3_XXS) ? (256u * sizeof(uint32_t))
                                : 0u;
    constexpr size_t kLdsBytes  = kGridOff + kGridBytes;

    const int nb256 = n_in >> 8;
    const size_t rbytes = (size_t) nb256 * SyclIqTraits<TYPE>::B;
    const size_t gx = (size_t) ((n_out + BM - 1) / BM);
    const half_t * exp_up16 = reinterpret_cast<const half_t *>(exp_up16_d);

    q.submit([&](sycl::handler & cgh) {
        lds_acc_t lds(lds_range_bytes(kLdsBytes), cgh);
        cgh.parallel_for<nc_sycl_k_xmx_iq_dn<TYPE>>(
            make_range3(gx, (size_t) n_tiles, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT),
                                        sycl::device_has(sycl::aspect::fp16)]] {
                const int row0     = (int) ndi.get_group(2) * BM;
                const int tile_idx = (int) ndi.get_group(1);
                const int tid      = (int) ndi.get_local_id(2);
                const int sgi      = tid >> 4;
                const int ln       = tid & 15;
                const sycl::sub_group sg = ndi.get_sub_group();

                const XmxTile tile = tiles_d[tile_idx];
                const uint8_t * exp_base = dn_ptrs_d[tile.u];
                if (!exp_base || tile.m_tile <= 0) { return; }

                unsigned char * raw = lds_raw_ptr(lds);
                half_t *  smW     = reinterpret_cast<half_t *>(raw);
                half_t *  smX     = reinterpret_cast<half_t *>(raw + kSmWBytes);
                int32_t * s_pairs = reinterpret_cast<int32_t *>(raw + kMetaOff);
                float *   s_wts   = reinterpret_cast<float *>(raw + kMetaOff + (size_t) BN * sizeof(int32_t));
                uint32_t * smGrid = reinterpret_cast<uint32_t *>(raw + kGridOff);

                if constexpr (TYPE == nc::T_IQ3_S) {
                    smGrid[tid]       = iq3s_grid[tid];
                    smGrid[tid + 256] = iq3s_grid[tid + 256];
                } else if constexpr (TYPE == nc::T_IQ3_XXS) {
                    smGrid[tid]       = iq3xxs_grid[tid];
                }
                const int p_base = tile.p0 + tile.n0;
                if (tid < BN) {
                    if (tid < tile.m_tile) {
                        const int32_t pair = wave_pairs_d[p_base + tid];
                        s_pairs[tid] = pair;
                        s_wts[tid]   = router_wts_d[pair] * (1.0f / 16.0f);
                    } else {
                        s_pairs[tid] = 0;
                        s_wts[tid]   = 0.0f;
                    }
                }
                sycl::group_barrier(ndi.get_group());

                const int sg_m = sgi >> 2;
                const int sg_n = sgi & 3;
                const int y0   = sg_m * 16;
                const int x0   = sg_n * 16;
                const int w_r0 = tid >> 2;
                const int w_l  = tid & 3;
                const int w_gr = row0 + w_r0;
                const bool w_ok = (w_gr < n_out);
                const uint8_t * w_row_base = w_ok ? (exp_base + (size_t) w_gr * rbytes) : nullptr;
                half_t * wd = smW + w_r0 * WSTR + w_l * 8;

                mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>        fa;
                mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 16, mx::layout::col_major>       fb;
                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16, mx::layout::dynamic> d0, d1;
                mx::joint_matrix_fill(sg, d0, 0.0f);
                mx::joint_matrix_fill(sg, d1, 0.0f);

                for (int sb = 0; sb < nb256; ++sb) {
                    const uint8_t * blk = w_ok ? (w_row_base + (size_t) sb * SyclIqTraits<TYPE>::B) : nullptr;
                    const float d_raw = w_ok ? sycl_iq_load_f16(blk) : 0.0f;
                    uint32_t sc_all = 0u, hb_lo = 0u, hb_hi = 0u;
                    if constexpr (TYPE == nc::T_IQ3_S) {
                        if (w_ok) {
                            sc_all = sycl_iq_ld_u32(blk + 106);
                            hb_lo  = sycl_iq_ld_u32(blk + 66);
                            hb_hi  = sycl_iq_ld_u32(blk + 70);
                        }
                    }
                    for (int ib = 0; ib < 8; ++ib) {
                        const int b = sb * 8 + ib;
                        if (w_ok) {
                            int32_t wlo = 0, whi = 0;
                            float   db = 0.0f;
                            if constexpr (TYPE == nc::T_IQ3_S) {
                                const int      s   = (int) ((sc_all >> (4 * ib)) & 15u);
                                db = d_raw * (float) (1 + 2 * s);
                                const uint32_t hb  = ((ib < 4 ? hb_lo : hb_hi) >> (8 * (ib & 3))) & 0xffu;
                                const uint16_t q2  = sycl_iq_ld_u16(blk + 2 + 8 * ib + 2 * w_l);
                                const uint32_t sgn = blk[74 + 4 * ib + w_l];
                                const uint32_t g0  = smGrid[(q2 & 0xffu) | ((hb << (8 - 2 * w_l)) & 256u)];
                                const uint32_t g1  = smGrid[(q2 >> 8)    | ((hb << (7 - 2 * w_l)) & 256u)];
                                wlo = sycl_iq_sgn4(g0, sgn);
                                whi = sycl_iq_sgn4(g1, sgn >> 4);
                            } else if constexpr (TYPE == nc::T_IQ3_XXS) {
                                const float    d   = d_raw * 0.25f;
                                const uint32_t aux = sycl_iq_ld_u32(blk + 66 + 4 * ib);
                                db = d * (float) (2 * (int) (aux >> 28) + 1);
                                const uint32_t sgn = sycl_iq_ksigns8(aux >> (7 * w_l));
                                const uint16_t q2  = sycl_iq_ld_u16(blk + 2 + 8 * ib + 2 * w_l);
                                const uint32_t g0  = smGrid[q2 & 0xffu];
                                const uint32_t g1  = smGrid[q2 >> 8];
                                wlo = sycl_iq_sgn4(g0, sgn);
                                whi = sycl_iq_sgn4(g1, sgn >> 4);
                            } else {
                                sycl_iq_decode8<TYPE>(blk, d_raw, ib, w_l, wlo, whi, db);
                            }
                            const float d16 = db * 16.0f;
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float v0 = sycl::fmin(sycl::fmax(d16 * (float) (int8_t) ((wlo >> (8 * j)) & 0xff), -65504.0f), 65504.0f);
                                const float v1 = sycl::fmin(sycl::fmax(d16 * (float) (int8_t) ((whi >> (8 * j)) & 0xff), -65504.0f), 65504.0f);
                                wd[j]     = static_cast<half_t>(v0);
                                wd[j + 4] = static_cast<half_t>(v1);
                            }
                        } else {
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) { wd[j] = half_t(0.0f); }
                        }
                        #pragma unroll
                        for (int ti = 0; ti < 4; ++ti) {
                            const int t_loc = sgi * 4 + ti;
                            if (t_loc < tile.m_tile) {
                                const half_t * xr = exp_up16 + (size_t) (p_base + t_loc) * (size_t) n_in + (size_t) b * 32u;
                                smX[t_loc * XSTR + ln]      = xr[ln];
                                smX[t_loc * XSTR + 16 + ln] = xr[16 + ln];
                            } else {
                                smX[t_loc * XSTR + ln]      = half_t(0.0f);
                                smX[t_loc * XSTR + 16 + ln] = half_t(0.0f);
                            }
                        }
                        sycl::group_barrier(ndi.get_group());

                        #pragma unroll
                        for (int ks = 0; ks < 32; ks += 16) {
                            mx::joint_matrix_load(sg, fb, nc_lptr(smX + x0 * XSTR + ks), XSTR);
                            mx::joint_matrix_load(sg, fa, nc_lptr(smW + (y0 + 0) * WSTR + ks), WSTR);
                            mx::joint_matrix_mad(sg, d0, fa, fb, d0);
                            mx::joint_matrix_load(sg, fa, nc_lptr(smW + (y0 + 8) * WSTR + ks), WSTR);
                            mx::joint_matrix_mad(sg, d1, fa, fb, d1);
                        }
                        sycl::group_barrier(ndi.get_group());
                    }
                }

                float * wb = reinterpret_cast<float *>(raw) + (size_t) sgi * 128u;
                const int r_l  = ln & 7;
                const int c_hi = ln >> 3;

                mx::joint_matrix_store(sg, d0, nc_lptr(wb), 8, mx::layout::col_major);
                sycl::group_barrier(sg);
                {
                    const int gr = row0 + y0 + r_l;
                    if (gr < n_out) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int c_l   = 2 * j + c_hi;
                            const int t_loc = x0 + c_l;
                            if (t_loc < tile.m_tile) {
                                buf_a_d[(size_t) s_pairs[t_loc] * (size_t) n_out + (size_t) gr] =
                                    wb[c_l * 8 + r_l] * s_wts[t_loc];
                            }
                        }
                    }
                }
                sycl::group_barrier(sg);

                mx::joint_matrix_store(sg, d1, nc_lptr(wb), 8, mx::layout::col_major);
                sycl::group_barrier(sg);
                {
                    const int gr = row0 + y0 + 8 + r_l;
                    if (gr < n_out) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int c_l   = 2 * j + c_hi;
                            const int t_loc = x0 + c_l;
                            if (t_loc < tile.m_tile) {
                                buf_a_d[(size_t) s_pairs[t_loc] * (size_t) n_out + (size_t) gr] =
                                    wb[c_l * 8 + r_l] * s_wts[t_loc];
                            }
                        }
                    }
                }
            });
    });
#else
    (void) q; (void) dn_ptrs_d; (void) tiles_d; (void) wave_pairs_d;
    (void) router_wts_d; (void) exp_up16_d; (void) buf_a_d;
    (void) n_in; (void) n_out; (void) n_tiles;
#endif
}

template <uint32_t TYPE>
void launch_fp32_iq_moe_up_t1_impl(sycl::queue & q,
                                   const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                   int n_in, int n_out, const int32_t * ids_d, int k,
                                   const float * x_d, float * y_d) {
    constexpr int NT = 256;
    const int nb256 = n_in >> 8;
    const size_t gx = (size_t) ((n_out + 15) / 16);
    const bool use_slm = (n_in <= 4096);
    const size_t slm_bytes = use_slm ? ((size_t) n_in * sizeof(float)) : 16u;

    q.submit([&](sycl::handler & cgh) {
        lds_acc_t lds(lds_range_bytes(slm_bytes), cgh);
        cgh.parallel_for<nc_sycl_k_fp32_iq_up_t1<TYPE>>(
            make_range3(gx, (size_t) k, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT)]] {
                const int tid  = (int) ndi.get_local_id(2);
                const int sgi  = tid >> 4;
                const int ln   = tid & 15;
                const int slot = (int) ndi.get_group(1);
                const int row  = (int) ndi.get_group(2) * 16 + sgi;
                const sycl::sub_group sg = ndi.get_sub_group();

                const int32_t eid = ids_d[slot];
                const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
                if (!exp_base) { return; }

                float * sx = use_slm ? reinterpret_cast<float *>(lds_raw_ptr(lds)) : nullptr;
                if (use_slm) {
                    for (int i = tid; i < n_in; i += NT) { sx[i] = x_d[i]; }
                    sycl::group_barrier(ndi.get_group());
                }
                if (row >= n_out) { return; }

                const uint8_t * r = exp_base + (size_t) row * (size_t) nb256 * SyclIqTraits<TYPE>::B;
                const int ib = ln >> 1;
                const int l0 = (ln & 1) * 2;
                float acc = 0.0f;
                if (use_slm) {
                    for (int b = 0; b < nb256; ++b) {
                        const uint8_t * blk = r + (size_t) b * SyclIqTraits<TYPE>::B;
                        const float d_raw = sycl::group_broadcast(sg, ln == 0 ? sycl_iq_load_f16(blk) : 0.0f, 0);
                        const float * xb  = sx + (size_t) b * 256u + (size_t) ln * 16u;
                        int32_t wlo = 0, whi = 0;
                        float   db = 0.0f;
                        sycl_iq_decode8<TYPE>(blk, d_raw, ib, l0, wlo, whi, db);
                        acc += sycl_iq_dot8_f32(wlo, whi, db, xb);
                        sycl_iq_decode8<TYPE>(blk, d_raw, ib, l0 + 1, wlo, whi, db);
                        acc += sycl_iq_dot8_f32(wlo, whi, db, xb + 8);
                    }
                } else {
                    for (int b = 0; b < nb256; ++b) {
                        const uint8_t * blk = r + (size_t) b * SyclIqTraits<TYPE>::B;
                        const float d_raw = sycl::group_broadcast(sg, ln == 0 ? sycl_iq_load_f16(blk) : 0.0f, 0);
                        const float * xb  = x_d + (size_t) b * 256u + (size_t) ln * 16u;
                        int32_t wlo = 0, whi = 0;
                        float   db = 0.0f;
                        sycl_iq_decode8<TYPE>(blk, d_raw, ib, l0, wlo, whi, db);
                        acc += sycl_iq_dot8_f32(wlo, whi, db, xb);
                        sycl_iq_decode8<TYPE>(blk, d_raw, ib, l0 + 1, wlo, whi, db);
                        acc += sycl_iq_dot8_f32(wlo, whi, db, xb + 8);
                    }
                }
                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (ln == 0) {
                    y_d[(size_t) slot * (size_t) n_out + (size_t) row] = nc_sycl_clamped_relu2(sum);
                }
            });
    });
}

template <uint32_t TYPE>
void launch_fp32_iq_moe_down_t1_impl(sycl::queue & q,
                                     const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                     int n_in, int n_out, const int32_t * ids_d, const float * wts_d, int k,
                                     const float * xup_d, float * slot_out_d) {
    constexpr int NT = 256;
    const int nb256 = n_in >> 8;
    const size_t gx = (size_t) ((n_out + 15) / 16);
    const bool use_slm = (n_in <= 4096);
    const size_t slm_bytes = use_slm ? ((size_t) n_in * sizeof(float)) : 16u;

    q.submit([&](sycl::handler & cgh) {
        lds_acc_t lds(lds_range_bytes(slm_bytes), cgh);
        cgh.parallel_for<nc_sycl_k_fp32_iq_dn_t1<TYPE>>(
            make_range3(gx, (size_t) k, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT)]] {
                const int tid  = (int) ndi.get_local_id(2);
                const int sgi  = tid >> 4;
                const int ln   = tid & 15;
                const int slot = (int) ndi.get_group(1);
                const int row  = (int) ndi.get_group(2) * 16 + sgi;
                const sycl::sub_group sg = ndi.get_sub_group();

                const int32_t eid = ids_d[slot];
                const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
                if (!exp_base) { return; }

                const float * xslot = xup_d + (size_t) slot * (size_t) n_in;
                float * sx = use_slm ? reinterpret_cast<float *>(lds_raw_ptr(lds)) : nullptr;
                if (use_slm) {
                    for (int i = tid; i < n_in; i += NT) { sx[i] = xslot[i]; }
                    sycl::group_barrier(ndi.get_group());
                }
                if (row >= n_out) { return; }

                const float wt = wts_d[slot];
                const uint8_t * r = exp_base + (size_t) row * (size_t) nb256 * SyclIqTraits<TYPE>::B;
                const int ib = ln >> 1;
                const int l0 = (ln & 1) * 2;
                float acc = 0.0f;
                if (use_slm) {
                    for (int b = 0; b < nb256; ++b) {
                        const uint8_t * blk = r + (size_t) b * SyclIqTraits<TYPE>::B;
                        const float d_raw = sycl::group_broadcast(sg, ln == 0 ? sycl_iq_load_f16(blk) : 0.0f, 0);
                        const float * xb  = sx + (size_t) b * 256u + (size_t) ln * 16u;
                        int32_t wlo = 0, whi = 0;
                        float   db = 0.0f;
                        sycl_iq_decode8<TYPE>(blk, d_raw, ib, l0, wlo, whi, db);
                        acc += sycl_iq_dot8_f32(wlo, whi, db, xb);
                        sycl_iq_decode8<TYPE>(blk, d_raw, ib, l0 + 1, wlo, whi, db);
                        acc += sycl_iq_dot8_f32(wlo, whi, db, xb + 8);
                    }
                } else {
                    for (int b = 0; b < nb256; ++b) {
                        const uint8_t * blk = r + (size_t) b * SyclIqTraits<TYPE>::B;
                        const float d_raw = sycl::group_broadcast(sg, ln == 0 ? sycl_iq_load_f16(blk) : 0.0f, 0);
                        const float * xb  = xslot + (size_t) b * 256u + (size_t) ln * 16u;
                        int32_t wlo = 0, whi = 0;
                        float   db = 0.0f;
                        sycl_iq_decode8<TYPE>(blk, d_raw, ib, l0, wlo, whi, db);
                        acc += sycl_iq_dot8_f32(wlo, whi, db, xb);
                        sycl_iq_decode8<TYPE>(blk, d_raw, ib, l0 + 1, wlo, whi, db);
                        acc += sycl_iq_dot8_f32(wlo, whi, db, xb + 8);
                    }
                }
                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (ln == 0) {
                    slot_out_d[(size_t) slot * (size_t) n_out + (size_t) row] = sum * wt;
                }
            });
    });
}

template <uint32_t TYPE>
void launch_fp32_iq_moe_up_grouped_impl(sycl::queue & q,
                                        const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                        int n_in, int n_out, int k,
                                        const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                        const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                        const float * x_d, float * y_d, bool compact_up) {
    constexpr int NT = 256;
    constexpr int MB = 4;
    const int nb256 = n_in >> 8;
    const size_t gx = (size_t) ((n_out + 15) / 16);
    const bool use_slm = (n_in <= 1024);
    const size_t slm_bytes = use_slm ? ((size_t) MB * (size_t) n_in * sizeof(float)) : 16u;

    q.submit([&](sycl::handler & cgh) {
        lds_acc_t lds(lds_range_bytes(slm_bytes), cgh);
        cgh.parallel_for<nc_sycl_k_fp32_iq_up_grp<TYPE>>(
            make_range3(gx, (size_t) max_u, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT)]] {
                const int u = (int) ndi.get_group(1);
                if (u >= *n_uniq_d) { return; }
                const int p0 = exp_off_d[u];
                const int p1 = exp_off_d[u + 1];
                const int m  = p1 - p0;
                if (m <= 0) { return; }
                const int32_t eid = uniq_eids_d[u];
                const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
                if (!exp_base) { return; }

                const int tid = (int) ndi.get_local_id(2);
                const int sgi = tid >> 4;
                const int ln  = tid & 15;
                const int row = (int) ndi.get_group(2) * 16 + sgi;
                const sycl::sub_group sg = ndi.get_sub_group();

                float * sx = use_slm ? reinterpret_cast<float *>(lds_raw_ptr(lds)) : nullptr;
                const uint8_t * r = (row < n_out) ? (exp_base + (size_t) row * (size_t) nb256 * SyclIqTraits<TYPE>::B) : nullptr;
                const int ib = ln >> 1;
                const int l0 = (ln & 1) * 2;

                for (int j0 = 0; j0 < m; j0 += MB) {
                    const int c = (m - j0 < MB) ? (m - j0) : MB;
                    int32_t pairs[MB];
                    const float * xptrs[MB];
                    for (int jj = 0; jj < c; ++jj) {
                        pairs[jj] = sorted_pairs_d[p0 + j0 + jj];
                        xptrs[jj] = x_d + (size_t) (pairs[jj] / k) * (size_t) n_in;
                    }
                    if (use_slm) {
                        for (int jj = 0; jj < c; ++jj) {
                            float * dst = sx + (size_t) jj * (size_t) n_in;
                            const float * src = xptrs[jj];
                            for (int i = tid; i < n_in; i += NT) { dst[i] = src[i]; }
                        }
                        sycl::group_barrier(ndi.get_group());
                    }
                    if (r != nullptr) {
                        float acc[MB] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int b = 0; b < nb256; ++b) {
                            const uint8_t * blk = r + (size_t) b * SyclIqTraits<TYPE>::B;
                            const float d_raw = sycl::group_broadcast(sg, ln == 0 ? sycl_iq_load_f16(blk) : 0.0f, 0);
                            int32_t wlo0 = 0, whi0 = 0, wlo1 = 0, whi1 = 0;
                            float   db0 = 0.0f, db1 = 0.0f;
                            sycl_iq_decode8<TYPE>(blk, d_raw, ib, l0,     wlo0, whi0, db0);
                            sycl_iq_decode8<TYPE>(blk, d_raw, ib, l0 + 1, wlo1, whi1, db1);
                            const size_t xoff = (size_t) b * 256u + (size_t) ln * 16u;
                            if (use_slm) {
                                #pragma unroll
                                for (int jj = 0; jj < MB; ++jj) {
                                    if (jj < c) {
                                        const float * xb = sx + (size_t) jj * (size_t) n_in + xoff;
                                        acc[jj] += sycl_iq_dot8_f32(wlo0, whi0, db0, xb);
                                        acc[jj] += sycl_iq_dot8_f32(wlo1, whi1, db1, xb + 8);
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (int jj = 0; jj < MB; ++jj) {
                                    if (jj < c) {
                                        const float * xb = xptrs[jj] + xoff;
                                        acc[jj] += sycl_iq_dot8_f32(wlo0, whi0, db0, xb);
                                        acc[jj] += sycl_iq_dot8_f32(wlo1, whi1, db1, xb + 8);
                                    }
                                }
                            }
                        }
                        #pragma unroll
                        for (int jj = 0; jj < MB; ++jj) {
                            if (jj < c) {
                                const float sum = sycl::reduce_over_group(sg, acc[jj], sycl::plus<float>());
                                if (ln == 0) {
                                    const size_t out_idx = compact_up ? (size_t) (p0 + j0 + jj) : (size_t) pairs[jj];
                                    y_d[out_idx * (size_t) n_out + (size_t) row] = nc_sycl_clamped_relu2(sum);
                                }
                            }
                        }
                    }
                    if (use_slm && j0 + MB < m) { sycl::group_barrier(ndi.get_group()); }
                }
            });
    });
}

template <uint32_t TYPE>
void launch_fp32_iq_moe_down_grouped_impl(sycl::queue & q,
                                          const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                          int n_in, int n_out,
                                          const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                          const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                          const float * wts_d, const float * xup_d, float * slot_out_d,
                                          bool compact_up) {
    constexpr int NT = 256;
    constexpr int MB = 2;
    const int nb256 = n_in >> 8;
    const size_t gx = (size_t) ((n_out + 15) / 16);
    const bool use_slm = (n_in <= 4096);
    const size_t slm_bytes = use_slm ? ((size_t) MB * (size_t) n_in * sizeof(float)) : 16u;

    q.submit([&](sycl::handler & cgh) {
        lds_acc_t lds(lds_range_bytes(slm_bytes), cgh);
        cgh.parallel_for<nc_sycl_k_fp32_iq_dn_grp<TYPE>>(
            make_range3(gx, (size_t) max_u, 1u, (size_t) NT),
            [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(16), sycl::reqd_work_group_size(1, 1, NT)]] {
                const int u = (int) ndi.get_group(1);
                if (u >= *n_uniq_d) { return; }
                const int p0 = exp_off_d[u];
                const int p1 = exp_off_d[u + 1];
                const int m  = p1 - p0;
                if (m <= 0) { return; }
                const int32_t eid = uniq_eids_d[u];
                const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
                if (!exp_base) { return; }

                const int tid = (int) ndi.get_local_id(2);
                const int sgi = tid >> 4;
                const int ln  = tid & 15;
                const int row = (int) ndi.get_group(2) * 16 + sgi;
                const sycl::sub_group sg = ndi.get_sub_group();

                float * sx = use_slm ? reinterpret_cast<float *>(lds_raw_ptr(lds)) : nullptr;
                const uint8_t * r = (row < n_out) ? (exp_base + (size_t) row * (size_t) nb256 * SyclIqTraits<TYPE>::B) : nullptr;
                const int ib = ln >> 1;
                const int l0 = (ln & 1) * 2;

                for (int j0 = 0; j0 < m; j0 += MB) {
                    const int c = (m - j0 < MB) ? (m - j0) : MB;
                    int32_t pairs[MB];
                    float   wts[MB];
                    const float * xptrs[MB];
                    for (int jj = 0; jj < c; ++jj) {
                        pairs[jj] = sorted_pairs_d[p0 + j0 + jj];
                        wts[jj]   = wts_d[pairs[jj]];
                        const size_t in_idx = compact_up ? (size_t) (p0 + j0 + jj) : (size_t) pairs[jj];
                        xptrs[jj] = xup_d + in_idx * (size_t) n_in;
                    }
                    if (use_slm) {
                        for (int jj = 0; jj < c; ++jj) {
                            float * dst = sx + (size_t) jj * (size_t) n_in;
                            const float * src = xptrs[jj];
                            for (int i = tid; i < n_in; i += NT) { dst[i] = src[i]; }
                        }
                        sycl::group_barrier(ndi.get_group());
                    }
                    if (r != nullptr) {
                        float acc[MB] = {0.0f, 0.0f};
                        for (int b = 0; b < nb256; ++b) {
                            const uint8_t * blk = r + (size_t) b * SyclIqTraits<TYPE>::B;
                            const float d_raw = sycl::group_broadcast(sg, ln == 0 ? sycl_iq_load_f16(blk) : 0.0f, 0);
                            int32_t wlo0 = 0, whi0 = 0, wlo1 = 0, whi1 = 0;
                            float   db0 = 0.0f, db1 = 0.0f;
                            sycl_iq_decode8<TYPE>(blk, d_raw, ib, l0,     wlo0, whi0, db0);
                            sycl_iq_decode8<TYPE>(blk, d_raw, ib, l0 + 1, wlo1, whi1, db1);
                            const size_t xoff = (size_t) b * 256u + (size_t) ln * 16u;
                            if (use_slm) {
                                #pragma unroll
                                for (int jj = 0; jj < MB; ++jj) {
                                    if (jj < c) {
                                        const float * xb = sx + (size_t) jj * (size_t) n_in + xoff;
                                        acc[jj] += sycl_iq_dot8_f32(wlo0, whi0, db0, xb);
                                        acc[jj] += sycl_iq_dot8_f32(wlo1, whi1, db1, xb + 8);
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (int jj = 0; jj < MB; ++jj) {
                                    if (jj < c) {
                                        const float * xb = xptrs[jj] + xoff;
                                        acc[jj] += sycl_iq_dot8_f32(wlo0, whi0, db0, xb);
                                        acc[jj] += sycl_iq_dot8_f32(wlo1, whi1, db1, xb + 8);
                                    }
                                }
                            }
                        }
                        #pragma unroll
                        for (int jj = 0; jj < MB; ++jj) {
                            if (jj < c) {
                                const float sum = sycl::reduce_over_group(sg, acc[jj], sycl::plus<float>());
                                if (ln == 0) {
                                    slot_out_d[(size_t) pairs[jj] * (size_t) n_out + (size_t) row] = sum * wts[jj];
                                }
                            }
                        }
                    }
                    if (use_slm && j0 + MB < m) { sycl::group_barrier(ndi.get_group()); }
                }
            });
    });
}

#define NC_SYCL_IQ_DISPATCH(TYPE, FN, ...)                         \
    switch (TYPE) {                                                \
        case nc::T_IQ3_S:   FN<nc::T_IQ3_S>(__VA_ARGS__);   break; \
        case nc::T_IQ3_XXS: FN<nc::T_IQ3_XXS>(__VA_ARGS__); break; \
        case nc::T_IQ2_S:   FN<nc::T_IQ2_S>(__VA_ARGS__);   break; \
        case nc::T_IQ2_XS:  FN<nc::T_IQ2_XS>(__VA_ARGS__);  break; \
        case nc::T_IQ2_XXS: FN<nc::T_IQ2_XXS>(__VA_ARGS__); break; \
        default: break;                                            \
    }

}  // namespace

bool xmx_iq_type_ok(uint32_t type) {
    return type == nc::T_IQ3_S || type == nc::T_IQ3_XXS ||
           type == nc::T_IQ2_S || type == nc::T_IQ2_XS || type == nc::T_IQ2_XXS;
}

void launch_xmx_iq_moe_up_grouped(sycl::queue & q, uint32_t type,
                                  const uint8_t * const * up_ptrs_d,
                                  const XmxTile * tiles_d,
                                  const int32_t * wave_pairs_d,
                                  const void * x16_d,
                                  const float * x16_scale_d,
                                  void * exp_up16_d,
                                  int n_in, int n_out, int k, int n_tiles) {
    if (n_tiles <= 0 || n_out <= 0 || n_in <= 0) { return; }
    NC_SYCL_IQ_DISPATCH(type, launch_xmx_iq_moe_up_impl, q, up_ptrs_d, tiles_d, wave_pairs_d,
                        x16_d, x16_scale_d, exp_up16_d, n_in, n_out, k, n_tiles);
}

void launch_xmx_iq_moe_down_grouped(sycl::queue & q, uint32_t type,
                                    const uint8_t * const * dn_ptrs_d,
                                    const XmxTile * tiles_d,
                                    const int32_t * wave_pairs_d,
                                    const float * router_wts_d,
                                    const void * exp_up16_d,
                                    float * buf_a_d,
                                    int n_in, int n_out, int n_tiles) {
    if (n_tiles <= 0 || n_out <= 0 || n_in <= 0) { return; }
    NC_SYCL_IQ_DISPATCH(type, launch_xmx_iq_moe_down_impl, q, dn_ptrs_d, tiles_d, wave_pairs_d,
                        router_wts_d, exp_up16_d, buf_a_d, n_in, n_out, n_tiles);
}

void launch_fp32_iq_moe_up_t1(sycl::queue & q, uint32_t type,
                              const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                              int n_in, int n_out, const int32_t * ids_d, int k,
                              const float * x_d, float * y_d) {
    if (k <= 0 || n_out <= 0 || n_in <= 0) { return; }
    NC_SYCL_IQ_DISPATCH(type, launch_fp32_iq_moe_up_t1_impl, q, W, table, expert_stride,
                        n_in, n_out, ids_d, k, x_d, y_d);
}

void launch_fp32_iq_moe_down_t1(sycl::queue & q, uint32_t type,
                                const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                int n_in, int n_out, const int32_t * ids_d, const float * wts_d, int k,
                                const float * xup_d, float * slot_out_d) {
    if (k <= 0 || n_out <= 0 || n_in <= 0) { return; }
    NC_SYCL_IQ_DISPATCH(type, launch_fp32_iq_moe_down_t1_impl, q, W, table, expert_stride,
                        n_in, n_out, ids_d, wts_d, k, xup_d, slot_out_d);
}

void launch_fp32_iq_moe_up_grouped(sycl::queue & q, uint32_t type,
                                   const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                   int n_in, int n_out, int k,
                                   const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                   const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                   const float * x_d, float * y_d, bool compact_up) {
    if (max_u <= 0 || k <= 0 || n_out <= 0 || n_in <= 0) { return; }
    NC_SYCL_IQ_DISPATCH(type, launch_fp32_iq_moe_up_grouped_impl, q, W, table, expert_stride,
                        n_in, n_out, k, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u,
                        x_d, y_d, compact_up);
}

void launch_fp32_iq_moe_down_grouped(sycl::queue & q, uint32_t type,
                                     const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                     int n_in, int n_out,
                                     const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                     const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                     const float * wts_d, const float * xup_d, float * slot_out_d,
                                     bool compact_up) {
    if (max_u <= 0 || n_out <= 0 || n_in <= 0) { return; }
    NC_SYCL_IQ_DISPATCH(type, launch_fp32_iq_moe_down_grouped_impl, q, W, table, expert_stride,
                        n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u,
                        wts_d, xup_d, slot_out_d, compact_up);
}

}  // namespace nc_sycl
