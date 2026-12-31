// Project Maya - Maya-Core
//
// q4s_xmx_xe1.cpp - Intel Xe1 / Alchemist (acm_g10 A770/A750/A580, acm_g11 A380, acm_g12) SG=8 AOT XMX GEMM kernels
// using joint_matrix<8, 8, 16> with direct-global 2D block loads (zero SLM in K-loop). Compiled with
// -DQ4_SYCL_XMX_XE1=1 -DQ4_SYCL_SG=8 -fsycl-targets=<xe1 targets> when Q4_SYCL_TARGETS includes an Xe1 target;
// stubs otherwise.

#include "q4s_xmx_prep.h"

#include <cstring>

#if defined(Q4_SYCL_XMX_XE1) && Q4_SYCL_SG == 16

#    include <sycl/ext/oneapi/matrix/matrix.hpp>

template <bool FP22> class q4s_k_xe1_hgemm;
class q4s_k_xe1_hcmix4;
class q4s_k_xe1_pf_hgemm;

namespace {

constexpr int    q4s_xe1_nt         = 128;  // 16 sub-groups of 8 lanes (4 x 4 grid)
constexpr size_t q4s_xe1_lds_f16    = (size_t) 16 * 64 * sizeof(float) + 128u;
constexpr size_t q4s_xe1_lds_fp22   = (size_t) 32 * 64 * sizeof(float) + 128u;
constexpr size_t q4s_xe1_lds_hcmix4 = (size_t) 16 * 256 * sizeof(float) + 128u;

template <bool FP22>
inline void xe1_hgemm_body(const q4_item & it, unsigned char * lds, const q4s_xmx::tc_gemm_args & a) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using half_t = sycl::half;

    constexpr int BM = 64;
    constexpr int BN = FP22 ? 32 : 64;
    constexpr int RN = FP22 ? 1 : 2;

    const int row0 = it.bx() * BM;
    const int col0 = it.by() * BN;
    if (row0 >= a.n_rows || col0 >= a.mm.T) {
        return;
    }
    const int             tid  = it.tid();
    const int             sgi  = tid >> 3;
    const int             ln   = tid & 7;
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const int             sg_m = sgi & 3;
    const int             sg_n = sgi >> 2;
    const int             rt   = sg_m * 16;
    const int             ct   = sg_n * (RN * 8);
    if (row0 + rt >= a.nr_pad || col0 + ct >= a.t_pad) {
        return;
    }
    const int      ldk = a.ldk;
    const half_t * A   = reinterpret_cast<const half_t *>(a.w16);
    const half_t * B   = reinterpret_cast<const half_t *>(a.x16);

    mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>       fa[2];
    mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 8, mx::layout::col_major>       fb[RN];
    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 8, mx::layout::dynamic> acc_hi[2][RN];
    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 8, mx::layout::dynamic> acc_lo[FP22 ? 2 : 1];

    Q4_UNROLL
    for (int m = 0; m < 2; ++m) {
        Q4_UNROLL
        for (int n = 0; n < RN; ++n) {
            mx::joint_matrix_fill(sg, acc_hi[m][n], 0.0f);
        }
        if constexpr (FP22) {
            mx::joint_matrix_fill(sg, acc_lo[m], 0.0f);
        }
    }

    if constexpr (!FP22) {
        for (int k0 = 0; k0 < ldk; k0 += 32) {
            Q4_UNROLL
            for (int kk = 0; kk < 32; kk += 16) {
                const int k = k0 + kk;
                Q4_UNROLL
                for (int n = 0; n < 2; ++n) {
                    const half_t * pb = B + (int64_t) (col0 + ct + 8 * n) * ldk + k;
                    mx::joint_matrix_load(
                        sg, fb[n],
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(pb),
                        ldk);
                }
                Q4_UNROLL
                for (int m = 0; m < 2; ++m) {
                    const half_t * pa = A + (int64_t) (row0 + rt + 8 * m) * ldk + k;
                    mx::joint_matrix_load(
                        sg, fa[m],
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(pa),
                        ldk);
                }
                Q4_UNROLL
                for (int m = 0; m < 2; ++m) {
                    mx::joint_matrix_mad(sg, acc_hi[m][0], fa[m], fb[0], acc_hi[m][0]);
                    mx::joint_matrix_mad(sg, acc_hi[m][1], fa[m], fb[1], acc_hi[m][1]);
                }
            }
        }
    } else {
        const half_t * Al = reinterpret_cast<const half_t *>(a.w16_lo);
        const half_t * Bl = reinterpret_cast<const half_t *>(a.x16_lo);
        mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major> fal;
        mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 8, mx::layout::col_major> fbl;
        for (int k = 0; k < ldk; k += 16) {
            const half_t * pb = B + (int64_t) (col0 + ct) * ldk + k;
            mx::joint_matrix_load(
                sg, fb[0],
                sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(pb),
                ldk);
            const half_t * pbl = Bl + (int64_t) (col0 + ct) * ldk + k;
            mx::joint_matrix_load(
                sg, fbl,
                sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(pbl),
                ldk);
            Q4_UNROLL
            for (int m = 0; m < 2; ++m) {
                const half_t * pa = A + (int64_t) (row0 + rt + 8 * m) * ldk + k;
                mx::joint_matrix_load(
                    sg, fa[m],
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        pa),
                    ldk);
                mx::joint_matrix_mad(sg, acc_hi[m][0], fa[m], fb[0], acc_hi[m][0]);
                mx::joint_matrix_mad(sg, acc_lo[m], fa[m], fbl, acc_lo[m]);
                const half_t * pal = Al + (int64_t) (row0 + rt + 8 * m) * ldk + k;
                mx::joint_matrix_load(
                    sg, fal,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        pal),
                    ldk);
                mx::joint_matrix_mad(sg, acc_lo[m], fal, fb[0], acc_lo[m]);
            }
        }
    }

    float *    buf    = reinterpret_cast<float *>(lds) + (size_t) sgi * 64;
    float *    buf_lo = FP22 ? (reinterpret_cast<float *>(lds) + (size_t) (16 * 64 + sgi * 64)) : nullptr;
    const bool is_f8  = a.is_f8 != 0;
    Q4_UNROLL
    for (int m = 0; m < 2; ++m) {
        const int   gr  = row0 + rt + 8 * m + ln;
        const float iwr = gr < a.n_rows ? a.inv_wr[gr] : 0.0f;
        Q4_UNROLL
        for (int n = 0; n < RN; ++n) {
            mx::joint_matrix_store(
                sg, acc_hi[m][n],
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(buf), 8,
                mx::layout::col_major);
            if constexpr (FP22) {
                mx::joint_matrix_store(
                    sg, acc_lo[m],
                    sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                        buf_lo),
                    8, mx::layout::col_major);
            }
            sycl::group_barrier(sg);
            Q4_UNROLL
            for (int c_l = 0; c_l < 8; ++c_l) {
                const int t = col0 + ct + 8 * n + c_l;
                if (gr < a.n_rows && t < a.mm.T) {
                    float v = buf[c_l * 8 + ln];
                    if constexpr (FP22) {
                        v += buf_lo[c_l * 8 + ln] * (1.0f / 2048.0f);
                    }
                    q4k_tc_store(a.mm, a.row_off + gr, t, v * iwr * a.inv_cs[t], is_f8);
                }
            }
            sycl::group_barrier(sg);
        }
    }
}

inline void xe1_hcmix4_body(const q4_item & it, unsigned char * lds, const q4s_xmx::tc_hcmix_args & a) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using half_t = sycl::half;

    const int e0   = it.bx() * 32;
    const int col0 = it.by() * 64;
    if (e0 >= a.n_embd || col0 >= a.T) {
        return;
    }
    const int             tid  = it.tid();
    const int             sgi  = tid >> 3;
    const int             ln   = tid & 7;
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const int             sg_e = sgi & 3;
    const int             sg_n = sgi >> 2;
    const int             re   = e0 + sg_e * 8;
    const int             ct   = sg_n * 16;
    if (re >= a.n_embd || col0 + ct >= a.t_pad) {
        return;
    }
    const int      ldk = a.ldk;
    const int      E   = a.n_embd;
    const half_t * A   = reinterpret_cast<const half_t *>(a.w16);
    const half_t * B   = reinterpret_cast<const half_t *>(a.x16);

    mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>       fa[4];
    mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 8, mx::layout::col_major>       fb[2];
    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 8, mx::layout::dynamic> acc[4][2];
    Q4_UNROLL
    for (int s = 0; s < 4; ++s) {
        mx::joint_matrix_fill(sg, acc[s][0], 0.0f);
        mx::joint_matrix_fill(sg, acc[s][1], 0.0f);
    }

    for (int k0 = 0; k0 < ldk; k0 += 32) {
        Q4_UNROLL
        for (int kk = 0; kk < 32; kk += 16) {
            const int k = k0 + kk;
            Q4_UNROLL
            for (int n = 0; n < 2; ++n) {
                const half_t * pb = B + (int64_t) (col0 + ct + 8 * n) * ldk + k;
                mx::joint_matrix_load(
                    sg, fb[n],
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        pb),
                    ldk);
            }
            Q4_UNROLL
            for (int s = 0; s < 4; ++s) {
                const half_t * pa = A + (int64_t) (s * E + re) * ldk + k;
                mx::joint_matrix_load(
                    sg, fa[s],
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        pa),
                    ldk);
            }
            Q4_UNROLL
            for (int s = 0; s < 4; ++s) {
                mx::joint_matrix_mad(sg, acc[s][0], fa[s], fb[0], acc[s][0]);
                mx::joint_matrix_mad(sg, acc[s][1], fa[s], fb[1], acc[s][1]);
            }
        }
    }

    float *     buf   = reinterpret_cast<float *>(lds) + (size_t) sgi * 256;
    const int   ge    = re + ln;
    const bool  ge_ok = ge < E;
    const float iw0   = ge_ok ? a.inv_wr[0 * E + ge] * a.alpha : 0.0f;
    const float iw1   = ge_ok ? a.inv_wr[1 * E + ge] * a.alpha : 0.0f;
    const float iw2   = ge_ok ? a.inv_wr[2 * E + ge] * a.alpha : 0.0f;
    const float iw3   = ge_ok ? a.inv_wr[3 * E + ge] * a.alpha : 0.0f;

    Q4_UNROLL
    for (int n = 0; n < 2; ++n) {
        Q4_UNROLL
        for (int s = 0; s < 4; ++s) {
            mx::joint_matrix_store(
                sg, acc[s][n],
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                    buf + (size_t) s * 64),
                8, mx::layout::col_major);
        }
        sycl::group_barrier(sg);
        Q4_UNROLL
        for (int c_l = 0; c_l < 8; ++c_l) {
            const int t = col0 + ct + 8 * n + c_l;
            if (ge_ok && t < a.T) {
                const float   ics = a.inv_cs[t];
                const float * xnt = a.xn + (int64_t) t * a.ldx;
                const int     off = c_l * 8 + ln;
                const float   g0  = buf[0 * 64 + off] * iw0 * ics;
                const float   g1  = buf[1 * 64 + off] * iw1 * ics;
                const float   g2  = buf[2 * 64 + off] * iw2 * ics;
                const float   g3  = buf[3 * 64 + off] * iw3 * ics;
                float         sum = xnt[0 * E + ge] * q4x_sigmoid(g0);
                sum               = sum + xnt[1 * E + ge] * q4x_sigmoid(g1);
                sum               = sum + xnt[2 * E + ge] * q4x_sigmoid(g2);
                sum               = sum + xnt[3 * E + ge] * q4x_sigmoid(g3);
                a.mixed[(int64_t) t * a.ldm + ge] = sum * 0.25f;
            }
        }
        sycl::group_barrier(sg);
    }
}

inline void xe1_pf_hgemm_body(const q4_item & it, unsigned char * lds, const q4s_xmx::pf_hgemm_args & a) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    using half_t = sycl::half;

    const int ti = a.slab_t0[a.slab_idx] + it.by();
    if (ti >= a.slab_t1[a.slab_idx] || ti >= a.mm.n_tiles) {
        return;
    }
    const int e_loc = a.tile_eloc[ti];
    const int col0  = (int) a.mm.tiles[3 * ti + 1];
    const int ncol  = (int) a.mm.tiles[3 * ti + 2];
    if (e_loc < 0 || col0 < 0 || ncol <= 0 || ncol > 64 ||
        (int64_t) col0 + (int64_t) ncol > (int64_t) a.mm.T) {
        return;
    }
    const int row0 = it.bx() * 64;
    if (row0 >= a.mm.w.n_out) {
        return;
    }
    const int             tid  = it.tid();
    const int             sgi  = tid >> 3;
    const int             ln   = tid & 7;
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const int             sg_m = sgi & 3;
    const int             sg_n = sgi >> 2;
    const int             rt   = sg_m * 16;
    const int             ct   = sg_n * 16;
    if (row0 + rt >= a.nr_pad || ct >= ncol) {
        return;
    }
    const bool     do_n1 = (ct + 8 < ncol);
    const int      ldk   = a.ldk;
    const half_t * A     = reinterpret_cast<const half_t *>(a.w16 + (int64_t) e_loc * a.nr_pad * ldk);
    const half_t * B     = reinterpret_cast<const half_t *>(a.x16);

    mx::joint_matrix<sycl::sub_group, half_t, mx::use::a, 8, 16, mx::layout::row_major>       fa;
    mx::joint_matrix<sycl::sub_group, half_t, mx::use::b, 16, 8, mx::layout::col_major>       fb0, fb1;
    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 8, mx::layout::dynamic> acc[2][2];
    Q4_UNROLL
    for (int m = 0; m < 2; ++m) {
        mx::joint_matrix_fill(sg, acc[m][0], 0.0f);
        if (do_n1) {
            mx::joint_matrix_fill(sg, acc[m][1], 0.0f);
        }
    }

    if (do_n1) {
        for (int k0 = 0; k0 < ldk; k0 += 32) {
            Q4_UNROLL
            for (int kk = 0; kk < 32; kk += 16) {
                const int k = k0 + kk;
                mx::joint_matrix_load(
                    sg, fb0,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        B + (int64_t) (col0 + ct) * ldk + k),
                    ldk);
                mx::joint_matrix_load(
                    sg, fb1,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        B + (int64_t) (col0 + ct + 8) * ldk + k),
                    ldk);
                Q4_UNROLL
                for (int m = 0; m < 2; ++m) {
                    mx::joint_matrix_load(
                        sg, fa,
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(A + (int64_t) (row0 + rt + 8 * m) * ldk +
                                                                              k),
                        ldk);
                    mx::joint_matrix_mad(sg, acc[m][0], fa, fb0, acc[m][0]);
                    mx::joint_matrix_mad(sg, acc[m][1], fa, fb1, acc[m][1]);
                }
            }
        }
    } else {
        for (int k0 = 0; k0 < ldk; k0 += 32) {
            Q4_UNROLL
            for (int kk = 0; kk < 32; kk += 16) {
                const int k = k0 + kk;
                mx::joint_matrix_load(
                    sg, fb0,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        B + (int64_t) (col0 + ct) * ldk + k),
                    ldk);
                Q4_UNROLL
                for (int m = 0; m < 2; ++m) {
                    mx::joint_matrix_load(
                        sg, fa,
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(A + (int64_t) (row0 + rt + 8 * m) * ldk +
                                                                              k),
                        ldk);
                    mx::joint_matrix_mad(sg, acc[m][0], fa, fb0, acc[m][0]);
                }
            }
        }
    }

    float *       buf    = reinterpret_cast<float *>(lds) + (size_t) sgi * 64;
    const float * inv_wr = a.inv_wr + (int64_t) e_loc * a.nr_pad;
    const bool    is_f8  = a.is_f8 != 0;
    const int     n_end  = do_n1 ? 2 : 1;
    Q4_UNROLL
    for (int m = 0; m < 2; ++m) {
        const int   gr  = row0 + rt + 8 * m + ln;
        const float iwr = gr < a.mm.w.n_out ? inv_wr[gr] : 0.0f;
        for (int n = 0; n < n_end; ++n) {
            mx::joint_matrix_store(
                sg, acc[m][n],
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(buf), 8,
                mx::layout::col_major);
            sycl::group_barrier(sg);
            Q4_UNROLL
            for (int c_l = 0; c_l < 8; ++c_l) {
                const int c = ct + 8 * n + c_l;
                const int t = col0 + c;
                if (gr < a.mm.w.n_out && c < ncol && t < a.mm.T) {
                    q4k_tc_store(a.mm, gr, t, buf[c_l * 8 + ln] * iwr * a.inv_cs[t], is_f8);
                }
            }
            sycl::group_barrier(sg);
        }
    }
}

template <bool FP22> void launch_xe1_hgemm(sycl::queue & q, const q4s_xmx::tc_gemm_args & a) {
    constexpr int    BN  = FP22 ? 32 : 64;
    const size_t     gx  = (size_t) ((a.n_rows + 63) / 64);
    const size_t     gy  = (size_t) ((a.mm.T + BN - 1) / BN);
    constexpr size_t lds = FP22 ? q4s_xe1_lds_fp22 : q4s_xe1_lds_f16;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc l(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_xe1_hgemm<FP22>>(q4s_range(gx, gy, 1, q4s_xe1_nt),
                                              [=](sycl::nd_item<3> ndi) Q4S_KERNEL_XE1(q4s_xe1_nt) {
                                                  xe1_hgemm_body<FP22>(q4_item(ndi), q4s_lds_ptr(l), a);
                                              });
    });
}

}  // namespace

const char * q4s_xmx_xe1_emitted_targets() {
#    if defined(Q4_SYCL_EMITTED_XE1_TARGETS)
    return Q4_SYCL_EMITTED_XE1_TARGETS;
#    else
    return "";
#    endif
}

bool q4s_xmx_xe1_arch_emitted(const char * arch_name) {
    if (arch_name == nullptr) {
        return false;
    }
    if (std::strcmp(arch_name, "intel_gpu_acm_g10") == 0 || std::strcmp(arch_name, "intel_gpu_dg2_g10") == 0 ||
        std::strcmp(arch_name, "intel_gpu_12_55_8") == 0) {
#    if !defined(Q4_SYCL_XMX_XE1_EXPLICIT_ARCHS) || defined(Q4_SYCL_XMX_ACM_G10)
        return true;
#    else
        return false;
#    endif
    }
    if (std::strcmp(arch_name, "intel_gpu_acm_g11") == 0 || std::strcmp(arch_name, "intel_gpu_dg2_g11") == 0 ||
        std::strcmp(arch_name, "intel_gpu_12_56_5") == 0) {
#    if !defined(Q4_SYCL_XMX_XE1_EXPLICIT_ARCHS) || defined(Q4_SYCL_XMX_ACM_G11)
        return true;
#    else
        return false;
#    endif
    }
    if (std::strcmp(arch_name, "intel_gpu_acm_g12") == 0 || std::strcmp(arch_name, "intel_gpu_dg2_g12") == 0 ||
        std::strcmp(arch_name, "intel_gpu_12_57_0") == 0) {
#    if !defined(Q4_SYCL_XMX_XE1_EXPLICIT_ARCHS) || defined(Q4_SYCL_XMX_ACM_G12)
        return true;
#    else
        return false;
#    endif
    }
    return false;
}

bool q4s_xmx_xe1_ready(sycl::queue & q) {
#    if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
    namespace ex = sycl::ext::oneapi::experimental;
    try {
        const sycl::device d = q.get_device();
        if (!d.is_gpu()) {
            return false;
        }
        const ex::architecture a = d.get_info<ex::info::device::architecture>();
        switch (a) {
            case ex::architecture::intel_gpu_acm_g10: return q4s_xmx_xe1_arch_emitted("intel_gpu_acm_g10");
            case ex::architecture::intel_gpu_acm_g11: return q4s_xmx_xe1_arch_emitted("intel_gpu_acm_g11");
            case ex::architecture::intel_gpu_acm_g12: return q4s_xmx_xe1_arch_emitted("intel_gpu_acm_g12");
            default: return false;
        }
    } catch (const sycl::exception &) {
        return false;
    }
#    else
    (void) q;
    return false;
#    endif
}

void q4s_xe1_hgemm(sycl::queue & q, const q4s_xmx::tc_gemm_args & a, bool fp22) {
    if (fp22) {
        launch_xe1_hgemm<true>(q, a);
    } else {
        launch_xe1_hgemm<false>(q, a);
    }
}

void q4s_xe1_hcmix4(sycl::queue & q, const q4s_xmx::tc_hcmix_args & a) {
    const size_t gx = (size_t) ((a.n_embd + 31) / 32);
    const size_t gy = (size_t) ((a.T + 63) / 64);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc l(q4s_lds_size(q4s_xe1_lds_hcmix4), h);
        h.parallel_for<q4s_k_xe1_hcmix4>(q4s_range(gx, gy, 1, q4s_xe1_nt),
                                         [=](sycl::nd_item<3> ndi) Q4S_KERNEL_XE1(q4s_xe1_nt) {
                                             xe1_hcmix4_body(q4_item(ndi), q4s_lds_ptr(l), a);
                                         });
    });
}

void q4s_xe1_pf_hgemm(sycl::queue & q, const q4s_xmx::pf_hgemm_args & a, int32_t max_tiles_slab) {
    const size_t gx = (size_t) ((a.mm.w.n_out + 63) / 64);
    const size_t gy = (size_t) max_tiles_slab;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc l(q4s_lds_size(q4s_xe1_lds_f16), h);
        h.parallel_for<q4s_k_xe1_pf_hgemm>(q4s_range(gx, gy, 1, q4s_xe1_nt),
                                           [=](sycl::nd_item<3> ndi) Q4S_KERNEL_XE1(q4s_xe1_nt) {
                                               xe1_pf_hgemm_body(q4_item(ndi), q4s_lds_ptr(l), a);
                                           });
    });
}

void q4s_xe1_check(sycl::queue & q) {
    if (!q4s_xmx_xe1_ready(q)) {
        return;
    }
    q4s_check_kernel<q4s_k_xe1_hgemm<false>>(q, q4s_xe1_nt, "q4s_xe1_hgemm<F16>");
    q4s_check_kernel<q4s_k_xe1_hgemm<true>>(q, q4s_xe1_nt, "q4s_xe1_hgemm<FP22>");
    q4s_check_kernel<q4s_k_xe1_hcmix4>(q, q4s_xe1_nt, "q4s_xe1_hcmix4");
    q4s_check_kernel<q4s_k_xe1_pf_hgemm>(q, q4s_xe1_nt, "q4s_xe1_pf_hgemm");
}

#else

bool         q4s_xmx_xe1_ready(sycl::queue &) { return false; }
bool         q4s_xmx_xe1_arch_emitted(const char *) { return false; }
const char * q4s_xmx_xe1_emitted_targets() {
#    if defined(Q4_SYCL_EMITTED_XE1_TARGETS)
    return Q4_SYCL_EMITTED_XE1_TARGETS;
#    else
    return "";
#    endif
}
void         q4s_xe1_hgemm(sycl::queue &, const q4s_xmx::tc_gemm_args &, bool) {
    throw q4::error("q4s_xe1_hgemm: not built for Xe1");
}
void q4s_xe1_hcmix4(sycl::queue &, const q4s_xmx::tc_hcmix_args &) {
    throw q4::error("q4s_xe1_hcmix4: not built for Xe1");
}
void q4s_xe1_pf_hgemm(sycl::queue &, const q4s_xmx::pf_hgemm_args &, int32_t) {
    throw q4::error("q4s_xe1_pf_hgemm: not built for Xe1");
}
void q4s_xe1_check(sycl::queue &) {}

#endif
