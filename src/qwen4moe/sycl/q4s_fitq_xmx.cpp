// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// sycl/q4s_fitq_xmx.cpp - Intel Xe2+ INT8 XMX FITQ 1.0 dispatcher & capability probe (sycl/q4s_fitq_xmx.h).
// Compiled in its own Xe2+ AOT object library (q4_sycl_fitq_xmx) so multi-target builds (spir64, Xe1 acm_g10,
// Xe2+ bmg_g21/lnl_m/pvc) and standalone FITQ SYCL tests share the exact same capability-probed XMX kernels.

#include "q4s_fitq_xmx.h"

#if defined(Q4_SYCL_HAS_XMX) || defined(Q4_SYCL_XMX)

#include <mutex>
#include <utility>
#include <vector>

#if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16
template <int BN> class q4s_k_fitq_xmx_slab;
class q4s_k_fitq_deq_w_i8;
template <int BN> class q4s_k_fitq_xmx_dense;
#endif

bool q4s_fitq_xmx_ready(sycl::queue & q, const q4_gpu_caps * caps) {
#if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16
    try {
        const sycl::device dev = q.get_device();
        if (!dev.is_gpu()) {
            return false;
        }
        const size_t lds_avail = (caps != nullptr && caps->smem_per_block > 0u)
                                     ? caps->smem_per_block
                                     : (size_t) dev.get_info<sycl::info::device::local_mem_size>();
        if (lds_avail < q4k_fitq_xmx_lds(64)) {
            return false;
        }
        // Probe once per device: SYCL joint_matrix INT8 (8x16x32) capability + kernel compatibility (no arch-name switch).
        static std::mutex                                 mu;
        static std::vector<std::pair<sycl::device, bool>> cache;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (const auto & kv : cache) {
                if (kv.first == dev) {
                    return kv.second;
                }
            }
        }
        bool ok = sycl::is_compatible<q4s_k_fitq_xmx_slab<64>>(dev) &&
                  sycl::is_compatible<q4s_k_fitq_xmx_slab<32>>(dev);
        if (ok) {
            namespace ex = sycl::ext::oneapi::experimental;
            bool has_i8  = false;
            const auto combos = dev.get_info<ex::info::device::matrix_combinations>();
            for (const auto & c : combos) {
                if (c.atype == ex::matrix::matrix_type::sint8 && c.btype == ex::matrix::matrix_type::sint8 &&
                    c.ctype == ex::matrix::matrix_type::sint32 && c.dtype == ex::matrix::matrix_type::sint32) {
                    const bool m_ok = (c.msize == 8u || (c.msize == 0u && c.max_msize >= 8u));
                    const bool n_ok = (c.nsize == 16u || (c.nsize == 0u && c.max_nsize >= 16u));
                    const bool k_ok = (c.ksize == 32u || (c.ksize == 0u && c.max_ksize >= 32u));
                    if (m_ok && n_ok && k_ok) {
                        has_i8 = true;
                        break;
                    }
                }
            }
            ok = has_i8;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            for (const auto & kv : cache) {
                if (kv.first == dev) {
                    return kv.second;
                }
            }
            cache.emplace_back(dev, ok);
        }
        return ok;
    } catch (const sycl::exception &) {
        return false;
    }
#else
    (void) q;
    (void) caps;
    return false;
#endif
}

bool q4s_fitq_xmx_ready_128(sycl::queue & q, const q4_gpu_caps * caps) {
#if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16
    if (!q4s_fitq_xmx_ready(q, caps)) {
        return false;
    }
    try {
        const sycl::device dev = q.get_device();
        static std::mutex                                 mu;
        static std::vector<std::pair<sycl::device, bool>> cache;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (const auto & kv : cache) {
                if (kv.first == dev) {
                    return kv.second;
                }
            }
        }
        const size_t lds_avail = (caps != nullptr && caps->smem_per_block > 0u)
                                     ? caps->smem_per_block
                                     : (size_t) dev.get_info<sycl::info::device::local_mem_size>();
        const bool ok = (lds_avail >= q4k_fitq_xmx_lds(128)) && sycl::is_compatible<q4s_k_fitq_xmx_slab<128>>(dev);
        {
            std::lock_guard<std::mutex> lk(mu);
            for (const auto & kv : cache) {
                if (kv.first == dev) {
                    return kv.second;
                }
            }
            cache.emplace_back(dev, ok);
        }
        return ok;
    } catch (const sycl::exception &) {
        return false;
    }
#else
    (void) q;
    (void) caps;
    return false;
#endif
}

bool q4s_fitq_xmx_dense_ready(sycl::queue & q, const q4_gpu_caps * caps) {
#if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16
    if (!q4s_fitq_xmx_ready(q, caps)) {
        return false;
    }
    try {
        const sycl::device dev = q.get_device();
        static std::mutex                                 mu;
        static std::vector<std::pair<sycl::device, bool>> cache;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (const auto & kv : cache) {
                if (kv.first == dev) {
                    return kv.second;
                }
            }
        }
        const bool ok = sycl::is_compatible<q4s_k_fitq_deq_w_i8>(dev) &&
                        sycl::is_compatible<q4s_k_fitq_xmx_dense<128>>(dev) &&
                        sycl::is_compatible<q4s_k_fitq_xmx_dense<64>>(dev);
        {
            std::lock_guard<std::mutex> lk(mu);
            for (const auto & kv : cache) {
                if (kv.first == dev) {
                    return kv.second;
                }
            }
            cache.emplace_back(dev, ok);
        }
        return ok;
    } catch (const sycl::exception &) {
        return false;
    }
#else
    (void) q;
    (void) caps;
    return false;
#endif
}

template <int BN>
static void q4s_fitq_xmx_launch_bn(sycl::queue & q, const q4a_fitq_xmx & a, size_t gx, size_t gy) {
#if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16
    const size_t lds_bytes = q4k_fitq_xmx_lds(BN);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        if constexpr (BN == 128) {
            h.parallel_for<q4s_k_fitq_xmx_slab<BN>>(
                q4s_range(gx, gy, 1, q4k_fitq_xmx_nt),
                Q4S_KERNEL_GRF256(q4k_fitq_xmx_nt, [=](sycl::nd_item<3> ndi) {
                    q4s_fitq_xmx_slab_body<q4k_fitq_xmx_nt, BN>(q4_item(ndi), q4s_lds_ptr(lds), a);
                }));
        } else {
            h.parallel_for<q4s_k_fitq_xmx_slab<BN>>(q4s_range(gx, gy, 1, q4k_fitq_xmx_nt),
                                                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_xmx_nt) {
                                                        q4s_fitq_xmx_slab_body<q4k_fitq_xmx_nt, BN>(q4_item(ndi),
                                                                                                    q4s_lds_ptr(lds), a);
                                                    });
        }
    });
#else
    (void) q;
    (void) a;
    (void) gx;
    (void) gy;
    throw q4::error("q4s_fitq_xmx_launch: XMX not built");
#endif
}

void q4s_fitq_xmx_launch(sycl::queue & q, const q4a_fitq_xmx & a, int32_t bn, size_t gx, size_t gy) {
    if (bn <= 32) {
        q4s_fitq_xmx_launch_bn<32>(q, a, gx, gy);
    } else if (bn >= 128) {
        q4s_fitq_xmx_launch_bn<128>(q, a, gx, gy);
    } else {
        q4s_fitq_xmx_launch_bn<64>(q, a, gx, gy);
    }
}

void q4s_fitq_xmx_deq_w_launch(sycl::queue & q, const q4a_fitq_deq_w & a, size_t gx, size_t gy) {
#if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16
    const size_t lds_bytes = q4k_fitq_deq_w_lds();
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_fitq_deq_w_i8>(q4s_range(gx, gy, 1, q4k_fitq_xmx_nt),
                                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_xmx_nt) {
                                                q4s_fitq_deq_w_i8_body<q4k_fitq_xmx_nt>(q4_item(ndi),
                                                                                        q4s_lds_ptr(lds), a);
                                            });
    });
#else
    (void) q;
    (void) a;
    (void) gx;
    (void) gy;
    throw q4::error("q4s_fitq_xmx_deq_w_launch: XMX not built");
#endif
}

template <int BN>
static void q4s_fitq_xmx_dense_launch_bn(sycl::queue & q, const q4a_fitq_xmx & a, size_t gx) {
#if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16
    const size_t lds_bytes = q4k_fitq_xmx_dense_lds();
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_fitq_xmx_dense<BN>>(q4s_range(gx, 1, 1, q4k_fitq_xmx_nt),
                                                 [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_xmx_nt) {
                                                     q4s_fitq_xmx_dense_body<q4k_fitq_xmx_nt, BN>(q4_item(ndi),
                                                                                                  q4s_lds_ptr(lds), a);
                                                 });
    });
#else
    (void) q;
    (void) a;
    (void) gx;
    throw q4::error("q4s_fitq_xmx_dense_launch: XMX not built");
#endif
}

void q4s_fitq_xmx_dense_launch(sycl::queue & q, const q4a_fitq_xmx & a, int32_t bn, size_t gx) {
    if (bn >= 128) {
        q4s_fitq_xmx_dense_launch_bn<128>(q, a, gx);
    } else {
        q4s_fitq_xmx_dense_launch_bn<64>(q, a, gx);
    }
}

void q4s_fitq_xmx_check(sycl::queue & q) {
#if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16
    if (q4s_fitq_xmx_ready(q)) {
        q4s_check_kernel<q4s_k_fitq_xmx_slab<64>>(q, q4k_fitq_xmx_nt, "q4s_fitq_xmx_slab<64>");
        q4s_check_kernel<q4s_k_fitq_xmx_slab<32>>(q, q4k_fitq_xmx_nt, "q4s_fitq_xmx_slab<32>");
    }
    if (q4s_fitq_xmx_ready_128(q)) {
        q4s_check_kernel<q4s_k_fitq_xmx_slab<128>>(q, q4k_fitq_xmx_nt, "q4s_fitq_xmx_slab<128>");
    }
    if (q4s_fitq_xmx_dense_ready(q)) {
        q4s_check_kernel<q4s_k_fitq_deq_w_i8>(q, q4k_fitq_xmx_nt, "q4s_fitq_deq_w_i8");
        q4s_check_kernel<q4s_k_fitq_xmx_dense<128>>(q, q4k_fitq_xmx_nt, "q4s_fitq_xmx_dense<128>");
        q4s_check_kernel<q4s_k_fitq_xmx_dense<64>>(q, q4k_fitq_xmx_nt, "q4s_fitq_xmx_dense<64>");
    }
#else
    (void) q;
#endif
}

#endif
