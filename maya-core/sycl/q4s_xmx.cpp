// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4s_xmx.cpp - Multi-Arc Intel XMX prompt GEMM & attention dispatcher (sycl/q4s_xmx.h):
//   - Xe2+ (Battlemage B580/B570/B60, Lunar Lake, PVC, etc.): SG=16 joint_matrix<8, 16, 16> AOT kernels
//     compiled when Q4_SYCL_TARGETS includes an Xe2+ target (-DQ4_SYCL_XMX=1).
//   - Xe1 (Alchemist A770/A750/A580/A380): SG=8 joint_matrix<8, 8, 16> AOT kernels in q4s_xmx_xe1.cpp.
//   - Shared SG=16 F16 prep & MoE slab dequant kernels in q4s_xmx_prep.cpp (compiled for all Q4_SYCL_TARGETS).

#include "q4s_xmx.h"

#include "../gpu/q4a_moe.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

void q4s_gemm(sycl::queue & q, const q4a_mm & a);
void q4s_moe_count(sycl::queue & q, const q4a_moe & a);
void q4s_moe_scan(sycl::queue & q, const q4a_moe & a);
void q4s_moe_fill(sycl::queue & q, const q4a_moe & a);

namespace {

size_t q4s_pf_slab_budget_for_impl(uint64_t vram, bool integrated, size_t l2_bytes) {
    if (integrated) {
        if (vram > 0u && vram < ((uint64_t) 7u << 30)) {
            return (size_t) 12u << 20;
        }
        return (size_t) 16u << 20;
    }
    if (vram == 0u) {
        return (size_t) 16u << 20;
    }
    if (vram >= ((uint64_t) 20u << 30) && l2_bytes >= ((size_t) 32u << 20)) {
        return std::min<size_t>((size_t) 128u << 20, l2_bytes * 4u);
    }
    if (vram >= (uint64_t) 10u << 30) {
        // Discrete 12 GB+ Xe2 cards: keep F16 weight slabs L2-friendly while saving ~40 MiB VRAM scratch.
        return (size_t) 48u << 20;
    }
    if (vram >= (uint64_t) 7u << 30) {
        return (size_t) 16u << 20;
    }
    return (size_t) 12u << 20;
}

const char * q4s_xmx_xe2_emitted_targets() {
#if defined(Q4_SYCL_EMITTED_XE2_TARGETS)
    return Q4_SYCL_EMITTED_XE2_TARGETS;
#else
    return "";
#endif
}

const char * q4s_xmx_generic_emitted_targets() {
#if defined(Q4_SYCL_EMITTED_GENERIC_TARGETS)
    return Q4_SYCL_EMITTED_GENERIC_TARGETS;
#else
    return "";
#endif
}

bool q4s_xmx_xe2_arch_emitted(const char * arch_name) {
#if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16
    if (arch_name == nullptr) {
        return false;
    }
    if (std::strcmp(arch_name, "intel_gpu_bmg_g21") == 0 || std::strcmp(arch_name, "intel_gpu_20_1_4") == 0) {
#    if !defined(Q4_SYCL_XMX_EXPLICIT_ARCHS) || defined(Q4_SYCL_XMX_BMG_G21)
        return true;
#    else
        return false;
#    endif
    }
    if (std::strcmp(arch_name, "intel_gpu_bmg_g31") == 0 || std::strcmp(arch_name, "intel_gpu_20_2_0") == 0) {
#    if defined(Q4_SYCL_XMX_BMG_G31)
        return true;
#    else
        return false;
#    endif
    }
    if (std::strcmp(arch_name, "intel_gpu_lnl_m") == 0 || std::strcmp(arch_name, "intel_gpu_20_4_4") == 0) {
#    if !defined(Q4_SYCL_XMX_EXPLICIT_ARCHS) || defined(Q4_SYCL_XMX_LNL_M)
        return true;
#    else
        return false;
#    endif
    }
    if (std::strcmp(arch_name, "intel_gpu_pvc") == 0 || std::strcmp(arch_name, "intel_gpu_12_60_7") == 0) {
#    if !defined(Q4_SYCL_XMX_EXPLICIT_ARCHS) || defined(Q4_SYCL_XMX_PVC)
        return true;
#    else
        return false;
#    endif
    }
    if (std::strcmp(arch_name, "intel_gpu_pvc_vg") == 0 || std::strcmp(arch_name, "intel_gpu_12_61_7") == 0) {
#    if defined(Q4_SYCL_XMX_PVC_VG)
        return true;
#    else
        return false;
#    endif
    }
    if (std::strcmp(arch_name, "intel_gpu_ptl_h") == 0 || std::strcmp(arch_name, "intel_gpu_30_0_4") == 0) {
#    if defined(Q4_SYCL_XMX_PTL_H)
        return true;
#    else
        return false;
#    endif
    }
    if (std::strcmp(arch_name, "intel_gpu_ptl_u") == 0 || std::strcmp(arch_name, "intel_gpu_30_1_1") == 0) {
#    if defined(Q4_SYCL_XMX_PTL_U)
        return true;
#    else
        return false;
#    endif
    }
    return false;
#else
    (void) arch_name;
    return false;
#endif
}

bool q4s_is_known_xe2_arch_name(const char * arch_name) {
    if (arch_name == nullptr) return false;
    return std::strcmp(arch_name, "intel_gpu_bmg_g21") == 0 || std::strcmp(arch_name, "intel_gpu_20_1_4") == 0 ||
           std::strcmp(arch_name, "intel_gpu_bmg_g31") == 0 || std::strcmp(arch_name, "intel_gpu_20_2_0") == 0 ||
           std::strcmp(arch_name, "intel_gpu_lnl_m") == 0 || std::strcmp(arch_name, "intel_gpu_20_4_4") == 0 ||
           std::strcmp(arch_name, "intel_gpu_pvc") == 0 || std::strcmp(arch_name, "intel_gpu_12_60_7") == 0 ||
           std::strcmp(arch_name, "intel_gpu_pvc_vg") == 0 || std::strcmp(arch_name, "intel_gpu_12_61_7") == 0 ||
           std::strcmp(arch_name, "intel_gpu_ptl_h") == 0 || std::strcmp(arch_name, "intel_gpu_30_0_4") == 0 ||
           std::strcmp(arch_name, "intel_gpu_ptl_u") == 0 || std::strcmp(arch_name, "intel_gpu_30_1_1") == 0;
}

bool q4s_is_known_xe1_arch_name(const char * arch_name) {
    if (arch_name == nullptr) return false;
    return std::strcmp(arch_name, "intel_gpu_acm_g10") == 0 || std::strcmp(arch_name, "intel_gpu_dg2_g10") == 0 ||
           std::strcmp(arch_name, "intel_gpu_12_55_8") == 0 || std::strcmp(arch_name, "intel_gpu_acm_g11") == 0 ||
           std::strcmp(arch_name, "intel_gpu_dg2_g11") == 0 || std::strcmp(arch_name, "intel_gpu_12_56_5") == 0 ||
           std::strcmp(arch_name, "intel_gpu_acm_g12") == 0 || std::strcmp(arch_name, "intel_gpu_dg2_g12") == 0 ||
           std::strcmp(arch_name, "intel_gpu_12_57_0") == 0;
}

const char * q4s_arch_name_of_device(const sycl::device & d) {
#if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
    namespace ex = sycl::ext::oneapi::experimental;
    try {
        if (!d.is_gpu()) {
            return "non_gpu";
        }
        const ex::architecture a = d.get_info<ex::info::device::architecture>();
        switch (a) {
            case ex::architecture::intel_gpu_bmg_g21: return "intel_gpu_bmg_g21";
            case ex::architecture::intel_gpu_bmg_g31: return "intel_gpu_bmg_g31";
            case ex::architecture::intel_gpu_lnl_m: return "intel_gpu_lnl_m";
            case ex::architecture::intel_gpu_pvc: return "intel_gpu_pvc";
            case ex::architecture::intel_gpu_pvc_vg: return "intel_gpu_pvc_vg";
            case ex::architecture::intel_gpu_ptl_h: return "intel_gpu_ptl_h";
            case ex::architecture::intel_gpu_ptl_u: return "intel_gpu_ptl_u";
            case ex::architecture::intel_gpu_acm_g10: return "intel_gpu_acm_g10";
            case ex::architecture::intel_gpu_acm_g11: return "intel_gpu_acm_g11";
            case ex::architecture::intel_gpu_acm_g12: return "intel_gpu_acm_g12";
            case ex::architecture::intel_gpu_mtl_u: return "intel_gpu_mtl_u";
            case ex::architecture::intel_gpu_mtl_h: return "intel_gpu_mtl_h";
            default: return "unknown";
        }
    } catch (const sycl::exception &) {
        return "unknown";
    }
#else
    (void) d;
    return "unknown";
#endif
}

// Exact device-to-emitted-image Xe2+ XMX detection: matches ONLY exact architectures compiled into this binary.
bool q4s_xmx_xe2_ready(sycl::queue & q) {
#if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16 && defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
    try {
        const sycl::device d = q.get_device();
        if (!d.is_gpu()) {
            return false;
        }
        return q4s_xmx_xe2_arch_emitted(q4s_arch_name_of_device(d));
    } catch (const sycl::exception &) {
        return false;
    }
#else
    (void) q;
    return false;
#endif
}

}  // namespace

q4s_xmx_image_info q4s_xmx_image_status_for_arch(const char * arch_name) {
    q4s_xmx_image_info info{};
    info.device_arch             = arch_name != nullptr ? arch_name : "unknown";
    info.emitted_xe2_targets     = q4s_xmx_xe2_emitted_targets();
    info.emitted_xe1_targets     = q4s_xmx_xe1_emitted_targets();
    info.emitted_generic_targets = q4s_xmx_generic_emitted_targets();
    info.xe2_matched             = q4s_xmx_xe2_arch_emitted(info.device_arch);
    info.xe1_matched             = q4s_xmx_xe1_arch_emitted(info.device_arch);
    info.xmx_ready               = info.xe2_matched || info.xe1_matched;
    const bool has_generic       = info.emitted_generic_targets != nullptr && info.emitted_generic_targets[0] != '\0';
    if (info.xe2_matched) {
        info.fallback_reason = "exact_xe2_aot";
    } else if (info.xe1_matched) {
        info.fallback_reason = "exact_xe1_aot";
    } else if (!has_generic) {
        info.fallback_reason = "no_compatible_image";
    } else {
#if Q4_SYCL_SG != 16
        info.fallback_reason = "non_sg16_build_generic_fallback";
#elif !defined(Q4_SYCL_HAS_XMX) && !defined(Q4_SYCL_XMX)
        info.fallback_reason = "xmx_not_built_generic_fallback";
#else
        if (q4s_is_known_xe2_arch_name(info.device_arch)) {
            info.fallback_reason = "xe2_arch_not_in_emitted_images_generic_fallback";
        } else if (q4s_is_known_xe1_arch_name(info.device_arch)) {
            info.fallback_reason = "xe1_arch_not_in_emitted_images_generic_fallback";
        } else {
            info.fallback_reason = "non_xmx_or_unknown_arch_generic_fallback";
        }
#endif
    }
    return info;
}

q4s_xmx_image_info q4s_xmx_image_status(sycl::queue & q) {
    try {
        return q4s_xmx_image_status_for_arch(q4s_arch_name_of_device(q.get_device()));
    } catch (const sycl::exception &) {
        return q4s_xmx_image_status_for_arch("unknown");
    }
}

size_t q4s_xmx_pf_slab_budget_for(uint64_t vram_bytes, bool integrated, size_t l2_bytes) {
    return q4s_pf_slab_budget_for_impl(vram_bytes, integrated, l2_bytes);
}

bool q4s_xmx_ready(sycl::queue & q) { return q4s_xmx_xe2_ready(q) || q4s_xmx_xe1_ready(q); }

#if (defined(Q4_SYCL_HAS_XMX) || defined(Q4_SYCL_XMX)) && Q4_SYCL_SG == 16

#    if defined(Q4_SYCL_XMX)
template <int NT, uint32_t TYPE> class q4s_k_xmx_gemm;
template <int NT, uint32_t TYPE> class q4s_k_xmx_pf;
template <bool FP22> class q4s_k_xmx_hgemm;
class q4s_k_xmx_head_hgemm;
class q4s_k_xmx_hcmix4;
class q4s_k_xmx_pf_hgemm;
template <bool Q_SPLIT> class q4s_k_xmx_attn_pf;
class q4s_k_xmx_glm53_mla_attn;
#    endif

namespace {

constexpr size_t  q4s_align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }
constexpr int32_t q4s_pad32(int32_t n) { return (n + 31) & ~31; }
constexpr int32_t q4s_tc_slab_rows = 4096;

size_t q4s_tc_f16_budget(size_t l2_bytes) {
    // Derive dense TC weight slab budget from device cache size (fallback: 8 MiB F16 / 4 MiB FP22).
    // Half of L2 rounded down to a 4 MiB multiple yields exact 8 MiB on 16-22 MiB L2 (Arc A770 / B580's 18 MiB),
    // scales up to 12-32 MiB on larger L2s (B60 / PVC / Xe3), and scales down to 2-4 MiB on small caches.
    if (l2_bytes == 0u) {
        return (size_t) 8u << 20;
    }
    const size_t half = l2_bytes / 2u;
    size_t       f16_b;
    if (half >= ((size_t) 8u << 20)) {
        f16_b = half & ~(((size_t) 4u << 20) - 1u);
    } else if (half >= ((size_t) 2u << 20)) {
        f16_b = half & ~(((size_t) 1u << 20) - 1u);
    } else {
        f16_b = (size_t) 2u << 20;
    }
    if (f16_b > ((size_t) 32u << 20)) {
        f16_b = (size_t) 32u << 20;
    }
    return f16_b;
}

int32_t q4s_tc_slab_for(int32_t n_out, int32_t ldk, bool fp22, size_t l2_bytes = 0, size_t budget_scale = 1u) {
    const size_t  f16_b    = q4s_tc_f16_budget(l2_bytes);
    const size_t  base     = fp22 ? (f16_b / 2u) : f16_b;
    const size_t  budget   = budget_scale > 1u ? base / budget_scale : base;
    const size_t  rows     = budget / ((size_t) ldk * sizeof(uint16_t));
    int32_t       slab     = (int32_t) (rows & ~(size_t) 127u);
    if (slab < 256) {
        slab = 256;
    }
    const int32_t max_rows = f16_b > ((size_t) 8u << 20) ? 8192 : q4s_tc_slab_rows;
    if (slab > max_rows) {
        slab = max_rows;
    }
    return std::min<int32_t>(n_out, slab);
}

size_t q4s_pf_slab_budget(const sycl::queue & q, size_t l2_bytes = 0) {
    try {
        const sycl::device dev  = q.get_device();
        const uint64_t     vram = dev.get_info<sycl::info::device::global_mem_size>();
#if defined(__clang__)
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(_MSC_VER)
#    pragma warning(push)
#    pragma warning(disable : 4996)
#endif
        const bool integrated = dev.get_info<sycl::info::device::host_unified_memory>();
#if defined(__clang__)
#    pragma clang diagnostic pop
#elif defined(_MSC_VER)
#    pragma warning(pop)
#endif
        return q4s_pf_slab_budget_for_impl(vram, integrated, l2_bytes);
    } catch (const sycl::exception &) {
        return (size_t) 16u << 20;
    }
}

bool q4s_hcmix4_ok(const q4a_hc_mix & a) {
    const int32_t ldk = (a.w_up.n_in + 63) & ~63;
    return a.hc == 4 && a.n_embd > 0 && (a.n_embd % 8) == 0 &&
           (size_t) a.hc * (size_t) a.n_embd * (size_t) ldk * sizeof(uint16_t) <= (16u << 20);
}

int32_t q4s_pf_exp_cap(const q4a_mm & a, int32_t n_exp_hint) {
    int32_t cap = std::min<int32_t>(std::max<int32_t>(1, a.n_tiles), std::max<int32_t>(1, a.T));
    if (n_exp_hint > 0 && n_exp_hint < cap) {
        cap = n_exp_hint;
    }
    return std::max<int32_t>(1, cap);
}

int32_t q4s_pf_slab_e_for(int32_t exp_cap, int32_t nr_pad, int32_t ldk, size_t w_budget, int32_t se_max = 32) {
    const size_t per_exp = (size_t) nr_pad * (size_t) ldk * sizeof(uint16_t) + (size_t) nr_pad * sizeof(float) + 512u;
    int32_t      se      = per_exp > 0 ? (int32_t) (w_budget / per_exp) : 1;
    if (se < 1) {
        se = 1;
    }
    if (se > exp_cap) {
        se = exp_cap;
    }
    if (se > se_max) {
        se = se_max;
    }
    return se;
}

size_t q4s_pf_bytes_for(const q4a_mm & a, int32_t se, int32_t n_exp_hint) {
    const int32_t exp_cap = q4s_pf_exp_cap(a, n_exp_hint);
    const int32_t ldk     = (a.w.n_in + 63) & ~63;
    const int32_t t_pad   = (a.T + 63) & ~63;
    const int32_t nr_pad  = q4s_pad32(a.w.n_out);
    const int32_t n_slabs = (exp_cap + se - 1) / se;
    const size_t  xb      = q4s_align256((size_t) t_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  csb     = q4s_align256((size_t) t_pad * sizeof(float));
    const size_t  wb      = q4s_align256((size_t) se * (size_t) nr_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  wrb     = q4s_align256((size_t) se * (size_t) nr_pad * sizeof(float));
    const size_t  mb      = q4s_align256(((size_t) std::max<int32_t>(1, a.n_tiles) * 2u + 4u * (size_t) n_slabs + 1u) *
                                         sizeof(int32_t));
    return xb + csb + wb + wrb + mb;
}

inline q4a_mm hc_mix_gemm_args(const q4a_hc_mix & a, float * gate) {
    q4a_mm gm{};
    gm.w     = a.w_up;
    gm.x     = a.lo;
    gm.ldx   = a.ldl;
    gm.y     = gate;
    gm.ldy   = a.hc * a.n_embd;
    gm.T     = a.T;
    gm.epi   = q4_epi_scale;
    gm.alpha = a.w_up.scale;
    return gm;
}

#    if defined(Q4_SYCL_XMX)

constexpr size_t q4s_xmx_lds = (size_t) 64 * Q4_SYCL_XMX_WS * sizeof(uint16_t) +
                               (size_t) Q4_SYCL_XMX_RK * Q4_SYCL_XMX_XS * sizeof(uint16_t) +
                               (size_t) 2 * 64 * sizeof(float) + (size_t) 16 * 128 * sizeof(float) + 128;

constexpr size_t q4s_hgemm_lds_f16  = (size_t) 16 * 128 * sizeof(float) + 128u;
constexpr size_t q4s_hgemm_lds_fp22 = (size_t) 32 * 128 * sizeof(float) + 128u;
constexpr size_t q4s_hcmix4_lds     = (size_t) 16 * 512 * sizeof(float) + 128u;
constexpr size_t q4s_pf_hgemm_lds   = (size_t) 8 * 128 * sizeof(float) + 128u;
constexpr int    q4s_pf_hgemm_nt    = 128;

template <bool Q_SPLIT> constexpr size_t q4s_attn_pf_lds() {
    constexpr size_t kv_halfs  = (size_t) Q4_SYCL_APF_BK * Q4_SYCL_APF_QSTR;
    constexpr size_t q_halfs   = (Q_SPLIT ? 2u : 1u) * (size_t) Q4_SYCL_APF_BM * Q4_SYCL_APF_QSTR;
    constexpr size_t p_halfs   = (Q_SPLIT ? 2u : 1u) * (size_t) Q4_SYCL_APF_BM * Q4_SYCL_APF_PSTR;
    constexpr size_t wb_floats = (Q_SPLIT ? 2u : 1u) * 16u * 128u;
    return (kv_halfs + q_halfs + p_halfs) * sizeof(uint16_t) +
           (wb_floats + 3u * Q4_SYCL_APF_BM) * sizeof(float) +
           (size_t) (Q4_SYCL_APF_BK * 3 + Q4_SYCL_APF_BQ * 3 + Q4_SYCL_APF_BQ * 3 + 4) * sizeof(int32_t) +
           (size_t) (2 * Q4_SYCL_APF_BK + Q4_SYCL_APF_BQ) * sizeof(void *) + Q4_SYCL_APF_BK + 512u;
}

template <int NT, uint32_t TYPE> void q4s_xmx_gemm_legacy(sycl::queue & q, const q4a_mm & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc  lds(q4s_lds_size(q4s_xmx_lds), h);
        const size_t gx = (size_t) ((a.w.n_out + 63) / 64);
        const size_t gy = (size_t) ((a.T + 63) / 64);
        h.parallel_for<q4s_k_xmx_gemm<NT, TYPE>>(q4s_range(gx, gy, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
            q4s_xmx_body<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

template <int NT, uint32_t TYPE> void q4s_xmx_pf_legacy(sycl::queue & q, const q4a_mm & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc  lds(q4s_lds_size(q4s_xmx_lds), h);
        const size_t gx = (size_t) ((a.w.n_out + 63) / 64);
        h.parallel_for<q4s_k_xmx_pf<NT, TYPE>>(q4s_range(gx, (size_t) a.n_tiles, 1, NT),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                   q4s_pf_xmx_body<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                               });
    });
}

template <bool FP22> void launch_hgemm(sycl::queue & q, const q4s_xmx::tc_gemm_args & a) {
    constexpr size_t lds_bytes = FP22 ? q4s_hgemm_lds_fp22 : q4s_hgemm_lds_f16;
    constexpr int    bn        = FP22 ? Q4_SYCL_TC_FP22_BN : Q4_SYCL_TC_BN;
    const size_t     gx        = (size_t) ((a.n_rows + Q4_SYCL_TC_BM - 1) / Q4_SYCL_TC_BM);
    const size_t     gy        = (size_t) ((a.mm.T + bn - 1) / bn);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_xmx_hgemm<FP22>>(q4s_range(gx, gy, 1, Q4_TC_NT),
                                              [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                                  q4s_xmx::xmx_hgemm_body<FP22>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                              });
    });
}

void launch_head_hgemm(sycl::queue & q, const q4s_xmx::head_hgemm_args & a) {
    const size_t gx = (size_t) ((a.n_out + Q4_SYCL_TC_BM - 1) / Q4_SYCL_TC_BM);
    const size_t gy = (size_t) ((a.T + Q4_SYCL_TC_BN - 1) / Q4_SYCL_TC_BN);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4s_hgemm_lds_f16), h);
        h.parallel_for<q4s_k_xmx_head_hgemm>(q4s_range(gx, gy, (size_t) a.H, Q4_TC_NT),
                                             [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                                 q4s_xmx::xmx_head_hgemm_body(q4_item(ndi), q4s_lds_ptr(lds), a);
                                             });
    });
}

void launch_hcmix4(sycl::queue & q, const q4s_xmx::tc_hcmix_args & a) {
    const size_t gx = (size_t) ((a.n_embd + 31) / 32);
    const size_t gy = (size_t) ((a.T + 127) / 128);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4s_hcmix4_lds), h);
        h.parallel_for<q4s_k_xmx_hcmix4>(q4s_range(gx, gy, 1, Q4_TC_NT),
                                         [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                             q4s_xmx::xmx_hcmix4_body(q4_item(ndi), q4s_lds_ptr(lds), a);
                                         });
    });
}

void launch_pf_hgemm(sycl::queue & q, const q4s_xmx::pf_hgemm_args & a, int32_t gy) {
    const size_t gx = (size_t) ((a.mm.w.n_out + Q4_SYCL_PF_BM - 1) / Q4_SYCL_PF_BM);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4s_pf_hgemm_lds), h);
        h.parallel_for<q4s_k_xmx_pf_hgemm>(q4s_range(gx, (size_t) gy, 1, q4s_pf_hgemm_nt),
                                           [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_pf_hgemm_nt) {
                                               q4s_xmx::xmx_pf_hgemm_body(q4_item(ndi), q4s_lds_ptr(lds), a);
                                           });
    });
}

template <bool Q_SPLIT> void launch_attn_pf(sycl::queue & q, const q4a_attn & a) {
    const size_t n_qblk = (size_t) ((a.seq.T_cap + Q4_SYCL_APF_BQ - 1) / Q4_SYCL_APF_BQ);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4s_attn_pf_lds<Q_SPLIT>()), h);
        h.parallel_for<q4s_k_xmx_attn_pf<Q_SPLIT>>(
            q4s_range(n_qblk, (size_t) a.kv.nkv, 1, Q4_SYCL_APF_NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_SYCL_APF_NT) {
                q4s_xmx::xmx_attn_pf_body<Q_SPLIT>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}
#    endif

}  // namespace

int32_t q4s_xmx_moe_min_t(sycl::queue & q) {
    if (!q4s_xmx_ready(q)) {
        return 0x7fffffff;
    }
    const char * ge = std::getenv("MAYA_Q4_GPU_GEMM");
    if (ge != nullptr && (std::strcmp(ge, "canon") == 0 || std::strcmp(ge, "gemv") == 0)) {
        return 0x7fffffff;
    }
    uint64_t env_t = 0u;
    if (q4s_parse_u64(std::getenv("MAYA_SYCL_XMX_MOE_MIN_T"), env_t) && env_t > 0u) {
        return env_t > 0x7fffffffu ? 0x7fffffff : (int32_t) env_t;
    }
    return q4s_xmx_xe2_ready(q) ? 16 : 64;
}

int32_t q4s_xmx_head_min_t(sycl::queue & q) {
    if (!q4s_xmx_ready(q)) {
        return 0x7fffffff;
    }
    const char * ge = std::getenv("MAYA_Q4_GPU_GEMM");
    if (ge != nullptr && (std::strcmp(ge, "canon") == 0 || std::strcmp(ge, "gemv") == 0)) {
        return 0x7fffffff;
    }
    uint64_t env_t = 0u;
    if (q4s_parse_u64(std::getenv("MAYA_SYCL_XMX_HEAD_MIN_T"), env_t) && env_t > 0u) {
        return env_t > 0x7fffffffu ? 0x7fffffff : (int32_t) env_t;
    }
    return q4s_xmx_xe2_ready(q) ? 16 : 32;
}

size_t q4s_xmx_gemm_tc_bytes(const q4a_mm & a, bool fp22, size_t l2_bytes) {
    const int32_t ldk      = (a.w.n_in + 63) & ~63;
    const int32_t t_pad    = q4s_pad32(a.T);
    const int32_t slab     = q4s_tc_slab_for(a.w.n_out, ldk, fp22, l2_bytes);
    const int32_t slab_pad = q4s_pad32(slab);
    const size_t  mult     = fp22 ? 2u : 1u;
    const size_t  xb       = q4s_align256((size_t) t_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  csb      = q4s_align256((size_t) t_pad * sizeof(float));
    const size_t  wb       = q4s_align256((size_t) slab_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  wrb      = q4s_align256((size_t) slab_pad * sizeof(float));
    return mult * xb + csb + mult * wb + wrb;
}

void q4s_xmx_gemm_tc(sycl::queue & q, const q4a_mm & a, void * scratch, size_t scratch_bytes, bool fp22, bool reuse_x,
                     size_t l2_bytes) {
    q4a_check_gemm(a, "gemm_tc");
    if (a.w.n_out == 0 || a.T <= 0) {
        return;
    }
    const bool   xe2       = q4s_xmx_xe2_ready(q);
    const size_t need      = q4s_xmx_gemm_tc_bytes(a, fp22, l2_bytes);
    const size_t lds_need  = fp22 ? q4s_hgemm_lds_fp22 : q4s_hgemm_lds_f16;
    if (scratch == nullptr || scratch_bytes < need || (xe2 && !q4s_slm_fits(q, lds_need))) {
        if (xe2 && q4s_slm_fits(q, q4s_xmx_lds)) {
            q4s_xmx_gemm(q, a);
        } else {
            q4s_gemm(q, a);
        }
        return;
    }
    const int32_t ldk      = (a.w.n_in + 63) & ~63;
    const int32_t t_pad    = q4s_pad32(a.T);
    const int32_t slab     = q4s_tc_slab_for(a.w.n_out, ldk, fp22, l2_bytes);
    const int32_t slab_pad = q4s_pad32(slab);
    const size_t  xb       = q4s_align256((size_t) t_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  csb      = q4s_align256((size_t) t_pad * sizeof(float));
    const size_t  wb       = q4s_align256((size_t) slab_pad * (size_t) ldk * sizeof(uint16_t));

    uint8_t *  p      = static_cast<uint8_t *>(scratch);
    uint16_t * x16    = reinterpret_cast<uint16_t *>(p); p += xb;
    uint16_t * x16_lo = fp22 ? reinterpret_cast<uint16_t *>(p) : nullptr; if (fp22) p += xb;
    float *    inv_cs = reinterpret_cast<float *>(p); p += csb;
    uint16_t * w16    = reinterpret_cast<uint16_t *>(p); p += wb;
    uint16_t * w16_lo = fp22 ? reinterpret_cast<uint16_t *>(p) : nullptr; if (fp22) p += wb;
    float *    inv_wr = reinterpret_cast<float *>(p);

    if (!reuse_x) {
        q4a_tc_x xa{};
        xa.x      = a.x;
        xa.ldx    = a.ldx;
        xa.n_in   = a.w.n_in;
        xa.ldk    = ldk;
        xa.T      = a.T;
        xa.x16    = x16;
        xa.x16_lo = x16_lo;
        xa.inv_cs = inv_cs;
        q4s_prep_x_to_f16(q, xa, t_pad, fp22);
    }

    const int32_t is_f8 = (a.w.type == q4::T_F8_E4M3) ? 1 : 0;
    for (int32_t r0 = 0; r0 < a.w.n_out; r0 += slab) {
        const int32_t nr     = std::min<int32_t>(slab, a.w.n_out - r0);
        const int32_t nr_pad = q4s_pad32(nr);
        q4a_tc_w      wa{};
        wa.w       = a.w;
        wa.row_off = r0;
        wa.n_rows  = nr;
        wa.ldk     = ldk;
        wa.w16     = w16;
        wa.w16_lo  = w16_lo;
        wa.inv_wr  = inv_wr;
        q4s_prep_w_to_f16(q, wa, nr_pad, fp22);

        q4s_xmx::tc_gemm_args ga{};
        ga.mm      = a;
        ga.w16     = w16;
        ga.w16_lo  = w16_lo;
        ga.inv_wr  = inv_wr;
        ga.x16     = x16;
        ga.x16_lo  = x16_lo;
        ga.inv_cs  = inv_cs;
        ga.row_off = r0;
        ga.n_rows  = nr;
        ga.nr_pad  = nr_pad;
        ga.t_pad   = t_pad;
        ga.ldk     = ldk;
        ga.is_f8   = is_f8;
        if (xe2) {
#    if defined(Q4_SYCL_XMX)
            if (fp22) {
                launch_hgemm<true>(q, ga);
            } else {
                launch_hgemm<false>(q, ga);
            }
#    endif
        } else {
            q4s_xe1_hgemm(q, ga, fp22);
        }
    }
}

size_t q4s_xmx_pf_tc_bytes(const q4a_mm & a, int32_t n_exp_hint, size_t l2_bytes, const sycl::queue * q) {
    const int32_t exp_cap  = q4s_pf_exp_cap(a, n_exp_hint);
    const int32_t ldk      = (a.w.n_in + 63) & ~63;
    const int32_t nr_pad   = q4s_pad32(a.w.n_out);
    const size_t  w_budget = (q != nullptr) ? q4s_pf_slab_budget(*q, l2_bytes)
                                            : q4s_pf_slab_budget_for_impl(0u, false, l2_bytes);
    const int32_t se_max   = w_budget > ((size_t) 64u << 20) ? 64 : 32;
    const int32_t se       = q4s_pf_slab_e_for(exp_cap, nr_pad, ldk, w_budget, se_max);
    return q4s_pf_bytes_for(a, se, n_exp_hint);
}

size_t q4s_xmx_pf_tc_min_bytes(const q4a_mm & a, int32_t n_exp_hint) { return q4s_pf_bytes_for(a, 1, n_exp_hint); }

void q4s_xmx_pf_tc(sycl::queue & q, const q4a_mm & a, void * scratch, size_t scratch_bytes, bool reuse_x,
                   int32_t n_exp_hint, size_t l2_bytes, int32_t x_div, bool reuse_slab, int32_t * live_slabs_io,
                   bool recording) {
    q4a_check_pf_gemm(a, "gemm_pf_tc");
    if (a.w.n_out == 0 || a.T <= 0 || a.n_tiles <= 0) {
        return;
    }
    if (a.max_experts <= 0) {
        throw q4::error("q4s_xmx_pf_tc: grouped launch requires positive max_experts");
    }
    const bool    xe2     = q4s_xmx_xe2_ready(q);
    const int32_t exp_cap = q4s_pf_exp_cap(a, n_exp_hint);
    const int32_t ldk     = (a.w.n_in + 63) & ~63;
    const int32_t t_pad   = (a.T + 63) & ~63;
    const int32_t nr_pad  = q4s_pad32(a.w.n_out);
    const size_t  xb      = q4s_align256((size_t) t_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  csb     = q4s_align256((size_t) t_pad * sizeof(float));
    const size_t  min_b   = q4s_pf_bytes_for(a, 1, n_exp_hint);
    if (scratch == nullptr || scratch_bytes < min_b || (xe2 && !q4s_slm_fits(q, q4s_pf_hgemm_lds))) {
        if (xe2 && x_div <= 1 && q4s_slm_fits(q, q4s_xmx_lds)) {
            q4s_xmx_pf_gemm(q, a);
        } else {
            q4s_gemm(q, a);
        }
        return;
    }
    const size_t  rem_b      = scratch_bytes - xb - csb;
    const size_t  dev_budget = q4s_pf_slab_budget(q, l2_bytes);
    const size_t  w_cap      = std::min<size_t>(rem_b > 65536u ? rem_b - 65536u : 0u, dev_budget);
    const int32_t se_max     = dev_budget > ((size_t) 64u << 20) ? 64 : 32;
    int32_t       se         = q4s_pf_slab_e_for(exp_cap, nr_pad, ldk, w_cap, se_max);
    while (se > 1 && q4s_pf_bytes_for(a, se, n_exp_hint) > scratch_bytes) {
        se = std::max<int32_t>(1, se / 2);
    }
    const int32_t n_slabs = (exp_cap + se - 1) / se;
    const size_t  wb      = q4s_align256((size_t) se * (size_t) nr_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  wrb     = q4s_align256((size_t) se * (size_t) nr_pad * sizeof(float));

    uint8_t *  p         = static_cast<uint8_t *>(scratch);
    uint16_t * x16       = reinterpret_cast<uint16_t *>(p); p += xb;
    float *    ics       = reinterpret_cast<float *>(p);    p += csb;
    uint16_t * w16       = reinterpret_cast<uint16_t *>(p); p += wb;
    float *    inv_wr    = reinterpret_cast<float *>(p);    p += wrb;
    int32_t *  uniq_exp  = reinterpret_cast<int32_t *>(p);
    int32_t *  tile_eloc = uniq_exp + a.n_tiles;
    int32_t *  slab_u0   = tile_eloc + a.n_tiles;
    int32_t *  slab_un   = slab_u0 + n_slabs;
    int32_t *  slab_t0   = slab_un + n_slabs;
    int32_t *  slab_t1   = slab_t0 + n_slabs;

    if (!reuse_x) {
        q4s_xmx::pf_x_args xa{};
        xa.x      = a.x;
        xa.cols   = a.cols;
        xa.ldx    = a.ldx;
        xa.n_in   = a.w.n_in;
        xa.ldk    = ldk;
        xa.T      = a.T;
        xa.x16    = x16;
        xa.inv_cs = ics;
        const int32_t slot_lim = (a.max_slots > 0) ? a.max_slots : a.T;
        xa.x_div     = x_div > 1 ? x_div : 1;
        xa.x_rows    = (xa.x_div > 1) ? ((slot_lim + xa.x_div - 1) / xa.x_div) : slot_lim;
        xa.max_slots = slot_lim;
        q4s_prep_pf_x_to_f16(q, xa, t_pad);
    }

    int32_t live_slabs = n_slabs;
    if (reuse_slab && live_slabs_io != nullptr && *live_slabs_io >= 0) {
        live_slabs = std::min<int32_t>(n_slabs, *live_slabs_io);
        if (live_slabs <= 0) {
            return;
        }
    } else {
        q4s_xmx::pf_prep_args pr{};
        pr.tiles       = a.tiles;
        pr.n_tiles     = a.n_tiles;
        pr.slab_e      = se;
        pr.n_slabs     = n_slabs;
        pr.max_experts = a.max_experts;
        pr.total_cols  = a.T;
        pr.uniq_exp    = uniq_exp;
        pr.tile_eloc   = tile_eloc;
        pr.slab_u0     = slab_u0;
        pr.slab_un     = slab_un;
        pr.slab_t0     = slab_t0;
        pr.slab_t1     = slab_t1;
        q4s_prep_pf_slab_prep(q, pr);

        // Never issue a host-blocking readback while recording a command graph; keep the bounded device grid
        // (empty slabs exit immediately inside prep_pf_w_slab and pf_hgemm).
        if (!recording && n_slabs > 4 && a.T >= 16) {
            int32_t n_u = exp_cap;
            q.memcpy(&n_u, slab_t1 + n_slabs, sizeof(int32_t)).wait_and_throw();
            if (n_u <= 0) {
                if (live_slabs_io != nullptr) *live_slabs_io = 0;
                return;
            }
            live_slabs = std::min<int32_t>(n_slabs, (n_u + se - 1) / se);
        }
        if (live_slabs_io != nullptr) {
            *live_slabs_io = live_slabs;
        }
    }

    const int32_t max_tiles_slab = std::min<int32_t>(a.n_tiles, se + a.T / 64 + 1);
    const int32_t is_f8          = (a.w.type == q4::T_F8_E4M3) ? 1 : 0;

    for (int32_t s = 0; s < live_slabs; ++s) {
        q4s_xmx::pf_wslab_args wa{};
        wa.w           = a.w;
        wa.uniq_exp    = uniq_exp;
        wa.slab_u0     = slab_u0;
        wa.slab_un     = slab_un;
        wa.w16         = w16;
        wa.inv_wr      = inv_wr;
        wa.slab_idx    = s;
        wa.slab_e      = se;
        wa.nr_pad      = nr_pad;
        wa.ldk         = ldk;
        wa.max_experts = a.max_experts;
        q4s_prep_pf_w_slab(q, wa);

        q4s_xmx::pf_hgemm_args ha{};
        ha.mm        = a;
        ha.w16       = w16;
        ha.inv_wr    = inv_wr;
        ha.x16       = x16;
        ha.inv_cs    = ics;
        ha.tile_eloc = tile_eloc;
        ha.slab_t0   = slab_t0;
        ha.slab_t1   = slab_t1;
        ha.slab_idx  = s;
        ha.nr_pad    = nr_pad;
        ha.ldk       = ldk;
        ha.is_f8     = is_f8;
        if (xe2) {
#    if defined(Q4_SYCL_XMX)
            launch_pf_hgemm(q, ha, max_tiles_slab);
#    endif
        } else {
            q4s_xe1_pf_hgemm(q, ha, max_tiles_slab);
        }
    }
}

size_t q4s_xmx_head_mm_tc_bytes(const q4_wdesc & w, int32_t H, int32_t T) {
    if (H <= 0 || T <= 0 || w.n_in <= 0 || w.n_out <= 0) {
        return 0;
    }
    const int32_t ldk    = (w.n_in + 63) & ~63;
    const int32_t t_pad  = q4s_pad32(T);
    const int32_t nr_pad = q4s_pad32(w.n_out);
    const size_t  xb     = q4s_align256((size_t) H * (size_t) t_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  csb    = q4s_align256((size_t) H * (size_t) t_pad * sizeof(float));
    const size_t  wb     = q4s_align256((size_t) H * (size_t) nr_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  wrb    = q4s_align256((size_t) H * (size_t) nr_pad * sizeof(float));
    return xb + csb + wb + wrb;
}

bool q4s_xmx_head_mm_tc(sycl::queue & q, const q4_wdesc & w, int32_t H, int32_t T, const float * x, int32_t ldx_h,
                        float * out, int32_t ldy_h, void * scratch, size_t scratch_bytes, size_t l2_bytes) {
    if (H <= 0 || T <= 0 || w.n_in <= 0 || w.n_out <= 0 || w.data == nullptr || x == nullptr || out == nullptr) {
        return false;
    }
    int qk = 0, qb = 0;
    if (!q4d_block_of(w.type, qk, qb) || (w.n_in % qk) != 0) {
        return false;
    }
    if (!q4s_xmx_ready(q) || T < q4s_xmx_head_min_t(q)) {
        return false;
    }
    const bool xe2 = q4s_xmx_xe2_ready(q);
    if (xe2 && !q4s_slm_fits(q, q4s_hgemm_lds_f16)) {
        return false;
    }
    const size_t batch_need = q4s_xmx_head_mm_tc_bytes(w, H, T);
    if (xe2 && scratch != nullptr && scratch_bytes >= batch_need && batch_need > 0u) {
#    if defined(Q4_SYCL_XMX)
        const int32_t ldk    = (w.n_in + 63) & ~63;
        const int32_t t_pad  = q4s_pad32(T);
        const int32_t nr_pad = q4s_pad32(w.n_out);
        const size_t  xb     = q4s_align256((size_t) H * (size_t) t_pad * (size_t) ldk * sizeof(uint16_t));
        const size_t  csb    = q4s_align256((size_t) H * (size_t) t_pad * sizeof(float));
        const size_t  wb     = q4s_align256((size_t) H * (size_t) nr_pad * (size_t) ldk * sizeof(uint16_t));

        uint8_t *  p      = static_cast<uint8_t *>(scratch);
        uint16_t * x16    = reinterpret_cast<uint16_t *>(p); p += xb;
        float *    inv_cs = reinterpret_cast<float *>(p);    p += csb;
        uint16_t * w16    = reinterpret_cast<uint16_t *>(p); p += wb;
        float *    inv_wr = reinterpret_cast<float *>(p);

        q4s_xmx::head_x_args xa{};
        xa.x      = x;
        xa.H      = H;
        xa.T      = T;
        xa.t_pad  = t_pad;
        xa.ldx_h  = ldx_h;
        xa.n_in   = w.n_in;
        xa.ldk    = ldk;
        xa.x16    = x16;
        xa.inv_cs = inv_cs;
        q4s_prep_head_x_to_f16(q, xa);

        q4s_xmx::head_w_args wa{};
        wa.w      = w;
        wa.H      = H;
        wa.nr_pad = nr_pad;
        wa.ldk    = ldk;
        wa.w16    = w16;
        wa.inv_wr = inv_wr;
        q4s_prep_head_w_to_f16(q, wa);

        q4s_xmx::head_hgemm_args ha{};
        ha.w16    = w16;
        ha.inv_wr = inv_wr;
        ha.x16    = x16;
        ha.inv_cs = inv_cs;
        ha.out    = out;
        ha.H      = H;
        ha.T      = T;
        ha.t_pad  = t_pad;
        ha.n_out  = w.n_out;
        ha.nr_pad = nr_pad;
        ha.ldk    = ldk;
        ha.ldy_h  = ldy_h;
        ha.scale  = w.scale;
        launch_head_hgemm(q, ha);
        return true;
#    endif
    }
    // Per-head XMX fallback (Xe1 or smaller scratch).
    q4a_mm gm{};
    gm.w               = w;
    gm.w.experts       = nullptr;
    gm.w.expert_stride = 0;
    gm.ldx             = H * ldx_h;
    gm.ldy             = H * ldy_h;
    gm.T               = T;
    gm.epi             = (w.scale != 1.0f && w.type != q4::T_F8_E4M3) ? q4_epi_scale : q4_epi_none;
    gm.alpha           = w.scale;
    const size_t one_need = q4s_xmx_gemm_tc_bytes(gm, false, l2_bytes);
    if (scratch == nullptr || scratch_bytes < one_need) {
        return false;
    }
    for (int32_t h = 0; h < H; ++h) {
        gm.w.data = w.data + (uint64_t) h * w.expert_stride;
        gm.x      = x + (size_t) h * (size_t) ldx_h;
        gm.y      = out + (size_t) h * (size_t) ldy_h;
        q4s_xmx_gemm_tc(q, gm, scratch, scratch_bytes, false, false, l2_bytes);
    }
    return true;
}

static size_t q4s_moe_dispatch_header_bytes(int32_t n_expert, int32_t T, int32_t top_k, int32_t & out_max_tiles) {
    const int64_t slots = (int64_t) T * (int64_t) top_k;
    int64_t       mt    = (slots + 63) / 64 + (int64_t) n_expert;
    if (mt < 1) {
        mt = 1;
    }
    out_max_tiles = (int32_t) mt;
    const size_t cb = q4s_align256((size_t) std::max<int32_t>(1, n_expert) * sizeof(int32_t));
    const size_t tb = q4s_align256((size_t) out_max_tiles * 3u * sizeof(int32_t));
    const size_t bb = q4s_align256((size_t) std::max<int64_t>(1, slots) * sizeof(int32_t));
    return cb + tb + bb;
}

size_t q4s_xmx_moe_grouped_bytes(const q4_wdesc & w, int32_t n_expert, int32_t T, int32_t top_k, size_t l2_bytes,
                                 const sycl::queue * q) {
    if (n_expert <= 0 || T <= 0 || top_k <= 0 || w.n_in <= 0 || w.n_out <= 0) {
        return 0;
    }
    const int64_t slots = (int64_t) T * (int64_t) top_k;
    if (slots > 65535) {
        return 0;
    }
    int32_t      max_tiles = 0;
    const size_t hdr       = q4s_moe_dispatch_header_bytes(n_expert, T, top_k, max_tiles);
    q4a_mm       gm{};
    gm.w       = w;
    gm.T       = (int32_t) slots;
    gm.n_tiles = max_tiles;
    return hdr + q4s_xmx_pf_tc_bytes(gm, n_expert, l2_bytes, q);
}

bool q4s_xmx_moe_grouped_can_run(sycl::queue & q, const q4_wdesc & w, int32_t n_expert, int32_t T, int32_t top_k,
                                 const int32_t * sel_idx, const float * x, int32_t ldx, bool x_per_slot,
                                 const float * y, int32_t ldy, void * scratch, size_t scratch_bytes) {
    if (n_expert <= 0 || T <= 0 || T > 65535 || top_k <= 0 || top_k > n_expert || w.n_in <= 0 || w.n_out <= 0 ||
        sel_idx == nullptr || x == nullptr || y == nullptr || ldx < w.n_in || ldy < w.n_out ||
        (w.data == nullptr && w.experts == nullptr) || w.row_bytes == 0u) {
        return false;
    }
    const int64_t slots = (int64_t) T * (int64_t) top_k;
    if (slots <= 0 || slots > 65535 || !q4s_xmx_ready(q) || T < q4s_xmx_moe_min_t(q)) {
        return false;
    }
    int qk = 0, qb = 0;
    if (!q4d_block_of(w.type, qk, qb) || (w.n_in % qk) != 0) {
        return false;
    }
    // Must match q4a_moe_weight_ok / q4a_check_moe_dispatch exact canonical pitch so preflight never passes a
    // descriptor that q4s_moe_count would throw on after bucket init.
    if (w.row_bytes != (uint64_t) (w.n_in / qk) * (uint64_t) qb) {
        return false;
    }
    if ((uint64_t) w.n_in > (UINT64_MAX / sizeof(float)) / (uint64_t) slots ||
        (uint64_t) ldy > (UINT64_MAX / sizeof(float)) / (uint64_t) slots) {
        return false;
    }
    if (q4s_xmx_xe2_ready(q) && !q4s_slm_fits(q, q4s_pf_hgemm_lds)) {
        return false;
    }
    int32_t      max_tiles = 0;
    const size_t hdr       = q4s_moe_dispatch_header_bytes(n_expert, T, top_k, max_tiles);
    if (scratch == nullptr || scratch_bytes <= hdr) {
        return false;
    }
    q4a_mm gm{};
    gm.w       = w;
    gm.T       = (int32_t) slots;
    gm.n_tiles = max_tiles;
    if (scratch_bytes - hdr < q4s_xmx_pf_tc_min_bytes(gm, n_expert)) {
        return false;
    }
    const size_t x_rows = (size_t) (x_per_slot ? slots : T);
    if ((uint64_t) ldx > (UINT64_MAX / sizeof(float)) / x_rows) {
        return false;
    }
    const size_t x_bytes   = ((x_rows - 1u) * (size_t) ldx + (size_t) w.n_in) * sizeof(float);
    const size_t y_bytes   = (((size_t) slots - 1u) * (size_t) ldy + (size_t) w.n_out) * sizeof(float);
    const size_t sel_bytes = (size_t) slots * sizeof(int32_t);
    if (q4s_ranges_overlap(y, y_bytes, scratch, scratch_bytes) ||
        q4s_ranges_overlap(x, x_bytes, scratch, scratch_bytes) ||
        q4s_ranges_overlap(sel_idx, sel_bytes, scratch, scratch_bytes) ||
        q4s_ranges_overlap(y, y_bytes, sel_idx, sel_bytes)) {
        return false;
    }
    return true;
}

bool q4s_xmx_moe_grouped_proj(sycl::queue & q, const q4_wdesc & w, int32_t n_expert, int32_t T, int32_t top_k,
                              const int32_t * sel_idx, const float * x, int32_t ldx, bool x_per_slot, float * y,
                              int32_t ldy, void * scratch, size_t scratch_bytes, size_t l2_bytes, bool reuse_dispatch,
                              bool reuse_x, q4s_xmx_moe_prep * prep, uint64_t scratch_gen, bool recording) {
    if (!q4s_xmx_moe_grouped_can_run(q, w, n_expert, T, top_k, sel_idx, x, ldx, x_per_slot, y, ldy, scratch,
                                     scratch_bytes)) {
        return false;
    }
    const int64_t slots     = (int64_t) T * (int64_t) top_k;
    int32_t       max_tiles = 0;
    const size_t  hdr       = q4s_moe_dispatch_header_bytes(n_expert, T, top_k, max_tiles);
    uint8_t *     p         = static_cast<uint8_t *>(scratch);
    const size_t  cb        = q4s_align256((size_t) n_expert * sizeof(int32_t));
    const size_t  tb        = q4s_align256((size_t) max_tiles * 3u * sizeof(int32_t));
    const size_t  bb        = q4s_align256((size_t) slots * sizeof(int32_t));
    int32_t *     counts    = reinterpret_cast<int32_t *>(p);
    int32_t *     tiles     = reinterpret_cast<int32_t *>(p + cb);
    int32_t *     bucket    = reinterpret_cast<int32_t *>(p + cb + tb);
    void *        pf_buf    = p + cb + tb + bb;
    const size_t  pf_cap    = scratch_bytes - hdr;

    q4a_mm gm{};
    gm.w       = w;
    gm.x       = x;
    gm.ldx     = ldx;
    gm.y       = y;
    gm.ldy     = ldy;
    gm.T       = (int32_t) slots;
    gm.epi     = (w.scale != 1.0f && w.type != q4::T_F8_E4M3) ? q4_epi_scale : q4_epi_none;
    gm.alpha   = w.scale;
    gm.cols        = bucket;
    gm.tiles       = tiles;
    gm.n_tiles     = max_tiles;
    gm.max_experts = n_expert;

    // Compute slab layout to verify exact prep compatibility before any reuse.
    const int32_t exp_cap    = q4s_pf_exp_cap(gm, n_expert);
    const int32_t ldk        = (w.n_in + 63) & ~63;
    const int32_t t_pad      = ((int32_t) slots + 63) & ~63;
    const int32_t nr_pad     = q4s_pad32(w.n_out);
    const size_t  xb         = q4s_align256((size_t) t_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  csb        = q4s_align256((size_t) t_pad * sizeof(float));
    const size_t  rem_b      = pf_cap - xb - csb;
    const size_t  dev_budget = q4s_pf_slab_budget(q, l2_bytes);
    const size_t  w_cap      = std::min<size_t>(rem_b > 65536u ? rem_b - 65536u : 0u, dev_budget);
    const int32_t se_max     = dev_budget > ((size_t) 64u << 20) ? 64 : 32;
    int32_t       se         = q4s_pf_slab_e_for(exp_cap, nr_pad, ldk, w_cap, se_max);
    while (se > 1 && q4s_pf_bytes_for(gm, se, n_expert) > pf_cap) {
        se = std::max<int32_t>(1, se / 2);
    }
    const int32_t n_slabs  = (exp_cap + se - 1) / se;
    const size_t  wb       = q4s_align256((size_t) se * (size_t) nr_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  wrb      = q4s_align256((size_t) se * (size_t) nr_pad * sizeof(float));
    const size_t  meta_off = xb + csb + wb + wrb;
    const size_t  dev_hash = std::hash<sycl::device>{}(q.get_device());

    const bool prep_dispatch_match =
        prep != nullptr && prep->valid && prep->queue_id == &q && prep->device_hash == dev_hash &&
        prep->scratch == scratch && prep->scratch_cap == scratch_bytes && prep->scratch_gen == scratch_gen &&
        prep->n_expert == n_expert && prep->T == T && prep->top_k == top_k && prep->sel_idx == sel_idx &&
        prep->max_tiles == max_tiles && prep->recording == recording;
    const bool prep_x_match =
        prep_dispatch_match && prep->x == x && prep->ldx == ldx && prep->n_in == w.n_in &&
        prep->x_per_slot == x_per_slot;
    const bool prep_slab_match =
        prep_dispatch_match && prep->n_in == w.n_in && prep->ldk == ldk && prep->nr_pad == nr_pad &&
        prep->se == se && prep->n_slabs == n_slabs && prep->meta_off == meta_off && prep->live_slabs >= 0;

    const bool do_reuse_dispatch = reuse_dispatch && prep_dispatch_match;
    const bool do_reuse_x        = reuse_x && prep_x_match && do_reuse_dispatch;
    const bool do_reuse_slab     = do_reuse_dispatch && prep_slab_match;

    if (!do_reuse_dispatch) {
        q4_wdesc dw = w;
        dw.n_out    = w.n_in;
        q4a_moe dm{};
        dm.gate        = dw;
        dm.up          = dw;
        dm.down        = dw;
        dm.T           = T;
        dm.cur         = x;
        dm.ldx         = w.n_in;
        dm.sel         = sel_idx;
        dm.lsel        = top_k;
        dm.k0          = top_k;
        dm.k_il        = top_k;
        dm.wts         = x;
        dm.lwt         = top_k;
        dm.act         = y;
        dm.lda         = w.n_in;
        dm.lane        = y;
        dm.ldlane      = w.n_in;
        dm.sh          = x;
        dm.ldh         = w.n_in;
        dm.out         = y;
        dm.ldo         = w.n_in;
        dm.n_expert    = n_expert;
        dm.n_embd      = w.n_in;
        dm.n_ff        = w.n_in;
        dm.counts      = counts;
        dm.tiles       = tiles;
        dm.bucket      = bucket;
        dm.n_tiles     = max_tiles;
        dm.zero_counts = 1;
        // Initialize bucket to -1 so masked hybrid VRAM/RAM dispatches leave no uninitialized
        // slot indices for prep_pf_x_to_f16 to dereference out of bounds.
        q.memset(bucket, 0xff, (size_t) slots * sizeof(int32_t));
        q4s_moe_count(q, dm);
        q4s_moe_scan(q, dm);
        q4s_moe_fill(q, dm);
    }

    int32_t live_slabs_io = do_reuse_slab ? prep->live_slabs : -1;
    q4s_xmx_pf_tc(q, gm, pf_buf, pf_cap, do_reuse_x, n_expert, l2_bytes, x_per_slot ? 1 : top_k, do_reuse_slab,
                  &live_slabs_io, recording);
    if (prep != nullptr) {
        prep->queue_id    = &q;
        prep->device_hash = dev_hash;
        prep->scratch     = scratch;
        prep->scratch_cap = scratch_bytes;
        prep->scratch_gen = scratch_gen;
        prep->n_expert    = n_expert;
        prep->T           = T;
        prep->top_k       = top_k;
        prep->sel_idx     = sel_idx;
        prep->x           = x;
        prep->ldx         = ldx;
        prep->n_in        = w.n_in;
        prep->ldk         = ldk;
        prep->nr_pad      = nr_pad;
        prep->x_per_slot  = x_per_slot;
        prep->max_tiles   = max_tiles;
        prep->se          = se;
        prep->n_slabs     = n_slabs;
        prep->meta_off    = meta_off;
        prep->live_slabs  = live_slabs_io;
        prep->recording   = recording;
        prep->valid       = true;
    }
    return true;
}

size_t q4s_xmx_hc_mix_tc_bytes(const q4a_hc_mix & a, size_t l2_bytes) {
    const int64_t D    = (int64_t) a.hc * a.n_embd;
    const size_t  gb   = q4s_align256(q4s_xmx_gemm_tc_bytes(hc_mix_gemm_args(a, nullptr), false, l2_bytes));
    const size_t  gate = q4s_align256((size_t) a.T * (size_t) D * sizeof(float));
    const size_t  fb_b = gb + gate;
    if (q4s_hcmix4_ok(a)) {
        const int32_t ldk   = (a.w_up.n_in + 63) & ~63;
        const int32_t t_pad = q4s_pad32(a.T);
        const int32_t nrows = a.hc * a.n_embd;
        const size_t  xb    = q4s_align256((size_t) t_pad * (size_t) ldk * sizeof(uint16_t));
        const size_t  csb   = q4s_align256((size_t) t_pad * sizeof(float));
        const size_t  wb    = q4s_align256((size_t) nrows * (size_t) ldk * sizeof(uint16_t));
        const size_t  wrb   = q4s_align256((size_t) nrows * sizeof(float));
        const size_t  hc_b  = xb + csb + wb + wrb;
        return hc_b > fb_b ? hc_b : fb_b;
    }
    return fb_b;
}

void q4s_xmx_hc_mix_tc(sycl::queue & q, const q4a_hc_mix & a, void * scratch, size_t scratch_bytes, size_t l2_bytes) {
    if (a.T <= 0 || a.n_embd <= 0 || a.hc <= 0) {
        return;
    }
    const size_t need = q4s_xmx_hc_mix_tc_bytes(a, l2_bytes);
    if (scratch == nullptr || scratch_bytes < need) {
        throw q4::error("q4s_xmx_hc_mix_tc: the scratch buffer is too small");
    }
    if (q4s_hcmix4_ok(a) && (!q4s_xmx_xe2_ready(q) || q4s_slm_fits(q, q4s_hcmix4_lds))) {
        const int32_t ldk   = (a.w_up.n_in + 63) & ~63;
        const int32_t t_pad = q4s_pad32(a.T);
        const int32_t nrows = a.hc * a.n_embd;
        const size_t  xb    = q4s_align256((size_t) t_pad * (size_t) ldk * sizeof(uint16_t));
        const size_t  csb   = q4s_align256((size_t) t_pad * sizeof(float));
        const size_t  wb    = q4s_align256((size_t) nrows * (size_t) ldk * sizeof(uint16_t));

        uint8_t *  p      = static_cast<uint8_t *>(scratch);
        uint16_t * x16    = reinterpret_cast<uint16_t *>(p); p += xb;
        float *    inv_cs = reinterpret_cast<float *>(p); p += csb;
        uint16_t * w16    = reinterpret_cast<uint16_t *>(p); p += wb;
        float *    inv_wr = reinterpret_cast<float *>(p);

        q4a_tc_x xa{};
        xa.x      = a.lo;
        xa.ldx    = a.ldl;
        xa.n_in   = a.w_up.n_in;
        xa.ldk    = ldk;
        xa.T      = a.T;
        xa.x16    = x16;
        xa.x16_lo = nullptr;
        xa.inv_cs = inv_cs;
        q4s_prep_x_to_f16(q, xa, t_pad, false);

        q4a_tc_w wa{};
        wa.w       = a.w_up;
        wa.row_off = 0;
        wa.n_rows  = nrows;
        wa.ldk     = ldk;
        wa.w16     = w16;
        wa.w16_lo  = nullptr;
        wa.inv_wr  = inv_wr;
        q4s_prep_w_to_f16(q, wa, nrows, false);

        q4s_xmx::tc_hcmix_args ha{};
        ha.w16    = w16;
        ha.inv_wr = inv_wr;
        ha.x16    = x16;
        ha.inv_cs = inv_cs;
        ha.xn     = a.xn;
        ha.mixed  = a.mixed;
        ha.ldx    = a.ldx;
        ha.ldm    = a.ldm;
        ha.n_embd = a.n_embd;
        ha.T      = a.T;
        ha.t_pad  = t_pad;
        ha.ldk    = ldk;
        ha.alpha  = a.w_up.scale;
        if (q4s_xmx_xe2_ready(q)) {
#    if defined(Q4_SYCL_XMX)
            launch_hcmix4(q, ha);
#    endif
        } else {
            q4s_xe1_hcmix4(q, ha);
        }
        return;
    }
    const size_t gb   = q4s_align256(q4s_xmx_gemm_tc_bytes(hc_mix_gemm_args(a, nullptr), false, l2_bytes));
    float *      gate = reinterpret_cast<float *>(static_cast<uint8_t *>(scratch) + gb);
    q4s_xmx_gemm_tc(q, hc_mix_gemm_args(a, gate), scratch, gb, false, false, l2_bytes);

    q4a_tc_hcmix hm{};
    hm.gate   = gate;
    hm.xn     = a.xn;
    hm.mixed  = a.mixed;
    hm.ldx    = a.ldx;
    hm.ldm    = a.ldm;
    hm.t0     = 0;
    hm.ts     = a.T;
    hm.hc     = a.hc;
    hm.n_embd = a.n_embd;
    q4s_prep_hcmix_gate(q, hm);
}

bool q4s_xmx_attn_pf_supported(sycl::queue & q, const q4a_attn & a) {
    if (a.kv.hd != Q4_SYCL_APF_HD || a.kv.nkv <= 0 || a.nh != a.kv.nkv * Q4_SYCL_APF_GRP || a.seq.T_cap < 9) {
        return false;
    }
    if (a.kp != 0 && (a.kp < 0 || a.kp > Q4_SYCL_APF_BK || (Q4_SYCL_APF_BK % a.kp) != 0)) {
        return false;
    }
    if (a.kv.kv_type != q4a_kv_q8_0 && a.kv.kv_type != q4a_kv_f16 && a.kv.kv_type != q4a_kv_f32) {
        return false;
    }
    const size_t lds_need = (a.kv.kv_type == q4a_kv_f32) ? q4s_attn_pf_lds<true>() : q4s_attn_pf_lds<false>();
    if (!q4s_slm_fits(q, lds_need)) {
        return false;
    }
    return q4s_xmx_xe2_ready(q);
}

void q4s_xmx_attn_pf(sycl::queue & q, const q4a_attn & a) {
#    if defined(Q4_SYCL_XMX)
    (void) q4k_attn_args_check(a, 1);
    if (a.kv.kv_type == q4a_kv_f32) {
        launch_attn_pf<true>(q, a);
    } else {
        launch_attn_pf<false>(q, a);
    }
#    else
    (void) q;
    (void) a;
    throw q4::error("q4s_xmx_attn_pf: not built for Xe2");
#    endif
}

bool q4s_xmx_glm53_mla_attn_supported(sycl::queue & q, const q4a_glm53 & a) {
#    if defined(Q4_SYCL_XMX)
    if (a.mode != 1 || a.T < 16 || a.H <= 0 || a.KVR != 512 || a.n_sel <= 0 || a.n_sel > 8192 ||
        (a.kv_fmt != 0 && a.kv_fmt != 1) || a.x == nullptr || a.state == nullptr || a.sel_idx == nullptr ||
        a.out == nullptr) {
        return false;
    }
    if (!q4s_slm_fits(q, q4s_xmx::q4s_glm53_mla_xmx_lds())) {
        return false;
    }
    return q4s_xmx_xe2_ready(q);
#    else
    (void) q;
    (void) a;
    return false;
#    endif
}

void q4s_xmx_glm53_mla_attn(sycl::queue & q, const q4a_glm53 & a) {
#    if defined(Q4_SYCL_XMX)
    const size_t gx  = (size_t) ((a.H + 15) / 16);
    const size_t lds = q4s_xmx::q4s_glm53_mla_xmx_lds();
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_xmx_glm53_mla_attn>(q4s_range(gx, (size_t) a.T, 1u, 256u),
                                                 [=](sycl::nd_item<3> ndi) Q4S_KERNEL(256) {
                                                     q4s_xmx::xmx_glm53_mla_attn_body(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                 });
    });
#    else
    (void) q;
    (void) a;
    throw q4::error("q4s_xmx_glm53_mla_attn: not built for Xe2");
#    endif
}

void q4s_xmx_gemm(sycl::queue & q, const q4a_mm & a) {
#    if defined(Q4_SYCL_XMX)
    q4a_check_gemm(a, "gemm_mma");
    if (a.w.n_out == 0) {
        return;
    }
    if (!q4s_slm_fits(q, q4s_xmx_lds)) {
        q4s_gemm(q, a);
        return;
    }
    switch (a.w.type) {
#        define Q4_CASE(T)                                     \
            case q4::T_##T:                                    \
                q4s_xmx_gemm_legacy<Q4_GEMM_NT, q4::T_##T>(q, a); \
                break;
        Q4_WTYPES(Q4_CASE)
#        undef Q4_CASE
        default: throw q4::error("q4s_xmx_gemm: no decoder for type " + std::to_string(a.w.type));
    }
#    else
    q4s_gemm(q, a);
#    endif
}

void q4s_xmx_pf_gemm(sycl::queue & q, const q4a_mm & a) {
#    if defined(Q4_SYCL_XMX)
    q4a_check_pf_gemm(a, "gemm_pf");
    if (a.w.n_out == 0) {
        return;
    }
    if (!q4s_slm_fits(q, q4s_xmx_lds)) {
        q4s_gemm(q, a);
        return;
    }
    switch (a.w.type) {
#        define Q4_CASE(T)                                   \
            case q4::T_##T:                                  \
                q4s_xmx_pf_legacy<Q4_GEMM_NT, q4::T_##T>(q, a); \
                break;
        Q4_WTYPES(Q4_CASE)
#        undef Q4_CASE
        default: throw q4::error("q4s_xmx_pf_gemm: no decoder for type " + std::to_string(a.w.type));
    }
#    else
    q4s_gemm(q, a);
#    endif
}

void q4s_xmx_check(sycl::queue & q) {
    if (!q4s_xmx_ready(q)) {
        return;
    }
    q4s_prep_check(q);
    if (q4s_xmx_xe2_ready(q)) {
#    if defined(Q4_SYCL_XMX)
        q4s_check_kernel<q4s_k_xmx_hgemm<false>>(q, Q4_TC_NT, "q4s_xmx_hgemm<F16>");
        q4s_check_kernel<q4s_k_xmx_hgemm<true>>(q, Q4_TC_NT, "q4s_xmx_hgemm<FP22>");
        q4s_check_kernel<q4s_k_xmx_head_hgemm>(q, Q4_TC_NT, "q4s_xmx_head_hgemm");
        q4s_check_kernel<q4s_k_xmx_hcmix4>(q, Q4_TC_NT, "q4s_xmx_hcmix4");
        q4s_check_kernel<q4s_k_xmx_pf_hgemm>(q, q4s_pf_hgemm_nt, "q4s_xmx_pf_hgemm");
        q4s_check_kernel<q4s_k_xmx_attn_pf<false>>(q, Q4_SYCL_APF_NT, "q4s_xmx_attn_pf<F16>");
        q4s_check_kernel<q4s_k_xmx_attn_pf<true>>(q, Q4_SYCL_APF_NT, "q4s_xmx_attn_pf<FP22>");
        q4s_check_kernel<q4s_k_xmx_glm53_mla_attn>(q, 256u, "q4s_xmx_glm53_mla_attn<256>");
#        define Q4_CHECK(T)                                                                                             \
            q4s_check_kernel<q4s_k_xmx_gemm<Q4_GEMM_NT, q4::T_##T>>(q, Q4_GEMM_NT, "q4s_xmx_gemm<256, " #T ">");        \
            q4s_check_kernel<q4s_k_xmx_pf<Q4_GEMM_NT, q4::T_##T>>(q, Q4_GEMM_NT, "q4s_xmx_pf<256, " #T ">");
        Q4_WTYPES(Q4_CHECK)
#        undef Q4_CHECK
#    endif
    } else {
        q4s_xe1_check(q);
    }
}

namespace {
// N1.2: RAII USM device buffer guard so partial allocation throws can never leak earlier allocations.
struct DevUsmGuard {
    sycl::queue * q = nullptr;
    void *        p = nullptr;
    DevUsmGuard()   = default;
    DevUsmGuard(sycl::queue & q_, void * p_) : q(&q_), p(p_) {}
    DevUsmGuard(const DevUsmGuard &)             = delete;
    DevUsmGuard & operator=(const DevUsmGuard &) = delete;
    ~DevUsmGuard() noexcept {
        if (p != nullptr && q != nullptr) {
            try {
                sycl::free(p, *q);
            } catch (...) {
            }
        }
    }
    template <typename T> T * as() const { return static_cast<T *>(p); }
};
}  // namespace

q4s_xmx_selftest_status q4s_xmx_run_prep_and_slab_selftests() {
    q4s_xmx_selftest_status st{};
    sycl::device dev;
    try {
        dev = sycl::device(sycl::gpu_selector_v);
    } catch (const sycl::exception &) {
        st.skip_reason = "no_sycl_gpu_device";
        return st;
    }
    sycl::queue q(dev, sycl::property::queue::in_order{});
    auto req = [](bool ok, const char * msg) {
        if (!ok) throw q4::error(std::string("q4s_xmx_run_prep_and_slab_selftests: ") + msg);
    };
    auto throws_err = [](auto && fn) -> bool {
        try {
            fn();
            return false;
        } catch (const std::exception &) {
            return true;
        }
    };

    // 1. P1.6: q4s_prep_w_to_f16 & q4s_prep_head_w_to_f16 contract rejection, odd pitch (ldk=258 & 257),
    //    shifted w16+1 parity, and table-only head weight rejection!
    {
        constexpr int32_t n_in = 256, n_rows = 8, nr_pad = 32, ldk_aligned = 256, ldk_odd = 258, ldk_unaligned = 257;
        const uint64_t    rb = (uint64_t) (n_in / 32) * 34u;
        std::vector<uint8_t> h_w((size_t) n_rows * (size_t) rb, 0u);
        for (int32_t r = 0; r < n_rows; ++r) {
            uint8_t * row = h_w.data() + (size_t) r * (size_t) rb;
            for (int bi = 0; bi < n_in / 32; ++bi) {
                uint8_t * blk = row + (size_t) bi * 34u;
                const uint16_t d = sycl::bit_cast<uint16_t>(sycl::half(0.0625f * float(1 + ((r + bi) & 3))));
                blk[0] = (uint8_t) (d & 0xffu);
                blk[1] = (uint8_t) (d >> 8);
                for (int k = 0; k < 32; ++k) {
                    blk[2 + k] = (uint8_t) (int8_t) (((r * 7 + bi * 5 + k * 3) % 31) - 15);
                }
            }
        }
        DevUsmGuard d_w(q, sycl::malloc_device<uint8_t>(h_w.size(), q));
        DevUsmGuard d_w16a(q, sycl::malloc_device<uint16_t>((size_t) nr_pad * ldk_aligned + 16u, q));
        DevUsmGuard d_w16b(q, sycl::malloc_device<uint16_t>((size_t) nr_pad * ldk_odd + 16u, q));
        DevUsmGuard d_w16c(q, sycl::malloc_device<uint16_t>((size_t) nr_pad * ldk_aligned + 16u, q));
        DevUsmGuard d_w16h(q, sycl::malloc_device<uint16_t>((size_t) nr_pad * ldk_unaligned + 16u, q));
        DevUsmGuard d_inva(q, sycl::malloc_device<float>(nr_pad, q));
        DevUsmGuard d_invb(q, sycl::malloc_device<float>(nr_pad, q));
        DevUsmGuard d_invc(q, sycl::malloc_device<float>(nr_pad, q));
        DevUsmGuard d_invh(q, sycl::malloc_device<float>(nr_pad, q));
        req(d_w.p && d_w16a.p && d_w16b.p && d_w16c.p && d_w16h.p && d_inva.p && d_invb.p && d_invc.p && d_invh.p,
            "alloc failed");
        q.memcpy(d_w.p, h_w.data(), h_w.size()).wait_and_throw();

        q4a_tc_w wa{};
        wa.w.data      = d_w.as<uint8_t>();
        wa.w.type      = q4::T_Q8_0;
        wa.w.n_in      = n_in;
        wa.w.n_out     = n_rows;
        wa.w.row_bytes = rb;
        wa.w.scale     = 1.0f;
        wa.row_off     = 0;
        wa.n_rows      = n_rows;
        wa.ldk         = ldk_aligned;
        wa.w16         = d_w16a.as<uint16_t>();
        wa.inv_wr      = d_inva.as<float>();

        // Contract rejections must throw before kernel launch:
        {
            q4a_tc_w bad = wa;
            bad.w16      = nullptr;
            req(throws_err([&] { q4s_prep_w_to_f16(q, bad, nr_pad, false); }), "null w16 must throw");
            bad     = wa;
            bad.ldk = n_in - 2;
            req(throws_err([&] { q4s_prep_w_to_f16(q, bad, nr_pad, false); }), "short ldk must throw");
            req(throws_err([&] { q4s_prep_w_to_f16(q, wa, n_rows - 1, false); }), "nr_pad < n_rows must throw");
        }

        // P1.6 head prep: reject table-only weight; verify odd pitch ldk=257 + shifted half base zeroes all padded cells.
        {
            const uint8_t * dummy_tbl[1] = {d_w.as<uint8_t>()};
            q4s_xmx::head_w_args hw_bad{};
            hw_bad.w          = wa.w;
            hw_bad.w.data     = nullptr;
            hw_bad.w.experts  = dummy_tbl;
            hw_bad.H          = 1;
            hw_bad.nr_pad     = nr_pad;
            hw_bad.ldk        = ldk_unaligned;
            hw_bad.w16        = d_w16h.as<uint16_t>() + 1;
            hw_bad.inv_wr     = d_invh.as<float>();
            req(throws_err([&] { q4s_prep_head_w_to_f16(q, hw_bad); }), "table-only head weight must throw");

            std::vector<uint16_t> poison((size_t) nr_pad * ldk_unaligned + 16u, 0x3c00u);
            q.memcpy(d_w16h.p, poison.data(), poison.size() * sizeof(uint16_t)).wait_and_throw();
            q4s_xmx::head_w_args hw_ok = hw_bad;
            hw_ok.w.data               = d_w.as<uint8_t>();
            hw_ok.w.experts            = nullptr;
            q4s_prep_head_w_to_f16(q, hw_ok);
            q.wait_and_throw();
            std::vector<uint16_t> hh((size_t) nr_pad * ldk_unaligned);
            q.memcpy(hh.data(), d_w16h.as<uint16_t>() + 1, hh.size() * sizeof(uint16_t)).wait_and_throw();
            for (int32_t r = n_rows; r < nr_pad; ++r) {
                for (int32_t c = 0; c < ldk_unaligned; ++c) {
                    req(hh[(size_t) r * ldk_unaligned + c] == 0u,
                        "head odd-pitch padded row left nonzero half");
                }
            }
        }

        // Aligned SG16 fast path vs ldk=258 fallback vs shifted w16+1 fallback:
        q4s_prep_w_to_f16(q, wa, nr_pad, false);
        q4a_tc_w wb = wa;
        wb.ldk      = ldk_odd;
        wb.w16      = d_w16b.as<uint16_t>();
        wb.inv_wr   = d_invb.as<float>();
        q4s_prep_w_to_f16(q, wb, nr_pad, false);
        q4a_tc_w wc = wa;
        wc.w16      = d_w16c.as<uint16_t>() + 1;  // intentionally misaligned (+2B) half pointer
        wc.inv_wr   = d_invc.as<float>();
        q4s_prep_w_to_f16(q, wc, nr_pad, false);
        q.wait_and_throw();

        std::vector<uint16_t> ha((size_t) nr_pad * ldk_aligned), hb((size_t) nr_pad * ldk_odd),
            hc((size_t) nr_pad * ldk_aligned);
        std::vector<float> ia(nr_pad), ib(nr_pad), ic(nr_pad);
        q.memcpy(ha.data(), d_w16a.p, ha.size() * sizeof(uint16_t)).wait_and_throw();
        q.memcpy(hb.data(), d_w16b.p, hb.size() * sizeof(uint16_t)).wait_and_throw();
        q.memcpy(hc.data(), d_w16c.as<uint16_t>() + 1, hc.size() * sizeof(uint16_t)).wait_and_throw();
        q.memcpy(ia.data(), d_inva.p, nr_pad * sizeof(float)).wait_and_throw();
        q.memcpy(ib.data(), d_invb.p, nr_pad * sizeof(float)).wait_and_throw();
        q.memcpy(ic.data(), d_invc.p, nr_pad * sizeof(float)).wait_and_throw();
        for (int32_t r = 0; r < n_rows; ++r) {
            for (int32_t c = 0; c < n_in; ++c) {
                const float va = static_cast<float>(sycl::bit_cast<sycl::half>(ha[(size_t) r * ldk_aligned + c])) * ia[r];
                const float vb = static_cast<float>(sycl::bit_cast<sycl::half>(hb[(size_t) r * ldk_odd + c])) * ib[r];
                const float vc = static_cast<float>(sycl::bit_cast<sycl::half>(hc[(size_t) r * ldk_aligned + c])) * ic[r];
                req(std::isfinite(va) && std::isfinite(vb) && std::isfinite(vc), "non-finite prep value");
                req(std::fabs(va - vb) < 1e-3f, "ldk=258 prep fallback mismatch");
                req(std::fabs(va - vc) < 1e-3f, "shifted w16+1 prep fallback mismatch");
            }
        }
        st.prep_ran = true;
    }

    // 2. P1.4 + N2.1 + F2.1: Grouped preflight exact pitch contract, below-threshold decline,
    //    eligible-T success (Xe2 & Xe1 & env overrides), single-factor layout-key mismatches,
    //    and forced live slab counts {0, 1, 4, 5, 10} (n_slabs = 10 > 4 with se = 1!).
    if (!q4s_xmx_ready(q)) {
        st.skip_reason = q4s_xmx_image_status(q).fallback_reason;
        return st;
    }
    const int32_t min_t = q4s_xmx_moe_min_t(q);
    if (min_t <= 0 || min_t > 4096) {
        st.skip_reason = "xmx_moe_min_t_disabled_or_high";
        return st;
    }
    {
        constexpr int32_t NE = 10, K = 1, NIN1 = 128, NIN2 = 256, NOUT = 64, NOUT_ALT = 96;
        const int32_t     T   = std::max<int32_t>(32, min_t);
        const uint64_t    rb1 = (uint64_t) (NIN1 / 32) * 34u;
        const uint64_t    rb2 = (uint64_t) (NIN2 / 32) * 34u;
        auto fill_q8 = [](int32_t rows, int32_t cols, uint32_t seed, std::vector<uint8_t> & packed,
                          std::vector<float> & deq) {
            const uint64_t rb = (uint64_t) (cols / 32) * 34u;
            packed.assign((size_t) rows * (size_t) rb, 0u);
            deq.assign((size_t) rows * (size_t) cols, 0.0f);
            for (int32_t r = 0; r < rows; ++r) {
                uint8_t * dst = packed.data() + (size_t) r * (size_t) rb;
                for (int bi = 0; bi < cols / 32; ++bi) {
                    uint8_t *      blk = dst + (size_t) bi * 34u;
                    const float    df  = 0.03125f * float(1 + ((seed + r + bi) & 3));
                    const uint16_t dh  = sycl::bit_cast<uint16_t>(sycl::half(df));
                    const float    dd  = static_cast<float>(sycl::bit_cast<sycl::half>(dh));
                    blk[0] = (uint8_t) (dh & 0xffu);
                    blk[1] = (uint8_t) (dh >> 8);
                    for (int k = 0; k < 32; ++k) {
                        const int8_t qv = (int8_t) (((int) (seed + r * 3 + bi * 7 + k * 5) % 21) - 10);
                        blk[2 + k]      = (uint8_t) qv;
                        deq[(size_t) r * cols + bi * 32 + k] = dd * float(qv);
                    }
                }
            }
        };
        std::vector<uint8_t> hw1, hw2, hw_nout;
        std::vector<float>   deq1, deq2, deq_nout;
        fill_q8(NE * NOUT, NIN1, 11u, hw1, deq1);
        fill_q8(NE * NOUT, NIN2, 29u, hw2, deq2);
        fill_q8(NE * NOUT_ALT, NIN1, 47u, hw_nout, deq_nout);
        // Single shared X buffer of stride NIN2 so single-factor n_in test keeps x pointer & ldx IDENTICAL!
        std::vector<float> hx_shared((size_t) T * NIN2);
        for (size_t i = 0; i < hx_shared.size(); ++i) {
            hx_shared[i] = 0.04f * float(((int) i % 17) - 8);
        }

        DevUsmGuard dw1(q, sycl::malloc_device<uint8_t>(hw1.size(), q));
        DevUsmGuard dw2(q, sycl::malloc_device<uint8_t>(hw2.size(), q));
        DevUsmGuard dw_nout(q, sycl::malloc_device<uint8_t>(hw_nout.size(), q));
        DevUsmGuard dx_shared(q, sycl::malloc_device<float>(hx_shared.size(), q));
        DevUsmGuard dy(q, sycl::malloc_device<float>((size_t) T * K * NOUT_ALT, q));
        DevUsmGuard dsel(q, sycl::malloc_device<int32_t>((size_t) T * K, q));

        // Size scratch so se == 1 and n_slabs == NE (10 > 4) for w1!
        q4_wdesc w1{};
        w1.data = dw1.as<uint8_t>(); w1.type = q4::T_Q8_0; w1.n_in = NIN1; w1.n_out = NOUT;
        w1.row_bytes = rb1; w1.expert_stride = rb1 * (uint64_t) NOUT; w1.scale = 1.0f;
        q4_wdesc w2{};
        w2.data = dw2.as<uint8_t>(); w2.type = q4::T_Q8_0; w2.n_in = NIN2; w2.n_out = NOUT;
        w2.row_bytes = rb2; w2.expert_stride = rb2 * (uint64_t) NOUT; w2.scale = 1.0f;
        q4_wdesc w_nout{};
        w_nout.data = dw_nout.as<uint8_t>(); w_nout.type = q4::T_Q8_0; w_nout.n_in = NIN1; w_nout.n_out = NOUT_ALT;
        w_nout.row_bytes = rb1; w_nout.expert_stride = rb1 * (uint64_t) NOUT_ALT; w_nout.scale = 1.0f;

        int32_t      mt = 0;
        const size_t hdr = q4s_moe_dispatch_header_bytes(NE, T, K, mt);
        q4a_mm       gm1{};
        gm1.w = w1; gm1.T = T * K; gm1.n_tiles = mt;
        const size_t sc_se1 = hdr + q4s_xmx_pf_tc_min_bytes(gm1, NE);
        const size_t sc_big = std::max(
            {sc_se1, q4s_xmx_moe_grouped_bytes(w2, NE, T, K, 0, &q),
             q4s_xmx_moe_grouped_bytes(w_nout, NE, T, K, 0, &q)});
        DevUsmGuard dscr(q, sycl::malloc_device(sc_big, q));

        req(dw1.p && dw2.p && dw_nout.p && dx_shared.p && dy.p && dsel.p && dscr.p, "grouped alloc failed");
        q.memcpy(dw1.p, hw1.data(), hw1.size()).wait_and_throw();
        q.memcpy(dw2.p, hw2.data(), hw2.size()).wait_and_throw();
        q.memcpy(dw_nout.p, hw_nout.data(), hw_nout.size()).wait_and_throw();
        q.memcpy(dx_shared.p, hx_shared.data(), hx_shared.size() * sizeof(float)).wait_and_throw();

        // N2.1: Assert below-threshold decline when min_t > 1!
        if (min_t > 1) {
            const int32_t T_below = min_t - 1;
            req(!q4s_xmx_moe_grouped_can_run(q, w1, NE, T_below, K, dsel.as<int32_t>(), dx_shared.as<float>(), NIN2,
                                             false, dy.as<float>(), NOUT, dscr.p, sc_big),
                "below-threshold T must be declined by grouped_can_run");
            req(!q4s_xmx_moe_grouped_proj(q, w1, NE, T_below, K, dsel.as<int32_t>(), dx_shared.as<float>(), NIN2,
                                          false, dy.as<float>(), NOUT, dscr.p, sc_big, 0, false, false, nullptr, 1u,
                                          false),
                "below-threshold T must be declined by grouped_proj");
        }

        // P1.4 preflight exact pitch & top_k <= n_expert checks:
        q4_wdesc w_bad_rb  = w1;
        w_bad_rb.row_bytes = rb1 + 34u;
        req(!q4s_xmx_moe_grouped_can_run(q, w_bad_rb, NE, T, K, dsel.as<int32_t>(), dx_shared.as<float>(), NIN2, false,
                                         dy.as<float>(), NOUT, dscr.p, sc_big),
            "non-canonical row_bytes must be declined by grouped_can_run");
        req(!q4s_xmx_moe_grouped_can_run(q, w1, 1, T, 2, dsel.as<int32_t>(), dx_shared.as<float>(), NIN2, false,
                                         dy.as<float>(), NOUT, dscr.p, sc_big),
            "top_k > n_expert must be declined by grouped_can_run");

        // Forced live slab counts {0, 1, 4, 5, 10} with exact se=1 scratch (n_slabs = 10 > 4)!
        for (int32_t active_e : {0, 1, 4, 5, 10}) {
            std::vector<int32_t> hsel((size_t) T * K, -1);
            for (int32_t t = 0; t < T && active_e > 0; ++t) {
                hsel[(size_t) t] = t % active_e;
            }
            q.memcpy(dsel.p, hsel.data(), hsel.size() * sizeof(int32_t)).wait_and_throw();
            std::vector<float> init_y((size_t) T * K * NOUT, -7.25f);
            q.memcpy(dy.p, init_y.data(), init_y.size() * sizeof(float)).wait_and_throw();

            q4s_xmx_moe_prep prep{};
            const bool ran = q4s_xmx_moe_grouped_proj(q, w1, NE, T, K, dsel.as<int32_t>(), dx_shared.as<float>(), NIN2,
                                                      false, dy.as<float>(), NOUT, dscr.p, sc_se1, 0, false, false,
                                                      &prep, 1u, false);
            q.wait_and_throw();
            req(ran, "grouped_proj declined on valid se=1 slab test");
            req(prep.n_slabs == NE && prep.se == 1 && prep.live_slabs == active_e,
                "forced live_slabs count mismatch");
            std::vector<float> got(init_y.size());
            q.memcpy(got.data(), dy.p, got.size() * sizeof(float)).wait_and_throw();
            for (int32_t t = 0; t < T; ++t) {
                const int32_t e = hsel[(size_t) t];
                for (int32_t r = 0; r < NOUT; ++r) {
                    const float gv = got[(size_t) t * NOUT + r];
                    req(std::isfinite(gv), "non-finite grouped output");
                    if (e < 0) {
                        req(gv == -7.25f, "0-active masked slot was overwritten");
                    } else {
                        double ref = 0.0;
                        for (int32_t c = 0; c < NIN1; ++c) {
                            ref += (double) deq1[(size_t) (e * NOUT + r) * NIN1 + c] *
                                   (double) hx_shared[(size_t) t * NIN2 + c];
                        }
                        req(std::fabs(gv - (float) ref) < 2e-2f, "forced slab parity mismatch");
                    }
                }
            }
        }

        // F2.1 + P1.4 SINGLE-FACTOR layout-key mismatch tests (x pointer, ldx, sel, scratch_gen ALL HELD IDENTICAL!):
        std::vector<int32_t> hsel((size_t) T * K);
        for (int32_t t = 0; t < T; ++t) hsel[(size_t) t] = t % NE;
        q.memcpy(dsel.p, hsel.data(), hsel.size() * sizeof(int32_t)).wait_and_throw();

        // Single-factor A: hold x, ldx, n_in, sel, scratch IDENTICAL; vary ONLY w.n_out (64 -> 96, nr_pad & meta_off).
        {
            q4s_xmx_moe_prep prep{};
            req(q4s_xmx_moe_grouped_proj(q, w1, NE, T, K, dsel.as<int32_t>(), dx_shared.as<float>(), NIN2, false,
                                         dy.as<float>(), NOUT, dscr.p, sc_big, 0, false, false, &prep, 42u, false),
                "single-factor A first proj failed");
            const size_t  prev_meta = prep.meta_off;
            const int32_t prev_nr   = prep.nr_pad;
            req(q4s_xmx_moe_grouped_proj(q, w_nout, NE, T, K, dsel.as<int32_t>(), dx_shared.as<float>(), NIN2, false,
                                         dy.as<float>(), NOUT_ALT, dscr.p, sc_big, 0, true, true, &prep, 42u, false),
                "single-factor A second proj (only n_out changed) failed");
            q.wait_and_throw();
            req(prep.nr_pad == NOUT_ALT && prep.nr_pad != prev_nr && prep.meta_off != prev_meta,
                "prep did not update nr_pad/meta_off on n_out-only change");
            std::vector<float> got_a((size_t) T * K * NOUT_ALT);
            q.memcpy(got_a.data(), dy.p, got_a.size() * sizeof(float)).wait_and_throw();
            for (int32_t t = 0; t < T; ++t) {
                const int32_t e = hsel[(size_t) t];
                for (int32_t r = 0; r < NOUT_ALT; ++r) {
                    double ref = 0.0;
                    for (int32_t c = 0; c < NIN1; ++c) {
                        ref += (double) deq_nout[(size_t) (e * NOUT_ALT + r) * NIN1 + c] *
                               (double) hx_shared[(size_t) t * NIN2 + c];
                    }
                    req(std::isfinite(got_a[(size_t) t * NOUT_ALT + r]) &&
                            std::fabs(got_a[(size_t) t * NOUT_ALT + r] - (float) ref) < 3e-2f,
                        "n_out-only prep reuse produced wrong output");
                }
            }
        }

        // Single-factor B: hold x, ldx, n_out, sel, scratch IDENTICAL; vary ONLY w.n_in (128 -> 256, ldk & meta_off).
        {
            q4s_xmx_moe_prep prep{};
            req(q4s_xmx_moe_grouped_proj(q, w1, NE, T, K, dsel.as<int32_t>(), dx_shared.as<float>(), NIN2, false,
                                         dy.as<float>(), NOUT, dscr.p, sc_big, 0, false, false, &prep, 43u, false),
                "single-factor B first proj failed");
            req(q4s_xmx_moe_grouped_proj(q, w2, NE, T, K, dsel.as<int32_t>(), dx_shared.as<float>(), NIN2, false,
                                         dy.as<float>(), NOUT, dscr.p, sc_big, 0, true, true, &prep, 43u, false),
                "single-factor B second proj (only n_in changed) failed");
            q.wait_and_throw();
            req(prep.n_in == NIN2 && prep.ldk == NIN2, "prep did not update n_in/ldk on n_in-only change");
            std::vector<float> got_b((size_t) T * K * NOUT);
            q.memcpy(got_b.data(), dy.p, got_b.size() * sizeof(float)).wait_and_throw();
            for (int32_t t = 0; t < T; ++t) {
                const int32_t e = hsel[(size_t) t];
                for (int32_t r = 0; r < NOUT; ++r) {
                    double ref = 0.0;
                    for (int32_t c = 0; c < NIN2; ++c) {
                        ref += (double) deq2[(size_t) (e * NOUT + r) * NIN2 + c] *
                               (double) hx_shared[(size_t) t * NIN2 + c];
                    }
                    req(std::isfinite(got_b[(size_t) t * NOUT + r]) &&
                            std::fabs(got_b[(size_t) t * NOUT + r] - (float) ref) < 3e-2f,
                        "n_in-only prep reuse produced wrong output");
                }
            }
        }
        st.slab_ran = true;
    }
    return st;
}

#elif defined(Q4_SYCL_HAS_XMX)

int32_t            q4s_xmx_moe_min_t(sycl::queue &) { return 0x7fffffff; }
int32_t            q4s_xmx_head_min_t(sycl::queue &) { return 0x7fffffff; }
void               q4s_xmx_gemm(sycl::queue &, const q4a_mm &) {
    throw q4::error("q4s_xmx_gemm: not built for this sub-group size");
}
void q4s_xmx_pf_gemm(sycl::queue &, const q4a_mm &) {
    throw q4::error("q4s_xmx_pf_gemm: not built for this sub-group size");
}
size_t q4s_xmx_gemm_tc_bytes(const q4a_mm &, bool, size_t) { return 0; }
void   q4s_xmx_gemm_tc(sycl::queue &, const q4a_mm &, void *, size_t, bool, bool, size_t) {
    throw q4::error("q4s_xmx_gemm_tc: not built for this sub-group size");
}
size_t q4s_xmx_pf_tc_bytes(const q4a_mm &, int32_t, size_t, const sycl::queue *) { return 0; }
size_t q4s_xmx_pf_tc_min_bytes(const q4a_mm &, int32_t) { return 0; }
void   q4s_xmx_pf_tc(sycl::queue &, const q4a_mm &, void *, size_t, bool, int32_t, size_t, int32_t, bool, int32_t *,
                     bool) {
    throw q4::error("q4s_xmx_pf_tc: not built for this sub-group size");
}
size_t q4s_xmx_head_mm_tc_bytes(const q4_wdesc &, int32_t, int32_t) { return 0; }
bool   q4s_xmx_head_mm_tc(sycl::queue &, const q4_wdesc &, int32_t, int32_t, const float *, int32_t, float *, int32_t,
                          void *, size_t, size_t) {
    return false;
}
size_t q4s_xmx_moe_grouped_bytes(const q4_wdesc &, int32_t, int32_t, int32_t, size_t, const sycl::queue *) { return 0; }
bool   q4s_xmx_moe_grouped_can_run(sycl::queue &, const q4_wdesc &, int32_t, int32_t, int32_t, const int32_t *,
                                   const float *, int32_t, bool, const float *, int32_t, void *, size_t) {
    return false;
}
bool q4s_xmx_moe_grouped_proj(sycl::queue &, const q4_wdesc &, int32_t, int32_t, int32_t, const int32_t *,
                              const float *, int32_t, bool, float *, int32_t, void *, size_t, size_t, bool, bool,
                              q4s_xmx_moe_prep *, uint64_t, bool) {
    return false;
}
size_t q4s_xmx_hc_mix_tc_bytes(const q4a_hc_mix &, size_t) { return 0; }
void   q4s_xmx_hc_mix_tc(sycl::queue &, const q4a_hc_mix &, void *, size_t, size_t) {
    throw q4::error("q4s_xmx_hc_mix_tc: not built for this sub-group size");
}
bool q4s_xmx_attn_pf_supported(sycl::queue &, const q4a_attn &) { return false; }
void q4s_xmx_attn_pf(sycl::queue &, const q4a_attn &) {
    throw q4::error("q4s_xmx_attn_pf: not built for this sub-group size");
}
bool q4s_xmx_glm53_mla_attn_supported(sycl::queue &, const q4a_glm53 &) { return false; }
void q4s_xmx_glm53_mla_attn(sycl::queue &, const q4a_glm53 &) {
    throw q4::error("q4s_xmx_glm53_mla_attn: not built for this sub-group size");
}
void q4s_xmx_check(sycl::queue &) {}
q4s_xmx_selftest_status q4s_xmx_run_prep_and_slab_selftests() {
    return q4s_xmx_selftest_status{false, false, "non_sg16_build_stub"};
}

#else

q4s_xmx_selftest_status q4s_xmx_run_prep_and_slab_selftests() {
    return q4s_xmx_selftest_status{false, false, "xmx_not_built_generic_fallback"};
}

#endif
