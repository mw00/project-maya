// Project Maya - qwen4moe
//
// q4s_xmx.cpp - Multi-Arc Intel XMX prompt GEMM & attention dispatcher (sycl/q4s_xmx.h):
//   - Xe2+ (Battlemage B580/B570/B60, Lunar Lake, PVC, etc.): SG=16 joint_matrix<8, 16, 16> AOT kernels
//     compiled when Q4_SYCL_TARGETS includes an Xe2+ target (-DQ4_SYCL_XMX=1).
//   - Xe1 (Alchemist A770/A750/A580/A380): SG=8 joint_matrix<8, 8, 16> AOT kernels in q4s_xmx_xe1.cpp.
//   - Shared SG=16 F16 prep & MoE slab dequant kernels in q4s_xmx_prep.cpp (compiled for all Q4_SYCL_TARGETS).

#include "q4s_xmx.h"
#include "q4s_fitq_xmx.h"

#include <algorithm>
#include <string>

void q4s_gemm(sycl::queue & q, const q4a_mm & a);

#if (defined(Q4_SYCL_HAS_XMX) || defined(Q4_SYCL_XMX)) && Q4_SYCL_SG == 16

#    if defined(Q4_SYCL_XMX)
template <int NT, uint32_t TYPE> class q4s_k_xmx_gemm;
template <int NT, uint32_t TYPE> class q4s_k_xmx_pf;
template <bool FP22> class q4s_k_xmx_hgemm;
class q4s_k_xmx_hcmix4;
class q4s_k_xmx_pf_hgemm;
template <bool Q_SPLIT> class q4s_k_xmx_attn_pf;
template <int BN> class q4s_k_fitq_xmx_slab;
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
        const uint64_t vram = q.get_device().get_info<sycl::info::device::global_mem_size>();
        if (vram >= ((uint64_t) 20u << 30) && l2_bytes >= ((size_t) 32u << 20)) {
            return std::min<size_t>((size_t) 128u << 20, l2_bytes * 4u);
        }
        if (vram >= (uint64_t) 10u << 30) {
            return (size_t) 64u << 20;
        }
        if (vram >= (uint64_t) 7u << 30) {
            return (size_t) 32u << 20;
        }
        return (size_t) 16u << 20;
    } catch (const sycl::exception &) {
        return (size_t) 32u << 20;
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
    const size_t  mb      = q4s_align256(((size_t) std::max<int32_t>(1, a.n_tiles) * 2u + 4u * (size_t) n_slabs) *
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

// Dynamic Xe2+ XMX detection: matches the runtime GPU architecture against the Xe2+ AOT targets compiled into this
// translation unit (Battlemage B580/B570/Pro B60 = bmg_g21, Lunar Lake = lnl_m, PVC = pvc, plus any newer Xe2/Xe3
// target included in Q4_SYCL_TARGETS). Excludes Xe1 Alchemist (handled by q4s_xmx_xe1_ready) and non-XMX GPUs/CPUs.
bool q4s_xmx_xe2_ready(sycl::queue & q) {
#        if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
    namespace ex = sycl::ext::oneapi::experimental;
    try {
        sycl::device d = q.get_device();
        if (!d.is_gpu()) {
            return false;
        }
        const ex::architecture a = d.get_info<ex::info::device::architecture>();
        switch (a) {
            case ex::architecture::intel_gpu_bmg_g21:
#            if !defined(Q4_SYCL_XMX_EXPLICIT_ARCHS) || defined(Q4_SYCL_XMX_BMG_G21)
                return true;
#            else
                return false;
#            endif
            case ex::architecture::intel_gpu_lnl_m:
#            if !defined(Q4_SYCL_XMX_EXPLICIT_ARCHS) || defined(Q4_SYCL_XMX_LNL_M)
                return true;
#            else
                return false;
#            endif
            case ex::architecture::intel_gpu_pvc:
#            if !defined(Q4_SYCL_XMX_EXPLICIT_ARCHS) || defined(Q4_SYCL_XMX_PVC)
                return true;
#            else
                return false;
#            endif
            case ex::architecture::intel_gpu_bdw:
            case ex::architecture::intel_gpu_skl:
            case ex::architecture::intel_gpu_kbl:
            case ex::architecture::intel_gpu_cfl:
            case ex::architecture::intel_gpu_apl:
            case ex::architecture::intel_gpu_glk:
            case ex::architecture::intel_gpu_whl:
            case ex::architecture::intel_gpu_aml:
            case ex::architecture::intel_gpu_cml:
            case ex::architecture::intel_gpu_icllp:
            case ex::architecture::intel_gpu_ehl:
            case ex::architecture::intel_gpu_acm_g10:
            case ex::architecture::intel_gpu_acm_g11:
            case ex::architecture::intel_gpu_acm_g12:
            case ex::architecture::intel_gpu_mtl_u:
            case ex::architecture::intel_gpu_mtl_h:
            case ex::architecture::intel_gpu_dg1:
            case ex::architecture::intel_gpu_tgllp:
            case ex::architecture::intel_gpu_rkl:
            case ex::architecture::intel_gpu_adl_s:
            case ex::architecture::intel_gpu_adl_p:
            case ex::architecture::intel_gpu_adl_n:
            case ex::architecture::x86_64:
            case ex::architecture::intel_cpu_spr:
            case ex::architecture::intel_cpu_gnr:
            case ex::architecture::unknown: return false;
            default:
#            if !defined(Q4_SYCL_XMX_EXPLICIT_ARCHS) || defined(Q4_SYCL_XMX_XE2_OTHER)
                return d.ext_oneapi_architecture_is(ex::arch_category::intel_gpu) &&
                       (uint64_t) a >= (uint64_t) ex::architecture::intel_gpu_bmg_g21;
#            else
                return false;
#            endif
        }
    } catch (const sycl::exception &) {
        return false;
    }
#        else
    (void) q;
    return false;
#        endif
}

#    else

bool q4s_xmx_xe2_ready(sycl::queue &) { return false; }

#    endif

}  // namespace

bool q4s_xmx_ready(sycl::queue & q) { return q4s_xmx_xe2_ready(q) || q4s_xmx_xe1_ready(q); }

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
    const bool   xe2  = q4s_xmx_xe2_ready(q);
    const size_t need = q4s_xmx_gemm_tc_bytes(a, fp22, l2_bytes);
    if (scratch == nullptr || scratch_bytes < need) {
        if (xe2) {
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

size_t q4s_xmx_pf_tc_bytes(const q4a_mm & a, int32_t n_exp_hint, size_t l2_bytes) {
    const int32_t exp_cap  = q4s_pf_exp_cap(a, n_exp_hint);
    const int32_t ldk      = (a.w.n_in + 63) & ~63;
    const int32_t nr_pad   = q4s_pad32(a.w.n_out);
    const size_t  w_budget = l2_bytes >= ((size_t) 32u << 20) ? std::min<size_t>((size_t) 128u << 20, l2_bytes * 4u)
                                                              : ((size_t) 64u << 20);
    const int32_t se_max   = w_budget > ((size_t) 64u << 20) ? 64 : 32;
    const int32_t se       = q4s_pf_slab_e_for(exp_cap, nr_pad, ldk, w_budget, se_max);
    return q4s_pf_bytes_for(a, se, n_exp_hint);
}

size_t q4s_xmx_pf_tc_min_bytes(const q4a_mm & a, int32_t n_exp_hint) { return q4s_pf_bytes_for(a, 1, n_exp_hint); }

void q4s_xmx_pf_tc(sycl::queue & q, const q4a_mm & a, void * scratch, size_t scratch_bytes, bool reuse_x,
                   int32_t n_exp_hint, size_t l2_bytes) {
    q4a_check_pf_gemm(a, "gemm_pf_tc");
    if (a.w.n_out == 0 || a.T <= 0 || a.n_tiles <= 0) {
        return;
    }
    const bool    xe2     = q4s_xmx_xe2_ready(q);
    const int32_t exp_cap = q4s_pf_exp_cap(a, n_exp_hint);
    const int32_t ldk     = (a.w.n_in + 63) & ~63;
    const int32_t t_pad   = (a.T + 63) & ~63;
    const int32_t nr_pad  = q4s_pad32(a.w.n_out);
    const size_t  xb      = q4s_align256((size_t) t_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  csb     = q4s_align256((size_t) t_pad * sizeof(float));
    const size_t  min_b   = q4s_pf_bytes_for(a, 1, n_exp_hint);
    if (scratch == nullptr || scratch_bytes < min_b) {
        if (xe2) {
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
        q4s_prep_pf_x_to_f16(q, xa, t_pad);
    }

    q4s_xmx::pf_prep_args pr{};
    pr.tiles     = a.tiles;
    pr.n_tiles   = a.n_tiles;
    pr.slab_e    = se;
    pr.n_slabs   = n_slabs;
    pr.uniq_exp  = uniq_exp;
    pr.tile_eloc = tile_eloc;
    pr.slab_u0   = slab_u0;
    pr.slab_un   = slab_un;
    pr.slab_t0   = slab_t0;
    pr.slab_t1   = slab_t1;
    q4s_prep_pf_slab_prep(q, pr);

    const int32_t max_tiles_slab = std::min<int32_t>(a.n_tiles, se + a.T / 64 + 1);
    const int32_t is_f8          = (a.w.type == q4::T_F8_E4M3) ? 1 : 0;

    for (int32_t s = 0; s < n_slabs; ++s) {
        q4s_xmx::pf_wslab_args wa{};
        wa.w        = a.w;
        wa.uniq_exp = uniq_exp;
        wa.slab_u0  = slab_u0;
        wa.slab_un  = slab_un;
        wa.w16      = w16;
        wa.inv_wr   = inv_wr;
        wa.slab_idx = s;
        wa.slab_e   = se;
        wa.nr_pad   = nr_pad;
        wa.ldk      = ldk;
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

size_t q4s_xmx_hc_mix_tc_bytes(const q4a_hc_mix & a, size_t l2_bytes) {
    if (q4s_hcmix4_ok(a)) {
        const int32_t ldk   = (a.w_up.n_in + 63) & ~63;
        const int32_t t_pad = q4s_pad32(a.T);
        const int32_t nrows = a.hc * a.n_embd;
        const size_t  xb    = q4s_align256((size_t) t_pad * (size_t) ldk * sizeof(uint16_t));
        const size_t  csb   = q4s_align256((size_t) t_pad * sizeof(float));
        const size_t  wb    = q4s_align256((size_t) nrows * (size_t) ldk * sizeof(uint16_t));
        const size_t  wrb   = q4s_align256((size_t) nrows * sizeof(float));
        return xb + csb + wb + wrb;
    }
    const int64_t D    = (int64_t) a.hc * a.n_embd;
    const size_t  gb   = q4s_align256(q4s_xmx_gemm_tc_bytes(hc_mix_gemm_args(a, nullptr), false, l2_bytes));
    const size_t  gate = q4s_align256((size_t) a.T * (size_t) D * sizeof(float));
    return gb + gate;
}

void q4s_xmx_hc_mix_tc(sycl::queue & q, const q4a_hc_mix & a, void * scratch, size_t scratch_bytes, size_t l2_bytes) {
    if (a.T <= 0 || a.n_embd <= 0 || a.hc <= 0) {
        return;
    }
    const size_t need = q4s_xmx_hc_mix_tc_bytes(a, l2_bytes);
    if (scratch == nullptr || scratch_bytes < need) {
        throw q4::error("q4s_xmx_hc_mix_tc: the scratch buffer is too small");
    }
    if (q4s_hcmix4_ok(a)) {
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

void q4s_xmx_gemm(sycl::queue & q, const q4a_mm & a) {
#    if defined(Q4_SYCL_XMX)
    q4a_check_gemm(a, "gemm_mma");
    if (a.w.n_out == 0) {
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

bool q4s_fitq_xmx_ready(sycl::queue & q, const q4_gpu_caps * caps) {
#    if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16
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
        thread_local bool         has_cache  = false;
        thread_local sycl::device cached_dev = dev;
        thread_local bool         cached_ok  = false;
        if (has_cache && cached_dev == dev) {
            return cached_ok;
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
        has_cache  = true;
        cached_dev = dev;
        cached_ok  = ok;
        return ok;
    } catch (const sycl::exception &) {
        return false;
    }
#    else
    (void) q;
    (void) caps;
    return false;
#    endif
}

template <int BN>
static void q4s_fitq_xmx_launch_bn(sycl::queue & q, const q4a_fitq_xmx & a, size_t gx, size_t gy) {
#    if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16
    const size_t lds_bytes = q4k_fitq_xmx_lds(BN);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_fitq_xmx_slab<BN>>(q4s_range(gx, gy, 1, q4k_fitq_xmx_nt),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_xmx_nt) {
                                                    q4s_fitq_xmx_slab_body<q4k_fitq_xmx_nt, BN>(q4_item(ndi),
                                                                                                q4s_lds_ptr(lds), a);
                                                });
    });
#    else
    (void) q;
    (void) a;
    (void) gx;
    (void) gy;
    throw q4::error("q4s_fitq_xmx_launch: XMX not compiled");
#    endif
}

void q4s_fitq_xmx_launch(sycl::queue & q, const q4a_fitq_xmx & a, int32_t bn, size_t gx, size_t gy) {
    if (bn <= 32) {
        q4s_fitq_xmx_launch_bn<32>(q, a, gx, gy);
    } else {
        q4s_fitq_xmx_launch_bn<64>(q, a, gx, gy);
    }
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
        q4s_check_kernel<q4s_k_xmx_hcmix4>(q, Q4_TC_NT, "q4s_xmx_hcmix4");
        q4s_check_kernel<q4s_k_xmx_pf_hgemm>(q, q4s_pf_hgemm_nt, "q4s_xmx_pf_hgemm");
        q4s_check_kernel<q4s_k_xmx_attn_pf<false>>(q, Q4_SYCL_APF_NT, "q4s_xmx_attn_pf<F16>");
        q4s_check_kernel<q4s_k_xmx_attn_pf<true>>(q, Q4_SYCL_APF_NT, "q4s_xmx_attn_pf<FP22>");
        if (q4s_fitq_xmx_ready(q)) {
            q4s_check_kernel<q4s_k_fitq_xmx_slab<64>>(q, q4k_fitq_xmx_nt, "q4s_fitq_xmx_slab<64>");
            q4s_check_kernel<q4s_k_fitq_xmx_slab<32>>(q, q4k_fitq_xmx_nt, "q4s_fitq_xmx_slab<32>");
        }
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

#elif defined(Q4_SYCL_HAS_XMX)

bool   q4s_xmx_ready(sycl::queue &) { return false; }
void   q4s_xmx_gemm(sycl::queue &, const q4a_mm &) { throw q4::error("q4s_xmx_gemm: not built for this sub-group size"); }
void   q4s_xmx_pf_gemm(sycl::queue &, const q4a_mm &) { throw q4::error("q4s_xmx_pf_gemm: not built for this sub-group size"); }
size_t q4s_xmx_gemm_tc_bytes(const q4a_mm &, bool, size_t) { return 0; }
void   q4s_xmx_gemm_tc(sycl::queue &, const q4a_mm &, void *, size_t, bool, bool, size_t) {
    throw q4::error("q4s_xmx_gemm_tc: not built for this sub-group size");
}
size_t q4s_xmx_pf_tc_bytes(const q4a_mm &, int32_t, size_t) { return 0; }
size_t q4s_xmx_pf_tc_min_bytes(const q4a_mm &, int32_t) { return 0; }
void   q4s_xmx_pf_tc(sycl::queue &, const q4a_mm &, void *, size_t, bool, int32_t, size_t) {
    throw q4::error("q4s_xmx_pf_tc: not built for this sub-group size");
}
size_t q4s_xmx_hc_mix_tc_bytes(const q4a_hc_mix &, size_t) { return 0; }
void   q4s_xmx_hc_mix_tc(sycl::queue &, const q4a_hc_mix &, void *, size_t, size_t) {
    throw q4::error("q4s_xmx_hc_mix_tc: not built for this sub-group size");
}
bool   q4s_xmx_attn_pf_supported(sycl::queue &, const q4a_attn &) { return false; }
void   q4s_xmx_attn_pf(sycl::queue &, const q4a_attn &) {
    throw q4::error("q4s_xmx_attn_pf: not built for this sub-group size");
}
void q4s_xmx_check(sycl::queue &) {}
bool q4s_fitq_xmx_ready(sycl::queue &, const q4_gpu_caps *) { return false; }
void q4s_fitq_xmx_launch(sycl::queue &, const q4a_fitq_xmx &, int32_t, size_t, size_t) {
    throw q4::error("q4s_fitq_xmx_launch: not built for this sub-group size");
}

#endif
