// Project Maya - qwen4moe
//
// q4s_xmx.cpp - Intel Xe2 (bmg_g21) AOT XMX GEMM launchers (sycl/q4s_xmx.h). Compiled with -DQ4_SYCL_XMX=1 and
// -fsycl-targets=intel_gpu_bmg_g21 when Q4_SYCL_TARGETS includes intel_gpu_bmg_g21; stubs otherwise.

#include "q4s_xmx.h"

#include <algorithm>
#include <string>

#if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16

template <int NT, uint32_t TYPE> class q4s_k_xmx_gemm;
template <int NT, uint32_t TYPE> class q4s_k_xmx_pf;
template <bool SPLIT> class q4s_k_tc_x16;
template <uint32_t TYPE, bool SPLIT> class q4s_k_tc_w16;
template <uint32_t TYPE> class q4s_k_tc_w16_n256;
template <bool FP22> class q4s_k_xmx_hgemm;
class q4s_k_xmx_hcmix4;
class q4s_k_pf_x16;
class q4s_k_pf_prep;
template <uint32_t TYPE> class q4s_k_pf_wslab_iq;
template <uint32_t TYPE> class q4s_k_pf_wslab_gen;
class q4s_k_xmx_pf_hgemm;
template <int NT> class q4s_k_tc_hcmix;
template <bool Q_SPLIT> class q4s_k_xmx_attn_pf;

namespace {

constexpr size_t q4s_align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }
constexpr int32_t q4s_pad32(int32_t n) { return (n + 31) & ~31; }

constexpr size_t q4s_xmx_lds = (size_t) 64 * Q4_SYCL_XMX_WS * sizeof(uint16_t) +
                               (size_t) Q4_SYCL_XMX_RK * Q4_SYCL_XMX_XS * sizeof(uint16_t) +
                               (size_t) 2 * 64 * sizeof(float) + (size_t) 16 * 128 * sizeof(float) + 128;

// Direct-global XMX epilogue only: 8 KiB (F16) or 16 KiB (FP22)
constexpr size_t q4s_hgemm_lds_f16  = (size_t) 16 * 128 * sizeof(float) + 128u;
constexpr size_t q4s_hgemm_lds_fp22 = (size_t) 32 * 128 * sizeof(float) + 128u;
constexpr size_t q4s_hcmix4_lds     = (size_t) 16 * 512 * sizeof(float) + 128u;

constexpr size_t q4s_pf_hgemm_lds = (size_t) 8 * 128 * sizeof(float) + 128u;
constexpr int    q4s_pf_hgemm_nt  = 128;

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

constexpr int32_t q4s_tc_slab_rows = 4096;

int32_t q4s_tc_slab_for(int32_t n_out, int32_t ldk, bool fp22) {
    const size_t budget = fp22 ? (4u << 20) : (8u << 20);
    const size_t rows   = budget / ((size_t) ldk * sizeof(uint16_t));
    int32_t      slab   = (int32_t) (rows & ~(size_t) 127u);
    if (slab < 256) {
        slab = 256;
    }
    if (slab > q4s_tc_slab_rows) {
        slab = q4s_tc_slab_rows;
    }
    return std::min<int32_t>(n_out, slab);
}

bool q4s_hcmix4_ok(const q4a_hc_mix & a) {
    const int32_t ldk = (a.w_up.n_in + 63) & ~63;
    return a.hc == 4 && a.n_embd > 0 && (a.n_embd % 8) == 0 &&
           (size_t) a.hc * (size_t) a.n_embd * (size_t) ldk * sizeof(uint16_t) <= (16u << 20);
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

template <bool SPLIT> void launch_x_to_f16(sycl::queue & q, const q4a_tc_x & a, int32_t t_pad) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(256), h);
        h.parallel_for<q4s_k_tc_x16<SPLIT>>(q4s_range((size_t) t_pad, 1, 1, Q4_TC_NT),
                                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                                q4s_xmx::xmx_x_to_f16_body<SPLIT>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                            });
    });
}

template <uint32_t TYPE, bool SPLIT> void launch_w_to_f16_t(sycl::queue & q, const q4a_tc_w & a, int32_t nr_pad) {
    if constexpr (!SPLIT && (TYPE == q4::T_Q4_K || TYPE == q4::T_Q5_K || TYPE == q4::T_Q6_K)) {
        if (a.w.n_in == 256 && a.ldk == 256 && nr_pad == a.n_rows) {
            const size_t gx = (size_t) ((a.n_rows + 7) / 8);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc lds(q4s_lds_size(256), h);
                h.parallel_for<q4s_k_tc_w16_n256<TYPE>>(
                    q4s_range(gx, 1, 1, Q4_TC_NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                        q4k_tc_w_k256_n256<Q4_TC_NT, TYPE, false>(q4_item(ndi), q4s_lds_ptr(lds), a);
                    });
            });
            return;
        }
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(256), h);
        h.parallel_for<q4s_k_tc_w16<TYPE, SPLIT>>(q4s_range((size_t) nr_pad, 1, 1, Q4_TC_NT),
                                                  [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                                      q4s_xmx::xmx_w_to_f16_body<TYPE, SPLIT>(q4_item(ndi),
                                                                                              q4s_lds_ptr(lds), a);
                                                  });
    });
}

template <bool SPLIT> void launch_w_to_f16(sycl::queue & q, const q4a_tc_w & a, int32_t nr_pad) {
    switch (a.w.type) {
#    define Q4_CASE(T)                                      \
        case q4::T_##T:                                     \
            launch_w_to_f16_t<q4::T_##T, SPLIT>(q, a, nr_pad); \
            break;
        Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
        default: throw q4::error("q4s_xmx: no w_to_f16 decoder for type " + std::to_string(a.w.type));
    }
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

void launch_pf_x_to_f16(sycl::queue & q, const q4s_xmx::pf_x_args & a, int32_t t_pad) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(256), h);
        h.parallel_for<q4s_k_pf_x16>(q4s_range((size_t) t_pad, 1, 1, Q4_TC_NT),
                                     [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                         q4s_xmx::xmx_pf_x_to_f16_body(q4_item(ndi), q4s_lds_ptr(lds), a);
                                     });
    });
}

void launch_pf_slab_prep(sycl::queue & q, const q4s_xmx::pf_prep_args & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_pf_prep>(q4s_range(1, 1, 1, Q4_TC_NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
            q4s_xmx::xmx_pf_slab_prep_body(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

template <uint32_t TYPE> void launch_pf_w_slab_t(sycl::queue & q, const q4s_xmx::pf_wslab_args & a) {
    if constexpr (TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ1_M || TYPE == q4::T_IQ2_XXS || TYPE == q4::T_IQ2_XS) {
        if (a.w.n_in > 0 && a.w.n_in <= 2048 && (a.w.n_in & 255) == 0 && (2048 % a.w.n_in) == 0 && a.ldk == a.w.n_in) {
            const int        r_par      = 2048 / a.w.n_in;
            const int        total_rows = a.slab_e * a.nr_pad;
            const size_t     gx         = (size_t) ((total_rows + 8 * r_par - 1) / (8 * r_par));
            constexpr size_t lds_b      = (TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ1_M)
                                              ? (2048u * sizeof(uint32_t) + 64u)
                                          : (TYPE == q4::T_IQ2_XXS)
                                              ? (256u * sizeof(uint64_t) + 128u * sizeof(uint32_t) + 64u)
                                              : (512u * sizeof(uint64_t) + 128u * sizeof(uint32_t) + 64u);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc lds(q4s_lds_size(lds_b), h);
                h.parallel_for<q4s_k_pf_wslab_iq<TYPE>>(q4s_range(gx, 1, 1, Q4_TC_NT),
                                                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                                            q4s_xmx::xmx_pf_w_slab_iq_body<TYPE>(q4_item(ndi),
                                                                                                 q4s_lds_ptr(lds), a);
                                                        });
            });
            return;
        }
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(256), h);
        h.parallel_for<q4s_k_pf_wslab_gen<TYPE>>(q4s_range((size_t) a.nr_pad, (size_t) a.slab_e, 1, Q4_TC_NT),
                                                 [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_TC_NT) {
                                                     q4s_xmx::xmx_pf_w_slab_gen_body<TYPE>(q4_item(ndi),
                                                                                           q4s_lds_ptr(lds), a);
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

int32_t q4s_pf_exp_cap(const q4a_mm & a, int32_t n_exp_hint) {
    int32_t cap = std::min<int32_t>(std::max<int32_t>(1, a.n_tiles), std::max<int32_t>(1, a.T));
    if (n_exp_hint > 0 && n_exp_hint < cap) {
        cap = n_exp_hint;
    }
    return std::max<int32_t>(1, cap);
}

int32_t q4s_pf_slab_e_for(int32_t exp_cap, int32_t nr_pad, int32_t ldk, size_t w_budget) {
    const size_t per_exp = (size_t) nr_pad * (size_t) ldk * sizeof(uint16_t) + (size_t) nr_pad * sizeof(float) + 512u;
    int32_t      se      = per_exp > 0 ? (int32_t) (w_budget / per_exp) : 1;
    if (se < 1) {
        se = 1;
    }
    if (se > exp_cap) {
        se = exp_cap;
    }
    if (se > 32) {
        se = 32;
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

template <int NT> void launch_hcmix_gate(sycl::queue & q, const q4a_tc_hcmix & a) {
    const size_t gx = (size_t) (((int64_t) a.ts * a.n_embd + NT - 1) / NT);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_tc_hcmix<NT>>(q4s_range(gx, 1, 1, (size_t) NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
            q4k_tc_hc_mix_gate<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

// w_up [hc * n_embd, n_rank] . lo[T, n_rank] -> gate[T, hc * n_embd], scaled by w_up.scale (the mixer's gate rows)
inline q4a_mm hc_mix_gemm_args(const q4a_hc_mix & a, float * gate) {
    q4a_mm gm{};
    gm.w     = a.w_up;
    gm.x     = a.lo;
    gm.ldx   = a.ldl;
    gm.y     = gate;  // nullptr in the size query: q4a_check_gemm is not reached
    gm.ldy   = a.hc * a.n_embd;
    gm.T     = a.T;
    gm.epi   = q4_epi_scale;
    gm.alpha = a.w_up.scale;
    return gm;
}

}  // namespace

bool q4s_xmx_ready(sycl::queue & q) {
#    if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
    namespace ex = sycl::ext::oneapi::experimental;
    try {
        const sycl::device d = q.get_device();
        if (d.get_info<ex::info::device::architecture>() != ex::architecture::intel_gpu_bmg_g21) {
            return false;
        }
        return sycl::is_compatible<q4s_k_xmx_hgemm<false>>(d);
    } catch (const sycl::exception &) {
        return false;
    }
#    else
    (void) q;
    return false;
#    endif
}

size_t q4s_xmx_gemm_tc_bytes(const q4a_mm & a, bool fp22) {
    const int32_t ldk      = (a.w.n_in + 63) & ~63;
    const int32_t t_pad    = q4s_pad32(a.T);
    const int32_t slab     = q4s_tc_slab_for(a.w.n_out, ldk, fp22);
    const int32_t slab_pad = q4s_pad32(slab);
    const size_t  mult     = fp22 ? 2u : 1u;
    const size_t  xb       = q4s_align256((size_t) t_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  csb      = q4s_align256((size_t) t_pad * sizeof(float));
    const size_t  wb       = q4s_align256((size_t) slab_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  wrb      = q4s_align256((size_t) slab_pad * sizeof(float));
    return mult * xb + csb + mult * wb + wrb;
}

void q4s_xmx_gemm_tc(sycl::queue & q, const q4a_mm & a, void * scratch, size_t scratch_bytes, bool fp22, bool reuse_x) {
    q4a_check_gemm(a, "gemm_tc");
    if (a.w.n_out == 0 || a.T <= 0) {
        return;
    }
    const size_t need = q4s_xmx_gemm_tc_bytes(a, fp22);
    if (scratch == nullptr || scratch_bytes < need) {
        q4s_xmx_gemm(q, a);
        return;
    }
    const int32_t ldk      = (a.w.n_in + 63) & ~63;
    const int32_t t_pad    = q4s_pad32(a.T);
    const int32_t slab     = q4s_tc_slab_for(a.w.n_out, ldk, fp22);
    const int32_t slab_pad = q4s_pad32(slab);
    const size_t  xb       = q4s_align256((size_t) t_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  csb      = q4s_align256((size_t) t_pad * sizeof(float));
    const size_t  wb       = q4s_align256((size_t) slab_pad * (size_t) ldk * sizeof(uint16_t));

    // x16 / x16_lo / inv_cs precede w16 so mm_multi can reuse X across projections with different n_out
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
        if (fp22) {
            launch_x_to_f16<true>(q, xa, t_pad);
        } else {
            launch_x_to_f16<false>(q, xa, t_pad);
        }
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
        if (fp22) {
            launch_w_to_f16<true>(q, wa, nr_pad);
        } else {
            launch_w_to_f16<false>(q, wa, nr_pad);
        }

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
        if (fp22) {
            launch_hgemm<true>(q, ga);
        } else {
            launch_hgemm<false>(q, ga);
        }
    }
}

size_t q4s_xmx_pf_tc_bytes(const q4a_mm & a, int32_t n_exp_hint) {
    const int32_t exp_cap = q4s_pf_exp_cap(a, n_exp_hint);
    const int32_t ldk     = (a.w.n_in + 63) & ~63;
    const int32_t nr_pad  = q4s_pad32(a.w.n_out);
    const int32_t se      = q4s_pf_slab_e_for(exp_cap, nr_pad, ldk, (size_t) 64u << 20);
    return q4s_pf_bytes_for(a, se, n_exp_hint);
}

size_t q4s_xmx_pf_tc_min_bytes(const q4a_mm & a, int32_t n_exp_hint) {
    return q4s_pf_bytes_for(a, 1, n_exp_hint);
}

void q4s_xmx_pf_tc(sycl::queue & q, const q4a_mm & a, void * scratch, size_t scratch_bytes, bool reuse_x,
                   int32_t n_exp_hint) {
    q4a_check_pf_gemm(a, "gemm_pf_tc");
    if (a.w.n_out == 0 || a.T <= 0 || a.n_tiles <= 0) {
        return;
    }
    const int32_t exp_cap = q4s_pf_exp_cap(a, n_exp_hint);
    const int32_t ldk     = (a.w.n_in + 63) & ~63;
    const int32_t t_pad   = (a.T + 63) & ~63;
    const int32_t nr_pad  = q4s_pad32(a.w.n_out);
    const size_t  xb      = q4s_align256((size_t) t_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  csb     = q4s_align256((size_t) t_pad * sizeof(float));
    const size_t  min_b   = q4s_pf_bytes_for(a, 1, n_exp_hint);
    if (scratch == nullptr || scratch_bytes < min_b) {
        q4s_xmx_pf_gemm(q, a);
        return;
    }
    const size_t rem_b = scratch_bytes - xb - csb;
    const size_t w_cap = std::min<size_t>(rem_b > 65536u ? rem_b - 65536u : 0u, (size_t) 64u << 20);
    int32_t      se    = q4s_pf_slab_e_for(exp_cap, nr_pad, ldk, w_cap);
    while (se > 1 && q4s_pf_bytes_for(a, se, n_exp_hint) > scratch_bytes) {
        se = std::max<int32_t>(1, se / 2);
    }
    const int32_t n_slabs = (exp_cap + se - 1) / se;
    const size_t  wb      = q4s_align256((size_t) se * (size_t) nr_pad * (size_t) ldk * sizeof(uint16_t));
    const size_t  wrb     = q4s_align256((size_t) se * (size_t) nr_pad * sizeof(float));

    // x16_bucket and inv_cs sit at the front of scratch so gate -> up reuse X without re-gathering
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
        launch_pf_x_to_f16(q, xa, t_pad);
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
    launch_pf_slab_prep(q, pr);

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

        switch (a.w.type) {
#    define Q4_CASE(T)                            \
        case q4::T_##T:                           \
            launch_pf_w_slab_t<q4::T_##T>(q, wa); \
            break;
            Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
            default: throw q4::error("q4s_xmx_pf_tc: no decoder for type " + std::to_string(a.w.type));
        }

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
        launch_pf_hgemm(q, ha, max_tiles_slab);
    }
}

size_t q4s_xmx_hc_mix_tc_bytes(const q4a_hc_mix & a) {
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
    const size_t  gb   = q4s_align256(q4s_xmx_gemm_tc_bytes(hc_mix_gemm_args(a, nullptr), false));
    const size_t  gate = q4s_align256((size_t) a.T * (size_t) D * sizeof(float));
    return gb + gate;
}

// The stream mixer on the matrix units: when hc == 4 and w_up fits in one slab, fuse the sigmoid-gated stream mean
// directly into the XMX epilogue (zero gate VRAM buffer); otherwise run the 2-pass gate GEMM + stream mean.
void q4s_xmx_hc_mix_tc(sycl::queue & q, const q4a_hc_mix & a, void * scratch, size_t scratch_bytes) {
    if (a.T <= 0 || a.n_embd <= 0 || a.hc <= 0) {
        return;
    }
    const size_t need = q4s_xmx_hc_mix_tc_bytes(a);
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
        launch_x_to_f16<false>(q, xa, t_pad);

        q4a_tc_w wa{};
        wa.w       = a.w_up;
        wa.row_off = 0;
        wa.n_rows  = nrows;
        wa.ldk     = ldk;
        wa.w16     = w16;
        wa.w16_lo  = nullptr;
        wa.inv_wr  = inv_wr;
        launch_w_to_f16<false>(q, wa, nrows);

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
        launch_hcmix4(q, ha);
        return;
    }
    const size_t gb   = q4s_align256(q4s_xmx_gemm_tc_bytes(hc_mix_gemm_args(a, nullptr), false));
    float *      gate = reinterpret_cast<float *>(static_cast<uint8_t *>(scratch) + gb);
    q4s_xmx_gemm_tc(q, hc_mix_gemm_args(a, gate), scratch, gb, false);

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
    launch_hcmix_gate<Q4_TC_NT>(q, hm);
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
    return q4s_xmx_ready(q);
}

template <bool Q_SPLIT> static void launch_attn_pf(sycl::queue & q, const q4a_attn & a) {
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

void q4s_xmx_attn_pf(sycl::queue & q, const q4a_attn & a) {
    (void) q4k_attn_args_check(a, 1);
    if (a.kv.kv_type == q4a_kv_f32) {
        launch_attn_pf<true>(q, a);
    } else {
        launch_attn_pf<false>(q, a);
    }
}

void q4s_xmx_gemm(sycl::queue & q, const q4a_mm & a) {
    q4a_check_gemm(a, "gemm_mma");
    if (a.w.n_out == 0) {
        return;
    }
    switch (a.w.type) {
#    define Q4_CASE(T)                                     \
        case q4::T_##T:                                    \
            q4s_xmx_gemm_legacy<Q4_GEMM_NT, q4::T_##T>(q, a); \
            break;
        Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
        default: throw q4::error("q4s_xmx_gemm: no decoder for type " + std::to_string(a.w.type));
    }
}

void q4s_xmx_pf_gemm(sycl::queue & q, const q4a_mm & a) {
    q4a_check_pf_gemm(a, "gemm_pf");
    if (a.w.n_out == 0) {
        return;
    }
    switch (a.w.type) {
#    define Q4_CASE(T)                                   \
        case q4::T_##T:                                  \
            q4s_xmx_pf_legacy<Q4_GEMM_NT, q4::T_##T>(q, a); \
            break;
        Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
        default: throw q4::error("q4s_xmx_pf_gemm: no decoder for type " + std::to_string(a.w.type));
    }
}

void q4s_xmx_check(sycl::queue & q) {
    if (!q4s_xmx_ready(q)) {
        return;
    }
    q4s_check_kernel<q4s_k_xmx_hgemm<false>>(q, Q4_TC_NT, "q4s_xmx_hgemm<F16>");
    q4s_check_kernel<q4s_k_xmx_hgemm<true>>(q, Q4_TC_NT, "q4s_xmx_hgemm<FP22>");
    q4s_check_kernel<q4s_k_xmx_hcmix4>(q, Q4_TC_NT, "q4s_xmx_hcmix4");
    q4s_check_kernel<q4s_k_pf_x16>(q, Q4_TC_NT, "q4s_pf_x16");
    q4s_check_kernel<q4s_k_pf_prep>(q, Q4_TC_NT, "q4s_pf_prep");
    q4s_check_kernel<q4s_k_xmx_pf_hgemm>(q, q4s_pf_hgemm_nt, "q4s_xmx_pf_hgemm");
    q4s_check_kernel<q4s_k_tc_x16<false>>(q, Q4_TC_NT, "q4s_tc_x16<F16>");
    q4s_check_kernel<q4s_k_tc_x16<true>>(q, Q4_TC_NT, "q4s_tc_x16<FP22>");
    q4s_check_kernel<q4s_k_tc_hcmix<Q4_TC_NT>>(q, Q4_TC_NT, "q4k_tc_hc_mix_gate<256>");
    q4s_check_kernel<q4s_k_xmx_attn_pf<false>>(q, Q4_SYCL_APF_NT, "q4s_xmx_attn_pf<F16>");
    q4s_check_kernel<q4s_k_xmx_attn_pf<true>>(q, Q4_SYCL_APF_NT, "q4s_xmx_attn_pf<FP22>");
    q4s_check_kernel<q4s_k_tc_w16_n256<q4::T_Q4_K>>(q, Q4_TC_NT, "q4s_tc_w16_n256<Q4_K>");
    q4s_check_kernel<q4s_k_tc_w16_n256<q4::T_Q5_K>>(q, Q4_TC_NT, "q4s_tc_w16_n256<Q5_K>");
    q4s_check_kernel<q4s_k_tc_w16_n256<q4::T_Q6_K>>(q, Q4_TC_NT, "q4s_tc_w16_n256<Q6_K>");
    q4s_check_kernel<q4s_k_pf_wslab_iq<q4::T_IQ1_S>>(q, Q4_TC_NT, "q4s_pf_wslab_iq<IQ1_S>");
    q4s_check_kernel<q4s_k_pf_wslab_iq<q4::T_IQ1_M>>(q, Q4_TC_NT, "q4s_pf_wslab_iq<IQ1_M>");
    q4s_check_kernel<q4s_k_pf_wslab_iq<q4::T_IQ2_XXS>>(q, Q4_TC_NT, "q4s_pf_wslab_iq<IQ2_XXS>");
    q4s_check_kernel<q4s_k_pf_wslab_iq<q4::T_IQ2_XS>>(q, Q4_TC_NT, "q4s_pf_wslab_iq<IQ2_XS>");
#    define Q4_CHECK(T)                                                                                                 \
        q4s_check_kernel<q4s_k_xmx_gemm<Q4_GEMM_NT, q4::T_##T>>(q, Q4_GEMM_NT, "q4s_xmx_gemm<256, " #T ">");            \
        q4s_check_kernel<q4s_k_xmx_pf<Q4_GEMM_NT, q4::T_##T>>(q, Q4_GEMM_NT, "q4s_xmx_pf<256, " #T ">");                \
        q4s_check_kernel<q4s_k_pf_wslab_gen<q4::T_##T>>(q, Q4_TC_NT, "q4s_pf_wslab_gen<" #T ">");
    Q4_WTYPES(Q4_CHECK)
#    undef Q4_CHECK
}

#elif defined(Q4_SYCL_HAS_XMX)

bool   q4s_xmx_ready(sycl::queue &) { return false; }
void   q4s_xmx_gemm(sycl::queue &, const q4a_mm &) { throw q4::error("q4s_xmx_gemm: not built for this sub-group size"); }
void   q4s_xmx_pf_gemm(sycl::queue &, const q4a_mm &) { throw q4::error("q4s_xmx_pf_gemm: not built for this sub-group size"); }
size_t q4s_xmx_gemm_tc_bytes(const q4a_mm &, bool) { return 0; }
void   q4s_xmx_gemm_tc(sycl::queue &, const q4a_mm &, void *, size_t, bool, bool) {
    throw q4::error("q4s_xmx_gemm_tc: not built for this sub-group size");
}
size_t q4s_xmx_pf_tc_bytes(const q4a_mm &, int32_t) { return 0; }
size_t q4s_xmx_pf_tc_min_bytes(const q4a_mm &, int32_t) { return 0; }
void   q4s_xmx_pf_tc(sycl::queue &, const q4a_mm &, void *, size_t, bool, int32_t) {
    throw q4::error("q4s_xmx_pf_tc: not built for this sub-group size");
}
size_t q4s_xmx_hc_mix_tc_bytes(const q4a_hc_mix &) { return 0; }
void   q4s_xmx_hc_mix_tc(sycl::queue &, const q4a_hc_mix &, void *, size_t) {
    throw q4::error("q4s_xmx_hc_mix_tc: not built for this sub-group size");
}
bool   q4s_xmx_attn_pf_supported(sycl::queue &, const q4a_attn &) { return false; }
void   q4s_xmx_attn_pf(sycl::queue &, const q4a_attn &) {
    throw q4::error("q4s_xmx_attn_pf: not built for this sub-group size");
}
void q4s_xmx_check(sycl::queue &) {}

#endif
