// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// sycl/q4s_fitq.cpp - Intel SYCL launchers for FITQ 1.0 kernels:
//   - Canonical exact FP32 (--repeatable): gpu/q4k_fitq_canon.h
//   - Fast A8 dp4a decode/verify & non-XMX fallback: gpu/q4k_fitq_rot_a8.h, gpu/q4k_fitq_dp4a.h
//   - Fast Intel Xe2+ INT8 XMX prompt & verify GEMM (T > caps->fitq_tc_min_t and grouped MoE tiles): sycl/q4s_fitq_xmx.h
// Never uses Q4_WARP; sizes token chunks, split-K, and L2 swizzle from q4_gpu_caps.

#include "q4s_ctx.h"
#include "q4s_fitq_dec.h"
#include "q4s_fitq_rot.h"
#include "q4s_fitq_xmx.h"
#include "../gpu/q4k_fitq_canon.h"
#include "../gpu/q4k_fitq_dp4a.h"
#include "../gpu/q4k_fitq_rot_a8.h"
#include "../gpu/q4k_fitq_tc_f16.h"  // q4k_fitq_plan_swizzle

#include <algorithm>
#include <string>

namespace {

class q4s_k_fitq_rot_in;
class q4s_k_fitq_fwht_stage;
template <int TC> class q4s_k_fitq_mm_canon;
class q4s_k_fitq_moe_mat;
class q4s_k_fitq_moe_swiglu;
class q4s_k_fitq_moe_down_comb;
class q4s_k_fitq_rot_a8;
class q4s_k_fitq_rot_a8_sg512;
class q4s_k_fitq_rot_a8_sg512_swiglu_bf16;
class q4s_k_fitq_rot_a8_sg512_compact;
class q4s_k_fitq_rot_a8_sg512_swiglu_bf16_compact;
class q4s_k_fitq_merge_tiles;
class q4s_k_fitq_rot_a8_2048;
class q4s_k_fitq_rot_a8_4096;
class q4s_k_fitq_quant_row_a8;
template <int TC> class q4s_k_fitq_dp4a;
template <int TC> class q4s_k_fitq_dp4a_blk128;
template <int TC> class q4s_k_fitq_plain8_mv;
template <int TC> class q4s_k_fitq_dec_slab128;
template <int TC> class q4s_k_fitq_bp4_full;
class q4s_k_fitq_bp4_prep;
template <int TC> class q4s_k_fitq_bp4_stage1;
class q4s_k_fitq_bp4_seed;
class q4s_k_fitq_bp4_stage2;
class q4s_k_fitq_bp4_fin;
class q4s_k_fitq_moe_grp;
class q4s_k_fitq_fin;

void q4s_fitq_check_w(const q4_wdesc & w, bool is_expert, const char * who) {
    if (w.type != q4::T_FITQ || w.fitq == nullptr) {
        throw q4::error(std::string(who) + ": expected T_FITQ weight with device slice descriptors");
    }
    if (w.n_in <= 0 || w.n_out <= 0 || (w.n_in & 15) != 0 || (w.n_out & 15) != 0) {
        throw q4::error(std::string(who) + ": FITQ matrix dimensions must be positive multiples of 16");
    }
    constexpr uintptr_t desc_align_mask = alignof(q4_fitq_slice_desc) - 1u;
    if ((reinterpret_cast<uintptr_t>(w.fitq) & desc_align_mask) != 0u) {
        throw q4::error(std::string(who) + ": FITQ slice descriptor pointer must satisfy alignof(q4_fitq_slice_desc)");
    }
    if (w.fitq_rot_in > 1 &&
        ((w.fitq_rot_in & (w.fitq_rot_in - 1)) != 0 || w.fitq_rot_in > w.n_in || (w.n_in % w.fitq_rot_in) != 0)) {
        throw q4::error(std::string(who) + ": invalid FITQ input rotation block size");
    }
    if (w.fitq_rot_out > 1 &&
        ((w.fitq_rot_out & (w.fitq_rot_out - 1)) != 0 || w.fitq_rot_out > w.n_out || (w.n_out % w.fitq_rot_out) != 0)) {
        throw q4::error(std::string(who) + ": invalid FITQ output rotation block size");
    }
    if (is_expert) {
        if (w.experts == nullptr) {
            throw q4::error(std::string(who) + ": FITQ expert weight requires non-null experts pointer table");
        }
        constexpr uintptr_t ptr_align_mask = alignof(const uint8_t *) - 1u;
        if ((reinterpret_cast<uintptr_t>(w.experts) & ptr_align_mask) != 0u) {
            throw q4::error(std::string(who) + ": FITQ expert pointer table must be pointer-aligned");
        }
    } else if (w.data == nullptr) {
        throw q4::error(std::string(who) + ": dense FITQ weight requires non-null data pointer");
    }
}

int32_t q4s_fitq_checked_grid(int64_t n, int64_t blk, const char * who, int32_t max_val = INT32_MAX) {
    int32_t out = 0;
    if (!q4_fitq_checked_cdiv_i32(n, blk, out, max_val)) {
        throw q4::error(std::string(who) + ": grid dimension exceeds INT32_MAX");
    }
    return out;
}

int32_t q4s_fitq_checked_grid_prod(int64_t a, int64_t b, const char * who, int32_t max_val = INT32_MAX) {
    int32_t out = 0;
    if (!q4_fitq_checked_prod_i32(a, b, out, max_val)) {
        throw q4::error(std::string(who) + ": combined launch grid exceeds INT32_MAX");
    }
    return out;
}

void q4s_fitq_check_moe_up_args(const q4a_moe & a, const char * who) {
    if (a.n_ff <= 0 || a.n_ff > INT32_MAX / 2) {
        throw q4::error(std::string(who) + ": invalid n_ff (must be in 1..INT32_MAX/2)");
    }
    if (a.n_embd <= 0) {
        throw q4::error(std::string(who) + ": invalid n_embd");
    }
    const bool mr = q4a_moe_merged(a);
    if (mr) {
        if (static_cast<int64_t>(a.gate_up.n_out) != 2ll * static_cast<int64_t>(a.n_ff) ||
            a.gate_up.n_in != a.n_embd) {
            throw q4::error(std::string(who) + ": gate_up dimensions do not match (n_embd, 2 * n_ff)");
        }
    } else {
        if (a.gate.n_out != a.n_ff || a.up.n_out != a.n_ff ||
            a.gate.n_in != a.n_embd || a.up.n_in != a.n_embd) {
            throw q4::error(std::string(who) + ": gate/up dimensions do not match (n_embd, n_ff)");
        }
    }
    (void) q4s_fitq_checked_grid(a.n_ff, q4k_fitq_nt, who);
}

void q4s_fitq_check_mm_args(const q4a_mm & a, const char * who) {
    const int32_t K = a.w.n_in;
    const int32_t N = a.w.n_out;
    if (a.T <= 0 || K <= 0 || N <= 0 || a.x == nullptr || a.y == nullptr || a.ldx < K) {
        throw q4::error(std::string(who) + ": invalid input/output buffers or pitches");
    }
    if (a.tiles != nullptr && (a.n_tiles <= 0 || a.cols == nullptr || a.max_experts <= 0)) {
        throw q4::error(std::string(who) + ": tiled FITQ launch requires positive n_tiles, max_experts, and non-null cols");
    }
    if (a.epi < q4_epi_none || a.epi > q4_epi_hc_combine) {
        throw q4::error(std::string(who) + ": unknown epilogue");
    }
    if (a.epi == q4_epi_hc_combine) {
        throw q4::error(std::string(who) + ": q4_epi_hc_combine is supported only on native HIP");
    }
    if (a.epi == q4_epi_col && a.col_scale == nullptr) {
        throw q4::error(std::string(who) + ": q4_epi_col requires col_scale");
    }
    if (a.epi == q4_epi_scale_silu_lo) {
        if (a.y2 != nullptr) {
            if (a.n_lo <= 0 || a.n_lo >= N || a.ldy < a.n_lo || a.ldy2 < N - a.n_lo) {
                throw q4::error(std::string(who) + ": invalid split q4_epi_scale_silu_lo n_lo/ldy/ldy2");
            }
        } else if (a.n_lo < 0 || a.n_lo > N || a.ldy < N) {
            throw q4::error(std::string(who) + ": invalid q4_epi_scale_silu_lo n_lo/ldy");
        }
    } else if (a.ldy < N) {
        throw q4::error(std::string(who) + ": ldy smaller than output rows");
    }
}

uint64_t q4s_fitq_align4(uint64_t n) {
    return (n + 3ull) & ~3ull;
}

uint64_t q4s_fitq_align16(uint64_t n) {
    return (n + 15ull) & ~15ull;
}

struct q4s_fitq_bump {
    float *  base = nullptr;
    uint64_t cap  = 0;
    uint64_t pos  = 0;

    template <class T>
    T * take(uint64_t count) {
        const uint64_t bytes  = count * sizeof(T);
        const uint64_t floats = q4s_fitq_align4((bytes + 3ull) / 4ull);
        if (pos + floats > cap) {
            return nullptr;
        }
        T * ptr = reinterpret_cast<T *>(base + pos);
        pos += floats;
        return ptr;
    }

    template <class T>
    T * take64(uint64_t count) {
        const uint64_t start  = q4s_fitq_align16(pos);
        const uint64_t bytes  = count * sizeof(T);
        const uint64_t floats = q4s_fitq_align16((bytes + 3ull) / 4ull);
        if (start + floats > cap) {
            return nullptr;
        }
        T * ptr = reinterpret_cast<T *>(base + start);
        pos     = start + floats;
        return ptr;
    }
};

void q4s_fitq_launch_rot(sycl::queue & q, const q4a_fitq_rot & r_in, int32_t n_rows, size_t gx,
                         const q4_gpu_caps * caps) {
    const int32_t rot_in   = r_in.rot_in > 1 ? r_in.rot_in : 1;
    const size_t  blk_smem = (caps != nullptr && caps->smem_per_block > 0) ? caps->smem_per_block : 32768u;
    const int32_t sub_rot  = q4k_fitq_max_smem_rot(rot_in, blk_smem);
    const size_t  gy       = static_cast<size_t>(
        rot_in > 1 ? q4s_fitq_checked_grid(r_in.K, sub_rot, "q4s_fitq_launch_rot")
                   : q4s_fitq_checked_grid(r_in.K, q4k_fitq_nt, "q4s_fitq_launch_rot"));
    const size_t  fgx = (sub_rot < rot_in && n_rows > 0)
                            ? static_cast<size_t>(q4s_fitq_checked_grid(r_in.K / 2, q4k_fitq_nt, "q4s_fitq_launch_rot"))
                            : 0u;
    q4a_fitq_rot  ra  = r_in;
    ra.rot_in         = rot_in;
    ra.sub_rot        = sub_rot;
    const size_t lds_bytes = q4k_fitq_rot_lds(sub_rot);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_fitq_rot_in>(q4s_range(gx, gy, 1, q4k_fitq_nt),
                                          [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_nt) {
                                              q4k_fitq_rot_in<q4k_fitq_nt>(q4_item(ndi), q4s_lds_ptr(lds), ra);
                                          });
    });
    if (sub_rot < rot_in && n_rows > 0) {
        for (int32_t h_st = sub_rot; h_st < rot_in; h_st <<= 1) {
            q4a_fitq_fwht_stage st{};
            st.y      = r_in.y;
            st.n_rows = n_rows;
            st.K      = r_in.K;
            st.rot_in = rot_in;
            st.h      = h_st;
            st.scale  = (h_st == (rot_in >> 1)) ? q4k_fitq_inv_sqrt_pow2(rot_in) : 1.0f;
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_fitq_fwht_stage>(q4s_range(fgx, (size_t) n_rows, 1, q4k_fitq_nt),
                                                      [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_nt) {
                                                          q4k_fitq_fwht_stage_global<q4k_fitq_nt>(q4_item(ndi), st);
                                                      });
            });
        }
    }
}

template <int TC>
void q4s_fitq_launch_mm_t(sycl::queue & q, const q4a_fitq_mm & ma, size_t gx, size_t gy, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_fitq_mm_canon<TC>>(q4s_range(gx, gy, 1, q4k_fitq_nt),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_nt) {
                                                    q4k_fitq_mm_canon<q4k_fitq_nt, TC>(q4_item(ndi), q4s_lds_ptr(lds), ma);
                                                });
    });
}

void q4s_fitq_launch_mm_tc(sycl::queue & q, const q4a_fitq_mm & ma, int32_t tc, size_t gx, size_t gy, size_t lds) {
    switch (tc) {
        case 1: q4s_fitq_launch_mm_t<1>(q, ma, gx, gy, lds); break;
        case 2: q4s_fitq_launch_mm_t<2>(q, ma, gx, gy, lds); break;
        case 4: q4s_fitq_launch_mm_t<4>(q, ma, gx, gy, lds); break;
        default: q4s_fitq_launch_mm_t<8>(q, ma, gx, gy, lds); break;
    }
}

void q4s_fitq_launch_moe_mat(sycl::queue & q, const q4a_fitq_moe_mat & ma, size_t gx, size_t gy, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_fitq_moe_mat>(q4s_range(gx, gy, 1, q4k_fitq_nt),
                                           [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_nt) {
                                               q4k_fitq_moe_mat_canon<q4k_fitq_nt>(q4_item(ndi), q4s_lds_ptr(lds), ma);
                                           });
    });
}

void q4s_fitq_launch_swiglu(sycl::queue & q, const q4a_fitq_moe_post & pa, size_t gx, size_t gy) {
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_fitq_moe_swiglu>(q4s_range(gx, gy, 1, q4k_fitq_nt),
                                              [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_nt) {
                                                  q4k_fitq_moe_swiglu<q4k_fitq_nt>(q4_item(ndi), nullptr, pa);
                                              });
    });
}

void q4s_fitq_launch_down_comb(sycl::queue & q, const q4a_fitq_moe_post & pa, size_t gx, size_t gy) {
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_fitq_moe_down_comb>(q4s_range(gx, gy, 1, q4k_fitq_nt),
                                                 [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_nt) {
                                                     q4k_fitq_moe_down_comb<q4k_fitq_nt>(q4_item(ndi), nullptr, pa);
                                                 });
    });
}

void q4s_fitq_launch_rot_a8(sycl::queue & q, const q4a_fitq_rot_a8 & ra, int32_t rot_in, int32_t n_rows, size_t gx,
                            float * xrot_tmp, const q4_gpu_caps * caps = nullptr) {
    if (ra.K == 512 && rot_in == 512 && ra.xh == nullptr) {
        constexpr int rows_per_wg = q4s_fitq_rot512_nt / Q4_SYCL_SG;
        const size_t  rgx         = (ra.mode == 2)
                                        ? gx
                                        : static_cast<size_t>(
                                              q4s_fitq_checked_grid(n_rows, rows_per_wg, "q4s_fitq_launch_rot_a8"));
        const size_t  rgy         = (ra.mode == 2) ? (size_t) (64 / rows_per_wg) : 1u;
        if (ra.swiglu_bf16 != 0) {
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_fitq_rot_a8_sg512_swiglu_bf16>(
                    q4s_range(rgx, rgy, 1, q4s_fitq_rot512_nt),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_fitq_rot512_nt) {
                        q4s_fitq_rot_a8_sg512_body<q4s_fitq_rot512_nt, true>(q4_item(ndi), ra);
                    });
            });
        } else {
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_fitq_rot_a8_sg512>(
                    q4s_range(rgx, rgy, 1, q4s_fitq_rot512_nt),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_fitq_rot512_nt) {
                        q4s_fitq_rot_a8_sg512_body<q4s_fitq_rot512_nt, false>(q4_item(ndi), ra);
                    });
            });
        }
        return;
    }
    const size_t smem = (caps != nullptr && caps->smem_per_block > 0u)
                            ? caps->smem_per_block
                            : (size_t) q.get_device().get_info<sycl::info::device::local_mem_size>();
    if constexpr (Q4_SYCL_SG == 16) {
        if (ra.swiglu_bf16 == 0 && ra.K == 2048 && rot_in == 2048 && ra.xh == nullptr &&
            smem >= q4s_fitq_rot2048_lds()) {
            const size_t gy = (ra.mode == 2) ? 64u : 1u;
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc lds(q4s_lds_size(q4s_fitq_rot2048_lds()), h);
                h.parallel_for<q4s_k_fitq_rot_a8_2048>(
                    q4s_range(gx, gy, 1, q4s_fitq_rot2048_nt),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_fitq_rot2048_nt) {
                        q4s_fitq_rot_a8_sg16_2048_body(q4_item(ndi), q4s_lds_ptr(lds), ra);
                    });
            });
            return;
        }
        if (ra.swiglu_bf16 == 0 && ra.K == 4096 && rot_in == 4096 && ra.xh == nullptr &&
            smem >= q4s_fitq_rot4096_lds()) {
            const size_t gy = (ra.mode == 2) ? 64u : 1u;
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc lds(q4s_lds_size(q4s_fitq_rot4096_lds()), h);
                h.parallel_for<q4s_k_fitq_rot_a8_4096>(
                    q4s_range(gx, gy, 1, q4s_fitq_rot4096_nt),
                    [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_fitq_rot4096_nt) {
                        q4s_fitq_rot_a8_sg16_4096_body(q4_item(ndi), q4s_lds_ptr(lds), ra);
                    });
            });
            return;
        }
    }
    if (ra.K <= q4k_fitq_a8_max_fused_k && q4k_fitq_rot_a8_lds(ra.K, q4k_fitq_nt) <= smem) {
        const size_t lds_bytes = q4k_fitq_rot_a8_lds(ra.K, q4k_fitq_nt);
        const size_t gy        = (ra.mode == 2) ? 64u : 1u;
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
            h.parallel_for<q4s_k_fitq_rot_a8>(q4s_range(gx, gy, 1, q4k_fitq_nt),
                                              [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_nt) {
                                                  q4k_fitq_rot_a8<q4k_fitq_nt>(q4_item(ndi), q4s_lds_ptr(lds), ra);
                                              });
        });
        return;
    }
    q4a_fitq_rot r0{};
    r0.x      = ra.x;
    r0.y      = xrot_tmp;
    r0.fitq   = ra.fitq;
    r0.cols   = ra.cols;
    r0.tiles  = ra.tiles;
    r0.sel    = ra.sel;
    r0.K      = ra.K;
    r0.ldx    = ra.ldx;
    r0.T      = ra.T;
    r0.t0     = ra.t0;
    r0.k0     = ra.k0;
    r0.k_il   = ra.k_il;
    r0.lsel   = ra.lsel;
    r0.rot_in      = rot_in;
    r0.mode        = ra.mode;
    r0.max_experts = ra.max_experts;
    r0.total_cols  = ra.total_cols;
    r0.max_nc      = ra.max_nc;
    q4s_fitq_launch_rot(q, r0, n_rows, gx, caps);

    q4a_fitq_rot_a8 q1 = ra;
    q1.xrot_in         = xrot_tmp;
    q1.T               = n_rows;
    const size_t q_lds = q4k_fitq_quant_row_lds(q4k_fitq_nt);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q_lds), h);
        h.parallel_for<q4s_k_fitq_quant_row_a8>(q4s_range((size_t) n_rows, 1, 1, q4k_fitq_nt),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_nt) {
                                                    q4k_fitq_quant_row_a8<q4k_fitq_nt>(q4_item(ndi), q4s_lds_ptr(lds), q1);
                                                });
    });
}

template <int TC>
void q4s_fitq_launch_dp4a_t(sycl::queue & q, const q4a_fitq_dp4a & da, size_t gx, size_t gy, size_t gz) {
    const size_t lds_bytes = q4k_fitq_dp4a_lds();
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_fitq_dp4a<TC>>(q4s_range(gx, gy, gz, q4k_fitq_dp4a_nt),
                                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_dp4a_nt) {
                                                q4k_fitq_dp4a_mm<q4k_fitq_dp4a_nt, TC>(q4_item(ndi), q4s_lds_ptr(lds), da);
                                            });
    });
}

void q4s_fitq_launch_dp4a_tc(sycl::queue & q, const q4a_fitq_dp4a & da, int32_t tc, size_t gx, size_t gy, size_t gz) {
    switch (tc) {
        case 1: q4s_fitq_launch_dp4a_t<1>(q, da, gx, gy, gz); break;
        case 2: q4s_fitq_launch_dp4a_t<2>(q, da, gx, gy, gz); break;
        case 4: q4s_fitq_launch_dp4a_t<4>(q, da, gx, gy, gz); break;
        default: q4s_fitq_launch_dp4a_t<8>(q, da, gx, gy, gz); break;
    }
}

template <int TC>
void q4s_fitq_launch_dp4a_blk128_t(sycl::queue & q, const q4a_fitq_dp4a & da, size_t gx, size_t gy) {
    const size_t lds_bytes = q4k_fitq_dp4a_lds();
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_fitq_dp4a_blk128<TC>>(q4s_range(gx, gy, 1, q4k_fitq_dp4a_nt),
                                                   [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_dp4a_nt) {
                                                       q4k_fitq_dp4a_blk128<q4k_fitq_dp4a_nt, TC>(q4_item(ndi),
                                                                                                  q4s_lds_ptr(lds), da);
                                                   });
    });
}

void q4s_fitq_launch_dp4a_blk128_tc(sycl::queue & q, const q4a_fitq_dp4a & da, int32_t tc, size_t gx, size_t gy) {
    switch (tc) {
        case 1: q4s_fitq_launch_dp4a_blk128_t<1>(q, da, gx, gy); break;
        case 2: q4s_fitq_launch_dp4a_blk128_t<2>(q, da, gx, gy); break;
        case 4: q4s_fitq_launch_dp4a_blk128_t<4>(q, da, gx, gy); break;
        default: q4s_fitq_launch_dp4a_blk128_t<8>(q, da, gx, gy); break;
    }
}

template <int TC>
void q4s_fitq_launch_plain8_mv_t(sycl::queue & q, const q4a_fitq_dec & da, size_t gx, size_t gy) {
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_fitq_plain8_mv<TC>>(q4s_range(gx, gy, 1, q4s_fitq_plain8_mv_nt),
                                                 [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_fitq_plain8_mv_nt) {
                                                     q4s_fitq_plain8_mv_body<TC>(q4_item(ndi), da);
                                                 });
    });
}

void q4s_fitq_launch_plain8_mv_tc(sycl::queue & q, const q4a_fitq_dec & da, int32_t tc, size_t gx, size_t gy) {
    switch (tc) {
        case 1: q4s_fitq_launch_plain8_mv_t<1>(q, da, gx, gy); break;
        case 2: q4s_fitq_launch_plain8_mv_t<2>(q, da, gx, gy); break;
        case 4: q4s_fitq_launch_plain8_mv_t<4>(q, da, gx, gy); break;
        default: q4s_fitq_launch_plain8_mv_t<8>(q, da, gx, gy); break;
    }
}

template <int TC>
void q4s_fitq_launch_dec_slab128_t(sycl::queue & q, const q4a_fitq_dec & da, size_t gx, size_t gy, size_t gz = 1u) {
    const size_t lds_bytes = q4s_fitq_dec_slab128_lds(TC);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_fitq_dec_slab128<TC>>(
            q4s_range(gx, gy, gz, q4s_fitq_slab128_nt),
            Q4S_KERNEL_GRF256(q4s_fitq_slab128_nt, [=](sycl::nd_item<3> ndi) {
                q4s_fitq_dec_slab128_body<TC>(q4_item(ndi), q4s_lds_ptr(lds), da);
            }));
    });
}

void q4s_fitq_launch_dec_slab128_tc(sycl::queue & q, const q4a_fitq_dec & da, int32_t tc, size_t gx, size_t gy,
                                    size_t gz = 1u) {
    switch (tc) {
        case 1: q4s_fitq_launch_dec_slab128_t<1>(q, da, gx, gy, gz); break;
        case 2: q4s_fitq_launch_dec_slab128_t<2>(q, da, gx, gy, gz); break;
        case 4: q4s_fitq_launch_dec_slab128_t<4>(q, da, gx, gy, gz); break;
        default: q4s_fitq_launch_dec_slab128_t<8>(q, da, gx, gy, gz); break;
    }
}

void q4s_fitq_skip_splitk(float *& scratch, uint64_t & scratch_floats, const q4_gpu_caps * caps) {
    const uint64_t sk_f = q4_fitq_splitk_floats(caps);
    if (scratch != nullptr && scratch_floats > sk_f) {
        scratch += sk_f;
        scratch_floats -= sk_f;
    }
}

void q4s_fitq_launch_rot_a8_sg512_compact(sycl::queue & q, const q4a_fitq_rot_a8 & ra, size_t gx) {
    constexpr int rows_per_wg = q4s_fitq_rot512_nt / Q4_SYCL_SG;
    const size_t  rgy         = (size_t) (64 / rows_per_wg);
    if (ra.swiglu_bf16 != 0) {
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_fitq_rot_a8_sg512_swiglu_bf16_compact>(
                q4s_range(gx, rgy, 1, q4s_fitq_rot512_nt),
                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_fitq_rot512_nt) {
                    q4s_fitq_rot_a8_sg512_body<q4s_fitq_rot512_nt, true, true>(q4_item(ndi), ra);
                });
        });
    } else {
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_fitq_rot_a8_sg512_compact>(
                q4s_range(gx, rgy, 1, q4s_fitq_rot512_nt),
                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_fitq_rot512_nt) {
                    q4s_fitq_rot_a8_sg512_body<q4s_fitq_rot512_nt, false, true>(q4_item(ndi), ra);
                });
        });
    }
}

void q4s_fitq_launch_merge_tiles(sycl::queue & q, const int32_t * src_tiles, int32_t * dst_tiles, int32_t n_tiles,
                                 int32_t src_max_nc, int32_t max_merged_nc, int32_t max_experts, int32_t total_cols) {
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_fitq_merge_tiles>(
            q4s_range(1, 1, 1, 64), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
                if (ndi.get_local_id(2) != 0) {
                    return;
                }
                int32_t out_n = 0;
                for (int32_t i = 0; i < n_tiles; ++i) {
                    const int32_t e  = src_tiles[3 * i + 0];
                    const int32_t c0 = src_tiles[3 * i + 1];
                    const int32_t nc = src_tiles[3 * i + 2];
                    if (!q4k_fitq_tile_valid(e, c0, nc, max_experts, total_cols, src_max_nc)) {
                        continue;
                    }
                    if (out_n > 0 && dst_tiles[3 * (out_n - 1) + 0] == e &&
                        dst_tiles[3 * (out_n - 1) + 1] + dst_tiles[3 * (out_n - 1) + 2] == c0 &&
                        dst_tiles[3 * (out_n - 1) + 2] + nc <= max_merged_nc) {
                        dst_tiles[3 * (out_n - 1) + 2] += nc;
                    } else {
                        dst_tiles[3 * out_n + 0] = e;
                        dst_tiles[3 * out_n + 1] = c0;
                        dst_tiles[3 * out_n + 2] = nc;
                        ++out_n;
                    }
                }
                for (int32_t i = out_n; i < n_tiles; ++i) {
                    dst_tiles[3 * i + 0] = -1;
                    dst_tiles[3 * i + 1] = 0;
                    dst_tiles[3 * i + 2] = 0;
                }
            });
    });
}

void q4s_fitq_launch_moe_grp(sycl::queue & q, const q4a_fitq_moe_grp & ga) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4k_fitq_moe_grp_lds()), h);
        h.parallel_for<q4s_k_fitq_moe_grp>(q4s_range(1, 1, 1, q4s_fitq_moe_grp_nt),
                                           [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_fitq_moe_grp_nt) {
                                               q4k_fitq_moe_group_slots<q4s_fitq_moe_grp_nt>(q4_item(ndi),
                                                                                             q4s_lds_ptr(lds), ga);
                                           });
    });
}

void q4s_fitq_launch_fin(sycl::queue & q, const q4a_fitq_fin & fa, size_t gx, size_t gy, int32_t blk_rows) {
    const size_t lds_bytes = q4k_fitq_fin_lds(blk_rows);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_fitq_fin>(q4s_range(gx, gy, 1, q4k_fitq_fin_nt),
                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_fin_nt) {
                                           q4k_fitq_a8_finalize<q4k_fitq_fin_nt>(q4_item(ndi), q4s_lds_ptr(lds), fa);
                                       });
    });
}

void q4s_fitq_mm_fast(sycl::queue & q, const q4a_mm & a, float * scratch, uint64_t scratch_floats,
                      const q4_gpu_caps * caps, bool swiglu_bf16 = false) {
    const auto sk_view = q4_fitq_carve_splitk(scratch, scratch_floats, caps);
    if (sk_view.reserved_floats > 0ull && scratch_floats > sk_view.reserved_floats) {
        scratch += sk_view.reserved_floats;
        scratch_floats -= sk_view.reserved_floats;
    }
    const int32_t K        = a.w.n_in;
    const int32_t N        = a.w.n_out;
    const int32_t rot_in   = a.w.fitq_rot_in > 1 ? a.w.fitq_rot_in : 1;
    const int32_t rot_out  = a.w.fitq_rot_out > 1 ? a.w.fitq_rot_out : 1;
    const int32_t blk_rows = rot_out > 16 ? rot_out : 16;
    const int32_t n_blocks = N / blk_rows;
    const int32_t n_strips = N / 16;
    // INT8 XMX produces bit-identical int32 dot products to dp4a and shares q4s_fitq_epi128_sg,
    // so dense windows above caps->fitq_tc_min_t and grouped MoE use XMX with exact off == mtp == on parity.
    const int32_t tc_min_t   = (caps != nullptr && caps->fitq_tc_min_t > 0) ? caps->fitq_tc_min_t : 8;
    const bool    use_xmx    = (a.tiles != nullptr || a.T > tc_min_t) && q4s_fitq_xmx_ready(q, caps);
    const bool    xmx_direct = use_xmx && (rot_out <= 1 || (rot_out == 128 && (N & 127) == 0));
    const bool    big_k      = K > q4k_fitq_a8_max_fused_k;

    if (a.tiles == nullptr) {
        const uint64_t per_row_act =
            q4s_fitq_align4((uint64_t) (K / 4)) + (big_k ? q4s_fitq_align4((uint64_t) K) : 0ull) + 8ull;

        // Fast dense XMX with one-time w_i8 pre-dequantization + direct-global 2D-block-load BN=128/64 GEMM.
        // Eliminates 2x..32x redundant weight decodes and all K-loop SLM barriers when T > 64 and w_i8 fits scratch.
        if (use_xmx && xmx_direct && (K & 63) == 0 && a.T > 64 && q4s_fitq_xmx_dense_ready(q, caps)) {
            const uint64_t n_pad_u = (static_cast<uint64_t>(N) + 127ull) & ~127ull;
            if (n_pad_u == 0ull || n_pad_u > static_cast<uint64_t>(INT32_MAX)) {
                throw q4::error("q4s_fitq_mm_fast: padded output dimension exceeds INT32_MAX");
            }
            const int32_t  n_pad       = static_cast<int32_t>(n_pad_u);
            const int32_t  n_m         = q4s_fitq_checked_grid(N, q4k_fitq_xmx_bm, "q4s_fitq_mm_fast");
            const uint64_t w_i8_floats = q4s_fitq_align16((uint64_t) n_pad * (uint64_t) (K / 4));
            const uint64_t min_act     = (uint64_t) std::min<int32_t>(a.T, 128) * per_row_act +
                                         16ull * q4s_fitq_align4((uint64_t) (K / 4)) + 128ull;
            if (scratch != nullptr && scratch_floats >= w_i8_floats + min_act) {
                q4s_fitq_bump bp_w{scratch, scratch_floats, 0};
                int32_t *     w_i8 = bp_w.take64<int32_t>((uint64_t) n_pad * (uint64_t) (K / 4));
                if (w_i8 != nullptr) {
                    const uint64_t rem_f = scratch_floats > (bp_w.pos + 128ull + 16ull * q4s_fitq_align4((uint64_t) (K / 4)))
                                               ? (scratch_floats - bp_w.pos - 128ull - 16ull * q4s_fitq_align4((uint64_t) (K / 4)))
                                               : 0ull;
                    int32_t max_t = (int32_t) std::min<uint64_t>((uint64_t) a.T, rem_f / per_row_act);
                    if (max_t < 1) {
                        max_t = 1;
                    }
                    if (static_cast<uint64_t>(max_t) + 15ull > static_cast<uint64_t>(INT32_MAX)) {
                        throw q4::error("q4s_fitq_mm_fast: padded token chunk exceeds INT32_MAX");
                    }
                    const int32_t bn_max = q4s_fitq_xmx_dense_pick_bn(N, max_t, caps);
                    const int32_t n_n_max = q4s_fitq_checked_grid(max_t, bn_max, "q4s_fitq_mm_fast");
                    (void) q4s_fitq_checked_grid_prod(n_m, n_n_max, "q4s_fitq_mm_fast");

                    q4a_fitq_deq_w dw{};
                    dw.w     = a.w;
                    dw.w_i8  = w_i8;
                    dw.n_pad = n_pad;
                    q4s_fitq_xmx_deq_w_launch(q, dw, (size_t) (n_pad / 16), (size_t) (((K >> 4) + 15) / 16));

                    const int32_t gm  = q4k_fitq_plan_swizzle(K, caps);

                    for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
                        const int32_t tn     = std::min(max_t, a.T - t0);
                        const int32_t tn_pad = static_cast<int32_t>((static_cast<uint64_t>(tn) + 15ull) & ~15ull);
                        q4s_fitq_bump bp{scratch, scratch_floats, bp_w.pos};
                        int32_t *     xq       = bp.take64<int32_t>((uint64_t) tn_pad * (uint64_t) (K / 4));
                        float *       x_scale  = bp.take<float>((uint64_t) tn);
                        int32_t *     x_sum    = bp.take<int32_t>((uint64_t) tn);
                        float *       xrot_tmp = big_k ? bp.take<float>((uint64_t) tn * (uint64_t) K) : nullptr;

                        q4a_fitq_rot_a8 ra{};
                        ra.x       = a.x;
                        ra.xq      = xq;
                        ra.x_scale = x_scale;
                        ra.x_sum   = x_sum;
                        ra.fitq    = a.w.fitq;
                        ra.cols    = a.cols;
                        ra.K       = K;
                        ra.ldx     = a.ldx;
                        ra.T          = tn;
                        ra.t0         = t0;
                        ra.mode       = 0;
                        ra.total_cols = a.T;
                        q4s_fitq_launch_rot_a8(q, ra, rot_in, tn, (size_t) tn, xrot_tmp, caps);

                        if (tn_pad > tn) {
                            q.memset(xq + (int64_t) tn * (K / 4), 0, (size_t) (tn_pad - tn) * (size_t) K);
                        }

                        const int32_t bn   = q4s_fitq_xmx_dense_pick_bn(N, tn, caps);
                        const int32_t n_n  = q4s_fitq_checked_grid(tn, bn, "q4s_fitq_mm_fast");
                        const int32_t grid = q4s_fitq_checked_grid_prod(n_m, n_n, "q4s_fitq_mm_fast");
                        q4a_fitq_xmx  xa{};
                        xa.mm         = a;
                        xa.xq         = xq;
                        xa.x_scale    = x_scale;
                        xa.x_sum      = x_sum;
                        xa.w_i8       = w_i8;
                        xa.t_off      = t0;
                        xa.t_count    = tn;
                        xa.gm         = gm;
                        xa.grouped    = 0;
                        xa.direct_out = 1;
                        q4s_fitq_xmx_dense_launch(q, xa, bn, (size_t) grid);
                    }
                    return;
                }
            }
        }

        const bool     can_slab128     = !use_xmx && (rot_out == 128) && ((N & 127) == 0);
        const bool     use_slab128_ks1 = can_slab128 && q4s_fitq_use_slab128(N, 1, rot_out, caps);
        const uint64_t part_cap_32 =
            scratch_floats > (32ull * per_row_act + 64ull) ? (scratch_floats - 32ull * per_row_act - 64ull) : 0ull;
        const int32_t  ks_dec =
            (!use_xmx && !use_slab128_ks1 && a.T <= 32) ? q4k_fitq_plan_ks(N, 1, K, caps, part_cap_32, 32) : 1;
        const int32_t  max_sk_slices = std::min<int32_t>(8, std::max<int32_t>(1, K >> 5));
        const int32_t  ks_slab128    = std::min<int32_t>(ks_dec, max_sk_slices);
        const bool     use_slab128_sk =
            can_slab128 && !use_slab128_ks1 && (a.T <= 8) &&
            (ks_slab128 <= 1 ||
             (sk_view.acc_i32 != nullptr && sk_view.done_cnt != nullptr &&
              (N / 128) <= sk_view.cap_slabs && 8 <= sk_view.max_tc));
        const bool     use_plain_mv = !use_xmx && (rot_out <= 1) && (ks_dec == 1);
        const bool     need_part    = use_xmx ? !xmx_direct : !(use_slab128_ks1 || use_slab128_sk || use_plain_mv);
        const uint64_t per_row = per_row_act + (need_part ? q4s_fitq_align4((uint64_t) N) : 0ull);
        if (scratch == nullptr || scratch_floats < per_row + 64ull) {
            throw q4::error("q4s_fitq_mm_fast: insufficient FITQ device scratch");
        }
        int32_t max_t = (int32_t) std::min<uint64_t>((uint64_t) a.T, (scratch_floats - 64ull) / per_row);
        if (a.T <= 32 && max_t > 32) {
            max_t = 32;
        }
        if (max_t < 1) {
            max_t = 1;
        }

        const int32_t xmx_n_m = use_xmx ? q4s_fitq_checked_grid(N, q4k_fitq_xmx_bm, "q4s_fitq_mm_fast") : 0;
        constexpr int plain_rows_per_wg = q4s_fitq_plain8_mv_nt / Q4_SYCL_SG;
        const size_t  plain_gx          = use_plain_mv
                                              ? static_cast<size_t>(
                                                    q4s_fitq_checked_grid(N, plain_rows_per_wg, "q4s_fitq_mm_fast"))
                                              : 0u;
        for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
            const int32_t tn = std::min(max_t, a.T - t0);
            int32_t xmx_bn   = 0;
            int32_t xmx_grid = 0;
            const int32_t tc       = (tn <= 1) ? 1 : (tn <= 2 ? 2 : (tn <= 4 ? 4 : 8));
            int32_t       tn_tiles = 0;
            if (use_xmx) {
                xmx_bn             = q4s_fitq_xmx_pick_bn(N, tn, false, caps);
                const int32_t n_n  = q4s_fitq_checked_grid(tn, xmx_bn, "q4s_fitq_mm_fast");
                xmx_grid           = q4s_fitq_checked_grid_prod(xmx_n_m, n_n, "q4s_fitq_mm_fast");
            } else {
                tn_tiles = q4s_fitq_checked_grid(tn, tc, "q4s_fitq_mm_fast");
            }
            q4s_fitq_bump bp{scratch, scratch_floats, 0};
            int32_t *     xq       = bp.take<int32_t>((uint64_t) tn * (uint64_t) (K / 4));
            float *       x_scale  = bp.take<float>((uint64_t) tn);
            int32_t *     x_sum    = bp.take<int32_t>((uint64_t) tn);
            float *       xrot_tmp = big_k ? bp.take<float>((uint64_t) tn * (uint64_t) K) : nullptr;

            q4a_fitq_rot_a8 ra{};
            ra.x       = a.x;
            ra.xq      = xq;
            ra.x_scale = x_scale;
            ra.x_sum   = x_sum;
            ra.fitq    = a.w.fitq;
            ra.cols    = a.cols;
            ra.K       = K;
            ra.ldx     = a.ldx;
            ra.T          = tn;
            ra.t0         = t0;
            ra.mode       = 0;
            ra.total_cols = a.T;
            q4s_fitq_launch_rot_a8(q, ra, rot_in, tn, (size_t) tn, xrot_tmp, caps);

            if (use_xmx) {
                float *       part_f32 = xmx_direct ? nullptr : bp.take<float>((uint64_t) tn * (uint64_t) N);
                const int32_t gm       = q4k_fitq_plan_swizzle(K, caps);
                q4a_fitq_xmx  xa{};
                xa.mm         = a;
                xa.xq         = xq;
                xa.x_scale    = x_scale;
                xa.x_sum      = x_sum;
                xa.part_f32   = part_f32;
                xa.t_off      = t0;
                xa.t_count    = tn;
                xa.gm         = gm;
                xa.grouped    = 0;
                xa.direct_out = xmx_direct ? 1 : 0;
                q4s_fitq_xmx_launch(q, xa, xmx_bn, (size_t) xmx_grid, 1u);
                if (!xmx_direct) {
                    q4a_fitq_fin fa{};
                    fa.mm         = a;
                    fa.part_f32   = part_f32;
                    fa.t_off      = t0;
                    fa.t_count    = tn;
                    fa.ks         = 1;
                    fa.total_rows = tn;
                    fa.blk_rows   = blk_rows;
                    fa.mode       = 0;
                    q4s_fitq_launch_fin(q, fa, (size_t) n_blocks, (size_t) tn, blk_rows);
                }
                continue;
            }

            if (use_plain_mv) {
                q4a_fitq_dec dec{};
                dec.mm      = a;
                dec.xq      = xq;
                dec.x_scale = x_scale;
                dec.x_sum   = x_sum;
                dec.t_off   = t0;
                dec.t_count = tn;
                dec.mode    = 0;
                q4s_fitq_launch_plain8_mv_tc(q, dec, tc, plain_gx, static_cast<size_t>(tn_tiles));
                continue;
            }
            if (use_slab128_ks1) {
                q4a_fitq_dec dec{};
                dec.mm      = a;
                dec.xq      = xq;
                dec.x_scale = x_scale;
                dec.x_sum   = x_sum;
                dec.t_off   = t0;
                dec.t_count = tn;
                dec.mode    = 0;
                dec.ks      = 1;
                q4s_fitq_launch_dec_slab128_tc(q, dec, tc, (size_t) (N / 128), static_cast<size_t>(tn_tiles), 1u);
                continue;
            }
            if (use_slab128_sk) {
                const int32_t n_slabs = N / 128;
                const int32_t ks_run  = (a.T <= 32) ? ks_slab128 : 1;
                if (ks_run <= 1 ||
                    (static_cast<int64_t>(n_slabs) * static_cast<int64_t>(tn_tiles) <=
                         static_cast<int64_t>(sk_view.cap_slabs) &&
                     tc <= sk_view.max_tc)) {
                    q4a_fitq_dec dec{};
                    dec.mm      = a;
                    dec.xq      = xq;
                    dec.x_scale = x_scale;
                    dec.x_sum   = x_sum;
                    dec.t_off   = t0;
                    dec.t_count = tn;
                    dec.mode    = 0;
                    dec.sk_acc  = ks_run > 1 ? sk_view.acc_i32 : nullptr;
                    dec.sk_cnt  = ks_run > 1 ? sk_view.done_cnt : nullptr;
                    dec.ks      = ks_run;
                    q4s_fitq_launch_dec_slab128_tc(q, dec, tc, (size_t) n_slabs, static_cast<size_t>(tn_tiles),
                                                   (size_t) ks_run);
                    continue;
                }
            }

            const int32_t ks         = (a.T <= 32) ? ks_dec : 1;
            const bool    use_blk128 = q4k_fitq_use_blk128(N, 1, ks, rot_out, caps);
            const bool    direct_out = (ks == 1 && rot_out <= 1) || use_blk128;
            int32_t *     part_i32   = direct_out ? nullptr : bp.take<int32_t>((uint64_t) ks * (uint64_t) tn * (uint64_t) N);
            q4a_fitq_dp4a da{};
            da.mm         = a;
            da.xq         = xq;
            da.x_scale    = x_scale;
            da.x_sum      = x_sum;
            da.part_i32   = part_i32;
            da.t_off      = t0;
            da.t_count    = tn;
            da.ks         = ks;
            da.total_rows = tn;
            da.mode       = 0;
            da.direct_out = direct_out ? 1 : 0;
            if (use_blk128) {
                q4s_fitq_launch_dp4a_blk128_tc(q, da, tc, (size_t) n_blocks, static_cast<size_t>(tn_tiles));
            } else {
                q4s_fitq_launch_dp4a_tc(q, da, tc, (size_t) n_strips, (size_t) ks, static_cast<size_t>(tn_tiles));
            }
            if (!direct_out) {
                q4a_fitq_fin fa{};
                fa.mm         = a;
                fa.part_i32   = part_i32;
                fa.x_scale    = x_scale;
                fa.x_sum      = x_sum;
                fa.t_off      = t0;
                fa.t_count    = tn;
                fa.ks         = ks;
                fa.total_rows = tn;
                fa.blk_rows   = blk_rows;
                fa.mode       = 0;
                q4s_fitq_launch_fin(q, fa, (size_t) n_blocks, (size_t) tn, blk_rows);
            }
        }
        return;
    }

    if (a.n_tiles <= 0) {
        return;
    }
    const bool direct_out = xmx_direct;
    // Compact 128-token grouped MoE XMX path (e.g., FITQ down projection K=512, rot_in=512):
    // Rotates only the live a.T slots compactly at (c0 + j) and merges consecutive same-expert tiles up to 128 slots,
    // cutting redundant expert weight reads over PCIe/VRAM by ~25-35% with zero extra host syncs (bit-identical).
    if (use_xmx && direct_out && !big_k && K == 512 && rot_in == 512 && a.T > 0 && q4s_fitq_xmx_ready_128(q, caps)) {
        const uint64_t compact_need =
            q4s_fitq_align16((uint64_t) a.T * (uint64_t) (K / 4)) + 2ull * q4s_fitq_align4((uint64_t) a.T) +
            q4s_fitq_align4((uint64_t) a.n_tiles * 3ull) + 64ull;
        if (scratch != nullptr && scratch_floats >= compact_need) {
            q4s_fitq_bump bp{scratch, scratch_floats, 0};
            int32_t *     xq           = bp.take64<int32_t>((uint64_t) a.T * (uint64_t) (K / 4));
            float *       x_scale      = bp.take<float>((uint64_t) a.T);
            int32_t *     x_sum        = bp.take<int32_t>((uint64_t) a.T);
            int32_t *     merged_tiles = bp.take<int32_t>((uint64_t) a.n_tiles * 3ull);
            if (xq != nullptr && x_scale != nullptr && x_sum != nullptr && merged_tiles != nullptr) {
                const int32_t n_m = q4s_fitq_checked_grid(N, q4k_fitq_xmx_bm, "q4s_fitq_mm_fast");
                q4a_fitq_rot_a8 ra{};
                ra.x           = a.x;
                ra.xq          = xq;
                ra.x_scale     = x_scale;
                ra.x_sum       = x_sum;
                ra.fitq        = a.w.fitq;
                ra.cols        = a.cols;
                ra.tiles       = a.tiles;
                ra.K           = K;
                ra.ldx         = a.ldx;
                ra.T           = a.n_tiles;
                ra.t0          = 0;
                ra.mode        = 2;
                ra.swiglu_bf16 = swiglu_bf16 ? 1 : 0;
                ra.max_experts = a.max_experts;
                ra.total_cols  = a.T;
                ra.max_nc      = 64;
                q4s_fitq_launch_rot_a8_sg512_compact(q, ra, (size_t) a.n_tiles);
                q4s_fitq_launch_merge_tiles(q, a.tiles, merged_tiles, a.n_tiles, 64, 128, a.max_experts, a.T);

                q4a_fitq_xmx  xa{};
                xa.mm          = a;
                xa.mm.tiles    = merged_tiles;
                xa.xq          = xq;
                xa.x_scale     = x_scale;
                xa.x_sum       = x_sum;
                xa.t_off       = 0;
                xa.t_count     = a.n_tiles;
                xa.grouped     = 1;
                xa.direct_out  = 1;
                xa.compact_rid = 1;
                q4s_fitq_xmx_launch(q, xa, 128, (size_t) n_m, (size_t) a.n_tiles);
                return;
            }
        }
    }
    const uint64_t per_tile_act =
        64ull * (q4s_fitq_align4((uint64_t) (K / 4)) + (big_k ? q4s_fitq_align4((uint64_t) K) : 0ull) + 8ull);
    const uint64_t per_tile   = per_tile_act + (direct_out ? 0ull : 64ull * q4s_fitq_align4((uint64_t) N));
    if (scratch == nullptr || scratch_floats < per_tile + 64ull) {
        throw q4::error("q4s_fitq_mm_fast: insufficient FITQ device scratch for grouped prefill");
    }
    // F6.1.6: Cap max_bt so tot_rows = bt * 64 never overflows signed int32.
    constexpr uint64_t k_max_bt_i32 = static_cast<uint64_t>(INT32_MAX / 64);
    int32_t max_bt = static_cast<int32_t>(std::min<uint64_t>(
        k_max_bt_i32, std::min<uint64_t>(static_cast<uint64_t>(a.n_tiles), (scratch_floats - 64ull) / per_tile)));
    if (max_bt < 1) {
        max_bt = 1;
    }
    const int32_t grp_xmx_n_m = use_xmx ? q4s_fitq_checked_grid(N, q4k_fitq_xmx_bm, "q4s_fitq_mm_fast") : 0;
    for (int32_t t0 = 0; t0 < a.n_tiles; t0 += max_bt) {
        const int32_t bt       = std::min(max_bt, a.n_tiles - t0);
        const int32_t tot_rows = bt * 64;
        q4s_fitq_bump bp{scratch, scratch_floats, 0};
        int32_t *     xq       = bp.take<int32_t>((uint64_t) tot_rows * (uint64_t) (K / 4));
        float *       x_scale  = bp.take<float>((uint64_t) tot_rows);
        int32_t *     x_sum    = bp.take<int32_t>((uint64_t) tot_rows);
        float *       xrot_tmp = big_k ? bp.take<float>((uint64_t) tot_rows * (uint64_t) K) : nullptr;

        q4a_fitq_rot_a8 ra{};
        ra.x       = a.x;
        ra.xq      = xq;
        ra.x_scale = x_scale;
        ra.x_sum   = x_sum;
        ra.fitq    = a.w.fitq;
        ra.cols    = a.cols;
        ra.tiles   = a.tiles;
        ra.K       = K;
        ra.ldx     = a.ldx;
        ra.T           = bt;
        ra.t0          = t0;
        ra.mode        = 2;
        ra.swiglu_bf16 = swiglu_bf16 ? 1 : 0;
        ra.max_experts = a.max_experts;
        ra.total_cols  = a.T;
        ra.max_nc      = 64;
        q4s_fitq_launch_rot_a8(q, ra, rot_in, tot_rows, (size_t) bt, xrot_tmp, caps);

        if (use_xmx) {
            float *       part_f32 = direct_out ? nullptr : bp.take<float>((uint64_t) tot_rows * (uint64_t) N);
            const int32_t n_m      = grp_xmx_n_m;
            q4a_fitq_xmx  xa{};
            xa.mm         = a;
            xa.xq         = xq;
            xa.x_scale    = x_scale;
            xa.x_sum      = x_sum;
            xa.part_f32   = part_f32;
            xa.t_off      = t0;
            xa.t_count    = bt;
            xa.grouped    = 1;
            xa.direct_out = direct_out ? 1 : 0;
            q4s_fitq_xmx_launch(q, xa, 64, (size_t) n_m, (size_t) bt);
            if (!direct_out) {
                q4a_fitq_fin fa{};
                fa.mm         = a;
                fa.part_f32   = part_f32;
                fa.t_off      = t0;
                fa.t_count    = bt;
                fa.ks         = 1;
                fa.total_rows = tot_rows;
                fa.blk_rows   = blk_rows;
                fa.mode       = 2;
                q4s_fitq_launch_fin(q, fa, (size_t) n_blocks, (size_t) bt, blk_rows);
            }
            continue;
        }

        int32_t * part_i32 = bp.take<int32_t>((uint64_t) tot_rows * (uint64_t) N);
        q4a_fitq_dp4a da{};
        da.mm         = a;
        da.xq         = xq;
        da.x_scale    = x_scale;
        da.x_sum      = x_sum;
        da.part_i32   = part_i32;
        da.t_off      = t0;
        da.t_count    = bt;
        da.ks         = 1;
        da.total_rows = tot_rows;
        da.mode       = 2;
        q4s_fitq_launch_dp4a_tc(q, da, 8, (size_t) n_strips, 1u, (size_t) bt);

        q4a_fitq_fin fa{};
        fa.mm         = a;
        fa.part_i32   = part_i32;
        fa.x_scale    = x_scale;
        fa.x_sum      = x_sum;
        fa.t_off      = t0;
        fa.t_count    = bt;
        fa.ks         = 1;
        fa.total_rows = tot_rows;
        fa.blk_rows   = blk_rows;
        fa.mode       = 2;
        q4s_fitq_launch_fin(q, fa, (size_t) n_blocks, (size_t) bt, blk_rows);
    }
}

void q4s_fitq_moe_up_fast(sycl::queue & q, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                          const q4_gpu_caps * caps) {
    q4s_fitq_check_moe_up_args(a, "q4s_fitq_moe_up_fast");
    q4s_fitq_skip_splitk(scratch, scratch_floats, caps);
    const bool     mr      = q4a_moe_merged(a);
    const q4_wdesc w0      = mr ? a.gate_up : a.gate;
    const int32_t  K       = a.n_embd;
    const int32_t  nff     = a.n_ff;
    const int32_t  two_nff = static_cast<int32_t>(2ll * static_cast<int64_t>(nff));
    const size_t   sgx_up  = static_cast<size_t>(q4s_fitq_checked_grid(nff, q4k_fitq_nt, "q4s_fitq_moe_up_fast"));
    const int32_t  k_il    = a.k_il;
    const bool     shared0 = (w0.fitq_shared_in != 0);
    const bool     shared1 = (!mr && a.up.fitq_shared_in != 0);
    const bool     big_k   = K > q4k_fitq_a8_max_fused_k;
    const int32_t  x_mult  = mr ? (shared0 ? 1 : k_il) : ((!shared0 || !shared1) ? k_il : 1);
    const int32_t  proj_n  = w0.n_out;
    const int32_t  rot_out0  = w0.fitq_rot_out > 1 ? w0.fitq_rot_out : 1;
    // Device-grouped slab128 deduplicates experts across multi-token verify windows (T >= 2);
    // single-token decode (T == 1) keeps 128-thread dp4a_blk128 for higher WG/CU latency hiding.
    const bool     slab128_0 = (a.T >= 2) && q4s_fitq_use_slab128(proj_n, k_il, rot_out0, caps);
    const bool     slab128_1 = mr ? slab128_0
                                  : ((a.T >= 2) && q4s_fitq_use_slab128(a.up.n_out, k_il,
                                                                        a.up.fitq_rot_out > 1 ? a.up.fitq_rot_out : 1, caps));
    const bool     all_slab  = slab128_0 && slab128_1;
    const uint64_t act_per_t = (uint64_t) x_mult * (q4s_fitq_align4((uint64_t) (K / 4)) +
                                                    (big_k ? q4s_fitq_align4((uint64_t) K) : 0ull) + 8ull);
    const uint64_t gu_per_t  = (uint64_t) k_il * q4s_fitq_align4(2ull * static_cast<uint64_t>(nff));
    const uint64_t grp_floats = q4s_fitq_align4((uint64_t) q4s_fitq_moe_grp_max * (sizeof(q4s_fitq_moe_grp) / 4u)) + 16ull;
    const uint64_t fixed_8   = 8ull * (act_per_t + gu_per_t) + grp_floats + 64ull;
    const uint64_t part_cap8 = scratch_floats > fixed_8 ? (scratch_floats - fixed_8) : 0ull;
    const int32_t  ks        = all_slab ? 1 : q4k_fitq_plan_ks(proj_n, k_il, K, caps, part_cap8, 8 * k_il);
    const uint64_t need_1    = act_per_t + gu_per_t + (all_slab ? 0ull : (uint64_t) ks * (uint64_t) k_il * (uint64_t) proj_n);
    if (scratch == nullptr || scratch_floats < need_1 + grp_floats + 64ull) {
        throw q4::error("q4s_fitq_moe_up_fast: insufficient FITQ device scratch");
    }
    int32_t max_t = (int32_t) std::min<uint64_t>(64ull, std::min<uint64_t>((uint64_t) a.T,
                                                                            (scratch_floats - grp_floats - 64ull) / need_1));
    if (max_t < 1) {
        max_t = 1;
    }

    auto run_proj = [&](const q4_wdesc & w, bool is_shared, float * y_dst, int32_t t0, int32_t tn,
                        int32_t * xq, float * x_scale, int32_t * x_sum, float * xrot_tmp, int32_t * part_i32,
                        q4s_fitq_moe_grp * grp_buf, int32_t * grp_cnt) {
        const int32_t rot_in   = w.fitq_rot_in > 1 ? w.fitq_rot_in : 1;
        const int32_t rot_out  = w.fitq_rot_out > 1 ? w.fitq_rot_out : 1;
        const int32_t blk_rows = rot_out > 16 ? rot_out : 16;
        const int32_t n_blocks = w.n_out / blk_rows;
        const int32_t n_strips = w.n_out / 16;
        const int32_t x_rows   = is_shared ? tn : (tn * k_il);
        const int32_t slots    = tn * k_il;

        q4a_fitq_rot_a8 ra{};
        ra.x       = a.cur;
        ra.xq      = xq;
        ra.x_scale = x_scale;
        ra.x_sum   = x_sum;
        ra.fitq    = w.fitq;
        ra.sel     = a.sel;
        ra.K       = K;
        ra.ldx     = a.ldx;
        ra.T       = tn;
        ra.t0      = t0;
        ra.k0      = 0;
        ra.k_il    = k_il;
        ra.lsel       = a.lsel;
        ra.mode       = is_shared ? 0 : 1;
        ra.total_cols = a.T;
        q4s_fitq_launch_rot_a8(q, ra, rot_in, x_rows, (size_t) x_rows, xrot_tmp, caps);

        const bool use_slab128 = (tn >= 2) && (ks == 1) && q4s_fitq_use_slab128(w.n_out, slots, rot_out, caps);
        if (use_slab128) {
            const bool    do_grp = (tn >= 2 && slots <= q4s_fitq_moe_grp_max && grp_buf != nullptr && grp_cnt != nullptr);
            const int32_t tc_grp = do_grp ? (tn <= 2 ? 2 : (tn <= 4 ? 4 : 8)) : 1;
            if (do_grp) {
                q4a_fitq_moe_grp ga{};
                ga.sel        = a.sel;
                ga.experts    = w.experts;
                ga.groups     = grp_buf;
                ga.groups_cnt = grp_cnt;
                ga.t_off      = t0;
                ga.tn         = tn;
                ga.k_il       = k_il;
                ga.lsel       = a.lsel;
                ga.max_grp    = tc_grp;
                q4s_fitq_launch_moe_grp(q, ga);
            }
            q4a_fitq_dec dec{};
            dec.w          = w;
            dec.xq         = xq;
            dec.x_scale    = x_scale;
            dec.x_sum      = x_sum;
            dec.sel        = a.sel;
            dec.groups     = do_grp ? grp_buf : nullptr;
            dec.groups_cnt = do_grp ? grp_cnt : nullptr;
            dec.y_moe      = y_dst;
            dec.ldy_moe    = two_nff;
            dec.t_off      = t0;
            dec.t_count    = tn;
            dec.k_il       = k_il;
            dec.lsel       = a.lsel;
            dec.mode       = 1;
            dec.shared_x   = is_shared ? 1 : 0;
            q4s_fitq_launch_dec_slab128_tc(q, dec, tc_grp, (size_t) n_blocks, (size_t) slots);
            return;
        }

        const bool use_blk128 = q4k_fitq_use_blk128(w.n_out, slots, ks, rot_out, caps);

        q4a_fitq_dp4a da{};
        da.w          = w;
        da.xq         = xq;
        da.x_scale    = x_scale;
        da.x_sum      = x_sum;
        da.part_i32   = use_blk128 ? nullptr : part_i32;
        da.sel        = a.sel;
        da.t_off      = t0;
        da.t_count    = tn;
        da.k_il       = k_il;
        da.lsel       = a.lsel;
        da.ks         = ks;
        da.total_rows = slots;
        da.mode       = 1;
        da.shared_x   = is_shared ? 1 : 0;
        da.y_moe      = y_dst;
        da.ldy_moe    = two_nff;
        if (use_blk128) {
            q4s_fitq_launch_dp4a_blk128_tc(q, da, 1, (size_t) n_blocks, (size_t) slots);
            return;
        }
        q4s_fitq_launch_dp4a_tc(q, da, 1, (size_t) n_strips, (size_t) ks, (size_t) slots);

        q4a_fitq_fin fa{};
        fa.w          = w;
        fa.y          = y_dst;
        fa.part_i32   = part_i32;
        fa.x_scale    = x_scale;
        fa.x_sum      = x_sum;
        fa.sel        = a.sel;
        fa.t_off      = t0;
        fa.t_count    = tn;
        fa.k_il       = k_il;
        fa.lsel       = a.lsel;
        fa.ldy        = two_nff;
        fa.ks         = ks;
        fa.total_rows = slots;
        fa.blk_rows   = blk_rows;
        fa.mode       = 1;
        fa.shared_x   = is_shared ? 1 : 0;
        q4s_fitq_launch_fin(q, fa, (size_t) n_blocks, (size_t) slots, blk_rows);
    };

    for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
        const int32_t tn    = std::min(max_t, a.T - t0);
        const int32_t slots = tn * k_il;
        q4s_fitq_bump bp{scratch, scratch_floats, 0};
        int32_t *          xq       = bp.take<int32_t>((uint64_t) (tn * x_mult) * (uint64_t) (K / 4));
        float *            x_scale  = bp.take<float>((uint64_t) (tn * x_mult));
        int32_t *          x_sum    = bp.take<int32_t>((uint64_t) (tn * x_mult));
        float *            xrot_tmp = big_k ? bp.take<float>((uint64_t) (tn * x_mult) * (uint64_t) K) : nullptr;
        float *            gu_tmp   = bp.take<float>((uint64_t) slots * (2ull * static_cast<uint64_t>(nff)));
        q4s_fitq_moe_grp * grp_buf  = bp.take<q4s_fitq_moe_grp>((uint64_t) q4s_fitq_moe_grp_max);
        int32_t *          grp_cnt  = bp.take<int32_t>(4ull);
        int32_t *          part_i32 = all_slab ? nullptr : bp.take<int32_t>((uint64_t) ks * (uint64_t) slots * (uint64_t) proj_n);

        if (mr) {
            run_proj(a.gate_up, shared0, gu_tmp, t0, tn, xq, x_scale, x_sum, xrot_tmp, part_i32, grp_buf, grp_cnt);
        } else {
            run_proj(a.gate, shared0, gu_tmp, t0, tn, xq, x_scale, x_sum, xrot_tmp, part_i32, grp_buf, grp_cnt);
            run_proj(a.up, shared1, gu_tmp + nff, t0, tn, xq, x_scale, x_sum, xrot_tmp, part_i32, grp_buf, grp_cnt);
        }

        q4a_fitq_moe_post pa{};
        pa.src     = gu_tmp;
        pa.dst     = a.act;
        pa.experts = w0.experts;
        pa.sel     = a.sel;
        pa.t0      = t0;
        pa.t_chunk = tn;
        pa.k0      = a.k0;
        pa.k_il    = k_il;
        pa.lsel    = a.lsel;
        pa.ldsrc   = two_nff;
        pa.lddst   = a.lda;
        pa.n       = nff;
        q4s_fitq_launch_swiglu(q, pa, sgx_up, (size_t) slots);
    }
}

bool q4s_fitq_moe_down_fast_impl(sycl::queue & q, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                                 const q4_gpu_caps * caps, int phase) {
    q4s_fitq_skip_splitk(scratch, scratch_floats, caps);
    const int32_t  K        = a.n_ff;
    const int32_t  E        = a.n_embd;
    const size_t   cgx_dn   = static_cast<size_t>(q4s_fitq_checked_grid(E, q4k_fitq_nt, "q4s_fitq_moe_down_fast"));
    const int32_t  k_il     = a.k_il;
    const int32_t  rot_in   = a.down.fitq_rot_in > 1 ? a.down.fitq_rot_in : 1;
    const int32_t  rot_out  = a.down.fitq_rot_out > 1 ? a.down.fitq_rot_out : 1;
    const int32_t  blk_rows = rot_out > 16 ? rot_out : 16;
    const int32_t  n_blocks = E / blk_rows;
    const int32_t  n_strips = E / 16;
    q4s_fitq_skip_splitk(scratch, scratch_floats, caps);
    const bool     big_k    = K > q4k_fitq_a8_max_fused_k;
    const bool     use_slab  = (a.T >= 2) && q4s_fitq_use_slab128(E, k_il, rot_out, caps);
    const uint64_t act_per_t = (uint64_t) k_il * (q4s_fitq_align4((uint64_t) (K / 4)) +
                                                  (big_k ? q4s_fitq_align4((uint64_t) K) : 0ull) + 8ull);
    const uint64_t dn_per_t  = (uint64_t) k_il * q4s_fitq_align4((uint64_t) E);
    const uint64_t grp_floats = q4s_fitq_align4((uint64_t) q4s_fitq_moe_grp_max * (sizeof(q4s_fitq_moe_grp) / 4u)) + 16ull;
    const uint64_t fixed_8   = 8ull * (act_per_t + dn_per_t) + grp_floats + 64ull;
    const uint64_t part_cap8 = scratch_floats > fixed_8 ? (scratch_floats - fixed_8) : 0ull;
    const int32_t  ks        = use_slab ? 1 : q4k_fitq_plan_ks(E, k_il, K, caps, part_cap8, 8 * k_il);
    const uint64_t need_1    = act_per_t + dn_per_t + (use_slab ? 0ull : (uint64_t) ks * (uint64_t) k_il * (uint64_t) E);
    if (scratch == nullptr || scratch_floats < need_1 + grp_floats + 64ull) {
        if (phase != 0) {
            return false;
        }
        throw q4::error("q4s_fitq_moe_down_fast: insufficient FITQ device scratch");
    }
    int32_t max_t = (int32_t) std::min<uint64_t>(64ull, std::min<uint64_t>((uint64_t) a.T,
                                                                            (scratch_floats - grp_floats - 64ull) / need_1));
    if (max_t < 1) {
        max_t = 1;
    }
    if (phase != 0 && (a.T > 8 || max_t < a.T)) {
        return false;
    }

    for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
        const int32_t tn    = std::min(max_t, a.T - t0);
        const int32_t slots = tn * k_il;
        q4s_fitq_bump bp{scratch, scratch_floats, 0};
        int32_t *          xq       = bp.take<int32_t>((uint64_t) slots * (uint64_t) (K / 4));
        float *            x_scale  = bp.take<float>((uint64_t) slots);
        int32_t *          x_sum    = bp.take<int32_t>((uint64_t) slots);
        float *            xrot_tmp = big_k ? bp.take<float>((uint64_t) slots * (uint64_t) K) : nullptr;
        float *            down_tmp = bp.take<float>((uint64_t) slots * (uint64_t) E);
        q4s_fitq_moe_grp * grp_buf  = bp.take<q4s_fitq_moe_grp>((uint64_t) q4s_fitq_moe_grp_max);
        int32_t *          grp_cnt  = bp.take<int32_t>(4ull);
        int32_t *          part_i32 = use_slab ? nullptr : bp.take<int32_t>((uint64_t) ks * (uint64_t) slots * (uint64_t) E);

        if (phase != 2) {
            q4a_fitq_rot_a8 ra{};
            ra.x       = a.act;
            ra.xq      = xq;
            ra.x_scale = x_scale;
            ra.x_sum   = x_sum;
            ra.fitq    = a.down.fitq;
            ra.sel     = a.sel;
            ra.K       = K;
            ra.ldx     = a.lda;
            ra.T       = tn;
            ra.t0      = t0;
            ra.k0      = a.k0;
            ra.k_il    = k_il;
            ra.lsel    = a.lsel;
            ra.mode    = 1;
            q4s_fitq_launch_rot_a8(q, ra, rot_in, slots, (size_t) slots, xrot_tmp, caps);

            const bool use_slab_run = (tn >= 2) && (ks == 1) && q4s_fitq_use_slab128(E, slots, rot_out, caps);
            if (use_slab_run) {
                const bool    do_grp = (tn >= 2 && slots <= q4s_fitq_moe_grp_max && grp_buf != nullptr && grp_cnt != nullptr);
                const int32_t tc_grp = do_grp ? (tn <= 2 ? 2 : (tn <= 4 ? 4 : 8)) : 1;
                if (do_grp) {
                    q4a_fitq_moe_grp ga{};
                    ga.sel        = a.sel;
                    ga.experts    = a.down.experts;
                    ga.groups     = grp_buf;
                    ga.groups_cnt = grp_cnt;
                    ga.t_off      = t0;
                    ga.tn         = tn;
                    ga.k_il       = k_il;
                    ga.lsel       = a.lsel;
                    ga.max_grp    = tc_grp;
                    q4s_fitq_launch_moe_grp(q, ga);
                }
                q4a_fitq_dec dec{};
                dec.w          = a.down;
                dec.xq         = xq;
                dec.x_scale    = x_scale;
                dec.x_sum      = x_sum;
                dec.sel        = a.sel;
                dec.groups     = do_grp ? grp_buf : nullptr;
                dec.groups_cnt = do_grp ? grp_cnt : nullptr;
                dec.y_moe      = down_tmp;
                dec.ldy_moe    = E;
                dec.t_off      = t0;
                dec.t_count    = tn;
                dec.k_il       = k_il;
                dec.lsel       = a.lsel;
                dec.mode       = 1;
                dec.shared_x   = 0;
                q4s_fitq_launch_dec_slab128_tc(q, dec, tc_grp, (size_t) n_blocks, (size_t) slots);
            } else {
                const bool use_blk128 = q4k_fitq_use_blk128(E, slots, ks, rot_out, caps);

                q4a_fitq_dp4a da{};
                da.w          = a.down;
                da.xq         = xq;
                da.x_scale    = x_scale;
                da.x_sum      = x_sum;
                da.part_i32   = use_blk128 ? nullptr : part_i32;
                da.sel        = a.sel;
                da.t_off      = t0;
                da.t_count    = tn;
                da.k_il       = k_il;
                da.lsel       = a.lsel;
                da.ks         = ks;
                da.total_rows = slots;
                da.mode       = 1;
                da.shared_x   = 0;
                da.y_moe      = down_tmp;
                da.ldy_moe    = E;
                if (use_blk128) {
                    q4s_fitq_launch_dp4a_blk128_tc(q, da, 1, (size_t) n_blocks, (size_t) slots);
                } else {
                    q4s_fitq_launch_dp4a_tc(q, da, 1, (size_t) n_strips, (size_t) ks, (size_t) slots);

                    q4a_fitq_fin fa{};
                    fa.w          = a.down;
                    fa.y          = down_tmp;
                    fa.part_i32   = part_i32;
                    fa.x_scale    = x_scale;
                    fa.x_sum      = x_sum;
                    fa.sel        = a.sel;
                    fa.t_off      = t0;
                    fa.t_count    = tn;
                    fa.k_il       = k_il;
                    fa.lsel       = a.lsel;
                    fa.ldy        = E;
                    fa.ks         = ks;
                    fa.total_rows = slots;
                    fa.blk_rows   = blk_rows;
                    fa.mode       = 1;
                    fa.shared_x   = 0;
                    q4s_fitq_launch_fin(q, fa, (size_t) n_blocks, (size_t) slots, blk_rows);
                }
            }
        }

        if (phase != 1) {
            q4a_fitq_moe_post pa{};
            pa.src     = down_tmp;
            pa.lane    = a.lane;
            pa.sh      = a.sh;
            pa.wts     = a.wts;
            pa.dst     = a.out;
            pa.experts = a.down.experts;
            pa.sel     = a.sel;
            pa.t0      = t0;
            pa.t_chunk = tn;
            pa.k0      = a.k0;
            pa.k_il    = k_il;
            pa.lsel    = a.lsel;
            pa.lwt     = a.lwt;
            pa.ldsrc   = E;
            pa.ldlane  = a.ldlane;
            pa.ldh     = a.ldh;
            pa.lddst   = a.ldo;
            pa.n       = E;
            q4s_fitq_launch_down_comb(q, pa, cgx_dn, (size_t) tn);
        }
    }
    return true;
}

void q4s_fitq_moe_down_fast(sycl::queue & q, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                            const q4_gpu_caps * caps) {
    (void) q4s_fitq_moe_down_fast_impl(q, a, scratch, scratch_floats, caps, 0);
}

template <int TC>
void q4s_fitq_launch_bp4_full_t(sycl::queue & q, const q4a_fitq_sycl_bp4 & ba, size_t gx, size_t gy) {
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_fitq_bp4_full<TC>>(
            q4s_range(gx, gy, 1, q4s_bp4_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_bp4_nt) {
                q4s_fitq_plain8_bp4_full_body<TC>(q4_item(ndi), ba);
            });
    });
}

void q4s_fitq_launch_bp4_full(sycl::queue & q, const q4a_fitq_sycl_bp4 & ba, int32_t tc, size_t gx, size_t gy) {
    switch (tc) {
        case 1: q4s_fitq_launch_bp4_full_t<1>(q, ba, gx, gy); break;
        case 2: q4s_fitq_launch_bp4_full_t<2>(q, ba, gx, gy); break;
        case 4: q4s_fitq_launch_bp4_full_t<4>(q, ba, gx, gy); break;
        default: q4s_fitq_launch_bp4_full_t<8>(q, ba, gx, gy); break;
    }
}

template <int TC>
void q4s_fitq_launch_bp4_stage1_t(sycl::queue & q, const q4a_fitq_sycl_bp4 & ba, size_t gx, size_t gy) {
    constexpr size_t rows_per_wg = (size_t) (q4s_bp4_nt / Q4_SYCL_SG);
    const size_t     lds_bytes   = (size_t) TC * rows_per_wg * sizeof(uint64_t);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_fitq_bp4_stage1<TC>>(
            q4s_range(gx, gy, 1, q4s_bp4_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_bp4_nt) {
                q4s_fitq_bp4_stage1_body<TC>(q4_item(ndi), q4s_lds_ptr(lds), ba);
            });
    });
}

void q4s_fitq_launch_bp4_stage1(sycl::queue & q, const q4a_fitq_sycl_bp4 & ba, int32_t tc, size_t gx, size_t gy) {
    switch (tc) {
        case 1: q4s_fitq_launch_bp4_stage1_t<1>(q, ba, gx, gy); break;
        case 2: q4s_fitq_launch_bp4_stage1_t<2>(q, ba, gx, gy); break;
        case 4: q4s_fitq_launch_bp4_stage1_t<4>(q, ba, gx, gy); break;
        default: q4s_fitq_launch_bp4_stage1_t<8>(q, ba, gx, gy); break;
    }
}

}  // namespace

void q4s_fitq_validate_expert_w(const q4_wdesc & w, const char * who) {
    q4s_fitq_check_w(w, true, who);
}

void q4s_fitq_mm_bp4(sycl::queue & q, const q4a_mm & a, float * scratch, uint64_t scratch_floats,
                     const q4_gpu_caps * caps, int32_t full_n_out, float max_lo_n2, void * ctrl_dev, bool do_argmax) {
    q4s_fitq_check_w(a.w, false, "q4s_fitq_mm_bp4");
    if (a.T <= 0 || a.w.n_out <= 0) {
        return;
    }
    q4s_fitq_check_mm_args(a, "q4s_fitq_mm_bp4");
    if (a.tiles != nullptr || a.w.experts != nullptr || a.epi == q4_epi_hc_combine) {
        throw q4::error("q4s_fitq_mm_bp4: unsupported tiled, expert, or HC epilogue");
    }
    q4s_fitq_skip_splitk(scratch, scratch_floats, caps);
    const int32_t  K       = a.w.n_in;
    const int32_t  N       = a.w.n_out;
    const int32_t  rot_in  = a.w.fitq_rot_in > 1 ? a.w.fitq_rot_in : 1;
    const bool     big_k   = K > q4k_fitq_a8_max_fused_k;
    const uint64_t per_t   = q4s_fitq_align4((uint64_t) (K / 4)) + (big_k ? q4s_fitq_align4((uint64_t) K) : 0ull) + 16ull;
    if (scratch == nullptr || scratch_floats < per_t) {
        throw q4::error("q4s_fitq_mm_bp4: insufficient FITQ device scratch");
    }
    const bool use_am = do_argmax && ctrl_dev != nullptr && a.T <= q4s_bp4_max_t && a.cols == nullptr &&
                        a.tiles == nullptr && a.epi == q4_epi_none && (uint64_t) a.T * per_t <= scratch_floats;
    const int32_t max_t =
        use_am ? a.T : (int32_t) std::min<uint64_t>((uint64_t) a.T, std::max<uint64_t>(1ull, scratch_floats / per_t));
    constexpr int32_t rows_per_wg = q4s_bp4_nt / Q4_SYCL_SG;
    for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
        const int32_t tn = std::min(max_t, a.T - t0);
        q4s_fitq_bump bp{scratch, scratch_floats, 0};
        int32_t *     xq       = bp.take<int32_t>((uint64_t) tn * (uint64_t) (K / 4));
        float *       x_scale  = bp.take<float>((uint64_t) tn);
        int32_t *     x_sum    = bp.take<int32_t>((uint64_t) tn);
        float *       xrot_tmp = big_k ? bp.take<float>((uint64_t) tn * (uint64_t) K) : nullptr;

        q4a_fitq_rot_a8 ra{};
        ra.x       = a.x;
        ra.xq      = xq;
        ra.x_scale = x_scale;
        ra.x_sum   = x_sum;
        ra.fitq    = a.w.fitq;
        ra.cols    = a.cols;
        ra.K       = K;
        ra.ldx     = a.ldx;
        ra.T          = tn;
        ra.t0         = t0;
        ra.mode       = 0;
        const int32_t tc = (tn <= 1) ? 1 : (tn <= 2 ? 2 : (tn <= 4 ? 4 : 8));
        const size_t  gx = static_cast<size_t>(q4s_fitq_checked_grid(N, rows_per_wg, "q4s_fitq_mm_bp4"));
        const size_t  gy = static_cast<size_t>(q4s_fitq_checked_grid(tn, tc, "q4s_fitq_mm_bp4"));
        ra.total_cols = a.T;
        q4s_fitq_launch_rot_a8(q, ra, rot_in, tn, (size_t) tn, xrot_tmp, caps);

        q4a_fitq_sycl_bp4 ba{};
        ba.mm         = a;
        ba.xq         = xq;
        ba.x_scale    = x_scale;
        ba.x_sum      = x_sum;
        ba.dot_hi_buf = reinterpret_cast<int32_t *>(a.y);
        ba.ctrl       = static_cast<q4s_bp4_ctrl *>(ctrl_dev);
        ba.t_off      = t0;
        ba.t_count    = tn;
        ba.full_n_out = full_n_out > 0 ? full_n_out : N;
        ba.max_lo_n2  = max_lo_n2;

        if (use_am) {
            constexpr size_t prep_lds = (size_t) (q4s_bp4_nt / Q4_SYCL_SG) * sizeof(int32_t);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc lds(q4s_lds_size(prep_lds), h);
                h.parallel_for<q4s_k_fitq_bp4_prep>(
                    q4s_range((size_t) tn, 1, 1, q4s_bp4_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_bp4_nt) {
                        q4s_fitq_bp4_prep_body(q4_item(ndi), q4s_lds_ptr(lds), ba);
                    });
            });
            q4s_fitq_launch_bp4_stage1(q, ba, tc, gx, gy);
            constexpr size_t seed_lds = (size_t) (64 / Q4_SYCL_SG) * sizeof(int32_t);
            q.submit([&](sycl::handler & h) {
                q4s_lds_acc lds(q4s_lds_size(seed_lds), h);
                h.parallel_for<q4s_k_fitq_bp4_seed>(
                    q4s_range((size_t) tn, 1, 1, 64), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
                        q4s_fitq_bp4_seed_body(q4_item(ndi), q4s_lds_ptr(lds), ba);
                    });
            });
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_fitq_bp4_stage2>(
                    q4s_range(64u, (size_t) tn, 1, q4s_bp4_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_bp4_nt) {
                        q4s_fitq_bp4_stage2_body(q4_item(ndi), ba);
                    });
            });
            q.submit([&](sycl::handler & h) {
                h.parallel_for<q4s_k_fitq_bp4_fin>(
                    q4s_range(1u, 1u, 1u, 32), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(32) {
                        q4s_fitq_bp4_fin_body(q4_item(ndi), ba);
                    });
            });
        } else {
            q4s_fitq_launch_bp4_full(q, ba, tc, gx, gy);
        }
    }
}

void q4s_fitq_mm_fast_swiglu_bf16(sycl::queue & q, const q4a_mm & a, float * scratch, uint64_t scratch_floats,
                                  const q4_gpu_caps * caps) {
    q4s_fitq_check_w(a.w, a.tiles != nullptr, "q4s_fitq_mm_fast_swiglu_bf16");
    q4s_fitq_check_mm_args(a, "q4s_fitq_mm_fast_swiglu_bf16");
    q4s_fitq_mm_fast(q, a, scratch, scratch_floats, caps, true);
}

void q4s_fitq_mm(sycl::queue & q, const q4a_mm & a, float * scratch, uint64_t scratch_floats, const q4_gpu_caps * caps,
                 bool fast) {
    q4s_fitq_check_w(a.w, a.tiles != nullptr, "q4s_fitq_mm");
    if (a.T <= 0 || a.w.n_out <= 0) {
        return;
    }
    q4s_fitq_check_mm_args(a, "q4s_fitq_mm");
    if (fast) {
        q4s_fitq_mm_fast(q, a, scratch, scratch_floats, caps);
        return;
    }
    q4s_fitq_skip_splitk(scratch, scratch_floats, caps);
    const int32_t K        = a.w.n_in;
    const int32_t N        = a.w.n_out;
    const int32_t rot_in   = a.w.fitq_rot_in > 1 ? a.w.fitq_rot_in : 1;
    const int32_t rot_out  = a.w.fitq_rot_out > 1 ? a.w.fitq_rot_out : 1;
    const int32_t blk_rows = rot_out > 16 ? rot_out : 16;
    const int32_t n_blocks = N / blk_rows;

    if (a.tiles == nullptr) {
        if (scratch == nullptr || scratch_floats < (uint64_t) K) {
            throw q4::error("q4s_fitq_mm: insufficient FITQ device scratch");
        }
        const int32_t max_t = (int32_t) std::min<uint64_t>((uint64_t) a.T, scratch_floats / (uint64_t) K);
        for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
            const int32_t tn = std::min(max_t, a.T - t0);
            const int32_t tc = q4k_fitq_pick_tc(n_blocks, tn, blk_rows, caps);
            const size_t  gy = static_cast<size_t>(q4s_fitq_checked_grid(tn, tc, "q4s_fitq_mm"));

            q4a_fitq_rot ra{};
            ra.x      = a.x;
            ra.y      = scratch;
            ra.fitq   = a.w.fitq;
            ra.cols   = a.cols;
            ra.K      = K;
            ra.ldx    = a.ldx;
            ra.T          = tn;
            ra.t0         = t0;
            ra.rot_in     = rot_in;
            ra.mode       = 0;
            ra.total_cols = a.T;
            q4s_fitq_launch_rot(q, ra, tn, (size_t) tn, caps);

            q4a_fitq_mm ma{};
            ma.mm       = a;
            ma.xrot     = scratch;
            ma.t_off    = t0;
            ma.t_count  = tn;
            ma.blk_rows = blk_rows;
            ma.grouped  = 0;
            q4s_fitq_launch_mm_tc(q, ma, tc, (size_t) n_blocks, gy, q4k_fitq_mm_lds(tc, blk_rows));
        }
        return;
    }

    if (a.n_tiles <= 0) {
        return;
    }
    const uint64_t tile_floats = 64ull * (uint64_t) K;
    if (scratch == nullptr || scratch_floats < tile_floats) {
        throw q4::error("q4s_fitq_mm: insufficient FITQ device scratch for grouped prefill");
    }
    constexpr uint64_t k_max_bt_i32_c = static_cast<uint64_t>(INT32_MAX / 64);
    const int32_t max_bt = static_cast<int32_t>(std::min<uint64_t>(
        k_max_bt_i32_c, std::min<uint64_t>(static_cast<uint64_t>(a.n_tiles), scratch_floats / tile_floats)));
    const int32_t tc     = q4k_fitq_pick_tc(n_blocks, 8, blk_rows, caps);
    const size_t  mm_lds = q4k_fitq_mm_lds(tc, blk_rows);

    for (int32_t t0 = 0; t0 < a.n_tiles; t0 += max_bt) {
        const int32_t bt = std::min(max_bt, a.n_tiles - t0);

        q4a_fitq_rot ra{};
        ra.x      = a.x;
        ra.y      = scratch;
        ra.fitq   = a.w.fitq;
        ra.cols   = a.cols;
        ra.tiles  = a.tiles;
        ra.K      = K;
        ra.ldx    = a.ldx;
        ra.T           = bt;
        ra.t0          = t0;
        ra.rot_in      = rot_in;
        ra.mode        = 2;
        ra.max_experts = a.max_experts;
        ra.total_cols  = a.T;
        ra.max_nc      = 64;
        q4s_fitq_launch_rot(q, ra, bt * 64, (size_t) bt, caps);

        q4a_fitq_mm ma{};
        ma.mm       = a;
        ma.xrot     = scratch;
        ma.t_off    = t0;
        ma.t_count  = bt;
        ma.blk_rows = blk_rows;
        ma.grouped  = 1;
        q4s_fitq_launch_mm_tc(q, ma, tc, (size_t) n_blocks, (size_t) bt, mm_lds);
    }
}

void q4s_fitq_moe_up(sycl::queue & q, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                     const q4_gpu_caps * caps, bool fast) {
    if (a.T <= 0 || a.k_il <= 0 || a.n_ff <= 0) {
        return;
    }
    const bool     mr = q4a_moe_merged(a);
    const q4_wdesc w0 = mr ? a.gate_up : a.gate;
    q4s_fitq_check_w(w0, true, "q4s_fitq_moe_up");
    if (!mr) {
        q4s_fitq_check_w(a.up, true, "q4s_fitq_moe_up(up)");
    }
    q4s_fitq_check_moe_up_args(a, "q4s_fitq_moe_up");
    if (fast) {
        q4s_fitq_moe_up_fast(q, a, scratch, scratch_floats, caps);
        return;
    }
    q4s_fitq_skip_splitk(scratch, scratch_floats, caps);
    const int32_t  K        = a.n_embd;
    const int32_t  nff      = a.n_ff;
    const int32_t  two_nff  = static_cast<int32_t>(2ll * static_cast<int64_t>(nff));
    const size_t   sgx_up   = static_cast<size_t>(q4s_fitq_checked_grid(nff, q4k_fitq_nt, "q4s_fitq_moe_up"));
    const int32_t  k_il     = a.k_il;
    const bool     shared0  = (w0.fitq_shared_in != 0);
    const bool     shared1  = (!mr && a.up.fitq_shared_in != 0);
    const uint64_t x_per_t  = (uint64_t) (mr ? (shared0 ? 1 : k_il) : ((!shared0 || !shared1) ? k_il : 1)) * (uint64_t) K;
    const uint64_t gu_per_t = (uint64_t) k_il * (2ull * static_cast<uint64_t>(nff));
    const uint64_t need_1   = x_per_t + gu_per_t;
    if (scratch == nullptr || scratch_floats < need_1) {
        throw q4::error("q4s_fitq_moe_up: insufficient FITQ device scratch");
    }
    const int32_t max_t = (int32_t) std::min<uint64_t>(64ull, std::min<uint64_t>((uint64_t) a.T, scratch_floats / need_1));

    auto run_proj = [&](const q4_wdesc & w, bool is_shared, float * xrot, float * y_dst, int32_t t0, int32_t tn) {
        const int32_t rot_in   = w.fitq_rot_in > 1 ? w.fitq_rot_in : 1;
        const int32_t rot_out  = w.fitq_rot_out > 1 ? w.fitq_rot_out : 1;
        const int32_t blk_rows = rot_out > 16 ? rot_out : 16;
        const int32_t n_blocks = w.n_out / blk_rows;

        q4a_fitq_rot ra{};
        ra.x      = a.cur;
        ra.y      = xrot;
        ra.fitq   = w.fitq;
        ra.sel    = a.sel;
        ra.K      = K;
        ra.ldx    = a.ldx;
        ra.T      = tn;
        ra.t0     = t0;
        ra.k0     = 0;
        ra.k_il   = k_il;
        ra.lsel       = a.lsel;
        ra.rot_in     = rot_in;
        ra.mode       = is_shared ? 0 : 1;
        ra.total_cols = a.T;
        const size_t r_gx = (size_t) (is_shared ? tn : tn * k_il);
        q4s_fitq_launch_rot(q, ra, (int32_t) r_gx, r_gx, caps);

        q4a_fitq_moe_mat ma{};
        ma.w        = w;
        ma.xrot     = xrot;
        ma.y        = y_dst;
        ma.sel      = a.sel;
        ma.t0       = t0;
        ma.t_chunk  = tn;
        ma.k_il     = k_il;
        ma.lsel     = a.lsel;
        ma.ldy      = two_nff;
        ma.blk_rows = blk_rows;
        ma.shared_x = is_shared ? 1 : 0;
        q4s_fitq_launch_moe_mat(q, ma, (size_t) n_blocks, (size_t) (tn * k_il), q4k_fitq_mm_lds(1, blk_rows));
    };

    for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
        const int32_t tn     = std::min(max_t, a.T - t0);
        float *       xrot   = scratch;
        float *       gu_tmp = scratch + (uint64_t) tn * x_per_t;
        if (mr) {
            run_proj(a.gate_up, shared0, xrot, gu_tmp, t0, tn);
        } else {
            run_proj(a.gate, shared0, xrot, gu_tmp, t0, tn);
            run_proj(a.up, shared1, xrot, gu_tmp + nff, t0, tn);
        }

        q4a_fitq_moe_post pa{};
        pa.src     = gu_tmp;
        pa.dst     = a.act;
        pa.experts = w0.experts;
        pa.sel     = a.sel;
        pa.t0      = t0;
        pa.t_chunk = tn;
        pa.k0      = a.k0;
        pa.k_il    = k_il;
        pa.lsel    = a.lsel;
        pa.ldsrc   = two_nff;
        pa.lddst   = a.lda;
        pa.n       = nff;
        q4s_fitq_launch_swiglu(q, pa, sgx_up, (size_t) (tn * k_il));
    }
}

bool q4s_fitq_moe_down_split(sycl::queue & q, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                             const q4_gpu_caps * caps, bool fast, int phase) {
    if (!fast || a.T <= 0 || a.T > 8 || a.k_il <= 0 || a.n_embd <= 0 || (phase != 1 && phase != 2)) {
        return false;
    }
    q4s_fitq_check_w(a.down, true, "q4s_fitq_moe_down_split");
    return q4s_fitq_moe_down_fast_impl(q, a, scratch, scratch_floats, caps, phase);
}

void q4s_fitq_moe_down(sycl::queue & q, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                       const q4_gpu_caps * caps, bool fast) {
    if (a.T <= 0 || a.k_il <= 0 || a.n_embd <= 0) {
        return;
    }
    q4s_fitq_check_w(a.down, true, "q4s_fitq_moe_down");
    if (fast) {
        q4s_fitq_moe_down_fast(q, a, scratch, scratch_floats, caps);
        return;
    }
    q4s_fitq_skip_splitk(scratch, scratch_floats, caps);
    const int32_t  K        = a.n_ff;
    const int32_t  E        = a.n_embd;
    const size_t   cgx_dn   = static_cast<size_t>(q4s_fitq_checked_grid(E, q4k_fitq_nt, "q4s_fitq_moe_down"));
    const int32_t  k_il     = a.k_il;
    const int32_t  rot_in   = a.down.fitq_rot_in > 1 ? a.down.fitq_rot_in : 1;
    const int32_t  rot_out  = a.down.fitq_rot_out > 1 ? a.down.fitq_rot_out : 1;
    const int32_t  blk_rows = rot_out > 16 ? rot_out : 16;
    const int32_t  n_blocks = E / blk_rows;
    const uint64_t x_per_t  = (uint64_t) k_il * (uint64_t) K;
    const uint64_t d_per_t  = (uint64_t) k_il * (uint64_t) E;
    const uint64_t need_1   = x_per_t + d_per_t;
    if (scratch == nullptr || scratch_floats < need_1) {
        throw q4::error("q4s_fitq_moe_down: insufficient FITQ device scratch");
    }
    const int32_t max_t = (int32_t) std::min<uint64_t>(64ull, std::min<uint64_t>((uint64_t) a.T, scratch_floats / need_1));

    for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
        const int32_t tn       = std::min(max_t, a.T - t0);
        float *       xrot     = scratch;
        float *       down_tmp = scratch + (uint64_t) tn * x_per_t;

        q4a_fitq_rot ra{};
        ra.x      = a.act;
        ra.y      = xrot;
        ra.fitq   = a.down.fitq;
        ra.sel    = a.sel;
        ra.K      = K;
        ra.ldx    = a.lda;
        ra.T      = tn;
        ra.t0     = t0;
        ra.k0     = a.k0;
        ra.k_il   = k_il;
        ra.lsel   = a.lsel;
        ra.rot_in = rot_in;
        ra.mode   = 1;
        q4s_fitq_launch_rot(q, ra, tn * k_il, (size_t) (tn * k_il), caps);

        q4a_fitq_moe_mat ma{};
        ma.w        = a.down;
        ma.xrot     = xrot;
        ma.y        = down_tmp;
        ma.sel      = a.sel;
        ma.t0       = t0;
        ma.t_chunk  = tn;
        ma.k_il     = k_il;
        ma.lsel     = a.lsel;
        ma.ldy      = E;
        ma.blk_rows = blk_rows;
        ma.shared_x = 0;
        q4s_fitq_launch_moe_mat(q, ma, (size_t) n_blocks, (size_t) (tn * k_il), q4k_fitq_mm_lds(1, blk_rows));

        q4a_fitq_moe_post pa{};
        pa.src     = down_tmp;
        pa.lane    = a.lane;
        pa.sh      = a.sh;
        pa.wts     = a.wts;
        pa.dst     = a.out;
        pa.experts = a.down.experts;
        pa.sel     = a.sel;
        pa.t0      = t0;
        pa.t_chunk = tn;
        pa.k0      = a.k0;
        pa.k_il    = k_il;
        pa.lsel    = a.lsel;
        pa.lwt     = a.lwt;
        pa.ldsrc   = E;
        pa.ldlane  = a.ldlane;
        pa.ldh     = a.ldh;
        pa.lddst   = a.ldo;
        pa.n       = E;
        q4s_fitq_launch_down_comb(q, pa, cgx_dn, (size_t) tn);
    }
}

// Fast shared-input grouped MoE gate_up prefill: rotates the T unique tokens ONCE instead of T * k_il slots
// (skipping q4fb_moe_x 8x copy and 7/8 of rot_a8; keeps xq L2-resident across all tiles via XMX shared_k0).
bool q4s_fitq_moe_pf_up(sycl::queue & q, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                        const q4_gpu_caps * caps, bool fast, bool bf16_out) {
    if (!fast || !q4a_moe_merged(a) || a.gate_up.type != q4::T_FITQ || a.gate_up.fitq == nullptr ||
        a.gate_up.fitq_shared_in == 0 || a.T <= 0 || a.k0 <= 0 || a.k0 != a.k_il ||
        a.n_tiles <= 0 || a.tiles == nullptr || a.bucket == nullptr || a.n_expert <= 0) {
        return false;
    }
    if (static_cast<int64_t>(a.T) * static_cast<int64_t>(a.k_il) > INT32_MAX) {
        throw q4::error("q4s_fitq_moe_pf_up: T * k_il exceeds INT32_MAX");
    }
    q4s_fitq_check_w(a.gate_up, true, "q4s_fitq_moe_pf_up");
    if (a.cur == nullptr || a.act == nullptr || a.ldx < a.gate_up.n_in || a.lda < a.gate_up.n_out) {
        throw q4::error("q4s_fitq_moe_pf_up: invalid activation buffer or pitch");
    }
    if (bf16_out) {
        const size_t smem = (caps != nullptr && caps->smem_per_block > 0u)
                                ? caps->smem_per_block
                                : (size_t) q.get_device().get_info<sycl::info::device::local_mem_size>();
        if (a.down.type != q4::T_FITQ || a.down.fitq == nullptr || a.n_ff <= 0 || (a.n_ff & 15) != 0 ||
            a.n_ff > q4k_fitq_a8_max_fused_k || q4k_fitq_rot_a8_lds(a.n_ff, q4k_fitq_nt) > smem) {
            return false;
        }
        q4s_fitq_check_w(a.down, true, "q4s_fitq_moe_pf_up(down)");
    }
    const q4_wdesc & w       = a.gate_up;
    const int32_t    K       = w.n_in;
    const int32_t    N       = w.n_out;
    const int32_t    rot_in  = w.fitq_rot_in > 1 ? w.fitq_rot_in : 1;
    const int32_t    rot_out = w.fitq_rot_out > 1 ? w.fitq_rot_out : 1;
    if (K <= 0 || N <= 0 || (K & 15) != 0 || (N & 15) != 0 || !(rot_out <= 1 || (rot_out == 128 && (N & 127) == 0)) ||
        !q4s_fitq_xmx_ready(q, caps)) {
        return false;
    }
    if (a.n_ff <= 0 || a.n_ff > INT32_MAX / 2 || static_cast<int64_t>(N) != 2ll * static_cast<int64_t>(a.n_ff)) {
        throw q4::error("q4s_fitq_moe_pf_up: gate_up.n_out must equal 2 * n_ff");
    }
    const int32_t n_m = q4s_fitq_checked_grid(N, q4k_fitq_xmx_bm, "q4s_fitq_moe_pf_up");
    q4s_fitq_skip_splitk(scratch, scratch_floats, caps);
    const bool     big_k    = K > q4k_fitq_a8_max_fused_k;
    const uint64_t act_need = (uint64_t) a.T * (q4s_fitq_align4((uint64_t) (K / 4)) +
                                                (big_k ? q4s_fitq_align4((uint64_t) K) : 0ull) + 8ull);
    if (scratch == nullptr || scratch_floats < act_need + 64ull) {
        return false;
    }
    q4s_fitq_bump bp{scratch, scratch_floats, 0};
    int32_t *     xq       = bp.take64<int32_t>((uint64_t) a.T * (uint64_t) (K / 4));
    float *       x_scale  = bp.take<float>((uint64_t) a.T);
    int32_t *     x_sum    = bp.take<int32_t>((uint64_t) a.T);
    float *       xrot_tmp = big_k ? bp.take<float>((uint64_t) a.T * (uint64_t) K) : nullptr;
    if (xq == nullptr || x_scale == nullptr || x_sum == nullptr || (big_k && xrot_tmp == nullptr)) {
        return false;
    }

    q4a_fitq_rot_a8 ra{};
    ra.x       = a.cur;
    ra.xq      = xq;
    ra.x_scale = x_scale;
    ra.x_sum   = x_sum;
    ra.fitq    = w.fitq;
    ra.cols    = nullptr;
    ra.K       = K;
    ra.ldx     = a.ldx;
    ra.T          = a.T;
    ra.t0         = 0;
    ra.mode       = 0;
    ra.total_cols = a.T;
    q4s_fitq_launch_rot_a8(q, ra, rot_in, a.T, (size_t) a.T, xrot_tmp, caps);

    q4a_mm mm{};
    mm.w       = w;
    mm.x       = a.cur;
    mm.ldx     = a.ldx;
    mm.y       = a.act;
    mm.ldy     = a.lda;
    mm.T       = a.T * a.k_il;
    mm.epi     = bf16_out ? q4_epi_bf16 : q4_epi_none;
    mm.cols        = a.bucket;
    mm.tiles       = a.tiles;
    mm.n_tiles     = a.n_tiles;
    mm.max_experts = a.n_expert;

    int32_t       bn  = 64;
    if (q4s_fitq_xmx_ready_128(q, caps)) {
        int32_t * merged_tiles = bp.take<int32_t>((uint64_t) a.n_tiles * 3ull);
        if (merged_tiles != nullptr) {
            q4s_fitq_launch_merge_tiles(q, a.tiles, merged_tiles, a.n_tiles, 64, 128, mm.max_experts, mm.T);
            mm.tiles = merged_tiles;
            bn       = 128;
        }
    }
    q4a_fitq_xmx xa{};
    xa.mm         = mm;
    xa.xq         = xq;
    xa.x_scale    = x_scale;
    xa.x_sum      = x_sum;
    xa.t_off      = 0;
    xa.t_count    = a.n_tiles;
    xa.grouped    = 1;
    xa.direct_out = 1;
    xa.shared_k0  = a.k0;
    q4s_fitq_xmx_launch(q, xa, bn, (size_t) n_m, (size_t) a.n_tiles);
    return true;
}

bool q4s_fitq_moe_pf_down_can_bf16(sycl::queue & q, const q4a_moe & a, const q4_gpu_caps * caps) {
    const int32_t N       = a.down.n_out;
    const int32_t K       = a.down.n_in;
    const int32_t rot_out = a.down.fitq_rot_out > 1 ? a.down.fitq_rot_out : 1;
    if (a.down.type != q4::T_FITQ || a.down.fitq == nullptr || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 15) != 0) {
        return false;
    }
    return q4s_fitq_xmx_ready(q, caps) && (rot_out <= 1 || (rot_out == 128 && (N & 127) == 0));
}

void q4s_fitq_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_fitq_rot_in>(q, q4k_fitq_nt, "q4s_fitq_rot_in");
    q4s_check_kernel<q4s_k_fitq_fwht_stage>(q, q4k_fitq_nt, "q4s_fitq_fwht_stage");
    q4s_check_kernel<q4s_k_fitq_mm_canon<1>>(q, q4k_fitq_nt, "q4s_fitq_mm_canon<1>");
    q4s_check_kernel<q4s_k_fitq_mm_canon<2>>(q, q4k_fitq_nt, "q4s_fitq_mm_canon<2>");
    q4s_check_kernel<q4s_k_fitq_mm_canon<4>>(q, q4k_fitq_nt, "q4s_fitq_mm_canon<4>");
    q4s_check_kernel<q4s_k_fitq_mm_canon<8>>(q, q4k_fitq_nt, "q4s_fitq_mm_canon<8>");
    q4s_check_kernel<q4s_k_fitq_moe_mat>(q, q4k_fitq_nt, "q4s_fitq_moe_mat");
    q4s_check_kernel<q4s_k_fitq_moe_swiglu>(q, q4k_fitq_nt, "q4s_fitq_moe_swiglu");
    q4s_check_kernel<q4s_k_fitq_moe_down_comb>(q, q4k_fitq_nt, "q4s_fitq_moe_down_comb");
    q4s_check_kernel<q4s_k_fitq_rot_a8>(q, q4k_fitq_nt, "q4s_fitq_rot_a8");
    q4s_check_kernel<q4s_k_fitq_rot_a8_sg512>(q, q4s_fitq_rot512_nt, "q4s_fitq_rot_a8_sg512");
    q4s_check_kernel<q4s_k_fitq_rot_a8_sg512_swiglu_bf16>(q, q4s_fitq_rot512_nt, "q4s_fitq_rot_a8_sg512_swiglu_bf16");
    q4s_check_kernel<q4s_k_fitq_rot_a8_sg512_compact>(q, q4s_fitq_rot512_nt, "q4s_fitq_rot_a8_sg512_compact");
    q4s_check_kernel<q4s_k_fitq_rot_a8_sg512_swiglu_bf16_compact>(q, q4s_fitq_rot512_nt,
                                                                  "q4s_fitq_rot_a8_sg512_swiglu_bf16_compact");
    q4s_check_kernel<q4s_k_fitq_merge_tiles>(q, 64, "q4s_fitq_merge_tiles");
    if constexpr (Q4_SYCL_SG == 16) {
        q4s_check_kernel<q4s_k_fitq_rot_a8_2048>(q, q4s_fitq_rot2048_nt, "q4s_fitq_rot_a8_2048");
        q4s_check_kernel<q4s_k_fitq_rot_a8_4096>(q, q4s_fitq_rot4096_nt, "q4s_fitq_rot_a8_4096");
    }
    q4s_check_kernel<q4s_k_fitq_quant_row_a8>(q, q4k_fitq_nt, "q4s_fitq_quant_row_a8");
    q4s_check_kernel<q4s_k_fitq_dp4a<1>>(q, q4k_fitq_dp4a_nt, "q4s_fitq_dp4a<1>");
    q4s_check_kernel<q4s_k_fitq_dp4a<2>>(q, q4k_fitq_dp4a_nt, "q4s_fitq_dp4a<2>");
    q4s_check_kernel<q4s_k_fitq_dp4a<4>>(q, q4k_fitq_dp4a_nt, "q4s_fitq_dp4a<4>");
    q4s_check_kernel<q4s_k_fitq_dp4a<8>>(q, q4k_fitq_dp4a_nt, "q4s_fitq_dp4a<8>");
    q4s_check_kernel<q4s_k_fitq_plain8_mv<1>>(q, q4s_fitq_plain8_mv_nt, "q4s_fitq_plain8_mv<1>");
    q4s_check_kernel<q4s_k_fitq_plain8_mv<2>>(q, q4s_fitq_plain8_mv_nt, "q4s_fitq_plain8_mv<2>");
    q4s_check_kernel<q4s_k_fitq_plain8_mv<4>>(q, q4s_fitq_plain8_mv_nt, "q4s_fitq_plain8_mv<4>");
    q4s_check_kernel<q4s_k_fitq_plain8_mv<8>>(q, q4s_fitq_plain8_mv_nt, "q4s_fitq_plain8_mv<8>");
    q4s_check_kernel<q4s_k_fitq_dec_slab128<1>>(q, q4s_fitq_slab128_nt, "q4s_fitq_dec_slab128<1>");
    q4s_check_kernel<q4s_k_fitq_dec_slab128<2>>(q, q4s_fitq_slab128_nt, "q4s_fitq_dec_slab128<2>");
    q4s_check_kernel<q4s_k_fitq_dec_slab128<4>>(q, q4s_fitq_slab128_nt, "q4s_fitq_dec_slab128<4>");
    q4s_check_kernel<q4s_k_fitq_dec_slab128<8>>(q, q4s_fitq_slab128_nt, "q4s_fitq_dec_slab128<8>");
    q4s_check_kernel<q4s_k_fitq_bp4_full<1>>(q, q4s_bp4_nt, "q4s_fitq_bp4_full<1>");
    q4s_check_kernel<q4s_k_fitq_bp4_full<2>>(q, q4s_bp4_nt, "q4s_fitq_bp4_full<2>");
    q4s_check_kernel<q4s_k_fitq_bp4_full<4>>(q, q4s_bp4_nt, "q4s_fitq_bp4_full<4>");
    q4s_check_kernel<q4s_k_fitq_bp4_full<8>>(q, q4s_bp4_nt, "q4s_fitq_bp4_full<8>");
    q4s_check_kernel<q4s_k_fitq_bp4_prep>(q, q4s_bp4_nt, "q4s_fitq_bp4_prep");
    q4s_check_kernel<q4s_k_fitq_bp4_stage1<1>>(q, q4s_bp4_nt, "q4s_fitq_bp4_stage1<1>");
    q4s_check_kernel<q4s_k_fitq_bp4_stage1<2>>(q, q4s_bp4_nt, "q4s_fitq_bp4_stage1<2>");
    q4s_check_kernel<q4s_k_fitq_bp4_stage1<4>>(q, q4s_bp4_nt, "q4s_fitq_bp4_stage1<4>");
    q4s_check_kernel<q4s_k_fitq_bp4_stage1<8>>(q, q4s_bp4_nt, "q4s_fitq_bp4_stage1<8>");
    q4s_check_kernel<q4s_k_fitq_bp4_seed>(q, 64, "q4s_fitq_bp4_seed");
    q4s_check_kernel<q4s_k_fitq_bp4_stage2>(q, q4s_bp4_nt, "q4s_fitq_bp4_stage2");
    q4s_check_kernel<q4s_k_fitq_bp4_fin>(q, 32, "q4s_fitq_bp4_fin");
    q4s_check_kernel<q4s_k_fitq_moe_grp>(q, q4s_fitq_moe_grp_nt, "q4s_fitq_moe_grp");
    q4s_check_kernel<q4s_k_fitq_fin>(q, q4k_fitq_fin_nt, "q4s_fitq_fin");
    q4s_fitq_xmx_check(q);
}
