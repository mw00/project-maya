// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// sycl/q4s_fitq.cpp - Intel SYCL launchers for portable exact canonical FITQ 1.0 kernels (gpu/q4k_fitq_canon.h).
// Runs the exact same kernel bodies as CUDA/HIP/EMU at sub-group width Q4_SYCL_SG (16 or 32) with identical bits.
// Never uses Q4_WARP; sizes token chunks and grids from q4_gpu_caps.

#include "q4s_ctx.h"
#include "../gpu/q4k_fitq_canon.h"

#include <algorithm>
#include <string>

namespace {

class q4s_k_fitq_rot_in;
template <int TC> class q4s_k_fitq_mm_canon;
class q4s_k_fitq_moe_mat;
class q4s_k_fitq_moe_swiglu;
class q4s_k_fitq_moe_down_comb;

void q4s_fitq_check_w(const q4_wdesc & w, const char * who) {
    if (w.type != q4::T_FITQ || w.fitq == nullptr) {
        throw q4::error(std::string(who) + ": expected T_FITQ weight with device slice descriptors");
    }
    if (w.n_in <= 0 || w.n_out <= 0 || (w.n_in & 15) != 0 || (w.n_out & 15) != 0) {
        throw q4::error(std::string(who) + ": FITQ matrix dimensions must be positive multiples of 16");
    }
}

void q4s_fitq_launch_rot(sycl::queue & q, const q4a_fitq_rot & ra, size_t gx, size_t gy, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_fitq_rot_in>(q4s_range(gx, gy, 1, q4k_fitq_nt),
                                          [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_nt) {
                                              q4k_fitq_rot_in<q4k_fitq_nt>(q4_item(ndi), q4s_lds_ptr(lds), ra);
                                          });
    });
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

}  // namespace

void q4s_fitq_mm(sycl::queue & q, const q4a_mm & a, float * scratch, uint64_t scratch_floats, const q4_gpu_caps * caps) {
    q4s_fitq_check_w(a.w, "q4s_fitq_mm");
    if (a.T <= 0 || a.w.n_out <= 0) {
        return;
    }
    const int32_t K        = a.w.n_in;
    const int32_t N        = a.w.n_out;
    const int32_t rot_in   = a.w.fitq_rot_in > 1 ? a.w.fitq_rot_in : 1;
    const int32_t rot_out  = a.w.fitq_rot_out > 1 ? a.w.fitq_rot_out : 1;
    const int32_t blk_rows = rot_out > 16 ? rot_out : 16;
    const int32_t n_blocks = N / blk_rows;
    const int32_t rot_by   = rot_in > 1 ? (K / rot_in) : ((K + q4k_fitq_nt - 1) / q4k_fitq_nt);
    const size_t  rot_lds  = q4k_fitq_rot_lds(rot_in);

    if (a.tiles == nullptr) {
        if (scratch == nullptr || scratch_floats < (uint64_t) K) {
            throw q4::error("q4s_fitq_mm: insufficient FITQ device scratch");
        }
        const int32_t max_t = (int32_t) std::min<uint64_t>((uint64_t) a.T, scratch_floats / (uint64_t) K);
        for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
            const int32_t tn = std::min(max_t, a.T - t0);
            const int32_t tc = q4k_fitq_pick_tc(n_blocks, tn, blk_rows, caps);

            q4a_fitq_rot ra{};
            ra.x      = a.x;
            ra.y      = scratch;
            ra.fitq   = a.w.fitq;
            ra.cols   = a.cols;
            ra.K      = K;
            ra.ldx    = a.ldx;
            ra.T      = tn;
            ra.t0     = t0;
            ra.rot_in = rot_in;
            ra.mode   = 0;
            q4s_fitq_launch_rot(q, ra, (size_t) tn, (size_t) rot_by, rot_lds);

            q4a_fitq_mm ma{};
            ma.mm       = a;
            ma.xrot     = scratch;
            ma.t_off    = t0;
            ma.t_count  = tn;
            ma.blk_rows = blk_rows;
            ma.grouped  = 0;
            const size_t gy = (size_t) ((tn + tc - 1) / tc);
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
    const int32_t max_bt = (int32_t) std::min<uint64_t>((uint64_t) a.n_tiles, scratch_floats / tile_floats);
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
        ra.T      = bt;
        ra.t0     = t0;
        ra.rot_in = rot_in;
        ra.mode   = 2;
        q4s_fitq_launch_rot(q, ra, (size_t) bt, (size_t) rot_by, rot_lds);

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
                     const q4_gpu_caps * caps) {
    (void) caps;
    if (a.T <= 0 || a.k_il <= 0 || a.n_ff <= 0) {
        return;
    }
    const bool     mr = q4a_moe_merged(a);
    const q4_wdesc w0 = mr ? a.gate_up : a.gate;
    q4s_fitq_check_w(w0, "q4s_fitq_moe_up");
    if (!mr) {
        q4s_fitq_check_w(a.up, "q4s_fitq_moe_up(up)");
    }
    const int32_t  K        = a.n_embd;
    const int32_t  nff      = a.n_ff;
    const int32_t  k_il     = a.k_il;
    const bool     shared0  = (w0.fitq_shared_in != 0);
    const bool     shared1  = (!mr && a.up.fitq_shared_in != 0);
    const uint64_t x_per_t  = (uint64_t) (mr ? (shared0 ? 1 : k_il) : ((!shared0 || !shared1) ? k_il : 1)) * (uint64_t) K;
    const uint64_t gu_per_t = (uint64_t) k_il * (uint64_t) (2 * nff);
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
        const int32_t rot_by   = rot_in > 1 ? (K / rot_in) : ((K + q4k_fitq_nt - 1) / q4k_fitq_nt);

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
        ra.lsel   = a.lsel;
        ra.rot_in = rot_in;
        ra.mode   = is_shared ? 0 : 1;
        const size_t r_gx = (size_t) (is_shared ? tn : tn * k_il);
        q4s_fitq_launch_rot(q, ra, r_gx, (size_t) rot_by, q4k_fitq_rot_lds(rot_in));

        q4a_fitq_moe_mat ma{};
        ma.w        = w;
        ma.xrot     = xrot;
        ma.y        = y_dst;
        ma.sel      = a.sel;
        ma.t0       = t0;
        ma.t_chunk  = tn;
        ma.k_il     = k_il;
        ma.lsel     = a.lsel;
        ma.ldy      = 2 * nff;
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
        pa.ldsrc   = 2 * nff;
        pa.lddst   = a.lda;
        pa.n       = nff;
        const size_t sgx = (size_t) ((nff + q4k_fitq_nt - 1) / q4k_fitq_nt);
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_fitq_moe_swiglu>(q4s_range(sgx, (size_t) (tn * k_il), 1, q4k_fitq_nt),
                                                  [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_nt) {
                                                      q4k_fitq_moe_swiglu<q4k_fitq_nt>(q4_item(ndi), nullptr, pa);
                                                  });
        });
    }
}

void q4s_fitq_moe_down(sycl::queue & q, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                       const q4_gpu_caps * caps) {
    (void) caps;
    if (a.T <= 0 || a.k_il <= 0 || a.n_embd <= 0) {
        return;
    }
    q4s_fitq_check_w(a.down, "q4s_fitq_moe_down");
    const int32_t  K        = a.n_ff;
    const int32_t  E        = a.n_embd;
    const int32_t  k_il     = a.k_il;
    const int32_t  rot_in   = a.down.fitq_rot_in > 1 ? a.down.fitq_rot_in : 1;
    const int32_t  rot_out  = a.down.fitq_rot_out > 1 ? a.down.fitq_rot_out : 1;
    const int32_t  blk_rows = rot_out > 16 ? rot_out : 16;
    const int32_t  n_blocks = E / blk_rows;
    const int32_t  rot_by   = rot_in > 1 ? (K / rot_in) : ((K + q4k_fitq_nt - 1) / q4k_fitq_nt);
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
        q4s_fitq_launch_rot(q, ra, (size_t) (tn * k_il), (size_t) rot_by, q4k_fitq_rot_lds(rot_in));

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
        const size_t cgx = (size_t) ((E + q4k_fitq_nt - 1) / q4k_fitq_nt);
        q.submit([&](sycl::handler & h) {
            h.parallel_for<q4s_k_fitq_moe_down_comb>(q4s_range(cgx, (size_t) tn, 1, q4k_fitq_nt),
                                                     [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_fitq_nt) {
                                                         q4k_fitq_moe_down_comb<q4k_fitq_nt>(q4_item(ndi), nullptr, pa);
                                                     });
        });
    }
}

void q4s_fitq_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_fitq_rot_in>(q, q4k_fitq_nt, "q4s_fitq_rot_in");
    q4s_check_kernel<q4s_k_fitq_mm_canon<1>>(q, q4k_fitq_nt, "q4s_fitq_mm_canon<1>");
    q4s_check_kernel<q4s_k_fitq_mm_canon<2>>(q, q4k_fitq_nt, "q4s_fitq_mm_canon<2>");
    q4s_check_kernel<q4s_k_fitq_mm_canon<4>>(q, q4k_fitq_nt, "q4s_fitq_mm_canon<4>");
    q4s_check_kernel<q4s_k_fitq_mm_canon<8>>(q, q4k_fitq_nt, "q4s_fitq_mm_canon<8>");
    q4s_check_kernel<q4s_k_fitq_moe_mat>(q, q4k_fitq_nt, "q4s_fitq_moe_mat");
    q4s_check_kernel<q4s_k_fitq_moe_swiglu>(q, q4k_fitq_nt, "q4s_fitq_moe_swiglu");
    q4s_check_kernel<q4s_k_fitq_moe_down_comb>(q, q4k_fitq_nt, "q4s_fitq_moe_down_comb");
}
