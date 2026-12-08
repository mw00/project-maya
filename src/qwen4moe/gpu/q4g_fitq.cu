// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4g_fitq.cu - CUDA, HIP, and CPU-emulation launchers for portable exact canonical FITQ 1.0 kernels
// (gpu/q4k_fitq_canon.h). Compiles identically under nvcc (sm_70..120), hipcc (all 11 gfx* targets), and -DQ4_GPU_EMU.
// Never uses Q4_WARP; sizes token chunks and grids from q4_gpu_caps.

#include "q4g_ctx.h"
#include "q4k_fitq_canon.h"

#include <algorithm>
#include <string>

namespace {

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_rot_in_entry(const q4a_fitq_rot a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_rot_in<q4k_fitq_nt>(q4_item(), lds, a);
}

template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_mm_canon_entry(const q4a_fitq_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_mm_canon<q4k_fitq_nt, TC>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_moe_mat_entry(const q4a_fitq_moe_mat a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_moe_mat_canon<q4k_fitq_nt>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_moe_swiglu_entry(const q4a_fitq_moe_post a) {
    q4k_fitq_moe_swiglu<q4k_fitq_nt>(q4_item(), nullptr, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_moe_down_comb_entry(const q4a_fitq_moe_post a) {
    q4k_fitq_moe_down_comb<q4k_fitq_nt>(q4_item(), nullptr, a);
}

void q4g_fitq_check_err(const char * what) {
    const q4g_error_t e = Q4G(GetLastError)();
    if (e != Q4G(Success)) {
        throw q4::error(std::string("GPU backend: ") + what + " (FITQ) failed: " + Q4G(GetErrorString)(e));
    }
}

void q4g_fitq_launch_mm_tc(q4g_stream_t s, const q4a_fitq_mm & arg, int32_t tc, unsigned gx, unsigned gy, size_t lds) {
    const dim3 nt((unsigned) q4k_fitq_nt);
    const dim3 grid(gx, gy, 1u);
    void (*k)(const q4a_fitq_mm) = nullptr;
    switch (tc) {
        case 1: k = &q4g_fitq_mm_canon_entry<1>; break;
        case 2: k = &q4g_fitq_mm_canon_entry<2>; break;
        case 4: k = &q4g_fitq_mm_canon_entry<4>; break;
        default: k = &q4g_fitq_mm_canon_entry<8>; break;
    }
    Q4_LAUNCH(k, grid, nt, lds, s, arg);
    q4g_fitq_check_err("fitq_mm_canon");
}

void q4g_fitq_check_w(const q4_wdesc & w, const char * who) {
    if (w.type != q4::T_FITQ || w.fitq == nullptr) {
        throw q4::error(std::string(who) + ": expected T_FITQ weight with device slice descriptors");
    }
    if (w.n_in <= 0 || w.n_out <= 0 || (w.n_in & 15) != 0 || (w.n_out & 15) != 0) {
        throw q4::error(std::string(who) + ": FITQ matrix dimensions must be positive multiples of 16");
    }
}

}  // namespace

void q4g_fitq_mm(q4g_stream_t s, const q4a_mm & a, float * scratch, uint64_t scratch_floats, const q4_gpu_caps * caps) {
    q4g_fitq_check_w(a.w, "q4g_fitq_mm");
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
    const dim3    nt((unsigned) q4k_fitq_nt);

    if (a.tiles == nullptr) {
        if (scratch == nullptr || scratch_floats < (uint64_t) K) {
            throw q4::error("q4g_fitq_mm: insufficient FITQ device scratch");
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
            Q4_LAUNCH(q4g_fitq_rot_in_entry, dim3((unsigned) tn, (unsigned) rot_by, 1u), nt, rot_lds, s, ra);
            q4g_fitq_check_err("fitq_rot_in");

            q4a_fitq_mm ma{};
            ma.mm       = a;
            ma.xrot     = scratch;
            ma.t_off    = t0;
            ma.t_count  = tn;
            ma.blk_rows = blk_rows;
            ma.grouped  = 0;
            const unsigned gy = (unsigned) ((tn + tc - 1) / tc);
            q4g_fitq_launch_mm_tc(s, ma, tc, (unsigned) n_blocks, gy, q4k_fitq_mm_lds(tc, blk_rows));
        }
        return;
    }

    // Grouped MoE prefill (tiles)
    if (a.n_tiles <= 0) {
        return;
    }
    const uint64_t tile_floats = 64ull * (uint64_t) K;
    if (scratch == nullptr || scratch_floats < tile_floats) {
        throw q4::error("q4g_fitq_mm: insufficient FITQ device scratch for grouped prefill");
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
        Q4_LAUNCH(q4g_fitq_rot_in_entry, dim3((unsigned) bt, (unsigned) rot_by, 1u), nt, rot_lds, s, ra);
        q4g_fitq_check_err("fitq_rot_in_grouped");

        q4a_fitq_mm ma{};
        ma.mm       = a;
        ma.xrot     = scratch;
        ma.t_off    = t0;
        ma.t_count  = bt;
        ma.blk_rows = blk_rows;
        ma.grouped  = 1;
        q4g_fitq_launch_mm_tc(s, ma, tc, (unsigned) n_blocks, (unsigned) bt, mm_lds);
    }
}

void q4g_fitq_moe_up(q4g_stream_t s, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                     const q4_gpu_caps * caps) {
    (void) caps;
    if (a.T <= 0 || a.k_il <= 0 || a.n_ff <= 0) {
        return;
    }
    const bool     mr = q4a_moe_merged(a);
    const q4_wdesc w0 = mr ? a.gate_up : a.gate;
    q4g_fitq_check_w(w0, "q4g_fitq_moe_up");
    if (!mr) {
        q4g_fitq_check_w(a.up, "q4g_fitq_moe_up(up)");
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
        throw q4::error("q4g_fitq_moe_up: insufficient FITQ device scratch");
    }
    const int32_t max_t = (int32_t) std::min<uint64_t>(64ull, std::min<uint64_t>((uint64_t) a.T, scratch_floats / need_1));
    const dim3    nt((unsigned) q4k_fitq_nt);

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
        ra.k0     = 0;  // cur is indexed by token t
        ra.k_il   = k_il;
        ra.lsel   = a.lsel;
        ra.rot_in = rot_in;
        ra.mode   = is_shared ? 0 : 1;
        const unsigned r_gx = (unsigned) (is_shared ? tn : tn * k_il);
        Q4_LAUNCH(q4g_fitq_rot_in_entry, dim3(r_gx, (unsigned) rot_by, 1u), nt, q4k_fitq_rot_lds(rot_in), s, ra);
        q4g_fitq_check_err("fitq_moe_up_rot");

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
        Q4_LAUNCH(q4g_fitq_moe_mat_entry, dim3((unsigned) n_blocks, (unsigned) (tn * k_il), 1u), nt,
                  q4k_fitq_mm_lds(1, blk_rows), s, ma);
        q4g_fitq_check_err("fitq_moe_up_mat");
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
        const unsigned sgx = (unsigned) ((nff + q4k_fitq_nt - 1) / q4k_fitq_nt);
        Q4_LAUNCH(q4g_fitq_moe_swiglu_entry, dim3(sgx, (unsigned) (tn * k_il), 1u), nt, 0, s, pa);
        q4g_fitq_check_err("fitq_moe_swiglu");
    }
}

void q4g_fitq_moe_down(q4g_stream_t s, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                       const q4_gpu_caps * caps) {
    (void) caps;
    if (a.T <= 0 || a.k_il <= 0 || a.n_embd <= 0) {
        return;
    }
    q4g_fitq_check_w(a.down, "q4g_fitq_moe_down");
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
        throw q4::error("q4g_fitq_moe_down: insufficient FITQ device scratch");
    }
    const int32_t max_t = (int32_t) std::min<uint64_t>(64ull, std::min<uint64_t>((uint64_t) a.T, scratch_floats / need_1));
    const dim3    nt((unsigned) q4k_fitq_nt);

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
        ra.k0     = a.k0;  // act is indexed by (t0 + lt) * k0 + j
        ra.k_il   = k_il;
        ra.lsel   = a.lsel;
        ra.rot_in = rot_in;
        ra.mode   = 1;
        Q4_LAUNCH(q4g_fitq_rot_in_entry, dim3((unsigned) (tn * k_il), (unsigned) rot_by, 1u), nt,
                  q4k_fitq_rot_lds(rot_in), s, ra);
        q4g_fitq_check_err("fitq_moe_down_rot");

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
        Q4_LAUNCH(q4g_fitq_moe_mat_entry, dim3((unsigned) n_blocks, (unsigned) (tn * k_il), 1u), nt,
                  q4k_fitq_mm_lds(1, blk_rows), s, ma);
        q4g_fitq_check_err("fitq_moe_down_mat");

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
        const unsigned cgx = (unsigned) ((E + q4k_fitq_nt - 1) / q4k_fitq_nt);
        Q4_LAUNCH(q4g_fitq_moe_down_comb_entry, dim3(cgx, (unsigned) tn, 1u), nt, 0, s, pa);
        q4g_fitq_check_err("fitq_moe_down_comb");
    }
}

void q4g_fitq_check() {
    q4g_check_kernel(&q4g_fitq_rot_in_entry, q4k_fitq_nt, "q4g_fitq_rot_in");
    q4g_check_kernel(&q4g_fitq_mm_canon_entry<1>, q4k_fitq_nt, "q4g_fitq_mm_canon<1>");
    q4g_check_kernel(&q4g_fitq_mm_canon_entry<2>, q4k_fitq_nt, "q4g_fitq_mm_canon<2>");
    q4g_check_kernel(&q4g_fitq_mm_canon_entry<4>, q4k_fitq_nt, "q4g_fitq_mm_canon<4>");
    q4g_check_kernel(&q4g_fitq_mm_canon_entry<8>, q4k_fitq_nt, "q4g_fitq_mm_canon<8>");
    q4g_check_kernel(&q4g_fitq_moe_mat_entry, q4k_fitq_nt, "q4g_fitq_moe_mat");
    q4g_check_kernel(&q4g_fitq_moe_swiglu_entry, q4k_fitq_nt, "q4g_fitq_moe_swiglu");
    q4g_check_kernel(&q4g_fitq_moe_down_comb_entry, q4k_fitq_nt, "q4g_fitq_moe_down_comb");
}
