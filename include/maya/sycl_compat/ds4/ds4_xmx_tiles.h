// maya-ds4 on Intel Xe2 (Arc Pro B70): a prompt chunk's routed experts of 17 to 63 rows (ds4_iq.cu's set_kernel, "the
// tiles"), the same arithmetic in another shape.  set_kernel: a 256-thread block an expert's rows (up to 64, the rows
// past the expert's padded with zeros) x 64 outputs, the weights dequantised into shared memory, every output the F32
// chain fmaf(x[k], w[k], acc) for k = 0 .. K-1 in order.  Here: a sub-group of 16 lanes owns 16 outputs (gate / up:
// one a lane; down: 32, two a lane), the weights decoded by each lane for its own outputs, in registers, x 16 rows
// (each lane holding x[r][32 kb + lane] and [32 kb + 16 + lane], every x value handed to all lanes by
// select_from_group); the same chain in the same order, the
// same weights (the caller's decoder: deq8), the same epilogue (the caller's): the same bits.  A work-group NSG
// sub-groups of the same expert and rows, the codebook once in local memory.  No XMX: the name is the lane's.
// DS4_XMX_TILES=0: off (set_kernel as before, the same bits); default on.
// Wiring, Intel only and no line of src/ds4 moved: tools/intel_src_pass.py's LINE_PATCH puts this header's include on
// a comment line of ds4_iq.cu's head and DS4_XMX_TILES_TRY in front of launch_set's set_kernel launches.
#pragma once
#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstdlib>

namespace maya::sycl_compat::ds4 {

inline int xmx_tiles_mode() {
    static const int m = [] {
        const char* e = std::getenv("DS4_XMX_TILES");
        return e == nullptr ? 1 : std::atoi(e);
    }();
    return m;
}

struct TilesArgs {
    const uint8_t* wbase;   // expert e's blob at wbase + e stride
    size_t stride;
    size_t tr0, tr1;        // gate (or down) and up matrices in the blob
    size_t rb;              // a weight row's bytes (K values)
    const int* bounds;      // the set's row bounds (device), minus row0
    int row0, n_exp, skip_le, skip_ge;
    int K, ncols;           // the product's K and its outputs a row
    const float* xf;        // gate / up: F32 rows idx[r] of ldx
    const int* idx;
    const uint16_t* xh;     // down: FP16 rows r of ldx
    size_t ldx;
    uint16_t* h;            // gate / up out: FP16 h[r ldo + c]
    float* y;               // down out: F32 y[r ldo + c]
    size_t ldo;
};

constexpr int kTilesNSG = 8;

// grid (n_exp, ceil(max_rows / R), ncols / (16 CPL NSG)): a sub-group R rows x 16 CPL outputs (lane l: outputs
// 16 q + l, q < CPL).  Tab(): the codebook's TAB words (device); Dec(row, kb, p, tab, float w[8]): values 8p..8p+7 of
// sub-block kb of a weight row; Epi(g, u) -> FP16 bits (gate / up)
template <bool GU, int TAB, int R, int CPL, class Tab, class Dec, class Epi>
inline void tiles_launch(sycl::queue& q, const TilesArgs& a, int max_rows, Tab tabf, Dec dec, Epi epi) {
    constexpr int SG = 16, NSG = kTilesNSG;
    const size_t ngrp = (size_t) ((max_rows + R - 1) / R), ncb = (size_t) (a.ncols / (SG * CPL * NSG));
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> tab(sycl::range<1>(TAB > 0 ? TAB : 1), h);
        h.parallel_for(sycl::nd_range<3>({(size_t) a.n_exp, ngrp, ncb * SG * NSG}, {1, 1, (size_t) SG * NSG}),
                       [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const int e = (int) it.get_group(0), grp = (int) it.get_group(1), cb = (int) it.get_group(2);
            const int lo = a.bounds[e] - a.row0, hi = a.bounds[e + 1] - a.row0;
            const int r0 = lo + grp * R;
            if (r0 >= hi || hi - lo <= a.skip_le) return;   // (uniform over the work-group)
            if (a.skip_ge > 0 && hi - lo >= a.skip_ge) return;
            const int nr = sycl::min(R, hi - r0);
            const int tid = (int) it.get_local_id(2);
            uint32_t* tb = &tab[0];
            const uint32_t* ts = tabf();
            for (int i = tid; i < TAB; i += SG * NSG) tb[i] = ts[i];
            sycl::group_barrier(it.get_group());
            auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id(), sgi = (int) sg.get_group_linear_id();
            const int c0 = (cb * NSG + sgi) * SG * CPL + lane;
            const uint8_t* blob = a.wbase + (size_t) e * a.stride;
            const uint8_t* w0[CPL];
            const uint8_t* w1[CPL];
#pragma unroll
            for (int qq = 0; qq < CPL; ++qq) {
                w0[qq] = blob + a.tr0 + (size_t) (c0 + 16 * qq) * a.rb;
                w1[qq] = blob + a.tr1 + (size_t) (c0 + 16 * qq) * a.rb;
            }
            size_t src[R];
#pragma unroll
            for (int r = 0; r < R; ++r)
                src[r] = r < nr ? (size_t) (GU ? a.idx[r0 + r] : r0 + r) * a.ldx : (size_t) 0;
            float ag[CPL][R], au[CPL][GU ? R : 1];
#pragma unroll
            for (int qq = 0; qq < CPL; ++qq)
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    ag[qq][r] = 0.0f;
                    if constexpr (GU) au[qq][r] = 0.0f;
                }
            for (int kb = 0; kb < a.K / 32; ++kb) {
                float xa[R], xb[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const size_t at = src[r] + (size_t) kb * 32 + lane;
                    if (r < nr) {
                        if constexpr (GU) {
                            xa[r] = a.xf[at];
                            xb[r] = a.xf[at + 16];
                        } else {
                            xa[r] = (float) sycl::bit_cast<sycl::half>(a.xh[at]);
                            xb[r] = (float) sycl::bit_cast<sycl::half>(a.xh[at + 16]);
                        }
                    } else {
                        xa[r] = xb[r] = 0.0f;
                    }
                }
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float wg[CPL][8], wu[CPL][8];
#pragma unroll
                    for (int qq = 0; qq < CPL; ++qq) {
                        dec(w0[qq], kb, p, tb, wg[qq]);
                        if constexpr (GU) dec(w1[qq], kb, p, tb, wu[qq]);
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const float xv = sycl::select_from_group(sg, p < 2 ? xa[r] : xb[r], (p & 1) * 8 + j);
#pragma unroll
                            for (int qq = 0; qq < CPL; ++qq) {
                                ag[qq][r] = sycl::fma(xv, wg[qq][j], ag[qq][r]);
                                if constexpr (GU) au[qq][r] = sycl::fma(xv, wu[qq][j], au[qq][r]);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r)
                if (r < nr) {
#pragma unroll
                    for (int qq = 0; qq < CPL; ++qq) {
                        const size_t o = (size_t) (r0 + r) * a.ldo + c0 + 16 * qq;
                        if constexpr (GU) a.h[o] = epi(ag[qq][r], au[qq][r]);
                        else a.y[o] = ag[qq][r];
                    }
                }
        });
    });
}

// launch_set's: ds4_iq.cu's SetArgs a (gate / up: GU) - IQ1_S, EPI 0, more than 16 rows: here; true when it ran
template <bool ON, bool GU, int TAB, class A, class Tab, class Dec, class Epi>
inline bool tiles_set(sycl::queue& q, const A& a, size_t rb, Tab tabf, Dec dec, Epi epi) {
    if constexpr (ON) {
        const int ncols = GU ? a.n_ff : a.n_embd;
        const int mode = xmx_tiles_mode();
        if (mode == 0 || a.max_rows <= 16 || ncols % (16 * (GU ? 1 : 2) * kTilesNSG) != 0) return false;
        TilesArgs t{};
        t.wbase = a.wbase;
        t.stride = a.stride;
        t.tr0 = a.tr[GU ? 0 : 2];
        t.tr1 = a.tr[1];
        t.rb = rb;
        t.bounds = a.bounds;
        t.row0 = a.row0;
        t.n_exp = a.n_exp;
        t.skip_le = a.skip_le;
        t.skip_ge = a.skip_ge;
        t.K = GU ? a.n_embd : a.n_ff;
        t.ncols = ncols;
        t.xf = a.xf;
        t.idx = a.idx;
        t.xh = a.xh;
        t.ldx = (size_t) a.ldx;
        t.h = a.h;
        t.y = a.y;
        t.ldo = (size_t) a.ldo;
        // (measured, one B70, the l0 / l10 routes: gate / up 16 rows x 1 output a lane, down 16 x 2 - 6.6-7.6 / 6.8 us a
        //  pick; down 1 a lane 8.3 / 7.2; 8 rows 9.7 / 8.8; 2 a lane for the gate / up spills, 65.6 / 62.6; 256
        //  registers, 2 or 4 a lane or 32 rows, 7.3-8.9 / 6.9-7.7)
        if constexpr (GU) tiles_launch<GU, TAB, 16, 1>(q, t, a.max_rows, tabf, dec, epi);
        else tiles_launch<GU, TAB, 16, 2>(q, t, a.max_rows, tabf, dec, epi);
        return true;
    } else {
        return false;
    }
}

}  // namespace maya::sycl_compat::ds4

// (one line of the Intel copy of ds4_iq.cu's launch_set, T / GU / EPI / a / s its own)
#define DS4_XMX_TILES_TRY()                                                                                            \
    ::maya::sycl_compat::ds4::tiles_set<T == kIQ1_S && EPI == 0, GU, Ty<T>::TAB>(                                      \
        ::maya::sycl_compat::queue_of(s), a, row_bytes_t<T>(GU ? a.n_embd : a.n_ff), [] { return (const uint32_t*) iq1s_grid_gpu; },         \
        [](const uint8_t* r, int kb, int p, const uint32_t* t, float* w) { deq8<T>(r, kb, p, t, w); },                 \
        [l = a.limit](float g, float u) { return __half_as_ushort(__float2half_rn(act_out<0>(g, u, l))); })
