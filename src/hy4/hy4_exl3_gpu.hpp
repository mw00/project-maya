// src/hy4/hy4_exl3_gpu.hpp - a layer's routed experts in EXL3 form on the GPU, by the shared EXL3 kernels
// (maya/kernels/exl3.hpp) between maya-hy4's own grouping and sums.  The engine and tests/hy4_exl3_gpu_test.cu call the
// same functions.  NVIDIA only so far.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "hy4_exl3_pack.hpp"
#include "hy4_kernels.cuh"
#include "maya/kernels/exl3.hpp"

namespace hy4 {

inline maya::kernels::exl3::ExpertLayout exl3_layout(const Exl3Layer& x) {
    maya::kernels::exl3::ExpertLayout o;
    for (int r = 0; r < 3; ++r) {
        o.suh[r] = x.suh[r];
        o.svh[r] = x.svh[r];
        o.trellis[r] = x.trellis[r];
        o.k2[r] = x.k2;
    }
    o.cb = x.cb;
    return o;
}

/// A window's experts (T <= k::kMaxWin tokens): part [T 16][n_in] = every pick's output, entry t 16 + j for token t's pick j
/// (picks without a slot: not written, their w set to 0).  The kernels take 8 picks a row, a token has up to 16: it goes in
/// as two rows, so that entry t 16 + j is pick j % 8 of row 2 t + j / 8 - group_experts' numbering, and moe_sum's.
/// grp_*, n_groups: group_experts' tables; x2 [2 T][n_in]; h [T 16][n_out]: scratch on the device
struct Exl3Window {
    const uint8_t* experts = nullptr;
    size_t blob = 0;
    const int* ids = nullptr;
    const int* slot = nullptr;
    float* w = nullptr;
    const float* x = nullptr;   // [T][n_in]
    int T = 0, n_used = 0, n_exp = 0;
    float limit = 0.0f;
    unsigned long long* grp_ptr = nullptr;
    int *grp_start = nullptr, *grp_ent = nullptr, *n_groups = nullptr;
    float *x2 = nullptr, *h = nullptr, *part = nullptr;
};
inline bool exl3_window(const Exl3Layer& l, const Exl3Window& q, cudaStream_t s) {
    namespace x3 = maya::kernels::exl3;
    k::group_experts(q.ids, q.T, q.n_used, q.n_exp, q.experts, q.blob, q.grp_ptr, q.grp_start, q.grp_ent, q.n_groups, s, q.slot,
                     q.w, nullptr, nullptr);
    const size_t rb = (size_t) l.n_in * sizeof(float);
    for (int half = 0; half < 2; ++half)
        if (cudaMemcpy2DAsync(q.x2 + (size_t) half * l.n_in, 2 * rb, q.x, rb, rb, (size_t) q.T, cudaMemcpyDeviceToDevice, s) !=
            cudaSuccess)
            return false;
    x3::WinArgs a;
    a.grp_ptr = q.grp_ptr;
    a.grp_start = q.grp_start;
    a.grp_ent = q.grp_ent;
    a.n_groups = q.n_groups;
    a.x = q.x2;
    a.x_stride = (size_t) l.n_in;
    a.h = q.h;
    a.part = q.part;
    a.out = q.part;   // (asked for, not written: do_combine is off, the caller sums)
    a.out_stride = (size_t) l.n_in;
    a.lay = exl3_layout(l);
    a.T = 2 * q.T;
    a.k = 8;
    a.n_embd = l.n_in;
    a.n_ff = l.n_out;
    a.limit = q.limit;
    a.max_groups = std::min(q.n_used * q.T, q.n_exp);
    a.do_combine = false;
    const int before = x3::launch_errors();
    return x3::win_experts(a, s) && x3::launch_errors() == before;
}

/// A prompt chunk's experts in n_exp slots from wbase on: moe_sort's rows (bounds, tok) of x [T][n_in] -> y, a row each, in
/// the sort's order.  max_rows: the most rows one of them has; h16: [rows][n_out], scratch
inline bool exl3_sets(const Exl3Layer& l, const uint8_t* wbase, size_t blob, int n_exp, const int* bounds, const int* tok,
                      int max_rows, float limit, const float* x, uint16_t* h16, float* y, cudaStream_t s) {
    namespace x3 = maya::kernels::exl3;
    x3::SetArgs a;
    a.wbase = wbase;
    a.stride = blob;
    a.lay = exl3_layout(l);
    a.n_exp = n_exp;
    a.bounds = bounds;
    a.max_rows = max_rows;
    a.n_embd = l.n_in;
    a.n_ff = l.n_out;
    a.limit = limit;
    const int before = x3::launch_errors();
    x3::set_gate_up(a, x, l.n_in, tok, h16, l.n_out, s);
    x3::set_down(a, h16, l.n_out, y, l.n_in, s);
    return x3::launch_errors() == before;
}

}  // namespace hy4
