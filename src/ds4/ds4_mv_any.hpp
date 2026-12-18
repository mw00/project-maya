// src/ds4/ds4_mv_any.hpp - dispatch a GEMV batch between the dense (GGUF) and EXL3 kernels.
//
// Shared by src/ds4/ds4_model.cu and tests/ds4_mv_any_test.cpp (CPU-only, no GPU headers).
#pragma once

namespace maya::ds4 {

/// Run j[0..n) split by matrix format: jobs with fmt != 0 (GGUF / dense) go to dense_mv, jobs with fmt == 0 (EXL3)
/// go to exl3_mv, each callback once with its jobs in their original order.  Homogeneous batches pass j through
/// directly without copying.  pre reaches dense_mv only (gg::mv's q8_round input; x3::mv reads the f32 input).  An
/// empty group is not called; an empty or oversized batch, or a failed launch, returns false.
template <int kMax, class Job, class Pre, class DenseMv, class Exl3Mv>
bool mv_any_dispatch(const Job* j, int n, const Pre* pre, DenseMv&& dense_mv, Exl3Mv&& exl3_mv) {
    if (n <= 0 || n > kMax) return false;
    int nd = 0, ne = 0;
    for (int i = 0; i < n; ++i) {
        if (j[i].m->fmt != 0) ++nd;
        else ++ne;
    }
    if (ne == 0) return dense_mv(j, n, pre);
    if (nd == 0) return exl3_mv(j, n);
    Job dense[kMax], exl3[kMax];
    int id = 0, ie = 0;
    for (int i = 0; i < n; ++i) {
        if (j[i].m->fmt != 0) dense[id++] = j[i];
        else exl3[ie++] = j[i];
    }
    if (!dense_mv(dense, id, pre)) return false;
    if (!exl3_mv(exl3, ie)) return false;
    return true;
}

}  // namespace maya::ds4
