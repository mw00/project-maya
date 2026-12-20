// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - nemochonk
//
// EXL3 routed experts on the device (CUDA / HIP): the kernels of gpu/nc_exl3_gpu.cu.  The format is ../nc_exl3.h;
// the signatures follow nc_iq_gpu.h's, with F32 activations (x) in place of its int8 ones.  Expert e's blob is
// table[e] when table is given (null: the pick is skipped) and W + e * expert_stride otherwise.
#pragma once

#include <cstddef>
#include <cstdint>

// Not part of the Intel (SYCL) build: there no EXL3 type is supported and the launchers do not exist.
#if defined(MAYA_USE_SYCL)
#define NC_HAS_EXL3_GPU 0
#else
#define NC_HAS_EXL3_GPU 1
#endif

namespace nc {

#if NC_HAS_EXL3_GPU

// True when (type, n_in, n_out) is an EXL3 expert matrix these kernels take: K 1..8 or 1.5 / 2.5 / 3.5 bits (the mul1
// codebook), both widths multiples of 128 and at most 8192.
bool exl3_gpu_expert_supported(uint32_t type, int64_t n_in, int64_t n_out);

// A token's picks, up with the fused clamped_relu2:
//   y[(t * k + slot) * n_out + r] = clamped_relu2((W_up[ids[t * k + slot]] x[t])[r]),   x: [T][n_in] F32
void exl3_gpu_launch_moe_up(uint32_t type, const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                            int n_in, int n_out, const int32_t * ids, int k, int T, const float * x, float * y,
                            void * stream);

// A token's picks, down times the router weight:
//   slot_out[(t * k + slot) * n_out + r] = wts[t * k + slot] * (W_dn[ids[t * k + slot]] x[t * k + slot])[r],
//   x: [T * k][n_in] F32 (the up's y)
void exl3_gpu_launch_moe_down(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                              uint64_t expert_stride, int n_in, int n_out, const int32_t * ids, const float * wts,
                              int k, int T, const float * x, float * slot_out, void * stream);

// Grouped (moe_group_kernel's CSR over the pairs p = t * k + slot): each distinct expert's weights are read and
// decoded once for up to 8 of its pairs at a time.  The same values as the token launchers', pair by pair.
void exl3_gpu_launch_moe_up_grouped(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                    uint64_t expert_stride, int n_in, int n_out, int k, int T, int max_u,
                                    const int32_t * uniq_eids, const int32_t * exp_off,
                                    const int32_t * sorted_pairs, const int32_t * d_n_uniq, const float * x,
                                    float * y, void * stream);

void exl3_gpu_launch_moe_down_grouped(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                      uint64_t expert_stride, int n_in, int n_out, int k, int T, int max_u,
                                      const int32_t * uniq_eids, const int32_t * exp_off,
                                      const int32_t * sorted_pairs, const int32_t * d_n_uniq, const float * wts,
                                      const float * x, float * slot_out, void * stream);

// The down matrix of a few rows (T <= 8), split: a pick's down matrix is only n_out / 128 blocks, each streaming all
// n_in inputs - too few blocks in flight to fill a card.  Each block's inputs go in ns slices (one block a slice) into
// partial slot rows, part: [T * k][ns][n_out] F32 scratch, which a second kernel adds into slot_out in a fixed order.
// The same values as the launchers above up to the order of the additions.
// exl3_gpu_down_split: the slices to use for `want` (0: not split - fewer than 2 fit, or part_floats is too small).
int exl3_gpu_down_split(int n_in, int n_out, int k, int T, int want, size_t part_floats);
void exl3_gpu_launch_moe_down_split(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                    uint64_t expert_stride, int n_in, int n_out, const int32_t * ids,
                                    const float * wts, int k, int T, const float * x, float * slot_out, float * part,
                                    int ns, void * stream);
void exl3_gpu_launch_moe_down_grouped_split(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                            uint64_t expert_stride, int n_in, int n_out, int k, int T, int max_u,
                                            const int32_t * uniq_eids, const int32_t * exp_off,
                                            const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                            const int32_t * ids, const float * wts, const float * x, float * slot_out,
                                            float * part, int ns, void * stream);

// ---- the dense matrices (a 2-D EXL3 tensor: one blob; pack_exl3.py --dense exl3)

// True when (type, n_in, n_out) is a dense EXL3 matrix these kernels take: K 4..8 bits, both widths multiples of 128.
bool exl3_gpu_dense_supported(uint32_t type, int64_t n_in, int64_t n_out);

// One matrix of a launch: y[t * y_stride + r(o)] = (W x[t * x_stride])[o] for the launch's T rows, through
// clamped_relu2 when relu2; r(o) = row_perm[o] when the blob's outputs are not in the engine's row order (device
// memory, n_out entries), else o.
struct exl3_dense_job {
    uint32_t        type = 0;
    const uint8_t * blob = nullptr;
    int             n_in = 0, n_out = 0;
    const float *   x = nullptr;
    int             x_stride = 0;
    float *         y = nullptr;
    int             y_stride = 0;
    const int32_t * row_perm = nullptr;
    bool            relu2 = false;
};

// The matrices one launch takes (more are launched in turn; so are matrices of different K).
int exl3_gpu_dense_max_jobs();

// At most 8 rows (T) of every job.  want_blocks > 0: a matrix of fewer 128-output blocks has its inputs split until
// it launches about that many, the slices' sums in part ([part_floats] F32 scratch; as far as it goes) and a second
// kernel adding them in a fixed order - the same values up to the order of the additions.  0 / no part: not split.
void exl3_gpu_launch_dense(const exl3_dense_job * jobs, int n_jobs, int T, int want_blocks, float * part,
                           size_t part_floats, void * stream);

// The weight itself as BF16 rows (a prompt batch's GEMM operand): dst_bf16[r(o) * n_in + i] = W[o][i].  n_ob >= 0:
// only the n_ob 128-output blocks from ob0 on, as rows 0 .. 128 n_ob of dst (a matrix without a row_perm).
void exl3_gpu_launch_dense_rows(uint32_t type, const uint8_t * blob, int n_in, int n_out, const int32_t * row_perm,
                                uint16_t * dst_bf16, void * stream, int ob0 = 0, int n_ob = -1);

#else

inline bool exl3_gpu_expert_supported(uint32_t, int64_t, int64_t) { return false; }
inline bool exl3_gpu_dense_supported(uint32_t, int64_t, int64_t) { return false; }

#endif

}  // namespace nc
