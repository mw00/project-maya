// include/maya/kernels/qsa_ext_attn.hpp - Clean-room MIT QSA KVarN + Precision Tail attention declarations.
//
// SPDX-License-Identifier: MIT
//
// Dual-basis partition contract across all 4 extended KV modes (Qwen 3.8: n_head=24, n_head_kv=2, G=12, HD=256):
//   - KVarN (is_kvarn != 0):
//       read_cut = min(kv_ext_kvarn_cutoff(q_pos, pt_tail), 128 * sealed_groups)
//       p <  read_cut: sealed token-major KVarN tile (group = p / 128, tok = p % 128), 2x128-pt slice WHT basis.
//       p >= read_cut: exact unrotated FP16 ring at p % ring_cap.
//       Epilogue: inverse 2x128-pt slice WHT on acc_rot once, then (acc_rot + acc_exact) / l.
//   - q4_0 + PT (std_mode == Q4_0):
//       read_cut = kv_ext_std_cutoff(q_pos, pt_tail)
//       p <  read_cut: q4_0 body pool (256-pt FWHT rotated K and V).
//       p >= read_cut: exact unrotated FP16 ring at p % ring_cap.
//       Epilogue: inverse 256-pt FWHT on acc_rot once, then (acc_rot + acc_exact) / l.
//   - k8v4 + PT (std_mode == K8V4):
//       read_cut = kv_ext_std_cutoff(q_pos, pt_tail)
//       p <  read_cut: unrotated int8 K and 256-pt FWHT rotated q4_0 V.
//       p >= read_cut: exact unrotated FP16 ring at p % ring_cap.
//       Epilogue: inverse 256-pt FWHT on acc_rot once, then (acc_rot + acc_exact) / l.
//   - int8 + PT (std_mode == Int8):
//       read_cut = kv_ext_std_cutoff(q_pos, pt_tail)
//       p <  read_cut: unrotated int8 body pool.
//       p >= read_cut: exact unrotated FP16 ring at p % ring_cap.
//       No WHT required.
//
// Every visible selected cell p contributes exactly once to a single online softmax (m, l).
// Empty selections or empty partitions output 0 (never NaN).
#pragma once

#include "maya/kernels/kv_ext.hpp"
#include "maya/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace maya::kernels {

/// Scratch floats per query required by qsa_ext_decode_attn_step / qsa_ext_decode_attn_batch.
uint64_t qsa_ext_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s);

/// Graph-capturable single-token decode attention over KVarN or standard+PT pools.
/// Reads pos = step[kStepPos], n_ids = step[kStepWidth], and (for KVarN) sealed_groups = ext_state->sealed_groups
/// directly from device memory.
void qsa_ext_decode_attn_step(const float* q, const QsaAttnPools& pools,
                              const KvExtDesc& ext, const KvExtState* ext_state,
                              const int32_t* ids, const int32_t* step,
                              int64_t cap, const QsaShapes& s,
                              float* scratch, float* attn, void* stream);

/// Batched decode/verify attention (`n_q >= 1`). Reads each query's pos and n_ids from
/// `steps[qi * kStepCount + {kStepPos, kStepWidth}]` and (for KVarN) `sealed_groups` from `ext_state`.
/// Scratch must hold at least `n_q * qsa_ext_decode_attn_scratch_floats(cap, s)` floats.
void qsa_ext_decode_attn_batch(const float* q, const QsaAttnPools& pools,
                               const KvExtDesc& ext, const KvExtState* ext_state,
                               const int32_t* ids, const int32_t* steps,
                               int64_t cap, const QsaShapes& s,
                               float* scratch, float* attn, int64_t n_q, void* stream);

/// SM80+ Tensor Core (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`) tiled prompt attention for
/// both KVarN (compiled pairs) and standard+PT (`int8+PT`, `k8v4+PT`, `q4_0+PT`).
/// Returns `false` (without launching) on `< sm_80`, HIP, SYCL, unsupported geometry, or uncompiled KVarN pair
/// so callers fall back to `qsa_ext_decode_attn_batch`.
bool qsa_ext_prompt_attn_batch(const float* q, const QsaAttnPools& pools,
                               const KvExtDesc& ext, const KvExtState* ext_state,
                               const int32_t* ids, const int32_t* steps,
                               int64_t cap, const QsaShapes& s,
                               float* attn, int64_t n_q, void* stream);

}  // namespace maya::kernels
