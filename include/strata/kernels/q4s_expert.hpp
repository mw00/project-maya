// include/strata/kernels/q4s_expert.hpp - Q4S (.strata v1.1/v1.2 per-expert S_K + FWHT-128 float activation)
// GPU kernels for CUDA (sm_60..sm_121) and HIP wave32 (gfx1030..gfx1201, gfx1151).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// Initialize device-side Q4S lookup tables (E8P 256x8 codebook + S1.5 243x5 trit table)
/// on `device` (< 0 = current device). Safe to call multiple times; MUST be called once
/// before any CUDA/HIP graph capture that includes Q4S kernels.
bool q4s_init(int device = -1);

/// Scratch bytes needed by `q4s_expert_grouped` for `cap_entries` routed entries and `n_ff` width:
/// [gu_scratch: cap_entries * 2 * n_ff floats (256-B aligned) | act_scratch: cap_entries * n_ff floats (256-B aligned)].
size_t q4s_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff) noexcept;

/// y = FWHT128(x) per 128-float block, for M rows of K floats (K % 128 == 0).
/// In-place (x == y) is safe. 0-ULP bit-identical to strata::q4lite::cpu::fwht128.
void q4s_fwht128(const float* x, float* y, int M, int K, void* stream);

/// Decode / Verify grouped Q4S routed experts (100% CUDA Graph and HIP Graph capturable).
/// Matches `native_expert_grouped`'s group interface:
///   - `grp_ptr[g]` (device array of device pointers): Q4sBlobHeader (256 B) + Section 4 body; nullptr skipped.
///   - `grp_start[g]..grp_start[g+1]` (device): entry range for group g.
///   - `n_groups_dev` (device pointer to int32 group count, or nullptr to use `cap_groups`).
///   - `ent_dst[e]` (device, or nullptr for identity `e`): output row index in `out_f32`.
///   - `ent_tok[e]` (device): input token index in `xr_f32` (already FWHT-128 rotated).
///   - `gu_scratch`: `[cap_entries, 2 * n_ff]` floats (device).
///   - `act_scratch`: `[cap_entries, n_ff]` floats (device).
///   - `out_f32`: `[..., n_embd]` floats (device).
///   - `grid_groups`: optional grid.y cap (0 = cap_groups).
/// 0-ULP bit-identical to `strata::q4lite::cpu::expert_forward` across all 8 S_K codes (1..8),
/// with S_xd present (`kQ4sFlagHasSxd`) or absent (MTP.strata, `sxd_off < 0`).
void q4s_expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups_dev,
                        const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                        const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
                        int n_embd, int n_ff, void* stream, int64_t grid_groups = 0);

/// Convenience overload taking a single `scratch` buffer sized by `q4s_expert_scratch_bytes(cap_entries, n_ff)`.
void q4s_expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups_dev,
                        const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                        const float* xr_f32, void* scratch, float* out_f32,
                        int n_embd, int n_ff, void* stream, int64_t grid_groups = 0);

/// Prepare FWHT-rotated input `xr_f32` [n_tok, n_embd] for Tensor-Core prefill (call once per layer
/// before a sequence of `q4s_prefill_grouped(..., prep_x = false)` calls on the same layer's groups).
/// No-op on HIP / pre-Volta / STRATA_Q4S_EXACT=1.
void q4s_prefill_prep_x(const float* xr_f32, int n_tok, int n_embd, void* stream);

/// Fast grouped Q4S prompt path for prefill.cpp (CUDA sm_70+ FP16 hi+lo exact-integer Tensor Cores
/// for n_entries >= 32 and codes {1,3,4,5,6,7,8}; seamless 0-ULP scalar tile-grouped fallback for
/// code 2 S2_K, n_entries < 32, pre-Volta sm_60, HIP wave32, or STRATA_Q4S_EXACT=1).
///   - `grp_ptr` / `grp_start`: DEVICE pointers (length `n_groups` and `n_groups + 1`).
///   - `ent_tok`: DEVICE pointer `[n_entries]` token indices into `xr_f32` (`0 <= ent_tok[e] < n_tok`).
///   - `ent_dst`: DEVICE pointer `[n_entries]` output row indices into `out_f32` (or nullptr for identity `0..n_entries-1`).
///   - `gu_scratch`: `[n_entries, 2 * n_ff]` floats (device).
///   - `act_scratch`: `[n_entries, n_ff]` floats (device).
///   - `gu_code_mask` / `dn_code_mask`: optional bitmask of `(1u << code)` present in this batch (0 = all codes).
///   - `prep_x`: true to split `xr_f32` `[n_tok, n_embd]` here; false if `q4s_prefill_prep_x` was already called for this layer.
///   - `force_exact`: true to force the 0-ULP scalar tiled path (also controlled by `STRATA_Q4S_EXACT=1`).
void q4s_prefill_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* ent_dst, const int32_t* ent_tok,
                         int n_groups, int n_entries, int n_tok,
                         const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
                         int n_embd, int n_ff, void* stream,
                         uint32_t gu_code_mask = 0, uint32_t dn_code_mask = 0,
                         bool prep_x = true, bool force_exact = false);

/// Host-table variant of `q4s_prefill_grouped` for prefill.cpp: uploads `host_grp_ptr[n_groups]` and
/// `host_grp_start[n_groups + 1]` on `stream` without copy-engine stalls (using a mapped host ring)
/// and launches `q4s_prefill_grouped`.
void q4s_prefill_grouped_host(const uint64_t* host_grp_ptr, const int32_t* host_grp_start,
                              const int32_t* ent_dst, const int32_t* ent_tok,
                              int n_groups, int n_entries, int n_tok,
                              const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
                              int n_embd, int n_ff, void* stream,
                              uint32_t gu_code_mask = 0, uint32_t dn_code_mask = 0,
                              bool prep_x = true, bool force_exact = false);

/// Returns true if the current device supports the CUDA sm_70+ Tensor-Core prefill path.
bool q4s_prefill_tc_available(int device = -1);

}  // namespace strata::kernels
