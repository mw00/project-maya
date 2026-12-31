// Project Maya - Maya-Core
//
// q4a_mm.h - the argument structs of the kernels that read weights (docs/maya-core/GPU_DESIGN.md 3.3, 4.1, 4.2):
//   q4_wdesc    one weight as the kernels see it: a 2-D view of GGUF blocks on a device, or a table of experts;
//   q4a_mm      the GEMV / GEMM arguments (4.2, 4.3; fixed: G3 and G4 build on it, it only grows at the end);
//   q4a_decode  the test launcher q4k_decode_rows (4.1): whole rows decoded to FP32.
// Plain structs (pointers, integers, floats), passed by value as kernel arguments (SYCL captures, CUDA / HIP kernel
// parameters). This header has no device code and includes no vendor header: the host compiler (q4_dev_weights.cpp,
// in q4_core) and every GPU compiler read it.
//
// Weights are the bytes of the GGUF file, uploaded unchanged (design decision D3): a row of n_in values of `type` is
// q4::row_bytes(type, n_in) bytes, row r of expert e starts at data + e * expert_stride + r * row_bytes. Offsets are
// 64-bit everywhere (a 3-D expert tensor of the real model is 151 MB, the PLE table 11.5 GB).
//
// Q4_WTYPES(X) lists the weight types the device decoders read (gpu/q4k_decode.h), in the order of the design's 3.4
// with IQ1_M and IQ1_S added after the other IQ2/IQ3 types (the 1.6- and 1.8-bit "UD" files of the real model use
// them). X(name) receives the q4_gguf.h type name without its T_ prefix; a launcher expands it into the cases of
// its switch over the type:
//   #define Q4_CASE(T) case q4::T_##T: k = &my_entry<256, q4::T_##T>; break;
//   switch (a.w.type) { Q4_WTYPES(Q4_CASE) default: ...refuse... }

#pragma once

#include <cstdint>

#define Q4_WTYPES(X)                                                                                                  \
    X(Q4_K) X(Q5_K) X(Q6_K) X(Q8_0) X(IQ4_XS) X(IQ3_S) X(IQ3_XXS) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ1_M) X(IQ1_S)  \
    X(BF16) X(F16) X(F32) X(MXFP4) X(Q4_0) X(Q4_1) X(Q5_0) X(Q5_1) X(Q2_K) X(Q3_K) X(IQ4_NL) X(F8_E4M3) X(NVFP4)   \
    X(Q2_0)

// Per-slice device metadata for FITQ 1.0 matrices (both 2-D and 3-D routed experts). Plain POD struct read by host and
// every GPU compiler with zero vendor headers. All byte offsets are relative to the slice's contiguous span base
// pointer (w.data for a 2-D weight, w.experts[e] for a 3-D routed expert).
struct q4_fitq_slice_desc {
    const uint32_t * in_signs      = nullptr;     // device pointer [ceil(n_in/32)], nullptr iff rot_in == 1
    const int32_t *  rows_map      = nullptr;     // device pointer [n_out/row_block], nullptr if identity
    const int32_t *  in_perm       = nullptr;     // device pointer [n_in], nullptr if identity
    uint64_t         off_streams   = 0;           // byte offset of packed streams or plain8 u8 inside slice span
    uint64_t         off_s_row     = 0;           // byte offset of fp16 s_row[raw_n_out] inside slice span
    uint64_t         off_out_signs = UINT64_MAX;  // byte offset of u32 out_signs inside slice span (UINT64_MAX: none)
    float            unit          = 1.0f;        // record unit (1.0f for plain8)
    int32_t          centre256     = 32768;       // code centre * 256 (32768 for plain8)
    int32_t          rot_in        = 1;           // power of 2 dividing n_in (1..4096)
    int32_t          rot_out       = 1;           // power of 2 dividing n_out (1..128)
    int32_t          raw_n_out     = 0;           // stored output rows in the underlying FITQ record
    int32_t          row_block     = 0;           // rows_map block size (0 if rows_map == nullptr)
    int8_t           code          = -1;          // -1 = plain8, 0..6 = t2..t6
    uint8_t          shared_in     = 0;           // 1 when all slices of a 3-D expert tensor share in_signs & rot_in
    uint8_t          repacked      = 0;           // 1 when stream payload is repacked in warp-tile IMMA order [N/128][K/64][W/4][32][u4]
    uint8_t          pad_          = 0;
};

// One weight on a device: n_out rows of n_in values of `type`, in the GGUF block layout. A 2-D weight has
// expert_stride == 0 and experts == nullptr; a 3-D expert tensor [n_expert][n_out][n_in] has its expert e at
// data + e * expert_stride when every expert is resident, else at experts[e] (a device table filled by the expert
// tiers of the design's 6.2; nullptr: expert e is not on this device and its rows come from the CPU lane).
// For T_FITQ (0x120), `fitq` points to device q4_fitq_slice_desc[1] (2-D) or [n_expert] (3-D, variable-span experts
// addressed through `experts[e]`).
struct q4_wdesc {
    const uint8_t *            data          = nullptr;  // row 0 (2-D), or expert 0 when expert_stride != 0
    const uint8_t * const *    experts       = nullptr;  // expert tiers: device table [n_expert], nullptr = not resident
    uint64_t                   row_bytes     = 0;        // q4::row_bytes(type, n_in)
    uint64_t                   expert_stride = 0;        // bytes between experts of a 3-D tensor
    uint32_t                   type          = 0;        // ggml type id (q4_gguf.h T_*)
    int32_t                    n_in = 0, n_out = 0;      // values per row, rows
    float                      scale = 1.0f;             // F8_E4M3 per-tensor scale, applied after the dot
    const q4_fitq_slice_desc * fitq           = nullptr;  // T_FITQ only: device slice descriptor(s)
    int32_t                    fitq_rot_in    = 1;        // T_FITQ host-readable rot_in (power of 2)
    int32_t                    fitq_rot_out   = 1;        // T_FITQ host-readable rot_out (power of 2)
    uint8_t                    fitq_shared_in = 0;        // T_FITQ 3-D: 1 if all slices share in_signs & rot_in
    uint8_t                    fitq_code_mask = 0;        // T_FITQ bitmask of present codes: bit (code + 1) for code in [-1..6]
    int8_t                     fitq_dom_code  = -2;       // T_FITQ most frequent slice code ([-1..6]), or -2 if unset
    uint8_t                    fitq_repacked  = 0;        // T_FITQ 1 when all resident slices are warp-tile IMMA repacked
};

// q4a_mm::epi, the epilogue of a GEMV / GEMM (4.2): what is stored for the dot product v of row r, column t
enum : int32_t {
    q4_epi_none          = 0,  // y = v
    q4_epi_scale         = 1,  // y = v * alpha
    q4_epi_col           = 2,  // y = v * col_scale[t] (the shared expert's sigmoid gate)
    q4_epi_scale_silu_lo = 3,  // rows < n_lo: y = silu(v * alpha); rows >= n_lo: v * alpha, into y2 when it is set
    q4_epi_bf16          = 4,  // y stored as compact BF16 (uint16_t*) [T][ldy] (fast-mode MoE intermediates only)
    q4_epi_hc_combine    = 5,  // HIP-only fused HC combine: y=res[T][4*E], ldy=4*E, col_scale=inj[T][4], n_lo=E
};

// GEMV (T = 1 to 8, gpu/q4k_gemv.h) and GEMM (T > 8, gpu/q4k_gemm.h): y[t][r] = epilogue(row r of w . x[t]).
struct q4a_mm {
    q4_wdesc      w;
    const float * x;  int32_t ldx;      // [T][ldx] activations
    float *       y;  int32_t ldy;      // [T][ldy]
    int32_t       T;                    // columns
    float         alpha = 1.0f;         // epilogue scale (1/hc for the HC down projection)
    int32_t       epi = 0;              // q4_epi_none, q4_epi_scale (v*alpha), q4_epi_col (v*col_scale[t]),
                                        // q4_epi_scale_silu_lo (rows < n_lo: silu(v*alpha), others v*alpha)
    int32_t       n_lo = 0;             //   the split row of q4_epi_scale_silu_lo
    float *       y2 = nullptr;  int32_t ldy2 = 0;  // rows >= n_lo go here (the HC inject), when set
    const float * col_scale = nullptr;  // q4_epi_col: y = v*col_scale[t] (the shared expert's sigmoid gate)
    const int32_t * cols = nullptr;     // gather/scatter: column t reads x row cols[t] and writes y row cols[t]
    const int32_t * tiles = nullptr;    // grouped GEMM (4.7): [n_tiles][3] = expert, first column, columns (<= 64)
    int32_t       n_tiles = 0;
    // The activation columns' power-of-two scales, one per column, when the caller has already computed them (the AMD
    // prompt bodies' fast path): csx[t] scales column t of x (the column q4k_mm_col gives, the one the fast GEMV's
    // quantisation would use) so that its values fit an F16. A null pointer leaves each body computing its own.
    float * csx = nullptr;
    // Mandatory positive upper bound on expert id e in [0, max_experts) whenever tiles != nullptr.
    int32_t max_experts = 0;
    // Optional upper bound on gathered physical slot index cols[t] in [0, max_slots) when tiles != nullptr and
    // sparse k_il < k0 causes cols[t] to exceed active packed column count T (0 defaults to T).
    int32_t max_slots = 0;
};

// The test launcher of the decoders (4.1): q4k_decode_rows decodes rows row0 .. row0 + n_rows - 1 of the experts
// expert0 .. expert0 + n_experts - 1 of w into FP32, one work-group of 64 threads per (row, expert): grid
// (n_rows, n_experts, 1). Output row (k, r) (the k-th expert of the launch, its r-th row) is
// y[(k * n_rows + r) * ldy ...], n_in floats. Each thread decodes segments of `seg` consecutive values with
// q4d<TYPE>::run<seg> (seg 1, 2, 4, 8, 16 or 32; 0 takes q4_seg_len(n_in), the segment length of the canonical
// GEMV); the last segment of an element-type row whose length seg does not divide is decoded one value at a time.
// The rows of an expert that is not resident (experts[e] == nullptr) are left unwritten.
// q4_dev_ops::decode_rows (q4_dev.h) takes a q4a_mm instead and reads only w, y, ldy and T: every row of w, for the
// experts 0 .. T - 1 of a 3-D weight (T <= 1: one), at the canonical segment length (q4a_decode_all, gpu/q4k_decode.h).
struct q4a_decode {
    q4_wdesc w;
    float *  y         = nullptr;
    int64_t  ldy       = 0;  // floats from one output row to the next (>= w.n_in)
    int32_t  row0      = 0;
    int32_t  n_rows    = 0;
    int32_t  expert0   = 0;
    int32_t  n_experts = 1;
    int32_t  seg       = 0;
};
