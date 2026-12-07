// Project Maya - qwen4moe
//
// q4a_mm.h - the argument structs of the kernels that read weights (docs/qwen4moe/GPU_DESIGN.md 3.3, 4.1, 4.2):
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
    X(BF16) X(F16) X(F32) X(MXFP4) X(Q4_0) X(Q4_1) X(Q5_0) X(Q5_1) X(Q2_K) X(Q3_K) X(IQ4_NL) X(F8_E4M3) X(NVFP4)

struct q4_tp_split;  // below: a matrix whose rows are split over devices (tensor parallel)

// One weight on a device: n_out rows of n_in values of `type`, in the GGUF block layout. A 2-D weight has
// expert_stride == 0 and experts == nullptr; a 3-D expert tensor [n_expert][n_out][n_in] has its expert e at
// data + e * expert_stride when every expert is resident, else at experts[e] (a device table filled by the expert
// tiers of the design's 6.2; nullptr: expert e is not on this device and its rows come from the CPU lane).
struct q4_wdesc {
    const uint8_t *         data          = nullptr;  // row 0 (2-D), or expert 0 when expert_stride != 0
    const uint8_t * const * experts       = nullptr;  // expert tiers: device table [n_expert], nullptr = not resident
    uint64_t                row_bytes     = 0;        // q4::row_bytes(type, n_in)
    uint64_t                expert_stride = 0;        // bytes between experts of a 3-D tensor
    uint32_t                type          = 0;        // ggml type id (q4_gguf.h T_*)
    int32_t                 n_in = 0, n_out = 0;      // values per row, rows
    // the rows a FITQ / EXL3 product's K-split is chosen for: a part of a split matrix (tensor parallel, by rows or
    // by heads) has its whole matrix's, so each row sums in the order one device gives it (0: n_out)
    int32_t                 ks_rows = 0;
    float                   scale = 1.0f;             // F8_E4M3 per-tensor scale, applied after the dot
    // FITQ matrices (type q4::T_FITQ, q4_fitq.h; gpu/q4k_fitq.h): data (or experts[e]) is a record's span - its
    // out_signs, s_row and stream / byte parts - and fq the tensor's descriptor on this view's device (the host view's
    // points at host memory); fq_slice the slice (routed expert) this 2-D view is (expert_view sets it).
    const struct q4_fitq_desc * fq       = nullptr;
    int32_t                     fq_slice = 0;
    // tensor parallel (host memory; the step reads it, never a kernel): the matrix's rows in parts on several devices;
    // this view is then the whole matrix's shape over part 0's bytes
    const struct q4_tp_split *  tp       = nullptr;
    // EXL3 matrices (type T_EXL3_BASE + K, q4_exl3.h; gpu/q4k_exl3.h): the FP16 sign-scale vectors of the input and
    // output Hadamard transforms (expert 0 of a 3-D tensor: experts n_in / n_out values apart) and the codebook.
    // data holds the trellis tiles; row_bytes * n_out is a matrix's trellis.
    const uint16_t *        suh = nullptr;
    const uint16_t *        svh = nullptr;
    int32_t                 cb  = 2;  // 0 3INST, 1 MCG, 2 MUL1
};

// Tensor parallel: rows row0 .. row0 + rows - 1 of a matrix on device dev, as their own matrix there (w: n_out = rows;
// a FITQ part is a record of its own, its row blocks packed in view order). Part 0 is on the layers' device, row0 0.
struct q4_tp_part {
    int32_t  dev  = 0;
    int32_t  row0 = 0, rows = 0;
    q4_wdesc w;
};

struct q4_tp_split {
    int32_t            n_parts = 0;
    const q4_tp_part * parts   = nullptr;
};

// One slice (routed expert) of a FITQ matrix: its record's parameters, parts as offsets into its span.
struct q4_fitq_slice {
    int32_t  code    = -1;    // q4::fitq_codes() index; -1: plain8
    float    unit    = 0.0f;
    int32_t  N = 0, K = 0;    // the record's shape
    int32_t  rot_in  = 1, rot_out = 1;
    uint32_t off_s_row = 0, off_out_signs = 0, off_payload = 0;  // bytes from the span's start (out_signs: rot_out > 1)
    uint64_t span_bytes = 0;
};

// A FITQ matrix on one device (or on the host): its slices, and its small parts kept resident there.
struct q4_fitq_desc {
    const q4_fitq_slice * slices    = nullptr;  // [n_slices] host memory (the launcher reads it)
    int32_t               n_slices  = 0;
    const uint32_t *      in_signs  = nullptr;  // device: [n_signs][K / 32] u32 (rot_in > 1); slice s takes vector
    int32_t               n_signs   = 0;        //   s % n_signs (1: one vector shared by every slice)
    const int32_t *       rows_map  = nullptr;  // device: view row block b of 128 is stored block rows_map[b] (null: in order)
    const int32_t *       in_perm   = nullptr;  // device: stored input i reads view input in_perm[i] (null: in order)
    // a routed-expert tensor (n_slices > 1) on a device: each slice's code and unit, for the grouped product (its
    // records' parts lie at the same offsets: they depend on the shape only)
    const int32_t *       codes        = nullptr;  // device [n_slices]
    const float *         units        = nullptr;  // device [n_slices]
    bool                  repacked     = false;    // payload repacked into sm_80+ warp-tile IMMA order
    int32_t               uniform_code = -2;       // -1..6 if all slices share one code, else -2 (mixed)
    uint8_t               code_mask    = 0u;       // bit (code + 1) set for each code in [-1..6] present in slices
};

// q4a_mm::epi, the epilogue of a GEMV / GEMM (4.2): what is stored for the dot product v of row r, column t
enum : int32_t {
    q4_epi_none          = 0,  // y = v
    q4_epi_scale         = 1,  // y = v * alpha
    q4_epi_col           = 2,  // y = v * col_scale[t] (the shared expert's sigmoid gate)
    q4_epi_scale_silu_lo = 3,  // rows < n_lo: y = silu(v * alpha); rows >= n_lo: v * alpha, into y2 when it is set
    q4_epi_sigmoid       = 4,  // y = sigmoid(v) (the shared expert's scalar gate)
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
    const int32_t * col_expert = nullptr;  // grouped FITQ product: the expert of each column position (with tiles)
    int32_t       tile_max  = 0;        // grouped FITQ product: the most columns a tile has (<= 8: the GEMV form)
    int32_t       ks_tiles  = 0;        // grouped: the step's tiles over every device, for the K-split (0: n_tiles)
    const float * pre_xq    = nullptr;  // optional pre-rotated FITQ A8 [pre_xq_T][K] (+xamax+xsum) buffer
    int32_t       pre_xq_T  = 0;        // rows stored in pre_xq (fitq_align64 layout)
    int32_t       tok_div   = 0;        // when > 0 with cols != nullptr: activation row = cols[slot] / tok_div
    bool          swiglu_in = false;    // when true on FITQ K=512: fused silu(x[0..K-1])*x[K..2K-1] inside rot_a8_512
    // The activation columns' power-of-two scales, one per column, when the caller has already computed them (the AMD
    // prompt bodies' fast path): csx[t] scales column t of x (the column q4k_mm_col gives, the one the fast GEMV's
    // quantisation would use) so that its values fit an F16. A null pointer leaves each body computing its own.
    float * csx = nullptr;
};

// Several canonical GEMVs that read the same columns, in one launch (q4_dev_ops::mm_multi): products i's work-groups
// are blocks block0[i] .. block0[i + 1] - 1 of the grid, each running exactly the single product's work-group (the
// same rows, the same sums): fewer launches, and a short product's rows beside a longer one's. Up to 4, of one weight
// type and one T.
struct q4a_mm_multi {
    int32_t n = 0;
    q4a_mm  mm[4];
    int32_t block0[5] = {0, 0, 0, 0, 0};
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
