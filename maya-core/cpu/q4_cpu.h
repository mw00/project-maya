// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// Project Maya - Maya-Core
//
// The CPU kernel lane: the matrix products and the routed-expert (MoE) FFN of the CPU backend, with the weights read
// in their GGUF block formats (never expanded to FP32 in memory) and the activations rounded to each weight type's
// 8-bit partner format, so that the inner products are exact integer sums. docs/maya-core/CPU_LANE.md has the design,
// the formats, the dispatch rules, the tolerances and the bench.
//
// LANES. "generic" (portable C++17: x86 without AVX2, aarch64, ppc64le, anything), "avx2" (AVX2 + FMA + F16C) and
// "avx512" (AVX-512 F/BW/VL/DQ; VNNI kernels inside it where the CPU has them). A lane is a table of kernels per weight
// type (kernel_table, q4_cpu_kernels.h); the ISA file fills what it implements, the generic kernels the rest.
// The lane is chosen once, from CPUID and the register state the OS saves (XGETBV); MAYA_Q4_CPU_LANE=generic|avx2|
// avx512 asks for one (a lane the CPU cannot run is never used: the best one below it is, with a note), and
// MAYA_Q4_CPU_LANE=off makes the CPU backend run the plain FP32 reference path instead.
//
// TYPES. Lane kernels exist for the 17 types of the Qwen4-35B-A3B GGUFs: F32, F16, BF16 (FP32 activations); Q8_0,
// Q5_1, IQ4_NL (32-value blocks); Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M (256-
// value super-blocks). Every other type q4_quant decodes runs the scalar path: rows decoded to FP32 and dotted with the
// FP32 activations exactly as the reference does (reported by describe()).
//
// NUMERICS, the contract of every lane (tests/maya-core/test_cpu_lane.cpp checks each point):
//  1. F32, F16, BF16 rows: the reference's FP32 dot product (q4_ref.cpp dot(); k_reduce8 in q4_cpu_kernels.h), so the
//     lane changes nothing on these types: bit-identical to the FP32 reference.
//  2. Quantized rows: the activation row is rounded once to the type's act_format (the same bytes in every lane), the
//     products of integer weights and integer activations are summed exactly in int32, and the block sums are scaled
//     and accumulated in FP32. Against q4_quant's dot_row_f32 the error is the activation rounding, at most d/2 per
//     value (d = the block's activation scale), plus a few FP32 roundings per block.
//  3. One output, one computation: matmul's y[t][r] is bit-identical to vec_dot(row r, activation t) of the same lane,
//     whatever the batch, the tiling or the thread count; moe_ffn's output for a token does not depend on the other
//     tokens of the call. Chunked prefill equals one-shot prefill, bit for bit.
//  4. moe_ffn does the reference's arithmetic (q4_ref.cpp ffn_layer) around the lane's products: silu(g) * u with
//     silu(v) = v / (1 + exp(-v)), each expert's output times its weight, summed in slot order, plus the shared
//     expert times sigmoid(its gate). With F32 weights it is the reference's result bit for bit.
//
// THREADS. The operations split their work over a q4::thread_pool (nullptr: the calling thread alone); each output
// value is computed by one thread in a fixed order, so results do not depend on the thread count. Calls on different
// threads with different pools are independent; a pool is not re-entered.

#pragma once

#include "q4_cpu_kernels.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

class thread_pool;
class model;
struct fitq_matrix_desc;

namespace cpu {

enum class isa : uint8_t { generic = 0, avx2 = 1, avx512 = 2 };
constexpr int k_isa_count = 3;

const char * isa_name(isa level);  // "generic", "avx2", "avx512"

// What this CPU and OS can run (detected once).
const cpu_features & features();

// A lane: the merged kernel table of one ISA level.
struct lane {
    isa          level = isa::generic;
    kernel_table k{};
    char         extras[48] = {0};     // extensions its kernels use ("vnni", or empty)
    bool         from_isa[wt::COUNT] = {};  // the type's kernels come from the ISA file (false: generic)
    std::string  note;                 // why this lane was picked when MAYA_Q4_CPU_LANE asked for another
};

// The lane of an ISA level, or nullptr when it is not compiled in or this CPU/OS cannot run it.
const lane * lane_for(isa level);
// The lane to use: the best one the CPU runs, or the one MAYA_Q4_CPU_LANE names (if the CPU runs it).
const lane & default_lane();
// The lanes this CPU runs, generic first.
std::vector<const lane *> available_lanes();
// For a reference engine (q4_ref): the lane its matrix products and experts go through, or nullptr for the plain FP32
// path. `requested` is its option (ref_options::cpu_lane; the CPU backend sets it). MAYA_Q4_CPU_LANE=off gives nullptr;
// MAYA_Q4_REF_LANE=1 gives the default lane even when not requested (to run the reference tests through the lane).
const lane * lane_for_reference(bool requested);

// "generic", "avx2", "avx512+vnni", ...: the level and the extensions its kernels use, one token (an INFO value)
std::string lane_name(const lane & ln);
// One line for the backend's description: the lane, which types run generic kernels in it, and which of the model's
// weight types take the scalar path. m may be nullptr.
std::string describe(const lane & ln, const model * m);

// ---------------------------------------------------------------------------------------------------------------
// Types and activations

bool       has_kernels(uint32_t type);   // one of the 17 lane types
act_format act_format_of(uint32_t type); // its partner format; none for the scalar-path types
int64_t    act_block(act_format f);      // 1 (f32), 32 or 256

// Activation rows in one format, owned. f32 rows point at the caller's floats (no copy).
class act_rows {
  public:
    // Rounds n_rows rows of n values (row r at x + r * xs) to fmt with the lane's quantizer; the work is split over
    // pool when there is enough of it. n must be a whole number of the format's blocks. x must outlive an f32 set.
    void set(const lane & ln, act_format fmt, const float * x, int64_t xs, int64_t n_rows, int64_t n,
             thread_pool * pool = nullptr);

    act_format      format() const { return fmt_; }
    int64_t         n_rows() const { return (int64_t) rows_.size(); }
    int64_t         n() const { return n_; }
    const act_row & row(int64_t r) const { return rows_[(size_t) r]; }
    const act_row * rows() const { return rows_.data(); }

  private:
    act_format           fmt_ = act_format::none;
    int64_t              n_   = 0;
    std::vector<uint8_t> mem_;
    std::vector<act_row> rows_;
};

// Rounds one row with the lane's quantizer (q: n bytes; d: n / block; s: n / 32 for q8_32, n / 16 for q8_256).
void quantize_act(const lane & ln, act_format fmt, const float * x, int64_t n, int8_t * q, float * d, int16_t * s);

// ---------------------------------------------------------------------------------------------------------------
// Operations

// A weight matrix as it sits in the GGUF: n_out rows of n_in values of `type`, row r at data + r * rb.
struct wmat_view {
    const void *             data  = nullptr;
    uint32_t                 type  = 0;
    int64_t                  n_in  = 0;
    int64_t                  n_out = 0;
    size_t                   rb    = 0;
    const fitq_matrix_desc * fq    = nullptr;
};

// FITQ rotated matrix product through the lane's A8 SIMD kernels (rot_in == 1 runs exact FP32).
void fitq_matmul(const lane & ln, thread_pool * pool, const fitq_matrix_desc & m, const float * x, int64_t xs,
                 int64_t T, float * y, int64_t ys);

// Direct access to the lane's 16-row FITQ integer strip kernel (for unit tests verifying cross-ISA bit identity).
void fitq_strip(const lane & ln, int8_t code, const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                const int32_t * xsum, int64_t nt, int32_t * acc);

// The dot product of one weight row with one activation row of the type's format (a lane type), or with FP32
// activations through the scalar path (another type that q4_quant decodes; a.x then holds the n floats).
float vec_dot(const lane & ln, uint32_t type, const void * row, const act_row & a, int64_t n);

// y[r] = row r of w . x, for every row: rows split over the pool.
void matvec(const lane & ln, thread_pool * pool, const wmat_view & w, const float * x, float * y);

// y[t * ys + r] = row r of w . x[t * xs ...], for T rows of x (the tokens of a batch). The activations are rounded once
// per token; the weights are read once per tile of rows and tokens. Equal to T matvecs, bit for bit.
void matmul(const lane & ln, thread_pool * pool, const wmat_view & w, const float * x, int64_t xs, int64_t T,
            float * y, int64_t ys);

// Same as matmul() using caller-owned pre-quantized activation rows (act_format_of(w.type)), avoiding repeated
// per-tile quantization when splitting one matrix across row-parallel worker tasks.
void matmul_prequant(const lane & ln, thread_pool * pool, const wmat_view & w, const act_row * acts, int64_t T,
                     float * y, int64_t ys);

// The routed experts and the shared expert of one MoE layer.
struct moe_weights {
    int64_t n_embd   = 0;  // input and output width
    int64_t n_ff     = 0;  // expert FFN width
    int64_t n_expert = 0;
    // one view per expert: gate and up apart, or merged gate_up (rows [0, n_ff) gate, [n_ff, 2 n_ff) up); down
    const wmat_view * gate    = nullptr;
    const wmat_view * up      = nullptr;
    const wmat_view * gate_up = nullptr;
    const wmat_view * down    = nullptr;
    // the shared expert (sh_down.data == nullptr: none) and its scalar gate [n_embd -> 1] (data == nullptr: weight 1)
    int64_t   n_ff_sh = 0;
    wmat_view sh_gate, sh_up, sh_down, sh_gate_inp;
};

// The MoE FFN of N tokens (x: N rows of n_embd floats, xs apart) given the router's choice: ids[t * k + j] and
// wts[t * k + j] are token t's j-th expert and its weight. Slots j < k_use are used (k_use <= k; the reference sums
// the first n_expert_used of the layer). Groups the slots by expert, runs gate/up, SwiGLU and down of each expert over
// its tokens, then out[t * os + i] = sum over j of down_j * w_j (in slot order) + shared(x_t) * sigmoid(gate . x_t).
// An expert id may repeat within a token; an expert may get no token. Throws q4::error on an id out of range.
void moe_ffn(const lane & ln, thread_pool * pool, const moe_weights & mw, const float * x, int64_t xs, int64_t N,
             const int32_t * ids, const float * wts, int k, int k_use, float * out, int64_t os);

}  // namespace cpu
}  // namespace q4
