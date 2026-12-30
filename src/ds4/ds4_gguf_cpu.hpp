// src/ds4/ds4_gguf_cpu.hpp - a GGUF's MXFP4 experts on the CPU lane of maya-ds4 (the format: ds4_gguf.cuh).  The
// weights are read where they lie (the GGUF file's mapping), each block decoded once for all the activations of a
// call (mx_rows: int8 dots, the CPU's best vector tier at run time; a scalar loop otherwise).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace maya::ds4::gguf {

constexpr int kMxCpuMaxN = 8;   // activations a call

/// y[i][r - r0] = (row r of W) . x[i] for r0 <= r < r1 and i < n (n <= kMxCpuMaxN): W's rows hold k values
/// (k % 32 == 0) as MXFP4 blocks, rb bytes apart.  (F32 activations: the tests' and the benchmark's old path.)
void mx_cpu_rows(const uint8_t* w, size_t rb, int k, int r0, int r1, const float* const* x, int n, float* const* y);

/// A GGUF's low-bit experts (ds4_iq.cuh's types) on the CPU lane - ggml-cpu's arithmetic through the GLM CPU lane's
/// native experts (maya::kernels::cpu::native_*: its AVX-512 / AVX2 multi-token rows where they are ggml's bit for bit,
/// ggml's dots otherwise; ds4_iq_cpu.cpp): an activation quantized once to the weight type's vec_dot_type (Q8_K: an F32
/// scale per 256 values - the device takes one per 32, so the two sides agree to that rounding), each row one dot.
struct IqCpu {
    int tg = 0, td = 0, n_embd = 0, n_ff = 0;
    int gu_act = 0, d_act = 0;                 // the activations' ggml types
    int gu_blk = 0, d_blk = 0;                 // block size when activation quant is block-independent
    size_t gu_row = 0, d_row = 0;              // bytes a weight row
    size_t act_bytes = 0, h_bytes = 0;         // bytes of x (n_embd) and of h (n_ff) as those
    size_t gu_blk_bytes = 0, d_blk_bytes = 0;  // bytes per independent activation block
};
/// The layer's geometry; false (err) when this build or ggml-cpu cannot take it.
bool iq_cpu_fmt(int tg, int td, int n_embd, int n_ff, IqCpu& f, std::string& err);
/// x (k values) as the activation type `act` (f.gu_act / f.d_act) into dst.
void iq_cpu_quant(int act, const float* x, int k, void* dst);
/// ff[t][r] = clamped swiglu(gate_r . a[t], up_r . a[t]) for rows [r0, r1) (limit 0: no clamp), nt tokens.
void iq_cpu_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float limit);
/// out[t][r] = down_r . hq[t] for rows [r0, r1).
void iq_cpu_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1);
/// One matrix's rows alone (maya-mm3: MiniMax's gate and up, of different types or not, then its own swigluoai):
/// out[t][r] = row_r . act[t] for rows [r0, r1) of a matrix of `type` with k inputs (rb bytes a row), act[t]
/// iq_cpu_quant(iq_cpu_act_type(type), ...)'s - the arithmetic of iq_cpu_down's rows (ggml-cpu's dot, or the own rows
/// where they are its bits).  iq_cpu_act_type: the activations' ggml type for `type` (-1: not one ggml-cpu takes).
int iq_cpu_act_type(int type);
void iq_cpu_rows(int type, const uint8_t* w, size_t rb, int k, const void* const* act, int nt, float* const* out, int r0,
                 int r1);
/// The CPU lane's MXFP4 rows in the device's arithmetic (ds4_gguf.cu's mx_dot): the activations rounded to int8 per 32
/// values as the device rounds them (q8_round's q and scale), each block's products summed exactly in integers, then
/// times (weight scale x activation scale) into F32 sums - the same numbers as the device up to the order of the
/// blocks' sums. The vector tiers: SSSE3 pshufb/pmaddubsw (scalar fma), AVX1 pmaddubsw (fma in software, 8 lanes:
/// ds4_fma_ro.hpp), AVX2 vpmaddubsw, AVX-VNNI and AVX-512 (VNNI) vpdpbusd; on arm64,
/// NEON with the dot product (SDOT, ds4_gguf_cpu.cpp: Neoverse-N1 / V2, Cortex-X, Apple M); the CPU's
/// fastest is taken at run time (DS4_MX_TIER=<name> picks another one it runs).  Every tier, the scalar one included,
/// sums in the same order: they give the same bits, so the choice never changes an answer.
// Append new tiers so existing numeric tier IDs remain unchanged.
enum MxTier { kMxScalar = 0, kMxAvx2, kMxAvxVnni, kMxAvx512, kMxAvx512Vnni, kMxSsse3, kMxAvx1, kMxNeonDot, kMxTiers };
/// Bytes of an activation of k values (k % 32 == 0) for mx_rows: the int8 values in quads of blocks, then a scale and
/// an offset correction a block in groups of 8 (ds4_mx_kern.inc) - 1.25 k for k % 256 == 0.
inline size_t mx_act_bytes(int k) {
    const size_t nb = (size_t) k / 32;
    return 128 * ((nb + 3) / 4) + 64 * ((nb + 7) / 8);
}
/// (tests) value j (0..31) of block b of an activation, and the block's scale
int mx_act_value(const void* act, int b, int j);
float mx_act_scale(const void* act, int k, int b);
/// Blocks [b0, b1) of a k-value activation (x at block b0's first value: x[32 (b - b0) + j]) into act.
void mx_quant_blocks(const float* x, int b0, int b1, void* act, int k);
void mx_quant_blocks_scalar(const float* x, int b0, int b1, void* act, int k);   // (the same bytes, no vectors)
inline void mx_quant(const float* x, int k, void* act) { mx_quant_blocks(x, 0, k / 32, act, k); }
/// y[i][r - r0] = (row r of W) . act[i] for r0 <= r < r1, i < n (any n; act[i] mx_quant's of k values).
void mx_rows(const uint8_t* w, size_t rb, int k, int r0, int r1, const void* const* act, int n, float* const* y);
/// The same with tier t (scalar if unsupported; AVX2+ also needs k % 256 == 0, SSSE3 only k % 32 == 0).
/// pf: bytes prefetched ahead.
void mx_rows_tier(int t, const uint8_t* w, size_t rb, int k, int r0, int r1, const void* const* act, int n,
                  float* const* y, int pf = 0);
int mx_tier();                   // the tier mx_rows takes (measured on first use: the fastest a core, ds4_gguf_cpu.cpp)
const char* mx_tier_report();    // the measurement behind it (each candidate's time), or how it was picked
bool mx_tier_ok(int t);          // this CPU runs tier t
const char* mx_tier_name(int t);
bool mx_ssse3_enabled();         // DS4_MX_SSSE3=0 disables, 1 forces when supported, unset keeps the automatic selection
bool mx_fast_fma_requested();    // DS4_MX_FAST_FMA=0/1 overrides; unset enables guarded FMA on the selected SSSE3 tier
bool mx_fast_fma_active();       // requested and this thread's FP environment is supported
/// Unchanged scalar std::fma arithmetic, independent of both flags: numerical reference / diagnostics.
void mx_rows_reference(const uint8_t* w, size_t rb, int k, int r0, int r1, const void* const* act, int n,
                       float* const* y);
/// Whether the rows of `type` are ds4's own here (IQ3_XXS / IQ3_S on AVX2 / AVX-512 VBMI, IQ2_XS / IQ1_M on AVX-512
/// without VBMI - ds4_iq512_kern.inc, DS4_IQ512: ggml-cpu's numbers bit for bit, checked against its dot on first use;
/// DS4_IQ_OWN=0 turns them off) rather than ggml's / the GLM lane's.
bool iq_cpu_own_rows(int type);
/// IQ2_XXS experts re-coded at 4 bits a weight (maya-hy4's CPU lane keeps its hottest experts so in spare RAM): the
/// same integer sums and float steps as ggml-cpu's dot, bit for bit, from a nibble mask and a byte shuffle instead of
/// the grid's index and table work.  q4x_ok: this CPU runs them and they give ggml's bits (checked once; DS4_IQ_Q4X=0
/// never); q4x_row_bytes: a row of n values; q4x_convert: rows of IQ2_XXS (src_row bytes apart) into the form;
/// q4x_gate_up / q4x_down: iq_cpu_gate_up / iq_cpu_down on rows of the form (the same epilogue).
bool iq_cpu_q4x_ok(int type);
size_t iq_cpu_q4x_row_bytes(int n);
void iq_cpu_q4x_convert(const uint8_t* src, size_t src_row, int rows, int n, uint8_t* dst);
void iq_cpu_q4x_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                        float* const* ff, int r0, int r1, float limit);
void iq_cpu_q4x_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0,
                     int r1);
/// The length of the rows the lane will run (its experts' inputs), before its first call: the choice between this
/// CPU's row forms (own()) is timed on rows of it - the first one said is kept
void iq_cpu_row_hint(int n);
/// Load-time preparation of the same guarded one/multi CPU row selection/parity checks.
void iq_cpu_prepare_rows(int type);
/// IQ1_S's own multi-token rows (the same bits as ggml-cpu's dot): allowed by default; the engine turns them off where
/// the one-GPU decode path is off (Model::Impl::one_gpu_path), so those setups keep ggml's rows as before.
void iq_cpu_iq1s_rows(bool on);

/// (DS4_DENSE_REQ) n rows of k Q8_0 values re-quantized to ggml type `type` (Q4_K, IQ4_XS, ...) by ggml's own
/// quantizer, on the CPU's threads: out = n rows of ggml_row_size(type, k) bytes. False (err says why): not covered.
bool dense_requant(const uint8_t* q8, int n, int k, int type, std::vector<uint8_t>& out, std::string& err);

/// (DS4_MTP_QUANT) Initialize ggml's quantizer tables for `type` once before parallel f32_quant_rows calls.
bool f32_quant_init(int type, int k, std::string& err);
/// Quantize n rows of k F32 values into ggml type `type` (Q2_K, IQ2_XXS, IQ2_S, Q3_K, ...); imat may be null for K-quants.
void f32_quant_rows(int type, const float* src, int n, int k, uint8_t* dst, const float* imat = nullptr);

/// x rounded as the device's MXFP4 kernels round their activations (q8_quant: per 32 values sc = max|x| / 127, q =
/// round-half-even(x / sc), the same F32 operations, so the same q), into out as q sc - an expert gives the same sums
/// on the CPU lane as in VRAM (up to their order), whichever side the expert cache puts it on.
void q8_round(const float* x, int k, float* out);

}  // namespace maya::ds4::gguf
