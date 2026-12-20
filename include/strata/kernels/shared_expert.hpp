// include/strata/kernels/shared_expert.hpp - the shared expert, host-callable (P2.S2).
//
//     h = silu(x @ gate_shexp.T) * (x @ up_shexp.T)      <- SILU ON GATE
//     h = h @ down_shexp.T
//     g = sigmoid(x @ gate_inp_shexp)                     one SCALAR per token
//     return h * g[:, None]
//
// The result is ADDED to the routed output, not weighted against it.  Shape note: `n_ff` for the shared expert
// matches the routed experts' width (640) in this artifact.
//
// The SForm arguments describe canonical planes for the three expert projections and their historical
// CPU-derived activation images (Q8_0 or Q8_K). The default scalar gate separately consumes BF16 activations.
// The opt-in native BF16 gate instead consumes the original F32 activation and uses the pinned CUDA MMVF
// contract. Optional native projection weights select the pinned CUDA Q8_1 MMVQ contract independently.
#pragma once

#include <cstdint>

#include "strata/kernels/s_gemv.hpp"

namespace strata::kernels {

/// Opt in to pinned CUDA BF16/F32 MMVF and FP32 sigmoid for the shared scalar gate (default false).
/// Configure before session capture; captured graphs retain their selected kernels.
/// In this mode shared_expert requires its optional unrounded x_f32 input.
void shared_expert_set_native_bf16(bool enabled);

/// Pre-allocate scratch + barrier for R9700 64-CTA cooperative Router+Shared mega-kernel (call outside graph capture).
void shared_expert_coop_init_r97();

/// R9700 (gfx1201) 64-CTA cooperative persistent Router + SharedScalarGate + VRAM-Sorted RoutePlan +
/// SharedGU + SwiGLU+Q8 + SharedDown(scaled) mega-kernel (T=4..32, replaces 5 launches with 1!).
struct RouterSharedCoopArgsR97 {
    const float* x = nullptr;                  // [n_tok, 2048] FP32
    const void* x_q8_1 = nullptr;              // [n_tok, 64] Q8_1 (already produced by HC1)
    const uint16_t* w_router = nullptr;        // [256, 2048] BF16
    const uint16_t* w_sgi = nullptr;           // [1, 2048] BF16
    const void* w_sh_gate = nullptr;           // [512, 2048] Q8_0
    const void* w_sh_up = nullptr;             // [512, 2048] Q8_0
    const void* w_sh_down = nullptr;           // [2048, 512] Q8_0
    float* logits = nullptr;                   // [n_tok, 256]
    int32_t* ids = nullptr;                    // [n_tok, 8]
    float* weights = nullptr;                  // [n_tok, 8]
    const int32_t* res_layer = nullptr;        // [256]
    const uint8_t* cache_base = nullptr;
    const unsigned long long* slot_off = nullptr;
    long long blob = 0;
    int32_t* plan = nullptr;
    long long capx = 0;
    uint32_t* plan_err = nullptr;
    float* sh_g = nullptr;                     // [n_tok]
    float* sh_gate = nullptr;                  // [n_tok, 512]
    float* sh_up = nullptr;                    // [n_tok, 512]
    void* sh_hq = nullptr;                     // [n_tok, 16] Q8_1 scratch
    float* sh_out = nullptr;                   // [n_tok, 2048] (already scaled by sigmoid(sh_g))
};
bool router_shared_coop_r97(const RouterSharedCoopArgsR97& a, int n_tok, void* stream);
bool shared_expert_native_bf16_enabled();

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
/// Whether the wide-window (T>=9) fused Q8_0 INT8-TC shared expert path is enabled on the active device.
bool shared_expert_w64_tc_enabled();
#endif

/// Optional native GGUF projections. Each supported type with nonnull data
/// replaces only that canonical projection; absent or unsupported entries fall
/// back independently. Any active entry selects pinned FP32 SwiGLU arithmetic.
/// Caller owns device weights and Q8_1 scratch for the largest active input
/// (n_embd for gate/up, n_ff for down), sized by native_q8_1_bytes. All storage
/// must survive graph execution; use one ordered nonnull stream with no overlap.
struct NativeSharedWeights {
    int gate_type = -1, up_type = -1, down_type = -1;
    const void* gate_data = nullptr;
    const void* up_data = nullptr;
    const void* down_data = nullptr;
    void* q8_1 = nullptr;
    const void* x_q8_1 = nullptr;   // optional pre-quantized Q8_1 input for gate/up in shared_expert_multi
    void* q8_1_il = nullptr;        // optional interleaved Q8_1 scratch for native_mmvq_il (bit-exact!)
};

/// Bytes of caller-owned scratch `shared_expert` needs.  **THE KERNEL USED TO `cudaMalloc` FOUR BUFFERS ON
/// EVERY CALL**, which is two separate violations in one line: `cudaMalloc` is ILLEGAL INSIDE A CAPTURE
/// (`cudaErrorStreamCaptureUnsupported`), so the MoE - and therefore the whole per-layer graph - could not be
/// captured at all; and P2.T10 requires ZERO token-path allocations, which this was.  Neither is visible in a
/// test that only checks the output, and the capture test found it in one run.
uint64_t shared_expert_scratch_bytes(int64_t n_ff);

/// `x_q8_0` and `x_q8k` are the TWO QUANTIZED IMAGES of the same activation, and which one a projection uses is
/// decided per weight by its `SForm::act_kind`.  There is no fp16 activation here any more.
///
/// **THE fp16 PATH WAS A REAL ERROR AND IT WAS DESCRIBED WRONG FOR SEVERAL ROUNDS.**  This header used to say
/// the weights "are Q3_K / IQ4_XS / Q5_0 whose `vec_dot_type` is Q8_K, which is not implemented".  In fact
/// `ffn_down_shexp` is IQ4_NL/Q4_0/Q5_0/Q8_0/Q2_0 in every layer - **no K-quant at all** - so its contract is
/// Q8_0; and its `n_in` is 640, which is not a multiple of 256, so **Q8_K is structurally impossible for it**.
/// The gate/up weights are Q2_0 on 21 and 13 layers (Q8_0 again) and K-quants on the rest.
///
/// x_f32 is required for the native BF16 gate or native gate/up projections.
/// Native down reads the unrounded F32 SwiGLU intermediate directly. No allocation occurs.
///
/// Measured cost of the wrong choice: 0.66-1.41% per GEMV.  `s_gemv_q8_0_split` was written for the Q8_0 half
/// (LEDGER L55) and `s2_gemv_q8` already served the Q2_0 half.
void shared_expert(const uint8_t* x_q8_0, const uint8_t* x_q8k, const uint16_t* x_bf16, const SForm& gate_form,
                   const uint8_t* gate_codes, const float* gate_scales, const float* gate_off,
                   const SForm& up_form, const uint8_t* up_codes, const float* up_scales, const float* up_off,
                   const SForm& down_form, const uint8_t* down_codes, const float* down_scales,
                   const float* down_off, const uint16_t* gate_inp_bf16, float* scratch, float* out,
                   int64_t n_embd, int64_t n_ff, int tpr, void* stream, const float* x_f32 = nullptr,
                   const NativeSharedWeights* native = nullptr);

/// Plan v0.3 P6: the shared expert for `n_tok` <= 8 tokens (a verify window) with all three projections native:
/// multi-column MMVQ, so the weights are read once; every token is bitwise `shared_expert` on that token.
/// `x` (n_tok, n_embd) f32, `x_bf16` the same rounded (only read when the native BF16 gate is off), `gate`/`up`
/// (n_tok, n_ff) scratch, `g` n_tok floats, `out` (n_tok, n_embd).  `nw.q8_1` must hold n_tok columns of n_embd.
/// x_q8_1_ready: the q8_1 image of x (n_tok rows), already quantized by the caller with the same quantizer (the
/// same bytes native_quantize_q8_1 writes): its gate/up read it and x is not quantized again, and the SwiGLU and
/// its q8_1 run as one launch (same values). Null: the separate launches.
void shared_expert_multi(int n_tok, const float* x, const uint16_t* x_bf16, const NativeSharedWeights& nw,
                         const uint16_t* gate_inp_bf16, float* gate, float* up, float* g, float* out, int64_t n_embd,
                         int64_t n_ff, void* stream, const void* x_q8_1_ready = nullptr,
#ifdef STRATA_WITH_LOOP
                         int lfuse = 0, int loop_pass = -1, int64_t loop_layer = -1);   // S26 STRATA_LFUSE + Looped adapter LoRA
#else
                         int lfuse = 0);   // S26 STRATA_LFUSE: bit 0 gate computed + applied by the caller, bit 1 gate/up pair
#endif

/// The MoE block's final combination, `ref/moe.py::moe` L156:
///
///     y = sum over the k routed experts of  w[k] * parts[k]  +  shared
///
/// `parts` is (k, n_embd) contiguous - one row per SELECTED expert, in the router's own order - and `shared`
/// may be null for a layer with no shared expert.
///
/// TWO THINGS A READER GETS WRONG HERE, and they are why this is not inlined at the call site:
///
///   * The ROUTED outputs are router-WEIGHTED; the SHARED output is ADDED PLAIN.  `ref/moe.py` L116 says so
///     outright - "router-weighted, not renormalised against it" - and weighting the shared term too is a
///     one-line change that produces a plausible number.
///   * The weights come from `router_top10` ALREADY renormalised (they sum to 1 over the selected experts).
///     Normalising again here would be a second, different normalisation, and it is invisible whenever the
///     router's weights happen to sum near 1 anyway.
///
/// One thread per output element, k accumulations each; k is 10 at the real geometry.  This is where the CPU
/// expert pool's outputs are summed: `ExpertPool` carries a `weight` per job and deliberately does NOT apply
/// it, because the sum has to happen once over all k and not once per worker.
void moe_combine(const float* parts, const float* weights, const float* shared, float* y, int64_t n_embd,
                 int64_t k, void* stream);

}  // namespace strata::kernels
