// include/strata/hy4flash_gguf/cpu/native_expert.hpp - one routed Hy4 expert in its GGUF form on the CPU.
//
// A native expert is the three GGUF planes [gate rows | up rows | down rows] (Q4_K, Q6_K or Q8_0, read in place; the
// planes may also be three separate pointers, see NativeFmt::gate_data).  The activation x and the intermediate h are
// quantised by RULE E (own/act_format.hpp: 40-byte blocks of 32 values) and multiplied by Strata's own row kernels
// (cpu/own_rows.hpp).  The per-expert maths is the model's own:
//     h = silu(min(gate . x, c)) * clamp(up . x, -c, c)     (c = swiglu_clamp; c == 0: no clamp),  out = down . h
// Every token's result is independent of how many tokens share a call, of the job order and of the worker.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::hy4_flash::cpu {

/// Bytes of the largest quantised gate/up activation the pool buffers hold: 3072 values = 96 blocks x 40 B = 3840.
inline constexpr size_t kNativeActBytes = 4096;
/// Maximum quantised down-activation size for the compiled expert geometry.
inline constexpr size_t kNativeHBytes = 1024;

/// The widest expert intermediate the native path takes (`kNativeHBytesMax` follows from it: 1536 values = 48 x 40 B = 1920).
inline constexpr int kNativeFfMax = 1536;
inline constexpr size_t kNativeHBytesMax = 2048;

/// Arithmetic fixed for one pool batch. Both modes are window-invariant with the own row kernels; the enum is kept
/// because the pool and its callers pass it.
enum class NativeArithmetic { Default, WindowInvariant };

/// One layer's native expert geometry.
struct NativeFmt {
    int gu_type = -1, d_type = -1;      ///< GGUF type ids of gate/up and of down (Q8_0 = 8, Q4_K = 12, Q6_K = 14)
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;       ///< bytes per weight row
    size_t up_off = 0, down_off = 0;    ///< inside the blob
    size_t bytes = 0;                   ///< the whole blob
    size_t act_bytes = 0, h_bytes = 0;  ///< quantised activation sizes (n_embd and n_ff values as rule-E blocks)
    /// prism.hadamard (hadamard.hpp): the experts of this layer are stored in a rotated basis.  The Hy4 CPU experts
    /// do not support it (CpuExperts rejects such a layer); the fields remain because expert_layout.cpp fills them.
    int had_block = 0;
    bool had_gu = false, had_d = false;
    int layer = -1;                     ///< the layer this format belongs to (set by expert_layout_load)
    /// Expert SwiGLU clamp. Zero preserves the unclamped activation.
    float swiglu_clamp = 0.f;
    const float* gu_signs = nullptr;    ///< (Hadamard folding only)
    const float* d_signs = nullptr;
    /// Optional non-owning planes for a scattered GGUF expert. Null keeps the blob/offset path.
    /// Their lifetime must cover the complete synchronous pool batch.
    const uint8_t* gate_data = nullptr;
    const uint8_t* up_data = nullptr;
    const uint8_t* down_data = nullptr;
};

/// Whether this build has the native CPU row kernels (always: the scalar tier is portable).
bool native_experts_available() noexcept;
/// Fills `f` for a layer; false (with a reason) for a type other than Q4_K / Q6_K / Q8_0, a width that is not a whole
/// number of blocks (256 for the K-quants, 32 for Q8_0), n_ff > kNativeFfMax or an activation that does not fit the buffers.
bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err);

/// x (n_embd floats) -> the gate/up activation (act_bytes).
void native_quant_act(const NativeFmt& f, const float* x, void* dst);
/// h (n_ff floats) -> the down activation (h_bytes).
void native_quant_h(const NativeFmt& f, const float* h, void* dst);

/// ff[t][r] = swiglu(gate_r . a[t], up_r . a[t]) for rows r in [r0, r1), `nt` tokens.
void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1);
/// out[t][r] = down_r . hq[t] for rows r in [r0, r1).
void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1);

/// Same results as the plain calls (every token's row is the same alone and in a group, bit for bit); kept as the names
/// the pool calls under NativeArithmetic::WindowInvariant.
void native_gu_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                              float* const* ff, int r0, int r1);
void native_down_rows_invariant(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt,
                                float* const* out, int r0, int r1);

}  // namespace strata::hy4_flash::cpu
