// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_rdna_h41i.h - Clean-room host launchers and coherent GPU-CPU handshake
// contracts for H41i (AMD RDNA 3 / 3.5 / 4 HIP speed pack):
//   1. Hy4.1 RDNA int8 fused gate+up+SiLU and down experts (#1805)
//   2. Hy4.1 RDNA one-pass window WMMA / split-KV attention (#1806) and tiled WMMA head_mm
//   3. Nano (nemochonk) HIP coherent CPU-MoE graph handshake + fused router+quant (F21)
//      and register-resident RDNA multi-token GDP recurrence
//
// Header stays free of vendor runtime types so it compiles across HIP, CUDA,
// SYCL, and CPU-EMU builds.
#pragma once

#include "q4a_hy4.h"
#include "q4a_nc.h"

#include <cstddef>
#include <cstdint>

namespace maya::rdna_h41i {

// Lightweight per-thread launch hints recorded by q4g_ops_base::stream(l) so
// q4g_hy4_ext / q4g_nc_ext know whether --repeatable is off and whether the
// target device is RDNA 3/3.5/4 wave32 without touching q4g_backend.cu.
struct RdnaLaunchHints {
    const void * stream       = nullptr;
    bool         fast         = false;
    bool         prompt_fast  = false;
    bool         rdna_wmma    = false;
    bool         rdna4        = false;
    bool         coherent_apu = false;
};

bool            is_rdna_wmma_device() noexcept;
void            set_launch_hints(const RdnaLaunchHints & h) noexcept;
RdnaLaunchHints get_launch_hints(const void * stream) noexcept;

// Returns true when `device_id` is a live AMD RDNA 3 / 3.5 / 4 HIP device
// (gfx11xx or gfx12xx). Always false on CUDA, non-RDNA, and CPU-EMU.
bool device_is_rdna_wmma(int device_id) noexcept;
bool device_is_rdna4(int device_id) noexcept;
bool device_is_coherent_apu(int device_id) noexcept;

// Startup kernel resource validation (rule R4) for all H41i HIP kernels.
void q4g_h41i_check();

// -----------------------------------------------------------------------------
// 1. Hy4.1 RDNA 3/3.5/4 int8 fused experts (#1805) & WMMA head_mm
// -----------------------------------------------------------------------------

// Returns true if dispatched to the RDNA int8 fused gate+up+clamped-SiLU path;
// false when exact fallback should run (non-RDNA, CPU-EMU, --repeatable, or
// unsupported shape/type).
bool try_hy4_moe_gu_clamp_rdna(void * stream, const q4a_hy4 & a, bool fast_mode = false);

// Standalone fused int8 down + weighted expert combine for Hy4.1 on RDNA.
// Falls back to exact FP32 kernel when fast_mode == false, non-RDNA, or CPU-EMU.
void hy4_moe_down_i8(int device_id, void * stream, const q4_wdesc & w_down,
                     const float * d_act, const int32_t * d_sel_idx, const float * d_wts,
                     float * d_out, int32_t T, int32_t top_k, int32_t n_expert, bool fast_mode);

// Returns true if dispatched to RDNA WMMA tiled per-head GEMM (T >= 16, mode == 1, fast_mode == true).
bool try_hy4_head_mm_wmma_rdna(void * stream, const q4a_hy4 & a, bool fast_mode = false);
bool try_hy4_hc_pre_rdna(void * stream, const q4a_hy4 & a, bool fast_mode = false);
bool try_hy4_hc_post_norm_rdna(void * stream, const q4a_hy4 & a, bool fast_mode = false);

// Telemetry counters for DS4 grouped Q6_K wo_a RDNA fast path (host submission / refusal / fallback counts).
struct Ds4WoaCounters {
    uint64_t attempts    = 0;
    uint64_t submissions = 0;
    uint64_t refusals    = 0;
    uint64_t launch_ok   = 0;  // both kernels accepted by host launch API (not async completion)
    uint64_t fallbacks   = 0;  // host-dispatched fallback executions after RDNA refusal/ineligibility
};
Ds4WoaCounters ds4_woa_counters() noexcept;
void           ds4_woa_counters_reset() noexcept;
void           ds4_woa_record_fallback() noexcept;

// Single overflow-checked floats -> bytes conversion for DS4 grouped Q6_K wo_a Q8_1 scratch.
bool ds4_woa_q6k_q8_scratch_bytes(int32_t T, int32_t OG, int32_t n_in,
                                  uint64_t & need_floats_out, uint64_t & need_bytes_out) noexcept;

// Fast non-repeatable RDNA grouped Q6_K wo_a launcher. Returns false without throwing on any
// pre-launch refusal (unsupported arch, wave64, non-fast, invalid shape/pitch/extent/scratch)
// so callers fall back cleanly to the grouped/per-group route. Errors after submission throw.
bool try_ds4_woa_q6k_rdna(void * stream, bool arch_ok, bool fast_mode, const q4_wdesc & w, const float * x,
                          float * q8_scratch, size_t q8_cap_floats, float * out, int32_t OG, int32_t OL,
                          int32_t T, int32_t total_rows);

// -----------------------------------------------------------------------------
// 2. Hy4.1 RDNA one-pass window WMMA / split-KV attention (#1806)
// -----------------------------------------------------------------------------

// Returns true if dispatched to RDNA one-pass window WMMA (prefill) or
// wave-parallel split-KV F16/F32 attention (decode). Returns false for exact
// fallback on non-RDNA, CPU-EMU, or --repeatable (allow_fast == false).
bool try_hy4_mla_attn_rdna(void * stream, const q4a_hy4 & a, bool allow_fast, bool prompt_fast = true);

// -----------------------------------------------------------------------------
// 3. Nano (nemochonk) HIP coherent CPU-MoE graph handshake + fused route+quant (F21)
// -----------------------------------------------------------------------------

// Cacheline-aligned coherent control block shared between HIP graph kernels
// and the host CPU-MoE worker thread.
struct alignas(64) CoherentHandshakeCtrl {
    uint32_t gpu_seq     = 0;  // GPU increments (RELEASE, SYSTEM) when payload is ready
    uint32_t cpu_seq     = 0;  // CPU stores seq (RELEASE, SYSTEM) when cpu_out is ready
    uint32_t status      = 0;  // 0 = ok, 1 = bounded timeout escape, 2 = host abort
    uint32_t n_tokens    = 0;  // active T (1..8)
    uint32_t n_dim       = 0;  // vector width E
    uint32_t top_k       = 0;  // routed experts per token
    uint32_t max_spins   = 0;  // bounded spin limit before escaping to eager mode
    uint32_t escape_hits = 0;  // cumulative timeout escape counter
    uint32_t pad[8]      = {};
};

struct CoherentMoeChannel {
    int                     device_id   = 0;
    bool                    coherent    = false;
    int32_t                 max_T       = 0;
    int32_t                 E           = 0;
    int32_t                 top_k       = 0;
    CoherentHandshakeCtrl * h_ctrl      = nullptr;
    CoherentHandshakeCtrl * d_ctrl      = nullptr;
    float *                 h_x         = nullptr;  // [max_T, E] GPU -> CPU input
    float *                 d_x         = nullptr;
    int32_t *               h_sel       = nullptr;  // [max_T, top_k] GPU -> CPU expert IDs
    int32_t *               d_sel       = nullptr;
    float *                 h_wts       = nullptr;  // [max_T, top_k] GPU -> CPU routing weights
    float *                 d_wts       = nullptr;
    float *                 h_cpu_out   = nullptr;  // [max_T, E] CPU -> GPU partial output
    float *                 d_cpu_out   = nullptr;
};

// Allocate / free coherent host-visible handshake channel on `device_id`.
bool coherent_moe_channel_init(CoherentMoeChannel & ch, int device_id,
                               int32_t max_T, int32_t E, int32_t top_k);
void coherent_moe_channel_destroy(CoherentMoeChannel & ch) noexcept;

// Graph-capturable GPU side of the handshake:
//   1. Copies d_x_in, d_sel_in, d_wts_in into coherent channel buffers
//   2. Releases gpu_seq (SYSTEM scope) so CPU worker wakes up
//   3. Polls cpu_seq (ACQUIRE, SYSTEM scope) up to max_spins (bounded escape!)
//   4. When completed in time, accumulates d_cpu_out into d_out_accum in-place
// Safe inside hipStreamBeginCapture / hipGraphLaunch replays without re-capture.
void nc_coherent_moe_handshake_launch(void * stream, const CoherentMoeChannel & ch,
                                      const float * d_x_in, const int32_t * d_sel_in,
                                      const float * d_wts_in, float * d_out_accum,
                                      int32_t T, uint32_t max_spins);

// Host-side acquire wait for gpu_seq >= target_seq (returns false on timeout).
bool coherent_moe_host_wait_gpu(const CoherentMoeChannel & ch, uint32_t target_seq,
                                uint64_t timeout_us);

// Host-side release signal after writing ch.h_cpu_out[0 .. T*E).
void coherent_moe_host_signal_done(CoherentMoeChannel & ch, uint32_t seq, uint32_t status = 0u);

// Fused single-launch Nano router top-K + Q8_1 P=1 activation quantization.
// Produces bit-exact router picks (sel_idx, sel_wt) matching q4_nc_moe_route
// while simultaneously quantizing x_act[T, n_in] into q_out[T, (n_in/32)*8],
// d_out[T, n_in/32], and optional s_out[T, n_in/32].
void nc_fused_route_quant(int device_id, void * stream,
                          const float * d_logits, const float * d_bias,
                          const float * d_x_act,
                          int32_t * d_sel_idx, float * d_sel_wt,
                          int32_t * d_q_out, float * d_d_out, float * d_s_out,
                          int32_t T, int32_t n_expert, int32_t top_k,
                          int32_t n_in, int32_t bias_mode, float routed_scale);

// Returns true if dispatched to RDNA register-resident multi-token GDP recurrence.
bool try_nc_gdp_step_rdna(void * stream, const q4a_nc & a, bool allow_fast);

// Fast non-repeatable dual AttnRes fusion for Inkling-2 looped layers (2 workgroup barriers,
// no grid rendezvous): runs msg AttnRes (4 queries) + attn AttnRes (1 or 3 queries) in one launch.
struct Ik2AttnResDualDesc {
    int32_t       T             = 0;
    int32_t       E             = 0;
    int32_t       nq_attn       = 0;  // 1 or 3
    int32_t       n_bank_states = 0;
    int32_t       n_blk_states  = 0;
    float         rms_eps       = 1e-6f;
    const float * bank_states[16] = {};
    const float * msg_q           = nullptr;
    const float * msg_q2          = nullptr;
    float *       msg_outs[4]     = {};
    const float * blk_states[16]  = {};
    const float * d_h             = nullptr;
    const float * attn_q          = nullptr;
    float *       attn_outs[3]    = {};
};

// Fast non-repeatable fused F32 router projection + sigmoid top-k for Inkling-2 (T=1..8, NE<=128).
// Uses one last-WG-standing atomic arrival counter (d_done[0..T-1], self-resetting on normal completion).
struct Ik2F32RouterDesc {
    int32_t       T                  = 0;
    int32_t       E                  = 0;
    int32_t       n_expert           = 0;
    int32_t       k_used             = 0;
    float         route_scale        = 1.0f;
    size_t        w_router_row_bytes = 0;  // contiguous row stride in bytes (must equal E * sizeof(float))
    const float * d_fn               = nullptr;  // [T, E]
    const float * w_router           = nullptr;  // F32 [n_expert, E]
    const float * router_bias        = nullptr;  // optional [n_expert]
    float *       d_rlog             = nullptr;  // [T, n_expert]
    int32_t *     d_sel              = nullptr;  // [T, k_used]
    float *       d_wts              = nullptr;  // [T, k_used]
    uint32_t *    d_done             = nullptr;  // [T] self-resetting arrival counters
};

// Fast non-repeatable fused loop_up_blend + RMSNorm (1 or 3 controllers, T=1..8) for Inkling-2.
// Writes deterministic per-WG sq_parts[t, qi, bx] and reduces via pairwise butterfly tree on last WG.
struct Ik2LoopBlendNormDesc {
    int32_t       T         = 0;
    int32_t       E         = 0;
    int32_t       R         = 0;
    int32_t       nq        = 0;  // 1 or 3
    float         rms_eps   = 1e-6f;
    const float * g_all[3]  = {};  // [T, R]
    const float * w_f[3]    = {};  // [E, R]
    const float * w_g[3]    = {};  // [E, R]
    const float * x_src[3]  = {};  // [T, E]
    const float * m_src[3]  = {};  // [T, E]
    const float * norm_w[3] = {};  // [E]
    float *       out[3]    = {};  // [T, E]
    float *       d_sq_buf  = nullptr;  // [T * nq * 64] scratch for deterministic per-WG sum-of-squares
    uint32_t *    d_done    = nullptr;  // [T * nq] self-resetting arrival counters
};

bool try_ik2_attn_res_dual_rdna(void * stream, const Ik2AttnResDualDesc & d, bool fast_mode = false);
bool try_ik2_f32_router_fused_rdna(void * stream, const Ik2F32RouterDesc & d, bool fast_mode = false);
bool try_ik2_loop_blend_norm_rdna(void * stream, const Ik2LoopBlendNormDesc & d, bool fast_mode = false);

// Returns true if dispatched to RDNA fast IQ/MXFP4 Nano MoE w1/w2 kernels.
bool try_nc_moe_w1_rdna(void * stream, const q4a_nc & a);
bool try_nc_moe_w2_rdna(void * stream, const q4a_nc & a);

// Lightweight device buffer helpers for standalone unit tests.
void * dev_alloc(int device_id, size_t bytes);
void   dev_free(int device_id, void * ptr);
void   h2d(int device_id, void * dst, const void * src, size_t bytes);
void   d2h(int device_id, void * dst, const void * src, size_t bytes);
void   dev_sync(int device_id);
void * stream_create(int device_id);
void   stream_destroy(int device_id, void * stream);
void   stream_sync(int device_id, void * stream);
void   graph_begin(int device_id, void * stream);
void * graph_end(int device_id, void * stream);
void   graph_launch(int device_id, void * graph_exec, void * stream);
void   graph_destroy(int device_id, void * graph_exec);

}  // namespace maya::rdna_h41i
