// Project Maya - qwen4moe
//
// gpu/q4a_moe_exl3.h - argument struct for the fast fused EXL3 MUL1 MoE + router pipeline (repeatable off;
// gpu/q4k_moe_exl3.h, gpu/q4g_moe_exl3.cu):
//   1) q4k_route_gemv_f16   merged gate_inp + shexp_gate_inp F16 GEMV (with fast sigmoid on shexp_gate)
//   2) q4k_moe_route_fast   fast FP32 softmax + top-k + shared expert slot append + expert run grouping + counter zero
//   3) q4k_moe_dp4a_a       4-tile-per-warp dp4a gate+up + Hadamard + SwiGLU + pre-rotated act_had for down
//   4) q4k_moe_dp4a_b       4-tile-per-warp dp4a down + Hadamard + svh + weighted slot combine into out
// Plain struct passed by value as kernel arguments; no device code or vendor headers.
#pragma once

#include "q4a_moe.h"

#include <cstdint>

constexpr int q4a_moe_exl3_max_slots = 72;  // T <= 8, slots_per_tok <= 9 (k_il <= 8 + 1 shared expert)

// Offsets inside q4a_moe_exl3::meta (int32_t array)
constexpr int q4a_moe_meta_run_exp   = 0;    // [72]
constexpr int q4a_moe_meta_run_off   = 72;   // [72]
constexpr int q4a_moe_meta_run_len   = 144;  // [72]
constexpr int q4a_moe_meta_run_slots = 216;  // [72]
constexpr int q4a_moe_meta_n_runs    = 288;  // [1]
constexpr int q4a_moe_meta_cpu_njobs = 290;  // [1]: missed RAM-expert jobs dispatched to CPU RPC (0 = none)
constexpr int q4a_moe_meta_cpu_seq   = 291;  // [1]: monotonic req_seq rung for this layer
constexpr int q4a_moe_meta_ctr_a     = 320;  // [S_tot * (n_ff / 128)]

struct q4a_moe_cpu_job {
    int32_t tok;
    int32_t exp;
    float   wt;
    int32_t pad;
};

// Host-mapped (pinned portable zero-copy) doorbell shared between a CUDA decode graph and spinning CPU AVX-512
// workers. Separate 128B cache lines prevent false sharing between GPU posted writes and CPU polling.
struct alignas(128) q4a_moe_cpu_rpc {
    uint32_t        req_seq;
    uint32_t        pad0[31];
    uint32_t        done_seq;
    uint32_t        pad1[31];
    uint32_t        gpu_seq;
    int32_t         layer;
    int32_t         T;
    int32_t         n_embd;
    int32_t         n_ff;
    int32_t         n_jobs;
    int32_t         pad2[26];
    q4a_moe_cpu_job jobs[64];
    float           x[8 * 4096];
    float           out[8 * 4096];
};

struct q4a_moe_exl3 {
    const float *    x          = nullptr;  // [T][ldx]
    int32_t          ldx        = 0;
    const uint16_t * gate_inp   = nullptr;  // [ne][n_embd] F16
    const uint16_t * shexp_gate = nullptr;  // [n_embd] F16 (or nullptr if !has_sh)

    q4a_route_x      gate;
    q4a_route_x      up;
    q4a_route_x      down;
    int32_t          K_gu       = 4;
    int32_t          K_d        = 4;

    int32_t          has_sh     = 0;
    const uint8_t *  sh_gate    = nullptr;
    const uint16_t * sh_g_suh   = nullptr;
    const uint16_t * sh_g_svh   = nullptr;
    const uint8_t *  sh_up      = nullptr;
    const uint16_t * sh_u_suh   = nullptr;
    const uint16_t * sh_u_svh   = nullptr;
    const uint8_t *  sh_down    = nullptr;
    const uint16_t * sh_d_suh   = nullptr;
    const uint16_t * sh_d_svh   = nullptr;

    float *          out        = nullptr;  // [T][ldo]
    int32_t          ldo        = 0;
    uint32_t *       counts     = nullptr;  // [ne] optional routing counts

    int32_t          T          = 0;        // 1 .. 8
    int32_t          ne         = 0;        // <= 256
    int32_t          k0         = 0;        // <= 8
    int32_t          k_il       = 0;        // <= k0
    int32_t          n_embd     = 0;        // multiple of 128
    int32_t          n_ff       = 0;        // multiple of 128

    // Device workspace (filled by backend)
    float *          logits     = nullptr;  // [T][ne]
    float *          sg         = nullptr;  // [T]
    int32_t *        meta       = nullptr;  // see q4a_moe_meta_* offsets; ctr_b follows ctr_a at ctr_b_off
    int32_t          ctr_b_off  = 0;
    float *          wts        = nullptr;  // [S_tot]
    float *          gu_g       = nullptr;  // [S_tot * n_ff]
    float *          gu_u       = nullptr;  // [S_tot * n_ff]
    float *          act_had    = nullptr;  // [S_tot * n_ff]
    float *          d_out      = nullptr;  // [S_tot * n_embd]

    // Optional zero-copy CPU RPC offload for RAM-tier experts during CUDA-graph decode/verify (T <= 8):
    const uint8_t *   cpu_mask  = nullptr;  // [ne] device byte mask: 1 = RAM expert computed on CPU
    q4a_moe_cpu_rpc * cpu_rpc   = nullptr;  // host-mapped doorbell shared with spinning CPU workers
    int32_t           layer     = 0;        // planned layer index
    // Optional RAM/file tier mask: 1 = non-VRAM expert; routed runs sort these first so PCIe overlaps VRAM compute.
    const uint8_t *   ram_mask  = nullptr;  // [ne] device byte mask: 1 = non-VRAM expert
};

// Batched Tensor-Core EXL3 MUL1 MoE prefill (T > 8, K = 1..8, cb == 2, ne <= 256, sm_70+).
// Routes all T tokens on device, builds BM=64 per-expert tiles, runs fused Stage A (gate+up+SwiGLU+down.suh+H128),
// Stage B (down+H128+svh*wt -> d_out[slot]), and deterministic slot+shared combine into out.
struct q4a_moe_exl3_prefill {
    const float *    x           = nullptr;  // [T][ldx]
    int32_t          ldx         = 0;
    const float *    logits      = nullptr;  // [T][ne] router logits
    q4a_route_x      gate;
    q4a_route_x      up;
    q4a_route_x      down;
    int32_t          K_gu        = 4;
    int32_t          K_d         = 4;

    const float *    sh_out      = nullptr;  // optional [T][n_embd] shared expert output
    const float *    sh_gate     = nullptr;  // optional [T] shared expert sigmoid gate
    float *          out         = nullptr;  // [T][ldo]
    int32_t          ldo         = 0;
    uint32_t *       counts      = nullptr;  // [ne] optional routing counts

    int32_t          T           = 0;
    int32_t          ne          = 0;        // <= 256
    int32_t          k0          = 0;        // <= 8
    int32_t          k_il        = 0;        // <= k0
    int32_t          n_embd      = 0;        // multiple of 128
    int32_t          n_ff        = 0;        // multiple of 128
    int32_t          max_tiles   = 0;

    // Device workspace (act_h = B_ACT [S * n_ff], d_out = B_DOWN [S * n_embd]; rest filled by backend)
    float *          act_h       = nullptr;  // [S * n_ff] FP32 pre-rotated activation for down
    float *          d_out       = nullptr;  // [S * n_embd] weighted expert output per slot
    float *          wts         = nullptr;  // [S]
    float *          sorted_wt   = nullptr;  // [S]
    int32_t *        exp_cnt     = nullptr;  // [256]
    int32_t *        exp_off     = nullptr;  // [257]
    int32_t *        exp_cur     = nullptr;  // [256]
    int32_t *        tile_e      = nullptr;  // [max_tiles]
    int32_t *        tile_pos    = nullptr;  // [max_tiles]
    int32_t *        tile_m      = nullptr;  // [max_tiles]
    int32_t *        n_tiles     = nullptr;  // [2]: [0] = total tiles, [1] = act_h overflow flag
    int32_t *        sel         = nullptr;  // [S]
    int32_t *        sorted_slot = nullptr;  // [S]

    // Optional hybrid CPU+GPU prefill split (phase 0 = all-in-one GPU; 1 = route+plan+scatter, 2 = stage A+B,
    // 3 = cpu_scatter+combine). All host pointers live in pinned mapped host memory (zero extra VRAM).
    int32_t          phase         = 0;
    const uint8_t *  cpu_mask      = nullptr;  // [ne]: 1 = CPU computes expert (plan emits 0 GPU tiles)
    int32_t *        h_exp_cnt     = nullptr;  // [ne] optional host-mapped mirror of exp_cnt
    int32_t *        h_exp_off     = nullptr;  // [ne+1] optional host-mapped mirror of exp_off
    int32_t *        h_sorted_slot = nullptr;  // [S] optional host-mapped mirror of sorted_slot
    float *          h_sorted_wt   = nullptr;  // [S] optional host-mapped mirror of sorted_wt
    const uint16_t * cpu_out_f16   = nullptr;  // [cpu_n_slots * n_embd] FP16 weighted CPU expert outputs
    const int32_t *  cpu_out_slot  = nullptr;  // [cpu_n_slots] destination slot indices in d_out
    int32_t          cpu_n_slots   = 0;

    // Optional async double-buffered H2D DMA staging for RAM-tier experts (filled by host forward, executed by backend).
    const int32_t *         ram_ids       = nullptr;  // [n_ram] expert indices residing in pinned host RAM
    const uint8_t * const * ram_gate      = nullptr;  // [n_ram] pinned host pointers to gate weights
    const uint8_t * const * ram_up        = nullptr;  // [n_ram] pinned host pointers to up weights
    const uint8_t * const * ram_down      = nullptr;  // [n_ram] pinned host pointers to down weights
    int32_t                 n_ram         = 0;
    uint8_t *               dma_buf       = nullptr;  // optional idle arena slice for DMA staging (0 extra VRAM)
    uint64_t                dma_buf_bytes = 0;
};
