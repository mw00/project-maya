// Project Maya - qwen4moe
//
// gpu/q4a_gdn.h - the argument struct of the gated DeltaNet kernels (docs/qwen4moe/GPU_DESIGN.md 4.9; bodies in
// gpu/q4k_gdn.h, launchers in gpu/q4g_gdn.cu and sycl/q4s_gdn.cpp). One q4a_gdn describes one GDN layer of one step;
// the five kernels of the layer read the parts they need:
//   gdn_conv   qkv -> x (and x_raw), the conv window of the slot updated
//   gdn_prep   x: q and k L2-normed in place; b, al -> beta, g
//   gdn_scan   x, beta, g -> o, the state of the slot updated (decode and the canonical prefill)
//   gdn_wy     the same as gdn_scan in the chunked WY form (fast prefill, repeatable off), through the scratch wy
//   gdn_out    o, z -> y: the gated RMSNorm per value head (ssm_norm, sigmoid(z)), the input of mm(ssm_out)
// The projections before (mm qkvz, mm ba) and after (mm ssm_out) are q4a_mm launches of G3 / G4.
//
// Layouts (the reference's, q4_ref.cpp gdn_layer):
//   qkv   [T][ld_qkv]  cd = 2*kd + vd channels: q (Hk heads of S), k (Hk heads of S), v (Hv heads of S); with the
//                      merged qkvz matmul ld_qkv = cd + vd and z = qkv + cd
//   x     [T][cd]      the convolved channels (silu), the same order; gdn_prep L2-normalises q and k in place
//   beta  [T][Hv]      sigmoid(b);  g [T][Hv]: softplus(alpha + dt[h]) * a[h]
//   o     [T][vd]      the delta rule's output, head h at h*S (row j of the state gives o[h*S + j])
//   y     [T][ld_y]    the gated norm of o
//   conv window, per slot: [cd][dc - 1] floats (the last dc - 1 inputs of each channel, oldest first);
//   state, per slot:       [Hv][S][S] floats, row j = value dim j, column i = key dim i (design 3.7).
// The live sizes come from the step record (seq.step->T, seq.step->slot), so a captured graph replays with a new T;
// grids are sized for seq.T_cap. Plain struct (pointers, integers, floats), passed by value (rule R12).
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - build_layer_attn_linear (qwen4exp.cpp:1095-1225),
// build_delta_net / ggml_gated_delta_net_ext (dnb.cpp:8-51, ops.cpp:11440-11481). The code here is written for this
// engine.

#pragma once

#include "q4a_common.h"

#include <cstdint>

// The chunk of the WY form (tokens per chunk and head) and the floats of the WY scratch per (chunk, value head):
// Wk [C][S], Uv [C][S], Wq [C][C], eG [C], dC [C] (gpu/q4k_gdn.h, q4k_gdn_wy_mat).
#define Q4A_GDN_WY_C 64

struct q4a_gdn {
    q4a_seq   seq;              // T = seq.step->T (<= seq.T_cap), slot = seq.step->slot
    q4a_state st;               // st.off: this layer's conv window in a slot (q4_state_layout::conv[il])
    uint64_t  ssm_off;          // this layer's state in a slot, bytes from the slot's start (q4_state_layout::ssm[il])
    int32_t   Hk, Hv, S, dc;    // key heads, value heads, head size, conv taps
    float     eps;              // f_norm_rms_eps (the L2 norm uses eps / S, the output norm eps)

    const float * qkv;   int32_t ld_qkv;  // [T][ld_qkv]: q | k | v channels (cd), from mm(qkvz) or mm(qkv)
    const float * z;     int32_t ld_z;    // [T][ld_z]: the output gate inputs (vd)
    const float * b;     int32_t ld_b;    // [T][ld_b]: the beta logits (Hv), from mm(ba) or mm(beta)
    const float * al;    int32_t ld_al;   // [T][ld_al]: alpha (Hv)

    const float * conv_w;   // [cd][dc]: ssm_conv1d
    const float * dt;       // [Hv]: ssm_dt
    const float * a;        // [Hv]: ssm_a (-exp(A_log))
    const float * norm_w;   // [S]: ssm_norm

    float * x;              // [T][cd]: the conv output, then q and k normalised (gdn_prep)
    float * x_raw;          // [T][cd] or nullptr: the conv output before silu (tests)
    float * beta;           // [T][Hv]
    float * g;              // [T][Hv]
    float * o;              // [T][vd]
    float * y;   int32_t ld_y;  // [T][ld_y]: the gated norm (gdn_out)
    float * wy;             // the WY scratch (gdn_wy): q4a_gdn_wy_floats(Hv, S, T_cap) floats
    uint64_t wy_floats;     // its size
    float *   conv_snaps   = nullptr;  // optional [T-1][cd][dc-1] conv-state snapshots after tokens 0..T-2
    uint8_t * ssm_src_base = nullptr;  // optional pre-step single-slot state base (reads ssm_src_base + ssm_off, writes st.base)
    uint32_t  fuse_out     = 0u;       // fast prefill WY: when != 0, fuse conv+prep + BF16 WY + gdn_out into a.y
};

// ---------------------------------------------------------------------------------------------------------------
// sizes and addresses, for host and device

Q4A_HD int32_t q4a_gdn_kd(const q4a_gdn & a) { return a.Hk * a.S; }
Q4A_HD int32_t q4a_gdn_vd(const q4a_gdn & a) { return a.Hv * a.S; }
Q4A_HD int32_t q4a_gdn_cd(const q4a_gdn & a) { return 2 * a.Hk * a.S + a.Hv * a.S; }

// floats of the WY scratch per (chunk, value head), and for a step of up to T_cap tokens
Q4A_HD uint64_t q4a_gdn_wy_block(int32_t S) {
    const uint64_t c = Q4A_GDN_WY_C;
    return 2u * c * (uint64_t) S + c * c + 2u * c;
}

Q4A_HD uint64_t q4a_gdn_wy_floats(int32_t Hv, int32_t S, int32_t T_cap) {
    const uint64_t chunks = ((uint64_t) T_cap + Q4A_GDN_WY_C - 1) / Q4A_GDN_WY_C;
    return chunks * (uint64_t) Hv * q4a_gdn_wy_block(S);
}

// the conv window [cd][dc - 1] and the state [Hv][S][S] of slot s
Q4A_HD float * q4a_gdn_conv_state(const q4a_gdn & a, int32_t s) {
    return reinterpret_cast<float *>(q4a_state_at(a.st, s));
}

Q4A_HD float * q4a_gdn_ssm(const q4a_gdn & a, int32_t s) {
    return reinterpret_cast<float *>(a.st.base + (uint64_t) s * a.st.slot_bytes + a.ssm_off);
}

Q4A_HD float * q4a_gdn_conv_win(const q4a_gdn & a, int32_t snap) {
    return reinterpret_cast<float *>(q4a_state_win_at(a.st, snap));
}

Q4A_HD float * q4a_gdn_ssm_win(const q4a_gdn & a, int32_t snap) {
    return reinterpret_cast<float *>(a.st.win + (uint64_t) snap * a.st.slot_bytes + a.ssm_off);
}

// Fast fused GDN decode/verify path (repeatable off, S == 128, F16 or F32 beta/alpha projections):
// merges beta+alpha GEMV with sigmoid/softplus, fuses conv1d+silu+Q/K L2-norm, runs coalesced float4
// warp-shuffle scan with zero barriers, and runs per-head gated RMSNorm.
struct q4a_gdn_fast {
    q4a_gdn       g{};
    const float * x_in      = nullptr;  // [T][ld_x]: layer input (B_CUR) for beta/alpha projections
    int32_t       ld_x      = 0;
    int32_t       n_embd    = 0;        // E (multiple of 8)
    const void *  beta_w    = nullptr;  // [Hv][n_embd] F16 or F32
    const void *  alpha_w   = nullptr;  // [Hv][n_embd] F16 or F32
    int32_t       ba_is_f32 = 0;        // 1: F32 weights, 0: F16 weights
};
