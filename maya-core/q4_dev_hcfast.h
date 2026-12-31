// Project Maya - Maya-Core
//
// q4_dev_hcfast.h - optional fused hc_combine + grouped RMSNorm interface for GPU decode. Backends that do not
// implement it, repeatable runs, and prompt steps fall back to the two canonical calls.
//
#pragma once

#include <cstdlib>
#include <cstring>

#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "gpu/q4a_gdn.h"
#include "gpu/q4a_hc.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_moe.h"
#include "gpu/q4a_norm.h"

// Fast-mode compact BF16 MoE prefill intermediates (never active under --repeatable):
//   0 = off (F32 intermediates everywhere)
//   1 = BF16 gate_up -> fused SwiGLU in down rotation (F32 down -> moe_comb)
//   2 = BF16 gate_up -> fused SwiGLU in down rotation AND BF16 down -> moe_comb_bf16 (default)
inline int q4_moe_bf16_mode() {
    static const int mode = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_MOE_BF16");
        if (e == nullptr || e[0] == '\0') {
            return 2;
        }
        if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0) {
            return 0;
        }
        if (std::strcmp(e, "1") == 0) {
            return 1;
        }
        return 2;
    }();
    return mode;
}

struct q4a_win_commit {
    const uint8_t * rec            = nullptr;
    const int32_t * argmax_in      = nullptr;
    int32_t *       out_buf        = nullptr;  // [0..T-1]: argmax ids, [T]: committed keep (1..T)
    uint8_t *       slot_dst       = nullptr;
    const uint8_t * win_base       = nullptr;
    uint64_t        slot_bytes     = 0;
    uint32_t        off_tok        = 0;
    int32_t         T              = 0;
    int32_t         kpool          = 0;
    uint32_t        kraw_row_bytes = 0;
    int32_t         n_qsa          = 0;
    uint64_t        pool_off[16]   = {};
    const uint8_t * kraw_base[16]  = {};
};

inline bool q4_dev_moe_pf_up(q4_dev_ops & ops, const q4_launch & l, const q4a_moe & a) {
    return ops.moe_pf_up(l, a);
}

inline bool q4_dev_moe_pf_up_bf16(q4_dev_ops & ops, const q4_launch & l, const q4a_moe & a) {
    return ops.moe_pf_up_bf16(l, a);
}

inline bool q4_dev_moe_pf_down_bf16(q4_dev_ops & ops, const q4_launch & l, const q4a_moe & a, bool gu_bf16,
                                    const q4a_fb & comb) {
    return ops.moe_pf_down_bf16(l, a, gu_bf16, comb);
}

inline bool q4_dev_gdn_step_t1(q4_dev_ops & ops, const q4_launch & l, const q4a_gdn & g) {
    return ops.gdn_step_t1(l, g);
}

inline bool q4_dev_gdn_conv_prep(q4_dev_ops & ops, const q4_launch & l, const q4a_gdn & g) {
    return ops.gdn_conv_prep(l, g);
}

inline bool q4_dev_gdn_pf_compact_ok(q4_dev_ops & ops, const q4_launch & l, const q4a_gdn & g) {
    return ops.gdn_pf_compact_ok(l, g);
}

inline bool q4_dev_gdn_out_rot_mm(q4_dev_ops & ops, const q4_launch & l, const q4a_gdn & g, const q4a_mm & a) {
    return ops.gdn_out_rot_mm(l, g, a);
}

inline bool q4_dev_shexp_gu_swiglu(q4_dev_ops & ops, const q4_launch & l, const q4a_mm & gate, const q4a_mm & up,
                                   float * y) {
    return ops.shexp_gu_swiglu(l, gate, up, y);
}

inline bool q4_dev_shexp_down_swiglu(q4_dev_ops & ops, const q4_launch & l, const q4a_mm & down, const float * shgu,
                                     int32_t ld_shgu) {
    return ops.shexp_down_swiglu(l, down, shgu, ld_shgu);
}

inline bool q4_dev_shexp_pf_fused(q4_dev_ops & ops, const q4_launch & l, const q4a_mm & gate, const q4a_mm & up,
                                  const q4a_mm & down) {
    return ops.shexp_pf_fused(l, gate, up, down);
}

inline bool q4_dev_embed_raw_supported(q4_dev_ops & ops, uint32_t type) {
    return ops.embed_raw_supported(type);
}

inline bool q4_dev_embed_raw(q4_dev_ops & ops, const q4_launch & l, const uint8_t * raw, uint32_t type,
                             uint64_t row_bytes, int32_t T, int32_t n_embd, int32_t hc, float * res) {
    return ops.embed_raw(l, raw, type, row_bytes, T, n_embd, hc, res);
}

inline void q4_dev_hc_combine_norm(q4_dev_ops & ops, const q4_launch & l, const q4a_hc_combine & c,
                                   const q4a_norm & n) {
    ops.hc_combine_norm(l, c, n);
}

inline bool q4_dev_hc_dec_fused_ok(q4_dev_ops & ops, const q4_launch & l) {
    return ops.hc_dec_fused_ok(l);
}

inline bool q4_dev_hc_norm_down_inj(q4_dev_ops & ops, const q4_launch & l, const q4a_norm & n, const q4a_mm & down,
                                    const q4a_mm & inj, float * rstd_out) {
    return ops.hc_norm_down_inj(l, n, down, inj, rstd_out);
}

inline bool q4_dev_hc_up_mix_recomp(q4_dev_ops & ops, const q4_launch & l, const q4a_hc_mix & m, const float * res,
                                    const float * nw, int32_t w_groups, const float * rstd) {
    return ops.hc_up_mix_recomp(l, m, res, nw, w_groups, rstd);
}

inline bool q4_dev_fitq_moe_down_hc(q4_dev_ops & ops, const q4_launch & l, const q4a_moe & a, const float * hc_inj) {
    return ops.fitq_moe_down_hc(l, a, hc_inj);
}

inline bool q4_dev_fitq_moe_down_hc_norm(q4_dev_ops & ops, const q4_launch & l, const q4a_moe & a,
                                         const q4a_hc_combine & c, const q4a_norm & n) {
    return ops.fitq_moe_down_hc_norm(l, a, c, n);
}

inline bool q4_dev_fitq_moe_down_split(q4_dev_ops & ops, const q4_launch & l, const q4a_moe & a, int phase) {
    return ops.fitq_moe_down_split(l, a, phase);
}

inline bool q4_dev_window_commit(q4_dev_ops & ops, const q4_launch & l, const q4a_win_commit & a) {
    return ops.window_commit(l, a);
}
