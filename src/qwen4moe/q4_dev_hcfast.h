// Project Maya - qwen4moe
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

class q4_dev_hcfast_ops {
  public:
    virtual ~q4_dev_hcfast_ops() = default;
    virtual void hc_combine_norm(const q4_launch & l, const q4a_hc_combine & c, const q4a_norm & n) = 0;
    virtual bool shexp_gu_swiglu(const q4_launch & l, const q4a_mm & gate, const q4a_mm & up, float * y) = 0;
    virtual bool shexp_down_swiglu(const q4_launch &, const q4a_mm &, const float *, int32_t) { return false; }
    virtual bool shexp_pf_fused(const q4_launch &, const q4a_mm &, const q4a_mm &, const q4a_mm &) { return false; }
    virtual bool gdn_step_t1(const q4_launch & l, const q4a_gdn & g) = 0;
    virtual bool gdn_conv_prep(const q4_launch &, const q4a_gdn &) { return false; }
    virtual bool gdn_pf_compact_ok(const q4_launch &, const q4a_gdn &) { return false; }
    virtual bool gdn_out_rot_mm(const q4_launch &, const q4a_gdn &, const q4a_mm &) { return false; }
    virtual bool moe_pf_up(const q4_launch &, const q4a_moe &) { return false; }
    virtual bool moe_pf_up_bf16(const q4_launch &, const q4a_moe &) { return false; }
    virtual bool moe_pf_down_bf16(const q4_launch &, const q4a_moe &, bool /*gu_bf16*/, const q4a_fb & /*comb*/) {
        return false;
    }
    virtual bool hc_dec_fused_ok(const q4_launch &) { return false; }
    virtual bool hc_norm_down_inj(const q4_launch &, const q4a_norm & /*n*/, const q4a_mm & /*down*/,
                                  const q4a_mm & /*inj*/, float * /*rstd_out*/) {
        return false;
    }
    virtual bool hc_up_mix_recomp(const q4_launch &, const q4a_hc_mix & /*m*/, const float * /*res*/,
                                  const float * /*nw*/, int32_t /*w_groups*/, const float * /*rstd*/) {
        return false;
    }
    virtual bool fitq_moe_down_hc(const q4_launch &, const q4a_moe & /*a*/, const float * /*hc_inj*/) {
        return false;
    }
    virtual bool fitq_moe_down_hc_norm(const q4_launch &, const q4a_moe & /*a*/, const q4a_hc_combine & /*c*/,
                                       const q4a_norm & /*n*/) {
        return false;
    }
    virtual bool fitq_moe_down_split(const q4_launch &, const q4a_moe & /*a*/, int /*phase*/) { return false; }
    virtual bool window_commit(const q4_launch &, const q4a_win_commit & /*a*/) { return false; }
    virtual bool embed_raw_supported(uint32_t /*type*/) const { return false; }
    virtual bool embed_raw(const q4_launch &, const uint8_t *, uint32_t, uint64_t, int32_t, int32_t, int32_t,
                           float *) {
        return false;
    }
    virtual void set_head_hi4(bool /*on*/) {}
};

inline bool q4_dev_moe_pf_up(q4_dev_ops & ops, const q4_launch & l, const q4a_moe & a) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->moe_pf_up(l, a);
    }
    return false;
}

inline bool q4_dev_moe_pf_up_bf16(q4_dev_ops & ops, const q4_launch & l, const q4a_moe & a) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->moe_pf_up_bf16(l, a);
    }
    return false;
}

inline bool q4_dev_moe_pf_down_bf16(q4_dev_ops & ops, const q4_launch & l, const q4a_moe & a, bool gu_bf16,
                                    const q4a_fb & comb) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->moe_pf_down_bf16(l, a, gu_bf16, comb);
    }
    return false;
}

inline bool q4_dev_gdn_step_t1(q4_dev_ops & ops, const q4_launch & l, const q4a_gdn & g) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->gdn_step_t1(l, g);
    }
    return false;
}

inline bool q4_dev_gdn_conv_prep(q4_dev_ops & ops, const q4_launch & l, const q4a_gdn & g) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->gdn_conv_prep(l, g);
    }
    return false;
}

inline bool q4_dev_gdn_pf_compact_ok(q4_dev_ops & ops, const q4_launch & l, const q4a_gdn & g) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->gdn_pf_compact_ok(l, g);
    }
    return false;
}

inline bool q4_dev_gdn_out_rot_mm(q4_dev_ops & ops, const q4_launch & l, const q4a_gdn & g, const q4a_mm & a) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->gdn_out_rot_mm(l, g, a);
    }
    return false;
}

inline bool q4_dev_shexp_gu_swiglu(q4_dev_ops & ops, const q4_launch & l, const q4a_mm & gate, const q4a_mm & up,
                                   float * y) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->shexp_gu_swiglu(l, gate, up, y);
    }
    return false;
}

inline bool q4_dev_shexp_down_swiglu(q4_dev_ops & ops, const q4_launch & l, const q4a_mm & down, const float * shgu,
                                     int32_t ld_shgu) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->shexp_down_swiglu(l, down, shgu, ld_shgu);
    }
    return false;
}

inline bool q4_dev_shexp_pf_fused(q4_dev_ops & ops, const q4_launch & l, const q4a_mm & gate, const q4a_mm & up,
                                  const q4a_mm & down) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->shexp_pf_fused(l, gate, up, down);
    }
    return false;
}

inline bool q4_dev_embed_raw_supported(q4_dev_ops & ops, uint32_t type) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->embed_raw_supported(type);
    }
    return false;
}

inline bool q4_dev_embed_raw(q4_dev_ops & ops, const q4_launch & l, const uint8_t * raw, uint32_t type,
                             uint64_t row_bytes, int32_t T, int32_t n_embd, int32_t hc, float * res) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->embed_raw(l, raw, type, row_bytes, T, n_embd, hc, res);
    }
    return false;
}

inline void q4_dev_hc_combine_norm(q4_dev_ops & ops, const q4_launch & l, const q4a_hc_combine & c,
                                   const q4a_norm & n) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        f->hc_combine_norm(l, c, n);
        return;
    }
    q4a_hc h{};
    h.combine = c;
    ops.hc_combine(l, h);
    ops.norm(l, n);
}

inline bool q4_dev_hc_dec_fused_ok(q4_dev_ops & ops, const q4_launch & l) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->hc_dec_fused_ok(l);
    }
    return false;
}

inline bool q4_dev_hc_norm_down_inj(q4_dev_ops & ops, const q4_launch & l, const q4a_norm & n, const q4a_mm & down,
                                    const q4a_mm & inj, float * rstd_out) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->hc_norm_down_inj(l, n, down, inj, rstd_out);
    }
    return false;
}

inline bool q4_dev_hc_up_mix_recomp(q4_dev_ops & ops, const q4_launch & l, const q4a_hc_mix & m, const float * res,
                                    const float * nw, int32_t w_groups, const float * rstd) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->hc_up_mix_recomp(l, m, res, nw, w_groups, rstd);
    }
    return false;
}

inline bool q4_dev_fitq_moe_down_hc(q4_dev_ops & ops, const q4_launch & l, const q4a_moe & a, const float * hc_inj) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->fitq_moe_down_hc(l, a, hc_inj);
    }
    return false;
}

inline bool q4_dev_fitq_moe_down_hc_norm(q4_dev_ops & ops, const q4_launch & l, const q4a_moe & a,
                                         const q4a_hc_combine & c, const q4a_norm & n) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->fitq_moe_down_hc_norm(l, a, c, n);
    }
    return false;
}

inline bool q4_dev_fitq_moe_down_split(q4_dev_ops & ops, const q4_launch & l, const q4a_moe & a, int phase) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->fitq_moe_down_split(l, a, phase);
    }
    return false;
}

inline bool q4_dev_window_commit(q4_dev_ops & ops, const q4_launch & l, const q4a_win_commit & a) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->window_commit(l, a);
    }
    return false;
}

inline void q4_dev_set_head_hi4(q4_dev_ops & ops, bool on) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        f->set_head_hi4(on);
    }
}
