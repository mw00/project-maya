// Project Maya - qwen4moe
//
// q4_dev_hcfast.h - optional fused hc_combine + grouped RMSNorm interface for GPU decode. Backends that do not
// implement it, repeatable runs, and prompt steps fall back to the two canonical calls.
//
#pragma once

#include "q4_dev.h"
#include "gpu/q4a_gdn.h"
#include "gpu/q4a_hc.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_moe.h"
#include "gpu/q4a_norm.h"

class q4_dev_hcfast_ops {
  public:
    virtual ~q4_dev_hcfast_ops() = default;
    virtual void hc_combine_norm(const q4_launch & l, const q4a_hc_combine & c, const q4a_norm & n) = 0;
    virtual bool shexp_gu_swiglu(const q4_launch & l, const q4a_mm & gate, const q4a_mm & up, float * y) = 0;
    virtual bool shexp_down_swiglu(const q4_launch &, const q4a_mm &, const float *, int32_t) { return false; }
    virtual bool gdn_step_t1(const q4_launch & l, const q4a_gdn & g) = 0;
    virtual bool gdn_conv_prep(const q4_launch &, const q4a_gdn &) { return false; }
    virtual bool moe_pf_up(const q4_launch &, const q4a_moe &) { return false; }
};

inline bool q4_dev_moe_pf_up(q4_dev_ops & ops, const q4_launch & l, const q4a_moe & a) {
    if (auto * f = dynamic_cast<q4_dev_hcfast_ops *>(&ops)) {
        return f->moe_pf_up(l, a);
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
