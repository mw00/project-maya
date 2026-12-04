// include/strata/kernels/rope_scaling.hpp - rope scaling: extending the context past the trained one.
//
// WHAT IT IS.  The artifact's RoPE is trained over `orig_ctx` positions (the artifact ships no
// `rope.scaling` keys, so this is a pure runtime feature).  Scaling re-uses positions past that by
// rescaling the rotation angles.  Three types:
//
//   none    freq_scale 1, no correction                      - today's behaviour, exactly
//   linear  Position Interpolation: angles shrunk by 1/factor - every position fits again, all
//           frequencies compressed uniformly
//   yarn    YaRN: high-frequency pairs keep their trained angles (extrapolate), low-frequency
//           pairs are interpolated, and the pairs in between blend - plus a magnitude correction
//           `mscale` that keeps the attention temperature where training put it
//
// THE MATH is the YaRN paper's (Peng et al., arXiv 2309.00071), written once in rope_yarn_math.hpp (namespace strata::kernels::yarn): the
// correction window, the ramp, the interpolation mix and the magnitude correction.  This header keeps the configuration, its validity rule and
// the process constant, and calls those functions.  Every Strata rope kernel speaks in PAIR indices, so the ramp takes the pair index and
// compares it against the correction window directly.
//
// HOW IT REACHES THE ROPE.  Two forms, one config:
//
//   - the TABLE path (the default decode path, the indexer's pooled key) never changes its kernels:
//     scaling is baked into the cos/sin contents by `build_rope_table`, which the parity test checks
//     bit-exactly against a float64 reference;
//   - the ANALYTIC paths (`--native-rope`, the native indexer, prefill) get the resolved constants
//     as kernel arguments.
//
// **PROCESS CONSTANTS, SET ONCE BEFORE CAPTURE.**  A CUDA graph bakes kernel ARGUMENTS at capture
// time, so the scaling must be fixed before `session_init` captures the layers - which is exactly
// the constraint the per-token values already respect by living in device memory (`st.pos_dev`).
// `rope_scaling_set()` is called once from the engine's startup, after CLI and GGUF defaults meet,
// before any graph exists.  There is deliberately no way to change it mid-process: the K already in
// the cache is stored POST-RoPE, so a mid-run change would mix two scalings in one cache.
#pragma once

#include <cmath>

#include "maya/qwen/kernels/rope_scaling_type.hpp"   // RopeScalingType, STRATA_ROPE_SCALING_HD
#include "maya/qwen/kernels/rope_yarn_math.hpp"

namespace maya::qwen::kernels {

/// The float32 constants the ANALYTIC rotation kernels take (`rope_scaled_angle`'s arguments).  The defaults are
/// the identity: freq_scale 1, no correction, magnitude 1 - with them the helper computes `cosf(theta) * 1.0f`
/// on `1.0f * theta`, which is exactly today's unscaled `cosf(theta)` bit for bit.
struct RopeKernelArgs {
    float freq_scale = 1.0f;
    float corr_low = 0.0f;
    float corr_high = 0.0f;
    float ext_factor = 0.0f;
    float attn_factor = 1.0f;
};

/// The one rope configuration, as the CLI flag family and the (future) GGUF rope keys resolve to.
///
/// Default-constructed this is EXACTLY today's engine: freq_scale 1, mscale 1, no correction.  That
/// identity is a regression gate, not a coincidence - the parity test compares the default's table
/// against the pre-scaling builder bit for bit.
struct RopeScaling {
    RopeScalingType type = RopeScalingType::None;
    double freq_base = 1e7;    ///< `rope.freq_base` (the value pinned by `qsa_freq_base()`)
    double factor = 1.0;       ///< `--rope-scale`: how far past the trained context the run goes
    double freq_scale_in = 0;  ///< `--rope-freq-scale`: the raw knob; 0 = 1/factor
    double orig_ctx = 262144;  ///< `--yarn-orig-ctx`: the context the model was trained over
    double ext_factor = 0;     ///< `--yarn-ext-factor`: correction depth; 0 = off, 1 = full YaRN
    double attn_factor = 1.0;  ///< `--yarn-attn-factor`: extra magnitude scale
    double beta_fast = 32.0;   ///< `--yarn-beta-fast`
    double beta_slow = 1.0;    ///< `--yarn-beta-slow`

    /// The angle shrink: 1 means "the trained angles", 1/factor squeezes `factor` positions into the trained range.
    double freq_scale() const { return yarn::freq_scale(type, freq_scale_in, factor); }

    /// The magnitude correction cos and sin are multiplied by; the log term rides on `ext_factor != 0` (not on the type).  With the
    /// default knobs YaRN factor F gives `1 + 0.1*ln(F)` - YaRN's temperature correction.
    double mscale() const { return yarn::mscale(ext_factor, attn_factor, freq_scale()); }

    /// The correction window, in PAIR indices: below `out[0]` pairs extrapolate (keep the trained
    /// angles), above `out[1]` they interpolate, in between they blend.
    void corr_dims(int n_rot, double out[2]) const { yarn::corr_dims(n_rot, orig_ctx, beta_fast, beta_slow, freq_base, out); }

    /// The analytic kernels' constants.  `none` returns the identity constants WHATEVER the other knobs hold -
    /// the table builder ignores them for `none` too, so the two rotation forms cannot disagree there, and an
    /// unscaled run computes exactly what it computed before scaling existed.  Linear/YaRN: the
    /// arguments of the YaRN rotation (`attn_factor` is the raw knob; `rope_scaled_angle` applies the log term when correcting).
    RopeKernelArgs kernel_args(int n_rot) const {
        RopeKernelArgs a;
        if (type == RopeScalingType::None) return a;
        double cd[2];
        corr_dims(n_rot, cd);
        a.freq_scale = (float) freq_scale();
        a.corr_low = (float) cd[0];
        a.corr_high = (float) cd[1];
        a.ext_factor = (float) ext_factor;
        a.attn_factor = (float) attn_factor;
        return a;
    }
};

/// The ramp between extrapolation (1) and interpolation (0), in float32: `1 - clamp((pair - low) / max(0.001, high - low), 0, 1)`.  The 0.001
/// floor on the denominator is part of the contract: `corr_dims` can produce low == high.
MAYA_QWEN_ROPE_SCALING_HD inline float rope_yarn_ramp(float low, float high, int pair) { return yarn::ramp(low, high, pair); }

/// The scaled angle for one pair, float32, the ANALYTIC paths' contract.
///
/// Takes `theta_extrap` - the position times that pair's trained `inv_freq` - and returns cos and sin of the angle to rotate by, with the
/// magnitude correction folded in.  `mscale_in` must be `attn_factor` (the log term is applied inside, where it is per-pair constant).
MAYA_QWEN_ROPE_SCALING_HD inline void rope_scaled_angle(float theta_extrap, float freq_scale, float corr_low, float corr_high, float ext_factor,
                                                     float mscale_in, int pair, float& cos_out, float& sin_out) {
    yarn::scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale_in, pair, cos_out, sin_out);
}

/// The ONE validity rule for a resolved configuration, shared by the engine's startup check and every rotation
/// site that takes the struct, so a bad knob cannot pass one site and trip (or silently NaN) another.  Returns
/// nullptr when the configuration is usable, else what is wrong.  Every value is tested with `std::isfinite`
/// FIRST: a NaN passes every `<`/`<=` range comparison, which is how a `--rope-scale nan` would otherwise slip
/// through.  `none` passes with any knob values - the knobs are inert there (the resolution resets them).
inline const char* rope_scaling_invalid(const RopeScaling& s) {
    if (!std::isfinite(s.freq_base) || s.freq_base <= 1.0) return "the frequency base must be a finite value above 1";
    if (s.type == RopeScalingType::None) return nullptr;
    if (!std::isfinite(s.factor) || s.factor < 1.0) return "the scaling factor must be a finite value >= 1";
    if (!std::isfinite(s.freq_scale_in) || s.freq_scale_in < 0.0)
        return "the frequency scale must be finite and positive (0 = 1/factor)";
    const double fs = s.freq_scale();
    if (!std::isfinite(fs) || fs <= 0.0) return "the resolved frequency scale must be a finite positive value";
    if (!std::isfinite(s.orig_ctx) || s.orig_ctx < 1.0) return "the original (trained) context must be finite and > 0";
    if (!std::isfinite(s.ext_factor) || s.ext_factor < 0.0) return "the YaRN ext factor must be finite and >= 0";
    if (!std::isfinite(s.attn_factor) || s.attn_factor <= 0.0) return "the attention factor must be finite and > 0";
    if (!std::isfinite(s.beta_fast) || s.beta_fast <= 0.0 || !std::isfinite(s.beta_slow) || s.beta_slow <= 0.0)
        return "the YaRN betas must be finite and > 0";
    if (!std::isfinite(s.mscale()) || s.mscale() <= 0.0) return "the resolved magnitude correction must be finite and > 0";
    return nullptr;
}

/// The process's one rope configuration.  Set it ONCE at startup, after the CLI and the model file
/// have agreed on the values and BEFORE `session_init` (which builds the rope table and captures the
/// graphs); read it at table build time and when launching the analytic kernels.  Plain storage, no
/// atomics: one writer on the startup thread, every reader after it.
void rope_scaling_set(const RopeScaling& scaling);
const RopeScaling& rope_scaling();

}  // namespace strata::kernels
