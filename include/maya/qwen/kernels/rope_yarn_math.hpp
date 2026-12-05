// The maths of rope scaling (linear position interpolation and YaRN), written from the YaRN paper (Peng et al., arXiv 2309.00071)
// with Strata's pair-index convention.
//
//   n_rot   number of rotated dimensions;  pair = 0 .. n_rot/2 - 1 the index of a rotated pair
//   base    the rope base theta;  L (orig_ctx) the context length the model was trained for
//
// Everything here is header-only and usable from host and device code.  The functions are small pieces on purpose: rope_scaling.hpp
// (struct RopeScaling, validation) calls them, and so do the kernels through scaled_angle / ramp.
#pragma once

#include <math.h>

// SYCL: the kernels use sycl::cos / sycl::sin / sycl::log (found by comparing with the previous SYCL kernel's outputs: those are the functions it calls;
// the plain C names compile to a different, less accurate sequence on the Intel GPU).  Everywhere else the C float functions.
#if defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>
#define MAYA_QWEN_YARN_COSF(x) sycl::cos((float)(x))
#define MAYA_QWEN_YARN_SINF(x) sycl::sin((float)(x))
#define MAYA_QWEN_YARN_LOGF(x) sycl::log((float)(x))
#else
#define MAYA_QWEN_YARN_COSF(x) cosf(x)
#define MAYA_QWEN_YARN_SINF(x) sinf(x)
#define MAYA_QWEN_YARN_LOGF(x) logf(x)
#endif

#include "maya/qwen/kernels/rope_scaling_type.hpp"

namespace maya::qwen::kernels::yarn {

// Dimension index at which a rotation count `beta` is reached (float64):  n_dims * ln(L / (beta * 2 pi)) / (2 ln base).
MAYA_QWEN_ROPE_SCALING_HD inline double corr_dim(int n_dims, double n_ctx_orig, double n_rot, double base) {
    const double two_pi = 2.0 * 3.14159265358979323846;
    const double numerator = (double)n_dims * log(n_ctx_orig / (n_rot * two_pi));
    return numerator / (2.0 * log(base));
}

// The factor the rotation angle is shrunk by: 1 for None, freq_scale_in when it is positive, else 1 / factor.
MAYA_QWEN_ROPE_SCALING_HD inline double freq_scale(RopeScalingType type, double freq_scale_in, double factor) {
    if (type == RopeScalingType::None) return 1.0;
    return freq_scale_in > 0.0 ? freq_scale_in : 1.0 / factor;
}

// The attention magnitude scale: attn_factor when ext_factor is 0, else attn_factor * (1 + 0.1 ln(1 / freq_scale)).
MAYA_QWEN_ROPE_SCALING_HD inline double mscale(double ext_factor, double attn_factor, double freq_scale) {
    if (ext_factor == 0.0) return attn_factor;
    return attn_factor * (1.0 + 0.1 * log(1.0 / freq_scale));
}

// Low and high correction dimensions, in pair units: low = max(0, floor(corr_dim(beta_fast))), high = min(n_rot - 1, ceil(corr_dim(beta_slow))).
MAYA_QWEN_ROPE_SCALING_HD inline void corr_dims(int n_rot, double orig_ctx, double beta_fast, double beta_slow, double base, double out[2]) {
    const double lo = floor(corr_dim(n_rot, orig_ctx, beta_fast, base));
    const double hi = ceil(corr_dim(n_rot, orig_ctx, beta_slow, base));
    out[0] = lo > 0.0 ? lo : 0.0;
    const double top = (double)(n_rot - 1);
    out[1] = hi < top ? hi : top;
}

// Ramp over the pair index: 1 (extrapolate) below `low` falling linearly to 0 (interpolate) at `high`.  float32; the 0.001 floor on
// the span keeps the division finite when low == high.
MAYA_QWEN_ROPE_SCALING_HD inline float ramp(float low, float high, int pair) {
    const float span = high - low;
    const float denom = span > 0.001f ? span : 0.001f;
    const float y = ((float)pair - low) / denom;
    const float c = y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y);
    return 1.0f - c;
}

// cos / sin of the angle of one pair, already multiplied by the magnitude scale.  theta_extrap is the unscaled angle;
// mscale_in is the raw attn_factor.  float32 throughout (cosf / sinf / logf of the device's libm).
MAYA_QWEN_ROPE_SCALING_HD inline void scaled_angle(float theta_extrap, float freq_scale, float corr_low, float corr_high, float ext_factor,
                                                float mscale_in, int pair, float& cos_out, float& sin_out) {
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    float mag = mscale_in;
    if (ext_factor != 0.0f) {
        const float mix = ramp(corr_low, corr_high, pair) * ext_factor;
        theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
        mag = mag * (1.0f + 0.1f * MAYA_QWEN_YARN_LOGF(1.0f / freq_scale));
    }
    cos_out = MAYA_QWEN_YARN_COSF(theta) * mag;
    sin_out = MAYA_QWEN_YARN_SINF(theta) * mag;
}

}  // namespace strata::kernels::yarn
