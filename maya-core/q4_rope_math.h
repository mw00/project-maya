// Project Maya - Maya-Core
//
// q4_rope_math.h - the RoPE tables' transcendentals (pow, log, cos, sin), evaluated in double precision and
// rounded to float once.
//
// Why: a C library's float functions (powf, cosf, sinf, logf) are not all correctly rounded, and two libraries do not
// agree in their last bits: an Intel build (its own libm) and a glibc build produced different cos/sin rows for the
// same angles, so the engine's RoPE tables - and every hash of them - depended on the library the engine was built
// with. The double forms are accurate to far below half a float ulp, so the single rounding to float gives, in
// practice, the correctly rounded float: the same value on every platform whose double functions are good to a few
// ulps and whose double-to-float conversion rounds to nearest. This is a measured margin, not a proof: two double
// libraries that disagree can only produce different floats for an angle whose exact value lies within that
// disagreement of a float midpoint, and the real model's closest angle still sits 3 double ulps away from one
// (measured over the 33,554,432 values below; 80-bit cos/sin round to the same float as double everywhere). A
// guarantee would need an exact cosine (q4_exact.h has no cos/sin; adding one is the way in).
//
// What it costs: the correctly rounded cos/sin is not what glibc's cosf/sinf return. Over the real model's angle
// set (base 1e7, n_rot 128, positions 0..262143) glibc 2.39's cosf/sinf are one float ulp off the correctly rounded
// value on 390,665 of the 33,554,432 values (1.2%: cos 173,030, sin 217,635), and the llama.cpp dumps the CPU
// reference is judged against (tests/maya-core/oracle) were made with glibc's tables. The reference therefore moves
// about one float ulp from the dumps on the tokens a flipped value touches: --measure shows most act and logits
// groups slightly worse and a few slightly better, still far inside every bar. That is the accepted price of the
// tables not depending on the C library; the numbers are recorded in tests/maya-core/oracle/bars.json, refreshed with
// this change.
//
// Scope: the RoPE tables only. The activation path (sigmoid, SiLU, softplus, the softmax and GDN gate exponentials,
// the CPU backend's SwiGLU) stays on the float C library on purpose: those operators mirror ggml-cpu's, which call
// expf and log1pf, and moving them would move the whole engine's activations away from the reference for no gain in
// what this header exists for (reproducible tables and rotations). They stay platform-dependent.
//
// The formulas, the arguments and their order stay those of the specification, docs/maya-core/SPEC.md 6.2 and
// llama.cpp PR 33626 (MIT), ggml_mrope_cache_init / rope_yarn: theta_scale = powf(freq_base, fl(-2/n_dims)) with
// the exponent itself a float, the four angle components iterated in F32 (one F32 product per pair), cos/sin of
// that float angle, and the yarn factor and correction dimensions on logf. Callers form the arguments exactly as
// those functions do; this header only fixes how the transcendental itself is evaluated. No FMA is formed here (a
// library call and one rounding to float).
//
// Header-only; C++17; <cmath> only.

#pragma once

#include <cmath>

// base^e, with e the float the specification forms: powf in double, rounded to float once
inline float q4r_pow(float base, float e) {
    return (float) std::pow((double) base, (double) e);
}

// log(x), as the rope path uses logf: the yarn attention factor and ggml_rope_yarn_corr_dim
inline float q4r_log(float x) {
    return (float) std::log((double) x);
}

// cos and sin of the F32 angle the iterated products produced
inline float q4r_cos(float x) {
    return (float) std::cos((double) x);
}

inline float q4r_sin(float x) {
    return (float) std::sin((double) x);
}
