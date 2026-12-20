// Strata's own device kernels for the Hy4-Flash GGUF engine (clean-room: written from the model's maths and the
// block-format spec, not from llama.cpp / ggml code). Namespace strata::hy4_flash::own.
#pragma once

#include <cstdint>

// A pause inside a single-thread doorbell wait. __nanosleep exists from sm_70; on sm_6x the loop simply spins (correct,
// merely busier), which keeps the cuda12 package that serves Pascal buildable.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define STRATA_HY4_NAP(ns) ((void) 0)
#else
#define STRATA_HY4_NAP(ns) __nanosleep(ns)
#endif

#include <atomic>

namespace strata::hy4_flash::own {

/// Acquire load / release store of a flag word shared with another thread or a device (host code; MSVC has no
/// __atomic_* builtins, and its volatile accesses are ordered by the fences here).
template <class T> inline T load_acquire(const volatile T* p) {
#if defined(_MSC_VER)
    const T v = *p;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}
template <class T> inline void store_release(volatile T* p, T x) {
#if defined(_MSC_VER)
    std::atomic_thread_fence(std::memory_order_release);
    *p = x;
#else
    __atomic_store_n(p, x, __ATOMIC_RELEASE);
#endif
}

/// out[r][c] = x[r][c] * rsqrt(mean_c(x[r][c]^2) + eps) * (w ? w[c] : 1) for `rows` rows of `cols` floats.
/// `out` may be `x` (in place). fp32 throughout; the sum of squares is a fixed-shape reduction (one block a row), so a
/// row's bits do not depend on `rows` or on the launch.
void rms_norm_block(const float* x, const float* w, float* out, std::int64_t rows, std::int64_t cols, float eps,
                    void* stream);

/// In place, weighted: `rms_norm_block(x, w, x, ...)`. (Kept as the name the call sites already use.)
void rms_norm_weighted_wide(float* x, const float* w, std::int64_t rows, std::int64_t cols, float eps, void* stream);

/// The Hy4 router: sigmoid gating with a selection bias.  Defined by the model, not by any implementation:
///   p_e = 1 / (1 + exp(-logit_e));   rank experts by p_e + bias_e (bias == nullptr: 0), larger first, an exact tie in
///   float32 going to the LOWER expert index;   the k best, best first, are ids[t*k + r];
///   weights[t*k + r] = p_{id_r} / max(sum_r p_{id_r}, 2^-14) * scale   (the UNBIASED p; scale 0 behaves as 1).
/// True for k == 16 and k <= n_expert <= 4096.
bool router_sigmoid_supported(int n_expert, int k);

/// `logits` [n_tok, n_expert] F32; outputs `ids` int32 [n_tok, k], `weights` F32 [n_tok, k]. One block a row: a row's
/// result does not depend on the other rows or the launch. No allocation, no synchronisation; invalid use throws
/// std::invalid_argument.
void router_sigmoid(const float* logits, const float* bias, std::int32_t* ids, float* weights, int n_expert, int k,
                    int n_tok, float scale, void* stream);

}  // namespace strata::hy4_flash::own
