// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// v1244_guards.h - live runtime guards & helpers ported from v1.2.44 (H31):
//   #2251: TP sFFE scratch sized for widest placed routed expert
//   #2250: FP16/FP8 prompt attention flash guard + indexed straddle check
//   #2031: RDNA 4 (gfx12xx) DS4_IQ1_RDNA_PF auto-disable heuristic
//   #2062: Dynamic LDS-budget topk_merge cap (HIP 64 KiB LDS without 4096 clamp)
//   #1935: Bounded MTP lockout probe cooldown (kMtpLockoutProbe = 16)
//   #2166: Per-device GPU swap event fence
//   #2261: Deterministic halfway gradual-underflow IQ1_M delta rounding check
#pragma once

#include "q4_dev.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace maya::exec::v1244 {

// ---- #2251: TP sFFE scratch sizing for widest placed routed expert ----

struct TpFfeLayer {
    bool unsplit      = false;
    int  block_values = 0;  // down-projection block width before 64-value minimum
    int  c            = 1;  // max blocks of one expert on one TP unit
};

inline int tp_layer_unit_ffe(int n_ff_exp, TpFfeLayer layer, int w, int tp_ex_bv = 0, int bn = 0) {
    if (n_ff_exp <= 0) return 0;
    if (layer.unsplit) return n_ff_exp;
    if (tp_ex_bv > 0 && layer.block_values == tp_ex_bv) {
        return std::min(n_ff_exp, std::max(1, bn) * tp_ex_bv);
    }
    const int bv = std::max(layer.block_values, 64);
    const int B  = std::max(1, n_ff_exp / bv);
    const long long take = std::min<long long>(B, std::max<long long>(1LL, (long long) layer.c * std::max(1, w)));
    return static_cast<int>(std::min<long long>(n_ff_exp, take * bv));
}

inline int tp_unit_max_ffe(int n_ff_exp, const std::vector<TpFfeLayer> &layers, int w,
                           int tp_ex_bv = 0, int bn = 0) {
    if (n_ff_exp <= 0) return 0;
    int width = 0;
    for (const auto &layer : layers) {
        width = std::max(width, tp_layer_unit_ffe(n_ff_exp, layer, w, tp_ex_bv, bn));
        if (width >= n_ff_exp) return n_ff_exp;
    }
    return static_cast<int>(std::min<long long>(n_ff_exp, (static_cast<long long>(width) + 63LL) & ~63LL));
}

// ---- #2250: Prompt flash-attention guard against FP16/FP8 attention pipeline ----

struct AttnFlashFlags {
    bool fl_on    = false;
    bool fl_dense = false;
    bool fl_swa   = false;
};

inline AttnFlashFlags attn_prompt_flash_flags(bool prompt_path, bool wrapped, bool flash_enabled,
                                              bool attn_fp8_ok, bool attn_f16_ok, int heads,
                                              int kv_fmt, bool flash_4bit_ok, bool swa_flash_force) {
    const bool base      = prompt_path && !wrapped && flash_enabled && !attn_fp8_ok && !attn_f16_ok;
    const bool kv_ok_32  = kv_fmt < 2 || flash_4bit_ok;
    const bool kv_ok_any = kv_fmt < 2 || ((heads % 32 == 0) && flash_4bit_ok);
    return {
        base && (heads % 32 == 0) && kv_ok_32,
        base && kv_ok_any,
        base && kv_ok_any && (heads >= 16 || swa_flash_force),
    };
}

inline bool attn_chunk_straddles_ix_top(int64_t p0, int T, int kp, int top) {
    if (T <= 0 || kp <= 0 || top < 0) return false;
    return (p0 / kp) <= top && ((p0 + T - 1) / kp) > top;
}

// ---- #2031: RDNA 4 (gfx12xx) DS4_IQ1_RDNA_PF prefill auto heuristic ----

inline int parse_rdna_pf_env(const char *v) {
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0) return 6;
    char *end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') return 6;
    if (x <= 0) return 0;
    return x > 6 ? 6 : static_cast<int>(x);
}

inline bool is_rdna4_arch(const char *arch) {
    if (arch == nullptr) return false;
    return std::strncmp(arch, "gfx12", 5) == 0;
}

inline bool is_rdna3_arch(const char *arch) {
    if (arch == nullptr) return false;
    return std::strncmp(arch, "gfx11", 5) == 0;
}

// Returns effective IQ1 RDNA prefill mode: 0 disables the path.
// On RDNA 4 (gfx12xx), auto mode (6) is disabled (returns 0), while explicit opt-in (1..5) is honored.
inline int select_rdna_iq1_pf_mode(int env_mode, const char *arch, bool rdna4_auto = false) {
    if (env_mode <= 0) return 0;
    if (env_mode >= 1 && env_mode <= 5) {
        return (is_rdna3_arch(arch) || is_rdna4_arch(arch)) ? env_mode : 0;
    }
    // Auto mode (6): enabled on RDNA 3 (gfx11xx); disabled on RDNA 4 (gfx12xx) for DS4 (#2031),
    // re-enabled on RDNA 4 when rdna4_auto is true (Hy4, #2317).
    if (is_rdna4_arch(arch)) return rdna4_auto ? 6 : 0;
    if (is_rdna3_arch(arch)) return 6;
    return 0;
}

// ---- #2062: Dynamic LDS-budget topk_merge cap (HIP 64 KiB LDS without 4096 clamp) ----

// Computes maximum mergeable top-K capacity fitting in lds_bytes (minus overhead_bytes)
// without artificially clamping at 4096 (so HIP 64 KiB LDS can merge >4096 items cleanly).
inline int32_t topk_merge_max_k(size_t lds_bytes, size_t per_item_bytes, size_t overhead_bytes = 1024u) {
    if (per_item_bytes == 0 || lds_bytes <= overhead_bytes) return 0;
    const size_t avail = lds_bytes - overhead_bytes;
    const size_t raw   = avail / per_item_bytes;
    // Round down to multiple of 64 for warp/wavefront alignment.
    const size_t aligned = (raw / 64u) * 64u;
    return static_cast<int32_t>(aligned > 0 ? aligned : raw);
}

// #2062: Compiled-kernel LDS attribute-aware topk_merge cap calculation:
// - Subtracts the compiled kernel's static sharedSizeBytes from device max_smem_bytes.
// - On AMD HIP, avoids CUDA's L1/SMEM carveout opt-in when smem <= max_dyn (no silent 4096 clamp).
// - On CUDA, when set_attribute fails, steps cap down in 256-entry increments from max_dyn / per_item.
struct TopkMergeLdsDecision {
    int32_t cap                = 0;
    size_t  dynamic_lds_bytes  = 0;
    bool    skip_carveout_attr = false;
    bool    stepped_down       = false;
};

inline TopkMergeLdsDecision topk_merge_cap_from_func_attr(size_t max_smem_bytes,
                                                          size_t static_shared_bytes,
                                                          size_t per_item_bytes,
                                                          int32_t requested_cap,
                                                          bool is_hip,
                                                          bool cuda_set_attr_ok = true) {
    TopkMergeLdsDecision out{};
    if (per_item_bytes == 0 || max_smem_bytes <= static_shared_bytes) return out;
    const size_t max_dyn = max_smem_bytes - static_shared_bytes;
    int32_t max_fit = static_cast<int32_t>((max_dyn / per_item_bytes / 64u) * 64u);
    if (max_fit <= 0) max_fit = static_cast<int32_t>(max_dyn / per_item_bytes);
    int32_t cap = requested_cap > 0 ? std::min(requested_cap, max_fit) : max_fit;
    size_t need = static_cast<size_t>(cap) * per_item_bytes;

    if (is_hip) {
        out.cap                = cap;
        out.dynamic_lds_bytes  = need;
        out.skip_carveout_attr = (need <= max_dyn);
        return out;
    }

    if (!cuda_set_attr_ok) {
        // Step down in 256-entry increments instead of jumping straight to 4096.
        const size_t base_smem = 49152u > static_shared_bytes ? (49152u - static_shared_bytes) : 0u;
        int32_t cur = cap;
        while (cur > 256 && static_cast<size_t>(cur) * per_item_bytes > base_smem) {
            cur = (cur > 256) ? (cur - 256) : cur;
            out.stepped_down = true;
        }
        cap  = cur;
        need = static_cast<size_t>(cap) * per_item_bytes;
    }
    out.cap               = cap;
    out.dynamic_lds_bytes = need;
    return out;
}

// ---- #1999: TP prompt ring_n equalization & YOCO MADV_NOHUGEPAGE ----

// Equalizes ring_n and ring_parts across members of a TP group before allocating prompt
// rings so uneven VRAM splits never cause branch divergence across ranks.
inline void equalize_tp_ring_n(std::vector<int32_t> &ring_n, std::vector<int32_t> &ring_parts) {
    if (ring_n.size() <= 1u) return;
    int32_t min_n = ring_n[0];
    for (size_t i = 1; i < ring_n.size(); ++i) {
        if (ring_n[i] < min_n) min_n = ring_n[i];
    }
    for (int32_t &v : ring_n) v = min_n;
    if (ring_parts.size() == ring_n.size()) {
        int32_t min_p = ring_parts[0];
        for (size_t i = 1; i < ring_parts.size(); ++i) {
            if (ring_parts[i] < min_p) min_p = ring_parts[i];
        }
        for (int32_t &v : ring_parts) v = min_p;
    }
}

// Advises Linux not to back YOCO host backup buffers with Transparent Huge Pages,
// eliminating synchronous MADV_HUGEPAGE compaction stalls on first prefill (#1999).
inline bool advise_yoco_nohugepage(void *ptr, size_t bytes) {
#if defined(__linux__) && defined(MADV_NOHUGEPAGE)
    if (ptr == nullptr || bytes == 0u) return false;
    const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr) & ~static_cast<uintptr_t>(4095u);
    const uintptr_t p1 = (reinterpret_cast<uintptr_t>(ptr) + bytes + 4095u) & ~static_cast<uintptr_t>(4095u);
    if (p1 <= p0) return false;
    return ::madvise(reinterpret_cast<void *>(p0), static_cast<size_t>(p1 - p0), MADV_NOHUGEPAGE) == 0;
#else
    (void) ptr;
    (void) bytes;
    return true;
#endif
}

// ---- #1935: Bounded MTP lockout probe cooldown (kMtpLockoutProbe = 16) ----

inline constexpr int32_t kMtpLockoutProbe = 16;

struct MtpLockoutGuard {
    float   floor_rate     = 0.25f;
    int32_t lockout_probe  = kMtpLockoutProbe;
    bool    locked_out     = false;
    int32_t steps_skipped  = 0;
    int32_t probes_issued  = 0;
    float   ema_accept     = 1.0f;

    bool should_draft() {
        if (!locked_out) return true;
        if (steps_skipped >= lockout_probe) {
            // Bounded re-probe after kMtpLockoutProbe skipped target steps.
            steps_skipped = 0;
            ++probes_issued;
            return true;
        }
        ++steps_skipped;
        return false;
    }

    void record_outcome(int32_t accepted, int32_t drafted) {
        if (drafted <= 0) return;
        const float rate = static_cast<float>(accepted) / static_cast<float>(drafted);
        ema_accept = 0.7f * ema_accept + 0.3f * rate;
        if (rate >= floor_rate) {
            locked_out    = false;
            steps_skipped = 0;
        } else if (ema_accept < floor_rate) {
            locked_out = true;
        }
    }

    void reset() {
        locked_out    = false;
        steps_skipped = 0;
        probes_issued = 0;
        ema_accept    = 1.0f;
    }
};

// ---- #2166: Per-device swap event fence ----

class PerDeviceSwapFence {
public:
    explicit PerDeviceSwapFence(int n_devices = 0) : dev_mu_(static_cast<size_t>(std::max(n_devices, 0))) {}

    void reset(int n_devices) {
        std::vector<std::mutex> next(static_cast<size_t>(std::max(n_devices, 0)));
        dev_mu_.swap(next);
        fence_count_ = 0;
    }

    // Fence device `dev`'s copy queue after compute queue before overwriting a VRAM expert slot,
    // and after copy completes, make compute queue wait before reading the new slot.
    void begin_swap(q4_dev_ops &ops, int dev) {
        if (dev < 0) return;
        if (static_cast<size_t>(dev) < dev_mu_.size()) {
            dev_mu_[static_cast<size_t>(dev)].lock();
        }
        const q4_launch q_comp{dev, q4_queue_compute};
        const q4_launch q_copy{dev, q4_queue_copy};
        const int ev = ops.event_record(q_comp);
        try {
            ops.event_wait(q_copy, ev);
        } catch (...) {
            ops.event_free(ev);
            if (static_cast<size_t>(dev) < dev_mu_.size()) {
                dev_mu_[static_cast<size_t>(dev)].unlock();
            }
            throw;
        }
        ops.event_free(ev);
    }

    void end_swap(q4_dev_ops &ops, int dev) {
        if (dev < 0) return;
        const q4_launch q_comp{dev, q4_queue_compute};
        const q4_launch q_copy{dev, q4_queue_copy};
        const int ev = ops.event_record(q_copy);
        try {
            ops.event_wait(q_comp, ev);
            ops.event_free(ev);
            ++fence_count_;
        } catch (...) {
            ops.event_free(ev);
            if (static_cast<size_t>(dev) < dev_mu_.size()) {
                dev_mu_[static_cast<size_t>(dev)].unlock();
            }
            throw;
        }
        if (static_cast<size_t>(dev) < dev_mu_.size()) {
            dev_mu_[static_cast<size_t>(dev)].unlock();
        }
    }

    uint64_t fence_count() const { return fence_count_; }

private:
    std::vector<std::mutex> dev_mu_;
    uint64_t                fence_count_ = 0;
};

// ---- #2261: Deterministic halfway gradual-underflow IQ1_M delta rounding check ----

// Distinguishes separate rounding: float(d * grid_val) + float(d * delta)
// vs fused rounding: fma(d, grid_val + delta, 0.0f) under gradual underflow / halfway cases.
inline float iq1m_ref_term(float d, float grid_val, float delta, bool fused) {
    if (fused) {
        return std::fma(d, grid_val + delta, 0.0f);
    }
    const float a = d * grid_val;
    const float b = d * delta;
    return a + b;
}

inline bool iq1m_halfway_disambiguate(float (*candidate)(float d, float grid_val, float delta),
                                      bool expect_fused) {
    // Deterministic halfway case near gradual underflow where separate vs fused rounding can diverge.
    const float d        = std::ldexp(1.0f, -126) * 1.5f;  // near FLT_MIN
    const float grid_val = 1.0f;
    const float delta    = 0.125f;
    const float got      = candidate(d, grid_val, delta);
    const float want     = iq1m_ref_term(d, grid_val, delta, expect_fused);
    return std::memcmp(&got, &want, sizeof(float)) == 0;
}

}  // namespace maya::exec::v1244
