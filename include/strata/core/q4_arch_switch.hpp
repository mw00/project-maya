// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// include/strata/core/q4_arch_switch.hpp - unified Phase 1 switch contract (AGENT-RULES-GPU.md §§1-2).
//
// Contract:
//   - Unset environment (STRATA_Q4_ARCH unset/0 and individual switches unset) preserves 0.2.29 default behavior byte-for-byte.
//   - If an individual env var is explicitly set in the environment, honor it directly.
//   - Otherwise, activate exact optimizations when STRATA_Q4_ARCH=1, and activate lossy fast-mode optimizations
//     only when STRATA_Q4_ARCH=1 and neither STRATA_Q4_ARCH_EXACT=1 nor STRATA_EXACT=1 is set.
#pragma once

#include <cstdlib>

namespace strata::core {

inline bool q4_arch_env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline bool q4_arch_env_set(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
}

/// Master switch: STRATA_Q4_ARCH=1 (off when unset or "0").
inline bool q4_arch_enabled() {
    return q4_arch_env_on("STRATA_Q4_ARCH");
}

/// Exact-mode guard: STRATA_Q4_ARCH_EXACT=1 or STRATA_EXACT=1 disables lossy fast-mode paths.
inline bool q4_arch_exact() {
    return q4_arch_env_on("STRATA_Q4_ARCH_EXACT") || q4_arch_env_on("STRATA_EXACT");
}

/// Fast (lossy) mode: STRATA_Q4_ARCH=1 and not exact mode.
inline bool q4_arch_fast() {
    return q4_arch_enabled() && !q4_arch_exact();
}

/// Boolean switch with 0.2.29 default `default_off` (normally false):
/// - If `env_name` is explicitly set, honor it (`!= "0"`).
/// - Otherwise, if `lossy` is false, activate when `STRATA_Q4_ARCH=1`; if `lossy` is true, activate when `STRATA_Q4_ARCH=1` and not exact.
inline bool q4_arch_flag(const char* env_name, bool lossy = false, bool default_off = false) {
    if (env_name != nullptr) {
        if (const char* v = std::getenv(env_name); v != nullptr && v[0] != '\0') {
            return v[0] != '0';
        }
    }
    if (lossy ? q4_arch_fast() : q4_arch_enabled()) return true;
    return default_off;
}

/// Integer switch:
/// - If `env_name` is explicitly set, return std::atoi(v).
/// - Otherwise return `arch_val` when active (exact or fast per `lossy`), else `default_val` (0.2.29 behavior).
inline int q4_arch_int(const char* env_name, int default_val, int arch_val, bool lossy = false) {
    if (env_name != nullptr) {
        if (const char* v = std::getenv(env_name); v != nullptr && v[0] != '\0') {
            return std::atoi(v);
        }
    }
    return (lossy ? q4_arch_fast() : q4_arch_enabled()) ? arch_val : default_val;
}

}  // namespace strata::core
