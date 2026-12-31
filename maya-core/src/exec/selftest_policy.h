// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// selftest_policy.h - Shared-core #1803 ROCm/backend startup fast-path selftest
// exact-fallback policy:
//   - When a fast path was enabled automatically by a backend default and its exact
//     byte-for-byte self-check fails cleanly, disable that fast path (plus dependent
//     paths), log one clear warning naming the reason & env override, and continue on
//     the exact reference path (tolerances are never loosened).
//   - When explicitly opted in by user env, fail fast (throw) rather than silently
//     masking regressions.
//   - Supports deterministic fault injection via MAYA_CHECK_FAIL / MAYA_DS4_CHECK_FAIL.
#pragma once

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace maya::exec {

enum class FastPathOrigin : uint8_t {
    DefaultAuto = 0,
    ExplicitEnv = 1,
};

struct FastPathCheckDecision {
    bool        enabled   = true;
    bool        fell_back = false;
    std::string warning;
};

inline bool selftest_fault_injected(const std::string &check_name, const char *fault_env_override = nullptr) {
    const char *raw = fault_env_override;
    if (!raw) raw = std::getenv("MAYA_CHECK_FAIL");
    if (!raw || !*raw) raw = std::getenv("MAYA_DS4_CHECK_FAIL");
    if (!raw || !*raw) raw = std::getenv("DS4_CHECK_FAIL");
    if (!raw || !*raw) return false;

    std::string target = check_name;
    for (char &c : target) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    const std::string spec(raw);
    size_t at = 0;
    while (at <= spec.size()) {
        const size_t comma = spec.find(',', at);
        std::string item = spec.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        while (!item.empty() && std::isspace(static_cast<unsigned char>(item.front()))) item.erase(item.begin());
        while (!item.empty() && std::isspace(static_cast<unsigned char>(item.back()))) item.pop_back();
        for (char &c : item) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (item == "all" || item == "1" || (!target.empty() && item == target)) {
            return true;
        }
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    return false;
}

inline FastPathCheckDecision evaluate_fast_path_selftest(const std::string &check_name,
                                                         const std::string &env_var_name,
                                                         FastPathOrigin origin,
                                                         bool exact_check_passed,
                                                         const std::string &failure_detail = "",
                                                         const char *fault_env_override = nullptr) {
    FastPathCheckDecision d{};
    const bool injected = selftest_fault_injected(check_name, fault_env_override);
    const bool ok = exact_check_passed && !injected;
    if (ok) {
        d.enabled   = true;
        d.fell_back = false;
        return d;
    }

    const std::string why = injected ? "fault-injected via MAYA_CHECK_FAIL"
                                     : (failure_detail.empty() ? "exact byte-for-byte mismatch" : failure_detail);

    if (origin == FastPathOrigin::ExplicitEnv) {
        throw std::runtime_error("maya-core selftest '" + check_name + "' failed under explicit " +
                                 env_var_name + "=1: " + why);
    }

    d.enabled   = false;
    d.fell_back = true;
    d.warning   = "maya-core: warning: default fast path '" + check_name + "' failed exact self-check (" + why +
                  "); falling back to exact reference path (set " + env_var_name + "=1 to require it)";
    return d;
}

}  // namespace maya::exec
