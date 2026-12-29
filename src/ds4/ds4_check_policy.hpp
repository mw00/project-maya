// src/ds4/ds4_check_policy.hpp - startup self-check fallback policy for optional fast paths in maya-ds4.
//
// Optional fast paths (DS4_HC_FUSE, DS4_HC_MSN, DS4_DECODE_TRIM, DS4_ROUTE_FUSE) run exact byte-for-byte
// startup self-checks against the reference kernels they replace.
//
// Policy:
// - When a fast path was enabled automatically by a backend default (e.g. HIP defaults in v1.2.21) and its
//   self-check fails cleanly (for instance a 1-ULP FMA scheduling difference on a newer ROCm/LLVM compiler),
//   disable that fast path (and any fast path depending on it), emit one clear `ds4:` warning line, and
//   continue loading on the exact reference path. Never loosen the check to a tolerance silently.
// - When the user explicitly opted in via the corresponding env variable (e.g. MAYA_DS4_HC_MSN=1), keep
//   the startup abort on check failure: never run an unchecked/mismatched fast path and never silently
//   downgrade an explicit opt-in or CI regression test.
#pragma once

#include <cstring>
#include <functional>
#include <string>

namespace maya::ds4::selfcheck {

struct State {
    bool hc_fuse = false;
    bool hc_fuse_win = false;
    bool hc_fuse_explicit = false;
    bool hc_msn_on = false;
    bool hc_msn_explicit = false;
    int decode_trim = 0;
    bool decode_trim_explicit = false;
    bool route_fuse = false;
    bool route_fuse_win = false;
    bool route_fuse_explicit = false;
};

struct Hooks {
    std::function<bool(std::string& err)> hc_fuse_1;
    std::function<bool(std::string& err)> hc_fuse_win;
    std::function<bool(std::string& err)> hc_msn;
    std::function<bool(std::string& err)> trim_q8;
    std::function<bool(std::string& err)> trim_copy;
    std::function<bool(std::string& err)> route_fuse_1;
    std::function<bool(std::string& err)> route_fuse_win;
    std::function<void(const std::string& line)> warn;
    std::function<void(const std::string& line)> fail;
};

// Matches `name` (or "all") in a comma-separated fault-injection env value (MAYA_DS4_CHECK_FAIL / DS4_CHECK_FAIL).
inline bool fail_injected(const char* env, const char* name) {
    if (env == nullptr || env[0] == '\0' || name == nullptr || name[0] == '\0') return false;
    const size_t nlen = std::strlen(name);
    const char* p = env;
    while (*p != '\0') {
        while (*p == ',' || *p == ' ' || *p == '\t') ++p;
        if (*p == '\0') break;
        const char* start = p;
        while (*p != '\0' && *p != ',') ++p;
        const char* end = p;
        while (end > start && (end[-1] == ' ' || end[-1] == '\t')) --end;
        const size_t len = (size_t) (end - start);
        if ((len == 3 && std::memcmp(start, "all", 3) == 0) || (len == nlen && std::memcmp(start, name, nlen) == 0))
            return true;
    }
    return false;
}

inline bool run_optional_checks(State& s, const Hooks& h, std::string& err) {
    auto emit_warn = [&](const std::string& line) {
        if (h.warn) h.warn(line);
    };
    auto emit_fail = [&](const std::string& line) {
        if (h.fail) h.fail(line);
    };

    if (s.hc_fuse && !s.hc_fuse_win) {
        if (h.hc_fuse_1 && !h.hc_fuse_1(err)) {
            if (s.hc_fuse_explicit) {
                emit_fail("ds4: " + err + " (FAILED)");
                return false;
            }
            s.hc_fuse = false;
            s.hc_fuse_win = false;
            emit_warn("ds4: warning: " + err +
                      " -- falling back to the exact HC path (hc_fuse off; set MAYA_DS4_HC_FUSE=0 to skip or "
                      "MAYA_DS4_HC_FUSE=1 to require it)");
            err.clear();
        }
    } else if (s.hc_fuse_win) {
        if (h.hc_fuse_win && !h.hc_fuse_win(err)) {
            if (s.hc_fuse_explicit) {
                emit_fail("ds4: " + err + " (FAILED)");
                return false;
            }
            s.hc_fuse = false;
            s.hc_fuse_win = false;
            if (s.hc_msn_on && s.hc_msn_explicit) {
                err = "DS4_HC_MSN=1 needs DS4_HC_FUSE=2, whose self-check failed (" + err + ")";
                emit_fail("ds4: " + err + " (FAILED)");
                return false;
            }
            const bool dropped_msn = s.hc_msn_on;
            if (dropped_msn) s.hc_msn_on = false;
            emit_warn("ds4: warning: " + err + " -- falling back to the exact HC path (hc_fuse" +
                      (dropped_msn ? " and hc_msn" : "") +
                      " off; set MAYA_DS4_HC_FUSE=0 to skip or MAYA_DS4_HC_FUSE=2 to require it)");
            err.clear();
        }
    }

    if (s.hc_msn_on) {
        if (h.hc_msn && !h.hc_msn(err)) {
            if (s.hc_msn_explicit) {
                emit_fail("ds4: " + err + " (FAILED)");
                return false;
            }
            s.hc_msn_on = false;
            emit_warn("ds4: warning: " + err +
                      " -- falling back to the exact HC path (hc_msn off; set MAYA_DS4_HC_MSN=0 to skip or "
                      "MAYA_DS4_HC_MSN=1 to require it)");
            err.clear();
        }
    }

    if ((s.decode_trim & 3) != 0) {
        if (h.trim_q8 && !h.trim_q8(err)) {
            if (s.decode_trim_explicit) {
                emit_fail("ds4: " + err + " (FAILED)");
                return false;
            }
            s.decode_trim &= ~3;
            emit_warn("ds4: warning: " + err +
                      " -- falling back to the exact q8 path (DS4_DECODE_TRIM bits 1|2 off; set MAYA_DS4_DECODE_TRIM=0 "
                      "to skip or set it explicitly to require it)");
            err.clear();
        }
    }

    if ((s.decode_trim & 12) != 0) {
        if (h.trim_copy && !h.trim_copy(err)) {
            if (s.decode_trim_explicit) {
                emit_fail("ds4: " + err + " (FAILED)");
                return false;
            }
            s.decode_trim &= ~12;
            emit_warn("ds4: warning: " + err +
                      " -- falling back to standard copy/hand-off path (DS4_DECODE_TRIM bits 4|8 off; set "
                      "MAYA_DS4_DECODE_TRIM=0 to skip or set it explicitly to require it)");
            err.clear();
        }
    }

    if (s.route_fuse) {
        if (h.route_fuse_1 && !h.route_fuse_1(err)) {
            if (s.route_fuse_explicit) {
                emit_fail("ds4: " + err + " (FAILED)");
                return false;
            }
            s.route_fuse = false;
            s.route_fuse_win = false;
            emit_warn("ds4: warning: " + err +
                      " -- falling back to the exact routing path (route_fuse off; set MAYA_DS4_ROUTE_FUSE=0 to skip "
                      "or set it explicitly to require it)");
            err.clear();
        }
    }

    if (s.route_fuse_win) {
        if (h.route_fuse_win && !h.route_fuse_win(err)) {
            if (s.route_fuse_explicit) {
                emit_fail("ds4: " + err + " (FAILED)");
                return false;
            }
            s.route_fuse = false;
            s.route_fuse_win = false;
            emit_warn("ds4: warning: " + err +
                      " -- falling back to the exact routing path (route_fuse off; set MAYA_DS4_ROUTE_FUSE=0 to skip "
                      "or set it explicitly to require it)");
            err.clear();
        }
    }

    return true;
}

}   // namespace maya::ds4::selfcheck
