// tests/ds4_check_policy_test.cpp - unit tests for maya-ds4 optional fast-path self-check fallback policy.
#include "../src/ds4/ds4_check_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using maya::ds4::selfcheck::Hooks;
using maya::ds4::selfcheck::State;
using maya::ds4::selfcheck::fail_injected;
using maya::ds4::selfcheck::run_optional_checks;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "ds4_check_policy_test FAIL: %s\n", msg);
        std::exit(1);
    }
}

struct Trace {
    std::vector<std::string> ran;
    std::vector<std::string> warns;
    std::vector<std::string> fails;
};

Hooks make_hooks(Trace& tr, const char* inject) {
    Hooks h;
    auto mk = [&](const char* name) {
        return [&tr, inject, name](std::string& err) {
            tr.ran.emplace_back(name);
            if (fail_injected(inject, name)) {
                err = std::string(name) + " check on CUDA0: injected mismatch";
                return false;
            }
            return true;
        };
    };
    h.hc_fuse_1 = mk("hc_fuse");
    h.hc_fuse_win = mk("hc_fuse");
    h.hc_msn = mk("hc_msn");
    h.trim_q8 = mk("trim_q8");
    h.trim_copy = mk("trim_copy");
    h.route_fuse_1 = mk("route_fuse");
    h.route_fuse_win = mk("route_fuse");
    h.warn = [&](const std::string& line) { tr.warns.push_back(line); };
    h.fail = [&](const std::string& line) { tr.fails.push_back(line); };
    return h;
}

State hip_default_state() {
    State s;
    s.hc_fuse = true;
    s.hc_fuse_win = true;
    s.hc_fuse_explicit = false;
    s.hc_msn_on = true;
    s.hc_msn_explicit = false;
    s.decode_trim = 15;
    s.decode_trim_explicit = false;
    return s;
}

void test_fail_injected_parser() {
    require(!fail_injected(nullptr, "hc_msn"), "nullptr must not match");
    require(!fail_injected("", "hc_msn"), "empty must not match");
    require(!fail_injected("hc_msn", nullptr), "null name must not match");
    require(!fail_injected("hc_msn", ""), "empty name must not match");
    require(fail_injected("hc_msn", "hc_msn"), "exact match");
    require(!fail_injected("hc_ms", "hc_msn"), "prefix must not match");
    require(!fail_injected("hc_msn_extra", "hc_msn"), "superstring must not match");
    require(fail_injected("hc_fuse, hc_msn , trim_q8", "hc_msn"), "comma list with spaces");
    require(fail_injected("hc_fuse, hc_msn , trim_q8", "trim_q8"), "comma list last item");
    require(!fail_injected("hc_fuse, hc_msn , trim_q8", "trim_copy"), "absent item");
    require(fail_injected("all", "hc_msn"), "all matches hc_msn");
    require(fail_injected("hc_fuse,all", "trim_copy"), "all in list matches trim_copy");
}

void test_all_pass_keeps_defaults() {
    State s = hip_default_state();
    Trace tr;
    std::string err;
    require(run_optional_checks(s, make_hooks(tr, nullptr), err), "all pass should succeed");
    require(err.empty(), "err must be empty on pass");
    require(s.hc_fuse && s.hc_fuse_win && s.hc_msn_on && s.decode_trim == 15, "all defaults remain enabled");
    require(tr.warns.empty() && tr.fails.empty(), "no warnings or failures on pass");
    require(tr.ran.size() == 4, "all 4 default-on checks ran");
}

void test_default_hc_msn_mismatch_falls_back() {
    State s = hip_default_state();
    Trace tr;
    std::string err;
    require(run_optional_checks(s, make_hooks(tr, "hc_msn"), err), "default hc_msn mismatch must not abort");
    require(err.empty(), "err cleared after fallback");
    require(!s.hc_msn_on, "hc_msn_on turned off");
    require(s.hc_fuse && s.hc_fuse_win && s.decode_trim == 15, "other fast paths stay on");
    require(tr.warns.size() == 1, "exactly one warning line");
    require(tr.fails.empty(), "no abort failure line");
    require(tr.warns[0].find("ds4: warning:") == 0, "warning starts with ds4: warning:");
    require(tr.warns[0].find("MAYA_DS4_HC_MSN") != std::string::npos, "warning mentions MAYA_DS4_HC_MSN");
}

void test_explicit_hc_msn_mismatch_aborts() {
    State s = hip_default_state();
    s.hc_msn_explicit = true;
    Trace tr;
    std::string err;
    require(!run_optional_checks(s, make_hooks(tr, "hc_msn"), err), "explicit hc_msn mismatch must abort");
    require(!err.empty(), "err populated on abort");
    require(tr.warns.empty(), "no fallback warning on abort");
    require(tr.fails.size() == 1, "one failure line on abort");
}

void test_default_hc_fuse_mismatch_disables_hc_msn_too() {
    State s = hip_default_state();
    Trace tr;
    std::string err;
    require(run_optional_checks(s, make_hooks(tr, "hc_fuse"), err), "default hc_fuse mismatch must not abort");
    require(err.empty(), "err cleared");
    require(!s.hc_fuse && !s.hc_fuse_win && !s.hc_msn_on, "hc_fuse, hc_fuse_win, and dependent hc_msn_on all off");
    require(s.decode_trim == 15, "decode_trim unaffected");
    require(tr.warns.size() == 1, "single warning line for hc_fuse + dependent hc_msn");
    require(tr.warns[0].find("hc_msn") != std::string::npos, "warning notes hc_msn also turned off");
    for (const std::string& r : tr.ran) require(r != "hc_msn", "hc_msn check must be skipped when hc_fuse fell back");
}

void test_default_hc_fuse_mismatch_with_explicit_hc_msn_aborts() {
    State s = hip_default_state();
    s.hc_msn_explicit = true;
    Trace tr;
    std::string err;
    require(!run_optional_checks(s, make_hooks(tr, "hc_fuse"), err),
            "default hc_fuse failure must abort when hc_msn was explicitly requested");
    require(err.find("DS4_HC_MSN=1 needs DS4_HC_FUSE=2") != std::string::npos, "err explains dependency");
    require(tr.fails.size() == 1, "one failure line");
}

void test_explicit_hc_fuse_mismatch_aborts() {
    State s = hip_default_state();
    s.hc_fuse_explicit = true;
    Trace tr;
    std::string err;
    require(!run_optional_checks(s, make_hooks(tr, "hc_fuse"), err), "explicit hc_fuse mismatch must abort");
    require(!err.empty() && tr.fails.size() == 1 && tr.warns.empty(), "abort details recorded");
}

void test_default_trim_q8_and_trim_copy_independent_fallbacks() {
    {
        State s = hip_default_state();
        Trace tr;
        std::string err;
        require(run_optional_checks(s, make_hooks(tr, "trim_q8"), err), "default trim_q8 mismatch falls back");
        require(s.decode_trim == 12, "bits 1|2 cleared, bits 4|8 kept");
        require(s.hc_fuse && s.hc_msn_on, "HC paths unaffected");
        require(tr.warns.size() == 1 && tr.fails.empty(), "one warning");
    }
    {
        State s = hip_default_state();
        Trace tr;
        std::string err;
        require(run_optional_checks(s, make_hooks(tr, "trim_copy"), err), "default trim_copy mismatch falls back");
        require(s.decode_trim == 3, "bits 4|8 cleared, bits 1|2 kept");
        require(tr.warns.size() == 1 && tr.fails.empty(), "one warning");
    }
    {
        State s = hip_default_state();
        Trace tr;
        std::string err;
        require(run_optional_checks(s, make_hooks(tr, "all"), err), "all default-on checks failing still starts");
        require(!s.hc_fuse && !s.hc_fuse_win && !s.hc_msn_on && s.decode_trim == 0, "every default-on fast path off");
        require(tr.warns.size() == 3 && tr.fails.empty(), "3 warnings (hc_fuse+msn, trim_q8, trim_copy)");
    }
}

void test_explicit_decode_trim_aborts() {
    for (const char* which : {"trim_q8", "trim_copy"}) {
        State s = hip_default_state();
        s.decode_trim_explicit = true;
        Trace tr;
        std::string err;
        require(!run_optional_checks(s, make_hooks(tr, which), err), "explicit decode_trim must abort");
        require(!err.empty() && tr.fails.size() == 1 && tr.warns.empty(), "abort details");
    }
}

void test_route_fuse_default_vs_explicit() {
    {
        State s;
        s.route_fuse = true;
        s.route_fuse_win = true;
        s.route_fuse_explicit = false;
        Trace tr;
        std::string err;
        require(run_optional_checks(s, make_hooks(tr, "route_fuse"), err), "default route_fuse falls back");
        require(!s.route_fuse && !s.route_fuse_win && tr.warns.size() == 1 && tr.fails.empty(), "route_fuse off");
    }
    {
        State s;
        s.route_fuse = true;
        s.route_fuse_win = true;
        s.route_fuse_explicit = true;
        Trace tr;
        std::string err;
        require(!run_optional_checks(s, make_hooks(tr, "route_fuse"), err), "explicit route_fuse aborts");
        require(!err.empty() && tr.fails.size() == 1 && tr.warns.empty(), "explicit route_fuse abort");
    }
}

}   // namespace

int main() {
    test_fail_injected_parser();
    test_all_pass_keeps_defaults();
    test_default_hc_msn_mismatch_falls_back();
    test_explicit_hc_msn_mismatch_aborts();
    test_default_hc_fuse_mismatch_disables_hc_msn_too();
    test_default_hc_fuse_mismatch_with_explicit_hc_msn_aborts();
    test_explicit_hc_fuse_mismatch_aborts();
    test_default_trim_q8_and_trim_copy_independent_fallbacks();
    test_explicit_decode_trim_aborts();
    test_route_fuse_default_vs_explicit();
    std::printf("ds4_check_policy_test: PASS (10 cases)\n");
    return 0;
}
