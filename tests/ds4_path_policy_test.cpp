// tests/ds4_path_policy_test.cpp - CPU-only checks for the DeepSeek prompt path calibration and selection seam.
#include "../src/ds4/ds4_path_policy.hpp"

#include <cmath>
#include <cstdio>
#include <string>

using maya::ds4::PathFlowCalibration;
using maya::ds4::PathSpreadCalibration;
using maya::ds4::path_calibration_parse;
using maya::ds4::path_calibration_text;
using maya::ds4::path_size_class;
using maya::ds4::should_use_flow_path;

#define CHECK(expr) \
    do { \
        if (!(expr)) { \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); \
            return 1; \
        } \
    } while (0)

int main() {
    CHECK(path_size_class(2) == 0 && path_size_class(31) == 0);
    CHECK(path_size_class(32) == 1 && path_size_class(127) == 1);
    CHECK(path_size_class(128) == 2 && path_size_class(511) == 2);
    CHECK(path_size_class(512) == 3 && path_size_class(2048) == 3);

    PathFlowCalibration calibration;
    CHECK(calibration.factor_for_size_class(0) == 1.0);
    calibration.observe_size_class(path_size_class(11), 3.0);
    CHECK(calibration.factor_for_size_class(0) == 3.0);
    CHECK(calibration.factor_for_size_class(path_size_class(513)) == 1.0);
    CHECK(calibration.factor_for_size_class(path_size_class(129)) == 1.0);
    // A slow 11-token first call must not turn the 513-token flow estimate from 1s into 3s,
    // wrongly selecting 2s windows. This uses the same feedback and decision as pick_path.
    CHECK(should_use_flow_path(calibration.factor_for_size_class(path_size_class(513)), 2.0, 1.0, 0.9));

    calibration.observe_size_class(path_size_class(513), 2.0);
    CHECK(calibration.factor_for_size_class(3) == 2.0);
    CHECK(calibration.factor_for_size_class(0) == 3.0);
    CHECK(calibration.factor_for_size_class(2) == 1.0);
    calibration.observe_size_class(3, 8.0);
    CHECK(std::abs(calibration.factor_for_size_class(3) - 3.8) < 1e-12);

    // Windows can still win, with or without flow observations for that size class.
    CHECK(!should_use_flow_path(calibration.factor_for_size_class(path_size_class(129)), 0.5, 0.95, 0.9));
    CHECK(!should_use_flow_path(calibration.factor_for_size_class(path_size_class(513)), 2.0, 0.95, 0.9));
    CHECK(!should_use_flow_path(4.0, 1.5, 0.5, 0.9));
    CHECK(should_use_flow_path(4.0, 3.0, 0.5, 0.9));  // cold weights keep the twofold safeguard
    CHECK(should_use_flow_path(4.0, 4.0, 0.95, 0.9)); // ties still favor flow

    PathFlowCalibration extremes;
    extremes.observe_size_class(0, 100.0);
    extremes.observe_size_class(1, 0.0);
    CHECK(extremes.factor_for_size_class(0) == 8.0);
    CHECK(extremes.factor_for_size_class(1) == 0.25);
    CHECK(extremes.factor_for_size_class(2) == 1.0);

    // The picks' spread: each class its own, an unmeasured one the nearest measured (the smaller on a tie).
    PathSpreadCalibration spread;
    CHECK(spread.spread_for_size_class(1) == 1.0);
    spread.observe_size_class(path_size_class(131), 0.4);
    CHECK(spread.spread_for_size_class(2) == 0.4);
    CHECK(spread.spread_for_size_class(0) == 0.4 && spread.spread_for_size_class(1) == 0.4 && spread.spread_for_size_class(3) == 0.4);
    // A long prompt's tiny spread stays in its own class: the short turns after it keep theirs.
    spread.observe_size_class(path_size_class(1900), 0.015);
    CHECK(spread.spread_for_size_class(3) == 0.015);
    CHECK(spread.spread_for_size_class(2) == 0.4 && spread.spread_for_size_class(1) == 0.4);
    spread.observe_size_class(0, 0.9);
    CHECK(spread.spread_for_size_class(1) == 0.9);   // (classes 0 and 2 as near: the smaller)
    spread.observe_size_class(2, 0.1);                // (a running mean of the log)
    CHECK(std::abs(spread.spread_for_size_class(2) - std::exp(0.7 * std::log(0.4) + 0.3 * std::log(0.1))) < 1e-12);
    spread.observe_size_class(1, 0.0);
    spread.observe_size_class(1, -3.0);
    CHECK(spread.observations[1] == 0);
    spread.observe_size_class(1, 1e9);
    CHECK(spread.spread_for_size_class(1) == 1e3);

    // The times file's line: written and read back, a class not measured stays so, a bad line changes nothing.
    PathFlowCalibration kf;
    PathSpreadCalibration ks;
    CHECK(path_calibration_text(kf, ks) == "m - - - - k - - - -");
    ks.observe_size_class(1, 0.5);
    ks.observe_size_class(2, 0.25);
    kf.observe_size_class(2, 1.5);
    const std::string line = path_calibration_text(kf, ks);
    CHECK(line == "m - 0.5 0.25 - k - - 1.5 -");
    PathFlowCalibration rf;
    PathSpreadCalibration rs;
    CHECK(path_calibration_parse(line, rf, rs));
    CHECK(rs.spread_for_size_class(1) == 0.5 && rs.spread_for_size_class(2) == 0.25 && rs.observations[0] == 0);
    CHECK(rf.factor_for_size_class(2) == 1.5 && rf.factor_for_size_class(1) == 1.0 && rf.observations[2] == 1);
    CHECK(path_calibration_text(rf, rs) == line);
    rs.observe_size_class(2, 1.0);                    // (a read value is one observation: the next run moves it)
    CHECK(std::abs(rs.spread_for_size_class(2) - std::exp(0.7 * std::log(0.25))) < 1e-12);
    for (const char* bad : {"", "m - - - -", "m - 0.5 0.25 - k - - 1.5", "m - 0.5 0.25 - k - - 1.5 - 7", "k - - - - m - - - -",
                            "m - x 0.25 - k - - 1.5 -", "m - 0 0.25 - k - - 1.5 -", "m - 0.5 0.25 - k - - 99 -",
                            "m - nan 0.25 - k - - 1.5 -"}) {
        PathFlowCalibration bf;
        PathSpreadCalibration bs;
        CHECK(!path_calibration_parse(bad, bf, bs));
        CHECK(path_calibration_text(bf, bs) == "m - - - - k - - - -");
    }

    std::puts("ds4 path policy: class boundaries, per-class feedback, baseline fallback, the picks' spread, the times file's line and window selection passed");
}
