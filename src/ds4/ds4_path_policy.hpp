#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace maya::ds4 {

// The prompt-size classes used by the path predictor: 2-31, 32-127, 128-511, and 512+ tokens.
inline int path_size_class(int tokens) {
    return tokens < 32 ? 0 : tokens < 128 ? 1 : tokens < 512 ? 2 : 3;
}

// Per-size-class flow feedback. An unmeasured prompt-size class uses the calibrated baseline factor one.
struct PathFlowCalibration {
    static constexpr int kSizeClassCount = 4;

    std::array<double, kSizeClassCount> factors{{1, 1, 1, 1}};
    std::array<int64_t, kSizeClassCount> observations{};

    // Return this prompt-size class's factor without borrowing another class's fixed-cost ratio.
    double factor_for_size_class(int size_class) const {
        if (size_class < 0 || size_class >= kSizeClassCount || observations[(size_t) size_class] == 0) return 1.0;
        return factors[(size_t) size_class];
    }

    // Learn a clipped, smoothed flow factor within this prompt-size class.
    void observe_size_class(int size_class, double ratio) {
        if (size_class < 0 || size_class >= kSizeClassCount) return;
        ratio = std::min(8.0, std::max(0.25, ratio));
        const size_t i = (size_t) size_class;
        factors[i] = observations[i] == 0 ? ratio : 0.7 * factors[i] + 0.3 * ratio;
        ++observations[i];
    }
};

// Per-size-class spread of a prompt's picks against the profile's (the factor on the pick rate that makes the expected
// count of CPU-lane experts a run picked the count it did pick). A text's picks are far more concentrated than the
// profile's shares spread evenly, and by how much depends on the prompt's length, so each class keeps its own; a class
// not measured yet takes the nearest measured one's (the smaller on a tie), which is far closer than the baseline one.
struct PathSpreadCalibration {
    static constexpr int kSizeClassCount = PathFlowCalibration::kSizeClassCount;

    std::array<double, kSizeClassCount> spreads{{1, 1, 1, 1}};
    std::array<int64_t, kSizeClassCount> observations{};

    double spread_for_size_class(int size_class) const {
        if (size_class < 0 || size_class >= kSizeClassCount) return 1.0;
        for (int d = 0; d < kSizeClassCount; ++d)
            for (int c : {size_class - d, size_class + d})
                if (c >= 0 && c < kSizeClassCount && observations[(size_t) c] > 0) return spreads[(size_t) c];
        return 1.0;
    }

    // Learn a clipped spread within this prompt-size class: a running mean of its log.
    void observe_size_class(int size_class, double spread) {
        if (size_class < 0 || size_class >= kSizeClassCount || !(spread > 0)) return;
        spread = std::min(1e3, std::max(1e-3, spread));
        const size_t i = (size_t) size_class;
        spreads[i] = observations[i] == 0 ? spread : std::exp(0.7 * std::log(spreads[i]) + 0.3 * std::log(spread));
        ++observations[i];
    }
};

// The two calibrations as one line of the pack's times file: "m <4 values> k <4 values>", "-" for a class not measured.
inline std::string path_calibration_text(const PathFlowCalibration& flow, const PathSpreadCalibration& spread) {
    std::string s = "m";
    char b[32];
    for (int c = 0; c < PathFlowCalibration::kSizeClassCount; ++c) {
        if (spread.observations[(size_t) c] == 0) {
            s += " -";
            continue;
        }
        std::snprintf(b, sizeof b, " %.4g", spread.spreads[(size_t) c]);
        s += b;
    }
    s += " k";
    for (int c = 0; c < PathFlowCalibration::kSizeClassCount; ++c) {
        if (flow.observations[(size_t) c] == 0) {
            s += " -";
            continue;
        }
        std::snprintf(b, sizeof b, " %.4g", flow.factors[(size_t) c]);
        s += b;
    }
    return s;
}

// Read such a line back: each value it holds counts as one observation, so the next runs still move it. A line that is
// not of that form, or holds a value outside the range the calibrations clip to, changes nothing (false).
inline bool path_calibration_parse(const std::string& text, PathFlowCalibration& flow, PathSpreadCalibration& spread) {
    constexpr int n = PathFlowCalibration::kSizeClassCount;
    double v[2 * n];
    bool have[2 * n];
    size_t at = 0;
    auto word = [&]() {
        while (at < text.size() && text[at] == ' ') ++at;
        const size_t a = at;
        while (at < text.size() && text[at] != ' ') ++at;
        return text.substr(a, at - a);
    };
    for (int part = 0; part < 2; ++part) {
        if (word() != (part == 0 ? "m" : "k")) return false;
        for (int c = 0; c < n; ++c) {
            const std::string w = word();
            const int i = part * n + c;
            have[i] = w != "-";
            if (!have[i]) continue;
            char* end = nullptr;
            v[i] = std::strtod(w.c_str(), &end);
            if (w.empty() || end != w.c_str() + w.size() || !std::isfinite(v[i])) return false;
            if (part == 0 ? (v[i] < 1e-3 || v[i] > 1e3) : (v[i] < 0.25 || v[i] > 8.0)) return false;
        }
    }
    if (!word().empty()) return false;
    for (int c = 0; c < n; ++c) {
        if (have[c]) spread.spreads[(size_t) c] = v[c], spread.observations[(size_t) c] = 1;
        if (have[n + c]) flow.factors[(size_t) c] = v[n + c], flow.observations[(size_t) c] = 1;
    }
    return true;
}

// Select the flow unless windows are sufficiently faster under the existing residency safeguard.
inline bool should_use_flow_path(double predicted_flow_seconds, double predicted_window_seconds, double resident_share,
                                 double resident_threshold) {
    return !(predicted_window_seconds < predicted_flow_seconds &&
             (resident_share >= resident_threshold || 2.0 * predicted_window_seconds <= predicted_flow_seconds));
}

}  // namespace maya::ds4
