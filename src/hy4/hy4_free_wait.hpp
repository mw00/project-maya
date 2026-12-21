// src/hy4/hy4_free_wait.hpp - a load right behind another process' (a drafting trial's) waits until the driver has given
// that one's VRAM back: it can still be held for a moment once the process is gone.  No GPU here:
// tests/hy4_free_wait_test.cpp
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace hy4 {

constexpr double kFreeSlack = 128.0 * 1048576.0;   // (free VRAM is never the same to the byte)
constexpr double kFreeWaitS = 10.0;                // at most, over all GPUs: then the load plans with what there is
constexpr double kFreePollS = 0.1;

// Reads a GPU's free bytes until `want` of them are there (0: one read).  read(double& bytes): false = failed;
// pause(seconds).  left: the seconds still to wait, taken down by those waited
template <class Read, class Pause>
bool wait_free(double want, double& left, double& bytes, const Read& read, const Pause& pause) {
    if (!read(bytes)) return false;
    while (bytes + kFreeSlack < want && left > 0.0) {
        pause(kFreePollS);
        left -= kFreePollS;
        if (!read(bytes)) return false;
    }
    return true;
}

// "b0,b1,..": each GPU's free bytes as a trial read them
inline std::string free_text(const std::vector<double>& v) {
    std::string s;
    for (double x : v) {
        char b[32];
        std::snprintf(b, sizeof b, "%s%.0f", s.empty() ? "" : ",", x);
        s += b;
    }
    return s;
}
inline std::vector<double> free_parse(const char* s) {
    std::vector<double> v;
    while (s && *s) {
        char* end = nullptr;
        const double x = std::strtod(s, &end);
        if (end == s) break;
        v.push_back(x > 0.0 ? x : 0.0);
        s = *end == ',' ? end + 1 : nullptr;
    }
    return v;
}

}  // namespace hy4
