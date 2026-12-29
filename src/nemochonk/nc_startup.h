// Project Maya - nemochonk
// startup phase log. One line per phase, always on: the time since the process started, so a slow
// start can be measured phase by phase (MAYA_NC_TIMING is not needed for it).
#pragma once
#include <chrono>
#include <cstdio>
namespace nc {
// set during static initialization, before main: close enough to the process start for a phase log
inline const std::chrono::steady_clock::time_point startup_t0 = std::chrono::steady_clock::now();
inline double startup_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - startup_t0).count();
}
inline void startup_phase(const char * what) {
    std::fprintf(stderr, "maya-nemochonk: startup: %s at %.0f ms\n", what, startup_ms());
    std::fflush(stderr);
}
}  // namespace nc
