// src/ds4/ds4_wait.hpp - maya-ds4's bounded host waits on GPU completions (#1027): MAYA_DS4_WAIT_S and the deadline
// they poll against.  A completion that never arrives must fail the request instead of wedging the engine; 0 waits as
// before.  Pure functions, CPU only (tests/ds4_wait_test.cpp).
#pragma once

#include <cstdlib>
#include <cstring>

namespace maya::ds4 {

// MAYA_DS4_WAIT_S: seconds a host wait may last; 120 by default, 0 = no bound; invalid or negative -> 120.
inline int wait_timeout_s(const char* e) {
    if (e == nullptr || *e == 0) return 120;
    const int x = std::atoi(e);
    return (x >= 0 && std::strspn(e, "0123456789") == std::strlen(e)) ? x : 120;
}

// true once `elapsed_ms` has reached `limit_s` seconds (<= 0: never).
inline bool wait_expired(double elapsed_ms, int limit_s) {
    return limit_s > 0 && elapsed_ms >= (double) limit_s * 1000.0;
}

}  // namespace maya::ds4
