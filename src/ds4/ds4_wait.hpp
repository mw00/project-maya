// src/ds4/ds4_wait.hpp - maya-ds4's bounded host waits on GPU completions (#1027): MAYA_DS4_WAIT_S, the deadline
// they poll against and the poll back-off.  Opt-in: unset or 0 = the old blocking waits; N seconds = a bound.
// Pure functions and a template, CPU only (tests/ds4_wait_test.cpp).
#pragma once

#include <cstdlib>
#include <cstring>

namespace maya::ds4 {

// MAYA_DS4_WAIT_S: seconds a host wait may last; unset, empty or 0 = no bound (the old blocking waits); a positive
// number = the bound; invalid or negative -> no bound (the setting is opt-in).
inline int wait_timeout_s(const char* e) {
    if (e == nullptr || *e == 0) return 0;
    const int x = std::atoi(e);
    return (x > 0 && std::strspn(e, "0123456789") == std::strlen(e)) ? x : 0;
}

// true once `elapsed_ms` has reached `limit_s` seconds (<= 0: never).
inline bool wait_expired(double elapsed_ms, int limit_s) {
    return limit_s > 0 && elapsed_ms >= (double) limit_s * 1000.0;
}

// The poll policy (the pattern of include/maya/core/glm_event_wait.hpp, #1696): a few yields first, no sleeping on
// Windows (sleep_for rounds up to the OS timer tick there), then on Linux a short sleep that doubles up to 1 ms - a
// healthy step stays at the short sleeps, and a wait stuck for a long time does not wake a core every 50 us.
inline constexpr bool wait_allow_sleep() noexcept {
#ifdef _WIN32
    return false;
#else
    return true;
#endif
}
inline constexpr int wait_spin_iters() noexcept { return 8; }
inline constexpr int wait_sleep_min_us() noexcept { return 50; }
inline constexpr int wait_sleep_max_us() noexcept { return 1000; }
inline constexpr int wait_sleep_next_us(int cur_us) noexcept {
    return (cur_us >= wait_sleep_max_us() || cur_us > wait_sleep_max_us() / 2) ? wait_sleep_max_us() : cur_us * 2;
}

// Poll `query()` until its result is no longer `not_ready`, returning that final status at once (no yield or sleep
// after completion): the first wait_spin_iters() passes yield, then on Linux sleep_fn() runs (with its growing
// back-off); on Windows allow_sleep is false and every pass yields.  The deadline is the query's own, checked on every
// pass.
template <typename Status, typename QueryFn, typename YieldFn, typename SleepFn>
inline Status poll_event_wait(QueryFn&& query, Status not_ready, YieldFn&& yield_fn, SleepFn&& sleep_fn,
                              bool allow_sleep = wait_allow_sleep(), int spin_iters = wait_spin_iters()) {
    for (int i = 0;;) {
        const Status status = query();
        if (status != not_ready) return status;
        if (!allow_sleep || i < spin_iters) {
            yield_fn();
        } else {
            sleep_fn();
        }
        if (i < spin_iters) ++i;
    }
}

}  // namespace maya::ds4
