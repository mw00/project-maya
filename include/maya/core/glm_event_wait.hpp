// include/maya/core/glm_event_wait.hpp - host polling policy for CUDA/HIP event waits in GLM decode/window paths.
#pragma once

#include <chrono>
#include <thread>

namespace maya::core {

// Sleep-backoff policy for GLM event polling loops (wait_event, win_pipe_pick).
// On Linux/POSIX, hrtimers make a 50 us sleep accurate enough to save host CPU during multi-ms waits.
// On Windows (_WIN32), std::this_thread::sleep_for(50us) rounds up to the OS timer tick (1-15.6 ms),
// stalling multi-GPU decode and letting WDDM downclock secondary GPUs (#1696), so Windows yields
// instead of sleeping.
inline constexpr bool glm_event_wait_allow_sleep() noexcept {
#ifdef _WIN32
    return false;
#else
    return true;
#endif
}

inline constexpr int glm_event_wait_spin_iters() noexcept {
    return 8;
}

inline constexpr int glm_event_wait_sleep_us() noexcept {
    return 50;
}

// Poll `query()` until its result is no longer `not_ready`, returning that final status immediately
// without an extra yield or sleep after completion.
template <typename Status, typename QueryFn, typename YieldFn, typename SleepFn>
inline Status poll_event_wait(QueryFn&& query,
                              Status not_ready,
                              YieldFn&& yield_fn,
                              SleepFn&& sleep_fn,
                              bool allow_sleep = glm_event_wait_allow_sleep(),
                              int spin_iters = glm_event_wait_spin_iters()) {
    // (i stops counting at spin_iters: a Windows wait yields for as long as it takes, and the count must not
    // overflow however long that is)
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

template <typename Status, typename QueryFn>
inline Status poll_event_wait(QueryFn&& query, Status not_ready) {
    return poll_event_wait(
        static_cast<QueryFn&&>(query),
        not_ready,
        [] { std::this_thread::yield(); },
        [] { std::this_thread::sleep_for(std::chrono::microseconds(glm_event_wait_sleep_us())); },
        glm_event_wait_allow_sleep(),
        glm_event_wait_spin_iters());
}

}   // namespace maya::core
