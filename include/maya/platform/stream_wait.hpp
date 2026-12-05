// include/maya/platform/stream_wait.hpp - bounded waits for the engine's long host waits on CUDA work (a draft's
// finish, a pipelined window's begin, pick, commit and drain): each one polls instead of blocking inside libcuda, so a
// stream that stopped completing work is reported on stderr (where, how long, on which handle) instead of hanging the
// engine silently.  #1447 and #1448: the main thread stood inside GlmDflash::draft_finish's cudaStreamSynchronize and a
// window crew thread inside win_pipe_begin_part's, the drafter's GPU at 100% utilisation, and nothing in the log said
// where the engine waited.  Header only, host code.
// MAYA_GLM_STREAM_WAIT_S: seconds a wait runs before its first report (default 20, as MAYA_GLM_STALL_S; 0 or less:
// report nothing, wait exactly as before).  The report repeats every 60 s while the same wait is still stuck.
// MAYA_GLM_STREAM_WAIT_FAIL: 1 = a wait past the limit gives up and its caller gets an error (the request ends, the
// next one restarts the engine - the same recovery the serve watchdog forces today, without the 180 s of a dead
// stream).  Default 0: report only, never change when the wait ends.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <functional>
#include <string>
#include <thread>

namespace maya::platform {

inline int stream_wait_limit_s() {
    static const int s = [] {
        const char* v = std::getenv("MAYA_GLM_STREAM_WAIT_S");
        return v != nullptr && v[0] != '\0' ? std::atoi(v) : 20;
    }();
    return s;
}

inline bool stream_wait_gives_up() {
    static const bool s = [] {
        const char* v = std::getenv("MAYA_GLM_STREAM_WAIT_FAIL");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return s;
}

inline void stream_wait_report(const char* site, double seconds, const void* handle) {
    std::fprintf(stderr,
                 "glm stream wait: %s stuck for %.0f s (handle %p); the driver says: %s.  "
                 "MAYA_GLM_STREAM_WAIT_FAIL=1 makes this wait end the request instead\n",
                 site, seconds, handle, cudaGetErrorString(cudaGetLastError()));
    cudaGetLastError();   // (clear the report's own read if it was success)
}

// Shared shape of the waits: first report at the limit, then one a minute while the same wait is still stuck.
struct StreamWaitClock {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double said_at = -1.0;
    double seconds() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    bool due() const {
        const int limit = stream_wait_limit_s();
        if (limit <= 0) return false;
        const double s = seconds();
        return s >= (double) limit && (said_at < 0.0 || s - said_at >= 60.0);
    }
};

// The waits poll: tight for their first ~2 ms (a round's normal wait is well under it - a draft is 5-10 ms of work
// that is usually already done), then a query a millisecond, so an added latency stays under one and the CPU does not
// burn.
inline void poll_pause(double elapsed_s) {
    if (elapsed_s < 0.002)
        std::this_thread::yield();
    else
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

// Waits until `s`'s queued work is done.  False on a CUDA error or (MAYA_GLM_STREAM_WAIT_FAIL=1) a wait past the
// limit, with `err` filled; true otherwise, whatever it reported.
inline bool wait_stream(cudaStream_t s, const char* site, std::string& err) {
    if (s == nullptr) return true;
    StreamWaitClock w;
    for (;;) {
        const cudaError_t e = cudaStreamQuery(s);
        if (e != cudaErrorNotReady) {
            if (e != cudaSuccess) err = std::string(site) + ": " + cudaGetErrorString(e);
            return e == cudaSuccess;
        }
        if (w.due()) {
            stream_wait_report(site, w.seconds(), s);
            w.said_at = w.seconds();
            if (stream_wait_gives_up()) {
                err = std::string(site) + ": the stream did not finish in " +
                      std::to_string((long long) w.seconds()) + " s (MAYA_GLM_STREAM_WAIT_FAIL)";
                return false;
            }
        }
        poll_pause(w.seconds());
    }
}

// The same for an event (a window token's pick).
inline bool wait_event(cudaEvent_t ev, const char* site, std::string& err) {
    if (ev == nullptr) return true;
    StreamWaitClock w;
    for (;;) {
        const cudaError_t e = cudaEventQuery(ev);
        if (e != cudaErrorNotReady) {
            if (e != cudaSuccess) err = std::string(site) + ": " + cudaGetErrorString(e);
            return e == cudaSuccess;
        }
        if (w.due()) {
            stream_wait_report(site, w.seconds(), ev);
            w.said_at = w.seconds();
            if (stream_wait_gives_up()) {
                err = std::string(site) + ": the event did not complete in " +
                      std::to_string((long long) w.seconds()) + " s (MAYA_GLM_STREAM_WAIT_FAIL)";
                return false;
            }
        }
        poll_pause(w.seconds());
    }
}

// A host flag a thread of the engine waits for (a crew thread for the part before it, a commit for its workers):
// reports like the stream waits.  `done` true = go on.  False only with MAYA_GLM_STREAM_WAIT_FAIL=1 past the limit.
inline bool wait_flag(const std::function<bool()>& done, const char* site) {
    StreamWaitClock w;
    while (!done()) {
        if (w.due()) {
            stream_wait_report(site, w.seconds(), site);
            w.said_at = w.seconds();
            if (stream_wait_gives_up()) return false;
        }
        poll_pause(w.seconds());
    }
    return true;
}

}  // namespace maya::platform
