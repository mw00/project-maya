#pragma once
// The prompt's copy stream on the Intel route (cuda_runtime.h: copy_stream_attach, MAYA_GLM_INTEL_COPY_RECORDS).
//
// A timed event's record stops the thread there until the stream has reached it (cuda_runtime.h): the record keeps the
// host's clock.  The GLM prompt's thread records five such events on its copy stream in every layer - three stage marks
// for a group of staged experts, the prestage's start and its end - and each stop drains the card: the thread waits for
// it, then the card waits for the thread to feed it again.  An Arc Pro B60, GLM Maya-XS, one card on PCIe x8, with oneMKL
// and the attention on the matrix units (2026-12-18): a 2K prompt 158 -> 177 tokens/s, an 8K prompt 370 -> 427, the same
// kernels and the same copies.
//
// With the setting on (the default), a timed record on this stream returns at once: the event is the stream's work up
// to it as before, only not waited for.  Its time is not the host's at the call then.  A watcher - the thread of this
// header - looks once a millisecond at the records still open and notes the host's clock for each when it sees it
// complete: an event's time is the moment the card passed it, to within a millisecond, on the host's clock, which is
// what a reader of a span needs (the chunk's stage line, the prestage's controller).  The watcher runs while a record is
// open and ends when none is; a span read before the watcher saw its record is answered once the record is complete.
// With the setting off, and on every other stream, a timed record stops the thread as before.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

namespace maya::sycl_compat {
// The prompt's copy stream and the records of it still open: records the thread did not stop for, which the watcher has
// not yet seen complete.  One stream a process: the prompt's copy stream, which one GLM model makes.
struct CopyStream {
    std::mutex m;
    sycl::queue* stream = nullptr;   // (read without the lock: written when a model starts and when it ends)
    std::vector<MayaSyclEvent*> open;
    std::thread watcher;
    bool stopping = false;
};
inline CopyStream& copy_stream() {
    static CopyStream* s = new CopyStream;   // (never destroyed: the watcher may be in it at the process's end)
    return *s;
}
// Whether `s` is the prompt's copy stream.
inline bool copy_stream_is(cudaStream_t s) { return s != nullptr && s == copy_stream().stream; }
// MAYA_GLM_INTEL_COPY_RECORDS: unset or not 0, a timed record on the prompt's copy stream does not stop the thread.
inline bool copy_records_now() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_INTEL_COPY_RECORDS");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}
// Whether the watcher runs.
inline bool copy_stream_watching() {
    std::lock_guard<std::mutex> lk(copy_stream().m);
    return copy_stream().watcher.joinable();
}
// How many records of the copy stream are open.
inline size_t copy_stream_open() {
    std::lock_guard<std::mutex> lk(copy_stream().m);
    return copy_stream().open.size();
}

inline void copy_stream_watch() {
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CopyStream& t = copy_stream();
        std::lock_guard<std::mutex> lk(t.m);
        if (t.stopping) return;
        auto& open = t.open;
        open.erase(std::remove_if(open.begin(), open.end(), [](MayaSyclEvent* e) {
            if (!event_done(e->ev)) return false;
            e->t = std::chrono::steady_clock::now();
            e->open = false;
            return true;
        }),
                   open.end());
        if (open.empty()) {
            t.watcher.detach();   // (this thread's own handle: nothing is left to watch)
            return;
        }
    }
}

// MAYA_GLM_INTEL_COPY_RECORDS: the stream `*s`, made with the answer `made`, is the prompt's copy stream - its timed
// records do not stop the thread.  The stream is named by its place, so that the call may make it in its other argument
// (the order of two arguments is not fixed).  Says so on stderr; answers what the stream's creation did.
inline cudaError_t copy_stream_attach(cudaStream_t* s, cudaError_t made) {
    CopyStream& t = copy_stream();
    std::lock_guard<std::mutex> lk(t.m);
    t.stream = (s != nullptr && made == cudaSuccess) ? *s : nullptr;
    if (t.stream != nullptr && copy_records_now())
        std::fprintf(stderr, "maya (Intel): a record on the prompt's copy stream does not stop the thread; its time is "
                             "noted when the card passes it (MAYA_GLM_INTEL_COPY_RECORDS=0: the thread stops for it)\n");
    return made;
}
// The stream is let go: its watcher ends first, and the records still open are not watched any more.
inline void copy_stream_detach(cudaStream_t s) {
    CopyStream& t = copy_stream();
    {
        std::lock_guard<std::mutex> lk(t.m);
        if (t.stream != s) return;
        t.stopping = true;
    }
    if (t.watcher.joinable()) t.watcher.join();
    std::lock_guard<std::mutex> lk(t.m);
    t.stopping = false;
    for (MayaSyclEvent* e : t.open) e->open = false;
    t.open.clear();
    t.stream = nullptr;
}
// A timed record of the copy stream that did not stop the thread: the watcher notes its time, and starts for it.
inline void copy_stream_note(MayaSyclEvent* e) {
    CopyStream& t = copy_stream();
    std::lock_guard<std::mutex> lk(t.m);
    e->watched = true;
    if (!e->open) {
        e->open = true;
        t.open.push_back(e);
    }
    if (!t.watcher.joinable()) t.watcher = std::thread(copy_stream_watch);
}
// The event is destroyed: it is not watched any more.
inline void copy_stream_forget(MayaSyclEvent* e) {
    CopyStream& t = copy_stream();
    std::lock_guard<std::mutex> lk(t.m);
    e->open = false;
    auto& open = t.open;
    open.erase(std::remove(open.begin(), open.end(), e), open.end());
}
// An event's time on the host's clock: a record the thread did not stop for is waited for until the watcher noted it.
inline std::chrono::steady_clock::time_point copy_stream_time(MayaSyclEvent* e) {
    while (e->watched) {
        bool open;
        {
            std::lock_guard<std::mutex> lk(copy_stream().m);
            open = e->open;
        }
        if (!open) break;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    return e->t;
}
}  // namespace maya::sycl_compat
