// src/hy4/hy4_lines.hpp - maya-hy4 --serve: the lines of stdin, read on a thread of their own, so that STOP and WRAP are
// seen while a request runs.  (No GPU: tests/hy4_lines_test.cpp.)
#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace hy4 {

// STOP and WRAP are for the latest request sent: the last one that still waits here, else the one that runs (`stop`,
// `wrap`: what it looks at).  A request can wait while none runs - the experts' swaps after an answer (Model::idle)
// take a few tenths of a second, and the server may send the next one as soon as it has read DONE
struct Lines {
    std::atomic<bool> stop{false}, wrap{false};

    /// read: (buffer, its bytes) -> the bytes read, 0 or less at the end
    template <class Read>
    void start(Read read) {
        std::thread([this, read] {
            std::string buf;
            char chunk[4096];
            for (;;) {
                const long n = read(chunk, sizeof chunk);
                if (n <= 0) break;
                buf.append(chunk, (size_t) n);
                for (size_t nl; (nl = buf.find('\n')) != std::string::npos;) {
                    std::string l = buf.substr(0, nl);
                    buf.erase(0, nl + 1);
                    if (!l.empty() && l.back() == '\r') l.pop_back();
                    take(std::move(l));
                }
            }
            end();
        }).detach();
    }
    /// a line as it came in
    void take(std::string l) {
        std::lock_guard<std::mutex> lk(mu);
        if (l == "STOP" || l.rfind("STOP ", 0) == 0) {
            if (q.empty()) stop.store(true);
            else q.back().stop = true;
            return;
        }
        if (l == "WRAP") {
            if (q.empty()) wrap.store(true);
            else q.back().wrap = true;
            return;
        }
        q.push_back({std::move(l)});
        cv.notify_one();
    }
    void end() {
        std::lock_guard<std::mutex> lk(mu);
        eof = true;
        cv.notify_one();
    }
    /// the next line, waited for; `stop` and `wrap` are then its own.  false: the end
    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !q.empty() || eof; });
        if (q.empty()) return false;
        out = std::move(q.front().text);
        stop.store(q.front().stop);
        wrap.store(q.front().wrap);
        q.pop_front();
        return true;
    }
    /// whether next() would return at once: a request, QUIT or the end.  Nothing is taken; STOP and WRAP are not lines
    bool waiting() {
        std::lock_guard<std::mutex> lk(mu);
        return !q.empty() || eof;
    }

private:
    struct Line {
        std::string text;
        bool stop = false, wrap = false;
    };
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Line> q;
    bool eof = false;
};

}   // namespace hy4
