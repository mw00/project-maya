// src/hy4/hy4_lines.hpp - maya-hy4 --serve: the lines of stdin, read on a thread of their own, so that STOP and WRAP are
// seen while a request runs.  (No GPU: tests/hy4_lines_test.cpp.)
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace hy4 {

// STOP and WRAP are for the latest request sent: the last one that still waits here, else the one that runs (`stop`,
// `wrap`: what it looks at).  A request can wait while none runs - the experts' swaps after an answer (Model::idle)
// take a few tenths of a second, and the server may send the next one as soon as it has read DONE
struct Lines {
    std::atomic<bool> stop{false}, wrap{false};

    /// Several requests at once (--parallel; set before start()): STOP <rid> is for that request alone, wherever it is, STOP
    /// and WRAP for all of them.  A request looks at flags of its own, known here from join() to leave()
    struct Flags {
        std::atomic<bool> stop{false}, wrap{false};
    };
    bool several = false;
    std::atomic<bool> line_waits{false};   // (a line waits, a STOP or the end came: set here, cleared by the one who looks)
    void join(int rid, Flags* f) {
        std::lock_guard<std::mutex> lk(mu);
        live[rid] = f;
        if (wrap_all) f->wrap.store(true);
        const auto it = std::find(early.begin(), early.end(), rid);
        if (it == early.end()) return;   // (no STOP came before it was read)
        early.erase(it);
        f->stop.store(true);
    }
    void leave(int rid) {
        std::lock_guard<std::mutex> lk(mu);
        live.erase(rid);
    }
    /// a line if one waits
    bool try_next(std::string& out) {
        std::lock_guard<std::mutex> lk(mu);
        if (q.empty()) return false;
        out = std::move(q.front().text);
        q.pop_front();
        return true;
    }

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
        if (several && take_flag(l)) return;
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
        line_waits.store(true);
        cv.notify_one();
    }
    void end() {
        std::lock_guard<std::mutex> lk(mu);
        eof = true;
        line_waits.store(true);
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
    // (several requests; under mu) a STOP or WRAP line; false: another one
    bool take_flag(const std::string& l) {
        auto stop_one = [&](int rid) {
            const auto it = live.find(rid);
            if (it != live.end()) {
                it->second->stop.store(true);
                line_waits.store(true);   // (it may be one that waits: nobody looks at its flag but the one who looks at `line_waits`)
                return;
            }
            if (early.size() >= 256) early.erase(early.begin());   // (those of requests that had ended)
            early.push_back(rid);
        };
        if (l == "WRAP") {   // (the server is stopping: also those that still come)
            wrap_all = true;
            for (auto& [rid, f] : live) f->wrap.store(true);
            return true;
        }
        if (l == "STOP") {
            for (auto& [rid, f] : live) f->stop.store(true);
            for (const Line& x : q)
                if (const size_t at = x.text.find(" rid="); at != std::string::npos) stop_one(std::atoi(x.text.c_str() + at + 5));
            return true;
        }
        if (l.rfind("STOP ", 0) != 0) return false;
        stop_one(std::atoi(l.c_str() + 5));
        return true;
    }
    std::map<int, Flags*> live;
    std::vector<int> early;   // (stopped before they were read)
    bool wrap_all = false;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Line> q;
    bool eof = false;
};

}   // namespace hy4
