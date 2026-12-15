// src/hy4/hy4_lane.cpp - maya-hy4's CPU lane (hy4_lane.hpp).
#include "hy4_lane.hpp"
#include "hy4_lane_plan.hpp"

#include "maya/kernels/cpu/pool.hpp"

#include <algorithm>
#include <atomic>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#if defined(__linux__)
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#endif
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <thread>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>   // (__cpuid: the CPU's name in the 4-bit copies' verdict key)
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

#include "maya/platform/commit.hpp"
#include "maya/platform/dedicated.hpp"
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace hy4 {

namespace iqc = maya::ds4::gguf;

namespace {
std::string read_file(const std::string& p) {
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
std::vector<int> cpu_list(const std::string& s) {   // "0-3,8,10-11"
    std::vector<int> v;
    std::stringstream ss(s);
    for (std::string part; std::getline(ss, part, ',');) {
        if (part.empty() || part == "\n") continue;
        const size_t dash = part.find('-');
        const int a = std::atoi(part.c_str());
        const int b = dash == std::string::npos ? a : std::atoi(part.c_str() + dash + 1);
        for (int c = a; c <= b; ++c) v.push_back(c);
    }
    return v;
}
#if defined(__linux__)
// the CPUs this process may run on, read once - at the first lane, before its caller pins itself: on Linux
// sched_getaffinity(0) reads the calling thread's own mask, and the caller's is one core after its first job (a lane
// made after that saw that one core: every worker unpinned on it, beside the caller - and a thread the caller starts
// inherits the mask, so a worker left unpinned takes this one instead)
bool process_mask(cpu_set_t& out) {
    static cpu_set_t m;
    static const bool ok = [] {
        CPU_ZERO(&m);
        return sched_getaffinity(0, sizeof m, &m) == 0;
    }();
    out = m;
    return ok;
}
#endif
// each NUMA node's physical cores (their first logical CPU), only those this process may run on; one node of every
// core when the host has no NUMA information
std::vector<std::vector<int>> node_cores() {
    std::vector<std::vector<int>> nodes;
#if defined(__linux__)
    cpu_set_t allowed;
    const bool mask = process_mask(allowed);
    auto ok = [&](int c) { return c >= 0 && (!mask || (c < CPU_SETSIZE && CPU_ISSET(c, &allowed))); };
    for (int n = 0; n < 64; ++n) {
        const std::string cl = read_file("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist");
        if (cl.empty()) break;
        std::vector<int> cores, seen;
        for (int c : cpu_list(cl)) {
            if (!ok(c)) continue;
            std::vector<int> sib = cpu_list(
                read_file("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list"));
            const int first = sib.empty() ? c : sib[0];
            if (std::find(seen.begin(), seen.end(), first) != seen.end()) continue;
            seen.push_back(first);
            cores.push_back(c);
        }
        if (!cores.empty()) nodes.push_back(cores);
    }
#endif
    if (nodes.empty()) {
        std::vector<int> all = maya::kernels::cpu::physical_cores(false);
        nodes.push_back(all);
    }
    return nodes;
}
int env_int(const char* k, int def) {
    const char* e = std::getenv(k);
    return e && *e ? std::atoi(e) : def;
}
inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}
}  // namespace

// ---------------------------------------------------------------- the pool
// A job is published by bumping `gen`; the workers spin on it for kSpin after their last job (a decode step's layers
// come every few hundred microseconds), then sleep on the condition variable until the next one.  Its items are split
// by node: a worker drains its node's list, then the others'.
struct Lane::Impl {
    // (the spin: 3 ms at least, and twice the longest gap seen lately between two jobs - a decode's are the GPU's
    //  share of a layer and, once a token, its head and first layers; a worker that sleeps through one comes back
    //  late (Windows: milliseconds), every job after it paying that.  Gaps over kIdle are a pause between requests,
    //  not counted; HY4_LANE_SPIN_US: a fixed spin instead, 0 = asleep at once)
    static constexpr int64_t kSpinMin = 3000, kSpinMax = 100000, kIdle = 250000;   // us
    std::atomic<int64_t> spin_us{kSpinMin};
    bool spin_fixed = false;
    double gap_us = 0.0;   // (the caller's: the recent gaps' decaying maximum)
    std::chrono::steady_clock::time_point last_end{};
    static constexpr int kMaxNodes = 8, kMaxLists = 64;
    std::vector<std::thread> th;
    std::vector<int> wnode;   // each worker's node
    std::vector<int> wrank;   // each worker's 0-based ordinal inside its node
    std::atomic<int> node_limit[kMaxNodes]{};
    int n_lists = 1;          // the jobs' lists: a node each, or (HY4_LANE_SPLIT, one node) a core each
    std::vector<std::vector<int>> turn;   // a list's order for its workers: itself, the lists on its L3, the others
    int n_nodes = 1, caller_node = 0, caller_core = -1;
    uint64_t gen_seq = 0;
    std::mutex call_mu;   // serializes concurrent callers (e.g. multi-GPU stage_worker threads)
    std::mutex mu;
    std::condition_variable cv;
    const std::function<void(int)>* f = nullptr;
    int direct_n = 0;                    // >0: single-node fast path (indices 0..direct_n-1, no items[] copy)
    std::vector<int> items[kMaxLists];   // the job's items, by list
    struct alignas(64) Next {
        std::atomic<int> v{0};
    };
    Next next[kMaxLists];
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<int> active{0};
    alignas(64) std::atomic<bool> open{false};
    alignas(64) std::atomic<uint64_t> gen_cfg{0};
    alignas(64) std::atomic<int> sleepers{0};
    std::atomic<bool> quit{false};
    // the core reserve (hy4_lane.hpp LaneReserve): the workers from `limit` on are parked - asleep on park_cv, out of
    // the jobs - while other programs run.  Which workers take part never changes an item's work, only who does it
    alignas(64) std::atomic<int> limit{0};
    std::condition_variable park_cv;
    std::atomic<int> parked{0};
    int reserve = 0, reserve_mode = LaneReserve::kNever;
    int reserve_log = 0;   // (1: each switch printed, 2: each sample)
    LoadWatch watch;   // (the caller's, like the samples)
    double s_all = 0.0, s_self = 0.0;
    std::chrono::steady_clock::time_point s_at{};
    static constexpr int64_t kSampleUs = 250000;   // the samples' least spacing

    void refresh_node_limits(int lim) {
        int counts[kMaxNodes] = {};
        const int nw = std::min(lim, (int) wnode.size());
        for (int i = 0; i < nw; ++i) {
            const int q = wnode[(size_t) i];
            if (q >= 0 && q < kMaxNodes) ++counts[q];
        }
        for (int q = 0; q < kMaxNodes; ++q) node_limit[q].store(counts[q], std::memory_order_relaxed);
    }
    void set_limit(int v) {
        std::lock_guard<std::mutex> lk(mu);   // (a parked worker checks it under the lock: no lost wake-up)
        limit.store(v);
        refresh_node_limits(v);
        park_cv.notify_all();
    }
    // at a job's start (the caller): a sample once kSampleUs have passed since the last one - at the first job after
    // a pause, and every kSampleUs while the jobs come (the system's counters move in 10 ms steps: no shorter
    // window); the reserve switched by what the other programs used in the window
    void watch_load(std::chrono::steady_clock::time_point t) {
        const double w = std::chrono::duration<double, std::micro>(t - s_at).count();
        if (w < (double) kSampleUs) return;
        double a = 0.0, s = 0.0;
        if (!cpu_times(a, s)) return;
        const double others = std::max(0.0, (a - s_all) - (s - s_self)) / w;
        const bool was = watch.on;
        const bool flip = watch.update(others, w) != was;
        if (flip) set_limit((int) th.size() - (watch.on ? reserve : 0));
        if (reserve_log >= 2 || (flip && reserve_log))
            std::fprintf(stderr, "hy4 lane: other programs %.2f CPUs over %.0f ms - %d of %d workers, %s\n", others,
                         w / 1e3, (int) th.size() - (watch.on ? reserve : 0), (int) th.size(),
                         watch.on ? "busy" : "idle");
        s_all = a;
        s_self = s;
        s_at = t;
    }

    void work(int list) {
        int local_done = 0;
        if (direct_n > 0) {
            const int nn = direct_n;
            for (int i; (i = next[0].v.fetch_add(1, std::memory_order_relaxed)) < nn;) {
                (*f)(i);
                ++local_done;
            }
        } else {
            for (const int q : turn[(size_t) (list % n_lists)]) {
                const std::vector<int>& v = items[q];
                const int nn = (int) v.size();
                if (next[q].v.load(std::memory_order_relaxed) >= nn) continue;   // (done: its line not taken)
                for (int i; (i = next[q].v.fetch_add(1, std::memory_order_relaxed)) < nn;) {
                    (*f)(v[(size_t) i]);
                    ++local_done;
                }
            }
        }
        if (local_done > 0) done.fetch_add(local_done, std::memory_order_release);
    }
    void loop(int idx, int core, int node, int rank, int list) {
        if (core >= 0) maya::kernels::cpu::pin_current_thread(core);
#if defined(__linux__)
        else {   // (a worker beyond the cores: the process's CPUs, not the mask of the thread that started it)
            cpu_set_t all;
            if (process_mask(all)) pthread_setaffinity_np(pthread_self(), sizeof all, &all);
        }
#endif
        uint64_t seen = 0;
        for (;;) {
            if (idx >= limit.load(std::memory_order_relaxed)) {   // (in the reserve: parked until it is off)
                std::unique_lock<std::mutex> lk(mu);
                parked.fetch_add(1);
                park_cv.wait(lk, [&] { return idx < limit.load() || quit.load(); });
                parked.fetch_sub(1);
                if (quit.load()) return;
            }
            auto t0 = std::chrono::steady_clock::now();
            uint64_t gc = 0, g = 0;
            for (int k = 0;; ++k) {   // (spin, then sleep)
                gc = gen_cfg.load(std::memory_order_acquire);
                g = cfg_gen(gc);
                if (g != seen || quit.load(std::memory_order_relaxed)) break;
                if (idx >= limit.load(std::memory_order_relaxed)) break;
                cpu_relax();
                if ((k & 1023) == 1023 && std::chrono::steady_clock::now() - t0 >
                                              std::chrono::microseconds(spin_us.load(std::memory_order_relaxed))) {
                    std::unique_lock<std::mutex> lk(mu);
                    sleepers.fetch_add(1);
                    cv.wait(lk, [&] { return cfg_gen(gen_cfg.load()) != seen || quit.load(); });
                    sleepers.fetch_sub(1);
                    t0 = std::chrono::steady_clock::now();
                }
            }
            if (quit.load()) return;
            if (idx >= limit.load(std::memory_order_relaxed)) continue;   // (the job, if one came, is the others')
            seen = g;
            const uint8_t nmask = cfg_node_mask(gc);
            const uint8_t wcap = cfg_worker_cap(gc);
            if (!((nmask >> node) & 1u) || (wcap < kLaneNoWorkerCap && rank >= (int) wcap)) continue;
            active.fetch_add(1, std::memory_order_seq_cst);
            if (open.load(std::memory_order_seq_cst)) work(list);
            active.fetch_sub(1, std::memory_order_release);
        }
    }
};

LaneWaits lane_waits(bool windows, const std::function<const char*(const char*)>& env) {
    LaneWaits w;
    const char* all = env("HY4_LANE_WAITS");
    (void)windows;   // (the same default on every system; a sleeping thread comes back latest on Windows)
    const bool on = all ? std::atoi(all) != 0 : true;
    w.spin_measured = on;
    w.ev_poll_us = on ? 2000 : 0;
    w.pin_caller = on;
    if (const char* e = env("HY4_LANE_SPIN_US")) {
        w.spin_us = std::max(0, std::atoi(e));
        w.spin_measured = false;
    }
    if (const char* e = env("HY4_EV_POLL_US")) w.ev_poll_us = std::max(0, std::atoi(e));
    if (const char* e = env("HY4_LANE_PIN_CALLER")) w.pin_caller = std::atoi(e) != 0;
    return w;
}

LaneWaits lane_waits() {
#if defined(_WIN32)
    const bool windows = true;
#else
    const bool windows = false;
#endif
    return lane_waits(windows, [](const char* k) -> const char* { return std::getenv(k); });
}

LaneReserve lane_reserve(int lane_cores, bool auto_size, const std::function<const char*(const char*)>& env) {
    LaneReserve r;
    r.cores = lane_cores >= 12 ? std::min(4, lane_cores / 8) : 0;
    r.mode = auto_size ? LaneReserve::kMeasured : LaneReserve::kNever;   // (a lane of a size asked for: that size)
    if (const char* e = env("HY4_LANE_RESERVE"); e && *e) {
        if (!std::strcmp(e, "0")) r.mode = LaneReserve::kNever;
        else if (!std::strcmp(e, "1")) r.mode = LaneReserve::kAlways;
        else if (!std::strcmp(e, "auto")) r.mode = LaneReserve::kMeasured;
    }
    if (const char* e = env("HY4_LANE_RESERVE_CORES"); e && *e) r.cores = std::max(0, std::atoi(e));
    if (const char* e = env("HY4_LANE_RESERVE_LOG")) r.log = std::max(0, std::atoi(e));
    return r;
}

bool LoadWatch::update(double others, double window_us) {
    if (others >= kOn) {
        busy_us += window_us;
        quiet_us = 0.0;
        if (busy_us >= kBusyUs) on = true;
    } else if (others < kOff) {
        quiet_us += window_us;
        busy_us = 0.0;
        if (quiet_us >= kQuietUs) on = false;
    } else {
        busy_us = quiet_us = 0.0;   // (between the levels: as it is)
    }
    return on;
}

bool cpu_times(double& all_us, double& self_us) {
#if defined(__linux__)
    // /proc/stat's first line: every CPU's user, nice and system time (interrupts left out: a device's - this
    // process's GPU and disk's - are no other program's work)
    static const double tick_us = 1e6 / (double) std::max(1L, sysconf(_SC_CLK_TCK));
    char b[256];
    const int fd = ::open("/proc/stat", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    const ssize_t r = ::read(fd, b, sizeof b - 1);
    ::close(fd);
    if (r <= 0) return false;
    b[r] = 0;
    unsigned long long u = 0, ni = 0, sy = 0;
    if (std::sscanf(b, "cpu %llu %llu %llu", &u, &ni, &sy) != 3) return false;
    timespec ts{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) return false;
    all_us = (double) (u + ni + sy) * tick_us;
    self_us = (double) ts.tv_sec * 1e6 + (double) ts.tv_nsec / 1e3;
    return true;
#elif defined(_WIN32)
    FILETIME idle, kern, user, c0, c1, pk, pu;
    if (!GetSystemTimes(&idle, &kern, &user) || !GetProcessTimes(GetCurrentProcess(), &c0, &c1, &pk, &pu)) return false;
    const auto us = [](const FILETIME& f) {   // (100 ns units)
        return (double) (((uint64_t) f.dwHighDateTime << 32) | f.dwLowDateTime) / 10.0;
    };
    all_us = us(kern) - us(idle) + us(user);   // (the system's kernel time holds its idle time)
    self_us = us(pk) + us(pu);
    return true;
#else
    (void) all_us;
    (void) self_us;
    return false;
#endif
}

bool cpu_times_own(double& all_us, double& self_us, bool& exact) {
    exact = false;
#if defined(__linux__)
    // a process kept to part of the CPUs: /proc/stat's line of each CPU it may run on
    cpu_set_t m;
    if (process_mask(m) && CPU_COUNT(&m) < (int) std::thread::hardware_concurrency()) {
        static const double tick_us = 1e6 / (double) std::max(1L, sysconf(_SC_CLK_TCK));
        const std::string s = read_file("/proc/stat");
        double sum = 0.0;
        int seen = 0;
        for (size_t at = 0; at < s.size();) {
            size_t end = s.find('\n', at);
            if (end == std::string::npos) end = s.size();
            int c = -1;
            unsigned long long u = 0, ni = 0, sy = 0;
            if (std::sscanf(s.c_str() + at, "cpu%d %llu %llu %llu", &c, &u, &ni, &sy) == 4) {
                if (c >= 0 && c < CPU_SETSIZE && CPU_ISSET(c, &m)) sum += (double) (u + ni + sy), ++seen;
            } else if (seen) {
                break;   // (past the CPUs' lines)
            }
            at = end + 1;
        }
        timespec ts{};
        if (seen == (int) CPU_COUNT(&m) && clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) == 0) {
            all_us = sum * tick_us;
            self_us = (double) ts.tv_sec * 1e6 + (double) ts.tv_nsec / 1e3;
            exact = true;
            return true;
        }
    }
#endif
    return cpu_times(all_us, self_us);
}

Lane::Lane(int threads) : p(new Impl) {
    const std::vector<std::vector<int>> nodes = node_cores();
    p->n_nodes = std::max(1, std::min((int) nodes.size(), Impl::kMaxNodes));
    const LaneWaits lw = lane_waits();
    p->spin_us.store(lw.spin_us);
    p->spin_fixed = !lw.spin_measured;
    // every node's cores but the first core of node 0 (the caller's), round-robin over the nodes so a smaller lane
    // still spans them all
    std::vector<std::pair<int, int>> order;   // (core, node)
    size_t most = 0;
    for (const auto& c : nodes) most = std::max(most, c.size());
    for (size_t i = 0; i < most; ++i)
        for (int q = 0; q < p->n_nodes; ++q)
            if (i < nodes[(size_t) q].size() && !(q == 0 && i == 0)) order.push_back({nodes[(size_t) q][i], q});
    const bool auto_size = threads < 0;
    if (threads < 0) threads = (int) order.size();
    // the core reserve: the last workers (the nodes' last cores) parked while other programs run - always, never or
    // by the load measured from here on (the first sample now)
    const LaneReserve lr = lane_reserve(threads + 1, auto_size, [](const char* k) -> const char* { return std::getenv(k); });
    p->reserve = std::min(std::max(0, lr.cores), threads);
    p->reserve_mode = p->reserve > 0 ? lr.mode : (int) LaneReserve::kNever;
    p->reserve_log = lr.log;
    if (p->reserve_mode == LaneReserve::kMeasured) {
        p->s_at = std::chrono::steady_clock::now();
        if (!cpu_times(p->s_all, p->s_self)) p->reserve_mode = LaneReserve::kNever;   // (not known here: idle)
    }
    p->limit.store(threads - (p->reserve_mode == LaneReserve::kAlways ? p->reserve : 0));
    // the caller's core: node 0's first, the one no worker takes (not pinned: the caller left where the system runs
    // it - beside a worker, on its core's second thread, when it comes back from a wait)
    if (threads > 0 && !nodes[0].empty() && lw.pin_caller) p->caller_core = nodes[0][0];
    int rank_in_node[Impl::kMaxNodes] = {};
    // HY4_LANE_SPLIT: a list a core (0 the caller's, i + 1 worker i's) for the jobs that name one; a core done with its
    // own takes from the cores on its L3 cache first.  Unset: on one NUMA node whose lane spans several L3 caches (a
    // Ryzen's two CCDs; one L3, or none told: not measured, off)
    const int want = env_int("HY4_LANE_SPLIT", -1);   // (-1: by the caches)
    bool split = want != 0 && p->n_nodes == 1 && !nodes[0].empty() && threads > 0 && threads <= (int) order.size() &&
                 threads < Impl::kMaxLists;
    std::vector<std::string> l3;   // (by list: the CPUs that share its L3 cache)
    if (split) {
        for (int q = 0; q <= threads; ++q)
            l3.push_back(read_file("/sys/devices/system/cpu/cpu" +
                                   std::to_string(q == 0 ? nodes[0][0] : order[(size_t) q - 1].first) +
                                   "/cache/index3/shared_cpu_list"));
        if (want < 0)
            split = std::find(l3.begin(), l3.end(), std::string()) == l3.end() &&
                    std::find_if(l3.begin(), l3.end(), [&](const std::string& k) { return k != l3[0]; }) != l3.end();
    }
    p->n_lists = split ? threads + 1 : p->n_nodes;
    if (!split) l3.assign((size_t) p->n_lists, std::string());
    p->turn.assign((size_t) p->n_lists, {});
    for (int q = 0; q < p->n_lists; ++q)
        for (const bool same : {true, false})
            for (int k = 0; k < p->n_lists; ++k) {
                const int o = (q + k) % p->n_lists;
                if ((l3[(size_t) o] == l3[(size_t) q]) == same) p->turn[(size_t) q].push_back(o);
            }
    for (int i = 0; i < threads; ++i) {
        const int core = i < (int) order.size() ? order[(size_t) i].first : -1;
        const int node = i < (int) order.size() ? order[(size_t) i].second : 0;
        const int rank = node >= 0 && node < Impl::kMaxNodes ? rank_in_node[node]++ : i;
        const int list = split ? i + 1 : node;   // (the node stays the real one: a job's node mask and worker cap go by it)
        p->wnode.push_back(node);
        p->wrank.push_back(rank);
        p->th.emplace_back([this, i, core, node, rank, list] { p->loop(i, core, node, rank, list); });
    }
    p->refresh_node_limits(p->limit.load(std::memory_order_relaxed));
}
Lane::~Lane() {
    {
        std::lock_guard<std::mutex> lk(p->mu);
        p->quit.store(true);
    }
    p->cv.notify_all();
    p->park_cv.notify_all();
    for (auto& t : p->th) t.join();
}
int Lane::threads() const { return (int) p->th.size(); }
void Lane::set_active(int workers) {
    if (p->reserve_mode == LaneReserve::kMeasured) return;
    workers = std::max(0, std::min(workers, (int) p->th.size()));
    if (workers != p->limit.load()) p->set_limit(workers);
}
int Lane::active() const { return std::min(p->limit.load(), (int) p->th.size()); }
int Lane::cpus() {
#if defined(__linux__)
    cpu_set_t m;
    if (process_mask(m)) return std::max(1, (int) CPU_COUNT(&m));
#elif defined(_WIN32)
    // (a process kept to part of the CPUs - start /affinity, a job: its mask's; a PC of several processor groups,
    //  more than 64 logical CPUs, is counted whole)
    DWORD_PTR pm = 0, sm = 0;
    if (GetActiveProcessorGroupCount() == 1 && GetProcessAffinityMask(GetCurrentProcess(), &pm, &sm) && pm) {
        int n = 0;
        for (; pm; pm &= pm - 1) ++n;
        return n;
    }
#endif
    return (int) std::max(1u, std::thread::hardware_concurrency());
}
bool Lane::idle() const {
    return !p->th.empty() && p->sleepers.load() + p->parked.load() == (int) p->th.size();
}
int Lane::nodes() const { return p->n_nodes; }
int Lane::caller_node() const { return p->caller_node; }
void Lane::active_workers_per_node(int* out, int max_nodes) const {
    const int m = std::min(max_nodes, Impl::kMaxNodes);
    for (int q = 0; q < m; ++q) out[q] = p->node_limit[q].load(std::memory_order_relaxed);
}
int Lane::slots() const { return p->n_nodes > 1 ? 1 : p->n_lists; }

int Lane::node_of_page(const void* ptr) {
#if defined(__linux__) && defined(SYS_move_pages)
    void* page = (void*) ((uintptr_t) ptr & ~(uintptr_t) 4095);
    int status = -1;
    if (syscall(SYS_move_pages, 0, 1UL, &page, nullptr, &status, 0) == 0 && status >= 0) return status;
#else
    (void) ptr;
#endif
    return -1;
}

bool Lane::move_to_node(const void* ptr, size_t bytes, int node) {
#if defined(__linux__) && defined(SYS_move_pages)
    const uintptr_t a = (uintptr_t) ptr & ~(uintptr_t) 4095, b = ((uintptr_t) ptr + bytes + 4095) & ~(uintptr_t) 4095;
    const size_t n = (b - a) / 4096;
    std::vector<void*> pages(n);
    std::vector<int> nodes(n, node), status(n, -1);
    for (size_t i = 0; i < n; ++i) pages[i] = (void*) (a + i * 4096);
    constexpr int kMoveMapped = 2;   // MPOL_MF_MOVE: the pages only this process maps
    return syscall(SYS_move_pages, 0, (unsigned long) n, pages.data(), nodes.data(), status.data(), kMoveMapped) == 0;
#else
    (void) ptr;
    (void) bytes;
    (void) node;
    return false;
#endif
}

void Lane::parallel_for(int n, const std::function<void(int)>& f, const std::vector<int>* node_of) {
    parallel_for_cfg(n, f, node_of, kLaneAllNodes, kLaneNoWorkerCap, true);
}

void Lane::parallel_for_cfg(int n, const std::function<void(int)>& f, const std::vector<int>* node_of,
                            uint8_t node_mask, uint8_t worker_cap, bool caller_helps) {
    if (n <= 0) return;
    if (p->th.empty() || n == 1 || worker_cap == 0) {
        for (int i = 0; i < n; ++i) f(i);
        return;
    }
    std::lock_guard<std::mutex> call_lk(p->call_mu);
    if (p->reserve_mode == LaneReserve::kMeasured) p->watch_load(std::chrono::steady_clock::now());
    int masked_workers = 0;
    for (int q = 0; q < p->n_nodes; ++q) {
        if ((node_mask >> q) & 1u) masked_workers += p->node_limit[q].load(std::memory_order_relaxed);
    }
    if (masked_workers <= 0) {
        if (!caller_helps) {
            node_mask = kLaneAllNodes;
            worker_cap = kLaneNoWorkerCap;
            caller_helps = true;
        } else {
            for (int i = 0; i < n; ++i) f(i);
            return;
        }
    }
    if (p->n_nodes == 1 && !node_of) {
        p->direct_n = n;
        p->next[0].v.store(0, std::memory_order_relaxed);
    } else {
        p->direct_n = 0;
        for (int q = 0; q < p->n_lists; ++q) {
            p->items[q].clear();
            p->next[q].v.store(0, std::memory_order_relaxed);
        }
        for (int i = 0; i < n; ++i) {
            const int q = node_of && (*node_of)[(size_t) i] >= 0 ? (*node_of)[(size_t) i] % p->n_lists : i % p->n_lists;
            p->items[q].push_back(i);
        }
    }
    if (p->caller_core >= 0) {   // (the thread that brings the jobs: pinned once)
        thread_local const Impl* pinned_for = nullptr;
        if (pinned_for != p.get()) {
            maya::kernels::cpu::pin_current_thread(p->caller_core);
            pinned_for = p.get();
        }
    }
    if (!p->spin_fixed) {
        const auto t = std::chrono::steady_clock::now();
        const double gap = std::chrono::duration<double, std::micro>(t - p->last_end).count();
        if (p->last_end != std::chrono::steady_clock::time_point{} && gap < (double) Impl::kIdle) {
            p->gap_us = std::max(gap, p->gap_us * 0.995);
            p->spin_us.store(std::max(Impl::kSpinMin, std::min(Impl::kSpinMax, (int64_t) (2.0 * p->gap_us))),
                             std::memory_order_relaxed);
        }
    }
    p->f = &f;
    p->done.store(0, std::memory_order_relaxed);
    p->open.store(true, std::memory_order_release);
    p->gen_seq = (p->gen_seq + 1) & ((1ull << 48) - 1);
    p->gen_cfg.store(pack_gen_cfg(p->gen_seq, node_mask, worker_cap), std::memory_order_seq_cst);
    if (p->sleepers.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(p->mu);   // (a sleeper checks gen under the lock: no lost wake-up)
        p->cv.notify_all();
    }
    if (caller_helps) p->work(p->caller_node);   // (its list: the node's, or with HY4_LANE_SPLIT the first)
    while (p->done.load(std::memory_order_acquire) < n) cpu_relax();
    p->open.store(false, std::memory_order_seq_cst);
    while (p->active.load(std::memory_order_seq_cst) > 0) cpu_relax();
    p->f = nullptr;
    if (!p->spin_fixed) p->last_end = std::chrono::steady_clock::now();
}

// ---------------------------------------------------------------- the experts
bool CpuExperts::init(int tg, int td, int n_embd, int n_ff, std::string& err) {
    if (!iqc::iq_cpu_fmt(tg, td, n_embd, n_ff, f, err)) return false;
    iqc::iq_cpu_row_hint(n_embd);   // (the row forms timed on this length)
    g_stride = f.gu_row * (size_t) n_ff;
    d_stride = f.d_row * (size_t) n_embd;
    return true;
}

bool CpuExperts::q4x_can() {
    if (!iqc::iq_cpu_q4x_ok(f.tg) || !iqc::iq_cpu_q4x_ok(f.td) || f.n_embd % 256 || f.n_ff % 256) return false;
    q4x_gu = iqc::iq_cpu_q4x_row_bytes(f.n_embd) * (size_t) f.n_ff;
    q4x_d = iqc::iq_cpu_q4x_row_bytes(f.n_ff) * (size_t) f.n_embd;
    return true;
}

bool CpuExperts::q4x_make(int e) {
    if (!q4x || q4x_gu == 0 || q4x->p[(size_t) e].load(std::memory_order_acquire) != nullptr) return false;
    std::unique_ptr<uint8_t[]> m(new (std::nothrow) uint8_t[2 * q4x_gu + q4x_d + 32]);
    if (!m) return false;
    uint8_t* b = (uint8_t*) (((uintptr_t) m.get() + 31) & ~(uintptr_t) 31);   // (32-byte rows)
    iqc::iq_cpu_q4x_convert(G((size_t) e), f.gu_row, f.n_ff, f.n_embd, b);
    iqc::iq_cpu_q4x_convert(U((size_t) e), f.gu_row, f.n_ff, f.n_embd, b + q4x_gu);
    iqc::iq_cpu_q4x_convert(D((size_t) e), f.d_row, f.n_embd, f.n_ff, b + 2 * q4x_gu);
    q4x->owned.push_back(std::move(m));
    q4x->p[(size_t) e].store(b, std::memory_order_release);
    return true;
}

namespace {

constexpr int kMaxNt = 64;      // tokens one call's rows take at most (a group's: its weights read once for them)
int group_nt() {                 // (HY4_LANE_NT: a group's tokens, 1 .. kMaxNt; default 32)
    static const int v = [] {
        const char* e = std::getenv("HY4_LANE_NT");
        const int n = e ? std::atoi(e) : 32;
        return std::max(1, std::min(kMaxNt, n));
    }();
    return v;
}
constexpr int kRowChunk = 128;   // rows a work item (64 and 32: slower on Sun's Zen 5)
constexpr int kSplitChunk = 32;  // (HY4_LANE_SPLIT: 1536 rows are 96 a core with 16 cores)
constexpr int kSplitTokens = 16; // (HY4_LANE_SPLIT: a decode's windows; a prompt's calls have work for every core)

struct Grp {
    int e, a, c;                    // the expert, its first entry in Scratch::order, how many
    const uint8_t* q4 = nullptr;    // (the expert's 4-bit copy when it has one: the same bits, faster)
};
struct Scratch {
    std::vector<Grp> groups;          // the entries by expert, a group up to kMaxNt of them
    std::vector<float> h, y;          // the entries' h and down outputs
    std::vector<uint8_t> xq, hq;      // the tokens' quantized activations, the entries' quantized h
    std::vector<int> toks, order;     // the tokens that have entries; the entries by expert
    std::vector<int> t_off, t_cur, t_ent;   // per-token entry index lists for parallel reduction
    std::vector<int> gu_node, dn_node;      // NUMA node assignment per chunk
};

}  // namespace

LaneCount& lane_count() {
    static LaneCount c;
    return c;
}

LaneProf& lane_prof() {
    static LaneProf p;
    return p;
}

void place_experts(const CpuExperts& ex, const std::vector<int>& experts, int nodes, const std::atomic<bool>& stop) {
    if (nodes < 2) return;
    for (int e : experts) {
        if (stop.load(std::memory_order_relaxed)) return;
        const int want = e % nodes;
        const uint8_t* g = ex.G((size_t) e);
        const uint8_t* u = ex.U((size_t) e);
        const uint8_t* d = ex.D((size_t) e);
        if (Lane::node_of_page(g) == want && Lane::node_of_page(d) == want) continue;   // (there already)
        volatile uint8_t sink = 0;   // (mapped into this process first: move_pages takes mapped pages)
        for (size_t b = 0; b < ex.g_stride; b += 4096) sink ^= g[b] ^ u[b];
        for (size_t b = 0; b < ex.d_stride; b += 4096) sink ^= d[b];
        Lane::move_to_node(g, ex.g_stride, want);
        Lane::move_to_node(u, ex.g_stride, want);
        Lane::move_to_node(d, ex.d_stride, want);
    }
}

void warm_experts(const CpuExperts& ex, const std::vector<int>& experts, const std::atomic<bool>& stop) {
    volatile uint8_t sink = 0;
    for (int e : experts) {
        if (stop.load(std::memory_order_relaxed)) return;
        const uint8_t* g = ex.G((size_t) e);
        const uint8_t* u = ex.U((size_t) e);
        const uint8_t* d = ex.D((size_t) e);
        for (size_t b = 0; b < ex.g_stride; b += 4096) sink = sink ^ g[b] ^ u[b];
        for (size_t b = 0; b < ex.d_stride; b += 4096) sink = sink ^ d[b];
    }
}

uint64_t ram_available() {
#if defined(_WIN32)
    MEMORYSTATUSEX s{};
    s.dwLength = sizeof(s);
    return GlobalMemoryStatusEx(&s) ? (uint64_t) s.ullAvailPhys : 0;
#else
    const std::string m = read_file("/proc/meminfo");
    const size_t at = m.find("MemAvailable:");
    return at == std::string::npos ? 0 : (uint64_t) std::strtoull(m.c_str() + at + 13, nullptr, 10) * 1024;
#endif
}

void unpin_this_thread() {
#if defined(__linux__)
    cpu_set_t all;
    if (process_mask(all)) pthread_setaffinity_np(pthread_self(), sizeof all, &all);
#endif
}

void lower_this_thread() {
#if defined(_WIN32)
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
    (void) nice(10);   // (Linux: a thread's own nice value)
#endif
}

uint64_t gpu_own_free(int domain, int bus, int dev) {
#if defined(__linux__)
    char p[96];
    std::snprintf(p, sizeof p, "/sys/bus/pci/devices/%04x:%02x:%02x.0/mem_info_vram_", domain, bus, dev);
    const std::string tot = read_file(std::string(p) + "total"), used = read_file(std::string(p) + "used");
    if (tot.empty() || used.empty()) return 0;
    const uint64_t t = std::strtoull(tot.c_str(), nullptr, 10), u = std::strtoull(used.c_str(), nullptr, 10);
    return t > u ? t - u : 0;
#else
    (void) domain;
    (void) bus;
    (void) dev;
    return 0;
#endif
}

uint64_t gpu_dedicated(const void* luid) { return maya::platform::dedicated_bytes(luid); }

uint64_t commit_available() {
#if defined(_WIN32)
    MEMORYSTATUSEX s{};
    s.dwLength = sizeof(s);
    return GlobalMemoryStatusEx(&s)
               ? (uint64_t) s.ullAvailPageFile + maya::platform::commit_growth((uint64_t) s.ullTotalPhys)
               : 0;
#else
    return 0;
#endif
}

void* ram_alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
#if defined(_WIN32)
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#elif defined(__linux__)
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
#if defined(MADV_HUGEPAGE)
    madvise(p, bytes, MADV_HUGEPAGE);
#endif
    return p;
#else
    return std::calloc(1, bytes);
#endif
}
void ram_free(void* p, size_t bytes) {
    if (p == nullptr) return;
#if defined(_WIN32)
    (void) bytes;
    VirtualFree(p, 0, MEM_RELEASE);
#elif defined(__linux__)
    munmap(p, bytes);
#else
    (void) bytes;
    std::free(p);
#endif
}

uint64_t ram_total() {
#if defined(_WIN32)
    MEMORYSTATUSEX s{};
    s.dwLength = sizeof(s);
    return GlobalMemoryStatusEx(&s) ? (uint64_t) s.ullTotalPhys : 0;
#else
    const std::string m = read_file("/proc/meminfo");
    const size_t at = m.find("MemTotal:");
    return at == std::string::npos ? 0 : (uint64_t) std::strtoull(m.c_str() + at + 9, nullptr, 10) * 1024;
#endif
}

void cpu_experts(Lane& lane, const CpuExperts& ex, const std::vector<CpuEntry>& entries, const float* x, int T,
                 float* out) {
    const iqc::IqCpu& f = ex.f;
    const int E = f.n_embd, F = f.n_ff, n = (int) entries.size();
    std::fill(out, out + (size_t) T * E, 0.0f);
    if (n == 0) return;
    LaneProf& lp = lane_prof();
    auto clk = [&] {
        return lp.on ? std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() : 0.0;
    };
    const double tp0 = clk();
    LaneCount& lcm = lane_count();
    const int qmode = lcm.q4x_mode.load(std::memory_order_relaxed);
    const bool trial = qmode == 2 && T == 1;
    const bool use_q4 = qmode == 1 || (trial && (++lcm.trial_tick & 1));
    const auto tt0 = trial ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    thread_local Scratch tls;
    Scratch& sc = tls;   // (the caller's: the workers use it through this reference, never their own thread_local)
    sc.h.resize((size_t) n * F);
    sc.y.resize((size_t) n * E);
    // each token's activations quantized once - the same bytes for all of its experts (each work item quantized its
    // own tokens' before: a decode's 16 experts did a token 12 times over, a row chunk each) - few tokens on the
    // caller, more over the lane
    sc.xq.resize((size_t) T * f.act_bytes);
    sc.toks.clear();
    {
        thread_local std::vector<char> seen;
        seen.assign((size_t) T, 0);
        for (const CpuEntry& c : entries)
            if (!seen[(size_t) c.t]) {
                seen[(size_t) c.t] = 1;
                sc.toks.push_back(c.t);
            }
    }
    const auto qx = [&](int i) {
        const int t = sc.toks[(size_t) i];
        iqc::iq_cpu_quant(f.gu_act, x + (size_t) t * E, E, sc.xq.data() + (size_t) t * f.act_bytes);
    };
    const int nq = (int) sc.toks.size();
    if (nq <= 2)
        for (int i = 0; i < nq; ++i) qx(i);
    else
        lane.parallel_for(nq, qx);
    // the entries grouped by expert (ascending; in each, the entries' order), a group up to kMaxNt of them: an
    // expert's rows read once for its tokens
    std::vector<Grp>& groups = sc.groups;   // (the caller's, as sc: a worker's own thread_local would be another)
    groups.clear();
    sc.order.resize((size_t) n);
    for (int i = 0; i < n; ++i) sc.order[(size_t) i] = i;
    std::stable_sort(sc.order.begin(), sc.order.end(),
                     [&](int i, int j) { return entries[(size_t) i].e < entries[(size_t) j].e; });
    const int gn = group_nt();
    for (int i = 0; i < n;) {
        const int e = entries[(size_t) sc.order[(size_t) i]].e;
        int j = i;
        while (j < n && entries[(size_t) sc.order[(size_t) j]].e == e) ++j;
        const uint8_t* q4 = ex.q4x && use_q4 ? ex.q4x->p[(size_t) e].load(std::memory_order_acquire) : nullptr;
        for (int a = i; a < j; a += gn) groups.push_back({e, a, std::min(gn, j - a), q4});
        i = j;
    }
    static const bool small_fast = [] {
        const char* v = std::getenv("HY4_LANE_SMALL_FAST");
        return v && std::atoi(v) != 0;
    }();
    const int ng = (int) groups.size();
    // HY4_LANE_SPLIT: each core its own run of every matrix's rows, in HY4_LANE_SMALL_FAST's chunks already: every worker
    // has a run then, so none is capped
    const int slots = T <= kSplitTokens ? lane.slots() : 1;
    const bool small_plan = small_fast && slots == 1 && T == 1 && ng <= 4;
    const int gu_rc = slots > 1 ? kSplitChunk : choose_row_chunk(ng, F, T, small_fast);
    const int dn_rc = slots > 1 ? kSplitChunk : choose_row_chunk(ng, E, T, small_fast);
    const int gu_chunks = (F + gu_rc - 1) / gu_rc, dn_chunks = (E + dn_rc - 1) / dn_rc;
    const int nnodes = lane.nodes();
    int gu_node_items[8] = {}, dn_node_items[8] = {}, node_workers[8] = {};
    // each group's expert's NUMA node - e % nodes, where place_experts puts its pages - the work items routed by it
    sc.gu_node.clear();
    sc.dn_node.clear();
    if (nnodes > 1) {
        sc.gu_node.reserve((size_t) ng * (size_t) gu_chunks);
        sc.dn_node.reserve((size_t) ng * (size_t) dn_chunks);
        for (const Grp& gr : groups) {
            const int q = gr.e % nnodes;
            gu_node_items[q] += gu_chunks;
            dn_node_items[q] += dn_chunks;
            for (int c = 0; c < gu_chunks; ++c) sc.gu_node.push_back(q);
            for (int c = 0; c < dn_chunks; ++c) sc.dn_node.push_back(q);
        }
    } else {
        gu_node_items[0] = ng * gu_chunks;
        dn_node_items[0] = ng * dn_chunks;
        if (slots > 1)
            for (int g = 0; g < ng; ++g) {
                for (int c = 0; c < gu_chunks; ++c) sc.gu_node.push_back(c * gu_rc * slots / F);
                for (int c = 0; c < dn_chunks; ++c) sc.dn_node.push_back(c * dn_rc * slots / E);
            }
    }
    lane.active_workers_per_node(node_workers, nnodes);
    const int n_gu = ng * gu_chunks, n_dn = ng * dn_chunks;
    const SmallDispatchPlan gu_plan = plan_small_dispatch(
        n_gu, nnodes, lane.caller_node(), gu_node_items, node_workers, lane.threads(), gu_rc, small_plan, true);
    const SmallDispatchPlan dn_plan = plan_small_dispatch(
        n_dn, nnodes, lane.caller_node(), dn_node_items, node_workers, lane.threads(), dn_rc, small_plan, true);
    const double tp1 = clk();
    lane.parallel_for_cfg(n_gu, [&](int it) {
        const Grp& gr = groups[(size_t) (it / gu_chunks)];
        const int r0 = (it % gu_chunks) * gu_rc, r1 = std::min(F, r0 + gu_rc);
        const void* act[kMaxNt];
        float* ff[kMaxNt];
        for (int k = 0; k < gr.c; ++k) {
            const int id = sc.order[(size_t) (gr.a + k)];
            act[k] = sc.xq.data() + (size_t) entries[(size_t) id].t * f.act_bytes;
            ff[k] = sc.h.data() + (size_t) id * F;
        }
        if (gr.q4)
            iqc::iq_cpu_q4x_gate_up(f, gr.q4, gr.q4 + ex.q4x_gu, act, gr.c, ff, r0, r1, ex.limit);
        else
            iqc::iq_cpu_gate_up(f, ex.G((size_t) gr.e), ex.U((size_t) gr.e), act,
                                gr.c, ff, r0, r1, ex.limit);
    }, sc.gu_node.empty() ? nullptr : &sc.gu_node, gu_plan.node_mask, gu_plan.worker_cap, gu_plan.caller_helps);
    // each entry's h quantized once (each down item quantized its entries' h before: 12 times over in a decode)
    sc.hq.resize((size_t) n * f.h_bytes);
    const auto qh = [&](int i) {
        iqc::iq_cpu_quant(f.d_act, sc.h.data() + (size_t) i * F, F, sc.hq.data() + (size_t) i * f.h_bytes);
    };
    if (n <= 2)
        for (int i = 0; i < n; ++i) qh(i);
    else if (small_fast && n <= 4)
        lane.parallel_for_cfg(n, qh, nullptr, (uint8_t) (1u << lane.caller_node()),
                              (uint8_t) std::max(1, n - 1), true);
    else
        lane.parallel_for(n, qh);
    const double tp2 = clk();
    lane.parallel_for_cfg(n_dn, [&](int it) {
        const Grp& gr = groups[(size_t) (it / dn_chunks)];
        const int r0 = (it % dn_chunks) * dn_rc, r1 = std::min(E, r0 + dn_rc);
        const void* hq[kMaxNt];
        float* y[kMaxNt];
        for (int k = 0; k < gr.c; ++k) {
            const int id = sc.order[(size_t) (gr.a + k)];
            hq[k] = sc.hq.data() + (size_t) id * f.h_bytes;
            y[k] = sc.y.data() + (size_t) id * E;
        }
        if (gr.q4)
            iqc::iq_cpu_q4x_down(f, gr.q4 + 2 * ex.q4x_gu, hq, gr.c, y, r0, r1);
        else
            iqc::iq_cpu_down(f, ex.D((size_t) gr.e), hq, gr.c, y, r0, r1);
    }, sc.dn_node.empty() ? nullptr : &sc.dn_node, dn_plan.node_mask, dn_plan.worker_cap, dn_plan.caller_helps);
    const double tp3 = clk();
    // each token's weighted sum, in its entries' order (parallel across tokens when several tokens are present)
    if (nq >= 4) {
        sc.t_off.assign((size_t) T + 1, 0);
        for (int i = 0; i < n; ++i) ++sc.t_off[(size_t) entries[(size_t) i].t + 1];
        for (int t = 0; t < T; ++t) sc.t_off[(size_t) t + 1] += sc.t_off[(size_t) t];
        sc.t_cur.assign(sc.t_off.begin(), sc.t_off.begin() + T);
        sc.t_ent.resize((size_t) n);
        for (int i = 0; i < n; ++i) sc.t_ent[(size_t) sc.t_cur[(size_t) entries[(size_t) i].t]++] = i;
        lane.parallel_for(nq, [&](int ti) {
            const int t = sc.toks[(size_t) ti];
            float* o = out + (size_t) t * E;
            for (int p = sc.t_off[(size_t) t]; p < sc.t_off[(size_t) t + 1]; ++p) {
                const int i = sc.t_ent[(size_t) p];
                const float w = entries[(size_t) i].w;
                const float* y = sc.y.data() + (size_t) i * E;
                for (int d = 0; d < E; ++d) o[d] += w * y[d];
            }
        });
    } else {
        for (int i = 0; i < n; ++i) {
            const CpuEntry& e = entries[(size_t) i];
            float* o = out + (size_t) e.t * E;
            const float* y = sc.y.data() + (size_t) i * E;
            for (int d = 0; d < E; ++d) o[d] += e.w * y[d];
        }
    }
    {
        long long nq = 0;
        for (const Grp& gr : groups)
            if (gr.q4) nq += gr.c;
        LaneCount& lc = lane_count();
        lc.entries.fetch_add(n, std::memory_order_relaxed);
        if (nq) lc.q4x.fetch_add(nq, std::memory_order_relaxed);
        if (trial) {
            const int k = use_q4 ? 1 : 0;
            lc.trial_s[k] += std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
            lc.trial_entries[k] += n;
            ++lc.trial_calls[k];
        }
    }
    if (lp.on) {
        lp.prep_s += tp1 - tp0;
        lp.gate_up_s += tp2 - tp1;
        lp.down_s += tp3 - tp2;
        const double tp4 = clk();
        lp.sum_s += tp4 - tp3;
        ++lp.calls;
        lp.entries += n;
        if (T == 1) {
            lp.tok_prep_s += tp1 - tp0;
            lp.tok_gate_up_s += tp2 - tp1;
            lp.tok_down_s += tp3 - tp2;
            lp.tok_sum_s += tp4 - tp3;
            ++lp.tok_calls;
            lp.tok_entries += n;
            const int b = std::min(n, 8);
            ++lp.tok_by_n[b];
            lp.tok_s_by_n[b] += tp4 - tp0;
        }
    }
}

bool q4x_probe(Lane& lane, const CpuExperts& ex0, int n_expert, double& ms_file, double& ms_q4x) {
    ms_file = ms_q4x = 0.0;
    CpuExperts ex = ex0;   // (the same file rows; copies of its own)
    if (!ex.q4x_can() || n_expert < 16) return false;
    // up to 64 experts spread over the layer (the file's rows read once first: the page cache timed, not the disk)
    const int n_exp = std::min(64, n_expert);
    std::vector<int> pick((size_t) n_exp);
    for (int i = 0; i < n_exp; ++i) pick[(size_t) i] = (int) ((int64_t) i * n_expert / n_exp);
    ex.q4x = std::make_shared<Q4xSet>(n_expert);
    volatile uint8_t sink = 0;
    for (int e : pick) {
        for (size_t b = 0; b < ex.g_stride; b += 4096) sink = sink ^ ex.G((size_t) e)[b] ^ ex.U((size_t) e)[b];
        for (size_t b = 0; b < ex.d_stride; b += 4096) sink = sink ^ ex.D((size_t) e)[b];
        if (!ex.q4x_make(e)) return false;
    }
    const int E = ex.f.n_embd;
    std::vector<float> x((size_t) E), out((size_t) E);
    uint32_t s = 2463534242u;
    auto rnd = [&s] {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    };
    for (float& v : x) v = ((float) (rnd() % 2001) - 1000.0f) * 1e-3f;
    std::vector<CpuEntry> ent;
    double best[2] = {1e30, 1e30};
    const std::shared_ptr<Q4xSet> set = ex.q4x;
    for (int r = 0; r < 24; ++r) {
        if (r % 2 == 0) {   // (the same 16 experts for both forms)
            std::vector<int> p = pick;
            for (int i = 0; i < 16 && i < n_exp; ++i) std::swap(p[(size_t) i], p[(size_t) (i + rnd() % (uint32_t) (n_exp - i))]);
            ent.clear();
            for (int i = 0; i < 16 && i < n_exp; ++i) ent.push_back({0, p[(size_t) i], 0.25f});
        }
        const int form = r % 2;
        ex.q4x = form ? set : nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        cpu_experts(lane, ex, ent, x.data(), 1, out.data());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (r >= 4) best[form] = std::min(best[form], ms);
    }
    ms_file = best[0];
    ms_q4x = best[1];
    return true;
}

// ------------------------------------------------------------------------------------- the 4-bit copies' verdict
#ifndef HY4_LANE_KERNELS
#define HY4_LANE_KERNELS unknown
#endif
#define HY4_STR2(x) #x
#define HY4_STR(x) HY4_STR2(x)
const char* lane_kernels_id() { return HY4_STR(HY4_LANE_KERNELS); }

namespace {

// the CPU's own name (x86: its brand string; else Linux's cpuinfo), tabs and line ends out
std::string cpu_brand() {
    std::string s;
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int r[4] = {0, 0, 0, 0};
    __cpuid(r, (int) 0x80000000);
    if ((unsigned) r[0] >= 0x80000004u)
        for (int leaf = 0; leaf < 3; ++leaf) {
            __cpuid(r, (int) (0x80000002u + leaf));
            s.append((const char*) r, 16);
        }
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    unsigned w[4] = {0, 0, 0, 0};
    if (__get_cpuid(0x80000000u, &w[0], &w[1], &w[2], &w[3]) && w[0] >= 0x80000004u)
        for (unsigned leaf = 0x80000002u; leaf <= 0x80000004u; ++leaf)
            if (__get_cpuid(leaf, &w[0], &w[1], &w[2], &w[3])) s.append((const char*) w, 16);
#endif
#if defined(__linux__)
    if (s.find_first_not_of(std::string(" \0", 2)) == std::string::npos) {
        const std::string info = read_file("/proc/cpuinfo");
        for (const char* k : {"model name", "Hardware", "CPU part"}) {
            const size_t at = info.find(k);
            if (at == std::string::npos) continue;
            const size_t colon = info.find(':', at), end = info.find('\n', at);
            if (colon != std::string::npos && colon < end) s = info.substr(colon + 1, end - colon - 1);
            break;
        }
    }
#endif
    std::string out;
    for (char ch : s) {
        if (ch == '\0') break;
        out += (ch == '\t' || ch == '\n' || ch == '\r') ? ' ' : ch;
    }
    const size_t b0 = out.find_first_not_of(' '), b1 = out.find_last_not_of(' ');
    return b0 == std::string::npos ? std::string("cpu") : out.substr(b0, b1 - b0 + 1);
}

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> f;
    size_t a = 0;
    for (size_t t; (t = line.find('\t', a)) != std::string::npos; a = t + 1) f.push_back(line.substr(a, t - a));
    f.push_back(line.substr(a));
    return f;
}

}  // namespace

std::string q4x_memo_key(const std::string& model, int lane_threads) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "|threads %u|RAM %.0f GB|lane %d threads|", std::thread::hardware_concurrency(),
                  (double) ram_total() / 1e9, lane_threads);
    std::string k = cpu_brand() + buf + model + "|lane kernels " + lane_kernels_id();
    for (char& ch : k)
        if (ch == '\t' || ch == '\n' || ch == '\r') ch = ' ';
    return k;
}

Q4xMemo q4x_memo_get(const std::string& path, const std::string& key) {
    Q4xMemo m;
    std::ifstream f(path);
    for (std::string line; f && std::getline(f, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const std::vector<std::string> v = split_tabs(line);   // key, kept|dropped, us with, us without, date
        if (v.size() < 5 || v[0] != key || (v[1] != "kept" && v[1] != "dropped")) continue;
        m.found = true;
        m.kept = v[1] == "kept";
        m.us_with = std::atof(v[2].c_str());
        m.us_without = std::atof(v[3].c_str());
        m.date = v[4];
    }
    return m;
}

bool q4x_memo_put(const std::string& path, const std::string& key, Q4xMemo m) {
    if (path.empty()) return false;
    std::vector<std::string> keep;
    {
        std::ifstream f(path);
        for (std::string line; f && std::getline(f, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#' || split_tabs(line)[0] == key) continue;
            keep.push_back(line);
        }
    }
    const std::time_t now = std::time(nullptr);
    char day[16] = "?";
    std::tm tmv{};
#if defined(_WIN32)
    if (localtime_s(&tmv, &now) == 0) std::strftime(day, sizeof day, "%Y-%m-%d", &tmv);
#else
    if (localtime_r(&now, &tmv)) std::strftime(day, sizeof day, "%Y-%m-%d", &tmv);
#endif
    m.date = day;
    char nums[64];
    std::snprintf(nums, sizeof nums, "%.1f\t%.1f\t", m.us_with, m.us_without);
    keep.push_back(key + "\t" + (m.kept ? "kept" : "dropped") + "\t" + nums + m.date);
    const std::string tmp = path + ".new";
    {
        std::ofstream o(tmp, std::ios::trunc);
        if (!o) return false;
        o << "# maya-hy4: the CPU lane's 4-bit expert copies, measured on this PC - a line a PC, model and lane kernels\n"
             "# (key, kept / dropped, an expert run's us with them and without, date); delete a line, or run\n"
             "# maya --speed-calibration, to measure again\n";
        for (const std::string& l : keep) o << l << "\n";
        if (!o.flush()) return false;
    }
    std::remove(path.c_str());   // (Windows: rename does not replace)
    return std::rename(tmp.c_str(), path.c_str()) == 0;
}

}  // namespace hy4
