#include "nc_threads.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define NC_HAVE_X86_F16C_DISPATCH 1
#elif defined(_MSC_VER)
#include <intrin.h>
#endif
namespace nc {
namespace {
inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(_M_ARM64) && defined(_MSC_VER)
    __yield();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

void pin_thread_to_cpu(std::thread & th, int cpu_id) {
    if (cpu_id < 0) { return; }
#if defined(__linux__)
    if (cpu_id >= CPU_SETSIZE) { return; }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void) pthread_setaffinity_np(th.native_handle(), sizeof(set), &set);
#elif defined(_WIN32)
    if (cpu_id < 64) {
        (void) SetThreadAffinityMask(reinterpret_cast<HANDLE>(th.native_handle()),
                                     static_cast<DWORD_PTR>(1ULL) << cpu_id);
    }
#else
    (void) th;
#endif
}
}  // namespace

std::vector<int> apply_cpu_lane_order(const std::vector<int> & allowed, const char * env_list) {
    if (!env_list || !*env_list || allowed.empty()) { return allowed; }
    std::set<int> allow_set(allowed.begin(), allowed.end());
    std::set<int> used;
    std::vector<int> out;
    out.reserve(allowed.size());
    const char * p = env_list;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',') { ++p; }
        if (!*p) { break; }
        char * end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end != p) {
            const int cid = (int) v;
            if (allow_set.count(cid) && used.insert(cid).second) {
                out.push_back(cid);
            }
            p = end;
        } else {
            while (*p && *p != ',') { ++p; }
        }
    }
    for (int cid : allowed) {
        if (used.insert(cid).second) { out.push_back(cid); }
    }
    return out;
}

std::vector<std::vector<int>> numa_physical_cpus() {
    const int logical = (int) std::max(1u, std::thread::hardware_concurrency());
    const char * env_numa = std::getenv("MAYA_NC_NUMA");
    const bool force_single = (env_numa && (std::strcmp(env_numa, "0") == 0 || std::strcmp(env_numa, "off") == 0));
    const char * env_spread = std::getenv("MAYA_NC_CPU_LANE_SPREAD");
    const bool spread_l3 = !(env_spread && (std::strcmp(env_spread, "0") == 0 || std::strcmp(env_spread, "off") == 0));
#if defined(__linux__)
    cpu_set_t aff;
    CPU_ZERO(&aff);
    const bool have_aff = (sched_getaffinity(0, sizeof(aff), &aff) == 0);
    std::set<std::pair<int, int>> seen_cores;
    std::map<int, std::vector<int>> by_node;
    const int limit = std::min(logical, (int) CPU_SETSIZE);
    for (int c = 0; c < limit; ++c) {
        if (have_aff && !CPU_ISSET(c, &aff)) { continue; }
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        std::ifstream f1(base + "core_id"), f2(base + "physical_package_id");
        int core = -1, pkg = -1;
        if (!(f1 >> core) || !(f2 >> pkg)) { continue; }
        if (!seen_cores.insert({pkg, core}).second) { continue; }
        int node = pkg >= 0 ? pkg : 0;
        // Prefer actual NUMA node id from sysfs if present (handles SNC / sub-NUMA / EPYC NPS)
        for (int n = 0; n < 16; ++n) {
            std::ifstream fn("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/node" + std::to_string(n) + "/cpulist");
            if (fn.good()) { node = n; break; }
        }
        by_node[node].push_back(c);
    }
    auto interleave_l3 = [&](std::vector<int> & cpus) {
        if (!spread_l3 || cpus.size() <= 2) { return; }
        std::map<std::string, std::vector<int>> groups;
        std::vector<std::string> group_order;
        for (int c : cpus) {
            std::string key;
            std::ifstream fl3("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache/index3/shared_cpu_list");
            if (fl3 && std::getline(fl3, key) && !key.empty()) {
                // key is the L3 group cpulist (e.g. "0-7" or "0-3,16-19")
            } else {
                key = "default";
            }
            if (groups.find(key) == groups.end()) { group_order.push_back(key); }
            groups[key].push_back(c);
        }
        if (groups.size() <= 1) { return; }
        std::vector<int> interleaved;
        interleaved.reserve(cpus.size());
        size_t idx = 0;
        bool more = true;
        while (more) {
            more = false;
            for (const auto & k : group_order) {
                const auto & v = groups[k];
                if (idx < v.size()) {
                    interleaved.push_back(v[idx]);
                    more = true;
                }
            }
            ++idx;
        }
        cpus.swap(interleaved);
    };
    if (!by_node.empty()) {
        for (auto & kv : by_node) { interleave_l3(kv.second); }
        if (force_single || by_node.size() == 1) {
            std::vector<int> all;
            for (auto & kv : by_node) { all.insert(all.end(), kv.second.begin(), kv.second.end()); }
            return {apply_cpu_lane_order(all, std::getenv("MAYA_NC_CPU_LANE_CPUS"))};
        }
        std::vector<std::vector<int>> out;
        out.reserve(by_node.size());
        for (auto & kv : by_node) {
            if (!kv.second.empty()) { out.push_back(std::move(kv.second)); }
        }
        if (!out.empty()) { return out; }
    }
#elif defined(_WIN32)
    auto query_lpi = [](LOGICAL_PROCESSOR_RELATIONSHIP rel, std::vector<uint8_t> & buf) -> bool {
        DWORD len = 0;
        GetLogicalProcessorInformationEx(rel, nullptr, &len);
        if (len == 0) { return false; }
        buf.resize(len);
        return GetLogicalProcessorInformationEx(
                   rel, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len) != 0;
    };
    std::vector<uint8_t> nb, cb;
    if (query_lpi(RelationProcessorCore, cb)) {
        DWORD_PTR proc_mask = 0, sys_mask = 0;
        const KAFFINITY allowed =
            (GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) && proc_mask != 0)
                ? static_cast<KAFFINITY>(proc_mask)
                : ~static_cast<KAFFINITY>(0);
        std::vector<KAFFINITY> node_masks;
        if (query_lpi(RelationNumaNode, nb)) {
            for (size_t o = 0; o < nb.size();) {
                auto * e = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(nb.data() + o);
                if (e->Size == 0) { break; }
                if (e->NumaNode.GroupMask.Group == 0) { node_masks.push_back(e->NumaNode.GroupMask.Mask); }
                o += e->Size;
            }
        }
        if (node_masks.empty()) { node_masks.push_back(~static_cast<KAFFINITY>(0)); }
        struct WinCore { int cpu; int eff; };
        std::vector<std::vector<WinCore>> by_node(node_masks.size());
        for (size_t o = 0; o < cb.size();) {
            auto * e = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(cb.data() + o);
            if (e->Size == 0) { break; }
            if (e->Processor.GroupCount > 0 && e->Processor.GroupMask[0].Group == 0) {
                const KAFFINITY m = e->Processor.GroupMask[0].Mask & allowed;
                if (m != 0) {
                    int first_cpu = -1;
                    for (int bit = 0; bit < 64; ++bit) {
                        if ((m >> bit) & KAFFINITY(1)) { first_cpu = bit; break; }
                    }
                    if (first_cpu >= 0) {
                        size_t ni = 0;
                        for (size_t i = 0; i < node_masks.size(); ++i) {
                            if (node_masks[i] & (KAFFINITY(1) << first_cpu)) { ni = i; break; }
                        }
                        by_node[ni].push_back({first_cpu, (int) e->Processor.EfficiencyClass});
                    }
                }
            }
            o += e->Size;
        }
        // Order performance cores (higher EfficiencyClass) ahead of efficiency cores within each node.
        std::vector<std::vector<int>> out;
        for (auto & nc_vec : by_node) {
            if (nc_vec.empty()) { continue; }
            std::stable_sort(nc_vec.begin(), nc_vec.end(), [](const WinCore & a, const WinCore & b) {
                return a.eff != b.eff ? (a.eff > b.eff) : (a.cpu < b.cpu);
            });
            std::vector<int> ids;
            ids.reserve(nc_vec.size());
            for (const auto & c : nc_vec) { ids.push_back(c.cpu); }
            out.push_back(std::move(ids));
        }
        if (!out.empty()) {
            if (force_single || out.size() == 1) {
                std::vector<int> all;
                for (auto & v : out) { all.insert(all.end(), v.begin(), v.end()); }
                return {apply_cpu_lane_order(all, std::getenv("MAYA_NC_CPU_LANE_CPUS"))};
            }
            return out;
        }
    }
#endif
    (void) force_single;
    (void) spread_l3;
    std::vector<int> fallback;
    fallback.reserve((size_t) logical);
    for (int c = 0; c < logical; ++c) { fallback.push_back(c); }
    return {apply_cpu_lane_order(fallback, std::getenv("MAYA_NC_CPU_LANE_CPUS"))};
}

int physical_core_count() {
    const int logical = (int) std::max(1u, std::thread::hardware_concurrency());
#if defined(_WIN32) || defined(__linux__)
    const auto nodes = numa_physical_cpus();
    int total = 0;
    for (const auto & v : nodes) { total += (int) v.size(); }
    return total > 0 ? std::min(logical, total) : logical;
#else
    return logical;
#endif
}

struct thread_pool::impl {
    std::vector<std::thread> workers;
    int spin_us = 200;

    // Current batch (set by caller before publishing gen_)
    const std::function<void(int64_t, int64_t)> * fn = nullptr;
    int64_t n = 0;
    int64_t chunk = 1;
    int64_t n_chunks = 0;
    bool    active_batch = false;

    // 64-bit ticket: (generation << 32) | next_chunk_index (same lock-free design as ds4_pool.hpp)
    alignas(64) std::atomic<uint64_t> ticket{0};
    alignas(64) std::atomic<uint64_t> gen{0};
    alignas(64) std::atomic<int64_t>  done{0};
    alignas(64) std::atomic<int>      sleeping{0};
    std::atomic<bool> stop{false};

    std::mutex mtx;
    std::condition_variable cv_start;
    std::mutex err_mtx;
    std::exception_ptr err;

    static impl *& tl_in_pool() {
        static thread_local impl * cur = nullptr;
        return cur;
    }

    void run_chunks(uint64_t g) {
        struct pool_guard {
            impl * prev;
            explicit pool_guard(impl * cur) : prev(tl_in_pool()) { tl_in_pool() = cur; }
            ~pool_guard() { tl_in_pool() = prev; }
        } guard(this);
        int64_t local_done = 0;
        const int64_t nc = n_chunks;
        const int64_t ch = chunk;
        const int64_t nn = n;
        const auto * f   = fn;
        for (;;) {
            uint64_t t = ticket.load(std::memory_order_acquire);
            if ((t >> 32) != g) { break; }
            const int64_t c = (int64_t) (t & 0xffffffffu);
            if (c >= nc) { break; }
            if (!ticket.compare_exchange_weak(t, t + 1u, std::memory_order_acq_rel)) { continue; }
            const int64_t b = c * ch;
            const int64_t e = std::min(nn, b + ch);
            try {
                (*f)(b, e);
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mtx);
                if (!err) { err = std::current_exception(); }
            }
            ++local_done;
        }
        if (local_done > 0) {
            done.fetch_add(local_done, std::memory_order_acq_rel);
        }
    }

    void loop() {
        uint64_t seen = 0;
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t g;
            unsigned spin = 0;
            for (;;) {
                g = gen.load(std::memory_order_acquire);
                if (g != seen || stop.load(std::memory_order_relaxed)) { break; }
                cpu_relax();
                if (spin_us <= 0 ||
                    ((++spin & 0xffu) == 0u &&
                     std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us))) {
                    std::unique_lock<std::mutex> lk(mtx);
                    sleeping.fetch_add(1, std::memory_order_seq_cst);
                    cv_start.wait(lk, [&] {
                        return gen.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_seq_cst);
                    });
                    sleeping.fetch_sub(1, std::memory_order_release);
                }
            }
            if (stop.load(std::memory_order_acquire)) { return; }
            seen = g;
            run_chunks(g);
        }
    }
};

thread_pool::thread_pool(int n_threads, const std::vector<int> & pin_cpus, int spin_us, bool caller_helps) : p_(new impl) {
    if (n_threads <= 0) { n_threads = physical_core_count(); }
    n_threads_ = std::max(1, n_threads);
    p_->spin_us = std::max(0, spin_us);
    const int n_workers = caller_helps ? (n_threads_ - 1) : n_threads_;
    const int pin_off   = caller_helps ? 1 : 0;
    p_->workers.reserve((size_t) std::max(0, n_workers));
    for (int i = 0; i < n_workers; ++i) {
        p_->workers.emplace_back([this] { p_->loop(); });
        if (!pin_cpus.empty()) {
            pin_thread_to_cpu(p_->workers.back(), pin_cpus[(size_t) (i + pin_off) % pin_cpus.size()]);
        }
    }
}

thread_pool::~thread_pool() {
    p_->stop.store(true, std::memory_order_release);
    { std::lock_guard<std::mutex> lk(p_->mtx); }
    p_->cv_start.notify_all();
    for (auto & t : p_->workers) { t.join(); }
}

void thread_pool::start(int64_t n, const std::function<void(int64_t, int64_t)> & fn, int64_t min_chunk) {
    p_->active_batch = false;
    if (n <= 0) { return; }
    if (p_->workers.empty()) {
        fn(0, n);
        return;
    }
    int64_t chunk = 1;
    if (min_chunk > 0) {
        const int64_t target = (n + (int64_t) n_threads_ * 4 - 1) / ((int64_t) n_threads_ * 4);
        chunk = std::max(min_chunk, target);
    }
    const int64_t nc     = (n + chunk - 1) / chunk;
    const uint64_t g     = (p_->gen.load(std::memory_order_relaxed) + 1u) & 0xffffffffu;
    p_->ticket.store((g << 32) | 0x7fffffffu, std::memory_order_seq_cst);
    p_->fn           = &fn;
    p_->n            = n;
    p_->chunk        = chunk;
    p_->n_chunks     = nc;
    p_->err          = nullptr;
    p_->done.store(0, std::memory_order_relaxed);
    p_->active_batch = true;
    p_->ticket.store(g << 32, std::memory_order_release);
    p_->gen.store(g, std::memory_order_seq_cst);
    if (p_->sleeping.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(p_->mtx);
        p_->cv_start.notify_all();
    }
}

void thread_pool::help() {
    if (!p_->active_batch) { return; }
    p_->run_chunks(p_->gen.load(std::memory_order_acquire));
}

void thread_pool::wait() {
    if (!p_->active_batch) { return; }
    const int64_t nc = p_->n_chunks;
    while (p_->done.load(std::memory_order_acquire) < nc) {
        cpu_relax();
    }
    p_->fn = nullptr;
    p_->active_batch = false;
    if (p_->err) {
        std::exception_ptr e = p_->err;
        p_->err = nullptr;
        std::rethrow_exception(e);
    }
}

void thread_pool::parallel_for(int64_t n, const std::function<void(int64_t, int64_t)> & fn, int64_t min_chunk) {
    if (n <= 0) { return; }
    if (p_->workers.empty() || impl::tl_in_pool() == p_.get() || (min_chunk > 0 && n <= min_chunk)) {
        fn(0, n);
        return;
    }
    start(n, fn, min_chunk);
    help();
    wait();
}

namespace {
inline float f16_to_f32_scalar(uint16_t h) {
    const uint32_t s = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t e = ((uint32_t) h >> 10) & 0x1fu;
    const uint32_t m = (uint32_t) h & 0x3ffu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) { u = s; }
        else {
            uint32_t mm = m, ee = 127u - 14u;
            while ((mm & 0x400u) == 0u) { mm <<= 1; --ee; }
            u = s | (ee << 23) | ((mm & 0x3ffu) << 13);
        }
    } else if (e == 31u) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16_scalar(float f) {
    if (f > 65504.0f) { f = 65504.0f; }
    else if (f < -65504.0f) { f = -65504.0f; }
    uint32_t u;
    std::memcpy(&u, &f, sizeof(f));
    const uint16_t s = (uint16_t) ((u >> 16) & 0x8000u);
    const int      e = (int) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t       m = u & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) { return s; }
        m = (m | 0x800000u) >> (1 - e);
        return (uint16_t) (s | ((m + 0x1000u) >> 13));
    }
    if (e >= 31) { return (uint16_t) (s | 0x7bffu); }
    return (uint16_t) (s | ((uint32_t) e << 10) | ((m + 0x1000u) >> 13));
}

void f16_sum_range_scalar(const uint16_t * const * ins, int n_devs, uint16_t * out, int64_t b, int64_t e) {
    for (int64_t i = b; i < e; ++i) {
        float acc = f16_to_f32_scalar(ins[0][i]);
        for (int d = 1; d < n_devs; ++d) { acc += f16_to_f32_scalar(ins[d][i]); }
        out[i] = f32_to_f16_scalar(acc);
    }
}

#ifdef NC_HAVE_X86_F16C_DISPATCH
__attribute__((target("avx2,f16c")))
void f16_sum_range_avx2(const uint16_t * const * ins, int n_devs, uint16_t * out, int64_t b, int64_t e) {
    const __m256 vmax = _mm256_set1_ps(65504.0f);
    const __m256 vmin = _mm256_set1_ps(-65504.0f);
    int64_t i = b;
    if (n_devs == 4) {
        const uint16_t * p0 = ins[0];
        const uint16_t * p1 = ins[1];
        const uint16_t * p2 = ins[2];
        const uint16_t * p3 = ins[3];
        for (; i + 16 <= e; i += 16) {
            __m256 a0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + i)));
            __m256 a1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + i + 8)));
            a0 = _mm256_add_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + i))));
            a1 = _mm256_add_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + i + 8))));
            a0 = _mm256_add_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p2 + i))));
            a1 = _mm256_add_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p2 + i + 8))));
            a0 = _mm256_add_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p3 + i))));
            a1 = _mm256_add_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p3 + i + 8))));
            a0 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, a0));
            a1 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, a1));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i), _mm256_cvtps_ph(a0, _MM_FROUND_TO_NEAREST_INT));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i + 8), _mm256_cvtps_ph(a1, _MM_FROUND_TO_NEAREST_INT));
        }
    } else if (n_devs == 2) {
        const uint16_t * p0 = ins[0];
        const uint16_t * p1 = ins[1];
        for (; i + 16 <= e; i += 16) {
            __m256 a0 = _mm256_add_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + i))),
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + i))));
            __m256 a1 = _mm256_add_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + i + 8))),
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + i + 8))));
            a0 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, a0));
            a1 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, a1));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i), _mm256_cvtps_ph(a0, _MM_FROUND_TO_NEAREST_INT));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i + 8), _mm256_cvtps_ph(a1, _MM_FROUND_TO_NEAREST_INT));
        }
    }
    for (; i + 8 <= e; i += 8) {
        __m256 a = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(ins[0] + i)));
        for (int d = 1; d < n_devs; ++d) {
            a = _mm256_add_ps(a, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(ins[d] + i))));
        }
        a = _mm256_min_ps(vmax, _mm256_max_ps(vmin, a));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i), _mm256_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT));
    }
    if (i < e) { f16_sum_range_scalar(ins, n_devs, out, i, e); }
}
#endif
}  // namespace

void f16_allreduce_sum_cpu(thread_pool & pool, const uint16_t * const * ins, int n_devs, uint16_t * out, size_t n) {
    if (n == 0 || n_devs <= 0) { return; }
    if (n_devs == 1) {
        std::memcpy(out, ins[0], n * sizeof(uint16_t));
        return;
    }
#ifdef NC_HAVE_X86_F16C_DISPATCH
    static const bool has_avx2_f16c = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c"));
    if (has_avx2_f16c) {
        pool.parallel_for((int64_t) n, [&](int64_t b, int64_t e) {
            f16_sum_range_avx2(ins, n_devs, out, b, e);
        }, 16384);
        return;
    }
#endif
    pool.parallel_for((int64_t) n, [&](int64_t b, int64_t e) {
        f16_sum_range_scalar(ins, n_devs, out, b, e);
    }, 16384);
}

namespace {
void i8_blk256_sum_range_scalar(const int8_t * const * q_ins, const float * const * s_ins, int n_devs,
                                int8_t * q_out, float * s_out, int64_t b0, int64_t b1) {
    float tmp[256];
    for (int64_t b = b0; b < b1; ++b) {
        const size_t off = (size_t) b * 256u;
        const float s0 = s_ins[0][b];
        const int8_t * p0 = q_ins[0] + off;
        for (int i = 0; i < 256; ++i) { tmp[i] = s0 * (float) p0[i]; }
        for (int d = 1; d < n_devs; ++d) {
            const float sd = s_ins[d][b];
            const int8_t * pd = q_ins[d] + off;
            for (int i = 0; i < 256; ++i) { tmp[i] += sd * (float) pd[i]; }
        }
        float mx = 0.0f;
        for (int i = 0; i < 256; ++i) {
            const float a = std::fabs(tmp[i]);
            if (a > mx) { mx = a; }
        }
        const float sc  = mx > 1e-30f ? (mx / 127.0f) : 0.0f;
        const float inv = mx > 1e-30f ? (127.0f / mx) : 0.0f;
        s_out[b] = sc;
        int8_t * po = q_out + off;
        for (int i = 0; i < 256; ++i) {
            int qi = (int) std::lrintf(tmp[i] * inv);
            if (qi > 127) { qi = 127; }
            else if (qi < -127) { qi = -127; }
            po[i] = (int8_t) qi;
        }
    }
}

#ifdef NC_HAVE_X86_F16C_DISPATCH
__attribute__((target("avx2,fma")))
void i8_blk256_sum_range_avx2(const int8_t * const * q_ins, const float * const * s_ins, int n_devs,
                              int8_t * q_out, float * s_out, int64_t b0, int64_t b1) {
    alignas(32) float tmp[256];
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int64_t b = b0; b < b1; ++b) {
        const size_t off = (size_t) b * 256u;
        __m256 vmax = _mm256_setzero_ps();
        if (n_devs == 4) {
            const __m256 s0 = _mm256_set1_ps(s_ins[0][b]);
            const __m256 s1 = _mm256_set1_ps(s_ins[1][b]);
            const __m256 s2 = _mm256_set1_ps(s_ins[2][b]);
            const __m256 s3 = _mm256_set1_ps(s_ins[3][b]);
            const int8_t * p0 = q_ins[0] + off;
            const int8_t * p1 = q_ins[1] + off;
            const int8_t * p2 = q_ins[2] + off;
            const int8_t * p3 = q_ins[3] + off;
            for (int i = 0; i < 256; i += 8) {
                __m256 a = _mm256_mul_ps(s0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p0 + i)))));
                a = _mm256_fmadd_ps(s1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p1 + i)))), a);
                a = _mm256_fmadd_ps(s2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p2 + i)))), a);
                a = _mm256_fmadd_ps(s3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p3 + i)))), a);
                _mm256_store_ps(tmp + i, a);
                vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, a));
            }
        } else {
            const __m256 s0 = _mm256_set1_ps(s_ins[0][b]);
            const int8_t * p0 = q_ins[0] + off;
            for (int i = 0; i < 256; i += 8) {
                __m256 a = _mm256_mul_ps(s0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p0 + i)))));
                for (int d = 1; d < n_devs; ++d) {
                    const __m256 sd = _mm256_set1_ps(s_ins[d][b]);
                    a = _mm256_fmadd_ps(sd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(q_ins[d] + off + i)))), a);
                }
                _mm256_store_ps(tmp + i, a);
                vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, a));
            }
        }
        __m128 hi = _mm256_extractf128_ps(vmax, 1);
        __m128 lo = _mm256_castps256_ps128(vmax);
        __m128 m4 = _mm_max_ps(lo, hi);
        __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
        const float mx  = _mm_cvtss_f32(m1);
        const float sc  = mx > 1e-30f ? (mx / 127.0f) : 0.0f;
        const float inv = mx > 1e-30f ? (127.0f / mx) : 0.0f;
        s_out[b] = sc;
        const __m256 vinv = _mm256_set1_ps(inv);
        int8_t * po = q_out + off;
        for (int i = 0; i < 256; i += 16) {
            const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(tmp + i), vinv));
            const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(tmp + i + 8), vinv));
            const __m256i p16 = _mm256_packs_epi32(i0, i1);
            const __m256i p16_ord = _mm256_permute4x64_epi64(p16, 0xD8);
            const __m128i lo16 = _mm256_castsi256_si128(p16_ord);
            const __m128i hi16 = _mm256_extracti128_si256(p16_ord, 1);
            const __m128i p8 = _mm_packs_epi16(lo16, hi16);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(po + i), p8);
        }
    }
}
#endif
}  // namespace

void i8_blk256_allreduce_sum_cpu(thread_pool & pool, const int8_t * const * q_ins, const float * const * s_ins,
                                 int n_devs, int8_t * q_out, float * s_out, size_t blk0, size_t n_blks) {
    if (n_blks == 0 || n_devs <= 0) { return; }
#ifdef NC_HAVE_X86_F16C_DISPATCH
    static const bool has_avx2_fma = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
    if (has_avx2_fma) {
        pool.parallel_for((int64_t) n_blks, [&](int64_t b, int64_t e) {
            i8_blk256_sum_range_avx2(q_ins, s_ins, n_devs, q_out, s_out, (int64_t) blk0 + b, (int64_t) blk0 + e);
        }, 64);
        return;
    }
#endif
    pool.parallel_for((int64_t) n_blks, [&](int64_t b, int64_t e) {
        i8_blk256_sum_range_scalar(q_ins, s_ins, n_devs, q_out, s_out, (int64_t) blk0 + b, (int64_t) blk0 + e);
    }, 64);
}
}  // namespace nc
