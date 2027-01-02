// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// expert_pool.cpp - model-agnostic 3-tier routed-expert pool implementation
// with #2113 thread-safe worker pool, #2119 external VRAM reserve accounting,
// #2162 low-reserve late-alloc guard & spill-to-RAM, and #2166 per-device
// compute->copy->compute swap event fences.
#include "expert_pool.h"
#include "cold_start_policy.h"
#include "cpu_ram_lane.h"
#include "runtime_policy.h"

#include "cpu/cpu_schedule_policy.h"
#include "q4_dev_tiers.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#endif

namespace maya::exec {

bool should_trim_disk_mmap_for_ram(uint64_t total_phys, uint64_t avail_phys) noexcept {
#if defined(_WIN32)
    if (total_phys == 0u) return false;
    const uint64_t keep_free = std::max<uint64_t>(10ull << 30, total_phys / 9ull);
    return avail_phys < keep_free;
#else
    (void) total_phys;
    (void) avail_phys;
    return false;
#endif
}

namespace {

constexpr uint64_t kAlign = 256u;

#if defined(_WIN32)
uint64_t win_hip_vram_chunk_gran(uint64_t ref_bytes, uint64_t max_chunk, size_t n_groups) noexcept {
    const uint64_t g_cnt  = std::max<uint64_t>(1ull, static_cast<uint64_t>(n_groups));
    const uint64_t target = ref_bytes / std::max<uint64_t>(g_cnt * 2ull, 32ull);
    const uint64_t lo_b   = (ref_bytes < (8ull << 30)) ? (16ull << 20) : (32ull << 20);
    const uint64_t hi_b   = (ref_bytes >= (16ull << 30)) ? std::min<uint64_t>(max_chunk, 512ull << 20)
                          : (ref_bytes >= (8ull << 30))  ? std::min<uint64_t>(max_chunk, 128ull << 20)
                                                         : (64ull << 20);
    uint64_t gran = lo_b;
    while ((gran << 1u) <= target && (gran << 1u) <= hi_b) {
        gran <<= 1u;
    }
    return std::min<uint64_t>(max_chunk, std::max<uint64_t>(lo_b, std::min<uint64_t>(gran, hi_b)));
}
#endif

// RAM tier bytes held by every pool of this process that may use pageable RAM (the pools of one
// process share the machine's RAM, and the system's available figure does not fall with their memory).
std::atomic<uint64_t> g_pageable_ram_tier_bytes{0};
// Serializes host-side pageable RAM budget planning + reservation across concurrent pool finalizations.
std::mutex g_pageable_ram_plan_mtx;

void advise_seq_read(const uint8_t *src, uint64_t n) {
#if defined(__linux__)
    if (!src || n < (16ull << 20)) return;
    const uintptr_t p0 = reinterpret_cast<uintptr_t>(src) & ~static_cast<uintptr_t>(4095u);
    const uintptr_t p1 = (reinterpret_cast<uintptr_t>(src) + static_cast<uintptr_t>(n) + 4095u) & ~static_cast<uintptr_t>(4095u);
    if (p1 > p0) {
        (void) ::madvise(reinterpret_cast<void *>(p0), static_cast<size_t>(p1 - p0), MADV_SEQUENTIAL);
    }
#else
    (void) src;
    (void) n;
#endif
}

void drop_mmap_pages(const uint8_t *src, uint64_t n, uint64_t min_bytes = (16ull << 20)) {
#if defined(__linux__)
    // Only drop large file-backed tensor mappings so small heap test buffers are untouched.
    if (!src || n < min_bytes) return;
    const uintptr_t p0 = (reinterpret_cast<uintptr_t>(src) + 4095u) & ~static_cast<uintptr_t>(4095u);
    const uintptr_t p1 = (reinterpret_cast<uintptr_t>(src) + static_cast<uintptr_t>(n)) & ~static_cast<uintptr_t>(4095u);
    if (p1 > p0) {
        (void) ::madvise(reinterpret_cast<void *>(p0), static_cast<size_t>(p1 - p0), MADV_DONTNEED);
    }
#elif defined(_WIN32)
    // VirtualUnlock on unlocked MapViewOfFile pages trims them from the process working set
    // (returning FALSE / ERROR_NOT_LOCKED) so 35+ GiB GGUF preloads do not exhaust host RAM.
    if (!src || n < min_bytes) return;
    const uintptr_t p0 = (reinterpret_cast<uintptr_t>(src) + 4095u) & ~static_cast<uintptr_t>(4095u);
    const uintptr_t p1 = (reinterpret_cast<uintptr_t>(src) + static_cast<uintptr_t>(n)) & ~static_cast<uintptr_t>(4095u);
    if (p1 > p0) {
        (void) ::VirtualUnlock(reinterpret_cast<LPVOID>(p0), static_cast<SIZE_T>(p1 - p0));
    }
#else
    (void) src;
    (void) n;
    (void) min_bytes;
#endif
}

uint64_t align_up(uint64_t n, uint64_t a = kAlign) {
    return ((n + a - 1u) / a) * a;
}

uint64_t sub_sat(uint64_t a, uint64_t b) {
    return a > b ? (a - b) : 0ull;
}

uint64_t add_sat(uint64_t a, uint64_t b) {
    return (b > UINT64_MAX - a) ? UINT64_MAX : (a + b);
}

bool is_gpu_native_type(uint32_t type) {
    switch (type) {
    case q4::T_Q4_K:
    case q4::T_Q5_K:
    case q4::T_Q6_K:
    case q4::T_Q8_0:
    case q4::T_IQ4_XS:
    case q4::T_IQ3_S:
    case q4::T_IQ3_XXS:
    case q4::T_IQ2_XXS:
    case q4::T_IQ2_XS:
    case q4::T_IQ2_S:
    case q4::T_IQ1_M:
    case q4::T_IQ1_S:
    case q4::T_BF16:
    case q4::T_F16:
    case q4::T_F32:
    case q4::T_MXFP4:
    case q4::T_Q4_0:
    case q4::T_Q4_1:
    case q4::T_Q5_0:
    case q4::T_Q5_1:
    case q4::T_Q2_K:
    case q4::T_Q3_K:
    case q4::T_IQ4_NL:
    case q4::T_F8_E4M3:
    case q4::T_NVFP4:
    case q4::T_Q2_0:
        return true;
    default:
        return false;
    }
}

void decode_slice_f32(const q4::gguf_tensor *t, uint32_t expert, std::vector<float> &out) {
    const int64_t n_in  = t->ne[0];
    const int64_t n_out = t->ne[1];
    out.resize(static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
    const uint64_t row_base = static_cast<uint64_t>(expert) * static_cast<uint64_t>(n_out);
    const uint64_t rb       = q4::row_bytes(t->type, n_in);
    for (int64_t r = 0; r < n_out; ++r) {
        const uint8_t *src = t->data + (row_base + static_cast<uint64_t>(r)) * rb;
        float *dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(n_in);
        if (t->type == q4::T_F32) {
            std::memcpy(dst, src, static_cast<size_t>(n_in) * sizeof(float));
        } else if (t->type == q4::T_F16) {
            for (int64_t i = 0; i < n_in; ++i) {
                dst[i] = q4::fp16_to_fp32(static_cast<uint16_t>(src[2 * i] | (src[2 * i + 1] << 8)));
            }
        } else if (t->type == q4::T_BF16) {
            for (int64_t i = 0; i < n_in; ++i) {
                dst[i] = q4::bf16_to_fp32(static_cast<uint16_t>(src[2 * i] | (src[2 * i + 1] << 8)));
            }
        } else if (q4::quant_can_dequantize(t->type)) {
            q4::dequantize_row(t->type, src, dst, n_in);
        } else {
            throw std::runtime_error("ExpertPool: unsupported non-native tensor type for " + t->name);
        }
    }
}

int resolve_worker_threads(int requested) {
    if (requested > 0) return std::min(requested, 256);
    const int hw = std::max(1, q4::os::cpu_count_online());
    if (hw <= 1) return 1;
    return std::min(hw, 16);
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#if defined(_MSC_VER)
    _mm_pause();
#else
    __asm__ __volatile__("pause" ::: "memory");
#endif
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

uint32_t resolve_spin_us(bool numa_pin) noexcept {
    if (const char *env = std::getenv("MAYA_CPU_SPIN_US"); env && env[0]) {
        const long v = std::strtol(env, nullptr, 10);
        return (v > 0) ? static_cast<uint32_t>(std::min<long>(v, 50000L)) : 0u;
    }
    // Keep NUMA-pinned workers warm across layers (~5 ms window) to avoid futex wakeup storms; 0 for unit pools.
    return numa_pin ? 5000u : 0u;
}

}  // namespace

PhysicalCorePlan build_interleaved_physical_core_plan(
    const std::vector<int> &group_max_cpus,
    const std::vector<PhysicalCoreDescriptor> &cores,
    int requested_threads,
    int max_threads) {
    PhysicalCorePlan out{};
    const int cap = std::max(1, max_threads);
    const q4::os::group_layout layout = q4::os::make_group_layout(group_max_cpus);

    struct CoreItem {
        int      global_cpu = -1;
        int      numa_node  = 0;
        uint16_t group      = 0;
    };
    std::map<std::pair<int, uint16_t>, std::vector<CoreItem>> buckets;
    std::unordered_set<int> seen_cpus;

    for (const auto &c : cores) {
        if (c.group_mask == 0ull) continue;
        uint64_t m   = c.group_mask;
        int      bit = 0;
        while ((m & 1ull) == 0ull && bit < 64) {
            m >>= 1u;
            ++bit;
        }
        if (bit >= 64) continue;
        const int gcpu = q4::os::group_cpu(layout, c.processor_group, bit);
        if (gcpu < 0 || !seen_cpus.insert(gcpu).second) continue;
        const int nd = std::max(0, c.numa_node);
        buckets[{nd, c.processor_group}].push_back(CoreItem{gcpu, nd, c.processor_group});
    }

    if (buckets.empty()) {
        return out;
    }

    size_t max_len = 0u;
    for (auto &kv : buckets) {
        std::sort(kv.second.begin(), kv.second.end(),
                  [](const CoreItem &a, const CoreItem &b) { return a.global_cpu < b.global_cpu; });
        max_len = std::max(max_len, kv.second.size());
    }

    const size_t limit = static_cast<size_t>(
        (requested_threads > 0) ? std::min(requested_threads, cap) : cap);
    out.physical_cpus.reserve(std::min(seen_cpus.size(), limit));
    out.physical_nodes.reserve(std::min(seen_cpus.size(), limit));
    out.physical_groups.reserve(std::min(seen_cpus.size(), limit));

    for (size_t idx = 0u; idx < max_len && out.physical_cpus.size() < limit; ++idx) {
        for (const auto &kv : buckets) {
            if (idx < kv.second.size() && out.physical_cpus.size() < limit) {
                const CoreItem &it = kv.second[idx];
                out.physical_cpus.push_back(it.global_cpu);
                out.physical_nodes.push_back(it.numa_node);
                out.physical_groups.push_back(it.group);
            }
        }
    }

    std::unordered_set<int>      uniq_nodes;
    std::unordered_set<uint16_t> uniq_groups;
    for (size_t i = 0u; i < out.physical_cpus.size(); ++i) {
        uniq_nodes.insert(out.physical_nodes[i]);
        uniq_groups.insert(out.physical_groups[i]);
    }
    out.numa_nodes       = std::max(1, static_cast<int>(uniq_nodes.size()));
    out.processor_groups = std::max(1, static_cast<int>(uniq_groups.size()));
    return out;
}

PhysicalCorePlan discover_host_physical_core_plan(int max_threads) {
    const int cap = std::max(1, max_threads);
#if defined(_WIN32)
    constexpr int kAffBits = static_cast<int>(8u * sizeof(KAFFINITY));
    WORD ng = GetMaximumProcessorGroupCount();
    if (ng == 0) ng = 1;
    std::vector<int> group_max_cpus;
    group_max_cpus.reserve(ng);
    for (WORD g = 0; g < ng; ++g) {
        group_max_cpus.push_back(std::min<int>(static_cast<int>(GetMaximumProcessorCount(g)), kAffBits));
    }

    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) {
        return PhysicalCorePlan{};
    }
    std::vector<char> buf(len);
    auto *info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &len)) {
        return PhysicalCorePlan{};
    }

    DWORD_PTR allowed = 0, system_mask = 0;
    const bool restricted = GetActiveProcessorGroupCount() == 1 &&
                            GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system_mask) &&
                            allowed != 0 && allowed != system_mask;

    std::vector<PhysicalCoreDescriptor> descs;
    for (DWORD off = 0; off < len;) {
        auto *rec = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
        if (rec->Size == 0) break;
        if (rec->Relationship == RelationProcessorCore && rec->Processor.GroupCount > 0) {
            const GROUP_AFFINITY &ga = rec->Processor.GroupMask[0];
            uint64_t mask = static_cast<uint64_t>(ga.Mask);
            if (restricted) {
                mask &= static_cast<uint64_t>(allowed);
            }
            if (mask != 0ull) {
                uint64_t m = mask;
                int bit    = 0;
                while ((m & 1ull) == 0ull && bit < 64) {
                    m >>= 1u;
                    ++bit;
                }
                PROCESSOR_NUMBER pn{};
                pn.Group  = ga.Group;
                pn.Number = static_cast<BYTE>(bit);
                USHORT nd = 0;
                const int node = (GetNumaProcessorNodeEx(&pn, &nd) && nd != 0xFFFFu) ? static_cast<int>(nd) : 0;
                descs.push_back(PhysicalCoreDescriptor{ga.Group, mask, node});
            }
        }
        off += rec->Size;
    }
    return build_interleaved_physical_core_plan(group_max_cpus, descs, 0, cap);
#elif defined(__linux__)
    // Parse /sys/devices/system/cpu/cpu*/topology/{physical_package_id,core_id}
    // to pick exactly one logical CPU per physical core, interleaved across NUMA nodes.
    PhysicalCorePlan out{};
    q4::os::cpu_list allowed;
    const bool has_allowed = q4::os::thread_affinity(allowed) && !allowed.empty();
    std::vector<int> candidates;
    if (has_allowed) {
        candidates = allowed;
    } else {
        const int hw = std::min(std::max(1, q4::os::cpu_count_online()), 1024);
        candidates.reserve(static_cast<size_t>(hw));
        for (int c = 0; c < hw; ++c) candidates.push_back(c);
    }

    std::map<int, std::vector<int>> node_cpus;
    std::unordered_map<uint64_t, bool> seen_core;
    for (int cpu : candidates) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        std::ifstream f_pkg(base + "physical_package_id");
        std::ifstream f_cid(base + "core_id");
        int pkg = 0;
        int cid = cpu;
        if (f_pkg.good()) f_pkg >> pkg;
        if (f_cid.good()) f_cid >> cid;
        if (pkg < 0) pkg = 0;
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(pkg)) << 32) |
                             static_cast<uint32_t>(cid);
        if (seen_core.emplace(key, true).second) {
            int nd = q4::os::numa_node_of_cpu(cpu);
            if (nd < 0) nd = pkg;
            node_cpus[nd].push_back(cpu);
        }
    }
    if (!node_cpus.empty()) {
        out.numa_nodes       = static_cast<int>(node_cpus.size());
        out.processor_groups = 1;
        size_t max_len       = 0u;
        for (auto &kv : node_cpus) {
            std::sort(kv.second.begin(), kv.second.end());
            max_len = std::max(max_len, kv.second.size());
        }
        const size_t limit = static_cast<size_t>(cap);
        out.physical_cpus.reserve(std::min(max_len * node_cpus.size(), limit));
        out.physical_nodes.reserve(std::min(max_len * node_cpus.size(), limit));
        out.physical_groups.reserve(std::min(max_len * node_cpus.size(), limit));
        for (size_t idx = 0u; idx < max_len && out.physical_cpus.size() < limit; ++idx) {
            for (const auto &kv : node_cpus) {
                if (idx < kv.second.size() && out.physical_cpus.size() < limit) {
                    out.physical_cpus.push_back(kv.second[idx]);
                    out.physical_nodes.push_back(kv.first);
                    out.physical_groups.push_back(0u);
                }
            }
        }
    }
    return out;
#else
    (void) cap;
    return PhysicalCorePlan{};
#endif
}

// ---- #2113 ExpertWorkerPool -------------------------------------------------

ExpertWorkerPool::ExpertWorkerPool(int n_threads, bool numa_pin)
    : n_threads_(resolve_worker_threads(n_threads)),
      spin_us_(resolve_spin_us(numa_pin)) {
    PhysicalCorePlan layout;
    size_t pin_base = 1u;
    if (numa_pin) {
        layout            = discover_host_physical_core_plan(256);
        numa_nodes_       = std::max(1, layout.numa_nodes);
        processor_groups_ = std::max(1, layout.processor_groups);
        if (!layout.physical_nodes.empty()) {
            caller_numa_ = layout.physical_nodes[0];
        }
        // When n_threads == 0 (auto) on a NUMA-pinned pool, use all physical cores across
        // all sockets / Windows processor groups (capped at 256) rather than the 16-thread
        // unit-pool default. Fall back to q4::physical_core_count() if topology is unavailable.
        if (n_threads <= 0) {
            if (!layout.physical_cpus.empty()) {
                n_threads_ = std::min<int>(static_cast<int>(layout.physical_cpus.size()), 256);
            } else {
                n_threads_ = std::max(1, std::min<int>(q4::physical_core_count(), 256));
            }
        }
        pin_base = 1u;
    }
    const int n_workers = std::max(0, n_threads_ - 1);
    workers_.reserve(static_cast<size_t>(n_workers));
    worker_numa_.assign(static_cast<size_t>(n_threads_), caller_numa_);
    worker_cpus_.assign(static_cast<size_t>(n_threads_), -1);
    if (numa_pin && !layout.physical_cpus.empty()) {
        worker_cpus_[0] = layout.physical_cpus[0];
    }

    std::atomic<int> init_done{0};
    std::atomic<int> init_pinned{0};
    for (int i = 0; i < n_workers; ++i) {
        int w_numa = caller_numa_;
        int cpu_id = -1;
        if (numa_pin && !layout.physical_cpus.empty()) {
            const size_t idx = (pin_base + static_cast<size_t>(i)) % layout.physical_cpus.size();
            cpu_id = layout.physical_cpus[idx];
            w_numa = layout.physical_nodes[idx];
        }
        worker_numa_[static_cast<size_t>(i + 1)] = w_numa;
        worker_cpus_[static_cast<size_t>(i + 1)] = cpu_id;
        workers_.emplace_back([this, wid = i + 1, w_numa, cpu_id, &init_done, &init_pinned]() {
            if (cpu_id >= 0) {
                if (q4::os::set_thread_affinity(q4::os::cpu_list{cpu_id})) {
                    init_pinned.fetch_add(1, std::memory_order_relaxed);
                }
            }
            init_done.fetch_add(1, std::memory_order_release);
            worker_loop(wid, w_numa);
        });
    }
    while (init_done.load(std::memory_order_acquire) < n_workers) {
        cpu_relax();
    }
    pinned_workers_ = init_pinned.load(std::memory_order_relaxed);
}

ExpertWorkerPool::~ExpertWorkerPool() noexcept {
    {
        std::lock_guard<std::mutex> lk(queue_mtx_);
        shutdown_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_acq_rel);
        fast_epoch_.fetch_add(1, std::memory_order_seq_cst);
    }
    cv_work_.notify_all();
    for (auto &w : workers_) {
        if (w.joinable()) w.join();
    }
}

bool ExpertWorkerPool::execute_one_chunk(BatchState *batch) {
    const size_t c = batch->next.fetch_add(1, std::memory_order_acq_rel);
    if (c >= batch->n_chunks) {
        return false;
    }
    const size_t lo = c * batch->chunk;
    const size_t hi = std::min(batch->count, lo + batch->chunk);
    try {
        (*batch->fn)(lo, hi);
    } catch (...) {
        std::lock_guard<std::mutex> elk(batch->err_mtx);
        if (!batch->err) {
            batch->err = std::current_exception();
        }
    }
    tasks_completed_.fetch_add(1, std::memory_order_relaxed);
    if (batch->remaining.fetch_sub(1, std::memory_order_seq_cst) == 1u) {
        std::lock_guard<std::mutex> dlk(batch->done_mtx);
        batch->done = true;
        batch->done_cv.notify_one();
    }
    return true;
}

void ExpertWorkerPool::worker_loop(int worker_id, int worker_numa) {
    uint64_t seen_fast = 0u;
    for (;;) {
        // 1. Lock-free fast-barrier spin check (avoids 200 us futex wake storms across 40 layers!).
        uint64_t cur_fast = fast_epoch_.load(std::memory_order_acquire);
        if (cur_fast != seen_fast) {
            seen_fast = cur_fast;
            if (shutdown_.load(std::memory_order_acquire)) return;
            const auto *fn = fast_fn_;
            if (fn != nullptr) {
                try {
                    (*fn)(worker_id, worker_numa);
                } catch (...) {
                    std::lock_guard<std::mutex> elk(fast_err_mtx_);
                    if (!fast_err_) fast_err_ = std::current_exception();
                }
                tasks_completed_.fetch_add(1, std::memory_order_relaxed);
                fast_remaining_.fetch_sub(1, std::memory_order_release);
            }
            continue;
        }

        // 2. Active spin window (only when spin_us_ > 0) before sleeping on condvar.
        if (spin_us_ > 0u && !shutdown_.load(std::memory_order_acquire)) {
            const auto t_spin0 = std::chrono::steady_clock::now();
            bool woke_fast = false;
            bool woke_slow = false;
            uint32_t iters = 0u;
            while (!shutdown_.load(std::memory_order_acquire)) {
                cur_fast = fast_epoch_.load(std::memory_order_acquire);
                if (cur_fast != seen_fast) {
                    woke_fast = true;
                    break;
                }
                if (epoch_.load(std::memory_order_acquire) != 0u) {
                    // Check slow queue only if there might be queued work.
                    if (iters == 0u || (iters & 255u) == 0u) {
                        std::unique_lock<std::mutex> lk(queue_mtx_, std::try_to_lock);
                        if (lk.owns_lock() && !queue_.empty()) {
                            woke_slow = true;
                            break;
                        }
                    }
                }
                cpu_relax();
                if ((++iters & 1023u) == 0u) {
                    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - t_spin0)
                                        .count();
                    if (us >= static_cast<int64_t>(spin_us_)) break;
                }
            }
            if (woke_fast) continue;
            (void) woke_slow;
        }

        // 3. Sleep on condvar (handles both fast_epoch_ and slow multi-caller queue_ with Dekker seq_cst).
        BatchState *batch = nullptr;
        {
            std::unique_lock<std::mutex> lk(queue_mtx_);
            sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
            cv_work_.wait(lk, [this, seen_fast]() {
                return shutdown_.load(std::memory_order_acquire) ||
                       fast_epoch_.load(std::memory_order_seq_cst) != seen_fast ||
                       !queue_.empty();
            });
            sleeping_workers_.fetch_sub(1, std::memory_order_seq_cst);
            if (fast_epoch_.load(std::memory_order_acquire) != seen_fast) {
                continue;
            }
            while (!queue_.empty()) {
                BatchState *cand = queue_.front();
                if (cand->next.load(std::memory_order_acquire) >= cand->n_chunks) {
                    queue_.pop_front();
                    continue;
                }
                cand->active_workers.fetch_add(1, std::memory_order_seq_cst);
                batch = cand;
                break;
            }
            if (!batch && shutdown_.load(std::memory_order_acquire)) {
                return;
            }
        }
        if (!batch) continue;

        while (execute_one_chunk(batch)) {
        }

        // Decrement active_workers under done_mtx so parallel_for() cannot observe
        // active_workers == 0 and destroy its stack-allocated BatchState before we
        // finish notifying and releasing done_mtx.
        {
            std::lock_guard<std::mutex> dlk(batch->done_mtx);
            if (batch->active_workers.fetch_sub(1, std::memory_order_seq_cst) == 1u) {
                batch->done_cv.notify_one();
            }
        }
    }
}

void ExpertWorkerPool::run_workers(const std::function<void(int worker_id, int numa_node)> &fn) {
    batches_submitted_.fetch_add(1, std::memory_order_relaxed);
    if (workers_.empty() || shutdown_.load(std::memory_order_acquire)) {
        fn(0, caller_numa_);
        tasks_completed_.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    // Acquire lock-free fast barrier slot; if another concurrent caller holds it (#2113), fall back cleanly.
    if (!fast_busy_.exchange(true, std::memory_order_acq_rel)) {
        fast_err_ = nullptr;
        fast_fn_  = &fn;
        fast_remaining_.store(static_cast<int>(workers_.size()), std::memory_order_release);
        fast_epoch_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(queue_mtx_);
            cv_work_.notify_all();
        }

        std::exception_ptr caller_err;
        try {
            fn(0, caller_numa_);
        } catch (...) {
            caller_err = std::current_exception();
        }
        tasks_completed_.fetch_add(1, std::memory_order_relaxed);

        while (fast_remaining_.load(std::memory_order_acquire) > 0) {
            cpu_relax();
        }
        std::exception_ptr err = caller_err ? caller_err : fast_err_;
        fast_fn_  = nullptr;
        fast_err_ = nullptr;
        fast_busy_.store(false, std::memory_order_release);
        if (err) std::rethrow_exception(err);
        return;
    }

    // Concurrent multi-caller fallback via queue-based parallel_for.
    parallel_for(
        static_cast<size_t>(n_threads_),
        [&](size_t b, size_t e) {
            for (size_t w = b; w < e; ++w) {
                fn(static_cast<int>(w), worker_numa_[w]);
            }
        },
        /*min_chunk=*/1u);
}

void ExpertWorkerPool::parallel_for(size_t count, const std::function<void(size_t, size_t)> &fn, size_t min_chunk) {
    if (count == 0) return;
    min_chunk = std::max<size_t>(1, min_chunk);
    batches_submitted_.fetch_add(1, std::memory_order_relaxed);
    if (workers_.empty() || count <= min_chunk || shutdown_.load(std::memory_order_acquire)) {
        fn(0, count);
        tasks_completed_.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    const size_t target   = (count + static_cast<size_t>(n_threads_) * 4u - 1u) / (static_cast<size_t>(n_threads_) * 4u);
    const size_t chunk    = std::max(min_chunk, target);
    const size_t n_chunks = (count + chunk - 1u) / chunk;
    if (n_chunks <= 1u) {
        fn(0, count);
        tasks_completed_.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    BatchState batch{};
    batch.fn       = &fn;
    batch.count    = count;
    batch.chunk    = chunk;
    batch.n_chunks = n_chunks;
    batch.next.store(0, std::memory_order_relaxed);
    batch.remaining.store(n_chunks, std::memory_order_seq_cst);
    batch.active_workers.store(0, std::memory_order_seq_cst);

    {
        std::lock_guard<std::mutex> lk(queue_mtx_);
        if (!shutdown_.load(std::memory_order_acquire)) {
            queue_.push_back(&batch);
            epoch_.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    cv_work_.notify_all();

    // Calling thread participates in work stealing so single-batch latency stays minimal.
    while (execute_one_chunk(&batch)) {
    }

    // Remove batch from queue so no new worker can acquire a pointer to this stack frame.
    {
        std::lock_guard<std::mutex> lk(queue_mtx_);
        auto it = std::find(queue_.begin(), queue_.end(), &batch);
        if (it != queue_.end()) {
            queue_.erase(it);
        }
    }

    // Wait until every worker that acquired this batch has finished and released its reference.
    {
        std::unique_lock<std::mutex> dlk(batch.done_mtx);
        batch.done_cv.wait(dlk, [&batch]() {
            return batch.remaining.load(std::memory_order_seq_cst) == 0u &&
                   batch.active_workers.load(std::memory_order_seq_cst) == 0u;
        });
    }

    if (batch.err) {
        std::rethrow_exception(batch.err);
    }
}

// ---- #2119 External VRAM Reserve Accounting ---------------------------------

bool parse_reserve_covers_external_env(const char *val) {
    const char *raw = val ? val : std::getenv("MAYA_NC_RESERVE_COVERS_EXTERNAL");
    if (!raw || !raw[0]) return false;
    if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0 || std::strcmp(raw, "TRUE") == 0 ||
        std::strcmp(raw, "yes") == 0 || std::strcmp(raw, "YES") == 0 || std::strcmp(raw, "on") == 0 ||
        std::strcmp(raw, "ON") == 0) {
        return true;
    }
    return std::atoi(raw) > 0;
}

VramBudgetBreakdown compute_vram_budget(const q4_dev_info &di, const q4::os::memory_info &mi,
                                        const ExternalVramReserve &ext, uint64_t vram_cap) {
    VramBudgetBreakdown out{};
    out.device_total_bytes     = di.mem_total;
    out.device_free_bytes      = di.mem_free;
    out.user_reserve_bytes     = ext.user_reserve_bytes;
    out.vision_mmproj_bytes    = ext.vision_mmproj_bytes;
    out.external_drafter_bytes = ext.external_drafter_bytes;

    const bool covers = ext.reserve_covers_external ||
                        (ext.use_env_covers_flag && parse_reserve_covers_external_env());
    out.reserve_covers_external = covers;

    const uint64_t default_driver_margin =
        di.integrated
            ? 0ull
            : ((di.backend == "sycl" && di.mem_total > 0u && di.mem_total < (14ull << 30) && di.mem_free > 0u)
                   ? (512ull << 20)
                   : ((di.mem_total > 0u && di.mem_total <= (10ull << 30))
                          ? maya::policy::adaptive_discrete_driver_margin(di.mem_free, ext.user_reserve_bytes)
#if defined(__linux__)
                          : ((di.backend == "cuda" && di.mem_total >= (24ull << 30))
                                 ? (256ull << 20)
                                 : (1ull << 30))));
#else
                          : (1ull << 30)));
#endif
    const uint64_t driver_margin =
        ext.explicit_driver_margin ? ext.driver_margin_bytes : default_driver_margin;
    out.driver_margin_bytes = driver_margin;

    // External consumers (mmproj vision lender peak + DFly2.1/DSpark external drafters).
    // P1-5: Checked saturating arithmetic for all reserve sums.
    const uint64_t external_total = add_sat(ext.vision_mmproj_bytes, ext.external_drafter_bytes);
    // #2119 rule:
    // - By default (covers == false), external consumers are subtracted ON TOP of user_reserve_bytes.
    // - When MAYA_NC_RESERVE_COVERS_EXTERNAL=1 (covers == true), user_reserve_bytes already accounts
    //   for external consumers, so take max(user_reserve_bytes, external_total) without double-subtracting.
    const uint64_t post_driver_reserve =
        covers ? std::max(ext.user_reserve_bytes, external_total) : add_sat(ext.user_reserve_bytes, external_total);
    out.effective_reserve_bytes = add_sat(driver_margin, post_driver_reserve);

    // Do NOT pass driver_margin through q4_dev_usable()'s external-coverage subtraction:
    // ext.user_reserve_bytes has already accounted for external-process VRAM once, and
    // driver_margin must never be eliminated by total - free (which includes own weights).
    uint64_t usable_after_driver = 0;
    if (di.integrated) {
        const uint64_t keep = std::max<uint64_t>(8ull << 30, (mi.ram_total / 100u) * 8u);
        if (di.mem_total > mi.ram_total) {
            usable_after_driver = sub_sat(di.mem_free, std::max(driver_margin, keep));
        } else {
            usable_after_driver =
                std::min<uint64_t>(sub_sat(di.mem_free, driver_margin), sub_sat(q4::os::usable_ram(mi), keep));
        }
    } else {
        usable_after_driver = sub_sat(di.mem_free, driver_margin);
    }
    if (vram_cap > 0u) {
        usable_after_driver = std::min(usable_after_driver, vram_cap);
    }
    out.usable_vram_bytes =
        sub_sat(sub_sat(usable_after_driver, post_driver_reserve), ext.runtime_headroom_bytes);
    return out;
}

// ---- ExpertPoolPolicy -------------------------------------------------------

uint32_t ExpertPoolPolicy::add_group(const GroupSpec &spec) {
    if (spec.n_expert == 0 || spec.expert_bytes == 0 || spec.owner_mod == 0 ||
        spec.owner_rank >= spec.owner_mod) {
        throw std::runtime_error("ExpertPoolPolicy: invalid group spec");
    }
    GroupState gs;
    gs.spec = spec;
    gs.entries.resize(spec.n_expert);
    uint32_t owned = 0u;
    for (uint32_t e = 0u; e < spec.n_expert; ++e) {
        if (spec.owns_expert(e)) {
            gs.entries[e].tier      = ExpertTier::Disk;
            gs.entries[e].init_tier = ExpertTier::Disk;
            ++owned;
        } else {
            gs.entries[e].tier      = ExpertTier::Unowned;
            gs.entries[e].init_tier = ExpertTier::Unowned;
        }
    }
    gs.owned_count = owned;
    gs.disk_count  = owned;
    const uint32_t id = static_cast<uint32_t>(groups_.size());
    groups_.push_back(std::move(gs));
    recompute_tier_stats();
    return id;
}

void ExpertPoolPolicy::clear() {
    groups_.clear();
    profile_map_          = ProfileLayerMap{};
    stats_                = ExpertPoolStats{};
    step_clock_           = 0;
    residency_generation_ = 0;
}

void ExpertPoolPolicy::set_hysteresis(uint64_t cooldown_steps, uint64_t cool_interval) {
    cooldown_steps_ = cooldown_steps;
    cool_interval_  = cool_interval;
}

void ExpertPoolPolicy::recompute_tier_stats() {
    stats_.total_experts   = 0;
    stats_.unowned_experts = 0;
    stats_.vram_experts    = 0;
    stats_.ram_experts     = 0;
    stats_.disk_experts    = 0;
    stats_.vram_bytes      = 0;
    stats_.ram_bytes       = 0;
    stats_.disk_bytes      = 0;
    for (auto &gs : groups_) {
        gs.owned_count = 0;
        gs.vram_count  = 0;
        gs.ram_count   = 0;
        gs.disk_count  = 0;
        for (const auto &en : gs.entries) {
            if (en.tier == ExpertTier::Unowned) {
                ++stats_.unowned_experts;
                continue;
            }
            ++gs.owned_count;
            ++stats_.total_experts;
            if (en.tier == ExpertTier::Vram) {
                ++gs.vram_count;
                ++stats_.vram_experts;
                stats_.vram_bytes += gs.spec.expert_bytes;
            } else if (en.tier == ExpertTier::Ram) {
                ++gs.ram_count;
                ++stats_.ram_experts;
                stats_.ram_bytes += gs.spec.expert_bytes;
            } else {
                ++gs.disk_count;
                ++stats_.disk_experts;
                stats_.disk_bytes += gs.spec.expert_bytes;
            }
        }
    }
    stats_.residency_generation = residency_generation_;
}

void ExpertPoolPolicy::plan(uint64_t vram_budget_bytes, uint64_t ram_budget_bytes,
                            const std::vector<uint64_t> &hot_scores) {
    struct Item {
        uint32_t g;
        uint32_t e;
        uint64_t score;
        uint64_t bytes;
    };
    std::vector<Item> items;
    size_t total_owned = 0;
    for (const auto &gs : groups_) total_owned += gs.owned_count;
    items.reserve(total_owned);

    size_t flat = 0;
    for (uint32_t g = 0; g < groups_.size(); ++g) {
        auto &gs = groups_[g];
        gs.group_step = 0;
        gs.heat_scale = 1.0;
        for (uint32_t e = 0; e < gs.spec.n_expert; ++e) {
            gs.entries[e] = Entry{};
            const uint64_t sc = (flat < hot_scores.size()) ? hot_scores[flat] : 0u;
            ++flat;
            if (!gs.spec.owns_expert(e)) {
                gs.entries[e].tier      = ExpertTier::Unowned;
                gs.entries[e].init_tier = ExpertTier::Unowned;
                gs.entries[e].slot      = -1;
                gs.entries[e].init_slot = -1;
                continue;
            }
            items.push_back(Item{g, e, sc, gs.spec.expert_bytes});
        }
    }

    // Sort by descending profile score, then expert-major round-robin across layers
    // so every layer gets fair VRAM coverage when cold (no profile).
    std::stable_sort(items.begin(), items.end(), [](const Item &a, const Item &b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.e != b.e) return a.e < b.e;
        return a.g < b.g;
    });

    std::vector<int32_t> next_vram_slot(groups_.size(), 0);
    std::vector<int32_t> next_ram_slot(groups_.size(), 0);
    uint64_t vram_used = 0;
    uint64_t ram_used  = 0;

    for (const Item &it : items) {
        Entry &en = groups_[it.g].entries[it.e];
        if (vram_used + it.bytes <= vram_budget_bytes) {
            en.tier      = ExpertTier::Vram;
            en.slot      = next_vram_slot[it.g]++;
            vram_used   += it.bytes;
        } else if (ram_used + it.bytes <= ram_budget_bytes) {
            en.tier      = ExpertTier::Ram;
            en.slot      = next_ram_slot[it.g]++;
            ram_used    += it.bytes;
        } else {
            en.tier      = ExpertTier::Disk;
            en.slot      = -1;
        }
        en.init_tier           = en.tier;
        en.init_slot           = en.slot;
        en.cooldown_until_step = 0;
    }

    stats_.lookups         = 0;
    stats_.vram_hits       = 0;
    stats_.ram_hits        = 0;
    stats_.disk_hits       = 0;
    stats_.promotions      = 0;
    stats_.evictions       = 0;
    stats_.demotions       = 0;
    stats_.cools           = 0;
    stats_.hysteresis_skips = 0;
    step_clock_            = 0;
    ++residency_generation_;
    recompute_tier_stats();
}

void ExpertPoolPolicy::record_picks(uint32_t group, const int32_t *sel, size_t count) {
    if (group >= groups_.size() || !sel || count == 0) return;
    auto &gs = groups_[group];
    ++step_clock_;
    ++gs.group_step;
    // O(1) lazy-decay heat tracking: true heat(e) = raw_heat(e) / heat_scale.
    // Multiplying heat_scale by 1/0.90 decays every expert in this group by 0.90 in O(1),
    // with amortized O(1) renormalization whenever heat_scale crosses 1e30.
    constexpr double kInvDecay = 1.0 / 0.90;
    constexpr double kRenorm   = 1e30;
    gs.heat_scale *= kInvDecay;
    if (gs.heat_scale >= kRenorm) {
        const double inv = 1.0 / gs.heat_scale;
        for (auto &en : gs.entries) {
            en.raw_heat *= inv;
        }
        gs.heat_scale = 1.0;
    }
    for (size_t i = 0; i < count; ++i) {
        const int32_t ei = sel[i];
        if (ei < 0 || static_cast<uint32_t>(ei) >= gs.spec.n_expert) continue;
        Entry &en = gs.entries[static_cast<uint32_t>(ei)];
        if (en.tier == ExpertTier::Unowned) continue;
        ++en.recent_picks;
        ++en.total_picks;
        en.last_step       = step_clock_;
        en.last_group_step = gs.group_step;
        en.raw_heat       += gs.heat_scale;
        ++stats_.lookups;
        if (en.tier == ExpertTier::Vram) {
            ++stats_.vram_hits;
        } else if (en.tier == ExpertTier::Ram) {
            ++stats_.ram_hits;
        } else {
            ++stats_.disk_hits;
        }
    }
    if (cool_interval_ > 0 && (step_clock_ % cool_interval_) == 0) {
        cool();
    }
}

void ExpertPoolPolicy::cool() {
    for (auto &gs : groups_) {
        for (auto &en : gs.entries) {
            en.recent_picks >>= 1u;
            en.raw_heat      *= 0.5;
        }
    }
    ++stats_.cools;
}

double ExpertPoolPolicy::expert_heat(uint32_t g, uint32_t e) const {
    if (g >= groups_.size()) return 0.0;
    const auto &gs = groups_[g];
    if (e >= gs.spec.n_expert || gs.heat_scale <= 0.0) return 0.0;
    return gs.entries[e].raw_heat / gs.heat_scale;
}

uint64_t ExpertPoolPolicy::group_step_clock(uint32_t g) const {
    if (g >= groups_.size()) return 0u;
    return groups_[g].group_step;
}

double ExpertPoolPolicy::group_heat_scale(uint32_t g) const {
    if (g >= groups_.size()) return 1.0;
    return groups_[g].heat_scale;
}

std::vector<ExpertSwap> ExpertPoolPolicy::propose_swaps_lazy_decay(uint32_t group, const int32_t *sel, size_t count,
                                                                   uint32_t max_swaps, double min_heat_margin,
                                                                   uint64_t *hysteresis_skips_out,
                                                                   const uint8_t *busy_mask) const {
    std::vector<ExpertSwap> swaps;
    if (hysteresis_skips_out) *hysteresis_skips_out = 0;
    if (group >= groups_.size() || !sel || count == 0 || max_swaps == 0) return swaps;
    const auto &gs = groups_[group];
    if (gs.vram_count == 0 || gs.ram_count == 0 || gs.heat_scale <= 0.0) return swaps;

    // Decode/verify (count <= 64): strict <= 2 swaps/layer/step cap + current-step active guard +
    // oldest-16 LRU window preferring unused-since-last-step (#1868 anti-thrash).
    // Large prefill chunks (count > 64, e.g. T=128..512): allow up to 8 top-heat promotions per chunk
    // and do NOT exclude VRAM experts merely for appearing once in 512 tokens (cold heat ~1 vs hot ~150).
    const bool     is_prefill_chunk = (count > 64u);
    const uint32_t eff_max          = std::min<uint32_t>(max_swaps, is_prefill_chunk ? 8u : 2u);
    const double   inv_sc           = 1.0 / gs.heat_scale;
    uint64_t       hyst_skips       = 0;

    // Track current-step picks on decode/verify so active VRAM experts are never evicted on the step used.
    std::vector<uint8_t> cur_step_used(is_prefill_chunk ? 0u : gs.spec.n_expert, 0u);
    std::vector<uint32_t> cands;
    cands.reserve(std::min<size_t>(count, gs.spec.n_expert));
    std::vector<uint8_t> seen_cand(gs.spec.n_expert, 0u);
    for (size_t i = 0; i < count; ++i) {
        const int32_t ei = sel[i];
        if (ei < 0 || static_cast<uint32_t>(ei) >= gs.spec.n_expert) continue;
        const uint32_t e = static_cast<uint32_t>(ei);
        if (!is_prefill_chunk) cur_step_used[e] = 1u;
        if (gs.entries[e].tier != ExpertTier::Ram) continue;
        if (busy_mask != nullptr && busy_mask[e] != 0u) continue;
        if (step_clock_ < gs.entries[e].cooldown_until_step) {
            ++hyst_skips;
            continue;
        }
        if (!seen_cand[e]) {
            seen_cand[e] = 1u;
            cands.push_back(e);
        }
    }
    if (cands.empty()) {
        if (hysteresis_skips_out) *hysteresis_skips_out = hyst_skips;
        return swaps;
    }

    std::sort(cands.begin(), cands.end(), [&](uint32_t a, uint32_t b) {
        const double ha = gs.entries[a].raw_heat;
        const double hb = gs.entries[b].raw_heat;
        if (ha != hb) return ha > hb;
        return a < b;
    });

    // Collect eligible VRAM residents, prefer those unused since the last step (#1868 9560b02bf
    // anti-thrash discipline), and narrow to the oldest 16 resident slots by LRU tick on decode.
    struct VramCand {
        uint32_t e = 0;
        bool     unused_since_last = false;
        uint64_t lru_step = 0;
        double   heat = 0.0;
    };
    std::vector<VramCand> vram_cands;
    vram_cands.reserve(gs.vram_count);
    bool saw_cooled_vram = false;
    for (uint32_t e = 0; e < gs.spec.n_expert; ++e) {
        const Entry &en = gs.entries[e];
        if (en.tier != ExpertTier::Vram) continue;
        if (!is_prefill_chunk && cur_step_used[e] != 0u) continue;
        if (busy_mask != nullptr && busy_mask[e] != 0u) continue;
        if (step_clock_ < en.cooldown_until_step) {
            saw_cooled_vram = true;
            continue;
        }
        const bool unused_prev = is_prefill_chunk
                                     ? false
                                     : ((gs.group_step <= 1u) ? (en.last_group_step == 0u)
                                                              : (en.last_group_step + 1u < gs.group_step));
        vram_cands.push_back(VramCand{e, unused_prev, en.last_group_step, en.raw_heat * inv_sc});
    }
    if (vram_cands.empty()) {
        if (saw_cooled_vram) ++hyst_skips;
        if (hysteresis_skips_out) *hysteresis_skips_out = hyst_skips;
        return swaps;
    }

    if (!is_prefill_chunk) {
        // Order by oldest LRU tick (preferring unused-since-last-step first) and restrict to oldest 16 slots.
        constexpr size_t kOldestVictimWindow = 16u;
        const auto lru_order = [](const VramCand &a, const VramCand &b) {
            if (a.unused_since_last != b.unused_since_last) return a.unused_since_last > b.unused_since_last;
            if (a.lru_step != b.lru_step) return a.lru_step < b.lru_step;
            return a.e < b.e;
        };
        if (vram_cands.size() > kOldestVictimWindow) {
            std::partial_sort(vram_cands.begin(), vram_cands.begin() + static_cast<ptrdiff_t>(kOldestVictimWindow),
                              vram_cands.end(), lru_order);
            vram_cands.resize(kOldestVictimWindow);
        } else {
            std::sort(vram_cands.begin(), vram_cands.end(), lru_order);
        }
    }

    // Rank victims coldest-first (unused-since-last first on decode, then lowest heat,
    // then oldest LRU tick, then deterministic id).
    std::sort(vram_cands.begin(), vram_cands.end(), [](const VramCand &a, const VramCand &b) {
        if (a.unused_since_last != b.unused_since_last) return a.unused_since_last > b.unused_since_last;
        if (a.heat != b.heat) return a.heat < b.heat;
        if (a.lru_step != b.lru_step) return a.lru_step < b.lru_step;
        return a.e < b.e;
    });

    size_t v_idx = 0u;
    for (uint32_t hot_e : cands) {
        if (swaps.size() >= eff_max || v_idx >= vram_cands.size()) break;
        const double hot_heat  = gs.entries[hot_e].raw_heat * inv_sc;
        const double cold_heat = vram_cands[v_idx].heat;
        if (hot_heat >= cold_heat + min_heat_margin) {
            swaps.push_back(ExpertSwap{group, hot_e, vram_cands[v_idx].e});
            ++v_idx;
        }
    }
    if (hysteresis_skips_out) *hysteresis_skips_out = hyst_skips;
    return swaps;
}

std::vector<ExpertSwap> ExpertPoolPolicy::propose_swaps(uint32_t group, const int32_t *sel, size_t count,
                                                        uint32_t max_swaps, uint64_t min_lead,
                                                        uint64_t *hysteresis_skips_out) const {
    std::vector<ExpertSwap> swaps;
    if (hysteresis_skips_out) *hysteresis_skips_out = 0;
    if (group >= groups_.size() || !sel || count == 0 || max_swaps == 0) return swaps;
    const auto &gs = groups_[group];
    if (gs.vram_count == 0 || gs.ram_count == 0) return swaps;

    uint64_t hyst_skips = 0;

    // Gather unique RAM-resident candidates from the selection.
    std::vector<uint32_t> cands;
    cands.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const int32_t ei = sel[i];
        if (ei < 0 || static_cast<uint32_t>(ei) >= gs.spec.n_expert) continue;
        const uint32_t e = static_cast<uint32_t>(ei);
        if (gs.entries[e].tier != ExpertTier::Ram) continue;
        if (step_clock_ < gs.entries[e].cooldown_until_step) {
            ++hyst_skips;
            continue;
        }
        if (std::find(cands.begin(), cands.end(), e) == cands.end()) cands.push_back(e);
    }
    if (cands.empty()) {
        if (hysteresis_skips_out) *hysteresis_skips_out = hyst_skips;
        return swaps;
    }

    std::sort(cands.begin(), cands.end(), [&](uint32_t a, uint32_t b) {
        if (gs.entries[a].recent_picks != gs.entries[b].recent_picks) {
            return gs.entries[a].recent_picks > gs.entries[b].recent_picks;
        }
        return a < b;
    });

    // Track victims already chosen in this batch.
    std::vector<uint8_t> victim_taken(gs.spec.n_expert, 0);
    for (uint32_t hot_e : cands) {
        if (swaps.size() >= max_swaps) break;
        const uint64_t hot_score = gs.entries[hot_e].recent_picks;
        int32_t best_v = -1;
        uint64_t best_score = std::numeric_limits<uint64_t>::max();
        uint64_t best_step  = std::numeric_limits<uint64_t>::max();
        bool saw_cooled_vram = false;
        for (uint32_t e = 0; e < gs.spec.n_expert; ++e) {
            if (victim_taken[e] || gs.entries[e].tier != ExpertTier::Vram) continue;
            if (step_clock_ < gs.entries[e].cooldown_until_step) {
                saw_cooled_vram = true;
                continue;
            }
            const uint64_t sc = gs.entries[e].recent_picks;
            const uint64_t st = gs.entries[e].last_step;
            if (sc < best_score || (sc == best_score && st < best_step)) {
                best_score = sc;
                best_step  = st;
                best_v     = static_cast<int32_t>(e);
            }
        }
        if (best_v < 0) {
            if (saw_cooled_vram) ++hyst_skips;
            break;
        }
        if (hot_score >= best_score + min_lead) {
            victim_taken[static_cast<uint32_t>(best_v)] = 1;
            swaps.push_back(ExpertSwap{group, hot_e, static_cast<uint32_t>(best_v)});
        }
    }
    if (hysteresis_skips_out) *hysteresis_skips_out = hyst_skips;
    return swaps;
}

bool ExpertPoolPolicy::apply_swap(const ExpertSwap &sw) {
    if (sw.group >= groups_.size()) return false;
    auto &gs = groups_[sw.group];
    if (sw.hot_expert >= gs.spec.n_expert || sw.cold_expert >= gs.spec.n_expert) return false;
    Entry &hot  = gs.entries[sw.hot_expert];
    Entry &cold = gs.entries[sw.cold_expert];
    if (hot.tier != ExpertTier::Ram || cold.tier != ExpertTier::Vram) return false;
    std::swap(hot.tier, cold.tier);
    std::swap(hot.slot, cold.slot);
    hot.cooldown_until_step  = step_clock_ + cooldown_steps_;
    cold.cooldown_until_step = step_clock_ + cooldown_steps_;
    ++stats_.promotions;
    ++stats_.evictions;
    ++residency_generation_;
    stats_.residency_generation = residency_generation_;
    return true;
}

std::vector<std::pair<uint32_t, uint32_t>> ExpertPoolPolicy::propose_demotions(uint64_t target_bytes) const {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    if (target_bytes == 0 || groups_.empty()) return out;

    struct Cand {
        uint32_t g;
        uint32_t e;
        uint64_t recent;
        uint64_t last_step;
        uint64_t bytes;
    };
    std::vector<Cand> cands;
    for (uint32_t g = 0; g < groups_.size(); ++g) {
        const auto &gs = groups_[g];
        for (uint32_t e = 0; e < gs.spec.n_expert; ++e) {
            if (gs.entries[e].tier == ExpertTier::Vram) {
                cands.push_back(Cand{g, e, gs.entries[e].recent_picks, gs.entries[e].last_step, gs.spec.expert_bytes});
            }
        }
    }
    // Coldest first: lowest recent picks, then oldest last_step, then deterministic (g, e).
    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
        if (a.recent != b.recent) return a.recent < b.recent;
        if (a.last_step != b.last_step) return a.last_step < b.last_step;
        if (a.g != b.g) return a.g < b.g;
        return a.e < b.e;
    });

    uint64_t acc = 0;
    for (const auto &c : cands) {
        out.emplace_back(c.g, c.e);
        acc += c.bytes;
        if (acc >= target_bytes) break;
    }
    return out;
}

bool ExpertPoolPolicy::apply_demotion(uint32_t group, uint32_t expert, int32_t new_ram_slot) {
    if (group >= groups_.size()) return false;
    auto &gs = groups_[group];
    if (expert >= gs.spec.n_expert) return false;
    Entry &en = gs.entries[expert];
    if (en.tier != ExpertTier::Vram) return false;
    en.tier                = ExpertTier::Ram;
    en.slot                = new_ram_slot;
    en.cooldown_until_step = step_clock_ + cooldown_steps_;
    ++stats_.demotions;
    ++stats_.evictions;
    ++residency_generation_;
    recompute_tier_stats();
    return true;
}

void ExpertPoolPolicy::demote_unallocated_ram_to_disk(uint32_t group, uint32_t allocated_ram_slots) {
    (void) demote_unplaced_ram_to_disk(group, allocated_ram_slots);
}

bool ExpertPoolPolicy::apply_demotion_to_disk(uint32_t group, uint32_t expert) {
    if (group >= groups_.size()) return false;
    auto &gs = groups_[group];
    if (expert >= gs.spec.n_expert) return false;
    Entry &en = gs.entries[expert];
    if (en.tier != ExpertTier::Vram) return false;
    en.tier                = ExpertTier::Disk;
    en.slot                = -1;
    en.cooldown_until_step = step_clock_ + cooldown_steps_;
    ++stats_.demotions;
    ++stats_.evictions;
    ++residency_generation_;
    recompute_tier_stats();
    return true;
}

bool ExpertPoolPolicy::apply_promotion_to_vram(uint32_t group, uint32_t expert, int32_t new_vram_slot,
                                               uint64_t restore_cooldown_until) {
    if (group >= groups_.size()) return false;
    auto &gs = groups_[group];
    if (expert >= gs.spec.n_expert) return false;
    Entry &en = gs.entries[expert];
    if (en.tier == ExpertTier::Vram || en.tier == ExpertTier::Unowned) return false;
    en.tier                = ExpertTier::Vram;
    en.slot                = new_vram_slot;
    en.cooldown_until_step = restore_cooldown_until;
    ++stats_.promotions;
    ++residency_generation_;
    recompute_tier_stats();
    return true;
}

uint32_t ExpertPoolPolicy::demote_unplaced_ram_to_disk(uint32_t group, uint32_t max_valid_ram_slots) {
    if (group >= groups_.size()) return 0u;
    auto &gs = groups_[group];
    uint32_t changed = 0u;
    for (auto &en : gs.entries) {
        if (en.tier == ExpertTier::Ram &&
            (en.slot < 0 || static_cast<uint32_t>(en.slot) >= max_valid_ram_slots)) {
            en.tier      = ExpertTier::Disk;
            en.slot      = -1;
            en.init_tier = ExpertTier::Disk;
            en.init_slot = -1;
            ++changed;
        }
    }
    if (changed > 0u) {
        ++residency_generation_;
        recompute_tier_stats();
    }
    return changed;
}

uint32_t ExpertPoolPolicy::demote_unpinned_ram_to_disk(uint32_t group, uint32_t pinned_ram_slots) {
    return demote_unplaced_ram_to_disk(group, pinned_ram_slots);
}

void ExpertPoolPolicy::reset_cold() {
    bool changed = (stats_.promotions > 0 || stats_.demotions > 0);
    for (auto &gs : groups_) {
        gs.group_step = 0;
        gs.heat_scale = 1.0;
        for (auto &en : gs.entries) {
            if (en.tier != en.init_tier || en.slot != en.init_slot) changed = true;
            en.tier                = en.init_tier;
            en.slot                = en.init_slot;
            en.recent_picks        = 0;
            en.total_picks         = 0;
            en.last_step           = 0;
            en.last_group_step     = 0;
            en.raw_heat            = 0.0;
            en.cooldown_until_step = 0;
        }
    }
    stats_.lookups          = 0;
    stats_.vram_hits        = 0;
    stats_.ram_hits         = 0;
    stats_.disk_hits        = 0;
    stats_.promotions       = 0;
    stats_.evictions        = 0;
    stats_.demotions        = 0;
    stats_.cools            = 0;
    stats_.hysteresis_skips = 0;
    step_clock_             = 0;
    if (changed) ++residency_generation_;
    recompute_tier_stats();
}

std::vector<uint64_t> ExpertPoolPolicy::load_profile(const std::string &path) const {
    size_t total = 0;
    std::vector<size_t> offsets(groups_.size(), 0);
    for (size_t g = 0; g < groups_.size(); ++g) {
        offsets[g] = total;
        total += groups_[g].spec.n_expert;
    }
    std::vector<uint64_t> scores(total, 0u);
    if (path.empty()) return scores;

    // Support binary NCEPROF1 expert profiles (24-byte CRC32C and legacy 20-byte w/ optional MTP row),
    // text q4-expert-profile files, and (for DS4 GGUF only) exact-dimension raw uint32 starter profiles.
    bool looks_like_text_header = false;
    {
        std::ifstream probe(maya::policy::utf8_path(path), std::ios::binary);
        if (!probe) {
            throw std::runtime_error("ExpertPool: failed to open profile " + path);
        }
        char prefix[64] = {};
        probe.read(prefix, sizeof(prefix));
        const std::streamsize n_read = probe.gcount();
        if (n_read >= 8 && std::memcmp(prefix, "NCEPROF1", 8) == 0) {
            NcExpertProfile prof{};
            if (!load_nceprof1_file(path, prof)) {
                throw std::runtime_error("ExpertPool: invalid NCEPROF1 profile in " + path);
            }
            // Validate expert width instead of silently truncating.
            for (const auto &gs : groups_) {
                if (prof.n_expert != gs.spec.n_expert) {
                    throw std::runtime_error(
                        "ExpertPool: NCEPROF1 expert count mismatch in " + path +
                        " (profile has " + std::to_string(prof.n_expert) +
                        ", model group expects " + std::to_string(gs.spec.n_expert) + ")");
                }
            }

            const bool use_logical_map =
                (profile_map_.logical_layers > 0u && prof.n_layer == profile_map_.logical_layers &&
                 !profile_map_.phys_to_logical.empty());

            if (use_logical_map) {
                // Full-model logical-to-physical map built before any stage split:
                // zero-hit MoE layers never shift subsequent groups, and MTP maps independently.
                for (size_t g = 0; g < groups_.size(); ++g) {
                    const uint32_t phys = groups_[g].spec.layer_id;
                    if (phys == profile_map_.mtp_phys_layer) {
                        if (prof.has_mtp && prof.mtp_counts.size() == groups_[g].spec.n_expert) {
                            for (uint32_t e = 0; e < prof.n_expert; ++e) {
                                scores[offsets[g] + e] = prof.mtp_counts[e];
                            }
                        }
                        continue;
                    }
                    const auto it = profile_map_.phys_to_logical.find(phys);
                    if (it == profile_map_.phys_to_logical.end() || it->second >= prof.n_layer) {
                        throw std::runtime_error(
                            "ExpertPool: NCEPROF1 logical map missing layer_id " + std::to_string(phys) +
                            " in " + path);
                    }
                    const uint32_t src_row = it->second;
                    for (uint32_t e = 0; e < prof.n_expert; ++e) {
                        scores[offsets[g] + e] = prof.counts[static_cast<size_t>(src_row) * prof.n_expert + e];
                    }
                }
                return scores;
            }

            // Explicit physical layout indexing: when full-model layout metadata is known, require
            // prof.n_layer to match full physical_layers across every pipeline stage (or
            // physical_layers + 1 when !has_mtp embeds the trailing MTP row).
            if (profile_map_.physical_layers > 0u) {
                const bool physical_match =
                    (prof.n_layer == profile_map_.physical_layers) ||
                    (!prof.has_mtp && profile_map_.mtp_phys_layer == profile_map_.physical_layers &&
                     prof.n_layer == profile_map_.physical_layers + 1u);
                if (!physical_match) {
                    throw std::runtime_error(
                        "ExpertPool: NCEPROF1 layer count mismatch in " + path +
                        " (profile has " + std::to_string(prof.n_layer) +
                        " layers, full model expects " + std::to_string(profile_map_.logical_layers) +
                        " logical or " + std::to_string(profile_map_.physical_layers) + " physical layers)");
                }
            }
            for (size_t g = 0; g < groups_.size(); ++g) {
                const uint32_t layer = groups_[g].spec.layer_id;
                if (profile_map_.mtp_phys_layer != UINT32_MAX && layer == profile_map_.mtp_phys_layer) {
                    if (prof.has_mtp && prof.mtp_counts.size() == prof.n_expert) {
                        for (uint32_t e = 0; e < prof.n_expert; ++e) {
                            scores[offsets[g] + e] = prof.mtp_counts[e];
                        }
                    } else if (layer < prof.n_layer) {
                        for (uint32_t e = 0; e < prof.n_expert; ++e) {
                            scores[offsets[g] + e] = prof.counts[static_cast<size_t>(layer) * prof.n_expert + e];
                        }
                    }
                    continue;
                }
                if (layer >= prof.n_layer) {
                    throw std::runtime_error(
                        "ExpertPool: NCEPROF1 layer count mismatch in " + path +
                        " (profile has " + std::to_string(prof.n_layer) +
                        " layers, model group requires layer_id " + std::to_string(layer) + ")");
                }
                for (uint32_t e = 0; e < prof.n_expert; ++e) {
                    scores[offsets[g] + e] = prof.counts[static_cast<size_t>(layer) * prof.n_expert + e];
                }
            }
            return scores;
        }
        std::streamsize p = 0;
        while (p < n_read && (prefix[p] == ' ' || prefix[p] == '\t' || prefix[p] == '\r' || prefix[p] == '\n')) {
            ++p;
        }
        constexpr const char kTextMagic[] = "q4-expert-profile";
        constexpr std::streamsize kTextMagicLen = 17;
        if (n_read - p >= kTextMagicLen && std::memcmp(prefix + p, kTextMagic, static_cast<size_t>(kTextMagicLen)) == 0) {
            looks_like_text_header = true;
        }
    }

    if (profile_map_.allow_raw_u32 && !looks_like_text_header) {
        const uint32_t exp_layers = profile_map_.raw_u32_layers;
        const uint32_t exp_extra  = profile_map_.raw_u32_extra_layers;
        const uint32_t exp_nexp   = profile_map_.raw_u32_n_expert;
        if (exp_layers == 0u || exp_nexp == 0u || exp_extra > (UINT32_MAX - exp_layers)) {
            throw std::runtime_error("ExpertPool: invalid raw DS4 profile configuration for " + path);
        }
        for (const auto &gs : groups_) {
            if (gs.spec.n_expert != exp_nexp) {
                throw std::runtime_error(
                    "ExpertPool: raw DS4 profile expert count mismatch in " + path +
                    " (profile expects " + std::to_string(exp_nexp) +
                    ", model group has " + std::to_string(gs.spec.n_expert) + ")");
            }
            if (gs.spec.layer_id >= exp_layers) {
                throw std::runtime_error(
                    "ExpertPool: raw DS4 profile layer out of range in " + path +
                    " (profile has " + std::to_string(exp_layers) +
                    " layers, model group requires layer_id " + std::to_string(gs.spec.layer_id) + ")");
            }
        }
        const uint32_t max_extra =
            (exp_extra > 0u) ? exp_extra : ((exp_layers == 40u && exp_nexp == 384u) ? 4u : 0u);
        if (max_extra > (UINT32_MAX - exp_layers)) {
            throw std::runtime_error("ExpertPool: invalid raw DS4 profile configuration for " + path);
        }
        const uint64_t row_bytes = static_cast<uint64_t>(exp_nexp) * sizeof(uint32_t);
        if (row_bytes == 0ull || static_cast<uint64_t>(exp_layers + max_extra) > (UINT64_MAX / row_bytes)) {
            throw std::runtime_error("ExpertPool: raw DS4 profile byte size overflow for " + path);
        }
        const uint64_t trunk_bytes = static_cast<uint64_t>(exp_layers) * row_bytes;
        const uint64_t max_bytes   = static_cast<uint64_t>(exp_layers + max_extra) * row_bytes;

        const std::filesystem::path fp = maya::policy::utf8_path(path);
        std::error_code ec;
        if (!std::filesystem::is_regular_file(fp, ec) || ec) {
            throw std::runtime_error("ExpertPool: failed to stat raw DS4 profile " + path);
        }
        const uint64_t fsz = std::filesystem::file_size(fp, ec);
        if (ec) {
            throw std::runtime_error("ExpertPool: failed to read raw DS4 profile size " + path);
        }
        const bool size_ok = (fsz >= trunk_bytes) && (fsz <= max_bytes) && ((fsz % row_bytes) == 0ull);
        if (!size_ok) {
            std::string msg = "ExpertPool: invalid raw DS4 profile size in " + path + " (got " +
                              std::to_string(fsz) + " bytes, expected " + std::to_string(trunk_bytes);
            if (max_extra > 0u) {
                msg += ".." + std::to_string(max_bytes) + " in " + std::to_string(row_bytes) + "-byte row steps";
            }
            msg += " bytes for " + std::to_string(exp_layers) + "x" + std::to_string(exp_nexp) + " uint32)";
            throw std::runtime_error(msg);
        }

        maya::policy::Ds4ExpertProfile ds4_prof{};
        if (!maya::policy::load_ds4_expert_profile_file(path, exp_layers, exp_nexp, ds4_prof, max_extra) ||
            !ds4_prof.valid()) {
            throw std::runtime_error("ExpertPool: failed to decode raw DS4 profile " + path);
        }
        for (size_t g = 0; g < groups_.size(); ++g) {
            const uint32_t layer = groups_[g].spec.layer_id;
            for (uint32_t e = 0; e < groups_[g].spec.n_expert; ++e) {
                scores[offsets[g] + e] = ds4_prof.count_at(layer, e);
            }
        }
        return scores;
    }

    std::ifstream in(maya::policy::utf8_path(path));
    if (!in) {
        throw std::runtime_error("ExpertPool: failed to open profile " + path);
    }

    std::string hdr;
    uint32_t n_layers = 0, n_exp = 0;
    if (!(in >> hdr >> n_layers >> n_exp) || hdr != "q4-expert-profile") {
        throw std::runtime_error("ExpertPool: invalid profile header in " + path);
    }
    (void) n_layers;
    (void) n_exp;

    uint32_t layer = 0, expert = 0;
    uint64_t cnt = 0;
    while (in >> layer >> expert >> cnt) {
        for (size_t g = 0; g < groups_.size(); ++g) {
            if (groups_[g].spec.layer_id == layer && expert < groups_[g].spec.n_expert) {
                scores[offsets[g] + expert] = cnt;
            }
        }
    }
    return scores;
}

std::string ExpertPoolPolicy::make_unique_profile_tmp_path(const std::string &path) {
    static std::atomic<uint64_t> g_tmp_seq{0};
    const uint64_t seq = g_tmp_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
#if defined(_WIN32)
    const unsigned long long pid = static_cast<unsigned long long>(_getpid());
#else
    const unsigned long long pid = static_cast<unsigned long long>(::getpid());
#endif
    return path + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
}

void ExpertPoolPolicy::save_profile_with_rename(
    const std::string &path,
    const std::function<bool(const std::string &tmp, const std::string &dst)> &rename_fn) const {
    if (path.empty() || groups_.empty()) return;
    uint32_t max_layer = 0;
    uint32_t max_exp   = 0;
    for (const auto &gs : groups_) {
        max_layer = std::max(max_layer, gs.spec.layer_id + 1u);
        max_exp   = std::max(max_exp, gs.spec.n_expert);
    }
    const std::string tmp = make_unique_profile_tmp_path(path);
    std::ofstream out(tmp, std::ios::trunc);
    if (!out) {
        throw std::runtime_error("ExpertPool: cannot open profile for writing: " + tmp);
    }
    out << "q4-expert-profile " << max_layer << " " << max_exp << "\n";
    for (const auto &gs : groups_) {
        for (uint32_t e = 0; e < gs.spec.n_expert; ++e) {
            if (gs.entries[e].total_picks > 0) {
                out << gs.spec.layer_id << " " << e << " " << gs.entries[e].total_picks << "\n";
            }
        }
    }
    out.flush();
    if (!out) {
        out.close();
        (void) std::remove(tmp.c_str());
        throw std::runtime_error("ExpertPool: failed writing profile: " + tmp);
    }
    out.close();
    if (!out) {
        (void) std::remove(tmp.c_str());
        throw std::runtime_error("ExpertPool: failed closing profile: " + tmp);
    }
    bool ok = false;
    try {
        ok = rename_fn ? rename_fn(tmp, path) : false;
    } catch (...) {
        (void) std::remove(tmp.c_str());
        throw;
    }
    if (!ok) {
        (void) std::remove(tmp.c_str());
        throw std::runtime_error("ExpertPool: failed renaming profile: " + tmp + " -> " + path);
    }
}

void ExpertPoolPolicy::save_profile(const std::string &path) const {
    save_profile_with_rename(path, [](const std::string &tmp, const std::string &dst) -> bool {
#if defined(_WIN32)
        const std::wstring wtmp = std::filesystem::u8path(tmp).wstring();
        const std::wstring wdst = std::filesystem::u8path(dst).wstring();
        return MoveFileExW(wtmp.c_str(), wdst.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
        return std::rename(tmp.c_str(), dst.c_str()) == 0;
#endif
    });
}

ExpertTier ExpertPoolPolicy::tier(uint32_t g, uint32_t e) const {
    return groups_.at(g).entries.at(e).tier;
}

int32_t ExpertPoolPolicy::slot(uint32_t g, uint32_t e) const {
    return groups_.at(g).entries.at(e).slot;
}

ExpertTier ExpertPoolPolicy::init_tier(uint32_t g, uint32_t e) const {
    return groups_.at(g).entries.at(e).init_tier;
}

int32_t ExpertPoolPolicy::init_slot(uint32_t g, uint32_t e) const {
    return groups_.at(g).entries.at(e).init_slot;
}

uint64_t ExpertPoolPolicy::recent_picks(uint32_t g, uint32_t e) const {
    return groups_.at(g).entries.at(e).recent_picks;
}

uint64_t ExpertPoolPolicy::total_picks(uint32_t g, uint32_t e) const {
    return groups_.at(g).entries.at(e).total_picks;
}

uint64_t ExpertPoolPolicy::cooldown_until(uint32_t g, uint32_t e) const {
    return groups_.at(g).entries.at(e).cooldown_until_step;
}

bool ExpertPoolPolicy::all_vram(uint32_t g) const {
    const auto &gs = groups_.at(g);
    return gs.vram_count == gs.owned_count;
}

bool ExpertPoolPolicy::all_gpu_accessible(uint32_t g) const {
    const auto &gs = groups_.at(g);
    return gs.disk_count == 0;
}

bool ExpertPoolPolicy::has_ram_experts(uint32_t g) const {
    return groups_.at(g).ram_count > 0;
}

bool ExpertPoolPolicy::owns_expert(uint32_t g, uint32_t e) const {
    const auto &gs = groups_.at(g);
    return e < gs.spec.n_expert && gs.spec.owns_expert(e);
}

// ---- ExpertPool (GPU Runtime) -----------------------------------------------

namespace {

struct DmaLeaseNode {
    const ExpertPool *pool = nullptr;
    DmaLeaseNode     *prev = nullptr;
};

thread_local DmaLeaseNode *tl_dma_lease_head = nullptr;

bool is_dma_lease_held_by_this_thread(const ExpertPool *pool) noexcept {
    for (const DmaLeaseNode *n = tl_dma_lease_head; n != nullptr; n = n->prev) {
        if (n->pool == pool) return true;
    }
    return false;
}

// Fail-fast exclusive DMA lease guard: prevents re-entrant callback self-deadlock
// without relaxing mutual exclusion to a recursive mutex.
class ScopedDmaLease {
public:
    ScopedDmaLease(const ExpertPool *pool, std::mutex &mtx) : pool_(pool) {
        if (is_dma_lease_held_by_this_thread(pool_)) {
            throw std::logic_error("ExpertPool: re-entrant call while holding exclusive DMA lease");
        }
        lk_               = std::unique_lock<std::mutex>(mtx);
        node_.pool        = pool_;
        node_.prev        = tl_dma_lease_head;
        tl_dma_lease_head = &node_;
        linked_           = true;
    }
    ~ScopedDmaLease() noexcept {
        if (linked_) {
            if (tl_dma_lease_head == &node_) {
                tl_dma_lease_head = node_.prev;
            } else {
                for (DmaLeaseNode *cur = tl_dma_lease_head; cur != nullptr; cur = cur->prev) {
                    if (cur->prev == &node_) {
                        cur->prev = node_.prev;
                        break;
                    }
                }
            }
            linked_ = false;
        }
        if (lk_.owns_lock()) lk_.unlock();
    }
    ScopedDmaLease(const ScopedDmaLease &)            = delete;
    ScopedDmaLease &operator=(const ScopedDmaLease &) = delete;

private:
    const ExpertPool            *pool_   = nullptr;
    std::unique_lock<std::mutex> lk_;
    DmaLeaseNode                 node_{};
    bool                         linked_ = false;
};

struct ScopedTrackedAlloc {
    std::function<void(void *&)> free_fn;
    void                        *ptr = nullptr;
    ScopedTrackedAlloc() = default;
    ScopedTrackedAlloc(void *p, std::function<void(void *&)> fn) : free_fn(std::move(fn)), ptr(p) {}
    ~ScopedTrackedAlloc() noexcept { reset(); }
    ScopedTrackedAlloc(const ScopedTrackedAlloc &)            = delete;
    ScopedTrackedAlloc &operator=(const ScopedTrackedAlloc &) = delete;
    ScopedTrackedAlloc(ScopedTrackedAlloc &&o) noexcept : free_fn(std::move(o.free_fn)), ptr(o.ptr) { o.ptr = nullptr; }
    ScopedTrackedAlloc &operator=(ScopedTrackedAlloc &&o) noexcept {
        if (this != &o) {
            reset();
            free_fn = std::move(o.free_fn);
            ptr     = o.ptr;
            o.ptr   = nullptr;
        }
        return *this;
    }
    void reset() noexcept {
        if (ptr != nullptr && free_fn) {
            free_fn(ptr);
        }
        ptr = nullptr;
    }
    void *release() noexcept {
        void *r = ptr;
        ptr     = nullptr;
        return r;
    }
};

struct CopyQueueSyncGuard {
    q4_dev_ops *ops    = nullptr;
    q4_launch   launch{};
    bool       *issued = nullptr;

    ~CopyQueueSyncGuard() noexcept {
        if (ops != nullptr && issued != nullptr && *issued) {
            try {
                ops->sync(launch);
            } catch (...) {
            }
            *issued = false;
        }
    }
};

}  // namespace

void ExpertPool::throw_if_poisoned() const {
    if (poisoned_.load(std::memory_order_acquire)) {
        throw std::runtime_error("ExpertPool: quarantined after failed device pointer-table restore");
    }
}

ExpertPool::~ExpertPool() {
    release();
    // F5.1.3: Transfer any still-unadopted deferred allocations to surviving ops_ storage that outlives
    // this pool so cleanup and reclaim callback ownership are never lost across destruction.
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (ops_ != nullptr && !deferred_allocs_.empty()) {
        for (const auto & da : deferred_allocs_) {
            if (da.ptr == nullptr) continue;
            if (ops_->retain_unadopted_release(dev_, da.ptr, da.kind, deferred_reclaim_cb_,
                                               deferred_reclaim_user_) &&
                on_deferred_adopted_) {
                on_deferred_adopted_(da.kind);
            }
        }
        deferred_allocs_.clear();
        ops_ = nullptr;
    }
}

void *ExpertPool::alloc_tracked(size_t bytes, q4_mem kind) {
    const size_t sz = static_cast<size_t>(align_up(bytes == 0 ? kAlign : bytes));
    // F5.1.3: Pre-reserve deferred_allocs_ and surviving ops_ retained slots against all live pool allocations
    // so refusal-time cleanup during release() / ~ExpertPool() never allocates inside noexcept paths.
    const size_t want_def = deferred_allocs_.size() + live_tracked_allocs_ + 1u;
    if (deferred_allocs_.capacity() < want_def) {
        deferred_allocs_.reserve(
            std::max<size_t>(want_def, std::max<size_t>(deferred_allocs_.capacity() * 2u, 16u)));
    }
    uint64_t aux_res = 0;
    if (kind == q4_mem::host_pinned && shared_ram_budget_) {
        if (!shared_ram_budget_->try_reserve_aux_pinned(sz)) {
            throw std::runtime_error("ExpertPool: host_pinned allocation exceeds shared physical pin budget");
        }
        aux_res = sz;
    }
    if (ops_ != nullptr) {
        try {
            ops_->reserve_retained_release_slots(1u);
        } catch (...) {
            if (aux_res > 0u && shared_ram_budget_) shared_ram_budget_->release_aux_pinned(aux_res);
            throw;
        }
    }
    void *p = nullptr;
    try {
        p = ops_->alloc(dev_, sz, kind);
    } catch (...) {
        if (ops_ != nullptr) {
            ops_->release_retained_release_slots(1u);
        }
        if (aux_res > 0u && shared_ram_budget_) shared_ram_budget_->release_aux_pinned(aux_res);
        throw;
    }
    if (!p) {
        if (ops_ != nullptr) {
            ops_->release_retained_release_slots(1u);
        }
        if (aux_res > 0u && shared_ram_budget_) shared_ram_budget_->release_aux_pinned(aux_res);
        return nullptr;
    }
    ++live_tracked_allocs_;
    if (aux_res > 0u) {
        aux_pinned_reserved_[p] = aux_res;
    }
    if (kind == q4_mem::device) {
        device_alloc_sizes_[p] = sz;
        const uint64_t cur = live_device_bytes_.fetch_add(sz, std::memory_order_acq_rel) + sz;
        uint64_t prev_peak = peak_device_bytes_.load(std::memory_order_relaxed);
        while (cur > prev_peak &&
               !peak_device_bytes_.compare_exchange_weak(prev_peak, cur, std::memory_order_acq_rel,
                                                         std::memory_order_relaxed)) {
        }
    }
    if (on_alloc_) on_alloc_(sz, kind);
    return p;
}

void *ExpertPool::try_alloc_aux_pinned_locked(size_t bytes) {
    try {
        return alloc_tracked(bytes, q4_mem::host_pinned);
    } catch (...) {
        return nullptr;
    }
}

bool ExpertPool::free_tracked(void *&p, q4_mem kind) noexcept {
    void *old = p;
    p         = nullptr;
    if (!old || !ops_) return false;
    if (kind == q4_mem::host_pinned) {
        const auto it = aux_pinned_reserved_.find(old);
        if (it != aux_pinned_reserved_.end()) {
            if (shared_ram_budget_) shared_ram_budget_->release_aux_pinned(it->second);
            aux_pinned_reserved_.erase(it);
        }
    } else if (kind == q4_mem::device) {
        const auto it = device_alloc_sizes_.find(old);
        if (it != device_alloc_sizes_.end()) {
            const uint64_t old_sz = it->second;
            uint64_t cur = live_device_bytes_.load(std::memory_order_relaxed);
            while (!live_device_bytes_.compare_exchange_weak(
                cur, (cur > old_sz) ? (cur - old_sz) : 0ull, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            }
            device_alloc_sizes_.erase(it);
        }
    }
    // F5.1.3 + P0-7: Separate actual storage free from queue wait / async diagnostics and uncertain throws
    // so freed storage is accounted once, uncertain throws never double-free, and retained storage is adopted.
    const q4_release_outcome r = ops_->release_checked(dev_, old, kind, nullptr);
    if (r.freed) {
        if (live_tracked_allocs_ > 0u) --live_tracked_allocs_;
        ops_->release_retained_release_slots(1u);
        if (on_free_) on_free_(kind);
        return true;
    }
    if (r.ownership_unknown) {
        if (live_tracked_allocs_ > 0u) --live_tracked_allocs_;
        ops_->release_retained_release_slots(1u);
        return false;
    }
    const bool adopted =
        ops_->adopt_deferred_release(dev_, old, kind, deferred_reclaim_cb_, deferred_reclaim_user_);
    if (adopted) {
        if (live_tracked_allocs_ > 0u) --live_tracked_allocs_;
        ops_->release_retained_release_slots(1u);
        if (on_deferred_adopted_) on_deferred_adopted_(kind);
        return false;
    }
    // Adoption returned false while pool still exists: retain in pre-reserved deferred_allocs_ for retry,
    // or fall back to surviving ops_ storage if deferred_allocs_ cannot grow.
    try {
        deferred_allocs_.push_back(DeferredAlloc{old, kind});
        if (live_tracked_allocs_ > 0u) --live_tracked_allocs_;
    } catch (...) {
        if (ops_->retain_unadopted_release(dev_, old, kind, deferred_reclaim_cb_, deferred_reclaim_user_)) {
            if (live_tracked_allocs_ > 0u) --live_tracked_allocs_;
            if (on_deferred_adopted_) on_deferred_adopted_(kind);
        }
    }
    return false;
}

size_t ExpertPool::deferred_alloc_count() const noexcept {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return deferred_allocs_.size();
}

void ExpertPool::set_deferred_reclaim_hooks(DeferredReclaimFn on_backend_reclaimed, void *user,
                                            FreeHook on_deferred_adopted) noexcept {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    deferred_reclaim_cb_   = on_backend_reclaimed;
    deferred_reclaim_user_ = user;
    on_deferred_adopted_   = std::move(on_deferred_adopted);
}

void ExpertPool::quarantine_locked(const std::string &reason, int32_t group) noexcept {
    if (group >= 0 && static_cast<size_t>(group) < groups_.size()) {
        groups_[static_cast<size_t>(group)].quarantined = true;
    }
    if (quarantine_reason_.empty()) {
        try {
            quarantine_reason_ = reason.empty() ? std::string("unrecoverable expert pool error") : reason;
        } catch (...) {
        }
    }
    pool_quarantined_.store(true, std::memory_order_release);
    corrupted_.store(true, std::memory_order_release);
    poisoned_.store(true, std::memory_order_release);
}

void ExpertPool::ensure_not_quarantined_locked(int32_t group) const {
    const bool grp_q = (group >= 0 && static_cast<size_t>(group) < groups_.size() &&
                        groups_[static_cast<size_t>(group)].quarantined);
    if (is_quarantined_locked() || grp_q) {
        throw std::runtime_error("ExpertPool: quarantined after unrecoverable residency/pointer-table error: " +
                                 (quarantine_reason_.empty() ? std::string("pool corrupted") : quarantine_reason_));
    }
}

std::string ExpertPool::quarantine_reason() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return quarantine_reason_;
}

void ExpertPool::quarantine(const std::string &reason, int32_t group) noexcept {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    quarantine_locked(reason, group);
}

void ExpertPool::assert_not_quarantined(int32_t group) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    ensure_not_quarantined_locked(group);
}

void ExpertPool::clear_vision_borrow_active_noexcept() noexcept {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    vision_borrow_active_.store(false, std::memory_order_release);
}

bool ExpertPool::live_vram_fits_locked(q4_dev_ops &ops, uint64_t need_dev_bytes) const {
    if (need_dev_bytes == 0u) return true;
    const q4_dev_info live_di = ops.info(dev_);
    if (integrated_) return live_di.mem_free >= need_dev_bytes;
    const uint64_t floor_b = vram_budget_.effective_reserve_bytes;
    return live_di.mem_free >= floor_b && (live_di.mem_free - floor_b) >= need_dev_bytes;
}

uint64_t ExpertPool::live_vram_headroom_locked(q4_dev_ops &ops) const {
    const q4_dev_info live_di = ops.info(dev_);
    if (integrated_) return live_di.mem_free;
    return sub_sat(live_di.mem_free, vram_budget_.effective_reserve_bytes);
}

uint64_t ExpertPool::live_host_ram_headroom_locked() const {
    if (integrated_) return 0ull;
    const q4::os::memory_info mi = host_mem_query_ ? host_mem_query_() : q4::os::query_memory();
    if (mi.ram_total == 0u) return 0ull;
    const uint64_t total =
        (mi.cgroup_limit > 0u) ? (std::min<uint64_t>)(mi.ram_total, mi.cgroup_limit) : mi.ram_total;
    const uint64_t safety_floor = (total >= (8ull << 30))
                                      ? (std::max<uint64_t>)(4ull << 30, total / 8u)
                                      : (std::max<uint64_t>)(512ull << 20, total / 4u);
    const uint64_t avail = q4::os::usable_ram(mi);
    uint64_t       room  = sub_sat(avail, safety_floor);
    if (mi.commit.known && mi.commit.enforced) {
        room = (std::min<uint64_t>)(room, sub_sat(mi.commit.available, q4::os::default_commit_headroom));
    }
    if (mi.wsl == 2) {
        const char *unp_env   = std::getenv("MAYA_Q4_WSL2_UNPIN");
        const bool  honor_wsl = !(unp_env != nullptr && std::atoi(unp_env) != 0);
        if (honor_wsl) {
            const uint64_t cur_pinned =
                shared_ram_budget_
                    ? (shared_ram_budget_->used_bytes() + shared_ram_budget_->aux_pinned_bytes())
                    : policy_.stats().ram_bytes;
            room = (std::min<uint64_t>)(room, sub_sat(q4::os::wsl_pin_cap, cur_pinned));
        }
    }
    return room;
}

int32_t ExpertPool::assign_vram_slot_locked(GroupRuntime &gr, uint8_t *ptr, int32_t cid, int32_t preferred_slot) {
    if (gr.vram_slot_chunk.size() < gr.vram_slot_ptrs.size()) {
        gr.vram_slot_chunk.resize(gr.vram_slot_ptrs.size(), -1);
    }
    if (preferred_slot >= 0) {
        const size_t ps = static_cast<size_t>(preferred_slot);
        if (ps < gr.vram_slot_ptrs.size() && gr.vram_slot_ptrs[ps] == nullptr) {
            gr.vram_slot_ptrs[ps]  = ptr;
            gr.vram_slot_chunk[ps] = cid;
            return preferred_slot;
        }
    }
    for (size_t s = 0; s < gr.vram_slot_ptrs.size(); ++s) {
        if (gr.vram_slot_ptrs[s] == nullptr) {
            gr.vram_slot_ptrs[s]  = ptr;
            gr.vram_slot_chunk[s] = cid;
            return static_cast<int32_t>(s);
        }
    }
    const int32_t s = static_cast<int32_t>(gr.vram_slot_ptrs.size());
    gr.vram_slot_ptrs.push_back(ptr);
    gr.vram_slot_chunk.push_back(cid);
    return s;
}

int32_t ExpertPool::assign_ram_slot_locked(GroupRuntime &gr, uint8_t *hp, uint8_t *dp, int32_t cid,
                                           RamStorageKind kind) {
    if (gr.ram_slot_dev_ptrs.size() < gr.ram_slot_ptrs.size()) {
        gr.ram_slot_dev_ptrs.resize(gr.ram_slot_ptrs.size(), nullptr);
    }
    if (gr.ram_slot_kind.size() < gr.ram_slot_ptrs.size()) {
        gr.ram_slot_kind.resize(gr.ram_slot_ptrs.size(), RamStorageKind::None);
    }
    if (gr.ram_slot_chunk.size() < gr.ram_slot_ptrs.size()) {
        gr.ram_slot_chunk.resize(gr.ram_slot_ptrs.size(), -1);
    }
    for (size_t s = 0; s < gr.ram_slot_ptrs.size(); ++s) {
        if (gr.ram_slot_ptrs[s] == nullptr) {
            gr.ram_slot_ptrs[s]     = hp;
            gr.ram_slot_dev_ptrs[s] = dp;
            gr.ram_slot_kind[s]     = kind;
            gr.ram_slot_chunk[s]    = cid;
            return static_cast<int32_t>(s);
        }
    }
    const int32_t s = static_cast<int32_t>(gr.ram_slot_ptrs.size());
    gr.ram_slot_ptrs.push_back(hp);
    gr.ram_slot_dev_ptrs.push_back(dp);
    gr.ram_slot_kind.push_back(kind);
    gr.ram_slot_chunk.push_back(cid);
    return s;
}

std::tuple<uint8_t *, uint8_t *, int32_t> ExpertPool::alloc_temp_ram_chunk_locked(q4_dev_ops &ops, uint64_t bytes) {
    if (integrated_) return {nullptr, nullptr, -1};
    const uint64_t need = align_up(bytes);
    if (need == 0u) return {nullptr, nullptr, -1};
    if (live_host_ram_headroom_locked() < need) {
        return {nullptr, nullptr, -1};
    }
    uint64_t reserved_b = 0;
    if (shared_ram_budget_) {
        if (!shared_ram_budget_->try_reserve(need)) {
            return {nullptr, nullptr, -1};
        }
        reserved_b = need;
    } else if (has_ram_cap_) {
        if (policy_.stats().ram_bytes + need > ram_cap_bytes_) {
            return {nullptr, nullptr, -1};
        }
    }
    void *p = nullptr;
    try {
        p = alloc_tracked(static_cast<size_t>(need), q4_mem::host_mapped);
    } catch (...) {
        if (reserved_b > 0u && shared_ram_budget_) shared_ram_budget_->release(reserved_b);
        return {nullptr, nullptr, -1};
    }
    if (!p) {
        if (reserved_b > 0u && shared_ram_budget_) shared_ram_budget_->release(reserved_b);
        return {nullptr, nullptr, -1};
    }
    uint8_t *hp = static_cast<uint8_t *>(p);
    uint8_t *dp = resolve_mapped_dev_ptr_locked(ops, hp);
    if (dp == nullptr) {
        free_tracked(p, q4_mem::host_mapped);
        if (reserved_b > 0u && shared_ram_budget_) shared_ram_budget_->release(reserved_b);
        return {nullptr, nullptr, -1};
    }
    const int32_t cid =
        add_chunk_locked(AllocChunk{p, need, q4_mem::host_mapped, /*pageable=*/false, /*live_refs=*/0u, reserved_b,
                                    /*temp_borrow=*/true});
    return {hp, dp, cid};
}

uint64_t ExpertPool::reclaim_unused_temp_ram_chunks_locked() {
    std::vector<uint32_t> chunk_refs(chunks_.size(), 0u);
    for (uint32_t g = 0; g < groups_.size(); ++g) {
        const auto &gr = groups_[g];
        for (uint32_t e = 0; e < gr.n_expert; ++e) {
            if (policy_.tier(g, e) != ExpertTier::Ram) continue;
            const int32_t s = policy_.slot(g, e);
            if (s >= 0 && static_cast<size_t>(s) < gr.ram_slot_chunk.size()) {
                const int32_t cid = gr.ram_slot_chunk[static_cast<size_t>(s)];
                if (cid >= 0 && static_cast<size_t>(cid) < chunk_refs.size()) {
                    ++chunk_refs[static_cast<size_t>(cid)];
                }
            }
        }
    }

    uint64_t freed = 0;
    for (size_t i = 0; i < chunks_.size(); ++i) {
        auto &ch = chunks_[i];
        if (ch.ptr != nullptr && ch.kind == q4_mem::host_mapped && ch.temp_borrow && chunk_refs[i] == 0u) {
            invalidate_access_cache_locked();
            for (auto &gr : groups_) {
                for (size_t s = 0; s < gr.ram_slot_chunk.size(); ++s) {
                    if (gr.ram_slot_chunk[s] == static_cast<int32_t>(i)) {
                        if (s < gr.ram_slot_ptrs.size()) gr.ram_slot_ptrs[s] = nullptr;
                        if (s < gr.ram_slot_dev_ptrs.size()) gr.ram_slot_dev_ptrs[s] = nullptr;
                        if (s < gr.ram_slot_kind.size()) gr.ram_slot_kind[s] = RamStorageKind::None;
                        gr.ram_slot_chunk[s] = -1;
                    }
                }
                while (!gr.ram_slot_ptrs.empty() && gr.ram_slot_ptrs.back() == nullptr) {
                    gr.ram_slot_ptrs.pop_back();
                    if (gr.ram_slot_dev_ptrs.size() > gr.ram_slot_ptrs.size()) gr.ram_slot_dev_ptrs.pop_back();
                    if (gr.ram_slot_kind.size() > gr.ram_slot_ptrs.size()) gr.ram_slot_kind.pop_back();
                    if (gr.ram_slot_chunk.size() > gr.ram_slot_ptrs.size()) gr.ram_slot_chunk.pop_back();
                }
            }
            free_tracked(ch.ptr, q4_mem::host_mapped);
            if (ch.ram_reserved > 0u && shared_ram_budget_) {
                shared_ram_budget_->release(ch.ram_reserved);
            }
            freed += ch.bytes;
            ch.ptr          = nullptr;
            ch.bytes        = 0;
            ch.ram_reserved = 0;
            ch.temp_borrow  = false;
        }
    }
    return freed;
}

bool ExpertPool::ensure_dma_h_sel_locked(q4_dev_ops &ops, size_t sel_bytes) {
    (void) ops;
    if (dma_h_sel_ != nullptr && dma_h_sel_bytes_ >= sel_bytes) return true;
    void *nh = try_alloc_aux_pinned_locked(sel_bytes);
    if (!nh) return false;
    if (dma_h_sel_) free_tracked(dma_h_sel_, q4_mem::host_pinned);
    dma_h_sel_       = nh;
    dma_h_sel_bytes_ = sel_bytes;
    return true;
}

bool ExpertPool::ensure_disk_sel_buffers_locked(q4_dev_ops &ops, size_t sel_bytes) {
    if (dma_d_vram_sel_ != nullptr && dma_vram_sel_bytes_ >= sel_bytes) return true;
    const uint64_t need_dev = align_up(sel_bytes);
    // Tiny control-plane int32 selection mask buffer for bounded multi-wave disk staging (#2524):
    // prefer staying above the reserve floor, but never bounce back to unbounded ring growth when
    // raw live VRAM can still hold this small index buffer (<= 4 MiB).
    if (!live_vram_fits_locked(ops, need_dev)) {
        const q4_dev_info di = ops.info(dev_);
        if (need_dev > (4ull << 20) || di.mem_free < need_dev) return false;
    }
    void *nd = nullptr;
    try {
        nd = alloc_tracked(sel_bytes, q4_mem::device);
    } catch (...) {
        return false;
    }
    if (!nd) return false;
    void *nh = try_alloc_aux_pinned_locked(sel_bytes);
    if (dma_h_vram_sel_) {
        free_tracked(dma_h_vram_sel_, q4_mem::host_pinned);
        dma_h_vram_sel_ = nullptr;
    }
    if (dma_d_vram_sel_) {
        free_tracked(dma_d_vram_sel_, q4_mem::device);
        dma_d_vram_sel_ = nullptr;
    }
    dma_h_vram_sel_     = nh;
    dma_d_vram_sel_     = nd;
    dma_vram_sel_bytes_ = sel_bytes;
    return true;
}

void ExpertPool::set_external_reserve(const ExternalVramReserve &ext) {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    ext_reserve_ = ext;
    if (finalized_ && ops_ != nullptr) {
        const q4_dev_info di      = ops_->info(dev_);
        const q4::os::memory_info mi = q4::os::query_memory();
        const q4_mem_knobs knobs  = q4_mem_knobs_env();
        const int cap_dev         = (di.index >= 0) ? di.index : dev_;
        vram_budget_              = compute_vram_budget(di, mi, ext_reserve_, knobs.cap_for(cap_dev));
        uint64_t live_chunk_vram  = 0u;
        for (const auto &ch : chunks_) {
            if (ch.ptr != nullptr && ch.kind == q4_mem::device) {
                live_chunk_vram = add_sat(live_chunk_vram, ch.bytes);
            }
        }
        vram_budget_.expert_vram_allocated = live_chunk_vram;
    }
}

VramBudgetBreakdown ExpertPool::vram_budget() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    VramBudgetBreakdown b = vram_budget_;
    if (finalized_) {
        // P1-6: Align expert_vram_allocated with live physical VRAM chunks (consistent with stats_snapshot).
        uint64_t live_chunk_vram = 0u;
        for (const auto &ch : chunks_) {
            if (ch.ptr != nullptr && ch.kind == q4_mem::device) {
                live_chunk_vram = add_sat(live_chunk_vram, ch.bytes);
            }
        }
        b.expert_vram_allocated = live_chunk_vram;
    }
    return b;
}

void ExpertPool::set_ram_budget_cap(uint64_t bytes) {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    has_ram_cap_   = true;
    ram_cap_bytes_ = bytes;
}

void ExpertPool::clear_ram_budget_cap() {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    has_ram_cap_   = false;
    ram_cap_bytes_ = 0;
}

void ExpertPool::set_shared_ram_budget(std::shared_ptr<SharedRamBudget> budget) {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    shared_ram_budget_ = std::move(budget);
}

std::shared_ptr<SharedRamBudget> ExpertPool::shared_ram_budget() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return shared_ram_budget_;
}

void ExpertPool::set_host_memory_query_for_test(HostMemoryQueryFn fn) {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    host_mem_query_ = std::move(fn);
}

void ExpertPool::set_profile_layer_map(ExpertPoolPolicy::ProfileLayerMap map) {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    policy_.set_profile_layer_map(std::move(map));
}

uint32_t ExpertPool::disk_ring_slots(uint32_t group) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return (group < groups_.size()) ? groups_[group].disk_ring_slots : 0u;
}

uint64_t ExpertPool::disk_ring_bytes(uint32_t group) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return (group < groups_.size()) ? groups_[group].disk_ring_bytes : 0u;
}

uint64_t ExpertPool::live_device_bytes() const {
    return live_device_bytes_.load(std::memory_order_acquire);
}

uint64_t ExpertPool::peak_device_bytes() const {
    return peak_device_bytes_.load(std::memory_order_acquire);
}

void ExpertPool::set_hysteresis(uint64_t cooldown_steps, uint64_t cool_interval) {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    policy_.set_hysteresis(cooldown_steps, cool_interval);
}

uint32_t ExpertPool::register_group(uint32_t layer_id, uint32_t n_expert,
                                    const std::vector<const q4::gguf_tensor *> &tensors,
                                    uint32_t owner_mod, uint32_t owner_rank) {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    throw_if_poisoned();
    if (finalized_) throw std::runtime_error("ExpertPool: cannot register group after finalize");
    if (n_expert == 0 || tensors.empty()) throw std::runtime_error("ExpertPool: empty group");
    if (owner_mod == 0u || owner_rank >= owner_mod) {
        throw std::invalid_argument("ExpertPool: invalid owner partition (owner_mod/owner_rank)");
    }
    if (static_cast<size_t>(n_expert) > (SIZE_MAX / sizeof(const uint8_t *)) ||
        tensors.size() > (SIZE_MAX / (static_cast<size_t>(n_expert) * sizeof(const uint8_t *)))) {
        throw std::overflow_error("ExpertPool: pointer table size overflow");
    }

    GroupRuntime gr;
    gr.group_id   = static_cast<uint32_t>(groups_.size());
    gr.layer_id   = layer_id;
    gr.n_expert   = n_expert;
    gr.owner_mod  = owner_mod;
    gr.owner_rank = owner_rank;
    gr.owned_experts = (owner_mod <= 1u)
                           ? n_expert
                           : ((owner_rank < n_expert) ? (1u + (n_expert - 1u - owner_rank) / owner_mod) : 0u);
    gr.expert_bytes = 0;

    for (const q4::gguf_tensor *t : tensors) {
        if (!t || !t->data) throw std::runtime_error("ExpertPool: null expert tensor");
        if (t->ne[0] <= 0 || t->ne[0] > static_cast<int64_t>(INT32_MAX) ||
            t->ne[1] <= 0 || t->ne[1] > static_cast<int64_t>(INT32_MAX)) {
            throw std::runtime_error("ExpertPool: invalid tensor dimensions");
        }
        if (t->ne[2] < static_cast<int64_t>(n_expert)) {
            throw std::runtime_error("ExpertPool: tensor expert count mismatch");
        }
        TensorRuntime tr;
        tr.spec.tensor = t;
        const q4::type_info *ti = q4::get_type_info(t->type);
        tr.spec.native_ok = is_gpu_native_type(t->type) && ti != nullptr && ti->block > 0 &&
                            t->ne[0] > 0 && (t->ne[0] % ti->block) == 0;
        tr.spec.n_in = static_cast<int32_t>(t->ne[0]);
        tr.spec.n_out = static_cast<int32_t>(t->ne[1]);
        const uint64_t src_row_bytes =
            (ti != nullptr && ti->block > 0 && (t->ne[0] % ti->block) == 0)
                ? q4::row_bytes(t->type, t->ne[0])
                : 0ull;
        if (src_row_bytes == 0ull || static_cast<uint64_t>(tr.spec.n_out) > (UINT64_MAX / src_row_bytes)) {
            throw std::overflow_error("ExpertPool: source tensor slice size overflow");
        }
        const uint64_t src_slice_bytes = static_cast<uint64_t>(tr.spec.n_out) * src_row_bytes;
        if (static_cast<uint64_t>(n_expert) > (UINT64_MAX / src_slice_bytes) ||
            static_cast<uint64_t>(n_expert) * src_slice_bytes > static_cast<uint64_t>(t->nbytes)) {
            throw std::runtime_error("ExpertPool: source tensor nbytes too small for expert slices");
        }
        if (tr.spec.native_ok) {
            tr.spec.type      = t->type;
            tr.spec.row_bytes = src_row_bytes;
        } else {
            if (static_cast<uint64_t>(t->ne[0]) > (UINT64_MAX / sizeof(float))) {
                throw std::overflow_error("ExpertPool: decoded row_bytes overflow");
            }
            tr.spec.type      = q4::T_F32;
            tr.spec.row_bytes = static_cast<uint64_t>(t->ne[0]) * sizeof(float);
        }
        if (tr.spec.row_bytes == 0ull || static_cast<uint64_t>(tr.spec.n_out) > (UINT64_MAX / tr.spec.row_bytes)) {
            throw std::overflow_error("ExpertPool: slice_bytes overflow");
        }
        tr.spec.slice_bytes = static_cast<uint64_t>(tr.spec.n_out) * tr.spec.row_bytes;
        if (tr.spec.slice_bytes > (UINT64_MAX - (kAlign - 1u))) {
            throw std::overflow_error("ExpertPool: aligned_bytes overflow");
        }
        tr.spec.aligned_bytes = align_up(tr.spec.slice_bytes);
        if (gr.expert_bytes > (UINT64_MAX - tr.spec.aligned_bytes)) {
            throw std::overflow_error("ExpertPool: group expert_bytes overflow");
        }
        gr.expert_bytes += tr.spec.aligned_bytes;

        tr.wdesc.type          = tr.spec.type;
        tr.wdesc.n_in          = tr.spec.n_in;
        tr.wdesc.n_out         = tr.spec.n_out;
        tr.wdesc.row_bytes     = tr.spec.row_bytes;
        tr.wdesc.scale         = 1.0f;
        tr.h_ptrs.assign(n_expert, nullptr);
        tr.d_ptrs.assign(n_expert, nullptr);
        tr.d_vram_ptrs.assign(n_expert, nullptr);
        tr.d_gpu_visible_ptrs.assign(n_expert, nullptr);
        gr.tensors.push_back(std::move(tr));
    }
    if (gr.expert_bytes == 0ull || static_cast<uint64_t>(n_expert) > (UINT64_MAX / gr.expert_bytes) ||
        gr.expert_bytes > static_cast<uint64_t>(SIZE_MAX)) {
        throw std::overflow_error("ExpertPool: group total bytes overflow");
    }
    gr.expert_ring_slot.assign(n_expert, -1);
    gr.expert_ring_gen.assign(n_expert, 0ull);

    const uint32_t gid = policy_.add_group(
        ExpertPoolPolicy::GroupSpec{layer_id, n_expert, gr.expert_bytes, owner_mod, owner_rank});
    groups_.push_back(std::move(gr));
    return gid;
}

void ExpertPool::copy_expert_from_source(q4_dev_ops &ops, const q4_launch &launch, const TensorSpec &ts,
                                         uint32_t expert, uint8_t *dst_ptr, bool dst_is_device) {
    if (!ts.tensor || !ts.tensor->data) {
        throw std::runtime_error("ExpertPool: source tensor data unavailable (unmapped)");
    }
    if (ts.native_ok) {
        if (ts.slice_bytes == 0ull || static_cast<uint64_t>(expert) >= (UINT64_MAX / ts.slice_bytes)) {
            throw std::overflow_error("ExpertPool: source slice offset overflow");
        }
        const uint64_t byte_off = static_cast<uint64_t>(expert) * ts.slice_bytes;
        if (byte_off > static_cast<uint64_t>(ts.tensor->nbytes) ||
            ts.slice_bytes > static_cast<uint64_t>(ts.tensor->nbytes) - byte_off) {
            throw std::out_of_range("ExpertPool: source expert slice exceeds tensor nbytes");
        }
        const uint8_t *src = ts.tensor->data + byte_off;
        if (dst_is_device) {
            ops.copy(launch, dst_ptr, src, static_cast<size_t>(ts.slice_bytes));
        } else {
            std::memcpy(dst_ptr, src, static_cast<size_t>(ts.slice_bytes));
        }
    } else {
        std::vector<float> tmp;
        decode_slice_f32(ts.tensor, expert, tmp);
        const size_t nbytes = tmp.size() * sizeof(float);
        if (dst_is_device) {
            ops.copy(launch, dst_ptr, tmp.data(), nbytes);
            ops.sync(launch);
        } else {
            std::memcpy(dst_ptr, tmp.data(), nbytes);
        }
    }
}

void ExpertPool::sync_ptr_tables(q4_dev_ops &ops, const q4_launch &launch, GroupRuntime &gr, bool do_sync) {
    std::vector<std::vector<const uint8_t *>> cur_d;
    cur_d.reserve(gr.tensors.size());
    for (const auto &tr : gr.tensors) {
        cur_d.push_back((tr.d_ptrs.size() == gr.n_expert) ? tr.d_ptrs : tr.h_ptrs);
    }
    upload_ptr_tables_from(ops, launch, gr, cur_d, do_sync);
}

void ExpertPool::upload_ptr_tables_from(q4_dev_ops &ops, const q4_launch &launch, GroupRuntime &gr,
                                        const std::vector<std::vector<const uint8_t *>> &d_ptrs_in, bool do_sync) {
    invalidate_access_cache_locked();
    for (size_t t = 0; t < gr.tensors.size(); ++t) {
        auto &tr = gr.tensors[t];
        if (tr.d_ptr_table != nullptr) {
            const auto &src = (t < d_ptrs_in.size() && d_ptrs_in[t].size() == gr.n_expert)
                                  ? d_ptrs_in[t]
                                  : ((tr.d_ptrs.size() == gr.n_expert) ? tr.d_ptrs : tr.h_ptrs);
            ops.copy(launch, tr.d_ptr_table, src.data(),
                     static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
            if (tr.d_vram_ptr_table != nullptr) {
                if (tr.d_vram_ptrs.size() != gr.n_expert) {
                    tr.d_vram_ptrs.resize(gr.n_expert, nullptr);
                }
                for (uint32_t e = 0; e < gr.n_expert; ++e) {
                    tr.d_vram_ptrs[e] =
                        (policy_.tier(gr.group_id, e) == ExpertTier::Vram) ? src[e] : nullptr;
                }
                ops.copy(launch, tr.d_vram_ptr_table, tr.d_vram_ptrs.data(),
                         static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
            }
            if (tr.d_gpu_visible_ptr_table != nullptr) {
                if (tr.d_gpu_visible_ptrs.size() != gr.n_expert) {
                    tr.d_gpu_visible_ptrs.resize(gr.n_expert, nullptr);
                }
                for (uint32_t e = 0; e < gr.n_expert; ++e) {
                    tr.d_gpu_visible_ptrs[e] =
                        (integrated_ || policy_.tier(gr.group_id, e) != ExpertTier::Ram) ? src[e] : nullptr;
                }
                ops.copy(launch, tr.d_gpu_visible_ptr_table, tr.d_gpu_visible_ptrs.data(),
                         static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
            }
        }
    }
    if (do_sync) {
        ops.sync(launch);
    }
}

void ExpertPool::upload_staged_ptr_tables(q4_dev_ops &ops, const q4_launch &launch, const GroupRuntime &gr,
                                          const std::vector<std::vector<const uint8_t *>> &staged_d,
                                          const std::vector<std::vector<const uint8_t *>> &staged_vram,
                                          const std::vector<std::vector<const uint8_t *>> &staged_vis) {
    for (size_t ti = 0; ti < gr.tensors.size(); ++ti) {
        const auto &tr = gr.tensors[ti];
        if (tr.d_ptr_table != nullptr) {
            ops.copy(launch, tr.d_ptr_table, staged_d[ti].data(),
                     static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
            if (tr.d_vram_ptr_table != nullptr) {
                ops.copy(launch, tr.d_vram_ptr_table, staged_vram[ti].data(),
                         static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
            }
            if (tr.d_gpu_visible_ptr_table != nullptr) {
                ops.copy(launch, tr.d_gpu_visible_ptr_table, staged_vis[ti].data(),
                         static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
            }
        }
    }
}

void ExpertPool::upload_and_commit_ptr_tables_locked(q4_dev_ops &ops, const q4_launch &launch, GroupRuntime &gr,
                                                     const std::vector<void *> &tbls,
                                                     const std::vector<void *> &vram_tbls,
                                                     bool do_sync) {
    invalidate_access_cache_locked();
    const size_t n_t       = gr.tensors.size();
    const size_t tbl_bytes = static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *);
    std::vector<std::vector<const uint8_t *>> next_vram_ptrs(n_t);
    for (size_t t = 0; t < n_t; ++t) {
        const auto &tr  = gr.tensors[t];
        const auto &src = (tr.d_ptrs.size() == gr.n_expert) ? tr.d_ptrs : tr.h_ptrs;
        ops.copy(launch, tbls[t], src.data(), tbl_bytes);
        next_vram_ptrs[t].resize(gr.n_expert);
        for (uint32_t e = 0; e < gr.n_expert; ++e) {
            next_vram_ptrs[t][e] = (policy_.tier(gr.group_id, e) == ExpertTier::Vram) ? src[e] : nullptr;
        }
        ops.copy(launch, vram_tbls[t], next_vram_ptrs[t].data(), tbl_bytes);
    }
    if (do_sync) {
        ops.sync(launch);
    }
    for (size_t t = 0; t < n_t; ++t) {
        auto &tr                   = gr.tensors[t];
        tr.d_ptr_table             = tbls[t];
        tr.d_vram_ptr_table        = vram_tbls[t];
        tr.d_gpu_visible_ptr_table = nullptr;
        tr.d_ptr_bytes             = align_up(tbl_bytes);
        tr.d_vram_ptrs             = std::move(next_vram_ptrs[t]);
        tr.d_gpu_visible_ptrs.clear();
        tr.contiguous_vram         = false;
        tr.contig_chunk_id         = -1;
        tr.wdesc.data              = nullptr;
        tr.wdesc.expert_stride     = 0;
        tr.wdesc.experts           = static_cast<const uint8_t *const *>(tr.d_ptr_table);
        tr.wdesc_vram              = tr.wdesc;
        tr.wdesc_vram.experts      = static_cast<const uint8_t *const *>(tr.d_vram_ptr_table);
        tr.wdesc_gpu_visible       = integrated_ ? tr.wdesc : tr.wdesc_vram;
    }
}

void ExpertPool::detach_ring_owner_locked(GroupRuntime &gr, uint32_t e) noexcept {
    if (e < gr.expert_ring_slot.size()) {
        const int32_t rs = gr.expert_ring_slot[e];
        if (rs >= 0 && static_cast<size_t>(rs) < gr.disk_ring_owner.size() &&
            gr.disk_ring_owner[static_cast<size_t>(rs)] == static_cast<int32_t>(e)) {
            gr.disk_ring_owner[static_cast<size_t>(rs)] = -1;
            if (static_cast<size_t>(rs) < gr.disk_ring_slot_gen.size()) {
                gr.disk_ring_slot_gen[static_cast<size_t>(rs)] = 0ull;
            }
        }
        gr.expert_ring_slot[e] = -1;
        if (e < gr.expert_ring_gen.size()) {
            gr.expert_ring_gen[e] = 0ull;
        }
    }
    for (size_t s = 0; s < gr.disk_ring_owner.size(); ++s) {
        if (gr.disk_ring_owner[s] == static_cast<int32_t>(e)) {
            gr.disk_ring_owner[s] = -1;
            if (s < gr.disk_ring_slot_gen.size()) {
                gr.disk_ring_slot_gen[s] = 0ull;
            }
        }
    }
}

bool ExpertPool::disk_expert_staged_locked(const GroupRuntime &gr, uint32_t expert) const noexcept {
    if (expert >= gr.n_expert || gr.tensors.empty()) return false;
    if (policy_.tier(gr.group_id, expert) == ExpertTier::Disk) {
        bool in_ring = false;
        for (int32_t ow : gr.disk_ring_owner) {
            if (ow == static_cast<int32_t>(expert)) {
                in_ring = true;
                break;
            }
        }
        if (!in_ring) return false;
    }
    for (const auto &tr : gr.tensors) {
        if (policy_.tier(gr.group_id, expert) != ExpertTier::Disk &&
            (expert >= tr.h_ptrs.size() || tr.h_ptrs[expert] == nullptr)) {
            return false;
        }
        if (expert >= tr.d_ptrs.size() || tr.d_ptrs[expert] == nullptr) return false;
        if (policy_.tier(gr.group_id, expert) == ExpertTier::Disk && tr.d_gpu_visible_ptr_table != nullptr) {
            if (expert >= tr.d_gpu_visible_ptrs.size() || tr.d_gpu_visible_ptrs[expert] == nullptr) return false;
        }
    }
    return true;
}

void ExpertPool::clear_ring_slot_owner_locked(GroupRuntime &gr, uint32_t rslot) noexcept {
    if (rslot >= gr.disk_ring_owner.size()) return;
    const int32_t  prev = gr.disk_ring_owner[rslot];
    const uint64_t sgen = (rslot < gr.disk_ring_slot_gen.size()) ? gr.disk_ring_slot_gen[rslot] : 0ull;
    gr.disk_ring_owner[rslot] = -1;
    if (rslot < gr.disk_ring_slot_gen.size()) {
        gr.disk_ring_slot_gen[rslot] = 0ull;
    }
    if (prev < 0 || static_cast<uint32_t>(prev) >= gr.n_expert) return;
    const uint32_t pu = static_cast<uint32_t>(prev);
    const bool exact_owner =
        (pu < gr.expert_ring_slot.size() && gr.expert_ring_slot[pu] == static_cast<int32_t>(rslot) &&
         pu < gr.expert_ring_gen.size() && sgen != 0ull && gr.expert_ring_gen[pu] == sgen);
    if (!exact_owner) return;
    gr.expert_ring_slot[pu] = -1;
    gr.expert_ring_gen[pu]  = 0ull;
    // Never null out a VRAM-tier expert's live VRAM pointer.
    if (policy_.tier(gr.group_id, pu) == ExpertTier::Vram) return;
    const bool is_disk = (policy_.tier(gr.group_id, pu) == ExpertTier::Disk);
    const uintptr_t slot_lo =
        (gr.disk_ring_ptr != nullptr)
            ? (reinterpret_cast<uintptr_t>(gr.disk_ring_ptr) + static_cast<uintptr_t>(rslot) * static_cast<uintptr_t>(gr.expert_bytes))
            : 0u;
    const uintptr_t slot_hi = slot_lo + static_cast<uintptr_t>(gr.expert_bytes);
    for (auto &tr : gr.tensors) {
        const uintptr_t dp = reinterpret_cast<uintptr_t>(tr.d_ptrs[pu]);
        if (slot_lo != 0u && dp >= slot_lo && dp < slot_hi) {
            if (is_disk) tr.h_ptrs[pu] = nullptr;
            tr.d_ptrs[pu] = nullptr;
            invalidate_access_cache_locked();
        }
    }
}

int32_t ExpertPool::register_chunk_locked(const AllocChunk &chunk) {
    // N1.1: Reuse vacant chunk slots so repeated spill/reset cycles never grow chunks_ without bound.
    for (size_t i = 0; i < chunks_.size(); ++i) {
        if (chunks_[i].ptr == nullptr && chunks_[i].bytes == 0u && chunks_[i].ram_reserved == 0u) {
            chunks_[i] = chunk;
            return static_cast<int32_t>(i);
        }
    }
    const int32_t cid = static_cast<int32_t>(chunks_.size());
    chunks_.push_back(chunk);
    return cid;
}
uint8_t *ExpertPool::resolve_mapped_dev_ptr_locked(q4_dev_ops &ops, uint8_t *host_ptr) const {
    if (!host_ptr) return nullptr;
    try {
        void *dp = ops.device_ptr(host_ptr);
        if (dp != nullptr) return static_cast<uint8_t *>(dp);
    } catch (...) {
    }
    // Never fall back to returning a raw host pointer as a GPU kernel address (P0-4).
    return nullptr;
}

void ExpertPool::run_device_swap_fence(q4_dev_ops &ops, const q4_launch &launch,
                                       const std::function<void(const q4_launch &copy_launch)> &dma_fn,
                                       bool *copy_drained_out) {
    if (copy_drained_out) *copy_drained_out = true;
    // #2166 Per-Device Swap Event Fence:
    //   1. Record event on device d's compute queue (all in-flight kernels finish reading old slots).
    //   2. Copy queue on device d waits on that compute event BEFORE any DMA overwrites a VRAM slot.
    //   3. Execute D2H / H2D / ptr-table updates on device d's copy queue.
    //   4. Record event on device d's copy queue; compute queue waits on it BEFORE reading new slots.
    //   5. Free both events via RAII guard so zero events leak even on exceptions, and drain any
    //      outstanding copy work before exiting on an exception.
    q4_launch l_compute = launch;
    l_compute.queue     = q4_queue_compute;
    q4_launch l_copy    = launch;
    l_copy.queue        = q4_queue_copy;

    struct EventGuard {
        q4_dev_ops &o;
        int         ev1 = -1;
        int         ev2 = -1;
        ~EventGuard() noexcept {
            if (ev1 >= 0) {
                try { o.event_free(ev1); } catch (...) {}
            }
            if (ev2 >= 0) {
                try { o.event_free(ev2); } catch (...) {}
            }
        }
    } eg{ops};

    eg.ev1 = ops.event_record(l_compute);
    ops.event_wait(l_copy, eg.ev1);

    bool dma_started = false;
    try {
        dma_started = true;
        dma_fn(l_copy);
        eg.ev2 = ops.event_record(l_copy);
        ops.event_wait(l_compute, eg.ev2);
        ops.sync(l_copy);
    } catch (...) {
        if (dma_started) {
            bool drained = true;
            try { ops.sync(l_copy); } catch (...) { drained = false; }
            if (eg.ev2 >= 0) {
                try { ops.sync(l_compute); } catch (...) { drained = false; }
            }
            if (copy_drained_out) *copy_drained_out = drained;
        }
        throw;
    }

    ++total_swap_fences_;
    ++per_device_fences_[launch.dev];
}

void ExpertPool::finalize(q4_dev_ops &ops, int dev, const q4_launch &launch, uint64_t reserve_bytes,
                          const std::string &profile_path, uint64_t vram_budget_override,
                          uint64_t ram_budget_override, AllocHook on_alloc, FreeHook on_free,
                          q4::gguf_model_file *source_file, bool profile_is_auto, bool disable_ram_tier) {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    throw_if_poisoned();
    if (finalized_) return;
    q4::gguf_model_file::mmap_lease upload_lease =
        source_file ? source_file->acquire_mmap_lease() : q4::gguf_model_file::mmap_lease{};
    ops_                       = &ops;
    dev_                       = dev;
    source_file_               = source_file;
    on_alloc_                  = std::move(on_alloc);
    on_free_                   = std::move(on_free);
    vram_budget_override_used_ = (vram_budget_override != 0u);
    dma_stage_quarantined_.store(false, std::memory_order_release);
    pool_quarantined_.store(false, std::memory_order_release);
    corrupted_.store(false, std::memory_order_release);
    dma_stage_disabled_.store(false, std::memory_order_release);
    vision_borrow_active_.store(false, std::memory_order_release);
    quarantine_reason_.clear();
    needs_cold_restore_        = false;
    extra_vram_hits_.store(0u, std::memory_order_relaxed);
    extra_ram_hits_.store(0u, std::memory_order_relaxed);
    extra_disk_hits_.store(0u, std::memory_order_relaxed);
    ++dma_stage_bank_gen_;
    invalidate_dma_stage_cache_locked();

    if (groups_.empty()) {
        finalized_ = true;
        return;
    }

    // Rollback guard: if preload/allocation throws before publishing finalized_, release all
    // partial GPU/host allocations and return reserved shared RAM bytes cleanly.
    struct FinalizeGuard {
        ExpertPool *self;
        bool        committed = false;
        ~FinalizeGuard() noexcept {
            if (!committed && self) {
                self->release_locked();
            }
        }
    } fguard{this, false};

    // Compute total owned expert bytes across all registered groups.
    uint64_t total_expert_bytes = 0;
    for (const auto &gr : groups_) {
        total_expert_bytes += static_cast<uint64_t>(gr.owned_experts) * gr.expert_bytes;
    }

    const q4_dev_info di         = ops.info(dev);
    integrated_                  = di.integrated;
    const q4::os::memory_info mi = host_mem_query_ ? host_mem_query_() : q4::os::query_memory();
    const q4_mem_knobs knobs     = q4_mem_knobs_env();

    // #2119 External VRAM Reserve Accounting.
    ExternalVramReserve eff_ext = ext_reserve_;
    eff_ext.user_reserve_bytes  = std::max(eff_ext.user_reserve_bytes, reserve_bytes);
    ext_reserve_                = eff_ext;
    const int cap_dev           = (di.index >= 0) ? di.index : dev;
    vram_budget_                = compute_vram_budget(di, mi, eff_ext, knobs.cap_for(cap_dev));

    // P0-2: Apply min of ALL valid ceilings: NEVER let nonzero vram_budget_override bypass
    // live usable VRAM budget, device caps, or configured knobs.experts_vram_pct!
    const bool dev_mem_known = (di.mem_total > 0u || di.mem_free > 0u);
    const uint64_t dev_cap   = knobs.cap_for(cap_dev);
    uint64_t vram_budget     = dev_mem_known ? vram_budget_.usable_vram_bytes : UINT64_MAX;
    if (vram_budget_override > 0u) {
        // 1 byte sentinel forces 0 VRAM experts while distinguishing explicit override from 0 (auto).
        uint64_t eff_override = (vram_budget_override == 1u) ? 0u : vram_budget_override;
        if (dev_cap > 0u) eff_override = std::min(eff_override, dev_cap);
        if (dev_mem_known && di.mem_total > 0u && di.mem_total < vram_budget_.driver_margin_bytes) {
            // Synthetic tiny mock GPU smaller than the default driver margin: bound override by live mem_free.
            vram_budget = std::min(di.mem_free, eff_override);
        } else {
            vram_budget = (vram_budget == UINT64_MAX) ? eff_override : std::min(vram_budget, eff_override);
        }
    }
    if (vram_budget == UINT64_MAX) vram_budget = 0u;
    if (knobs.experts_vram_pct >= 0) {
        const uint64_t pct_cap =
            (total_expert_bytes / 100u) * static_cast<uint64_t>(knobs.experts_vram_pct);
        vram_budget = std::min(vram_budget, pct_cap);
    }
    vram_budget_.usable_vram_bytes = vram_budget;

    is_win_hip_discrete_ =
#if defined(_WIN32)
        (!di.integrated && di.backend == "hip");
#else
        false;
#endif
    const bool win_hip_pageable = is_win_hip_discrete_ && !disable_ram_tier;
    // #2465 (@DarkSkar): Allow aligned pageable host RAM overflow on ALL discrete backends
    // (CUDA, HIP, SYCL) whenever usable host RAM exceeds OS pin cap so experts never falsely
    // spill to SSD while host RAM still fits the model.
    allow_pageable_ram_ = (!di.integrated && !disable_ram_tier);
    const bool track_process_pageable_ram =
        (allow_pageable_ram_ && di.backend == "sycl" && !win_hip_pageable && !has_ram_cap_ && ram_budget_override == 0u);
    std::unique_lock<std::mutex> pageable_plan_lk(g_pageable_ram_plan_mtx, std::defer_lock);
    if (track_process_pageable_ram) {
        pageable_plan_lk.lock();
    }
    uint64_t os_pin_cap  = 0;
    uint64_t ram_pin_cap = UINT64_MAX;
    uint64_t ram_budget  = disable_ram_tier ? 0ull : ram_budget_override;
    if (di.integrated || disable_ram_tier) {
        ram_budget               = 0;
        ram_pin_cap              = 0;
        os_pin_cap               = 0;
        usable_ram_budget_bytes_ = 0;
        pin_budget_bytes_        = 0;
    } else {
        const char *unp_env = std::getenv("MAYA_Q4_WSL2_UNPIN");
        const bool sycl_full_wsl_pin =
            (mi.wsl == 2 && di.backend == "sycl" && !(unp_env != nullptr && std::atoi(unp_env) != 0));
        os_pin_cap                    = q4::os::pin_budget_for(mi, !sycl_full_wsl_pin).bytes;
        const uint64_t usable_ram_cap = compute_usable_ram_budget(mi, !sycl_full_wsl_pin);
        ram_pin_cap                   = os_pin_cap;
        if (ram_budget == 0) {
            // Experts beyond pin_budget_bytes overflow into 64B/256B-aligned pageable RAM inside
            // ExpertTier::Ram so disk_slots == 0 whenever model weights fit in VRAM + usable RAM.
            uint64_t base_usable = track_process_pageable_ram
                                       ? sub_sat(usable_ram_cap, g_pageable_ram_tier_bytes.load(std::memory_order_acquire))
                                       : usable_ram_cap;
            ram_budget = base_usable;
            if (has_ram_cap_) {
                ram_budget = std::min(ram_budget, ram_cap_bytes_);
            }
            if (knobs.experts_ram_pct >= 0) {
                const uint64_t pct_cap =
                    (total_expert_bytes / 100u) * static_cast<uint64_t>(knobs.experts_ram_pct);
                ram_budget = std::min(ram_budget, pct_cap);
            }
        }
#if defined(_WIN32)
        if (win_hip_pageable) {
            // Windows WDDM AMD HIP: keep cold expert RAM tier in aligned pageable host RAM (0 WDDM SHR bloat)
            // while preserving pinned budget for small hot DMA staging rings and Engram stagers
            // (overridable via MAYA_Q4_RAM_PIN_CAP_MIB).
            ram_pin_cap = 0ull;
        } else if (allow_pageable_ram_ && !has_ram_cap_ && mi.ram_total > 0u) {
            // Windows WDDM caps shared GPU pinned/USM memory at ~50% of physical RAM. Leave headroom
            // below that limit for DMA staging and Engram stagers, overflowing cleanly into aligned
            // pageable host RAM instead of spilling to SSD.
            const uint64_t wddm_half = mi.ram_total / 2u;
            const uint64_t wddm_keep = 4ull << 30;
            const uint64_t wddm_cap  = sub_sat(wddm_half, wddm_keep);
            ram_pin_cap              = std::min(ram_pin_cap, wddm_cap);
        }
#endif
        if (const char *pe = std::getenv("MAYA_Q4_RAM_PIN_CAP_MIB"); pe && pe[0]) {
            const long long mb = std::strtoll(pe, nullptr, 10);
            if (mb >= 0) {
                ram_pin_cap = static_cast<uint64_t>(mb) << 20;
            }
        }
        usable_ram_budget_bytes_ = ram_budget;
        pin_budget_bytes_        = std::min(ram_pin_cap, ram_budget);
    }
    ram_pin_cap_       = ram_pin_cap;
    ram_pin_exhausted_ = (ram_pin_cap_ == 0u);

    if (di.integrated || disable_ram_tier) {
        // On UMA / unified-memory devices, host RAM and device memory share one physical pool.
        // Tighten shared_ram_budget_ to 0 even when pre-injected so unified RAM is never duplicated.
        ram_budget = 0;
        if (!shared_ram_budget_) {
            shared_ram_budget_ = std::make_shared<SharedRamBudget>(0ull, 0ull);
        } else {
            shared_ram_budget_->tighten_limit(0ull, 0ull);
        }
    } else if (!shared_ram_budget_) {
        shared_ram_budget_ = std::make_shared<SharedRamBudget>(ram_budget, os_pin_cap);
    } else {
        // If module_backend pre-created SharedRamBudget(os_pin_cap, os_pin_cap) with no explicit
        // --ram-gb cap, decouple usable pageable RAM from the OS pin limit so experts overflow
        // into pageable RAM instead of falsely spilling to SSD (#2465 @DarkSkar).
        if (!has_ram_cap_ && ram_budget_override == 0u && os_pin_cap > 0u &&
            ram_budget > os_pin_cap &&
            shared_ram_budget_->limit_bytes() == os_pin_cap &&
            shared_ram_budget_->os_pin_cap_bytes() == os_pin_cap) {
            shared_ram_budget_->expand_usable_limit_for_pageable(ram_budget);
        } else if (has_ram_cap_) {
            shared_ram_budget_->tighten_limit(ram_cap_bytes_, os_pin_cap);
        } else if (ram_budget_override > 0u) {
            shared_ram_budget_->tighten_limit(ram_budget_override, os_pin_cap);
        } else {
            shared_ram_budget_->tighten_limit(ram_budget, os_pin_cap);
        }
    }
    const uint64_t eff_ram_budget = std::min(ram_budget, shared_ram_budget_->remaining_usable_bytes());

    // Profile precedence: explicit CLI --profile > explicit MAYA_Q4_EXPERT_PROFILE env > auto-discovered sidecar.
    std::string prof;
    bool prof_auto = false;
    if (!profile_path.empty() && !profile_is_auto) {
        prof      = profile_path;
        prof_auto = false;
    } else if (!knobs.profile.empty()) {
        prof      = knobs.profile;
        prof_auto = false;
    } else if (!profile_path.empty()) {
        prof      = profile_path;
        prof_auto = true;
    }
    std::vector<uint64_t> hot_scores;
    if (!prof.empty()) {
        if (prof_auto) {
            try {
                hot_scores = policy_.load_profile(prof);
            } catch (const std::exception &e) {
                std::fprintf(stderr,
                             "maya-core: warning: ignoring unusable auto-discovered expert profile %s (%s); "
                             "using default placement\n",
                             prof.c_str(), e.what());
                hot_scores.clear();
            }
        } else {
            hot_scores = policy_.load_profile(prof);
        }
    }

    // Budget disk-staging rings BEFORE filling expert VRAM so ring buffers never push VRAM
    // over the reserve floor or grow unboundedly during prefill.
    std::vector<uint32_t> planned_ring_slots(groups_.size(), 0u);
    auto compute_ring_plan = [&](uint64_t avail_vram_for_rings) -> uint64_t {
        std::fill(planned_ring_slots.begin(), planned_ring_slots.end(), 0u);
        if (avail_vram_for_rings == 0u) return 0ull;
        std::vector<uint32_t> disk_groups;
        disk_groups.reserve(groups_.size());
        uint64_t min_ring_sum = 0;
        for (uint32_t g = 0; g < groups_.size(); ++g) {
            if (!policy_.all_gpu_accessible(g) && groups_[g].expert_bytes > 0u) {
                disk_groups.push_back(g);
                min_ring_sum += groups_[g].expert_bytes;
            }
        }
        if (disk_groups.empty()) return 0ull;
        const uint64_t min_fit = std::min<uint64_t>(min_ring_sum, avail_vram_for_rings);
        const uint64_t ring_pool_cap =
            std::min<uint64_t>(avail_vram_for_rings,
                               std::max<uint64_t>(min_fit, std::min<uint64_t>(128ull << 20, avail_vram_for_rings / 8u)));
        uint64_t rem_cap = ring_pool_cap;
        uint64_t total_ring_bytes = 0;
        for (size_t idx = 0; idx < disk_groups.size(); ++idx) {
            const uint32_t g  = disk_groups[idx];
            const uint64_t eb = groups_[g].expert_bytes;
            if (rem_cap < eb) {
                planned_ring_slots[g] = 0u;
                continue;
            }
            const size_t rem_groups = disk_groups.size() - idx;
            const uint64_t per_group_budget = rem_cap / rem_groups;
            uint32_t slots = std::min<uint32_t>(groups_[g].owned_experts, 32u);
            if (slots == 0u) {
                planned_ring_slots[g] = 0u;
                continue;
            }
            if (per_group_budget < static_cast<uint64_t>(slots) * eb) {
                const uint32_t fair_slots = static_cast<uint32_t>(per_group_budget / eb);
                slots = (fair_slots > 0u) ? fair_slots : 1u;
            }
            const uint32_t max_rem_slots = static_cast<uint32_t>(rem_cap / eb);
            slots = std::min<uint32_t>(slots, max_rem_slots);
            planned_ring_slots[g] = slots;
            const uint64_t used = static_cast<uint64_t>(slots) * eb;
            rem_cap -= used;
            total_ring_bytes += used;
        }
        return total_ring_bytes;
    };

    stage_arena_planned_bytes_ = 0u;
    policy_.plan(vram_budget, eff_ram_budget, hot_scores);
    // On SYCL, layers share one staging area sized to the largest layer's owned non-VRAM experts;
    // it is paid from the same budget as the experts, so tiers are replanned with it held out.
    const bool use_stage_arena = (di.backend == "sycl");
    auto compute_stage_arena_need = [&]() -> uint64_t {
        uint64_t need = 0;
        for (uint32_t g = 0; g < groups_.size(); ++g) {
            if (groups_[g].expert_bytes == 0u || policy_.all_gpu_accessible(g)) continue;
            uint64_t n_staged = 0;
            for (uint32_t e = 0; e < groups_[g].n_expert; ++e) {
                const ExpertTier et = policy_.tier(g, e);
                if (et == ExpertTier::Disk || et == ExpertTier::Ram) ++n_staged;
            }
            need = std::max<uint64_t>(need, n_staged * groups_[g].expert_bytes);
        }
        return need;
    };
    uint64_t held_out_before = UINT64_MAX;
    for (int pass = 0; pass < (use_stage_arena ? 4 : 2); ++pass) {
        const uint64_t ring_bytes = compute_ring_plan(vram_budget);
        const uint64_t arena_cap  = vram_budget / 2u;
        const uint64_t arena_bytes =
            (!use_stage_arena)
                ? 0u
                : ((stage_arena_ptr_ != nullptr)
                       ? stage_arena_bytes_
                       : ((ring_bytes == 0u) ? 0u : std::min<uint64_t>(compute_stage_arena_need(), arena_cap)));
        stage_arena_planned_bytes_ = arena_bytes;
        if (ring_bytes == 0u) break;
        const uint64_t held_out = ring_bytes + arena_bytes;
        if (use_stage_arena && held_out == held_out_before) break;
        held_out_before = held_out;
        const uint64_t vram_for_experts = sub_sat(vram_budget, held_out);
        policy_.plan(vram_for_experts, eff_ram_budget, hot_scores);
    }
    (void) compute_ring_plan(vram_budget);
    if (track_process_pageable_ram) {
        account_pageable_ram_tier_locked();
    }
    if (pageable_plan_lk.owns_lock()) {
        pageable_plan_lk.unlock();
    }
    residency_gen_.store(policy_.residency_generation(), std::memory_order_release);
    structural_residency_gen_.fetch_add(1u, std::memory_order_release);

    const uint64_t max_chunk = (di.max_alloc > 0) ? std::min<uint64_t>(di.max_alloc, 4ull << 30) : (4ull << 30);

    // Helper: bump-allocate slab slices from chunked device or host_mapped/pageable memory,
    // charging aligned slab allocations once, bounding each slab by remaining complete slots
    // and pinned headroom, reusing slab tails, and guarding chunks_.push_back with cleanup.
    struct SlabAlloc {
        ExpertPool                      *self;
        q4_mem                           kind;
        uint64_t                         max_chunk_bytes;
        uint64_t                         chunk_granularity;
        bool                             pageable = false;
        std::shared_ptr<SharedRamBudget> ram_budget;
        const q4::os::cpu_list          *numa_cpus            = nullptr;
        uint64_t                         numa_interleave_mask = 0u;
        uint8_t                         *cur_ptr              = nullptr;
        uint8_t                         *cur_dev_ptr  = nullptr;
        uint64_t                         cur_used     = 0;
        uint64_t                         cur_size     = 0;
        int32_t                          cur_chunk_id = -1;

        std::pair<uint8_t *, int32_t> take(uint64_t bytes, uint64_t rem_group_bytes = 0,
                                           uint64_t max_new_slab_bytes = UINT64_MAX,
                                           uint64_t *new_slab_charged_out = nullptr,
                                           q4_dev_ops *resolve_ops = nullptr,
                                           uint8_t **dev_ptr_out = nullptr) {
            if (new_slab_charged_out != nullptr) *new_slab_charged_out = 0;
            if (dev_ptr_out != nullptr) *dev_ptr_out = nullptr;
            const uint64_t need = align_up(bytes);
            if (cur_ptr && cur_used + need <= cur_size) {
                uint8_t *p = cur_ptr + cur_used;
                if (dev_ptr_out != nullptr && cur_dev_ptr != nullptr) {
                    *dev_ptr_out = cur_dev_ptr + cur_used;
                }
                cur_used += need;
                return {p, cur_chunk_id};
            }
            if (max_new_slab_bytes < need) {
                throw std::bad_alloc();
            }
            // Size slab as an exact multiple of `need` bounded by chunk_granularity, max_new_slab_bytes,
            // and remaining complete slots in the group so zero budget is wasted or exceeded.
            const uint64_t gran = std::min<uint64_t>(std::min<uint64_t>(max_chunk_bytes, chunk_granularity),
                                                     max_new_slab_bytes);
            uint64_t csz = need;
            if (gran > need) {
                const uint64_t k = gran / need;
                csz              = k * need;
            }
            if (rem_group_bytes >= need) {
                const uint64_t rem_aligned = (rem_group_bytes / need) * need;
                if (rem_aligned >= need && rem_aligned < csz) {
                    csz = rem_aligned;
                }
            }
            uint64_t reserved_b = 0;
            if (kind == q4_mem::host_mapped && ram_budget) {
                while (true) {
                    const uint64_t avail_b =
                        pageable ? ram_budget->remaining_usable_bytes() : ram_budget->remaining_bytes();
                    if (avail_b < need) return {nullptr, -1};
                    uint64_t try_csz = csz;
                    if (try_csz > avail_b) try_csz = (avail_b / need) * need;
                    if (try_csz < need) return {nullptr, -1};
                    const bool ok = pageable ? ram_budget->try_reserve_pageable(try_csz)
                                             : ram_budget->try_reserve(try_csz);
                    if (ok) {
                        csz        = try_csz;
                        reserved_b = try_csz;
                        break;
                    }
                }
            }
            void *p = nullptr;
            try {
#if defined(__linux__)
                q4::os::affinity_guard aff_guard;
                const bool             pin_numa =
                    (numa_cpus != nullptr && !numa_cpus->empty() && kind == q4_mem::host_mapped &&
                     numa_interleave_mask == 0u);
                if (pin_numa) {
                    (void) q4::os::set_thread_affinity(*numa_cpus);
                }
#endif
                if (pageable) {
                    p = ::operator new(static_cast<size_t>(csz), std::align_val_t{kAlign});
#if defined(__linux__)
                    if (p != nullptr && numa_interleave_mask != 0u && csz >= 8192u) {
#    ifdef SYS_mbind
                        const uintptr_t p_lo = (reinterpret_cast<uintptr_t>(p) + 4095u) & ~static_cast<uintptr_t>(4095u);
                        const uintptr_t p_hi = (reinterpret_cast<uintptr_t>(p) + static_cast<uintptr_t>(csz)) &
                                               ~static_cast<uintptr_t>(4095u);
                        if (p_hi > p_lo) {
                            unsigned long mask = static_cast<unsigned long>(numa_interleave_mask);
                            (void) ::syscall(SYS_mbind, reinterpret_cast<void *>(p_lo),
                                             static_cast<unsigned long>(p_hi - p_lo), 3UL /*MPOL_INTERLEAVE*/, &mask,
                                             64UL, 0UL);
                        }
#    endif
                        volatile uint8_t *vp = static_cast<volatile uint8_t *>(p);
                        for (uint64_t off = 0; off < csz; off += 4096u) {
                            vp[off] = 0u;
                        }
                    } else if (pin_numa && p != nullptr) {
                        volatile uint8_t *vp = static_cast<volatile uint8_t *>(p);
                        for (uint64_t off = 0; off < csz; off += 4096u) {
                            vp[off] = 0u;
                        }
                    }
#endif
                } else {
                    p = self->alloc_tracked(static_cast<size_t>(csz), kind);
                }
            } catch (...) {
                if (reserved_b > 0u && ram_budget) {
                    if (pageable) ram_budget->release_pageable(reserved_b);
                    else ram_budget->release(reserved_b);
                }
                throw;
            }
            if (!p) {
                if (reserved_b > 0u && ram_budget) {
                    if (pageable) ram_budget->release_pageable(reserved_b);
                    else ram_budget->release(reserved_b);
                }
                return {nullptr, -1};
            }
            try {
                cur_chunk_id = self->register_chunk_locked(
                    AllocChunk{p, csz, kind, pageable, /*live_refs=*/0u, reserved_b, /*temp_borrow=*/false,
                               /*ram_is_pageable_budget=*/pageable});
            } catch (...) {
                if (pageable) {
                    ::operator delete(p, std::align_val_t{kAlign});
                } else {
                    self->free_tracked(p, kind);
                }
                if (reserved_b > 0u && ram_budget) {
                    if (pageable) ram_budget->release_pageable(reserved_b);
                    else ram_budget->release(reserved_b);
                }
                throw;
            }
            cur_ptr     = static_cast<uint8_t *>(p);
            cur_dev_ptr = (!pageable && resolve_ops != nullptr)
                              ? self->resolve_mapped_dev_ptr_locked(*resolve_ops, cur_ptr)
                              : nullptr;
            cur_used    = need;
            cur_size    = csz;
            if (new_slab_charged_out != nullptr) *new_slab_charged_out = csz;
            if (dev_ptr_out != nullptr) *dev_ptr_out = cur_dev_ptr;
            return {cur_ptr, cur_chunk_id};
        }
    };

    // On multi-socket Linux hosts, distribute RAM expert slabs across all active NUMA nodes
    // (restricted to this process's allowed CPU affinity) so Socket 0 & Socket 1 memory
    // controllers share CPU-lane read bandwidth evenly instead of landing 100% on Node 0.
    // On Linux CUDA with >= 2 active NUMA nodes, interleave 4 KiB pages within every RAM slab
    // (via MPOL_INTERLEAVE in q4g_ctx + pageable SYS_mbind) so even a single spilled expert
    // draws bandwidth from all memory controllers simultaneously.
    std::vector<q4::os::cpu_list> ram_numa_cpus;
    uint64_t                      ram_numa_interleave_mask = 0u;
#if defined(__linux__)
    {
        q4::os::cpu_list allowed;
        const bool       has_allowed = q4::os::thread_affinity(allowed);
        for (const auto &nd : q4::os::numa_nodes()) {
            q4::os::cpu_list filtered;
            for (int c : nd.cpus) {
                if (!has_allowed || std::binary_search(allowed.begin(), allowed.end(), c)) {
                    filtered.push_back(c);
                }
            }
            if (!filtered.empty()) {
                ram_numa_cpus.push_back(std::move(filtered));
                if (nd.id >= 0 && nd.id < 64) {
                    ram_numa_interleave_mask |= (1ULL << static_cast<unsigned>(nd.id));
                }
            }
        }
    }
    if (ram_numa_cpus.size() < 2u) {
        ram_numa_interleave_mask = 0u;
    } else if (const char *env = std::getenv("MAYA_NUMA_INTERLEAVE_PINNED"); env && env[0]) {
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
            ram_numa_interleave_mask = 0u;
        }
    }
#endif
    const bool   use_interleave_pinned = (ram_numa_interleave_mask != 0u && di.backend == "cuda");
    const size_t n_ram_numa            = (!use_interleave_pinned && ram_numa_cpus.size() >= 2u)
                                             ? ram_numa_cpus.size()
                                             : 1u;

    // Keep VRAM slabs bounded in granularity so cold-expert demotions (#2162) can reclaim
    // real VRAM chunks back to the driver without excessive cudaMalloc calls.
    uint64_t vram_chunk_gran = (total_expert_bytes < (16ull << 20)) ? kAlign : (64ull << 20);
#if defined(_WIN32)
    if (is_win_hip_discrete_ && total_expert_bytes >= (16ull << 20)) {
        const uint64_t vram_ref_bytes = (vram_budget > 0u) ? vram_budget : di.mem_total;
        vram_chunk_gran = win_hip_vram_chunk_gran(vram_ref_bytes, max_chunk, groups_.size());
    }
#endif
    const uint64_t ram_chunk_gran  = (n_ram_numa >= 2u) ? (128ull << 20) : (256ull << 20);
    const bool sycl_pageable_overflow = allow_pageable_ram_ && di.backend == "sycl" && !has_ram_cap_ && !win_hip_pageable;
    const bool use_pageable_overflow  = !di.integrated && !disable_ram_tier && eff_ram_budget > 0u;
    SlabAlloc vram_slab{this, q4_mem::device, max_chunk, vram_chunk_gran, false, nullptr, nullptr, 0u};
    std::vector<SlabAlloc> ram_slabs;
    std::vector<SlabAlloc> pageable_ram_slabs;
    ram_slabs.reserve(n_ram_numa);
    pageable_ram_slabs.reserve(n_ram_numa);
    for (size_t ni = 0; ni < n_ram_numa; ++ni) {
        const q4::os::cpu_list *ncpus = (n_ram_numa >= 2u) ? &ram_numa_cpus[ni] : nullptr;
        ram_slabs.push_back(SlabAlloc{this, q4_mem::host_mapped, max_chunk, ram_chunk_gran, false,
                                      sycl_pageable_overflow ? nullptr : shared_ram_budget_, ncpus,
                                      use_interleave_pinned ? ram_numa_interleave_mask : 0u});
        pageable_ram_slabs.push_back(
            SlabAlloc{this, q4_mem::host_mapped, max_chunk, ram_chunk_gran, true,
                      sycl_pageable_overflow ? nullptr : shared_ram_budget_, ncpus,
                      ram_numa_interleave_mask});
    }
    bool ram_pin_exhausted   = ram_pin_exhausted_;
    uint64_t ram_pinned_used = pinned_ram_bytes_;

    // #2113 Thread-safe worker pool for parallel mmap/RAM expert pre-load (no ad-hoc std::thread spawning).
    const int preload_threads = []() -> int {
        if (const char *env = std::getenv("MAYA_EXPERT_PRELOAD_THREADS"); env && env[0]) {
            const int v = std::atoi(env);
            if (v >= 1) return std::min(v, 32);
        }
        const int phys = q4::physical_core_count();
        if (phys > 1) return std::min(phys, 16);
        const unsigned hw = std::thread::hardware_concurrency();
        return hw > 1u ? static_cast<int>(std::min<unsigned>(hw, 16u)) : 1;
    }();
    ExpertWorkerPool preload_pool(preload_threads, /*numa_pin=*/(ram_numa_cpus.size() >= 2u));

    auto parallel_memcpy = [&preload_pool](void *dst, const void *src, size_t nbytes) {
        if (preload_pool.size() <= 1 || nbytes < (4ull << 20)) {
            std::memcpy(dst, src, nbytes);
            return;
        }
        uint8_t       *d0 = static_cast<uint8_t *>(dst);
        const uint8_t *s0 = static_cast<const uint8_t *>(src);
        preload_pool.parallel_for(
            nbytes,
            [d0, s0](size_t lo, size_t hi) { std::memcpy(d0 + lo, s0 + lo, hi - lo); },
            /*min_chunk=*/(1ull << 20));
    };

    // Double-buffered pinned host staging for large (>= 16 MiB) file-backed mmap tensors.
    // Accounts for both 16 MiB staging buffers against the shared physical OS pin allowance.
    struct PinnedStager {
        q4_dev_ops                      &ops;
        int                              dev;
        std::shared_ptr<SharedRamBudget> ram_budget;
        void                            *buf[2]      = {nullptr, nullptr};
        uint64_t                         res[2]      = {0, 0};
        size_t                           chunk_bytes = 0;

        PinnedStager(q4_dev_ops &o, int d, bool enable, std::shared_ptr<SharedRamBudget> rb)
            : ops(o), dev(d), ram_budget(std::move(rb)) {
            if (!enable) return;
            constexpr size_t kChunk = 16ull << 20;
            try {
                for (int i = 0; i < 2; ++i) {
                    if (ram_budget) {
                        if (!ram_budget->try_reserve_aux_pinned(kChunk)) {
                            cleanup();
                            return;
                        }
                        res[i] = kChunk;
                    }
                    buf[i] = ops.alloc(dev, kChunk, q4_mem::host_pinned);
                    if (!buf[i]) {
                        cleanup();
                        return;
                    }
                }
                chunk_bytes = kChunk;
            } catch (...) {
                cleanup();
            }
        }
        void cleanup() noexcept {
            for (int i = 0; i < 2; ++i) {
                if (buf[i]) {
                    try { ops.release(dev, buf[i], q4_mem::host_pinned); } catch (...) {}
                    buf[i] = nullptr;
                }
                if (res[i] > 0u && ram_budget) {
                    ram_budget->release_aux_pinned(res[i]);
                    res[i] = 0;
                }
            }
            chunk_bytes = 0;
        }
        ~PinnedStager() { cleanup(); }

        void upload_contig(const q4_launch &launch, void *dst_dev, const uint8_t *src, size_t nbytes,
                           ExpertWorkerPool &wpool, bool win_hip_drop = false) {
            if (!buf[0] || !buf[1] || nbytes < (16ull << 20)) {
                ops.copy(launch, dst_dev, src, nbytes);
#if defined(_WIN32)
                if (win_hip_drop && nbytes >= (16ull << 20)) {
                    ops.sync(launch);
                    drop_mmap_pages(src, nbytes);
                }
#else
                (void) win_hip_drop;
#endif
                return;
            }
            advise_seq_read(src, nbytes);
            uint8_t *dst_u8 = static_cast<uint8_t *>(dst_dev);
            size_t   off    = 0;
            uint32_t idx    = 0;
            while (off < nbytes) {
                const size_t len = std::min(chunk_bytes, nbytes - off);
                void        *sb  = buf[idx & 1u];
                if (wpool.size() > 1 && len >= (4ull << 20)) {
                    uint8_t       *d0 = static_cast<uint8_t *>(sb);
                    const uint8_t *s0 = src + off;
                    wpool.parallel_for(
                        len,
                        [d0, s0](size_t lo, size_t hi) { std::memcpy(d0 + lo, s0 + lo, hi - lo); },
                        /*min_chunk=*/(1ull << 20));
                } else {
                    std::memcpy(sb, src + off, len);
                }
                if (idx > 0u) ops.sync(launch);
                ops.copy(launch, dst_u8 + off, sb, len);
                off += len;
                ++idx;
            }
            if (idx > 0u) ops.sync(launch);
            drop_mmap_pages(src, nbytes);
        }
    };

    PinnedStager stager(ops, dev, (total_expert_bytes >= (64ull << 20)) && !win_hip_pageable, shared_ram_budget_);

    for (uint32_t g = 0; g < groups_.size(); ++g) {
        auto &gr = groups_[g];
        const bool all_v = policy_.all_vram(g);

        // Fast path: when 100% of a group's experts fit in VRAM and each tensor fits in max_chunk,
        // upload each native tensor contiguously so wdesc uses data + expert_stride (zero indirection).
        // On discrete GPUs with tight remaining VRAM headroom (< 2 GiB), keep the last 2 all-VRAM
        // groups on chunked 64 MiB vram_slab allocations so late dynamic allocations (KV grow,
        // MTP/DFlash2 verify scratch) only demote a small partial slice instead of a full layer.
        const uint64_t vram_headroom_after =
            (vram_budget > policy_.stats().vram_bytes)
                ? (vram_budget - policy_.stats().vram_bytes)
                : 0ull;
        const bool keep_chunked_tail =
            !integrated_ && all_v && groups_.size() >= 2u && (g + 2u >= groups_.size()) &&
            (vram_headroom_after < (2ull << 30)) && (total_expert_bytes >= (256ull << 20));
        // Never use contiguous whole-tensor upload when this rank owns only a modulo partition
        // of the group (owner_mod > 1): uploading the full tensor would duplicate unowned experts.
        bool can_contig = all_v && (gr.owner_mod <= 1u) && !knobs.expert_tables && !keep_chunked_tail;
        if (can_contig) {
            for (const auto &tr : gr.tensors) {
                if (!tr.spec.native_ok || static_cast<uint64_t>(tr.spec.tensor->nbytes) > max_chunk) {
                    can_contig = false;
                    break;
                }
            }
        }

        if (can_contig) {
            for (auto &tr : gr.tensors) {
                const size_t nbytes = static_cast<size_t>(tr.spec.tensor->nbytes);
                void *p = alloc_tracked(nbytes, q4_mem::device);
                try {
                    tr.contig_chunk_id = register_chunk_locked(AllocChunk{p, align_up(nbytes), q4_mem::device, false, 0u});
                } catch (...) {
                    free_tracked(p, q4_mem::device);
                    throw;
                }
                stager.upload_contig(launch, p, tr.spec.tensor->data, nbytes, preload_pool, is_win_hip_discrete_);
                tr.contiguous_vram     = true;
                tr.wdesc.data          = static_cast<const uint8_t *>(p);
                tr.wdesc.experts       = nullptr;
                tr.wdesc.expert_stride = tr.spec.slice_bytes;
                for (uint32_t e = 0; e < gr.n_expert; ++e) {
                    const uint8_t *ep = tr.wdesc.data + static_cast<uint64_t>(e) * tr.spec.slice_bytes;
                    tr.h_ptrs[e]      = ep;
                    tr.d_ptrs[e]      = ep;
                }
            }
            continue;
        }

        // General 3-tier path: allocate slot pools + fixed device pointer tables.
        uint32_t vram_slots = 0, ram_slots = 0, disk_cnt = 0;
        for (uint32_t e = 0; e < gr.n_expert; ++e) {
            const ExpertTier t = policy_.tier(g, e);
            if (t == ExpertTier::Vram) ++vram_slots;
            else if (t == ExpertTier::Ram) ++ram_slots;
            else if (t == ExpertTier::Disk) ++disk_cnt;
        }
        gr.vram_slot_ptrs.resize(vram_slots, nullptr);
        gr.vram_slot_chunk.resize(vram_slots, -1);
        gr.ram_slot_ptrs.resize(ram_slots, nullptr);
        gr.ram_slot_dev_ptrs.resize(ram_slots, nullptr);
        gr.ram_slot_kind.resize(ram_slots, RamStorageKind::None);
        gr.ram_slot_chunk.resize(ram_slots, -1);
        for (uint32_t s = 0; s < vram_slots; ++s) {
            const uint64_t rem_b  = static_cast<uint64_t>(vram_slots - s) * gr.expert_bytes;
            const auto [ptr, cid] = vram_slab.take(gr.expert_bytes, rem_b);
            gr.vram_slot_ptrs[s]  = ptr;
            gr.vram_slot_chunk[s] = cid;
        }
        for (uint32_t s = 0; s < ram_slots; ++s) {
            const size_t   node_slot      = (n_ram_numa > 1u)
                                                ? ((static_cast<size_t>(g) + static_cast<size_t>(s)) % n_ram_numa)
                                                : 0u;
            const uint64_t rem_slots_node = (static_cast<uint64_t>(ram_slots - s) + n_ram_numa - 1u) / n_ram_numa;
            const uint64_t rem_b          = rem_slots_node * gr.expert_bytes;
            SlabAlloc     &ram_slab       = ram_slabs[node_slot];
            SlabAlloc     &pg_slab        = pageable_ram_slabs[node_slot];
            bool           placed         = false;
            const uint64_t pin_rem        = (ram_pin_cap > ram_pinned_used) ? (ram_pin_cap - ram_pinned_used) : 0ull;
            const bool can_reuse_pin_tail =
                (ram_slab.cur_ptr != nullptr && ram_slab.cur_used + align_up(gr.expert_bytes) <= ram_slab.cur_size);
            if (!ram_pin_exhausted && (can_reuse_pin_tail || pin_rem >= align_up(gr.expert_bytes))) {
                try {
                    uint64_t slab_charged = 0u;
                    uint8_t *dev_p        = nullptr;
                    const auto [ptr, cid] =
                        ram_slab.take(gr.expert_bytes, rem_b, pin_rem, &slab_charged, &ops, &dev_p);
                    if (ptr != nullptr) {
                        if (slab_charged > 0u) {
                            ram_pinned_used += slab_charged;
                            pinned_ram_bytes_ += slab_charged;
                            if (pinned_ram_bytes_ > pinned_ram_peak_bytes_) {
                                pinned_ram_peak_bytes_ = pinned_ram_bytes_;
                            }
                        }
                        gr.ram_slot_ptrs[s]     = ptr;
                        gr.ram_slot_dev_ptrs[s] = dev_p;
                        gr.ram_slot_kind[s]     = (dev_p != nullptr) ? RamStorageKind::HostMapped : RamStorageKind::HostPinned;
                        gr.ram_slot_chunk[s]    = cid;
                        placed                  = true;
                    }
                } catch (...) {
                    ram_pin_exhausted = true;
                }
            }
            if (!placed && use_pageable_overflow) {
                // #2465 (@DarkSkar) / #147: overflow beyond host pin cap (or pin failure) into aligned
                // pageable host RAM inside ExpertTier::Ram instead of dropping straight to SSD Disk tier.
                // Device pointer stays nullptr so GPU kernels never dereference unpinned RAM directly
                // (CpuRamExpertLane executes natively on T=1 decode; prefill stages through 2-bank pinned DMA).
                try {
                    uint64_t pg_slab_charged = 0u;
                    const auto [ptr, cid] = pg_slab.take(gr.expert_bytes, rem_b, UINT64_MAX, &pg_slab_charged);
                    if (ptr != nullptr) {
                        if (pg_slab_charged > 0u) {
                            pageable_ram_bytes_ += pg_slab_charged;
                        }
                        gr.ram_slot_ptrs[s]     = ptr;
                        gr.ram_slot_dev_ptrs[s] = nullptr;
                        gr.ram_slot_kind[s]     = RamStorageKind::Pageable;
                        gr.ram_slot_chunk[s]    = cid;
                        placed                  = true;
                    }
                } catch (...) {
                }
            }
            if (!placed) {
                gr.ram_slot_ptrs.resize(s);
                gr.ram_slot_dev_ptrs.resize(s);
                gr.ram_slot_kind.resize(s);
                gr.ram_slot_chunk.resize(s);
                break;
            }
        }
        // Reconcile any unplaced RAM slots back to Disk in policy state (tier, slot, init placement,
        // counts, and generation) BEFORE populating tables, statistics, or disk ring allocation.
        if (gr.ram_slot_ptrs.size() < ram_slots) {
            const uint32_t moved = policy_.demote_unplaced_ram_to_disk(
                g, static_cast<uint32_t>(gr.ram_slot_ptrs.size()));
            if (moved > 0u) {
                disk_cnt += moved;
                residency_gen_.store(policy_.residency_generation(), std::memory_order_release);
                structural_residency_gen_.fetch_add(1u, std::memory_order_release);
            }
        }
        gr.init_ram_slots  = static_cast<uint32_t>(gr.ram_slot_ptrs.size());
        ram_pin_exhausted_ = ram_pin_exhausted;

        // Populate expert data tensor-by-tensor: RAM-tier experts in parallel via ExpertWorkerPool,
        // VRAM-tier experts overlapped with double-buffered pinned H2D DMA.
        const bool all_in_mem = (disk_cnt == 0 && gr.ram_slot_ptrs.size() == ram_slots);
        uint64_t tensor_off = 0;
        struct RamJob {
            uint32_t e;
            uint8_t *dst;
        };
        std::vector<RamJob> ram_jobs;
        ram_jobs.reserve(gr.ram_slot_ptrs.size());
        for (auto &tr : gr.tensors) {
            const uint64_t tbytes = static_cast<uint64_t>(tr.spec.tensor->nbytes);
            advise_seq_read(tr.spec.tensor->data, tbytes);
            const bool use_stage = (stager.buf[0] != nullptr && stager.buf[1] != nullptr &&
                                    tr.spec.native_ok && tr.spec.slice_bytes <= stager.chunk_bytes &&
                                    tbytes >= (16ull << 20));
            ram_jobs.clear();
            uint32_t dev_idx = 0;
            for (uint32_t e = 0; e < gr.n_expert; ++e) {
                const ExpertTier tier = policy_.tier(g, e);
                const int32_t    slot = policy_.slot(g, e);
                if (tier == ExpertTier::Vram && slot >= 0 && static_cast<uint32_t>(slot) < gr.vram_slot_ptrs.size()) {
                    uint8_t *dst = gr.vram_slot_ptrs[static_cast<uint32_t>(slot)] + tensor_off;
                    if (use_stage) {
                        const uint8_t *src = tr.spec.tensor->data + static_cast<uint64_t>(e) * tr.spec.slice_bytes;
                        void *sb = stager.buf[dev_idx & 1u];
                        parallel_memcpy(sb, src, static_cast<size_t>(tr.spec.slice_bytes));
                        if (dev_idx > 0u) ops.sync(launch);
                        ops.copy(launch, dst, sb, static_cast<size_t>(tr.spec.slice_bytes));
                        ++dev_idx;
                    } else {
                        copy_expert_from_source(ops, launch, tr.spec, e, dst, true);
                    }
                    tr.h_ptrs[e] = dst;
                    tr.d_ptrs[e] = dst;
                } else if (tier == ExpertTier::Ram && slot >= 0 && static_cast<uint32_t>(slot) < gr.ram_slot_ptrs.size()) {
                    const uint32_t rs = static_cast<uint32_t>(slot);
                    uint8_t *dst      = gr.ram_slot_ptrs[rs] + tensor_off;
                    uint8_t *dev_dst  = (rs < gr.ram_slot_dev_ptrs.size() && gr.ram_slot_dev_ptrs[rs] != nullptr)
                                            ? (gr.ram_slot_dev_ptrs[rs] + tensor_off)
                                            : nullptr;
                    tr.h_ptrs[e] = dst;
                    tr.d_ptrs[e] = dev_dst;
                    if (tr.spec.native_ok) {
                        ram_jobs.push_back(RamJob{e, dst});
                    } else {
                        copy_expert_from_source(ops, launch, tr.spec, e, dst, false);
                    }
                } else {
                    tr.h_ptrs[e] = nullptr;
                    tr.d_ptrs[e] = nullptr;
                }
            }
            if (!ram_jobs.empty()) {
                auto run_ram_slice = [&](size_t j0, size_t j1) {
                    for (size_t j = j0; j < j1; ++j) {
                        const uint8_t *src = tr.spec.tensor->data +
                                             static_cast<uint64_t>(ram_jobs[j].e) * tr.spec.slice_bytes;
                        std::memcpy(ram_jobs[j].dst, src, static_cast<size_t>(tr.spec.slice_bytes));
                    }
                };
                if (preload_pool.size() > 1 && static_cast<uint64_t>(ram_jobs.size()) * tr.spec.slice_bytes >= (4ull << 20)) {
                    preload_pool.parallel_for(ram_jobs.size(), run_ram_slice, 1u);
                } else {
                    run_ram_slice(0u, ram_jobs.size());
                }
            }
            if (dev_idx > 0u) ops.sync(launch);
            if (all_in_mem || is_win_hip_discrete_) {
                drop_mmap_pages(tr.spec.tensor->data, tbytes);
            }
            tensor_off += tr.spec.aligned_bytes;
        }

        // Allocate device pointer tables (fixed address for graph capture!).
        const size_t tbl_bytes = static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *);
        for (auto &tr : gr.tensors) {
            tr.d_ptr_table              = alloc_tracked(tbl_bytes, q4_mem::device);
            tr.d_vram_ptr_table         = alloc_tracked(tbl_bytes, q4_mem::device);
            tr.d_gpu_visible_ptr_table  = alloc_tracked(tbl_bytes, q4_mem::device);
            tr.d_ptr_bytes              = align_up(tbl_bytes);
            tr.wdesc.data               = nullptr;
            tr.wdesc.experts            = static_cast<const uint8_t *const *>(tr.d_ptr_table);
            tr.wdesc.expert_stride      = 0;
            tr.wdesc_vram               = tr.wdesc;
            tr.wdesc_vram.experts       = static_cast<const uint8_t *const *>(tr.d_vram_ptr_table);
            tr.wdesc_gpu_visible        = tr.wdesc;
            tr.wdesc_gpu_visible.experts = static_cast<const uint8_t *const *>(tr.d_gpu_visible_ptr_table);
        }
        sync_ptr_tables(ops, launch, gr);

        // Allocate the shared staging area once on SYCL, before the layers' own rings.
        if (use_stage_arena && stage_arena_ptr_ == nullptr && stage_arena_planned_bytes_ > 0u && disk_cnt > 0u) {
            try {
                void *p = alloc_tracked(static_cast<size_t>(stage_arena_planned_bytes_), q4_mem::device);
                if (p == nullptr) throw std::runtime_error("allocation returned null");
                stage_arena_ptr_   = p;
                stage_arena_bytes_ = stage_arena_planned_bytes_;
                std::fprintf(stderr, "maya-core: expert pool: one staging area for the experts a layer keeps on the drive: %llu MiB\n",
                             static_cast<unsigned long long>(stage_arena_bytes_ >> 20));
            } catch (const std::exception &ex) {
                stage_arena_ptr_   = nullptr;
                stage_arena_bytes_ = 0;
                std::fprintf(stderr,
                             "maya-core: warning: expert pool: the shared staging area of %llu MiB was not admitted (%s); "
                             "experts on the drive fall back to a ring a layer\n",
                             static_cast<unsigned long long>(stage_arena_planned_bytes_ >> 20), ex.what());
            } catch (...) {
                stage_arena_ptr_   = nullptr;
                stage_arena_bytes_ = 0;
                std::fprintf(stderr,
                             "maya-core: warning: expert pool: the shared staging area of %llu MiB was not admitted; "
                             "experts on the drive fall back to a ring a layer\n",
                             static_cast<unsigned long long>(stage_arena_planned_bytes_ >> 20));
            }
        }

        // Allocate pre-budgeted bounded disk-staging ring only if any experts are in Disk tier
        // AND live free VRAM above the effective reserve floor can admit at least one expert pair.
        // Under tight VRAM budget after unexpected host pin failure, shrink ring slots down to 1 before failing (P0-2).
        if ((disk_cnt > 0u || gr.ram_slot_ptrs.size() < ram_slots) && gr.expert_bytes > 0u) {
            uint32_t ring_slots = (planned_ring_slots[g] > 0u)
                                      ? planned_ring_slots[g]
                                      : std::min<uint32_t>(gr.owned_experts, 32u);
            if (!integrated_) {
                const q4_dev_info live_di = ops.info(dev);
                const uint64_t eff_free   = sub_sat(live_di.mem_free, effective_bank_reserve_locked(0u));
                const bool has_transient_dma_borrow =
                    (dma_stage_vram_[0] != nullptr && dma_stage_bank_bytes_ >= gr.expert_bytes);
                if (eff_free < gr.expert_bytes) {
                    // Respect strict 0-headroom reserve floor when no ring slots were budgeted.
                    // If ring slots were budgeted above reserve (planned_ring_slots[g] > 0) and slab
                    // alignment ate the margin, retain 1 staging slot unless dma_stage_vram_[0] covers it (#2524).
                    ring_slots = (planned_ring_slots[g] > 0u && !has_transient_dma_borrow && live_di.mem_free >= gr.expert_bytes)
                                     ? 1u
                                     : 0u;
                } else if (eff_free < static_cast<uint64_t>(ring_slots) * gr.expert_bytes) {
                    const uint64_t per_group_cap =
                        eff_free / std::max<size_t>(groups_.size() - g, 1u);
                    const uint32_t capped   = static_cast<uint32_t>(per_group_cap / gr.expert_bytes);
                    const uint32_t max_live = static_cast<uint32_t>(eff_free / gr.expert_bytes);
                    ring_slots = std::min<uint32_t>(ring_slots, std::min<uint32_t>(max_live, std::max<uint32_t>(1u, capped)));
                }
            }
            if (ring_slots > 0u) {
                uint32_t want_slots = ring_slots;
                uint64_t ring_bytes = 0u;
                ScopedTrackedAlloc ring_buf(nullptr, [this](void *&p) { free_tracked(p, q4_mem::device); });
                while (want_slots >= 1u) {
                    ring_bytes = static_cast<uint64_t>(want_slots) * gr.expert_bytes;
                    try {
                        ring_buf.ptr = alloc_tracked(static_cast<size_t>(ring_bytes), q4_mem::device);
                        if (ring_buf.ptr != nullptr) break;
                        if (want_slots == 1u) {
                            throw std::runtime_error("ExpertPool: failed to allocate disk-staging ring");
                        }
                    } catch (...) {
                        if (want_slots == 1u) throw;
                    }
                    want_slots = std::max<uint32_t>(1u, want_slots / 2u);
                }
                std::vector<int32_t>  ring_owner(want_slots, -1);
                std::vector<uint64_t> ring_gen(want_slots, 0ull);
                gr.disk_ring_ptr    = ring_buf.release();
                gr.disk_ring_slots  = want_slots;
                gr.disk_ring_bytes  = ring_bytes;
                gr.disk_ring_owner.swap(ring_owner);
                gr.disk_ring_slot_gen.swap(ring_gen);
                gr.disk_ring_cursor = 0;
            }
        }
    }

    ops.sync(launch);
    // Pre-allocate a small control-plane selection mask buffer for bounded multi-wave disk staging
    // whenever any group has active Disk staging capacity so runtime prefill at mem_free == reserve needs zero allocs (#2524).
    if (policy_.stats().disk_experts > 0u) {
        bool has_disk_stage_cap = (dma_stage_vram_[0] != nullptr);
        for (const auto &gr : groups_) {
            if (gr.disk_ring_slots > 0u) {
                has_disk_stage_cap = true;
                break;
            }
        }
        if (has_disk_stage_cap) {
            (void) ensure_disk_sel_buffers_locked(ops, 32768u * sizeof(int32_t));
        }
    }
    if (allow_pageable_ram_ && !win_hip_pageable && !has_ram_cap_) {
        account_pageable_ram_tier_locked();
    }
    finalized_       = true;
    invalidate_access_cache_locked();
    fguard.committed = true;
    {
        uint64_t live_chunk_vram = 0u;
        for (const auto &ch : chunks_) {
            if (ch.ptr != nullptr && ch.kind == q4_mem::device) {
                live_chunk_vram = add_sat(live_chunk_vram, ch.bytes);
            }
        }
        vram_budget_.expert_vram_allocated = live_chunk_vram;
    }
    if (const char *st = std::getenv("MAYA_Q4_W31A_STATS"); st && (st[0] == '1' || st[0] == '2')) {
        const auto &ps = policy_.stats();
        uint64_t total_ring_b = 0;
        for (const auto &gr : groups_) total_ring_b += gr.disk_ring_bytes;
        std::fprintf(stderr,
                     "w31a_pool: dev=%d integrated=%d mem_total=%.1fGiB mem_free=%.1fGiB "
                     "vram_budget=%.1fGiB ext_reserve=%.1fGiB ram_budget=%.1fGiB groups=%zu "
                     "experts=%llu/%llu/%llu (vram=%.1fMiB ram=%.1fMiB disk=%.1fMiB ring=%.1fMiB)\n",
                     dev, di.integrated ? 1 : 0,
                     static_cast<double>(di.mem_total) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(di.mem_free) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(vram_budget) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(vram_budget_.effective_reserve_bytes) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(eff_ram_budget) / (1024.0 * 1024.0 * 1024.0),
                     groups_.size(),
                     static_cast<unsigned long long>(ps.vram_experts),
                     static_cast<unsigned long long>(ps.ram_experts),
                     static_cast<unsigned long long>(ps.disk_experts),
                     static_cast<double>(ps.vram_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(ps.ram_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(ps.disk_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(total_ring_b) / (1024.0 * 1024.0));
        dump_placement_stats_locked("init", st[0] == '2');
    }
    // Keep a persistent GGUF mmap lease whenever disk or RAM experts (or zero-RAM cap) may still
    // require source mmap access; otherwise allow lease-safe unmap once cold upload finishes.
    if (source_file != nullptr &&
        (policy_.stats().disk_experts > 0u || policy_.stats().ram_experts > 0u ||
         (has_ram_cap_ && ram_cap_bytes_ == 0u))) {
        persistent_mmap_lease_ = std::move(upload_lease);
    } else {
        persistent_mmap_lease_.reset();
    }
}

void ExpertPool::dump_placement_stats_locked(const char *tag, bool dump_groups) const noexcept {
    try {
        auto fnv_mix = [](uint64_t &h, uint64_t v) noexcept {
            for (int b = 0; b < 8; ++b) {
                h ^= (v >> (b * 8)) & 0xFFull;
                h *= 1099511628211ull;
            }
        };
        uint64_t vram_id_hash   = 14695981039346656037ull;
        uint64_t full_slot_hash = 14695981039346656037ull;
        uint64_t vram_n         = 0;
        uint64_t ram_n          = 0;
        uint64_t disk_n         = 0;
        for (uint32_t g = 0; g < static_cast<uint32_t>(groups_.size()); ++g) {
            const uint32_t ne = groups_[g].n_expert;
            fnv_mix(vram_id_hash, g);
            fnv_mix(vram_id_hash, ne);
            fnv_mix(full_slot_hash, g);
            fnv_mix(full_slot_hash, ne);
            uint32_t g_vram = 0;
            for (uint32_t e = 0; e < ne; ++e) {
                const ExpertTier t = policy_.tier(g, e);
                const int32_t    s = policy_.slot(g, e);
                fnv_mix(full_slot_hash, (static_cast<uint64_t>(static_cast<uint8_t>(t)) << 32) |
                                        static_cast<uint32_t>(s));
                if (t == ExpertTier::Vram) {
                    ++vram_n;
                    ++g_vram;
                    fnv_mix(vram_id_hash, (static_cast<uint64_t>(e) << 32) | static_cast<uint32_t>(s));
                } else if (t == ExpertTier::Ram) {
                    ++ram_n;
                } else if (t == ExpertTier::Disk) {
                    ++disk_n;
                }
            }
            if (dump_groups) {
                std::fprintf(stderr, "w31a_group_%s: g=%u ne=%u vram=%u slots=",
                             tag ? tag : "", g, ne, g_vram);
                bool first = true;
                for (uint32_t e = 0; e < ne; ++e) {
                    if (policy_.tier(g, e) == ExpertTier::Vram) {
                        std::fprintf(stderr, "%s%u:%d", first ? "" : ",", e, policy_.slot(g, e));
                        first = false;
                    }
                }
                std::fprintf(stderr, "\n");
            }
        }
        std::fprintf(stderr,
                     "w31a_placement_%s: groups=%zu vram=%llu ram=%llu disk=%llu "
                     "vram_id_hash=%016llx full_slot_hash=%016llx\n",
                     tag ? tag : "", groups_.size(),
                     static_cast<unsigned long long>(vram_n),
                     static_cast<unsigned long long>(ram_n),
                     static_cast<unsigned long long>(disk_n),
                     static_cast<unsigned long long>(vram_id_hash),
                     static_cast<unsigned long long>(full_slot_hash));
    } catch (...) {
    }
}

void ExpertPool::dump_placement_stats(const char *tag, bool dump_groups) const noexcept {
    try {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        if (!finalized_) return;
        dump_placement_stats_locked(tag, dump_groups);
    } catch (...) {
    }
}

const q4_wdesc &ExpertPool::wdesc(uint32_t group, uint32_t tensor_idx) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    throw_if_poisoned();
    ensure_not_quarantined_locked(static_cast<int32_t>(group));
    return groups_.at(group).tensors.at(tensor_idx).wdesc;
}

const q4_wdesc &ExpertPool::wdesc_vram_only(uint32_t group, uint32_t tensor_idx) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    throw_if_poisoned();
    ensure_not_quarantined_locked(static_cast<int32_t>(group));
    const auto &tr = groups_.at(group).tensors.at(tensor_idx);
    return (tr.d_vram_ptr_table != nullptr) ? tr.wdesc_vram : tr.wdesc;
}

const q4_wdesc &ExpertPool::wdesc_gpu_visible(uint32_t group, uint32_t tensor_idx) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    throw_if_poisoned();
    ensure_not_quarantined_locked(static_cast<int32_t>(group));
    const auto &tr = groups_.at(group).tensors.at(tensor_idx);
    if (tr.d_gpu_visible_ptr_table != nullptr) return tr.wdesc_gpu_visible;
    if (!integrated_ && tr.d_vram_ptr_table != nullptr) return tr.wdesc_vram;
    return tr.wdesc;
}

const ExpertPool::TensorSpec &ExpertPool::tensor_spec(uint32_t group, uint32_t tensor_idx) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return groups_.at(group).tensors.at(tensor_idx).spec;
}

const uint8_t *ExpertPool::ram_host_ptr(uint32_t group, uint32_t tensor_idx, uint32_t expert) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!finalized_ || is_quarantined_locked() || group >= groups_.size() ||
        tensor_idx >= groups_[group].tensors.size()) {
        return nullptr;
    }
    if (policy_.tier(group, expert) != ExpertTier::Ram) {
        return nullptr;
    }
    const auto &gr = groups_[group];
    const int32_t s = policy_.slot(group, expert);
    if (s < 0 || static_cast<size_t>(s) >= gr.ram_slot_ptrs.size() ||
        gr.ram_slot_ptrs[static_cast<size_t>(s)] == nullptr) {
        return nullptr;
    }
    const auto &tr = gr.tensors[tensor_idx];
    if (expert >= tr.h_ptrs.size()) return nullptr;
    return tr.h_ptrs[expert];
}

bool ExpertPool::is_vram_resident(uint32_t group, uint32_t expert) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return policy_.tier(group, expert) == ExpertTier::Vram;
}

bool ExpertPool::vram_only_tensor_present(uint32_t group, uint32_t tensor_idx, uint32_t expert) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!finalized_ || group >= groups_.size()) return false;
    const auto &gr = groups_[group];
    if (tensor_idx >= gr.tensors.size() || expert >= gr.n_expert) return false;
    const auto &tr = gr.tensors[tensor_idx];
    if (tr.contiguous_vram) {
        return tr.wdesc.data != nullptr;
    }
    return tr.d_vram_ptr_table != nullptr && expert < tr.d_vram_ptrs.size() && tr.d_vram_ptrs[expert] != nullptr;
}

const uint8_t *ExpertPool::expected_vram_only_ptr(uint32_t group, uint32_t tensor_idx, uint32_t expert) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!finalized_ || group >= groups_.size()) return nullptr;
    const auto &gr = groups_[group];
    if (tensor_idx >= gr.tensors.size() || expert >= gr.n_expert) return nullptr;
    if (policy_.tier(group, expert) != ExpertTier::Vram) return nullptr;
    const auto &tr = gr.tensors[tensor_idx];
    if (tr.contiguous_vram) {
        return (tr.wdesc.data != nullptr)
                   ? (tr.wdesc.data + static_cast<uint64_t>(expert) * tr.wdesc.expert_stride)
                   : nullptr;
    }
    const int32_t vslot = policy_.slot(group, expert);
    if (vslot < 0 || static_cast<uint32_t>(vslot) >= gr.vram_slot_ptrs.size()) return nullptr;
    const uint8_t *base = gr.vram_slot_ptrs[static_cast<uint32_t>(vslot)];
    if (base == nullptr) return nullptr;
    uint64_t off = 0ull;
    for (uint32_t ti = 0; ti < tensor_idx; ++ti) {
        off += gr.tensors[ti].spec.aligned_bytes;
    }
    return base + off;
}

const uint8_t *ExpertPool::expected_gpu_visible_ptr(uint32_t group, uint32_t tensor_idx, uint32_t expert) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!finalized_ || group >= groups_.size()) return nullptr;
    const auto &gr = groups_[group];
    if (tensor_idx >= gr.tensors.size() || expert >= gr.n_expert) return nullptr;
    const ExpertTier tier = policy_.tier(group, expert);
    if (tier == ExpertTier::Unowned) return nullptr;
    if (!integrated_ && tier == ExpertTier::Ram) return nullptr;
    const auto &tr = gr.tensors[tensor_idx];
    if (tr.contiguous_vram) {
        return (tr.wdesc.data != nullptr)
                   ? (tr.wdesc.data + static_cast<uint64_t>(expert) * tr.wdesc.expert_stride)
                   : nullptr;
    }
    uint64_t off = 0ull;
    for (uint32_t ti = 0; ti < tensor_idx; ++ti) {
        off += gr.tensors[ti].spec.aligned_bytes;
    }
    if (tier == ExpertTier::Vram) {
        const int32_t vslot = policy_.slot(group, expert);
        if (vslot < 0 || static_cast<uint32_t>(vslot) >= gr.vram_slot_ptrs.size() ||
            gr.vram_slot_ptrs[static_cast<uint32_t>(vslot)] == nullptr) {
            return nullptr;
        }
        return gr.vram_slot_ptrs[static_cast<uint32_t>(vslot)] + off;
    }
    if (tier == ExpertTier::Ram) {
        const int32_t rslot = policy_.slot(group, expert);
        if (rslot < 0 || static_cast<uint32_t>(rslot) >= gr.ram_slot_ptrs.size() ||
            gr.ram_slot_ptrs[static_cast<uint32_t>(rslot)] == nullptr) {
            return nullptr;
        }
        const uint8_t *dp = (static_cast<uint32_t>(rslot) < gr.ram_slot_dev_ptrs.size() &&
                             gr.ram_slot_dev_ptrs[static_cast<uint32_t>(rslot)] != nullptr)
                                ? gr.ram_slot_dev_ptrs[static_cast<uint32_t>(rslot)]
                                : gr.ram_slot_ptrs[static_cast<uint32_t>(rslot)];
        return dp + off;
    }
    if (gr.disk_ring_ptr == nullptr) return nullptr;
    for (size_t rslot = 0; rslot < gr.disk_ring_owner.size(); ++rslot) {
        if (gr.disk_ring_owner[rslot] == static_cast<int32_t>(expert)) {
            return static_cast<const uint8_t *>(gr.disk_ring_ptr) +
                   static_cast<uint64_t>(rslot) * gr.expert_bytes + off;
        }
    }
    return nullptr;
}

void ExpertPool::set_test_mutation_fault_once(MutationFaultPoint pt) {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    test_mutation_fault_ = pt;
}

bool ExpertPool::has_vram_pointers(uint32_t group, uint32_t expert) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!finalized_ || group >= groups_.size()) {
        return false;
    }
    const auto &gr = groups_[group];
    if (gr.tensors.empty() || expert >= gr.n_expert) {
        return false;
    }
    for (const auto &tr : gr.tensors) {
        if (tr.contiguous_vram) {
            if (tr.wdesc.data == nullptr) return false;
        } else {
            if (tr.d_vram_ptr_table == nullptr || expert >= tr.d_vram_ptrs.size() ||
                tr.d_vram_ptrs[expert] == nullptr) {
                return false;
            }
        }
    }
    return true;
}

bool ExpertPool::is_ram_resident(uint32_t group, uint32_t expert) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (policy_.tier(group, expert) != ExpertTier::Ram) return false;
    if (!finalized_ || group >= groups_.size()) return false;
    const auto &gr = groups_[group];
    // P0-4: Pin-failed experts have no host RAM slot and are Disk-staged (never CPU RAM lane).
    const int32_t s = policy_.slot(group, expert);
    return s >= 0 && static_cast<size_t>(s) < gr.ram_slot_ptrs.size() &&
           gr.ram_slot_ptrs[static_cast<size_t>(s)] != nullptr;
}

bool ExpertPool::is_ram_pinned(uint32_t group, uint32_t expert) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (policy_.tier(group, expert) != ExpertTier::Ram) return false;
    if (!finalized_ || group >= groups_.size()) return false;
    const auto &gr = groups_[group];
    const int32_t s = policy_.slot(group, expert);
    if (s < 0 || static_cast<size_t>(s) >= gr.ram_slot_kind.size()) return false;
    const RamStorageKind k = gr.ram_slot_kind[static_cast<size_t>(s)];
    return k == RamStorageKind::HostMapped || k == RamStorageKind::HostPinned;
}

void ExpertPool::ensure_access_cache_locked() const {
    const uint64_t pgen = policy_.residency_generation();
    if (access_cache_built_epoch_ == access_cache_epoch_ &&
        access_cache_built_policy_gen_ == pgen &&
        cached_group_all_gpu_accessible_.size() == groups_.size()) {
        return;
    }
    const size_t ng = groups_.size();
    cached_group_all_gpu_accessible_.assign(ng, 0u);
    bool all_gpu_ok = (policy_.stats().disk_experts == 0u);
    bool all_dma_ok = (policy_.stats().disk_experts == 0u);
    for (uint32_t g = 0; g < ng; ++g) {
        const auto &gr = groups_[g];
        bool g_gpu_ok = policy_.all_gpu_accessible(g) && (gr.disk_ring_ptr == nullptr);
        bool g_dma_ok = all_dma_ok;
        for (uint32_t e = 0; e < gr.n_expert; ++e) {
            if (policy_.tier(g, e) == ExpertTier::Ram) {
                const int32_t rs = policy_.slot(g, e);
                const bool has_ram_ptr =
                    (rs >= 0 && static_cast<size_t>(rs) < gr.ram_slot_ptrs.size() &&
                     gr.ram_slot_ptrs[static_cast<size_t>(rs)] != nullptr);
                if (!has_ram_ptr) {
                    g_dma_ok = false;
                    g_gpu_ok = false;
                } else if (g_gpu_ok &&
                           (static_cast<size_t>(rs) >= gr.ram_slot_dev_ptrs.size() ||
                            gr.ram_slot_dev_ptrs[static_cast<size_t>(rs)] == nullptr)) {
                    g_gpu_ok = false;
                }
            }
        }
        if (g_gpu_ok && !gr.tensors.empty()) {
            const auto &t0 = gr.tensors[0];
            for (uint32_t e = 0; e < gr.n_expert; ++e) {
                if (!gr.owns_expert(e)) continue;
                if (e >= t0.d_ptrs.size() || t0.d_ptrs[e] == nullptr) {
                    g_gpu_ok = false;
                    break;
                }
            }
        }
        cached_group_all_gpu_accessible_[g] = g_gpu_ok ? 1u : 0u;
        if (!g_gpu_ok) all_gpu_ok = false;
        if (!g_dma_ok) all_dma_ok = false;
    }
    cached_all_gpu_accessible_all_ = all_gpu_ok;
    cached_can_dma_stage_ram_      = all_dma_ok;
    access_cache_built_epoch_      = access_cache_epoch_;
    access_cache_built_policy_gen_ = pgen;
}

bool ExpertPool::all_gpu_accessible(uint32_t group) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!finalized_ || is_quarantined_locked() || group >= groups_.size()) {
        return false;
    }
    ensure_access_cache_locked();
    return cached_group_all_gpu_accessible_[group] != 0u;
}

bool ExpertPool::all_vram_resident() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return finalized_ && !is_quarantined_locked() && policy_.stats().ram_experts == 0 &&
           policy_.stats().disk_experts == 0;
}

bool ExpertPool::all_vram(uint32_t group) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return finalized_ && !is_quarantined_locked() && group < groups_.size() && policy_.all_vram(group);
}

void ExpertPool::classify_selection(uint32_t group, const int32_t *sel, size_t count,
                                    uint8_t *cpu_lane_mask,
                                    uint64_t &vram_hits_out, uint64_t &ram_hits_out,
                                    uint64_t &disk_hits_out) const {
    vram_hits_out = 0u;
    ram_hits_out  = 0u;
    disk_hits_out = 0u;
    if (cpu_lane_mask != nullptr && count > 0u) {
        std::memset(cpu_lane_mask, 0, count);
    }
    if (!sel || count == 0u) return;
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!finalized_ || group >= groups_.size()) return;
    const auto &gr = groups_[group];
    for (size_t i = 0; i < count; ++i) {
        const int32_t ei = sel[i];
        if (ei < 0 || static_cast<uint32_t>(ei) >= gr.n_expert) continue;
        const uint32_t   e = static_cast<uint32_t>(ei);
        const ExpertTier t = policy_.tier(group, e);
        if (t == ExpertTier::Unowned) continue;
        if (t == ExpertTier::Vram) {
            ++vram_hits_out;
        } else if (t == ExpertTier::Ram) {
            ++ram_hits_out;
            if (cpu_lane_mask != nullptr) {
                const int32_t s = policy_.slot(group, e);
                if (s >= 0 && static_cast<size_t>(s) < gr.ram_slot_ptrs.size() &&
                    gr.ram_slot_ptrs[static_cast<size_t>(s)] != nullptr) {
                    cpu_lane_mask[i] = 1u;
                }
            }
        } else {
            ++disk_hits_out;
        }
    }
}

void ExpertPool::record_lookup_summary(uint64_t vram_hits, uint64_t ram_hits, uint64_t disk_hits) noexcept {
    if (vram_hits) extra_vram_hits_.fetch_add(vram_hits, std::memory_order_relaxed);
    if (ram_hits)  extra_ram_hits_.fetch_add(ram_hits, std::memory_order_relaxed);
    if (disk_hits) extra_disk_hits_.fetch_add(disk_hits, std::memory_order_relaxed);
}

void ExpertPool::note_selection_lookups(uint32_t group, const int32_t *sel, size_t count) noexcept {
    if (!sel || count == 0u) return;
    uint64_t vh = 0u, rh = 0u, dh = 0u;
    try {
        classify_selection(group, sel, count, nullptr, vh, rh, dh);
    } catch (...) {
        return;
    }
    record_lookup_summary(vh, rh, dh);
}

bool ExpertPool::all_gpu_accessible_all() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!finalized_ || is_quarantined_locked() || policy_.stats().disk_experts != 0) return false;
    ensure_access_cache_locked();
    return cached_all_gpu_accessible_all_;
}

bool ExpertPool::has_ram_experts(uint32_t group) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return finalized_ && group < groups_.size() && policy_.has_ram_experts(group) &&
           !groups_[group].ram_slot_ptrs.empty();
}

bool ExpertPool::has_ram_experts_any() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!finalized_ || policy_.stats().ram_experts == 0) return false;
    for (const auto &gr : groups_) {
        if (!gr.ram_slot_ptrs.empty()) return true;
    }
    return false;
}

bool ExpertPool::has_disk_experts_any() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return finalized_ && policy_.stats().disk_experts > 0;
}

bool ExpertPool::can_dma_stage_ram() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!finalized_ || integrated_ || dma_stage_disabled_.load(std::memory_order_acquire) ||
        is_quarantined_locked() || policy_.stats().disk_experts > 0) {
        return false;
    }
    ensure_access_cache_locked();
    return cached_can_dma_stage_ram_;
}

uint32_t ExpertPool::group_n_expert(uint32_t group) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return group < groups_.size() ? groups_[group].n_expert : 0u;
}

uint64_t ExpertPool::dma_stage_bank_generation() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return dma_stage_bank_gen_;
}

uint64_t ExpertPool::dma_stage_hit_count() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return dma_stage_hits_;
}

uint64_t ExpertPool::dma_stage_miss_count() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return dma_stage_misses_;
}

uint64_t ExpertPool::dma_stage_bank_bytes() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return dma_stage_bank_bytes_;
}

size_t ExpertPool::tracked_chunk_slots() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return chunks_.size();
}

size_t ExpertPool::quarantined_retained_count() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return quarantined_allocs_.size() + deferred_allocs_.size() + quarantined_host_bufs_.size() +
           quarantined_ptr_bufs_.size();
}

void ExpertPool::retain_undrained_alloc_locked(void *&p, uint64_t bytes, q4_mem kind, bool pageable) noexcept {
    if (p == nullptr) return;
    void *raw = p;
    p         = nullptr;
    if (!pageable) {
        // Non-pageable ops_ allocations go into pre-reserved deferred_allocs_ so release() /
        // adopt_deferred_release / ~ExpertPool() retain_unadopted_release reclaim them with callbacks.
        try {
            deferred_allocs_.push_back(DeferredAlloc{raw, kind});
            if (live_tracked_allocs_ > 0u) --live_tracked_allocs_;
            return;
        } catch (...) {
        }
    }
    try {
        quarantined_allocs_.push_back(RetainedUndrainedAlloc{raw, bytes, kind, pageable});
    } catch (...) {
        // Under extreme host OOM, intentionally keep raw un-freed rather than causing DMA UAF or std::terminate.
    }
}

void ExpertPool::retain_undrained_chunk_locked(int32_t cid) noexcept {
    if (cid < 0 || static_cast<size_t>(cid) >= chunks_.size()) return;
    auto &ch = chunks_[static_cast<size_t>(cid)];
    if (ch.ptr == nullptr) return;
    void          *raw      = ch.ptr;
    const uint64_t b        = ch.bytes;
    const q4_mem   k        = ch.kind;
    const bool     pageable = ch.pageable;
    ch.ptr                  = nullptr;
    ch.bytes                = 0;
    ch.live_refs            = 0;
    retain_undrained_alloc_locked(raw, b, k, pageable);
}

void ExpertPool::retain_undrained_host_buf_locked(std::vector<uint8_t> &&buf) noexcept {
    if (buf.empty()) return;
    try {
        quarantined_host_bufs_.push_back(std::move(buf));
    } catch (...) {
        // Detach onto heap rather than freeing active DMA target on stack unwind.
        try {
            auto *leaked = new std::vector<uint8_t>(std::move(buf));
            (void) leaked;
        } catch (...) {
        }
    }
}

void ExpertPool::retain_undrained_ptr_buf_locked(std::vector<const uint8_t *> &&buf) noexcept {
    if (buf.empty()) return;
    try {
        quarantined_ptr_bufs_.push_back(std::move(buf));
    } catch (...) {
        try {
            auto *leaked = new std::vector<const uint8_t *>(std::move(buf));
            (void) leaked;
        } catch (...) {
        }
    }
}

uint64_t ExpertPool::effective_bank_reserve_locked(uint64_t local_reserve) const noexcept {
    const uint64_t protected_floor =
        ext_reserve_.explicit_driver_margin
            ? vram_budget_.effective_reserve_bytes
            : sub_sat(vram_budget_.effective_reserve_bytes, vram_budget_.driver_margin_bytes);
    const uint64_t budget_floor =
        vram_budget_override_used_ ? protected_floor : vram_budget_.effective_reserve_bytes;
    return std::max(local_reserve, budget_floor);
}

uint64_t ExpertPool::pinned_ram_bytes_allocated() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return pinned_ram_bytes_;
}

uint64_t ExpertPool::pinned_ram_bytes_peak() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return pinned_ram_peak_bytes_;
}

uint64_t ExpertPool::pageable_ram_bytes_allocated() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return pageable_ram_bytes_;
}

uint64_t ExpertPool::usable_ram_budget_bytes() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return usable_ram_budget_bytes_;
}

uint64_t ExpertPool::pin_budget_bytes() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return pin_budget_bytes_;
}

uint64_t ExpertPool::compute_usable_ram_budget(const q4::os::memory_info &mi, bool honor_wsl2_cap) noexcept {
    // Decouple usable pageable host RAM (ram_avail - bounded OS safety margin) from the stricter
    // OS locked/pinned cap (which reserves max(4 GiB, total/8), e.g. 16 GiB on 128 GiB PCs ->
    // 85.6 GB pin cap on 127 GB Windows 11, causing false SSD spill in #2465 @DarkSkar).
    uint64_t usable_ram_cap = q4::os::ram_tier_budget_for(mi, honor_wsl2_cap).bytes;
    if (mi.ram_total > 0u) {
        const uint64_t total_ram = (mi.cgroup_limit > 0u) ? std::min(mi.ram_total, mi.cgroup_limit) : mi.ram_total;
        uint64_t       avail_ram = mi.ram_available_known ? mi.ram_available : mi.ram_total;
        if (mi.cgroup_limit > 0u) {
            const uint64_t cg_free = sub_sat(mi.cgroup_limit, mi.cgroup_used);
            avail_ram              = std::min(avail_ram, cg_free);
        }
        const uint64_t os_safety_margin = std::min<uint64_t>(4ull << 30, total_ram / 8u);
        uint64_t       u                = sub_sat(avail_ram, os_safety_margin);
        if (mi.commit.known && mi.commit.enforced) {
            const uint64_t commit_margin = 2ull << 30;
            const uint64_t commit_room   = sub_sat(mi.commit.available, commit_margin);
            u                            = std::min(u, commit_room);
        }
        u -= (u % (1ull << 20));
        usable_ram_cap = std::max(usable_ram_cap, u);
    }
    return usable_ram_cap;
}

size_t ExpertPool::in_flight_async_swaps() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return async_flights_.size();
}

bool ExpertPool::ensure_dma_stage_vram_banks_locked(q4_dev_ops &ops, size_t min_sel_bytes, size_t min_ptr_bytes,
                                                    bool pre_reserve_mode) {
    if (dma_stage_vram_[0] != nullptr) return true;
    if (!finalized_ || integrated_ || dma_stage_disabled_.load(std::memory_order_acquire) ||
        dma_stage_quarantined_.load(std::memory_order_acquire)) {
        return false;
    }
    uint64_t max_eb              = 0;
    uint32_t n_ram_groups        = 0;
    uint64_t single_ram_bytes    = 0;
    uint64_t max_group_ptr_bytes = static_cast<uint64_t>(min_ptr_bytes);
    for (const auto &g_it : groups_) {
        if (g_it.expert_bytes > max_eb) max_eb = g_it.expert_bytes;
        const uint64_t gp = static_cast<uint64_t>(g_it.tensors.size()) *
                            static_cast<uint64_t>(g_it.n_expert) * sizeof(const uint8_t *);
        if (gp > max_group_ptr_bytes) max_group_ptr_bytes = gp;
        if (!g_it.ram_slot_ptrs.empty()) {
            ++n_ram_groups;
            single_ram_bytes = static_cast<uint64_t>(g_it.n_expert) * g_it.expert_bytes;
        }
    }
    if (max_eb == 0u || n_ram_groups == 0u) return false;
    const q4_dev_info di       = ops.info(dev_);
    const bool single_ram_group = (n_ram_groups == 1u);
    const uint64_t local_reserve = single_ram_group
                                       ? ((di.mem_free < (512ull << 20)) ? (32ull << 20) : (160ull << 20))
                                       : ((di.mem_free < (1536ull << 20)) ? (256ull << 20) : (128ull << 20));
    const uint64_t reserve   = effective_bank_reserve_locked(local_reserve);
    const uint64_t aux_init  = static_cast<uint64_t>(kDmaBanks) * align_up(max_group_ptr_bytes) +
                               static_cast<uint64_t>(kDmaBanks + 1u) * align_up(static_cast<uint64_t>(min_sel_bytes));
    const uint64_t raw_avail = (di.mem_free > reserve) ? (di.mem_free - reserve) : 0ull;
    const uint64_t page_pad  = (raw_avail >= (32ull << 20)) ? (8ull << 20) : 0ull;
    const uint64_t aux_pad   = add_sat(aux_init, page_pad);
    uint64_t avail           = (raw_avail > aux_pad) ? (raw_avail - aux_pad) : 0ull;
    if (device_ledger_remaining_fn_) {
        const uint64_t ledger_rem = device_ledger_remaining_fn_();
        if (ledger_rem != UINT64_MAX) {
            constexpr uint64_t kLedgerSafetyMargin = 96ull << 20;
            const uint64_t ledger_raw   = sub_sat(ledger_rem, kLedgerSafetyMargin);
            const uint64_t ledger_avail = sub_sat(ledger_raw, aux_pad);
            avail = std::min(avail, ledger_avail);
        }
    }
    // Size multi-RAM-group banks cleanly so prefill overlaps PCIe H2D DMA behind VRAM compute
    // without saturating staging banks early. On >=24 GiB discrete CUDA GPUs (e.g. V100 32 GiB),
    // 160 MiB/bank (320 MiB total = ~44-48 GLM-5.3 experts) keeps the Copy Engine continuously busy
    // throughout the ~34 ms VRAM MoE window while cutting per-layer wave launches ~2.5x.
    uint64_t want = (di.mem_free < (1024ull << 20)) ? (48ull << 20) : (64ull << 20);
    if (!single_ram_group && di.backend == "cuda" && !di.integrated && di.mem_total >= (24ull << 30) &&
        avail >= (320ull << 20)) {
        want = 160ull << 20;
    } else if (!single_ram_group && !pre_reserve_mode && di.mem_free >= (1536ull << 20)) {
        want = (di.mem_free >= (3072ull << 20)) ? (96ull << 20) : (64ull << 20);
    }
    if (const char *env_mb = std::getenv("MAYA_Q4_DMA_BANK_MIB"); env_mb && env_mb[0]) {
        const long long mb = std::atoll(env_mb);
        if (mb >= 16 && mb <= 512) {
            want = static_cast<uint64_t>(mb) << 20;
        }
    }
    if (di.backend == "sycl" && !di.integrated) {
        if (di.mem_free >= (1024ull << 20)) {
            want = std::max<uint64_t>(want, 96ull << 20);
        } else if (di.mem_free >= (500ull << 20)) {
            want = std::max<uint64_t>(want, 64ull << 20);
        }
    }
    if (single_ram_group && avail > (64ull << 20)) {
        const uint64_t single_cap = (di.mem_free < (1536ull << 20)) ? (112ull << 20) : (256ull << 20);
        want = std::min<uint64_t>(single_cap, avail / 2ull);
        if (single_ram_bytes > 0u) {
            const uint64_t half_layer = (single_ram_bytes + 1ull) / 2ull;
            if (half_layer < want) want = half_layer;
        }
    }
    if (want * 2ull > avail) want = avail / 2ull;
    want = (want / kAlign) * kAlign;
    if (want < max_eb * 2ull) {
        if (!pre_reserve_mode) {
            dma_stage_disabled_.store(true, std::memory_order_release);
            if (const char *st = std::getenv("MAYA_Q4_W31A_STATS"); st && std::atoi(st) != 0) {
                std::fprintf(stderr, "w31a_dma_stage: dev=%d DISABLED free=%.1fMiB want=%.1fMiB max_eb=%.1fMiB\n",
                             dev_, static_cast<double>(di.mem_free) / (1024.0 * 1024.0),
                             static_cast<double>(want) / (1024.0 * 1024.0),
                             static_cast<double>(max_eb) / (1024.0 * 1024.0));
            }
        }
        return false;
    }
    ScopedTrackedAlloc nb0(nullptr, [this](void *&p) { free_tracked(p, q4_mem::device); });
    ScopedTrackedAlloc nb1(nullptr, [this](void *&p) { free_tracked(p, q4_mem::device); });
    try {
        nb0.ptr = alloc_tracked(static_cast<size_t>(want), q4_mem::device);
        nb1.ptr = alloc_tracked(static_cast<size_t>(want), q4_mem::device);
        if (!nb0.ptr || !nb1.ptr) {
            dma_stage_bank_bytes_ = 0;
            if (!pre_reserve_mode) dma_stage_disabled_.store(true, std::memory_order_release);
            return false;
        }
        dma_stage_vram_[0]    = nb0.release();
        dma_stage_vram_[1]    = nb1.release();
        dma_stage_bank_bytes_ = want;
        ++dma_stage_bank_gen_;
        invalidate_dma_stage_cache_locked();
        if (const char *st = std::getenv("MAYA_Q4_W31A_STATS"); st && std::atoi(st) != 0) {
            std::fprintf(stderr,
                         "w31a_dma_stage: dev=%d %sbank=%.1fMiB (2x=%.1fMiB) free_before=%.1fMiB single_ram=%d\n",
                         dev_, pre_reserve_mode ? "pre_reserve " : "",
                         static_cast<double>(want) / (1024.0 * 1024.0),
                         static_cast<double>(want * 2ull) / (1024.0 * 1024.0),
                         static_cast<double>(di.mem_free) / (1024.0 * 1024.0),
                         single_ram_group ? 1 : 0);
        }
        return true;
    } catch (...) {
        dma_stage_bank_bytes_ = 0;
        if (!pre_reserve_mode) dma_stage_disabled_.store(true, std::memory_order_release);
        return false;
    }
}

bool ExpertPool::ensure_dma_host_stage_locked(q4_dev_ops &ops, size_t need_bank_bytes) {
    (void) ops;
    if (need_bank_bytes == 0u) return false;
    if (dma_host_stage_[0] != nullptr && dma_host_stage_[1] != nullptr &&
        dma_host_stage_bytes_ >= static_cast<uint64_t>(need_bank_bytes)) {
        return true;
    }
    ScopedTrackedAlloc nh0(try_alloc_aux_pinned_locked(need_bank_bytes),
                           [this](void *&p) { free_tracked(p, q4_mem::host_pinned); });
    if (!nh0.ptr) return false;
    ScopedTrackedAlloc nh1(try_alloc_aux_pinned_locked(need_bank_bytes),
                           [this](void *&p) { free_tracked(p, q4_mem::host_pinned); });
    if (!nh1.ptr) return false;
    void *old0 = dma_host_stage_[0];
    void *old1 = dma_host_stage_[1];
    dma_host_stage_[0]    = nh0.release();
    dma_host_stage_[1]    = nh1.release();
    dma_host_stage_bytes_ = static_cast<uint64_t>(need_bank_bytes);
    if (old0) free_tracked(old0, q4_mem::host_pinned);
    if (old1) free_tracked(old1, q4_mem::host_pinned);
    return true;
}

bool ExpertPool::pre_reserve_dma_stage_banks(q4_dev_ops &ops, const q4_launch &launch) {
    (void) launch;
    ScopedDmaLease              dlk(this, dma_lease_mtx_);
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!finalized_ || integrated_ || is_quarantined_locked() || policy_.stats().ram_experts == 0u) {
        return false;
    }
    constexpr size_t kMinSelBytes = 4096u * sizeof(int32_t);
    const bool ok = ensure_dma_stage_vram_banks_locked(ops, kMinSelBytes, 0u, /*pre_reserve_mode=*/true);
    // Pre-warm async swap spare slabs for each distinct RAM-group expert_bytes at model load
    // so lazy cudaHostRegister / NUMA-touch never inserts ~35 ms stalls mid-prefill.
    const char *lru_env  = std::getenv("MAYA_Q4_DMA_EXPERT_LRU");
    const char *swap_env = std::getenv("MAYA_Q4_LIVE_EXPERT_SWAPS");
    const bool swaps_on =
        !(lru_env && (std::strcmp(lru_env, "0") == 0 || std::strcmp(lru_env, "off") == 0)) &&
        !(swap_env && (std::strcmp(swap_env, "0") == 0 || std::strcmp(swap_env, "off") == 0));
    if (swaps_on) {
        size_t max_tbl_bytes = 0u;
        std::vector<uint64_t> seen_eb;
        for (const auto &g_it : groups_) {
            if (g_it.vram_slot_ptrs.empty() || g_it.ram_slot_ptrs.empty() || g_it.expert_bytes == 0u) continue;
            const size_t tb = g_it.tensors.size() * static_cast<size_t>(g_it.n_expert) * sizeof(const uint8_t *);
            if (tb > max_tbl_bytes) max_tbl_bytes = tb;
            const uint64_t eb = align_up(g_it.expert_bytes);
            if (std::find(seen_eb.begin(), seen_eb.end(), eb) == seen_eb.end()) {
                seen_eb.push_back(eb);
            }
        }
        if (max_tbl_bytes > 0u) {
            for (uint64_t eb : seen_eb) {
                (void) ensure_async_swap_resources_locked(ops, eb, max_tbl_bytes);
            }
        }
    }
    return ok;
}

bool ExpertPool::needs_source_mmap() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (groups_.empty()) return false;
    return !finalized_ || policy_.stats().disk_experts > 0 || policy_.stats().ram_experts > 0;
}

uint64_t ExpertPool::device_swap_fences(int dev) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    auto it = per_device_fences_.find(dev);
    return it != per_device_fences_.end() ? it->second : 0ull;
}

void ExpertPool::set_device_ledger_remaining_hook(DeviceLedgerRemainingFn fn) {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    device_ledger_remaining_fn_ = std::move(fn);
}

ExpertPool::RamSpillSummary ExpertPool::ram_spill_summary(uint32_t k_used) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    RamSpillSummary out{};
    if (!finalized_) return out;
    out.total_experts = policy_.stats().total_experts;
    out.ram_experts   = policy_.stats().ram_experts;
    double est_bytes  = 0.0;
    for (uint32_t g = 0; g < groups_.size(); ++g) {
        const auto &gr       = groups_[g];
        const uint32_t r_cnt = policy_.group_ram_count(g);
        if (r_cnt == 0u || gr.n_expert == 0u) continue;
        ++out.n_ram_groups;
        if (k_used > 0u && gr.expert_bytes > 0ull) {
            const uint32_t eff_k = std::min(k_used, gr.n_expert);
            est_bytes += static_cast<double>(eff_k) *
                         (static_cast<double>(r_cnt) / static_cast<double>(gr.n_expert)) *
                         static_cast<double>(gr.expert_bytes);
        }
    }
    if (est_bytes > 0.0) {
        constexpr double kSafeMaxU64 = 1.8e19;
        out.est_cold_ram_bytes_per_tok =
            (est_bytes >= kSafeMaxU64) ? UINT64_MAX : static_cast<uint64_t>(est_bytes + 0.5);
    }
    return out;
}


bool ExpertPool::run_gpu_dma_staged(
    q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
    const int32_t *d_sel, size_t n_sel, uint32_t T_rows,
    const std::function<void(const int32_t *d_sel_use, const std::vector<q4_wdesc> &wdescs, bool accumulate)> &run_batch,
    bool *used_multi_bank_out, bool allow_rebalance) {
    return run_gpu_dma_split(ops, launch, group, d_sel, n_sel, T_rows, /*cpu_only_mask=*/nullptr,
                             run_batch, used_multi_bank_out, allow_rebalance);
}

bool ExpertPool::run_gpu_dma_split(
    q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
    const int32_t *d_sel, size_t n_sel, uint32_t T_rows,
    const uint8_t *cpu_only_mask,
    const std::function<void(const int32_t *d_sel_use, const std::vector<q4_wdesc> &wdescs, bool accumulate)> &run_batch,
    bool *used_multi_bank_out, bool allow_rebalance, const int32_t *h_sel_pre) {
    if (used_multi_bank_out != nullptr) *used_multi_bank_out = false;
    // Hold an exclusive staging lease from bank setup through callback execution and final
    // completion-event publication, while releasing pool_mtx_ across user callbacks.
    // Fail-fast on same-thread re-entry (P0.4).
    ScopedDmaLease               dma_lease(this, dma_lease_mtx_);
    std::unique_lock<std::mutex> lk(pool_mtx_);
    if (!finalized_ || integrated_ || dma_stage_disabled_.load(std::memory_order_acquire) ||
        dma_stage_quarantined_.load(std::memory_order_acquire) || group >= groups_.size() || !d_sel || n_sel == 0u) {
        return false;
    }
    if (corrupted_.load(std::memory_order_acquire)) {
        throw std::runtime_error("ExpertPool: pool is corrupted after failed residency mutation");
    }
    throw_if_poisoned();
    ensure_not_quarantined_locked(static_cast<int32_t>(group));
    auto invoke_batch = [&](const int32_t *sel_p, const std::vector<q4_wdesc> &wds, bool acc) {
        lk.unlock();
        try {
            run_batch(sel_p, wds, acc);
        } catch (...) {
            lk.lock();
            throw;
        }
        lk.lock();
    };
    auto &gr = groups_[group];
    // P0-4: Guard DMA-staged fast path against disk-ring or unpinned Disk-tier groups
    // (including Fast Path 3 T>=16); Disk-tier groups use run_gpu_disk_staged / prepare_disk_experts.
    if (gr.tensors.empty() || gr.expert_bytes == 0u || gr.ram_slot_ptrs.empty() ||
        gr.disk_ring_ptr != nullptr || !policy_.all_gpu_accessible(group)) {
        return false;
    }
    if (n_sel > (SIZE_MAX / sizeof(int32_t))) {
        throw std::overflow_error("ExpertPool::run_gpu_dma_staged: selection byte size overflow");
    }
    const size_t n_t = gr.tensors.size();
    if (static_cast<size_t>(gr.n_expert) > (SIZE_MAX / sizeof(const uint8_t *)) ||
        n_t > (SIZE_MAX / (static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *)))) {
        throw std::overflow_error("ExpertPool::run_gpu_dma_staged: pointer table size overflow");
    }
    const size_t sel_bytes = n_sel * sizeof(int32_t);
    const size_t ptr_bytes = n_t * static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *);

    // P1.1: Compute auxiliary device metadata bytes (2x d_ptrs + d_vram_sel + 2x d_mask_sel) so ALL
    // simultaneous VRAM allocations (banks + pointer tables + masks) are jointly budgeted against reserve.
    auto pending_aux_vram_bytes = [&]() -> uint64_t {
        uint64_t aux = 0;
        if (dma_ptrs_bytes_ < ptr_bytes) {
            aux += static_cast<uint64_t>(kDmaBanks) * align_up(ptr_bytes);
        }
        if (dma_vram_sel_bytes_ < sel_bytes) {
            aux += align_up(sel_bytes);
        }
        if (dma_mask_sel_bytes_ < sel_bytes) {
            aux += static_cast<uint64_t>(kDmaBanks) * align_up(sel_bytes);
        }
        return aux;
    };

    q4_launch l_copy = launch;
    l_copy.queue     = q4_queue_copy;

    auto quarantine_on_error = [&]() noexcept {
        bool drain_ok = true;
        try { ops.sync(l_copy); } catch (...) { drain_ok = false; }
        try { ops.sync(launch); } catch (...) { drain_ok = false; }
        for (uint32_t kb = 0; kb < kDmaBanks; ++kb) {
            if (dma_comp_ev_[kb] >= 0) {
                try { ops.event_free(dma_comp_ev_[kb]); } catch (...) { drain_ok = false; }
                dma_comp_ev_[kb] = -1;
            }
            if (dma_copy_ev_[kb] >= 0) {
                try { ops.event_free(dma_copy_ev_[kb]); } catch (...) { drain_ok = false; }
                dma_copy_ev_[kb] = -1;
            }
        }
        if (dma_stage_copy_ev_ >= 0) {
            try { ops.event_free(dma_stage_copy_ev_); } catch (...) { drain_ok = false; }
            dma_stage_copy_ev_ = -1;
        }
        invalidate_dma_stage_cache_locked();
        ++dma_stage_bank_gen_;
        if (!drain_ok) {
            dma_stage_quarantined_.store(true, std::memory_order_release);
            dma_stage_disabled_.store(true, std::memory_order_release);
            pool_quarantined_.store(true, std::memory_order_release);
        }
    };

    // Ensure any pending async promotion for this group is committed before DMA split inspects slots.
    if (!async_flights_.empty()) {
        (void) poll_async_swaps_locked(ops, launch, group, /*wait_target=*/true);
    }

    // Lazily allocate 2 VRAM staging banks (jointly bounded with metadata by live free VRAM and reserve floor).
    if (dma_stage_vram_[0] == nullptr) {
        if (!ensure_dma_stage_vram_banks_locked(ops, sel_bytes, ptr_bytes, /*pre_reserve_mode=*/false)) {
            return false;
        }
    }

    // Grow single-RAM-group staging banks safely: require simultaneous old + new bank + aux metadata
    // storage to fit above the reserve floor (P1.1), separate allocation refusal from sync failure (P0.4),
    // allocate replacements under RAII ownership, publish atomically, then retire old banks.
    if (!dma_stage_grown_ && dma_stage_vram_[0] != nullptr && dma_stage_bank_bytes_ < (160ull << 20) &&
        gr.vram_slot_ptrs.empty()) {
        uint32_t n_ram_groups = 0;
        for (const auto &g_it : groups_) {
            if (!g_it.ram_slot_ptrs.empty()) ++n_ram_groups;
        }
        if (n_ram_groups == 1u) {
            const q4_dev_info di        = ops.info(dev_);
            const uint64_t grow_reserve = effective_bank_reserve_locked(96ull << 20);
            const uint64_t aux_need     = pending_aux_vram_bytes();
            const uint64_t raw_avail    = (di.mem_free > grow_reserve) ? (di.mem_free - grow_reserve) : 0ull;
            const uint64_t grow_pad     = (raw_avail >= (32ull << 20)) ? (8ull << 20) : 0ull;
            const uint64_t aux_grow_pad = add_sat(aux_need, grow_pad);
            uint64_t live_avail         = (raw_avail > aux_grow_pad) ? (raw_avail - aux_grow_pad) : 0ull;
            if (device_ledger_remaining_fn_) {
                const uint64_t ledger_rem = device_ledger_remaining_fn_();
                if (ledger_rem != UINT64_MAX) {
                    constexpr uint64_t kLedgerSafetyMargin = 96ull << 20;
                    const uint64_t ledger_raw   = sub_sat(ledger_rem, kLedgerSafetyMargin);
                    const uint64_t ledger_avail = sub_sat(ledger_raw, aux_grow_pad);
                    live_avail = std::min(live_avail, ledger_avail);
                }
            }
            if (live_avail > (256ull << 20)) {
                const uint64_t grow_cap = (di.mem_free < (1536ull << 20)) ? (112ull << 20) : (224ull << 20);
                uint64_t want = std::min<uint64_t>(grow_cap, live_avail / 2ull);
                const uint64_t half_layer = (static_cast<uint64_t>(gr.n_expert) * gr.expert_bytes + 1ull) / 2ull;
                if (half_layer > 0u && half_layer < want) want = half_layer;
                want = (want / kAlign) * kAlign;
                if (want > dma_stage_bank_bytes_ + gr.expert_bytes * 4ull && want * 2ull <= live_avail) {
                    dma_stage_grown_ = true;
                    ScopedTrackedAlloc nb0(nullptr, [this](void *&p) { free_tracked(p, q4_mem::device); });
                    ScopedTrackedAlloc nb1(nullptr, [this](void *&p) { free_tracked(p, q4_mem::device); });
                    bool alloc_ok = false;
                    try {
                        nb0.ptr = alloc_tracked(static_cast<size_t>(want), q4_mem::device);
                        nb1.ptr = alloc_tracked(static_cast<size_t>(want), q4_mem::device);
                        alloc_ok = true;
                    } catch (...) {
                        // Allocation refusal only: old banks remain untouched and valid; nb0/nb1 freed by RAII.
                    }
                    if (alloc_ok) {
                        try {
                            ops.sync(launch);
                            ops.sync(l_copy);
                        } catch (...) {
                            // P0.4: Deferred completion failure MUST NOT be swallowed as an allocation miss!
                            quarantine_on_error();
                            throw;
                        }
                        for (uint32_t kb = 0; kb < kDmaBanks; ++kb) {
                            if (dma_comp_ev_[kb] >= 0) {
                                try { ops.event_free(dma_comp_ev_[kb]); } catch (...) {}
                                dma_comp_ev_[kb] = -1;
                            }
                            if (dma_copy_ev_[kb] >= 0) {
                                try { ops.event_free(dma_copy_ev_[kb]); } catch (...) {}
                                dma_copy_ev_[kb] = -1;
                            }
                        }
                        if (dma_stage_copy_ev_ >= 0) {
                            try { ops.event_free(dma_stage_copy_ev_); } catch (...) {}
                            dma_stage_copy_ev_ = -1;
                        }
                        invalidate_dma_stage_cache_locked();
                        ++dma_stage_bank_gen_;
                        const uint64_t prev_want = dma_stage_bank_bytes_;
                        void *old0               = dma_stage_vram_[0];
                        void *old1               = dma_stage_vram_[1];
                        dma_stage_vram_[0]       = nb0.release();
                        dma_stage_vram_[1]       = nb1.release();
                        dma_stage_bank_bytes_    = want;
                        free_tracked(old0, q4_mem::device);
                        free_tracked(old1, q4_mem::device);
                        if (const char *st = std::getenv("MAYA_Q4_W31A_STATS"); st && std::atoi(st) != 0) {
                            std::fprintf(stderr, "w31a_dma_stage: dev=%d GREW bank=%.1fMiB -> %.1fMiB (slots=%u)\n",
                                         dev_, static_cast<double>(prev_want) / (1024.0 * 1024.0),
                                         static_cast<double>(want) / (1024.0 * 1024.0),
                                         static_cast<unsigned>(2u * (want / gr.expert_bytes)));
                        }
                    }
                }
            }
        }
    }

    const uint32_t bank_cap = static_cast<uint32_t>(dma_stage_bank_bytes_ / gr.expert_bytes);
    if (bank_cap == 0u) return false;

    if (dma_h_sel_ == nullptr || dma_h_sel_bytes_ < sel_bytes) {
        ScopedTrackedAlloc np(try_alloc_aux_pinned_locked(sel_bytes),
                              [this](void *&p) { free_tracked(p, q4_mem::host_pinned); });
        if (!np.ptr) return false;
        if (dma_h_sel_ != nullptr) {
            try {
                ops.sync(launch);
            } catch (...) {
                quarantine_on_error();
                throw;
            }
        }
        void *op         = dma_h_sel_;
        dma_h_sel_       = np.release();
        dma_h_sel_bytes_ = sel_bytes;
        free_tracked(op, q4_mem::host_pinned);
    }
    if (dma_ptrs_bytes_ < ptr_bytes) {
        // P1.1: Enforce effective reserve floor before simultaneous old+new device pointer table growth.
        const q4_dev_info di_p  = ops.info(dev_);
        const uint64_t    res_p = effective_bank_reserve_locked(0u);
        const uint64_t    req_p = static_cast<uint64_t>(kDmaBanks) * align_up(ptr_bytes);
        if (di_p.mem_free < res_p || (di_p.mem_free - res_p) < req_p) {
            return false;
        }
        ScopedTrackedAlloc nh[kDmaBanks] = {
            ScopedTrackedAlloc(nullptr, [this](void *&p) { free_tracked(p, q4_mem::host_pinned); }),
            ScopedTrackedAlloc(nullptr, [this](void *&p) { free_tracked(p, q4_mem::host_pinned); }),
        };
        ScopedTrackedAlloc nd[kDmaBanks] = {
            ScopedTrackedAlloc(nullptr, [this](void *&p) { free_tracked(p, q4_mem::device); }),
            ScopedTrackedAlloc(nullptr, [this](void *&p) { free_tracked(p, q4_mem::device); }),
        };
        for (uint32_t b = 0; b < kDmaBanks; ++b) {
            nh[b].ptr = try_alloc_aux_pinned_locked(ptr_bytes);
            if (!nh[b].ptr) return false;
            try {
                nd[b].ptr = alloc_tracked(ptr_bytes, q4_mem::device);
            } catch (...) {
                return false;
            }
            if (!nd[b].ptr) return false;
        }
        if (dma_h_ptrs_[0] != nullptr || dma_d_ptrs_[0] != nullptr ||
            dma_h_ptrs_[1] != nullptr || dma_d_ptrs_[1] != nullptr) {
            try {
                ops.sync(launch);
                ops.sync(l_copy);
            } catch (...) {
                quarantine_on_error();
                throw;
            }
        }
        for (uint32_t b = 0; b < kDmaBanks; ++b) {
            void *oh       = dma_h_ptrs_[b];
            void *od       = dma_d_ptrs_[b];
            dma_h_ptrs_[b] = nh[b].release();
            dma_d_ptrs_[b] = nd[b].release();
            free_tracked(oh, q4_mem::host_pinned);
            free_tracked(od, q4_mem::device);
        }
        dma_ptrs_bytes_ = ptr_bytes;
    }

    // Read routing indices to pinned host memory (only 40 B on decode, ~20 KB on p512),
    // or reuse caller-provided host indices (h_sel_pre) to avoid a redundant D2H sync.
    // P0.4: Do NOT clear pending decode cache flags on launch sync alone; copies live on l_copy,
    // so pending slots stay pending until ops.sync(l_copy) proves copy-queue completion!
    const int32_t *h_sel = h_sel_pre;
    if (h_sel == nullptr) {
        int32_t *h_sel_mut = static_cast<int32_t *>(dma_h_sel_);
        try {
            ops.copy(launch, h_sel_mut, d_sel, sel_bytes);
            ops.sync(launch);
        } catch (...) {
            quarantine_on_error();
            throw;
        }
        h_sel = h_sel_mut;
    }

    // Collect unique active RAM/Disk experts and validate EVERY selected ID, slot, and host backing upfront.
    // Intentional negative masks (< 0) and CPU-assigned split picks (cpu_only_mask[i] != 0) are skipped;
    // out-of-bounds positive IDs (>= n_expert) are rejected (P0.3).
    auto is_cpu_masked = [&](size_t idx) noexcept -> bool {
        return cpu_only_mask != nullptr && cpu_only_mask[idx] != 0u;
    };
    std::vector<uint8_t> seen(gr.n_expert, 0u);
    std::vector<uint32_t> ram_list;
    ram_list.reserve(std::min<size_t>(n_sel, gr.n_expert));
    bool any_vram       = false;
    bool any_disk       = false;
    bool any_cpu_masked = false;
    for (size_t i = 0; i < n_sel; ++i) {
        const int32_t e = h_sel[i];
        if (e < 0) continue;
        if (static_cast<uint32_t>(e) >= gr.n_expert) {
            throw std::out_of_range("ExpertPool::run_gpu_dma_staged: expert id out of range");
        }
        if (is_cpu_masked(i)) {
            any_cpu_masked = true;
            continue;
        }
        const uint32_t eu = static_cast<uint32_t>(e);
        const ExpertTier tier = policy_.tier(group, eu);
        if (tier == ExpertTier::Unowned) {
            continue;
        }
        if (tier == ExpertTier::Vram) {
            any_vram = true;
        } else if (tier == ExpertTier::Ram) {
            const int32_t rslot = policy_.slot(group, eu);
            if (rslot < 0 || static_cast<uint32_t>(rslot) >= gr.ram_slot_ptrs.size() ||
                gr.ram_slot_ptrs[static_cast<uint32_t>(rslot)] == nullptr) {
                return false;
            }
            if (!seen[eu]) {
                seen[eu] = 1u;
                ram_list.push_back(eu);
            }
        } else {
            any_disk = true;
            if (!seen[eu]) {
                seen[eu] = 1u;
                ram_list.push_back(eu);
            }
        }
    }

    auto ensure_vram_sel_bufs = [&]() -> bool {
        if (dma_vram_sel_bytes_ >= sel_bytes && dma_h_vram_sel_ != nullptr && dma_d_vram_sel_ != nullptr) {
            return true;
        }
        const q4_dev_info di_s  = ops.info(dev_);
        const uint64_t    res_s = effective_bank_reserve_locked(0u);
        if (di_s.mem_free < res_s || (di_s.mem_free - res_s) < align_up(sel_bytes)) {
            return false;
        }
        ScopedTrackedAlloc nh(try_alloc_aux_pinned_locked(sel_bytes),
                              [this](void *&p) { free_tracked(p, q4_mem::host_pinned); });
        if (!nh.ptr) return false;
        ScopedTrackedAlloc nd(nullptr, [this](void *&p) { free_tracked(p, q4_mem::device); });
        try {
            nd.ptr = alloc_tracked(sel_bytes, q4_mem::device);
        } catch (...) {
            return false;
        }
        if (!nd.ptr) return false;
        try {
            ops.sync(launch);
        } catch (...) {
            quarantine_on_error();
            throw;
        }
        void *oh            = dma_h_vram_sel_;
        void *od            = dma_d_vram_sel_;
        dma_h_vram_sel_     = nh.release();
        dma_d_vram_sel_     = nd.release();
        dma_vram_sel_bytes_ = sel_bytes;
        free_tracked(oh, q4_mem::host_pinned);
        free_tracked(od, q4_mem::device);
        return true;
    };

    auto ensure_mask_sel_bufs = [&]() -> bool {
        if (dma_mask_sel_bytes_ >= sel_bytes && dma_h_mask_sel_[0] != nullptr && dma_d_mask_sel_[0] != nullptr &&
            dma_h_mask_sel_[1] != nullptr && dma_d_mask_sel_[1] != nullptr) {
            return true;
        }
        const q4_dev_info di_s  = ops.info(dev_);
        const uint64_t    res_s = effective_bank_reserve_locked(0u);
        const uint64_t    req_s = static_cast<uint64_t>(kDmaBanks) * align_up(sel_bytes);
        if (di_s.mem_free < res_s || (di_s.mem_free - res_s) < req_s) {
            return false;
        }
        ScopedTrackedAlloc nh[kDmaBanks] = {
            ScopedTrackedAlloc(nullptr, [this](void *&p) { free_tracked(p, q4_mem::host_pinned); }),
            ScopedTrackedAlloc(nullptr, [this](void *&p) { free_tracked(p, q4_mem::host_pinned); }),
        };
        ScopedTrackedAlloc nd[kDmaBanks] = {
            ScopedTrackedAlloc(nullptr, [this](void *&p) { free_tracked(p, q4_mem::device); }),
            ScopedTrackedAlloc(nullptr, [this](void *&p) { free_tracked(p, q4_mem::device); }),
        };
        for (uint32_t b = 0; b < kDmaBanks; ++b) {
            nh[b].ptr = try_alloc_aux_pinned_locked(sel_bytes);
            if (!nh[b].ptr) return false;
            try {
                nd[b].ptr = alloc_tracked(sel_bytes, q4_mem::device);
            } catch (...) {
                return false;
            }
            if (!nd[b].ptr) return false;
        }
        if (dma_h_mask_sel_[0] != nullptr || dma_d_mask_sel_[0] != nullptr ||
            dma_h_mask_sel_[1] != nullptr || dma_d_mask_sel_[1] != nullptr) {
            try {
                ops.sync(launch);
                ops.sync(l_copy);
            } catch (...) {
                quarantine_on_error();
                throw;
            }
        }
        for (uint32_t b = 0; b < kDmaBanks; ++b) {
            void *oh           = dma_h_mask_sel_[b];
            void *od           = dma_d_mask_sel_[b];
            dma_h_mask_sel_[b] = nh[b].release();
            dma_d_mask_sel_[b] = nd[b].release();
            free_tracked(oh, q4_mem::host_pinned);
            free_tracked(od, q4_mem::device);
        }
        dma_mask_sel_bytes_ = sel_bytes;
        return true;
    };

    static const bool dma_lru_enabled = []() {
        const char *e = std::getenv("MAYA_Q4_DMA_EXPERT_LRU");
        if (e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0)) return false;
        const char *s = std::getenv("MAYA_Q4_LIVE_EXPERT_SWAPS");
        if (s && (std::strcmp(s, "0") == 0 || std::strcmp(s, "off") == 0)) return false;
        return true;
    }();
    auto maybe_promote_after_dma = [&](bool had_ram_misses) {
        if (!allow_rebalance || !dma_lru_enabled || gr.vram_slot_ptrs.empty() || gr.ram_slot_ptrs.empty() ||
            vision_borrow_active_.load(std::memory_order_acquire)) {
            policy_.record_picks(group, h_sel, n_sel);
            return;
        }
        if (!had_ram_misses) {
            policy_.record_picks(group, h_sel, n_sel);
            return;
        }
        ++dma_lru_calls_;
        static const bool decode_promo_enabled = []() {
            const char *e = std::getenv("MAYA_Q4_DECODE_EXPERT_PROMO");
            return !(e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0));
        }();
        if (T_rows >= 32u || decode_promo_enabled) {
            // Non-stalling 3-phase asynchronous promotion on q4_queue_copy (zero host syncs!).
            // Large prefill chunks (T >= 64) warm up to 8 top-heat experts/layer/chunk so decode
            // begins near steady-state VRAM hit rate; T=1..32 decode stays strictly capped at <= 2.
            const uint32_t max_sw = (T_rows >= 64u) ? 8u : 2u;
            (void) queue_async_swaps_locked(ops, launch, group, h_sel, n_sel, max_sw,
                                            /*min_heat_margin=*/2.0, /*record_picks_now=*/true);
        } else {
            policy_.record_picks(group, h_sel, n_sel);
        }
    };

    // Fast path 1: 0 RAM/Disk experts active on GPU -> run VRAM-only directly with zero DMA.
    if (ram_list.empty()) {
        std::vector<q4_wdesc> wv(n_t);
        for (size_t t = 0; t < n_t; ++t) wv[t] = gr.tensors[t].wdesc_vram;
        const int32_t *sel_use = d_sel;
        if (any_cpu_masked) {
            if (!ensure_vram_sel_bufs()) return false;
            int32_t *hv = static_cast<int32_t *>(dma_h_vram_sel_);
            for (size_t i = 0; i < n_sel; ++i) {
                hv[i] = (is_cpu_masked(i) || h_sel[i] < 0) ? -1 : h_sel[i];
            }
            ops.copy(launch, dma_d_vram_sel_, dma_h_vram_sel_, sel_bytes);
            sel_use = static_cast<const int32_t *>(dma_d_vram_sel_);
        }
        try {
            invoke_batch(sel_use, wv, /*accumulate=*/false);
        } catch (...) {
            quarantine_on_error();
            throw;
        }
        bool any_cpu_ram_pick = false;
        if (any_cpu_masked) {
            for (size_t i = 0; i < n_sel; ++i) {
                if (h_sel[i] >= 0 && static_cast<uint32_t>(h_sel[i]) < gr.n_expert &&
                    policy_.tier(group, static_cast<uint32_t>(h_sel[i])) == ExpertTier::Ram) {
                    any_cpu_ram_pick = true;
                    break;
                }
            }
        }
        maybe_promote_after_dma(any_cpu_ram_pick);
        return true;
    }

    std::sort(ram_list.begin(), ram_list.end());
    if (any_disk && !ensure_disk_source_retained_locked(gr)) {
        return false;
    }

    auto stage_one_expert_dma = [&](uint32_t eu, uint8_t *dst_e, uint32_t bank_idx, size_t slot_in_bank,
                                    bool throw_on_bad_slot) -> bool {
        if (policy_.tier(group, eu) == ExpertTier::Ram) {
            const int32_t rslot = policy_.slot(group, eu);
            if (rslot < 0 || static_cast<uint32_t>(rslot) >= gr.ram_slot_ptrs.size() ||
                gr.ram_slot_ptrs[static_cast<uint32_t>(rslot)] == nullptr) {
                if (throw_on_bad_slot) {
                    throw std::runtime_error("ExpertPool::run_gpu_dma_staged: invalid RAM slot for expert");
                }
                return false;
            }
            const uint32_t rs  = static_cast<uint32_t>(rslot);
            const bool is_pg   = (rs < gr.ram_slot_kind.size() && gr.ram_slot_kind[rs] == RamStorageKind::Pageable);
            if (is_pg && bank_idx < kDmaBanks &&
                (slot_in_bank + 1u) * static_cast<size_t>(gr.expert_bytes) <= static_cast<size_t>(dma_stage_bank_bytes_) &&
                ensure_dma_host_stage_locked(ops, static_cast<size_t>(dma_stage_bank_bytes_))) {
                // #2465 Pageable-RAM sub-tier prefill staging: memcpy pageable -> pinned bank -> async H2D
                // so Copy Engine DMA overlaps compute without implicit driver host sync.
                uint8_t *h_stage = static_cast<uint8_t *>(dma_host_stage_[bank_idx]) +
                                   static_cast<uint64_t>(slot_in_bank) * gr.expert_bytes;
                std::memcpy(h_stage, gr.ram_slot_ptrs[rs], static_cast<size_t>(gr.expert_bytes));
                ops.copy(l_copy, dst_e, h_stage, static_cast<size_t>(gr.expert_bytes));
            } else {
                ops.copy(l_copy, dst_e, gr.ram_slot_ptrs[rs], static_cast<size_t>(gr.expert_bytes));
            }
            return true;
        }
        uint64_t off_d = 0;
        for (size_t t = 0; t < n_t; ++t) {
            copy_expert_from_source(ops, l_copy, gr.tensors[t].spec, eu, dst_e + off_d, true);
            off_d += gr.tensors[t].spec.aligned_bytes;
        }
        return true;
    };

    struct ScopedEvent {
        q4_dev_ops &o;
        int         ev = -1;
        void reset() noexcept {
            if (ev >= 0) {
                try { o.event_free(ev); } catch (...) {}
                ev = -1;
            }
        }
        ~ScopedEvent() noexcept { reset(); }
    };

    auto wait_bank_copy_ev = [&](uint32_t b) {
        if (dma_copy_ev_[b] < 0) return;
        uint32_t spins = 0u;
        while (!ops.event_done(dma_copy_ev_[b])) {
            if (++spins < 64u) {
                cpu_relax();
            } else if (spins < 100000u) {
                std::this_thread::yield();
            } else {
                ops.sync(l_copy);
                break;
            }
        }
        ops.event_free(dma_copy_ev_[b]);
        dma_copy_ev_[b] = -1;
    };

    // Fast path 2: Resident staging-bank LRU cache for decode/verify (T_rows <= 16) when active RAM experts
    // fit across both staging banks. Commit new slot identities ONLY after copies and event dependency succeed,
    // bound to monotonic dma_stage_bank_gen_ (F0.3) and verified on subsequent sync (P0.4).
    const size_t total_stage_slots = static_cast<size_t>(kDmaBanks) * static_cast<size_t>(bank_cap);
    if (T_rows <= 16u && ram_list.size() <= total_stage_slots) {
        if (dma_stage_slot_eb_ != gr.expert_bytes || dma_stage_slots_.size() != total_stage_slots) {
            dma_stage_slots_.assign(total_stage_slots, DmaStageSlot{});
            dma_stage_slot_eb_ = gr.expert_bytes;
        }
        const uint64_t next_clock = dma_stage_lru_clock_ + 1u;
        std::vector<int32_t> assigned(ram_list.size(), -1);
        std::vector<uint8_t> slot_pinned(total_stage_slots, 0u);
        std::vector<uint8_t> slot_dirty(total_stage_slots, 0u);
        bool bank_dirty[kDmaBanks] = {false, false};
        bool bank_used[kDmaBanks]  = {false, false};
        uint64_t pending_hits      = 0u;
        uint64_t pending_misses    = 0u;
        bool need_verify_pending   = false;

        // Pass 1: reuse already-resident slots matching the active bank generation (zero PCIe DMA on hits).
        for (size_t idx = 0; idx < ram_list.size(); ++idx) {
            const uint32_t eu = ram_list[idx];
            for (size_t s = 0; s < total_stage_slots; ++s) {
                if (dma_stage_slots_[s].bank_gen == dma_stage_bank_gen_ &&
                    dma_stage_slots_[s].group == group && dma_stage_slots_[s].expert == eu) {
                    assigned[idx]           = static_cast<int32_t>(s);
                    slot_pinned[s]          = 1u;
                    bank_used[s / bank_cap] = true;
                    if (dma_stage_slots_[s].pending) need_verify_pending = true;
                    ++pending_hits;
                    break;
                }
            }
        }
        // Pass 2: pick empty or LRU unpinned slots for misses (do not commit new identities yet).
        for (size_t idx = 0; idx < ram_list.size(); ++idx) {
            if (assigned[idx] >= 0) continue;
            size_t best_s     = total_stage_slots;
            uint64_t best_lru = UINT64_MAX;
            for (size_t s = 0; s < total_stage_slots; ++s) {
                if (slot_pinned[s]) continue;
                if (dma_stage_slots_[s].bank_gen != dma_stage_bank_gen_ ||
                    dma_stage_slots_[s].group == UINT32_MAX) {
                    best_s = s;
                    break;
                }
                if (dma_stage_slots_[s].lru < best_lru) {
                    best_lru = dma_stage_slots_[s].lru;
                    best_s   = s;
                }
            }
            if (best_s >= total_stage_slots) return false;
            assigned[idx]       = static_cast<int32_t>(best_s);
            slot_pinned[best_s] = 1u;
            slot_dirty[best_s]  = 1u;
            const uint32_t kb   = static_cast<uint32_t>(best_s / bank_cap);
            bank_dirty[kb]      = true;
            bank_used[kb]       = true;
            ++pending_misses;
        }

        if (any_cpu_masked && !ensure_mask_sel_bufs()) {
            return false;
        }

        const uint32_t b = dma_stage_cur_;
        bank_used[b]     = true;

        ScopedEvent ev_dma{ops};
        try {
            // Ensure prior l_copy reads of pinned dma_h_ptrs_[b] / dma_h_mask_sel_[b] and any
            // pending cache-slot writes have finished before mutating host buffers or reusing slots.
            wait_bank_copy_ev(b);
            if (need_verify_pending || dma_stage_copy_ev_ >= 0) {
                bool copy_done = false;
                if (dma_stage_copy_ev_ >= 0) {
                    copy_done = ops.event_done(dma_stage_copy_ev_);
                    if (copy_done) {
                        ops.event_free(dma_stage_copy_ev_);
                        dma_stage_copy_ev_ = -1;
                    }
                }
                if (!copy_done) {
                    ops.sync(l_copy);
                    if (dma_stage_copy_ev_ >= 0) {
                        ops.event_free(dma_stage_copy_ev_);
                        dma_stage_copy_ev_ = -1;
                    }
                }
                for (auto &ds : dma_stage_slots_) {
                    if (ds.pending) ds.pending = false;
                }
            }
            for (uint32_t kb = 0; kb < kDmaBanks; ++kb) {
                if ((bank_dirty[kb] || kb == b) && dma_comp_ev_[kb] >= 0) {
                    ops.event_wait(l_copy, dma_comp_ev_[kb]);
                    ops.event_free(dma_comp_ev_[kb]);
                    dma_comp_ev_[kb] = -1;
                }
            }

            // Invalidate evicted slots BEFORE overwriting their VRAM bytes so partial failure never
            // leaves a stale previous identity visible.
            for (size_t idx = 0; idx < ram_list.size(); ++idx) {
                const size_t s = static_cast<size_t>(assigned[idx]);
                if (slot_dirty[s]) {
                    dma_stage_slots_[s] = DmaStageSlot{};
                }
            }

            dma_stage_cur_         = (b + 1u) % kDmaBanks;
            const uint8_t **hp_all = static_cast<const uint8_t **>(dma_h_ptrs_[b]);
            for (size_t t = 0; t < n_t; ++t) {
                std::memcpy(hp_all + t * gr.n_expert, gr.tensors[t].d_vram_ptrs.data(),
                            static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
            }
            for (size_t idx = 0; idx < ram_list.size(); ++idx) {
                const uint32_t eu      = ram_list[idx];
                const size_t   s       = static_cast<size_t>(assigned[idx]);
                const uint32_t tb_idx  = static_cast<uint32_t>(s / bank_cap);
                const size_t   tb_slot = s % bank_cap;
                uint8_t *dst_e = static_cast<uint8_t *>(dma_stage_vram_[tb_idx]) +
                                 static_cast<uint64_t>(tb_slot) * gr.expert_bytes;
                if (slot_dirty[s]) {
                    if (!stage_one_expert_dma(eu, dst_e, tb_idx, tb_slot, /*throw_on_bad_slot=*/false)) {
                        quarantine_on_error();
                        return false;
                    }
                }
                uint64_t off = 0;
                for (size_t t = 0; t < n_t; ++t) {
                    hp_all[t * gr.n_expert + eu] = dst_e + off;
                    off += gr.tensors[t].spec.aligned_bytes;
                }
            }
            ops.copy(l_copy, dma_d_ptrs_[b], dma_h_ptrs_[b], ptr_bytes);
            const int32_t *sel_use = d_sel;
            if (any_cpu_masked) {
                int32_t *hm = static_cast<int32_t *>(dma_h_mask_sel_[b]);
                for (size_t i = 0; i < n_sel; ++i) {
                    hm[i] = (is_cpu_masked(i) || h_sel[i] < 0) ? -1 : h_sel[i];
                }
                ops.copy(l_copy, dma_d_mask_sel_[b], dma_h_mask_sel_[b], sel_bytes);
                sel_use = static_cast<const int32_t *>(dma_d_mask_sel_[b]);
            }
            ev_dma.ev = ops.event_record(l_copy);
            ops.event_wait(launch, ev_dma.ev);
            if (dma_stage_copy_ev_ >= 0) {
                ops.event_free(dma_stage_copy_ev_);
                dma_stage_copy_ev_ = -1;
            }
            dma_stage_copy_ev_ = ev_dma.ev;
            ev_dma.ev          = -1;

            // Commit decode cache identities tagged with bank_gen and pending verification until
            // next host sync proves completion.
            dma_stage_lru_clock_ = next_clock;
            dma_stage_hits_     += pending_hits;
            dma_stage_misses_   += pending_misses;
            for (size_t idx = 0; idx < ram_list.size(); ++idx) {
                const size_t s      = static_cast<size_t>(assigned[idx]);
                const bool   is_new = slot_dirty[s] != 0u;
                dma_stage_slots_[s] = DmaStageSlot{dma_stage_bank_gen_, group, ram_list[idx], dma_stage_lru_clock_,
                                                   is_new, launch.queue};
            }

            std::vector<q4_wdesc> ws(n_t);
            const uint8_t *const *dp_all = static_cast<const uint8_t *const *>(dma_d_ptrs_[b]);
            for (size_t t = 0; t < n_t; ++t) {
                ws[t]               = gr.tensors[t].wdesc;
                ws[t].data          = nullptr;
                ws[t].experts       = dp_all + t * gr.n_expert;
                ws[t].expert_stride = 0;
            }
            invoke_batch(sel_use, ws, /*accumulate=*/false);
            for (uint32_t kb = 0; kb < kDmaBanks; ++kb) {
                if (bank_used[kb]) {
                    if (dma_comp_ev_[kb] >= 0) {
                        ops.event_free(dma_comp_ev_[kb]);
                        dma_comp_ev_[kb] = -1;
                    }
                    dma_comp_ev_[kb] = ops.event_record(launch);
                }
            }
        } catch (...) {
            ev_dma.reset();
            quarantine_on_error();
            throw;
        }
        maybe_promote_after_dma(true);
        return true;
    }

    if (ram_list.size() <= static_cast<size_t>(bank_cap)) {
        invalidate_dma_stage_cache_locked();
        const uint32_t b = dma_stage_cur_;
        dma_stage_cur_   = (b + 1u) % kDmaBanks;
        ScopedEvent ev_dma{ops};
        try {
            wait_bank_copy_ev(b);
            if (dma_comp_ev_[b] >= 0) {
                ops.event_wait(l_copy, dma_comp_ev_[b]);
                ops.event_free(dma_comp_ev_[b]);
                dma_comp_ev_[b] = -1;
            }
            const uint8_t **hp_all = static_cast<const uint8_t **>(dma_h_ptrs_[b]);
            for (size_t t = 0; t < n_t; ++t) {
                std::memcpy(hp_all + t * gr.n_expert, gr.tensors[t].d_vram_ptrs.data(),
                            static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
            }
            for (size_t idx = 0; idx < ram_list.size(); ++idx) {
                const uint32_t eu = ram_list[idx];
                uint8_t *dst_e    = static_cast<uint8_t *>(dma_stage_vram_[b]) +
                                    static_cast<uint64_t>(idx) * gr.expert_bytes;
                if (!stage_one_expert_dma(eu, dst_e, b, idx, /*throw_on_bad_slot=*/false)) {
                    quarantine_on_error();
                    return false;
                }
                uint64_t off = 0;
                for (size_t t = 0; t < n_t; ++t) {
                    hp_all[t * gr.n_expert + eu] = dst_e + off;
                    off += gr.tensors[t].spec.aligned_bytes;
                }
            }
            if (any_cpu_masked && !ensure_mask_sel_bufs()) {
                return false;
            }
            ops.copy(l_copy, dma_d_ptrs_[b], dma_h_ptrs_[b], ptr_bytes);
            const int32_t *sel_use = d_sel;
            if (any_cpu_masked) {
                int32_t *hm = static_cast<int32_t *>(dma_h_mask_sel_[b]);
                for (size_t i = 0; i < n_sel; ++i) {
                    hm[i] = (is_cpu_masked(i) || h_sel[i] < 0) ? -1 : h_sel[i];
                }
                ops.copy(l_copy, dma_d_mask_sel_[b], dma_h_mask_sel_[b], sel_bytes);
                sel_use = static_cast<const int32_t *>(dma_d_mask_sel_[b]);
            }
            ev_dma.ev = ops.event_record(l_copy);
            ops.event_wait(launch, ev_dma.ev);
            ev_dma.reset();

            std::vector<q4_wdesc> ws(n_t);
            const uint8_t *const *dp_all = static_cast<const uint8_t *const *>(dma_d_ptrs_[b]);
            for (size_t t = 0; t < n_t; ++t) {
                ws[t]               = gr.tensors[t].wdesc;
                ws[t].data          = nullptr;
                ws[t].experts       = dp_all + t * gr.n_expert;
                ws[t].expert_stride = 0;
            }
            invoke_batch(sel_use, ws, /*accumulate=*/false);
            dma_comp_ev_[b] = ops.event_record(launch);
        } catch (...) {
            ev_dma.reset();
            quarantine_on_error();
            throw;
        }
        maybe_promote_after_dma(true);
        return true;
    }

    // Fast path 3: Multi-bank double-buffered async Copy Engine DMA overlapped with compute.
    invalidate_dma_stage_cache_locked();
    (void) T_rows;
    if (dma_vram_sel_bytes_ < sel_bytes || dma_h_vram_sel_ == nullptr || dma_d_vram_sel_ == nullptr ||
        dma_mask_sel_bytes_ < sel_bytes) {
        // P1.1: Jointly check live VRAM against reserve floor for BOTH vram_sel and mask_sel growth.
        const bool grow_vram_sel = (dma_vram_sel_bytes_ < sel_bytes || dma_h_vram_sel_ == nullptr || dma_d_vram_sel_ == nullptr);
        const bool grow_mask_sel = (dma_mask_sel_bytes_ < sel_bytes);
        const uint64_t need_sel_dev =
            (grow_vram_sel ? align_up(sel_bytes) : 0ull) +
            (grow_mask_sel ? static_cast<uint64_t>(kDmaBanks) * align_up(sel_bytes) : 0ull);
        const q4_dev_info di_s  = ops.info(dev_);
        const uint64_t    res_s = effective_bank_reserve_locked(0u);
        if (di_s.mem_free < res_s || (di_s.mem_free - res_s) < need_sel_dev) {
            return false;
        }
    }
    if (dma_vram_sel_bytes_ < sel_bytes || dma_h_vram_sel_ == nullptr || dma_d_vram_sel_ == nullptr) {
        ScopedTrackedAlloc nh(try_alloc_aux_pinned_locked(sel_bytes),
                              [this](void *&p) { free_tracked(p, q4_mem::host_pinned); });
        if (!nh.ptr) return false;
        ScopedTrackedAlloc nd(nullptr, [this](void *&p) { free_tracked(p, q4_mem::device); });
        try {
            nd.ptr = alloc_tracked(sel_bytes, q4_mem::device);
        } catch (...) {
            return false;
        }
        if (!nd.ptr) return false;
        try {
            ops.sync(launch);
        } catch (...) {
            quarantine_on_error();
            throw;
        }
        void *oh            = dma_h_vram_sel_;
        void *od            = dma_d_vram_sel_;
        dma_h_vram_sel_     = nh.release();
        dma_d_vram_sel_     = nd.release();
        dma_vram_sel_bytes_ = sel_bytes;
        free_tracked(oh, q4_mem::host_pinned);
        free_tracked(od, q4_mem::device);
    }
    if (dma_mask_sel_bytes_ < sel_bytes) {
        ScopedTrackedAlloc nh[kDmaBanks] = {
            ScopedTrackedAlloc(nullptr, [this](void *&p) { free_tracked(p, q4_mem::host_pinned); }),
            ScopedTrackedAlloc(nullptr, [this](void *&p) { free_tracked(p, q4_mem::host_pinned); }),
        };
        ScopedTrackedAlloc nd[kDmaBanks] = {
            ScopedTrackedAlloc(nullptr, [this](void *&p) { free_tracked(p, q4_mem::device); }),
            ScopedTrackedAlloc(nullptr, [this](void *&p) { free_tracked(p, q4_mem::device); }),
        };
        for (uint32_t b = 0; b < kDmaBanks; ++b) {
            nh[b].ptr = try_alloc_aux_pinned_locked(sel_bytes);
            if (!nh[b].ptr) return false;
            try {
                nd[b].ptr = alloc_tracked(sel_bytes, q4_mem::device);
            } catch (...) {
                return false;
            }
            if (!nd[b].ptr) return false;
        }
        if (dma_h_mask_sel_[0] != nullptr || dma_d_mask_sel_[0] != nullptr ||
            dma_h_mask_sel_[1] != nullptr || dma_d_mask_sel_[1] != nullptr) {
            try {
                ops.sync(launch);
                ops.sync(l_copy);
            } catch (...) {
                quarantine_on_error();
                throw;
            }
        }
        for (uint32_t b = 0; b < kDmaBanks; ++b) {
            void *oh           = dma_h_mask_sel_[b];
            void *od           = dma_d_mask_sel_[b];
            dma_h_mask_sel_[b] = nh[b].release();
            dma_d_mask_sel_[b] = nd[b].release();
            free_tracked(oh, q4_mem::host_pinned);
            free_tracked(od, q4_mem::device);
        }
        dma_mask_sel_bytes_ = sel_bytes;
    }

    const size_t n_banks = (ram_list.size() + bank_cap - 1u) / bank_cap;
    std::vector<int32_t> exp_to_bank(gr.n_expert, -1);
    for (size_t i = 0; i < ram_list.size(); ++i) {
        exp_to_bank[ram_list[i]] = static_cast<int32_t>(i / bank_cap);
    }

    auto enqueue_bank = [&](size_t bi, uint32_t b) {
        // Wait ONLY for Bank `b`'s OWN prior copy event (so host may safely refill dma_h_ptrs_[b],
        // dma_h_mask_sel_[b], and dma_host_stage_[b]) WITHOUT stalling on Bank `b^1`'s in-flight DMA!
        wait_bank_copy_ev(b);
        if (dma_comp_ev_[b] >= 0) {
            ops.event_wait(l_copy, dma_comp_ev_[b]);
            ops.event_free(dma_comp_ev_[b]);
            dma_comp_ev_[b] = -1;
        }
        const size_t lo        = bi * bank_cap;
        const size_t hi        = std::min(ram_list.size(), lo + bank_cap);
        uint8_t *bank_base     = static_cast<uint8_t *>(dma_stage_vram_[b]);
        const uint8_t **hp_all = static_cast<const uint8_t **>(dma_h_ptrs_[b]);
        std::memset(hp_all, 0, ptr_bytes);
        for (size_t i = lo; i < hi; ++i) {
            const uint32_t eu    = ram_list[i];
            const size_t   slot  = i - lo;
            uint8_t *dst_e = bank_base + static_cast<uint64_t>(slot) * gr.expert_bytes;
            (void) stage_one_expert_dma(eu, dst_e, b, slot, /*throw_on_bad_slot=*/true);
            uint64_t off = 0;
            for (size_t t = 0; t < n_t; ++t) {
                hp_all[t * gr.n_expert + eu] = dst_e + off;
                off += gr.tensors[t].spec.aligned_bytes;
            }
        }
        ops.copy(l_copy, dma_d_ptrs_[b], dma_h_ptrs_[b], ptr_bytes);
        int32_t *hm        = static_cast<int32_t *>(dma_h_mask_sel_[b]);
        const int32_t bi_i = static_cast<int32_t>(bi);
        for (size_t i = 0; i < n_sel; ++i) {
            const int32_t e = h_sel[i];
            hm[i] = (!is_cpu_masked(i) && e >= 0 && static_cast<uint32_t>(e) < gr.n_expert &&
                     exp_to_bank[static_cast<uint32_t>(e)] == bi_i)
                        ? e
                        : -1;
        }
        ops.copy(l_copy, dma_d_mask_sel_[b], dma_h_mask_sel_[b], sel_bytes);
        dma_copy_ev_[b] = ops.event_record(l_copy);
    };

    try {
        if (used_multi_bank_out != nullptr) *used_multi_bank_out = true;

        // Launch ALL VRAM-resident experts FIRST so the tiny 64 KB dma_d_vram_sel_ H2D copy on
        // `launch` NEVER queues behind multi-megabyte Bank 0/1 H2D transfers on single-H2D-engine
        // GPUs (like V100). Immediately after VRAM compute is queued, saturate `l_copy` with BOTH
        // Bank 0 and Bank 1 back-to-back so PCIe DMA overlaps the entire VRAM compute window.
        if (any_vram) {
            int32_t *hv = static_cast<int32_t *>(dma_h_vram_sel_);
            for (size_t i = 0; i < n_sel; ++i) {
                const int32_t e = h_sel[i];
                hv[i] = (!is_cpu_masked(i) && e >= 0 && static_cast<uint32_t>(e) < gr.n_expert &&
                         policy_.tier(group, static_cast<uint32_t>(e)) == ExpertTier::Vram)
                            ? e
                            : -1;
            }
            ops.copy(launch, dma_d_vram_sel_, dma_h_vram_sel_, sel_bytes);
            std::vector<q4_wdesc> wv(n_t);
            for (size_t t = 0; t < n_t; ++t) wv[t] = gr.tensors[t].wdesc_vram;
            invoke_batch(static_cast<const int32_t *>(dma_d_vram_sel_), wv, /*accumulate=*/false);
        }

        enqueue_bank(0u, 0u);
        if (n_banks > 1u) {
            enqueue_bank(1u, 1u);
        }

        for (size_t bi = 0; bi < n_banks; ++bi) {
            const uint32_t b = static_cast<uint32_t>(bi & 1u);
            if (dma_copy_ev_[b] >= 0) {
                ops.event_wait(launch, dma_copy_ev_[b]);
            }
            std::vector<q4_wdesc> ws(n_t);
            const uint8_t *const *dp_all = static_cast<const uint8_t *const *>(dma_d_ptrs_[b]);
            for (size_t t = 0; t < n_t; ++t) {
                ws[t]               = gr.tensors[t].wdesc;
                ws[t].data          = nullptr;
                ws[t].experts       = dp_all + t * gr.n_expert;
                ws[t].expert_stride = 0;
            }
            invoke_batch(static_cast<const int32_t *>(dma_d_mask_sel_[b]), ws, /*accumulate=*/(any_vram || bi > 0u));
            dma_comp_ev_[b] = ops.event_record(launch);
            if (bi + 2u < n_banks) {
                enqueue_bank(bi + 2u, b);
            }
        }
        // Keep dma_copy_ev_[0..1] live across layers so the host NEVER stalls on ops.sync(l_copy)
        // between banks or layers; the next bank reuse waits strictly on its own dma_copy_ev_[b].
        if (cpu_only_mask != nullptr) {
            if (dma_stage_copy_ev_ >= 0) {
                ops.event_free(dma_stage_copy_ev_);
                dma_stage_copy_ev_ = -1;
            }
            dma_stage_copy_ev_ = ops.event_record(l_copy);
        }
    } catch (...) {
        quarantine_on_error();
        throw;
    }
    maybe_promote_after_dma(true);
    return true;
}

maya::policy::CpuVsPcieSplitCosts ExpertPool::pcie_split_costs() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return pcie_split_costs_;
}

void ExpertPool::set_pcie_split_costs_for_test(const maya::policy::CpuVsPcieSplitCosts &costs) {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    pcie_split_costs_ = costs;
}

void ExpertPool::calibrate_pcie_split(q4_dev_ops &ops, const q4_launch &launch, CpuRamExpertLane &cpu_lane) {
    // Serialize host CPU/PCIe calibration across multi-GPU init threads so concurrent stages
    // do not contend for the CPU worker pool and skew cpu_expert_ms / cpu_overhead_ms.
    static std::mutex cal_mtx;
    std::lock_guard<std::mutex> cal_lk(cal_mtx);
    ScopedDmaLease dlk(this, dma_lease_mtx_);
    maya::policy::CpuVsPcieSplitCosts measured{};
    uint32_t rep_g = UINT32_MAX;
    uint64_t rep_eb = 0u;
    std::vector<uint32_t> ram_eids;
    std::vector<const uint8_t *> ram_ptrs;
    bool has_any_disk = false;
    uint32_t n_t = 0u;
    std::vector<TensorSpec> specs;

    {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        if (!finalized_ || integrated_ || groups_.empty()) {
            pcie_split_costs_ = measured;
            return;
        }
        has_any_disk = !policy_.all_gpu_accessible(0u);
        for (uint32_t g = 0u; g < groups_.size(); ++g) {
            if (!policy_.all_gpu_accessible(g)) has_any_disk = true;
            const auto &gr = groups_[g];
            if (rep_g == UINT32_MAX && !gr.ram_slot_ptrs.empty() && gr.expert_bytes > 0u && !gr.tensors.empty()) {
                for (uint32_t e = 0u; e < gr.n_expert && ram_eids.size() < 4u; ++e) {
                    if (policy_.tier(g, e) == ExpertTier::Ram) {
                        const int32_t rs = policy_.slot(g, e);
                        if (rs >= 0 && static_cast<uint32_t>(rs) < gr.ram_slot_ptrs.size() &&
                            gr.ram_slot_ptrs[static_cast<uint32_t>(rs)] != nullptr) {
                            ram_eids.push_back(e);
                            ram_ptrs.push_back(gr.ram_slot_ptrs[static_cast<uint32_t>(rs)]);
                        }
                    }
                }
                if (!ram_eids.empty()) {
                    rep_g  = g;
                    rep_eb = gr.expert_bytes;
                    n_t    = static_cast<uint32_t>(gr.tensors.size());
                    specs.reserve(n_t);
                    for (const auto &tr : gr.tensors) specs.push_back(tr.spec);
                }
            }
        }
    }

    if (rep_g == UINT32_MAX || ram_eids.empty() || rep_eb == 0u) {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        pcie_split_costs_ = measured;
        return;
    }

    auto median_ms = [](std::vector<double> &v) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2u];
    };

    const size_t k_hi = ram_eids.size();
    q4_launch l_copy  = launch;
    l_copy.queue      = q4_queue_copy;

    // 1. Measure PCIe H2D copy time (p, op) on q4_queue_copy during init calibration.
    void *stage_buf     = nullptr;
    size_t stage_slots  = 0u;
    bool own_stage_buf  = false;
    {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        if (dma_stage_vram_[0] != nullptr && dma_stage_bank_bytes_ >= rep_eb) {
            stage_buf   = dma_stage_vram_[0];
            stage_slots = std::min<size_t>(k_hi, static_cast<size_t>(dma_stage_bank_bytes_ / rep_eb));
        } else {
            const uint32_t fit = max_affordable_ring_slots_locked(ops, rep_g, /*accounting_for_old_ring=*/false);
            stage_slots = std::min<size_t>(k_hi, static_cast<size_t>(fit));
            if (stage_slots > 0u) {
                try {
                    stage_buf     = alloc_tracked(stage_slots * static_cast<size_t>(rep_eb), q4_mem::device);
                    own_stage_buf = (stage_buf != nullptr);
                } catch (...) {
                    stage_buf   = nullptr;
                    stage_slots = 0u;
                }
            }
        }
    }
    struct FreeStageGuard {
        ExpertPool *self;
        void       *ptr;
        bool        own;
        ~FreeStageGuard() noexcept {
            if (own && ptr != nullptr) {
                std::lock_guard<std::mutex> lk(self->pool_mtx_);
                void *p = ptr;
                self->free_tracked(p, q4_mem::device);
            }
        }
    } stage_guard{this, stage_buf, own_stage_buf};

    if (stage_buf == nullptr || stage_slots == 0u) {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        pcie_split_costs_ = measured;
        return;
    }

    auto time_pcie_k = [&](size_t k) -> double {
        constexpr int kRounds = 5;
        std::vector<double> samples;
        samples.reserve(kRounds);
        auto run_once = [&]() {
            for (size_t i = 0u; i < k; ++i) {
                uint8_t *dst = static_cast<uint8_t *>(stage_buf) +
                               (i % stage_slots) * static_cast<size_t>(rep_eb);
                ops.copy(l_copy, dst, ram_ptrs[i], static_cast<size_t>(rep_eb));
            }
            ops.sync(l_copy);
        };
        run_once();
        for (int r = 0; r < kRounds; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            run_once();
            const auto t1 = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        return median_ms(samples);
    };

    double p1_measured = 0.0;
    try {
        const double p1 = time_pcie_k(1u);
        p1_measured     = p1;
        if (k_hi >= 2u) {
            const double pk = time_pcie_k(k_hi);
            const double slope = (pk - p1) / static_cast<double>(k_hi - 1u);
            measured.pcie_expert_ms   = std::max(1e-4, slope > 0.0 ? slope : p1);
            measured.pcie_overhead_ms = std::max(0.0, p1 - measured.pcie_expert_ms);
        } else {
            measured.pcie_expert_ms   = std::max(1e-4, p1);
            measured.pcie_overhead_ms = 0.0;
        }
    } catch (...) {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        pcie_split_costs_ = maya::policy::CpuVsPcieSplitCosts{};
        return;
    }

    // 2. Measure CPU SIMD expert cost (c, oc) via CpuRamExpertLane::eval_cpu_experts_host.
    bool cpu_timed = false;
    HybridMoEArgs hargs{};
    hargs.group           = rep_g;
    hargs.T               = 1;
    hargs.allow_rebalance = false;
    bool shape_ok = false;
    if (n_t >= 3u && specs[0].n_in > 0 && specs[0].n_out > 0 &&
        specs[1].n_in == specs[0].n_in && specs[1].n_out == specs[0].n_out &&
        specs[2].n_in == specs[0].n_out && specs[2].n_out == specs[0].n_in) {
        hargs.gate_idx  = 0u;
        hargs.up_idx    = 1u;
        hargs.down_idx  = 2u;
        hargs.merged_gu = false;
        hargs.act       = MoEActKind::SwiGLU;
        hargs.E         = specs[0].n_in;
        hargs.NFF       = specs[0].n_out;
        shape_ok        = true;
    } else if (n_t == 2u && specs[0].n_in > 0 && specs[1].n_in > 0 &&
               specs[0].n_out == 2 * specs[1].n_in && specs[1].n_out == specs[0].n_in) {
        hargs.gate_idx  = 0u;
        hargs.down_idx  = 1u;
        hargs.merged_gu = true;
        hargs.act       = MoEActKind::SwiGLU;
        hargs.E         = specs[0].n_in;
        hargs.NFF       = specs[1].n_in;
        shape_ok        = true;
    } else if (n_t == 2u && specs[0].n_in > 0 && specs[0].n_out > 0 &&
               specs[1].n_in == specs[0].n_out && specs[1].n_out == specs[0].n_in) {
        hargs.up_idx    = 0u;
        hargs.down_idx  = 1u;
        hargs.merged_gu = false;
        hargs.act       = MoEActKind::Relu2Clamped;
        hargs.E         = specs[0].n_in;
        hargs.NFF       = specs[0].n_out;
        shape_ok        = true;
    }

    double conc_probe_ms = 0.0;
    double solo_ck_ms    = 0.0;
    double cont_oh_ms    = 0.0;
    if (shape_ok) {
        try {
            std::vector<float> hx(static_cast<size_t>(hargs.E), 0.125f);
            std::vector<float> ho(static_cast<size_t>(hargs.E), 0.0f);
            std::vector<int32_t> sel_vec(k_hi);
            std::vector<float>   wt_vec(k_hi, 1.0f / static_cast<float>(k_hi));
            for (size_t i = 0u; i < k_hi; ++i) sel_vec[i] = static_cast<int32_t>(ram_eids[i]);
            auto time_cpu_k = [&](size_t k) -> double {
                HybridMoEArgs a = hargs;
                a.k_used        = static_cast<int32_t>(k);
                a.h_sel         = sel_vec.data();
                a.h_wts         = wt_vec.data();
                constexpr int kRounds = 5;
                std::vector<double> samples;
                samples.reserve(kRounds);
                // Warm up worker pool threads and AVX-512 turbo clocks before sampling.
                (void) cpu_lane.eval_cpu_experts_host(*this, a, hx.data(), ho.data());
                (void) cpu_lane.eval_cpu_experts_host(*this, a, hx.data(), ho.data());
                for (int r = 0; r < kRounds; ++r) {
                    const auto t0 = std::chrono::steady_clock::now();
                    (void) cpu_lane.eval_cpu_experts_host(*this, a, hx.data(), ho.data());
                    const auto t1 = std::chrono::steady_clock::now();
                    samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                return median_ms(samples);
            };
            const double c1 = time_cpu_k(1u);
            if (k_hi >= 2u) {
                const double ck    = time_cpu_k(k_hi);
                solo_ck_ms         = ck;
                const double slope = (ck - c1) / static_cast<double>(k_hi - 1u);
                measured.cpu_expert_ms   = std::max(1e-4, slope > 0.0 ? slope : c1);
                measured.cpu_overhead_ms = std::max(0.0, c1 - measured.cpu_expert_ms);

                // Measure live concurrent 1-PCIe H2D + (k_hi - 1) CPU DDR4 execution to capture
                // shared host memory-controller contention and split overhead with zero constants.
                const double t_cpu_rem = (k_hi == 2u) ? c1 : time_cpu_k(k_hi - 1u);
                HybridMoEArgs a_rem = hargs;
                a_rem.k_used        = static_cast<int32_t>(k_hi - 1u);
                a_rem.h_sel         = sel_vec.data() + 1u;
                a_rem.h_wts         = wt_vec.data() + 1u;
                constexpr int kConcRounds = 5;
                std::vector<double> conc_samples;
                conc_samples.reserve(kConcRounds);
                auto run_conc = [&]() {
                    ops.copy(l_copy, stage_buf, ram_ptrs[0], static_cast<size_t>(rep_eb));
                    (void) cpu_lane.eval_cpu_experts_host(*this, a_rem, hx.data(), ho.data());
                    ops.sync(l_copy);
                };
                run_conc();
                for (int r = 0; r < kConcRounds; ++r) {
                    const auto t0 = std::chrono::steady_clock::now();
                    run_conc();
                    const auto t1 = std::chrono::steady_clock::now();
                    conc_samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                conc_probe_ms = median_ms(conc_samples);
                cont_oh_ms    = std::max(0.0, conc_probe_ms - std::max(t_cpu_rem, p1_measured));
            } else {
                measured.cpu_expert_ms   = std::max(1e-4, c1);
                measured.cpu_overhead_ms = 0.0;
            }
            cpu_timed = true;
        } catch (...) {
            cpu_timed = false;
        }
    }

    if (!cpu_timed) {
        // Conservative fallback when group tensor layout does not match standard MoE FFN triple.
        measured.cpu_expert_ms   = std::max(1e-4, measured.pcie_expert_ms * 1.5);
        measured.cpu_overhead_ms = 0.0;
    }

    // 3. Conservative GPU compute cost estimate per staged expert (scales with expert transfer size / PCIe time,
    // independent of how fast the host CPU is).
    measured.gpu_expert_ms = std::max(1e-5, measured.pcie_expert_ms * 0.25);
    measured.disk_read_ms  = has_any_disk ? std::max(measured.pcie_expert_ms * 1.5, 0.25) : 0.0;
    if (cpu_timed && k_hi >= 2u) {
        measured.pcie_overhead_ms += cont_oh_ms;
        // At T=1 decode (zero token weight reuse), if parallel DDR4 CPU computes an expert as fast
        // as or faster than PCIe H2D can copy it, OR concurrent 1-PCIe + (k_hi - 1)-CPU + GPU compute
        // does not beat pure CPU, mark T=1 low-reuse decode contended so T=1 stays on CpuRamExpertLane
        // while prefill (T > 16) keeps using 2-bank async PCIe DMA.
        if (measured.cpu_expert_ms <= measured.pcie_expert_ms ||
            (conc_probe_ms + measured.gpu_expert_ms) >= solo_ck_ms * 0.95) {
            measured.t1_pcie_contended = true;
        }
    }
    measured.calibrated    = true;

    if (const char *tr = std::getenv("MAYA_Q4_TRACE_PCIE_SPLIT"); tr && tr[0] && std::atoi(tr) != 0) {
        std::fprintf(stderr,
                     "maya-core: pcie_split_cal: cpu_expert_ms=%.4f cpu_oh_ms=%.4f pcie_expert_ms=%.4f "
                     "pcie_oh_ms=%.4f gpu_expert_ms=%.4f disk_read_ms=%.4f conc_ms=%.4f ck_ms=%.4f "
                     "cont_oh_ms=%.4f t1_contended=%d (rep_g=%u eb=%llu B k_hi=%zu)\n",
                     measured.cpu_expert_ms, measured.cpu_overhead_ms, measured.pcie_expert_ms,
                     measured.pcie_overhead_ms, measured.gpu_expert_ms, measured.disk_read_ms,
                     conc_probe_ms, solo_ck_ms, cont_oh_ms, measured.t1_pcie_contended ? 1 : 0,
                     rep_g, static_cast<unsigned long long>(rep_eb), k_hi);
    }

    std::lock_guard<std::mutex> lk(pool_mtx_);
    pcie_split_costs_ = measured;
}

bool ExpertPool::plan_cpu_vs_pcie_split(uint32_t group, const int32_t *h_sel, size_t n_sel, uint32_t T_rows,
                                        std::vector<uint8_t> &cpu_only_mask_out) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!finalized_ || group >= groups_.size() || !h_sel || n_sel == 0u ||
        integrated_ || !pcie_split_costs_.calibrated ||
        dma_stage_disabled_.load(std::memory_order_acquire) ||
        dma_stage_quarantined_.load(std::memory_order_acquire)) {
        return false;
    }
    if (T_rows <= 1u && pcie_split_costs_.t1_pcie_contended) {
        const char *t1_env = std::getenv("MAYA_Q4_PCIE_SPLIT_T1");
        if (!t1_env || !t1_env[0] || std::atoi(t1_env) <= 0) {
            return false;
        }
    }
    const auto &gr = groups_[group];
    if (gr.tensors.empty() || gr.expert_bytes == 0u) {
        return false;
    }
    cpu_only_mask_out.assign(n_sel, uint8_t{0});

    // Baseline: on discrete GPUs, RAM-tier picks default to CPU lane (1), VRAM/Disk/masked to GPU (0).
    std::vector<uint32_t> unique_ram;
    unique_ram.reserve(std::min<size_t>(n_sel, gr.n_expert));
    std::vector<uint8_t> seen_ram(gr.n_expert, 0u);
    size_t total_ram_hits = 0u;
    for (size_t i = 0u; i < n_sel; ++i) {
        const int32_t e = h_sel[i];
        if (e < 0 || static_cast<uint32_t>(e) >= gr.n_expert) continue;
        const uint32_t eu = static_cast<uint32_t>(e);
        if (!integrated_ && policy_.tier(group, eu) == ExpertTier::Ram) {
            const int32_t rs = policy_.slot(group, eu);
            if (rs >= 0 && static_cast<uint32_t>(rs) < gr.ram_slot_ptrs.size() &&
                gr.ram_slot_ptrs[static_cast<uint32_t>(rs)] != nullptr) {
                cpu_only_mask_out[i] = 1u;
                ++total_ram_hits;
                if (!seen_ram[eu]) {
                    seen_ram[eu] = 1u;
                    unique_ram.push_back(eu);
                }
            }
        }
    }

    if (integrated_ || unique_ram.empty() || !pcie_split_costs_.calibrated ||
        dma_stage_disabled_.load(std::memory_order_acquire) ||
        dma_stage_quarantined_.load(std::memory_order_acquire)) {
        return false;
    }

    const bool repeatable = q4::cpu::cpu_repeatable_mode_enabled();
    if (repeatable) {
        return false;
    }
    if (const char *env = std::getenv("MAYA_Q4_CPU_RAM_LANE"); env && std::strcmp(env, "1") == 0) {
        return false;
    }

    maya::policy::CpuVsPcieSplitCosts eff_costs = pcie_split_costs_;
    const bool low_reuse_decode = (T_rows <= 16u && total_ram_hits <= unique_ram.size());
    bool t1_force_on = false;
    if (T_rows <= 16u) {
        if (const char *t1_env = std::getenv("MAYA_Q4_PCIE_SPLIT_T1"); t1_env && t1_env[0]) {
            const int v = std::atoi(t1_env);
            if (v == 0) {
                return false;
            }
            if (v > 0) {
                eff_costs.t1_pcie_contended = false;
                t1_force_on                 = true;
            }
        } else if (eff_costs.t1_pcie_contended &&
                   (low_reuse_decode ||
                    (T_rows <= 8u && eff_costs.cpu_expert_ms <= eff_costs.pcie_expert_ms))) {
            // When 40-core AVX-512 DDR4 CPU beats PCIe H2D on single-scan decode/MTP verify
            // (T <= 8 where multi-token CPU microkernels scan each expert's weights once),
            // keep T <= 8 verify on CpuRamExpertLane rather than stalling on slow PCIe H2D.
            return false;
        }
        // Blueprint Wave 2: at T == 1 decode, gate PCIe DMA split to
        // (k_ram >= 4) && (pcie_expert_ms + gpu_expert_ms < cpu_expert_ms)
        // so low-k / PCIe-bound T=1 decode stays on the zero-overhead CPU DDR4 lane.
        if (T_rows == 1u && !t1_force_on) {
            if (unique_ram.size() < 4u ||
                (eff_costs.pcie_expert_ms + eff_costs.gpu_expert_ms) >= eff_costs.cpu_expert_ms) {
                return false;
            }
        }
    }

    uint32_t max_stage_slots = 0u;
    if (dma_stage_bank_bytes_ >= gr.expert_bytes) {
        max_stage_slots = static_cast<uint32_t>((static_cast<uint64_t>(kDmaBanks) * dma_stage_bank_bytes_) / gr.expert_bytes);
    } else {
        max_stage_slots = static_cast<uint32_t>(std::max<uint64_t>(2ull, (128ull << 20) / gr.expert_bytes));
    }

    const auto split = maya::policy::compute_cpu_vs_pcie_split(
        eff_costs, static_cast<uint32_t>(unique_ram.size()), /*cold_disk_mask=*/0u,
        max_stage_slots, T_rows, integrated_, repeatable);

    if (T_rows > 16u) {
        if (!split.use_gpu_prefill) {
            return false;
        }
        std::fill(cpu_only_mask_out.begin(), cpu_only_mask_out.end(), uint8_t{0});
        return true;
    }

    if (split.pcie_count == 0u || split.pcie_mask == 0u) {
        return false;
    }

    std::vector<uint8_t> gpu_ram_pick(gr.n_expert, 0u);
    const size_t lim = std::min<size_t>(unique_ram.size(), 16u);
    bool any_staged  = false;
    for (size_t j = 0u; j < lim; ++j) {
        if (((split.pcie_mask >> j) & 1u) != 0u) {
            gpu_ram_pick[unique_ram[j]] = 1u;
            any_staged                  = true;
        }
    }
    if (!any_staged) {
        return false;
    }
    for (size_t i = 0u; i < n_sel; ++i) {
        const int32_t e = h_sel[i];
        if (e >= 0 && static_cast<uint32_t>(e) < gr.n_expert && gpu_ram_pick[static_cast<uint32_t>(e)] != 0u) {
            cpu_only_mask_out[i] = 0u;
        }
    }
    return true;
}

bool ExpertPool::run_gpu_disk_staged(
    q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
    const int32_t *d_sel, size_t n_sel, uint32_t T_rows,
    const std::function<void(const int32_t *d_sel_use, const std::vector<q4_wdesc> &wdescs, bool accumulate)> &run_batch) {
    return run_gpu_disk_staged_masked(ops, launch, group, d_sel, n_sel, T_rows, /*cpu_only_mask=*/nullptr, run_batch);
}

bool ExpertPool::run_gpu_disk_staged_masked(
    q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
    const int32_t *d_sel, size_t n_sel, uint32_t T_rows,
    const uint8_t *cpu_only_mask,
    const std::function<void(const int32_t *d_sel_use, const std::vector<q4_wdesc> &wdescs, bool accumulate)> &run_batch) {
    std::unique_lock<std::mutex> lk(pool_mtx_);
    throw_if_poisoned();
    auto invoke_batch = [&](const int32_t *sel_p, const std::vector<q4_wdesc> &wds, bool acc) {
        lk.unlock();
        try {
            run_batch(sel_p, wds, acc);
        } catch (...) {
            lk.lock();
            throw;
        }
        lk.lock();
    };
    if (!finalized_ || group >= groups_.size() || !d_sel || n_sel == 0u) return false;
    ensure_not_quarantined_locked(static_cast<int32_t>(group));
    auto &gr = groups_[group];
    if (gr.tensors.empty() || gr.expert_bytes == 0u) return false;

    const size_t sel_bytes = n_sel * sizeof(int32_t);
    std::vector<int32_t> h_sel_fallback;
    int32_t *h_sel = nullptr;
    if (ensure_dma_h_sel_locked(ops, sel_bytes)) {
        h_sel = static_cast<int32_t *>(dma_h_sel_);
    } else {
        h_sel_fallback.resize(n_sel);
        h_sel = h_sel_fallback.data();
    }
    ops.copy(launch, h_sel, d_sel, sel_bytes);
    ops.sync(launch);
    policy_.record_picks(group, h_sel, n_sel);

    const size_t n_t = gr.tensors.size();
    std::vector<q4_wdesc> full_ws(n_t);
    for (size_t t = 0; t < n_t; ++t) full_ws[t] = gr.tensors[t].wdesc;

    // Collect distinct Disk-tier experts in deterministic first-appearance order,
    // skipping CPU-owned RAM picks (cpu_only_mask[i] != 0) and negative masks cleanly.
    auto is_cpu_masked = [&](size_t idx) noexcept -> bool {
        return cpu_only_mask != nullptr && cpu_only_mask[idx] != 0u;
    };
    std::vector<uint8_t> seen(gr.n_expert, 0u);
    std::vector<uint32_t> disk_list;
    bool any_cpu_masked = false;
    for (size_t i = 0; i < n_sel; ++i) {
        if (is_cpu_masked(i)) {
            any_cpu_masked = true;
            continue;
        }
        const int32_t e = h_sel[i];
        if (e < 0 || static_cast<uint32_t>(e) >= gr.n_expert) continue;
        const uint32_t eu = static_cast<uint32_t>(e);
        if (policy_.tier(group, eu) == ExpertTier::Disk) {
            if (!seen[eu]) {
                seen[eu] = 1u;
                disk_list.push_back(eu);
            }
        }
    }

    auto build_masked_fast_sel = [&](const int32_t *&sel_out) -> bool {
        if (!any_cpu_masked) {
            sel_out = d_sel;
            return true;
        }
        if (!ensure_disk_sel_buffers_locked(ops, sel_bytes)) return false;
        std::vector<int32_t> h_mask_fb;
        int32_t *h_mask = (dma_h_vram_sel_ != nullptr) ? static_cast<int32_t *>(dma_h_vram_sel_) : nullptr;
        if (!h_mask) {
            h_mask_fb.resize(n_sel);
            h_mask = h_mask_fb.data();
        }
        for (size_t i = 0; i < n_sel; ++i) {
            h_mask[i] = (is_cpu_masked(i) || h_sel[i] < 0) ? -1 : h_sel[i];
        }
        ops.copy(launch, dma_d_vram_sel_, h_mask, sel_bytes);
        if (!h_mask_fb.empty()) {
            ops.sync(launch);
        }
        sel_out = static_cast<const int32_t *>(dma_d_vram_sel_);
        return true;
    };

    // Fast path A: no disk experts selected -> run directly with zero staging.
    if (disk_list.empty()) {
        const int32_t *sel_use = d_sel;
        if (!build_masked_fast_sel(sel_use)) return false;
        invoke_batch(sel_use, full_ws, /*accumulate=*/false);
        return true;
    }

    // Ordered multi-wave scheduler preserving exact per-row left-to-right reduction order
    // ((((0 + e_0) + e_1) + ...) + e_{K-1}) across VRAM, RAM, and disk-overflow waves.
    // On a row's initial wave (!row_started[r]), emit its maximal contiguous accessible prefix;
    // on subsequent waves (row_started[r] != 0), emit at most one accessible expert per row so
    // an existing partial sum S is always updated as (S + a) + b, never re-associated as S + (a + b).
    const size_t rows = (T_rows > 0u && (n_sel % static_cast<size_t>(T_rows)) == 0u)
                            ? static_cast<size_t>(T_rows)
                            : 1u;
    const size_t K = n_sel / rows;

    auto run_ordered_overflow = [&](size_t cap,
                                    const std::function<void(const uint32_t *, size_t)> &stage_fn) -> bool {
        if (cap == 0u) return false;
        if (!ensure_disk_sel_buffers_locked(ops, sel_bytes)) return false;
        std::vector<int32_t> h_mask_fallback;
        int32_t *h_mask = nullptr;
        if (dma_h_vram_sel_ != nullptr) {
            h_mask = static_cast<int32_t *>(dma_h_vram_sel_);
        } else {
            h_mask_fallback.resize(n_sel);
            h_mask = h_mask_fallback.data();
        }
        int32_t *d_mask = static_cast<int32_t *>(dma_d_vram_sel_);

        std::vector<size_t>  row_pos(rows, 0u);
        std::vector<uint8_t> row_started(rows, 0u);
        auto skip_invalid = [&](size_t r) {
            while (row_pos[r] < K) {
                const size_t  idx = r * K + row_pos[r];
                const int32_t e   = h_sel[idx];
                if (!is_cpu_masked(idx) && e >= 0 && static_cast<uint32_t>(e) < gr.n_expert &&
                    policy_.tier(group, static_cast<uint32_t>(e)) != ExpertTier::Unowned) {
                    break;
                }
                ++row_pos[r];
            }
        };
        for (size_t r = 0; r < rows; ++r) skip_invalid(r);

        auto is_accessible = [&](uint32_t eu) -> bool {
            if (policy_.tier(group, eu) != ExpertTier::Disk) return true;
            return gr.tensors[0].d_ptrs[eu] != nullptr;
        };

        bool acc = false;
        std::vector<uint32_t> batch;
        batch.reserve(cap);
        std::vector<uint8_t> in_b(gr.n_expert, 0u);
        while (true) {
            bool any_remaining = false;
            bool can_advance   = false;
            for (size_t r = 0; r < rows; ++r) {
                if (row_pos[r] < K) {
                    any_remaining = true;
                    const uint32_t eu = static_cast<uint32_t>(h_sel[r * K + row_pos[r]]);
                    if (is_accessible(eu)) {
                        can_advance = true;
                    }
                }
            }
            if (!any_remaining) break;

            if (!can_advance) {
                batch.clear();
                std::fill(in_b.begin(), in_b.end(), uint8_t{0});
                auto try_add = [&](uint32_t eu) {
                    if (batch.size() >= cap || in_b[eu]) return;
                    if (policy_.tier(group, eu) == ExpertTier::Disk) {
                        in_b[eu] = 1u;
                        batch.push_back(eu);
                    }
                };
                for (size_t r = 0; r < rows && batch.size() < cap; ++r) {
                    if (row_pos[r] < K) {
                        try_add(static_cast<uint32_t>(h_sel[r * K + row_pos[r]]));
                    }
                }
                for (size_t d = 1; d < K && batch.size() < cap; ++d) {
                    for (size_t r = 0; r < rows && batch.size() < cap; ++r) {
                        if (row_pos[r] + d < K) {
                            const size_t  idx = r * K + row_pos[r] + d;
                            const int32_t e   = h_sel[idx];
                            if (!is_cpu_masked(idx) && e >= 0 && static_cast<uint32_t>(e) < gr.n_expert) {
                                try_add(static_cast<uint32_t>(e));
                            }
                        }
                    }
                }
                if (batch.empty()) return false;
                stage_fn(batch.data(), batch.size());
            }

            std::fill(h_mask, h_mask + n_sel, -1);
            bool any_emitted = false;
            for (size_t r = 0; r < rows; ++r) {
                if (row_pos[r] >= K) continue;
                const size_t base = r * K;
                if (!row_started[r]) {
                    size_t k = row_pos[r];
                    while (k < K) {
                        const size_t  idx = base + k;
                        const int32_t e   = h_sel[idx];
                        if (is_cpu_masked(idx) || e < 0 || static_cast<uint32_t>(e) >= gr.n_expert ||
                            policy_.tier(group, static_cast<uint32_t>(e)) == ExpertTier::Unowned) {
                            ++k;
                            continue;
                        }
                        if (!is_accessible(static_cast<uint32_t>(e))) break;
                        h_mask[idx] = e;
                        any_emitted = true;
                        ++k;
                    }
                    if (k > row_pos[r]) {
                        row_pos[r]     = k;
                        row_started[r] = 1u;
                        skip_invalid(r);
                    }
                } else {
                    const size_t  idx = base + row_pos[r];
                    const int32_t e   = h_sel[idx];
                    if (!is_cpu_masked(idx) && e >= 0 && static_cast<uint32_t>(e) < gr.n_expert &&
                        is_accessible(static_cast<uint32_t>(e))) {
                        h_mask[idx] = e;
                        any_emitted = true;
                        ++row_pos[r];
                        skip_invalid(r);
                    }
                }
            }
            if (!any_emitted) return false;
            ops.copy(launch, d_mask, h_mask, sel_bytes);
            invoke_batch(d_mask, full_ws, /*accumulate=*/acc);
            ops.sync(launch);
            acc = true;
        }
        return true;
    };

    const uint32_t transient_cap =
        (dma_stage_vram_[0] != nullptr && dma_stage_bank_bytes_ >= gr.expert_bytes)
            ? static_cast<uint32_t>(dma_stage_bank_bytes_ / gr.expert_bytes)
            : 0u;

    // When a group received late-spilled Disk experts (small 1-slot or absent ring) while
    // dma_stage_vram_[0] already holds a larger bank, borrow dma_stage_vram_[0] transiently
    // with zero extra VRAM allocation and RAII cleanup so pointers never dangle.
    const bool use_transient_dma_bank =
        (gr.disk_ring_ptr == nullptr ||
         (disk_list.size() > static_cast<size_t>(gr.disk_ring_slots) && transient_cap > gr.disk_ring_slots)) &&
        transient_cap > 0u;

    if (use_transient_dma_bank) {
        std::vector<uint32_t> staged_now;
        staged_now.reserve(transient_cap);
        auto clear_transient = [&]() noexcept {
            if (staged_now.empty()) return;
            try {
                ops.sync(launch);
                for (uint32_t e : staged_now) {
                    for (auto &tr : gr.tensors) {
                        tr.h_ptrs[e] = nullptr;
                        tr.d_ptrs[e] = nullptr;
                    }
                }
                q4_launch l_copy = launch;
                l_copy.queue     = q4_queue_copy;
                sync_ptr_tables(ops, l_copy, gr, /*do_sync=*/true);
            } catch (...) {}
            staged_now.clear();
        };
        struct TransientGuard {
            decltype(clear_transient) &fn;
            ~TransientGuard() noexcept { fn(); }
        } tguard{clear_transient};

        auto stage_transient_batch = [&](const uint32_t *batch_ptr, size_t batch_n) {
            clear_transient();
            run_device_swap_fence(ops, launch, [&](const q4_launch &l_copy) {
                if (dma_copy_ev_[0] >= 0) {
                    ops.event_wait(l_copy, dma_copy_ev_[0]);
                    ops.event_free(dma_copy_ev_[0]);
                    dma_copy_ev_[0] = -1;
                }
                if (dma_comp_ev_[0] >= 0) {
                    ops.event_wait(l_copy, dma_comp_ev_[0]);
                    ops.event_free(dma_comp_ev_[0]);
                    dma_comp_ev_[0] = -1;
                }
                uint32_t slot = 0;
                for (size_t i = 0; i < batch_n; ++i) {
                    const uint32_t e = batch_ptr[i];
                    if (gr.tensors[0].d_ptrs[e] != nullptr) continue;  // already cached in persistent ring
                    uint8_t *slot_base =
                        static_cast<uint8_t *>(dma_stage_vram_[0]) + static_cast<uint64_t>(slot++) * gr.expert_bytes;
                    uint64_t off = 0;
                    for (auto &tr : gr.tensors) {
                        copy_expert_from_source(ops, l_copy, tr.spec, e, slot_base + off, true);
                        tr.h_ptrs[e] = nullptr;
                        tr.d_ptrs[e] = slot_base + off;
                        off += tr.spec.aligned_bytes;
                    }
                    staged_now.push_back(e);
                }
                if (!staged_now.empty()) {
                    sync_ptr_tables(ops, l_copy, gr, /*do_sync=*/false);
                }
            });
        };

        if (disk_list.size() <= static_cast<size_t>(transient_cap)) {
            const int32_t *sel_use = d_sel;
            if (!build_masked_fast_sel(sel_use)) {
                clear_transient();
                return false;
            }
            stage_transient_batch(disk_list.data(), disk_list.size());
            invoke_batch(sel_use, full_ws, /*accumulate=*/false);
            clear_transient();
            return true;
        }

        const bool ok = run_ordered_overflow(static_cast<size_t>(transient_cap), stage_transient_batch);
        clear_transient();
        return ok;
    }

    if (gr.disk_ring_ptr == nullptr || gr.disk_ring_slots == 0u) {
        if (!ensure_group_disk_ring_locked(ops, gr, 1u)) return false;
    }

    auto stage_batch_into_ring = [&](const uint32_t *batch_ptr, size_t batch_n) {
        std::vector<uint8_t> keep(gr.n_expert, 0u);
        std::vector<uint32_t> need_load;
        need_load.reserve(batch_n);
        for (size_t i = 0; i < batch_n; ++i) {
            const uint32_t eu = batch_ptr[i];
            keep[eu] = 1u;
            if (gr.tensors[0].d_ptrs[eu] == nullptr) need_load.push_back(eu);
        }
        if (need_load.empty()) return;
        run_device_swap_fence(ops, launch, [&](const q4_launch &l_copy) {
            for (uint32_t e : need_load) {
                uint32_t rslot = gr.disk_ring_cursor % gr.disk_ring_slots;
                for (uint32_t probe = 0; probe < gr.disk_ring_slots; ++probe) {
                    const uint32_t cand = (gr.disk_ring_cursor + probe) % gr.disk_ring_slots;
                    const int32_t  ow   = gr.disk_ring_owner[cand];
                    if (ow < 0 || static_cast<uint32_t>(ow) >= gr.n_expert || !keep[static_cast<uint32_t>(ow)]) {
                        rslot               = cand;
                        gr.disk_ring_cursor = (cand + 1u) % gr.disk_ring_slots;
                        break;
                    }
                }
                const int32_t prev = gr.disk_ring_owner[rslot];
                clear_ring_slot_owner_locked(gr, rslot);
                if (prev >= 0 && static_cast<uint32_t>(prev) < gr.n_expert) {
                    for (auto &tr : gr.tensors) {
                        tr.h_ptrs[static_cast<uint32_t>(prev)] = nullptr;
                        tr.d_ptrs[static_cast<uint32_t>(prev)] = nullptr;
                    }
                }
                detach_ring_owner_locked(gr, e);
                uint8_t *slot_base =
                    static_cast<uint8_t *>(gr.disk_ring_ptr) + static_cast<uint64_t>(rslot) * gr.expert_bytes;
                uint64_t off = 0;
                for (auto &tr : gr.tensors) {
                    copy_expert_from_source(ops, l_copy, tr.spec, e, slot_base + off, true);
                    tr.h_ptrs[e] = nullptr;
                    tr.d_ptrs[e] = slot_base + off;
                    off += tr.spec.aligned_bytes;
                }
                const uint64_t new_tag = ++gr.disk_ring_gen_seq;
                gr.disk_ring_owner[rslot] = static_cast<int32_t>(e);
                if (rslot < gr.disk_ring_slot_gen.size()) gr.disk_ring_slot_gen[rslot] = new_tag;
                if (e < gr.expert_ring_slot.size()) gr.expert_ring_slot[e] = static_cast<int32_t>(rslot);
                if (e < gr.expert_ring_gen.size()) gr.expert_ring_gen[e] = new_tag;
            }
            sync_ptr_tables(ops, l_copy, gr, /*do_sync=*/false);
        });
    };

    // Fast path B: all distinct disk selections fit in the pre-budgeted ring at once -> single pass,
    // exact original top-k accumulation order, zero ring growth!
    if (disk_list.size() <= static_cast<size_t>(gr.disk_ring_slots)) {
        const int32_t *sel_use = d_sel;
        if (!build_masked_fast_sel(sel_use)) return false;
        stage_batch_into_ring(disk_list.data(), disk_list.size());
        invoke_batch(sel_use, full_ws, /*accumulate=*/false);
        return true;
    }

    // Bounded multi-wave path: never grow gr.disk_ring_ptr past its budgeted cap while preserving
    // exact per-row left-to-right reduction order across VRAM, RAM, and disk-overflow waves.
    return run_ordered_overflow(static_cast<size_t>(gr.disk_ring_slots), stage_batch_into_ring);
}

uint32_t ExpertPool::max_affordable_ring_slots_locked(q4_dev_ops &ops, uint32_t group,
                                                      bool accounting_for_old_ring) const {
    if (group >= groups_.size()) return 0u;
    const auto &gr = groups_[group];
    if (gr.expert_bytes == 0u || gr.owned_experts == 0u) return 0u;
    const q4_dev_info di      = ops.info(dev_);
    const uint64_t    reserve = effective_bank_reserve_locked(0u);
    uint64_t          avail   = di.mem_free;
    if (!integrated_ && reserve > 0u) {
        avail = (di.mem_free > reserve) ? (di.mem_free - reserve) : 0ull;
    }
    if (device_ledger_remaining_fn_) {
        const uint64_t ledger_rem = device_ledger_remaining_fn_();
        if (ledger_rem != UINT64_MAX) {
            avail = std::min(avail, ledger_rem);
        }
    }
    // During replacement, the existing live ring stays allocated until atomic publication completes,
    // so avail strictly reflects live headroom without adding gr.disk_ring_bytes back.
    (void) accounting_for_old_ring;
    const uint64_t fit = avail / gr.expert_bytes;
    return static_cast<uint32_t>(std::min<uint64_t>(gr.owned_experts, fit));
}

void ExpertPool::prepare_disk_experts(q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
                                      const int32_t *sel, size_t count) {
    (void) prepare_disk_experts_impl(ops, launch, group, sel, count, /*allow_bounded_fallback=*/false);
}

bool ExpertPool::prepare_disk_experts_or_fit(q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
                                             const int32_t *sel, size_t count) {
    return prepare_disk_experts_impl(ops, launch, group, sel, count, /*allow_bounded_fallback=*/true);
}

bool ExpertPool::prepare_disk_experts_impl(q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
                                           const int32_t *sel, size_t count, bool allow_bounded_fallback) {
    ScopedDmaLease              dlk(this, dma_lease_mtx_);
    std::lock_guard<std::mutex> lk(pool_mtx_);
    throw_if_poisoned();
    if (corrupted_.load(std::memory_order_acquire) || is_quarantined_locked()) {
        throw std::runtime_error("ExpertPool::prepare_disk_experts: pool quarantined or corrupted after prior failed mutation");
    }
    if (!finalized_ || group >= groups_.size() || !sel || count == 0) return true;
    ensure_not_quarantined_locked(static_cast<int32_t>(group));
    auto &gr = groups_[group];
    if (gr.tensors.empty() || gr.expert_bytes == 0u) return true;

    // Validate ENTIRE submitted selection upfront: negative masks skipped, positive >= n_expert rejected (P0.3).
    std::vector<uint8_t> keep(gr.n_expert, 0u);
    std::vector<uint32_t> need_unique;
    need_unique.reserve(std::min<size_t>(count, gr.n_expert));
    bool need_disk_source = false;
    auto expert_missing_any_tensor = [&](uint32_t e) -> bool {
        for (const auto &tr : gr.tensors) {
            if (tr.d_ptrs[e] == nullptr) return true;
        }
        return false;
    };
    for (size_t i = 0; i < count; ++i) {
        const int32_t ei = sel[i];
        if (ei < 0) continue;
        if (static_cast<uint32_t>(ei) >= gr.n_expert) {
            throw std::out_of_range("ExpertPool::prepare_disk_experts: expert id out of range");
        }
        const uint32_t e = static_cast<uint32_t>(ei);
        if (policy_.tier(group, e) == ExpertTier::Unowned) continue;
        keep[e] = 1u;
        if (!expert_missing_any_tensor(e)) continue;
        if (policy_.tier(group, e) == ExpertTier::Disk) {
            need_disk_source = true;
        } else if (policy_.tier(group, e) == ExpertTier::Ram) {
            const int32_t ram_s = policy_.slot(group, e);
            if (ram_s < 0 || static_cast<uint32_t>(ram_s) >= gr.ram_slot_ptrs.size() ||
                gr.ram_slot_ptrs[static_cast<uint32_t>(ram_s)] == nullptr) {
                need_disk_source = true;
            }
        }
        if (std::find(need_unique.begin(), need_unique.end(), e) == need_unique.end()) {
            need_unique.push_back(e);
        }
    }
    if (need_unique.empty()) return true;
    if (need_disk_source && !has_disk_source_locked(gr)) {
        throw std::runtime_error(
            "ExpertPool::prepare_disk_experts: selected Disk-tier expert has no available GGUF source mmap");
    }

    // P0.3 + P1.1: Keep any existing disk_ring_ptr alive until replacement vectors, plan, copies, AND
    // GPU pointer tables succeed! Also respect the effective reserve floor and device ledger headroom.
    ScopedTrackedAlloc pending_ring(nullptr, [this](void *&p) { free_tracked(p, q4_mem::device); });
    bool               replacing_ring   = false;
    bool               leased_ring      = false;
    uint32_t           target_slots     = gr.disk_ring_slots;
    uint64_t           target_bytes     = gr.disk_ring_bytes;
    void              *target_ring_ptr  = gr.disk_ring_ptr;
    const bool         enforce_budget   = !integrated_ && (effective_bank_reserve_locked(0u) > 0u || static_cast<bool>(device_ledger_remaining_fn_));

    if (gr.disk_ring_ptr == nullptr) {
        const bool has_transient_dma_borrow =
            (dma_stage_vram_[0] != nullptr && dma_stage_bank_bytes_ >= gr.expert_bytes);
        uint32_t init_slots = std::min<uint32_t>(
            gr.owned_experts, std::max<uint32_t>(32u, static_cast<uint32_t>(need_unique.size())));
        if (enforce_budget) {
            const uint32_t fit_slots = max_affordable_ring_slots_locked(ops, group, /*accounting_for_old_ring=*/false);
            if (fit_slots == 0u) {
                if (allow_bounded_fallback && has_transient_dma_borrow) {
                    return false;
                }
                throw std::runtime_error("ExpertPool::prepare_disk_experts: disk staging ring exceeds VRAM reserve floor");
            }
            if (fit_slots < static_cast<uint32_t>(need_unique.size())) {
                if (allow_bounded_fallback) {
                    if (has_transient_dma_borrow) {
                        return false;
                    }
                    uint32_t try_slots = std::min<uint32_t>(fit_slots, 32u);
                    while (try_slots >= 1u) {
                        if (ensure_group_disk_ring_locked(ops, gr, try_slots)) {
                            return false;
                        }
                        try_slots /= 2u;
                    }
                }
                throw std::runtime_error("ExpertPool::prepare_disk_experts: disk staging ring exceeds VRAM reserve floor");
            }
            if (fit_slots < init_slots) {
                init_slots = std::max<uint32_t>(static_cast<uint32_t>(need_unique.size()), fit_slots);
            }
        }
        uint64_t init_bytes = static_cast<uint64_t>(init_slots) * gr.expert_bytes;
        try {
            pending_ring.ptr = alloc_tracked(static_cast<size_t>(init_bytes), q4_mem::device);
        } catch (...) {
            if (init_slots > static_cast<uint32_t>(need_unique.size())) {
                init_slots       = static_cast<uint32_t>(need_unique.size());
                init_bytes       = static_cast<uint64_t>(init_slots) * gr.expert_bytes;
                pending_ring.ptr = alloc_tracked(static_cast<size_t>(init_bytes), q4_mem::device);
            } else if (allow_bounded_fallback) {
                uint32_t try_slots = std::max<uint32_t>(1u, init_slots / 2u);
                while (try_slots >= 1u) {
                    if (ensure_group_disk_ring_locked(ops, gr, try_slots)) {
                        return false;
                    }
                    try_slots /= 2u;
                }
                throw;
            } else {
                throw;
            }
        }
        if (!pending_ring.ptr) {
            throw std::runtime_error("ExpertPool::prepare_disk_experts: disk staging ring allocation returned null");
        }
        replacing_ring  = true;
        target_slots    = init_slots;
        target_bytes    = init_bytes;
        target_ring_ptr = pending_ring.ptr;
    } else {
        // Count active experts in the current ring to see whether growth is needed.
        uint32_t active_in_ring = 0;
        for (size_t s = 0; s < gr.disk_ring_owner.size(); ++s) {
            const int32_t ow = gr.disk_ring_owner[s];
            if (ow >= 0 && static_cast<uint32_t>(ow) < gr.n_expert && keep[static_cast<uint32_t>(ow)] &&
                gr.expert_ring_slot[static_cast<uint32_t>(ow)] == static_cast<int32_t>(s) &&
                gr.expert_ring_gen[static_cast<uint32_t>(ow)] != 0ull &&
                s < gr.disk_ring_slot_gen.size() &&
                gr.expert_ring_gen[static_cast<uint32_t>(ow)] == gr.disk_ring_slot_gen[s]) {
                ++active_in_ring;
            }
        }
        const uint32_t need_slots = active_in_ring + static_cast<uint32_t>(need_unique.size());
        if (need_slots > gr.disk_ring_slots) {
            uint32_t new_slots = std::min<uint32_t>(gr.owned_experts, std::max(need_slots, gr.disk_ring_slots * 2u));
            // The area is paid for from the plan's budget: it is taken before the card's free memory is
            // looked at, and the reserve floor is asked only when no area can be had.
            void *arena = lease_stage_arena_locked(
                ops, launch, group, static_cast<uint64_t>(need_slots) * gr.expert_bytes);
            if (arena != nullptr) {
                leased_ring     = true;
                target_slots    = std::min<uint32_t>(gr.owned_experts,
                                                     static_cast<uint32_t>(stage_arena_bytes_ / gr.expert_bytes));
                target_bytes    = static_cast<uint64_t>(target_slots) * gr.expert_bytes;
                target_ring_ptr = arena;
            } else {
                if (enforce_budget) {
                    const uint32_t fit_slots = max_affordable_ring_slots_locked(ops, group, /*accounting_for_old_ring=*/true);
                    const bool has_transient_dma_borrow =
                        (dma_stage_vram_[0] != nullptr && dma_stage_bank_bytes_ >= gr.expert_bytes);
                    if (fit_slots < need_slots) {
                        if (allow_bounded_fallback && (gr.disk_ring_slots >= 1u || has_transient_dma_borrow)) {
                            return false;
                        }
                        throw std::runtime_error(
                            "ExpertPool::prepare_disk_experts: disk staging ring growth exceeds VRAM reserve floor");
                    }
                    if (fit_slots < new_slots) {
                        new_slots = std::max<uint32_t>(need_slots, fit_slots);
                    }
                }
                uint64_t new_bytes = static_cast<uint64_t>(new_slots) * gr.expert_bytes;
                // Allocate replacement ring while keeping OLD ring & published GPU tables 100% live!
                try {
                    pending_ring.ptr = alloc_tracked(static_cast<size_t>(new_bytes), q4_mem::device);
                } catch (...) {
                    if (new_slots > need_slots) {
                        uint32_t backoff = need_slots;
                        try {
                            new_slots        = backoff;
                            new_bytes        = static_cast<uint64_t>(new_slots) * gr.expert_bytes;
                            pending_ring.ptr = alloc_tracked(static_cast<size_t>(new_bytes), q4_mem::device);
                        } catch (...) {
                            if (allow_bounded_fallback && gr.disk_ring_slots >= 1u) {
                                return false;
                            }
                            throw;
                        }
                    } else if (allow_bounded_fallback && gr.disk_ring_slots >= 1u) {
                        return false;
                    } else {
                        throw;
                    }
                }
                if (!pending_ring.ptr) {
                    if (allow_bounded_fallback && gr.disk_ring_slots >= 1u) {
                        return false;
                    }
                    throw std::runtime_error("ExpertPool::prepare_disk_experts: disk ring replacement allocation returned null");
                }
                target_slots    = new_slots;
                target_bytes    = new_bytes;
                target_ring_ptr = pending_ring.ptr;
            }
            replacing_ring = true;
        }
    }

    // Prepare ALL staging slot assignments and temporary pointer/owner state BEFORE touching GPU or freeing old ring.
    // Publish ONE coherent generation ONLY after all copies + pointer-table upload succeed (P0.3 + F0.2).
    const size_t n_t = gr.tensors.size();
    std::vector<std::vector<const uint8_t *>> next_d_ptrs(n_t);
    std::vector<std::vector<const uint8_t *>> next_h_ptrs(n_t);
    for (size_t t = 0; t < n_t; ++t) {
        next_d_ptrs[t] = gr.tensors[t].d_ptrs;
        next_h_ptrs[t] = gr.tensors[t].h_ptrs;
    }
    std::vector<int32_t>  next_owner;
    std::vector<uint64_t> next_slot_gen;
    std::vector<int32_t>  next_exp_slot = gr.expert_ring_slot;
    std::vector<uint64_t> next_exp_gen  = gr.expert_ring_gen;
    uint64_t              next_gen_seq  = gr.disk_ring_gen_seq;
    uint32_t              next_cursor   = replacing_ring ? 0u : gr.disk_ring_cursor;

    if (replacing_ring) {
        next_owner.assign(target_slots, -1);
        next_slot_gen.assign(target_slots, 0ull);
        // Clear ONLY experts still backed by an exact old ring slot generation on our TEMPORARY copies
        // (never mutating gr or freeing gr.disk_ring_ptr yet, and never clearing promoted VRAM experts, F0.2!).
        if (gr.disk_ring_ptr != nullptr) {
            for (uint32_t s = 0; s < gr.disk_ring_slots; ++s) {
                const int32_t  prev = (s < gr.disk_ring_owner.size()) ? gr.disk_ring_owner[s] : -1;
                const uint64_t sgen = (s < gr.disk_ring_slot_gen.size()) ? gr.disk_ring_slot_gen[s] : 0ull;
                if (prev < 0 || static_cast<uint32_t>(prev) >= gr.n_expert) continue;
                const uint32_t pu = static_cast<uint32_t>(prev);
                const bool exact_owner =
                    (pu < next_exp_slot.size() && next_exp_slot[pu] == static_cast<int32_t>(s) &&
                     pu < next_exp_gen.size() && sgen != 0ull && next_exp_gen[pu] == sgen);
                if (!exact_owner) continue;
                next_exp_slot[pu] = -1;
                next_exp_gen[pu]  = 0ull;
                if (policy_.tier(group, pu) == ExpertTier::Vram) continue;
                const bool is_disk = (policy_.tier(group, pu) == ExpertTier::Disk);
                const uintptr_t slot_lo =
                    reinterpret_cast<uintptr_t>(gr.disk_ring_ptr) +
                    static_cast<uintptr_t>(s) * static_cast<uintptr_t>(gr.expert_bytes);
                const uintptr_t slot_hi = slot_lo + static_cast<uintptr_t>(gr.expert_bytes);
                for (size_t t = 0; t < n_t; ++t) {
                    const uintptr_t dp = reinterpret_cast<uintptr_t>(next_d_ptrs[t][pu]);
                    if (dp >= slot_lo && dp < slot_hi) {
                        if (is_disk) next_h_ptrs[t][pu] = nullptr;
                        next_d_ptrs[t][pu] = nullptr;
                    }
                }
            }
            need_unique.clear();
            for (size_t i = 0; i < count; ++i) {
                const int32_t ei = sel[i];
                if (ei < 0) continue;
                const uint32_t e = static_cast<uint32_t>(ei);
                bool missing = false;
                for (size_t t = 0; t < n_t; ++t) {
                    if (next_d_ptrs[t][e] == nullptr) {
                        missing = true;
                        break;
                    }
                }
                if (!missing) continue;
                if (std::find(need_unique.begin(), need_unique.end(), e) == need_unique.end()) {
                    need_unique.push_back(e);
                }
            }
        }
    } else {
        next_owner    = gr.disk_ring_owner;
        next_slot_gen = gr.disk_ring_slot_gen;
    }

    const uint64_t exposed_gen_before = residency_gen_.load(std::memory_order_acquire);
    struct StageOp {
        uint32_t e           = 0;
        uint32_t rslot       = 0;
        bool     evicts_prev = false;
    };
    std::vector<StageOp> plan;
    plan.reserve(need_unique.size());
    for (uint32_t e : need_unique) {
        uint32_t rslot = 0;
        bool     found = false;
        for (uint32_t probe = 0; probe < target_slots; ++probe) {
            const uint32_t cand = (next_cursor + probe) % target_slots;
            const int32_t  ow   = next_owner[cand];
            const bool     live_keep =
                (ow >= 0 && static_cast<uint32_t>(ow) < gr.n_expert && keep[static_cast<uint32_t>(ow)] &&
                 next_exp_slot[static_cast<uint32_t>(ow)] == static_cast<int32_t>(cand) &&
                 next_exp_gen[static_cast<uint32_t>(ow)] != 0ull &&
                 next_exp_gen[static_cast<uint32_t>(ow)] == next_slot_gen[cand]);
            if (!live_keep) {
                rslot       = cand;
                next_cursor = cand + 1u;
                found       = true;
                break;
            }
        }
        if (!found) {
            throw std::runtime_error("ExpertPool::prepare_disk_experts: staging ring exhausted");
        }
        // Evict previous occupant ONLY if it is still backed by this exact slot generation (F0.2).
        const int32_t  prev = next_owner[rslot];
        const uint64_t sgen = next_slot_gen[rslot];
        bool           evicts_prev = false;
        if (prev >= 0 && static_cast<uint32_t>(prev) < gr.n_expert) {
            const uint32_t pu = static_cast<uint32_t>(prev);
            const bool exact_owner =
                (next_exp_slot[pu] == static_cast<int32_t>(rslot) && sgen != 0ull && next_exp_gen[pu] == sgen);
            if (exact_owner) {
                evicts_prev       = !replacing_ring;
                next_exp_slot[pu] = -1;
                next_exp_gen[pu]  = 0ull;
                if (policy_.tier(group, pu) != ExpertTier::Vram) {
                    const bool is_disk = (policy_.tier(group, pu) == ExpertTier::Disk);
                    const uintptr_t slot_lo =
                        reinterpret_cast<uintptr_t>(target_ring_ptr) +
                        static_cast<uintptr_t>(rslot) * static_cast<uintptr_t>(gr.expert_bytes);
                    const uintptr_t slot_hi = slot_lo + static_cast<uintptr_t>(gr.expert_bytes);
                    for (size_t t = 0; t < n_t; ++t) {
                        const uintptr_t dp = reinterpret_cast<uintptr_t>(next_d_ptrs[t][pu]);
                        if (dp >= slot_lo && dp < slot_hi) {
                            if (is_disk) next_h_ptrs[t][pu] = nullptr;
                            next_d_ptrs[t][pu] = nullptr;
                        }
                    }
                }
            }
        }
        // Detach any old ring slot e itself previously occupied.
        if (next_exp_slot[e] >= 0) {
            const uint32_t old_s = static_cast<uint32_t>(next_exp_slot[e]);
            if (old_s < next_owner.size() && next_owner[old_s] == static_cast<int32_t>(e)) {
                next_owner[old_s]    = -1;
                next_slot_gen[old_s] = 0ull;
            }
            next_exp_slot[e] = -1;
            next_exp_gen[e]  = 0ull;
        }
        const uint64_t new_tag = ++next_gen_seq;
        next_owner[rslot]      = static_cast<int32_t>(e);
        next_slot_gen[rslot]   = new_tag;
        next_exp_slot[e]       = static_cast<int32_t>(rslot);
        next_exp_gen[e]        = new_tag;

        uint8_t *slot_base =
            static_cast<uint8_t *>(target_ring_ptr) + static_cast<uint64_t>(rslot) * gr.expert_bytes;
        const bool is_ram = (policy_.tier(group, e) == ExpertTier::Ram);
        uint64_t off      = 0;
        for (size_t t = 0; t < n_t; ++t) {
            // P0-4: Never store a GPU VRAM disk-ring address in h_ptrs[e] for Disk-tier experts.
            if (!is_ram) next_h_ptrs[t][e] = nullptr;
            next_d_ptrs[t][e] = slot_base + off;
            off += gr.tensors[t].spec.aligned_bytes;
        }
        plan.push_back(StageOp{e, rslot, evicts_prev});
    }

    std::vector<std::vector<const uint8_t *>> next_vram_ptrs(n_t, std::vector<const uint8_t *>(gr.n_expert, nullptr));
    std::vector<std::vector<const uint8_t *>> next_vis_ptrs(n_t, std::vector<const uint8_t *>(gr.n_expert, nullptr));
    for (size_t t = 0; t < n_t; ++t) {
        for (uint32_t e = 0; e < gr.n_expert; ++e) {
            const ExpertTier etier    = policy_.tier(group, e);
            const bool staged_in_ring = (e < next_exp_slot.size() && next_exp_slot[e] >= 0);
            next_vram_ptrs[t][e]      = (etier == ExpertTier::Vram) ? next_d_ptrs[t][e] : nullptr;
            next_vis_ptrs[t][e]       = (integrated_ || etier != ExpertTier::Ram || staged_in_ring) ? next_d_ptrs[t][e] : nullptr;
        }
    }

    // #2166 per-device swap event fence protects ring slots from being overwritten while in flight.
    quarantined_allocs_.reserve(quarantined_allocs_.size() + 1u);
    quarantined_ptr_bufs_.reserve(quarantined_ptr_bufs_.size() + 3u * n_t);
    bool any_prev_overwritten = false;
    bool table_upload_started = false;
    bool copy_drained         = true;
    try {
        run_device_swap_fence(
            ops, launch,
            [&](const q4_launch &l_copy) {
                for (const StageOp &op : plan) {
                    if (op.evicts_prev) {
                        any_prev_overwritten = true;
                    }
                    uint8_t *slot_base =
                        static_cast<uint8_t *>(target_ring_ptr) + static_cast<uint64_t>(op.rslot) * gr.expert_bytes;
                    const bool    is_ram = (policy_.tier(group, op.e) == ExpertTier::Ram);
                    const int32_t ram_s  = is_ram ? policy_.slot(group, op.e) : -1;
                    const uint8_t *ram_src =
                        (is_ram && ram_s >= 0 && static_cast<uint32_t>(ram_s) < gr.ram_slot_ptrs.size())
                            ? gr.ram_slot_ptrs[static_cast<uint32_t>(ram_s)]
                            : nullptr;
                    uint64_t off = 0;
                    for (size_t t = 0; t < n_t; ++t) {
                        const auto &tr = gr.tensors[t];
                        if (ram_src != nullptr) {
                            ops.copy(l_copy, slot_base + off, ram_src + off, static_cast<size_t>(tr.spec.slice_bytes));
                        } else {
                            copy_expert_from_source(ops, l_copy, tr.spec, op.e, slot_base + off, true);
                        }
                        off += tr.spec.aligned_bytes;
                    }
                }
                table_upload_started = true;
                upload_staged_ptr_tables(ops, l_copy, gr, next_d_ptrs, next_vram_ptrs, next_vis_ptrs);
            },
            &copy_drained);
    } catch (...) {
        // Restore coherent pointer tables (pointing to STILL-ALIVE old ring if growing!) or quarantine (P0.3/P0.4/R0.1/F5.1.3).
        bool drain_ok = copy_drained;
        q4_launch lc  = launch;
        lc.queue      = q4_queue_copy;
        if (drain_ok) {
            try { ops.sync(launch); } catch (...) { drain_ok = false; }
        }
        if (!replacing_ring && !any_prev_overwritten && !table_upload_started && drain_ok) {
            for (const StageOp &op : plan) {
                clear_ring_slot_owner_locked(gr, op.rslot);
                detach_ring_owner_locked(gr, op.e);
                if (policy_.tier(group, op.e) != ExpertTier::Vram) {
                    const bool is_disk = (policy_.tier(group, op.e) == ExpertTier::Disk);
                    for (auto &tr : gr.tensors) {
                        if (is_disk) tr.h_ptrs[op.e] = nullptr;
                        tr.d_ptrs[op.e] = nullptr;
                    }
                }
            }
        }
        bool rb_ok = drain_ok;
        if (drain_ok && (!replacing_ring || table_upload_started)) {
            try { sync_ptr_tables(ops, lc, gr, /*do_sync=*/true); } catch (...) { rb_ok = false; }
        }
        if (!drain_ok) {
            // P0.4 + F5.1.3: Do NOT free pending_ring or unwind active pointer-table host buffers when l_copy failed to drain!
            if (pending_ring.ptr != nullptr) {
                void *rp = pending_ring.release();
                retain_undrained_alloc_locked(rp, target_bytes, q4_mem::device, false);
            }
            for (auto &v : next_d_ptrs) {
                retain_undrained_ptr_buf_locked(std::move(v));
            }
            for (auto &v : next_vram_ptrs) {
                retain_undrained_ptr_buf_locked(std::move(v));
            }
            for (auto &v : next_vis_ptrs) {
                retain_undrained_ptr_buf_locked(std::move(v));
            }
        }
        if (!drain_ok || !rb_ok || any_prev_overwritten) {
            quarantine_all_locked();
            const uint64_t fail_gen = std::max(policy_.residency_generation(), exposed_gen_before) + 1u;
            residency_gen_.store(fail_gen, std::memory_order_release);
            structural_residency_gen_.fetch_add(1u, std::memory_order_release);
        }
        // When drain_ok == true, pending_ring is freed safely by RAII after drain.
        throw;
    }

    // All copies + pointer-table upload + fence succeeded: publish ONE coherent generation atomically,
    // then free the old ring only after the GPU has switched to the new tables!
    void *old_ring = nullptr;
    if (replacing_ring) {
        old_ring = gr.disk_ring_ptr;
        if (leased_ring) {
            // The layer's own small ring is kept beside the leased area; the area itself is never freed here.
            if (!gr.disk_ring_leased) {
                gr.disk_ring_own_ptr   = old_ring;
                gr.disk_ring_own_bytes = gr.disk_ring_bytes;
                gr.disk_ring_own_slots = gr.disk_ring_slots;
            }
            stage_arena_holder_ = static_cast<int32_t>(group);
            old_ring            = nullptr;
        } else if (gr.disk_ring_leased) {
            // The lease ends for a dedicated ring: the area stays, the layer's small ring is retired with the
            // old rings.
            old_ring               = gr.disk_ring_own_ptr;
            stage_arena_holder_    = -1;
            gr.disk_ring_own_ptr   = nullptr;
            gr.disk_ring_own_bytes = 0;
            gr.disk_ring_own_slots = 0;
        }
        gr.disk_ring_leased  = leased_ring;
        gr.disk_ring_ptr     = leased_ring ? target_ring_ptr : pending_ring.release();
        gr.disk_ring_slots   = target_slots;
        gr.disk_ring_bytes   = target_bytes;
        gr.disk_ring_missing = false;
    }
    for (size_t t = 0; t < n_t; ++t) {
        gr.tensors[t].d_ptrs.swap(next_d_ptrs[t]);
        gr.tensors[t].h_ptrs.swap(next_h_ptrs[t]);
        gr.tensors[t].d_vram_ptrs.swap(next_vram_ptrs[t]);
        gr.tensors[t].d_gpu_visible_ptrs.swap(next_vis_ptrs[t]);
    }
    gr.disk_ring_owner.swap(next_owner);
    gr.disk_ring_slot_gen.swap(next_slot_gen);
    gr.expert_ring_slot.swap(next_exp_slot);
    gr.expert_ring_gen.swap(next_exp_gen);
    gr.disk_ring_gen_seq = next_gen_seq;
    gr.disk_ring_cursor  = next_cursor;
    const uint64_t next_gen = std::max(policy_.residency_generation(), exposed_gen_before) + 1u;
    residency_gen_.store(next_gen, std::memory_order_release);
    structural_residency_gen_.fetch_add(1u, std::memory_order_release);
    if (old_ring != nullptr) {
        free_tracked(old_ring, q4_mem::device);
    }
    // Trim cold Disk-tier GGUF mmap slices from the active Windows working set (VirtualUnlock)
    // once H2D staging has completed so 200+ GiB MoE models never exhaust physical host RAM on Windows HIP.
    bool should_trim_disk_mmap = false;
#if defined(_WIN32)
    if (is_win_hip_discrete_) {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (::GlobalMemoryStatusEx(&ms)) {
            should_trim_disk_mmap = should_trim_disk_mmap_for_ram(ms.ullTotalPhys, ms.ullAvailPhys);
        }
    }
#endif
    if (should_trim_disk_mmap) {
        for (const StageOp &op : plan) {
            if (policy_.tier(group, op.e) != ExpertTier::Disk) continue;
            for (const auto &tr : gr.tensors) {
                if (tr.spec.tensor && tr.spec.tensor->data && tr.spec.slice_bytes >= 4096ull) {
                    const uint8_t *esrc =
                        tr.spec.tensor->data + static_cast<uint64_t>(op.e) * tr.spec.slice_bytes;
                    drop_mmap_pages(esrc, tr.spec.slice_bytes, 4096ull);
                }
            }
        }
    }

    // Fail closed before dispatch if any selected owned expert still lacks a validated device pointer.
    for (size_t i = 0; i < count; ++i) {
        const int32_t ei = sel[i];
        if (ei < 0) continue;
        const uint32_t e = static_cast<uint32_t>(ei);
        if (policy_.tier(group, e) == ExpertTier::Unowned) continue;
        for (const auto &tr : gr.tensors) {
            if (tr.d_ptrs[e] == nullptr) {
                throw std::runtime_error("ExpertPool::prepare_disk_experts: selected expert lacks GPU storage");
            }
        }
    }
    return true;
}

void *ExpertPool::lease_stage_arena_locked(q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
                                           uint64_t need_bytes) {
    if (stage_arena_ptr_ == nullptr || stage_arena_bytes_ == 0u || stage_arena_bytes_ < need_bytes) return nullptr;
    if (stage_arena_holder_ >= 0 && static_cast<uint32_t>(stage_arena_holder_) != group) {
        detach_stage_arena_holder_locked(ops, launch);
    }
    return stage_arena_ptr_;
}

void ExpertPool::detach_stage_arena_holder_locked(q4_dev_ops &ops, const q4_launch &launch) {
    if (stage_arena_holder_ < 0) return;
    const uint32_t h = static_cast<uint32_t>(stage_arena_holder_);
    stage_arena_holder_ = -1;
    if (h >= groups_.size()) return;
    GroupRuntime &gr = groups_[h];
    if (!gr.disk_ring_leased || gr.disk_ring_ptr != stage_arena_ptr_) return;

    const size_t n_t = gr.tensors.size();
    std::vector<std::vector<const uint8_t *>> next_d_ptrs(n_t);
    std::vector<std::vector<const uint8_t *>> next_h_ptrs(n_t);
    std::vector<std::vector<const uint8_t *>> next_vram_ptrs(
        n_t, std::vector<const uint8_t *>(gr.n_expert, nullptr));
    std::vector<std::vector<const uint8_t *>> next_vis_ptrs(
        n_t, std::vector<const uint8_t *>(gr.n_expert, nullptr));
    for (size_t t = 0; t < n_t; ++t) {
        next_d_ptrs[t] = gr.tensors[t].d_ptrs;
        next_h_ptrs[t] = gr.tensors[t].h_ptrs;
    }
    // Every expert the holder had staged into the area loses its device storage; the card's own experts
    // keep theirs. Only an expert still backed by its exact slot generation is touched (F0.2).
    for (uint32_t s = 0; s < gr.disk_ring_slots; ++s) {
        const int32_t  prev = (s < gr.disk_ring_owner.size()) ? gr.disk_ring_owner[s] : -1;
        const uint64_t sgen = (s < gr.disk_ring_slot_gen.size()) ? gr.disk_ring_slot_gen[s] : 0ull;
        if (prev < 0 || static_cast<uint32_t>(prev) >= gr.n_expert) continue;
        const uint32_t pu = static_cast<uint32_t>(prev);
        const bool exact_owner =
            (pu < gr.expert_ring_slot.size() && gr.expert_ring_slot[pu] == static_cast<int32_t>(s) &&
             pu < gr.expert_ring_gen.size() && sgen != 0ull && gr.expert_ring_gen[pu] == sgen);
        if (!exact_owner) continue;
        if (policy_.tier(h, pu) == ExpertTier::Vram) continue;
        const bool      is_disk = (policy_.tier(h, pu) == ExpertTier::Disk);
        const uintptr_t slot_lo =
            reinterpret_cast<uintptr_t>(stage_arena_ptr_) + static_cast<uintptr_t>(s) * static_cast<uintptr_t>(gr.expert_bytes);
        const uintptr_t slot_hi = slot_lo + static_cast<uintptr_t>(gr.expert_bytes);
        for (size_t t = 0; t < n_t; ++t) {
            const uintptr_t dp = reinterpret_cast<uintptr_t>(next_d_ptrs[t][pu]);
            if (dp >= slot_lo && dp < slot_hi) {
                if (is_disk) next_h_ptrs[t][pu] = nullptr;
                next_d_ptrs[t][pu] = nullptr;
            }
        }
    }
    for (size_t t = 0; t < n_t; ++t) {
        for (uint32_t e = 0; e < gr.n_expert; ++e) {
            const ExpertTier etier = policy_.tier(h, e);
            next_vram_ptrs[t][e] = (etier == ExpertTier::Vram) ? next_d_ptrs[t][e] : nullptr;
            next_vis_ptrs[t][e]  = (integrated_ || etier != ExpertTier::Ram) ? next_d_ptrs[t][e] : nullptr;
        }
    }

    const uint64_t exposed_gen_before = residency_gen_.load(std::memory_order_acquire);
    try {
        run_device_swap_fence(
            ops, launch,
            [&](const q4_launch &l_copy) {
                upload_staged_ptr_tables(ops, l_copy, gr, next_d_ptrs, next_vram_ptrs, next_vis_ptrs);
            });
    } catch (...) {
        quarantine_all_locked();
        const uint64_t fail_gen = std::max(policy_.residency_generation(), exposed_gen_before) + 1u;
        residency_gen_.store(fail_gen, std::memory_order_release);
        structural_residency_gen_.fetch_add(1u, std::memory_order_release);
        throw;
    }
    for (size_t t = 0; t < n_t; ++t) {
        gr.tensors[t].d_ptrs.swap(next_d_ptrs[t]);
        gr.tensors[t].h_ptrs.swap(next_h_ptrs[t]);
        gr.tensors[t].d_vram_ptrs.swap(next_vram_ptrs[t]);
        gr.tensors[t].d_gpu_visible_ptrs.swap(next_vis_ptrs[t]);
    }
    gr.disk_ring_leased    = false;
    gr.disk_ring_ptr       = gr.disk_ring_own_ptr;
    gr.disk_ring_bytes     = gr.disk_ring_own_bytes;
    gr.disk_ring_slots     = gr.disk_ring_own_slots;
    gr.disk_ring_own_ptr   = nullptr;
    gr.disk_ring_own_bytes = 0;
    gr.disk_ring_own_slots = 0;
    if (gr.disk_ring_slots > 0u) {
        gr.disk_ring_owner.assign(gr.disk_ring_slots, -1);
        gr.disk_ring_slot_gen.assign(gr.disk_ring_slots, 0ull);
    } else {
        gr.disk_ring_ptr   = nullptr;
        gr.disk_ring_bytes = 0;
        gr.disk_ring_owner.clear();
        gr.disk_ring_slot_gen.clear();
    }
    std::fill(gr.expert_ring_slot.begin(), gr.expert_ring_slot.end(), -1);
    std::fill(gr.expert_ring_gen.begin(), gr.expert_ring_gen.end(), 0ull);
    gr.disk_ring_cursor = 0;
    residency_gen_.store(std::max(policy_.residency_generation(), exposed_gen_before) + 1u, std::memory_order_release);
    structural_residency_gen_.fetch_add(1u, std::memory_order_release);
}

void ExpertPool::account_pageable_ram_tier_locked() noexcept {
    const uint64_t now = policy_.stats().ram_bytes;
    if (now >= pageable_ram_tier_counted_) {
        g_pageable_ram_tier_bytes.fetch_add(now - pageable_ram_tier_counted_, std::memory_order_acq_rel);
    } else {
        g_pageable_ram_tier_bytes.fetch_sub(pageable_ram_tier_counted_ - now, std::memory_order_acq_rel);
    }
    pageable_ram_tier_counted_ = now;
}

uint64_t ExpertPool::test_pageable_ram_tier_bytes_held() noexcept {
    return g_pageable_ram_tier_bytes.load(std::memory_order_acquire);
}

void ExpertPool::test_add_pageable_ram_tier_bytes_held(int64_t delta) noexcept {
    if (delta >= 0) {
        g_pageable_ram_tier_bytes.fetch_add(static_cast<uint64_t>(delta), std::memory_order_acq_rel);
    } else {
        g_pageable_ram_tier_bytes.fetch_sub(static_cast<uint64_t>(-(delta + 1)) + 1u, std::memory_order_acq_rel);
    }
}

uint32_t ExpertPool::note_and_rebalance(q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
                                        const int32_t *sel, size_t count, uint32_t max_swaps,
                                        uint64_t min_lead) {
    ScopedDmaLease              dlk(this, dma_lease_mtx_);
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!async_flights_.empty()) {
        drain_async_swaps_locked(ops, launch);
    }
    return rebalance_locked(ops, launch, group, sel, count, max_swaps, min_lead);
}

bool ExpertPool::ensure_async_swap_resources_locked(q4_dev_ops &ops, uint64_t expert_bytes, size_t max_tbl_bytes) {
    if (integrated_ || expert_bytes == 0u || max_tbl_bytes == 0u) return false;
    const uint64_t eb = align_up(expert_bytes);

    // 1. Allocate/grow pinned pointer-table staging ring (3 tables per tensor per group).
    const uint64_t need_tbl = align_up(static_cast<uint64_t>(max_tbl_bytes) * 3ull);
    if (async_tbl_ring_.empty() || async_tbl_slot_bytes_ < need_tbl) {
        for (auto &rs : async_tbl_ring_) {
            if (rs.ev_used >= 0) {
                try {
                    if (!ops.event_done(rs.ev_used)) q4_dev_wait(ops, rs.ev_used);
                    ops.event_free(rs.ev_used);
                } catch (...) {}
                rs.ev_used = -1;
            }
            if (rs.h_ptr != nullptr) {
                free_tracked(rs.h_ptr, q4_mem::host_pinned);
                rs.h_ptr = nullptr;
            }
        }
        async_tbl_ring_.clear();
        async_tbl_slot_bytes_ = 0;
        async_tbl_cursor_     = 0;

        std::vector<AsyncPtrTableRingSlot> ring(kAsyncTblRing);
        bool ok = true;
        for (uint32_t i = 0; i < kAsyncTblRing; ++i) {
            ring[i].h_ptr = try_alloc_aux_pinned_locked(static_cast<size_t>(need_tbl));
            if (!ring[i].h_ptr) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            for (auto &rs : ring) {
                if (rs.h_ptr != nullptr) free_tracked(rs.h_ptr, q4_mem::host_pinned);
            }
            return false;
        }
        async_tbl_ring_       = std::move(ring);
        async_tbl_slot_bytes_ = need_tbl;
    }

    // 2. Ensure per-eb contiguous pinned spare RAM slots (enables 5 ns zero-copy pointer swap +
    //    coalesced D2H with exact slot_bytes == gr.expert_bytes across mixed-quant layers!).
    uint32_t existing_for_eb = 0u;
    for (const auto &sp : async_spare_slots_) {
        if (sp.slot_bytes == eb) ++existing_for_eb;
    }
    if (existing_for_eb < 2u) {
        // Keep spare pool bounded to <= 8 slots per distinct eb (<= 128 MiB/bucket) so prefill chunks
        // can warm hot experts in flight across layers, with 4-slot and 2-slot fallbacks under tight RAM.
        uint32_t n_slots = 8u;
        constexpr uint64_t kMaxBucketBytes = 128ull << 20;
        if (eb * static_cast<uint64_t>(n_slots) > kMaxBucketBytes) {
            n_slots = static_cast<uint32_t>(std::max<uint64_t>(2ull, kMaxBucketBytes / eb));
        }
        n_slots = std::min<uint32_t>(n_slots, 8u);

        const uint64_t total_b = eb * static_cast<uint64_t>(n_slots);
        void *slab_p = nullptr;
        uint64_t reserved_b = 0;
        q4_mem   slab_kind  = q4_mem::host_mapped;
        bool     slab_ok    = false;
        if (shared_ram_budget_) {
            if (shared_ram_budget_->try_reserve(total_b)) {
                reserved_b = total_b;
            }
        }
        if (!shared_ram_budget_ || reserved_b == total_b) {
            try {
                slab_p  = alloc_tracked(static_cast<size_t>(total_b), q4_mem::host_mapped);
                slab_ok = (slab_p != nullptr);
            } catch (...) {
                slab_p  = nullptr;
                slab_ok = false;
            }
            if (!slab_ok && reserved_b > 0u && shared_ram_budget_) {
                shared_ram_budget_->release(reserved_b);
                reserved_b = 0;
            }
        }
        if (!slab_ok) {
            // Try smaller 2-slot fallback if full 4-slot slab could not be reserved from expert budget.
            n_slots = 2u;
            const uint64_t fb_b = eb * 2ull;
            if (!shared_ram_budget_ || shared_ram_budget_->try_reserve(fb_b)) {
                reserved_b = shared_ram_budget_ ? fb_b : 0u;
                try {
                    slab_p  = alloc_tracked(static_cast<size_t>(fb_b), q4_mem::host_mapped);
                    slab_ok = (slab_p != nullptr);
                } catch (...) {
                    slab_p  = nullptr;
                    slab_ok = false;
                }
                if (!slab_ok && reserved_b > 0u && shared_ram_budget_) {
                    shared_ram_budget_->release(reserved_b);
                    reserved_b = 0;
                }
            }
        }
        if (!slab_ok) {
            // When expert RAM cap is 100% full (e.g. exact-fit --ram-gb), allocate 2-slot async
            // swap scratch from auxiliary pinned memory (still strictly bounded by OS pin cap!).
            n_slots    = 2u;
            reserved_b = 0;
            slab_kind  = q4_mem::host_pinned;
            const uint64_t fb_b = eb * 2ull;
            try {
                slab_p  = alloc_tracked(static_cast<size_t>(fb_b), q4_mem::host_pinned);
                slab_ok = (slab_p != nullptr);
            } catch (...) {
                slab_p  = nullptr;
                slab_ok = false;
            }
        }
        if (!slab_ok || slab_p == nullptr) return false;

        const uint64_t alloc_b = eb * static_cast<uint64_t>(n_slots);
        uint8_t *base_hp       = static_cast<uint8_t *>(slab_p);
        uint8_t *base_dp =
            (slab_kind == q4_mem::host_mapped) ? resolve_mapped_dev_ptr_locked(ops, base_hp) : nullptr;
        int32_t  cid           = -1;
        try {
            cid = register_chunk_locked(
                AllocChunk{slab_p, alloc_b, slab_kind, /*pageable=*/false, /*live_refs=*/1u,
                           reserved_b, /*temp_borrow=*/false, /*ram_is_pageable_budget=*/false});
        } catch (...) {
            free_tracked(slab_p, slab_kind);
            if (reserved_b > 0u && shared_ram_budget_) shared_ram_budget_->release(reserved_b);
            throw;
        }
        pinned_ram_bytes_ += alloc_b;
        if (pinned_ram_bytes_ > pinned_ram_peak_bytes_) {
            pinned_ram_peak_bytes_ = pinned_ram_bytes_;
        }
        const RamStorageKind sk =
            (base_dp != nullptr) ? RamStorageKind::HostMapped : RamStorageKind::HostPinned;
        async_spare_slots_.reserve(async_spare_slots_.size() + n_slots);
        for (uint32_t i = 0; i < n_slots; ++i) {
            AsyncSpareSlot s{};
            s.host_ptr   = base_hp + static_cast<uint64_t>(i) * eb;
            s.dev_ptr    = (base_dp != nullptr) ? (base_dp + static_cast<uint64_t>(i) * eb) : nullptr;
            s.slot_bytes = eb;
            s.kind       = sk;
            s.chunk_id   = cid;
            s.in_use     = false;
            async_spare_slots_.push_back(s);
        }
        if (eb > async_spare_eb_) async_spare_eb_ = eb;
    }
    return !async_spare_slots_.empty() && !async_tbl_ring_.empty();
}

uint32_t ExpertPool::commit_async_flight_locked(q4_dev_ops &ops, const q4_launch &launch, AsyncSwapFlight &flight) {
    if (flight.ev_done >= 0) {
        try { ops.event_free(flight.ev_done); } catch (...) {}
        flight.ev_done = -1;
    }
    if (flight.group >= groups_.size() || flight.items.empty()) {
        for (const auto &it : flight.items) {
            if (it.spare_idx >= 0 && static_cast<size_t>(it.spare_idx) < async_spare_slots_.size()) {
                async_spare_slots_[static_cast<size_t>(it.spare_idx)].in_use = false;
            }
            if (it.bounce_idx >= 0 && static_cast<size_t>(it.bounce_idx) < async_spare_slots_.size()) {
                async_spare_slots_[static_cast<size_t>(it.bounce_idx)].in_use = false;
            }
        }
        flight.items.clear();
        return 0u;
    }

    auto &gr            = groups_[flight.group];
    const size_t   n_t  = gr.tensors.size();
    const uint64_t eb   = gr.expert_bytes;
    const uint64_t gen0 = residency_gen_.load(std::memory_order_acquire);
    uint32_t       done = 0u;

    // Phase 1 (Switch completed): O(1) host pointer swap + policy commit (ZERO host memcpy for pinned slots!).
    for (const auto &it : flight.items) {
        auto &spare = async_spare_slots_[static_cast<size_t>(it.spare_idx)];
        const uint32_t rslot = static_cast<uint32_t>(it.hot_ram_slot);
        uint8_t *cold_ram_hp = nullptr;
        uint8_t *cold_ram_dp = nullptr;

        if (it.hot_kind == RamStorageKind::Pageable) {
            // Copy evicted cold expert from pinned spare into pageable RAM slot so pinned/pageable invariants hold.
            std::memcpy(it.hot_ram_ptr, spare.host_ptr, static_cast<size_t>(eb));
            cold_ram_hp = it.hot_ram_ptr;
            cold_ram_dp = nullptr;
        } else {
            // Pinned RAM slot: 5 ns zero-copy pointer exchange!
            std::swap(gr.ram_slot_ptrs[rslot], spare.host_ptr);
            std::swap(gr.ram_slot_dev_ptrs[rslot], spare.dev_ptr);
            std::swap(gr.ram_slot_kind[rslot], spare.kind);
            std::swap(gr.ram_slot_chunk[rslot], spare.chunk_id);
            cold_ram_hp = gr.ram_slot_ptrs[rslot];
            cold_ram_dp = gr.ram_slot_dev_ptrs[rslot];
        }
        spare.in_use = false;
        if (it.bounce_idx >= 0 && static_cast<size_t>(it.bounce_idx) < async_spare_slots_.size()) {
            async_spare_slots_[static_cast<size_t>(it.bounce_idx)].in_use = false;
        }

        if (policy_.apply_swap(it.sw)) {
            detach_ring_owner_locked(gr, it.sw.hot_expert);
            detach_ring_owner_locked(gr, it.sw.cold_expert);
            uint64_t off = 0;
            for (auto &tr : gr.tensors) {
                const uint8_t *cold_dev = (cold_ram_dp != nullptr) ? (cold_ram_dp + off) : nullptr;
                tr.h_ptrs[it.sw.hot_expert]  = it.vram_ptr + off;
                tr.d_ptrs[it.sw.hot_expert]  = it.vram_ptr + off;
                tr.h_ptrs[it.sw.cold_expert] = cold_ram_hp + off;
                tr.d_ptrs[it.sw.cold_expert] = cold_dev;
                if (tr.d_vram_ptr_table != nullptr && tr.d_vram_ptrs.size() == gr.n_expert) {
                    tr.d_vram_ptrs[it.sw.hot_expert]  = it.vram_ptr + off;
                    tr.d_vram_ptrs[it.sw.cold_expert] = nullptr;
                }
                if (tr.d_gpu_visible_ptr_table != nullptr && tr.d_gpu_visible_ptrs.size() == gr.n_expert) {
                    tr.d_gpu_visible_ptrs[it.sw.hot_expert]  = it.vram_ptr + off;
                    tr.d_gpu_visible_ptrs[it.sw.cold_expert] = integrated_ ? cold_dev : nullptr;
                }
                off += tr.spec.aligned_bytes;
            }
            for (auto &ds : dma_stage_slots_) {
                if (ds.group == flight.group &&
                    (ds.expert == it.sw.hot_expert || ds.expert == it.sw.cold_expert)) {
                    ds = DmaStageSlot{};
                }
            }
            ++done;
        }
    }
    flight.items.clear();

    if (done == 0u) return 0u;

    // Phase 2 (Flush pointer table): non-blocking async H2D from pinned ring directly on `launch`
    // (strictly ordered before the next kernel on `launch`, ZERO ops.sync()!).
    const size_t tbl_bytes = static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *);
    const size_t need_ring = n_t * tbl_bytes * 3u;
    if (!async_tbl_ring_.empty() && async_tbl_slot_bytes_ >= static_cast<uint64_t>(need_ring)) {
        auto &rslot = async_tbl_ring_[async_tbl_cursor_++ % static_cast<uint32_t>(async_tbl_ring_.size())];
        if (rslot.ev_used >= 0) {
            if (!ops.event_done(rslot.ev_used)) {
                q4_dev_wait(ops, rslot.ev_used);
            }
            ops.event_free(rslot.ev_used);
            rslot.ev_used = -1;
        }
        uint8_t *dst_h = static_cast<uint8_t *>(rslot.h_ptr);
        size_t   off_h = 0u;
        for (size_t t = 0; t < n_t; ++t) {
            auto &tr = gr.tensors[t];
            if (tr.d_ptr_table != nullptr) {
                std::memcpy(dst_h + off_h, tr.d_ptrs.data(), tbl_bytes);
                ops.copy(launch, tr.d_ptr_table, dst_h + off_h, tbl_bytes);
                off_h += tbl_bytes;
                if (tr.d_vram_ptr_table != nullptr && tr.d_vram_ptrs.size() == gr.n_expert) {
                    std::memcpy(dst_h + off_h, tr.d_vram_ptrs.data(), tbl_bytes);
                    ops.copy(launch, tr.d_vram_ptr_table, dst_h + off_h, tbl_bytes);
                    off_h += tbl_bytes;
                }
                if (tr.d_gpu_visible_ptr_table != nullptr && tr.d_gpu_visible_ptrs.size() == gr.n_expert) {
                    std::memcpy(dst_h + off_h, tr.d_gpu_visible_ptrs.data(), tbl_bytes);
                    ops.copy(launch, tr.d_gpu_visible_ptr_table, dst_h + off_h, tbl_bytes);
                    off_h += tbl_bytes;
                }
            }
        }
        rslot.ev_used = ops.event_record(launch);
    } else {
        sync_ptr_tables(ops, launch, gr, /*do_sync=*/true);
    }

    invalidate_access_cache_locked();
    residency_gen_.store(std::max(policy_.residency_generation(), gen0 + 1u), std::memory_order_release);
    return done;
}

uint32_t ExpertPool::poll_async_swaps_locked(q4_dev_ops &ops, const q4_launch &launch, uint32_t target_group,
                                             bool wait_target) {
    if (async_flights_.empty()) return 0u;
    uint32_t committed = 0u;
    size_t   keep_n    = 0u;
    for (size_t i = 0; i < async_flights_.size(); ++i) {
        auto &fl = async_flights_[i];
        const bool is_target = (target_group != UINT32_MAX && fl.group == target_group);
        bool ready = (fl.ev_done < 0) || ops.event_done(fl.ev_done);
        if (!ready && is_target && wait_target) {
            q4_dev_wait(ops, fl.ev_done);
            ready = true;
        }
        if (ready) {
            committed += commit_async_flight_locked(ops, launch, fl);
        } else {
            if (keep_n != i) async_flights_[keep_n] = std::move(fl);
            ++keep_n;
        }
    }
    async_flights_.resize(keep_n);
    return committed;
}

void ExpertPool::drain_async_swaps_locked(q4_dev_ops &ops, const q4_launch &launch) {
    if (async_flights_.empty()) return;
    for (auto &fl : async_flights_) {
        if (fl.ev_done >= 0 && !ops.event_done(fl.ev_done)) {
            q4_dev_wait(ops, fl.ev_done);
        }
        (void) commit_async_flight_locked(ops, launch, fl);
    }
    async_flights_.clear();
}

uint32_t ExpertPool::queue_async_swaps_locked(q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
                                              const int32_t *sel, size_t count, uint32_t max_swaps,
                                              double min_heat_margin, bool record_picks_now) {
    throw_if_poisoned();
    if (corrupted_.load(std::memory_order_acquire) || is_quarantined_locked()) {
        throw std::runtime_error("ExpertPool::note_and_queue_async_swaps: pool quarantined or corrupted");
    }
    if (!finalized_ || group >= groups_.size() || !sel || count == 0u) return 0u;
    ensure_not_quarantined_locked(static_cast<int32_t>(group));

    // Phase 1+2 opportunistic retirement: commit ANY completed flights across all groups right now
    // so spare pinned slots recycle continuously without ever stalling decode.
    uint32_t committed = poll_async_swaps_locked(ops, launch, UINT32_MAX, /*wait_target=*/false);

    auto &gr = groups_[group];
    for (size_t i = 0; i < count; ++i) {
        if (sel[i] >= static_cast<int32_t>(gr.n_expert)) {
            throw std::out_of_range("ExpertPool::note_and_queue_async_swaps: expert id out of range");
        }
    }
    if (record_picks_now) {
        policy_.record_picks(group, sel, count);
    }
    if (max_swaps == 0u || integrated_ || gr.vram_slot_ptrs.empty() || gr.ram_slot_ptrs.empty() ||
        gr.expert_bytes == 0u || vision_borrow_active_.load(std::memory_order_acquire)) {
        return committed;
    }

    // At most 1 in-flight batch per group at a time.
    for (const auto &fl : async_flights_) {
        if (fl.group == group) return committed;
    }

    uint64_t hyst_skips = 0;
    const uint32_t cap_sw = (count > 64u) ? 8u : 2u;
    const auto swaps = policy_.propose_swaps_lazy_decay(
        group, sel, count, std::min<uint32_t>(max_swaps, cap_sw), min_heat_margin, &hyst_skips, nullptr);
    if (hyst_skips > 0) policy_.note_hysteresis_skips(hyst_skips);
    if (swaps.empty()) return committed;

    const size_t group_tbl_bytes =
        gr.tensors.size() * static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *);
    if (!ensure_async_swap_resources_locked(ops, gr.expert_bytes, group_tbl_bytes)) {
        return committed;
    }

    // Gather free spare pinned slots matching exact expert_bytes (enforces 100% safe 5 ns swap
    // across mixed-quant layers like GLM-5.3 IQ2_XXS vs IQ2_S vs IQ3_XXS).
    const uint64_t need_eb = align_up(gr.expert_bytes);
    std::vector<int32_t> free_spares;
    free_spares.reserve(async_spare_slots_.size());
    for (size_t i = 0; i < async_spare_slots_.size(); ++i) {
        if (!async_spare_slots_[i].in_use && async_spare_slots_[i].slot_bytes == need_eb) {
            free_spares.push_back(static_cast<int32_t>(i));
        }
    }
    if (free_spares.empty()) return committed;

    std::vector<AsyncSwapItem> items;
    items.reserve(swaps.size());
    size_t sp_cursor = 0u;
    for (const ExpertSwap &sw : swaps) {
        const int32_t hot_rslot  = policy_.slot(group, sw.hot_expert);
        const int32_t cold_vslot = policy_.slot(group, sw.cold_expert);
        if (hot_rslot < 0 || cold_vslot < 0) continue;
        if (static_cast<size_t>(hot_rslot) >= gr.ram_slot_ptrs.size() ||
            static_cast<size_t>(cold_vslot) >= gr.vram_slot_ptrs.size()) {
            continue;
        }
        uint8_t *ram_hp = gr.ram_slot_ptrs[static_cast<size_t>(hot_rslot)];
        uint8_t *vram_p = gr.vram_slot_ptrs[static_cast<size_t>(cold_vslot)];
        if (!ram_hp || !vram_p) continue;
        const RamStorageKind rk = (static_cast<size_t>(hot_rslot) < gr.ram_slot_kind.size())
                                      ? gr.ram_slot_kind[static_cast<size_t>(hot_rslot)]
                                      : RamStorageKind::HostMapped;
        const size_t need_sp = (rk == RamStorageKind::Pageable) ? 2u : 1u;
        if (sp_cursor + need_sp > free_spares.size()) break;

        AsyncSwapItem it{};
        it.sw             = sw;
        it.hot_ram_slot   = hot_rslot;
        it.cold_vram_slot = cold_vslot;
        it.spare_idx      = free_spares[sp_cursor++];
        it.bounce_idx     = (rk == RamStorageKind::Pageable) ? free_spares[sp_cursor++] : -1;
        it.vram_ptr       = vram_p;
        it.hot_ram_ptr    = ram_hp;
        it.hot_ram_dev    = (static_cast<size_t>(hot_rslot) < gr.ram_slot_dev_ptrs.size())
                                ? gr.ram_slot_dev_ptrs[static_cast<size_t>(hot_rslot)]
                                : nullptr;
        it.hot_kind       = rk;
        it.hot_ram_chunk  = (static_cast<size_t>(hot_rslot) < gr.ram_slot_chunk.size())
                                ? gr.ram_slot_chunk[static_cast<size_t>(hot_rslot)]
                                : -1;
        items.push_back(it);
    }
    if (items.empty()) return committed;

    // Sort by VRAM slot ascending so contiguous same-chunk runs coalesce into fewer DMA transfers.
    if (items.size() > 1u) {
        std::sort(items.begin(), items.end(), [](const AsyncSwapItem &a, const AsyncSwapItem &b) {
            return a.cold_vram_slot < b.cold_vram_slot;
        });
    }

    // Phase 3 (Queue coalesced async D2H + H2D on q4_queue_copy): ZERO ops.sync()!
    const uint64_t eb = gr.expert_bytes;
    q4_launch l_copy  = launch;
    l_copy.queue      = q4_queue_copy;

    // Prepare pinned H2D source pointers (copying pageable source into pinned bounce slot if needed).
    std::vector<uint8_t *> h2d_src(items.size(), nullptr);
    for (size_t i = 0; i < items.size(); ++i) {
        if (items[i].hot_kind == RamStorageKind::Pageable) {
            uint8_t *bp = async_spare_slots_[static_cast<size_t>(items[i].bounce_idx)].host_ptr;
            std::memcpy(bp, items[i].hot_ram_ptr, static_cast<size_t>(eb));
            h2d_src[i] = bp;
        } else {
            h2d_src[i] = items[i].hot_ram_ptr;
        }
    }

    int ev_go = -1;
    AsyncSwapFlight fl{};
    fl.group = group;
    try {
        // Fence copy stream after compute stream finishes reading this layer's VRAM slots (device-side wait).
        ev_go = ops.event_record(launch);
        ops.event_wait(l_copy, ev_go);
        ops.event_free(ev_go);
        ev_go = -1;

        auto vram_chunk_of = [&](size_t idx) -> int32_t {
            const size_t vs = static_cast<size_t>(items[idx].cold_vram_slot);
            return (vs < gr.vram_slot_chunk.size()) ? gr.vram_slot_chunk[vs] : -1;
        };
        auto h2d_chunk_of = [&](size_t idx) -> int32_t {
            return (items[idx].hot_kind == RamStorageKind::Pageable)
                       ? async_spare_slots_[static_cast<size_t>(items[idx].bounce_idx)].chunk_id
                       : items[idx].hot_ram_chunk;
        };

        // D2H: cold VRAM -> pinned spare slot (coalesce contiguous same-chunk runs).
        for (size_t i = 0; i < items.size();) {
            const int32_t vc0 = vram_chunk_of(i);
            const int32_t sc0 = async_spare_slots_[static_cast<size_t>(items[i].spare_idx)].chunk_id;
            uint8_t *const sp0 = async_spare_slots_[static_cast<size_t>(items[i].spare_idx)].host_ptr;
            size_t run = 1u;
            while (i + run < items.size()) {
                const size_t j = i + run;
                const int32_t vcj = vram_chunk_of(j);
                const int32_t scj = async_spare_slots_[static_cast<size_t>(items[j].spare_idx)].chunk_id;
                if (vc0 >= 0 && vcj == vc0 && sc0 >= 0 && scj == sc0 &&
                    items[j].vram_ptr == items[i].vram_ptr + static_cast<uint64_t>(run) * eb &&
                    async_spare_slots_[static_cast<size_t>(items[j].spare_idx)].host_ptr ==
                        sp0 + static_cast<uint64_t>(run) * eb) {
                    ++run;
                } else {
                    break;
                }
            }
            ops.copy(l_copy, sp0, items[i].vram_ptr, static_cast<size_t>(eb * static_cast<uint64_t>(run)));
            i += run;
        }

        // H2D: hot RAM (or pinned bounce) -> VRAM slot (coalesce contiguous same-chunk runs).
        for (size_t i = 0; i < items.size();) {
            const int32_t vc0 = vram_chunk_of(i);
            const int32_t hc0 = h2d_chunk_of(i);
            size_t run = 1u;
            while (i + run < items.size()) {
                const size_t j = i + run;
                const int32_t vcj = vram_chunk_of(j);
                const int32_t hcj = h2d_chunk_of(j);
                if (vc0 >= 0 && vcj == vc0 && hc0 >= 0 && hcj == hc0 &&
                    items[j].vram_ptr == items[i].vram_ptr + static_cast<uint64_t>(run) * eb &&
                    h2d_src[j] == h2d_src[i] + static_cast<uint64_t>(run) * eb) {
                    ++run;
                } else {
                    break;
                }
            }
            ops.copy(l_copy, items[i].vram_ptr, h2d_src[i], static_cast<size_t>(eb * static_cast<uint64_t>(run)));
            i += run;
        }

        fl.ev_done = ops.event_record(l_copy);
        fl.items   = std::move(items);
        for (const auto &it : fl.items) {
            async_spare_slots_[static_cast<size_t>(it.spare_idx)].in_use = true;
            if (it.bounce_idx >= 0) {
                async_spare_slots_[static_cast<size_t>(it.bounce_idx)].in_use = true;
            }
        }
        async_flights_.push_back(std::move(fl));
        ++total_swap_fences_;
        ++per_device_fences_[dev_];
    } catch (...) {
        if (ev_go >= 0) {
            try { ops.event_free(ev_go); } catch (...) {}
        }
        if (fl.ev_done >= 0) {
            try { ops.event_free(fl.ev_done); } catch (...) {}
        }
        try { ops.sync(l_copy); } catch (...) { quarantine_all_locked(); }
        throw;
    }
    return committed;
}

uint32_t ExpertPool::poll_async_swaps(q4_dev_ops &ops, const q4_launch &launch, uint32_t target_group) {
    ScopedDmaLease              dlk(this, dma_lease_mtx_);
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!finalized_ || async_flights_.empty()) return 0u;
    return poll_async_swaps_locked(ops, launch, target_group, /*wait_target=*/(target_group != UINT32_MAX));
}

uint32_t ExpertPool::note_and_queue_async_swaps(q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
                                                const int32_t *sel, size_t count, uint32_t max_swaps,
                                                double min_heat_margin, bool record_picks_now) {
    ScopedDmaLease              dlk(this, dma_lease_mtx_);
    std::lock_guard<std::mutex> lk(pool_mtx_);
    return queue_async_swaps_locked(ops, launch, group, sel, count, max_swaps, min_heat_margin, record_picks_now);
}

void ExpertPool::drain_async_swaps(q4_dev_ops &ops, const q4_launch &launch) {
    ScopedDmaLease              dlk(this, dma_lease_mtx_);
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!finalized_ || async_flights_.empty()) return;
    drain_async_swaps_locked(ops, launch);
}

uint32_t ExpertPool::rebalance_locked(q4_dev_ops &ops, const q4_launch &launch, uint32_t group,
                                      const int32_t *sel, size_t count, uint32_t max_swaps,
                                      uint64_t min_lead) {
    throw_if_poisoned();
    invalidate_access_cache_locked();
    if (corrupted_.load(std::memory_order_acquire) || is_quarantined_locked()) {
        throw std::runtime_error("ExpertPool::note_and_rebalance: pool quarantined or corrupted after prior failure");
    }
    if (!finalized_ || group >= groups_.size() || !sel || count == 0) return 0;
    ensure_not_quarantined_locked(static_cast<int32_t>(group));
    if (vision_borrow_active_.load(std::memory_order_acquire)) {
        throw std::runtime_error("ExpertPool::note_and_rebalance: blocked while a VisionVramLease is active");
    }
    auto &gr = groups_[group];
    for (size_t i = 0; i < count; ++i) {
        if (sel[i] >= static_cast<int32_t>(gr.n_expert)) {
            throw std::out_of_range("ExpertPool::note_and_rebalance: expert id out of range");
        }
    }
    policy_.record_picks(group, sel, count);
    if (gr.vram_slot_ptrs.empty() || gr.ram_slot_ptrs.empty()) return 0;

    uint64_t hyst_skips = 0;
    const auto swaps = policy_.propose_swaps(group, sel, count, max_swaps, min_lead, &hyst_skips);
    if (hyst_skips > 0) policy_.note_hysteresis_skips(hyst_skips);
    if (swaps.empty()) return 0;

    const size_t n_sw = swaps.size();
    if (gr.expert_bytes == 0u || static_cast<uint64_t>(n_sw) > (UINT64_MAX / gr.expert_bytes)) {
        throw std::overflow_error("ExpertPool::rebalance_locked: swap stage size overflow");
    }
    const uint64_t need_stage = gr.expert_bytes * static_cast<uint64_t>(n_sw);
    uint8_t *swap_stage       = nullptr;
    uint64_t swap_stage_cap   = 0u;
    if (!integrated_ && ops_ != nullptr && need_stage <= (64ull << 20)) {
        if (swap_tmp_pinned_bytes_ < need_stage) {
            ScopedTrackedAlloc new_pin(nullptr, [this](void *&p) { free_tracked(p, q4_mem::host_pinned); });
            try {
                new_pin.ptr = alloc_tracked(static_cast<size_t>(need_stage), q4_mem::host_pinned);
            } catch (...) {
                new_pin.ptr = nullptr;
            }
            if (new_pin.ptr != nullptr) {
                if (swap_tmp_pinned_ != nullptr) {
                    q4_launch lc = launch;
                    lc.queue     = q4_queue_copy;
                    bool drain_ok = true;
                    try { ops.sync(launch); } catch (...) { drain_ok = false; }
                    try { ops.sync(lc); } catch (...) { drain_ok = false; }
                    if (!drain_ok) {
                        quarantine_all_locked();
                        throw std::runtime_error(
                            "ExpertPool::rebalance_locked: failed to drain queues before growing swap_tmp_pinned_");
                    }
                    free_tracked(swap_tmp_pinned_, q4_mem::host_pinned);
                }
                swap_tmp_pinned_       = new_pin.release();
                swap_tmp_pinned_bytes_ = need_stage;
            }
        }
        // F0.1: NEVER reuse a retained pinned buffer whose capacity is below one complete expert!
        if (swap_tmp_pinned_ != nullptr && swap_tmp_pinned_bytes_ >= gr.expert_bytes) {
            swap_stage     = static_cast<uint8_t *>(swap_tmp_pinned_);
            swap_stage_cap = swap_tmp_pinned_bytes_;
        }
    }
    const bool multi_slot_stage = (swap_stage != nullptr && swap_stage_cap >= need_stage);
    if (swap_stage == nullptr || swap_stage_cap < gr.expert_bytes) {
        if (swap_tmp_.size() < static_cast<size_t>(gr.expert_bytes)) {
            swap_tmp_.resize(static_cast<size_t>(gr.expert_bytes));
        }
        swap_stage     = swap_tmp_.data();
        swap_stage_cap = static_cast<uint64_t>(swap_tmp_.size());
    }
    if (swap_stage == nullptr || swap_stage_cap < (multi_slot_stage ? need_stage : gr.expert_bytes)) {
        throw std::runtime_error("ExpertPool::rebalance_locked: swap staging buffer undersized");
    }

    struct PendingSwap {
        ExpertSwap sw;
        uint8_t   *ram_ptr       = nullptr;
        uint8_t   *ram_dev_ptr   = nullptr;
        uint8_t   *vram_ptr      = nullptr;
        uint8_t   *stage_i       = nullptr;
        bool       d2h_attempted = false;
        bool       d2h_verified  = false;
        bool       h2d_attempted = false;
    };
    std::vector<PendingSwap> pending;
    pending.reserve(n_sw);
    size_t slot_idx = 0u;
    for (const ExpertSwap &sw : swaps) {
        const int32_t hot_ram_slot   = policy_.slot(group, sw.hot_expert);
        const int32_t cold_vram_slot = policy_.slot(group, sw.cold_expert);
        if (hot_ram_slot < 0 || cold_vram_slot < 0) continue;
        if (static_cast<uint32_t>(hot_ram_slot) >= gr.ram_slot_ptrs.size() ||
            static_cast<uint32_t>(cold_vram_slot) >= gr.vram_slot_ptrs.size()) {
            continue;
        }
        uint8_t *ram_ptr     = gr.ram_slot_ptrs[static_cast<uint32_t>(hot_ram_slot)];
        uint8_t *ram_dev_ptr = (static_cast<uint32_t>(hot_ram_slot) < gr.ram_slot_dev_ptrs.size())
                                   ? gr.ram_slot_dev_ptrs[static_cast<uint32_t>(hot_ram_slot)]
                                   : nullptr;
        uint8_t *vram_ptr    = gr.vram_slot_ptrs[static_cast<uint32_t>(cold_vram_slot)];
        if (!ram_ptr || !vram_ptr) continue;
        uint8_t *stage_i = multi_slot_stage ? (swap_stage + slot_idx * static_cast<size_t>(gr.expert_bytes))
                                            : swap_stage;
        ++slot_idx;
        pending.push_back(PendingSwap{sw, ram_ptr, ram_dev_ptr, vram_ptr, stage_i, false, false, false});
    }
    if (pending.empty()) return 0;

    auto commit_one_swap_locked = [&](const PendingSwap &ps) noexcept {
        policy_.apply_swap(ps.sw);
        // F0.2: Detach ring ownership on EVERY tier change (promotion & eviction)!
        detach_ring_owner_locked(gr, ps.sw.hot_expert);
        detach_ring_owner_locked(gr, ps.sw.cold_expert);
        uint64_t off = 0;
        for (auto &tr : gr.tensors) {
            tr.h_ptrs[ps.sw.hot_expert]  = ps.vram_ptr + off;
            tr.d_ptrs[ps.sw.hot_expert]  = ps.vram_ptr + off;
            tr.h_ptrs[ps.sw.cold_expert] = ps.ram_ptr + off;
            tr.d_ptrs[ps.sw.cold_expert] = (ps.ram_dev_ptr != nullptr) ? (ps.ram_dev_ptr + off) : nullptr;
            off += tr.spec.aligned_bytes;
        }
        for (auto &ds : dma_stage_slots_) {
            if (ds.group == group && (ds.expert == ps.sw.hot_expert || ds.expert == ps.sw.cold_expert)) {
                ds = DmaStageSlot{};
            }
        }
    };

    const size_t   n_t                = gr.tensors.size();
    const uint64_t exposed_gen_before = residency_gen_.load(std::memory_order_acquire);
    uint32_t       done               = 0;

    // #2166 Per-Device Swap Event Fence with 2-phase transactional rollback (P0.4):
    //   Phase 1: Save hot RAM -> stage_i; mark d2h_attempted BEFORE copy; D2H cold VRAM -> RAM; sync(l_copy)
    //            (proves ram_ptr holds complete original cold expert while vram_ptr is still untouched!).
    //   Phase 2: Mark h2d_attempted BEFORE copy; H2D hot stage_i -> VRAM; upload tables; sync(l_copy).
    // On ANY throw (including post-copy throw!), both originals are independently preserved and restored, or
    // the entire pool is quarantined if rollback/drain/fence fails.
    if (multi_slot_stage) {
        std::vector<std::vector<const uint8_t *>> next_d_ptrs(n_t);
        std::vector<std::vector<const uint8_t *>> next_vram_ptrs(n_t);
        std::vector<std::vector<const uint8_t *>> next_vis_ptrs(n_t);
        for (size_t t = 0; t < n_t; ++t) {
            next_d_ptrs[t] = gr.tensors[t].d_ptrs;
            if (gr.tensors[t].d_vram_ptr_table != nullptr) {
                next_vram_ptrs[t] = gr.tensors[t].d_vram_ptrs;
                next_vram_ptrs[t].resize(gr.n_expert, nullptr);
            }
            if (gr.tensors[t].d_gpu_visible_ptr_table != nullptr) {
                next_vis_ptrs[t] = gr.tensors[t].d_gpu_visible_ptrs;
                next_vis_ptrs[t].resize(gr.n_expert, nullptr);
            }
        }
        for (const PendingSwap &ps : pending) {
            uint64_t off = 0;
            for (size_t t = 0; t < n_t; ++t) {
                const uint8_t *cold_dev = (ps.ram_dev_ptr != nullptr) ? (ps.ram_dev_ptr + off) : nullptr;
                next_d_ptrs[t][ps.sw.hot_expert]  = ps.vram_ptr + off;
                next_d_ptrs[t][ps.sw.cold_expert] = cold_dev;
                if (!next_vram_ptrs[t].empty()) {
                    next_vram_ptrs[t][ps.sw.hot_expert]  = ps.vram_ptr + off;
                    next_vram_ptrs[t][ps.sw.cold_expert] = nullptr;
                }
                if (!next_vis_ptrs[t].empty()) {
                    next_vis_ptrs[t][ps.sw.hot_expert]  = ps.vram_ptr + off;
                    next_vis_ptrs[t][ps.sw.cold_expert] = integrated_ ? cold_dev : nullptr;
                }
                off += gr.tensors[t].spec.aligned_bytes;
            }
        }
        bool dma_committed = false;
        try {
            run_device_swap_fence(ops, launch, [&](const q4_launch &l_copy) {
                try {
                    // Phase 1: Preserve hot RAM in stage_i and D2H cold VRAM -> RAM, then sync BEFORE touching VRAM!
                    for (PendingSwap &ps : pending) {
                        std::memcpy(ps.stage_i, ps.ram_ptr, static_cast<size_t>(gr.expert_bytes));
                        ps.d2h_attempted = true;
                        ops.copy(l_copy, ps.ram_ptr, ps.vram_ptr, static_cast<size_t>(gr.expert_bytes));
                    }
                    ops.sync(l_copy);
                    for (PendingSwap &ps : pending) {
                        ps.d2h_verified = true;
                    }
                    // Phase 2: H2D hot stage_i -> VRAM and upload pre-built pointer tables, then sync.
                    for (PendingSwap &ps : pending) {
                        ps.h2d_attempted = true;
                        ops.copy(l_copy, ps.vram_ptr, ps.stage_i, static_cast<size_t>(gr.expert_bytes));
                    }
                    for (size_t t = 0; t < n_t; ++t) {
                        auto &tr = gr.tensors[t];
                        if (tr.d_ptr_table != nullptr) {
                            ops.copy(l_copy, tr.d_ptr_table, next_d_ptrs[t].data(),
                                     static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
                            if (tr.d_vram_ptr_table != nullptr) {
                                ops.copy(l_copy, tr.d_vram_ptr_table, next_vram_ptrs[t].data(),
                                         static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
                            }
                            if (tr.d_gpu_visible_ptr_table != nullptr) {
                                ops.copy(l_copy, tr.d_gpu_visible_ptr_table, next_vis_ptrs[t].data(),
                                         static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
                            }
                        }
                    }
                    ops.sync(l_copy);
                } catch (...) {
                    bool rb_ok = true;
                    try { ops.sync(l_copy); } catch (...) { rb_ok = false; }
                    if (rb_ok) {
                        for (const PendingSwap &ps : pending) {
                            if (ps.h2d_attempted) {
                                if (!ps.d2h_verified) {
                                    rb_ok = false;
                                } else {
                                    try {
                                        ops.copy(l_copy, ps.vram_ptr, ps.ram_ptr, static_cast<size_t>(gr.expert_bytes));
                                        ops.sync(l_copy);
                                    } catch (...) {
                                        rb_ok = false;
                                    }
                                }
                            }
                        }
                        if (rb_ok) {
                            for (const PendingSwap &ps : pending) {
                                if (ps.d2h_attempted) {
                                    std::memcpy(ps.ram_ptr, ps.stage_i, static_cast<size_t>(gr.expert_bytes));
                                }
                            }
                            try { sync_ptr_tables(ops, l_copy, gr, /*do_sync=*/true); } catch (...) { rb_ok = false; }
                        }
                    }
                    if (!rb_ok) {
                        quarantine_all_locked();
                        const uint64_t fail_gen = std::max(policy_.residency_generation(), exposed_gen_before) + 1u;
                        residency_gen_.store(fail_gen, std::memory_order_release);
                        structural_residency_gen_.fetch_add(1u, std::memory_order_release);
                    }
                    throw;
                }
                // All copies, table uploads, and sync succeeded: commit host state no-throw inside fence.
                for (const PendingSwap &ps : pending) {
                    commit_one_swap_locked(ps);
                    ++done;
                }
                for (size_t t = 0; t < n_t; ++t) {
                    auto &tr = gr.tensors[t];
                    if (tr.d_vram_ptr_table != nullptr) {
                        tr.d_vram_ptrs.swap(next_vram_ptrs[t]);
                    }
                    if (tr.d_gpu_visible_ptr_table != nullptr) {
                        tr.d_gpu_visible_ptrs.swap(next_vis_ptrs[t]);
                    }
                }
                dma_committed = true;
                const uint64_t next_gen = std::max(policy_.residency_generation(), exposed_gen_before + 1u);
                residency_gen_.store(next_gen, std::memory_order_release);
            });
        } catch (...) {
            if (dma_committed) {
                quarantine_all_locked();
                const uint64_t fail_gen = std::max(policy_.residency_generation(), exposed_gen_before) + 1u;
                residency_gen_.store(fail_gen, std::memory_order_release);
                structural_residency_gen_.fetch_add(1u, std::memory_order_release);
            }
            throw;
        }
    } else {
        std::vector<std::vector<const uint8_t *>> next_d_ptrs(n_t);
        std::vector<std::vector<const uint8_t *>> next_vram_ptrs(n_t);
        std::vector<std::vector<const uint8_t *>> next_vis_ptrs(n_t);
        for (size_t t = 0; t < n_t; ++t) {
            next_d_ptrs[t].resize(gr.n_expert, nullptr);
            if (gr.tensors[t].d_vram_ptr_table != nullptr) {
                next_vram_ptrs[t].resize(gr.n_expert, nullptr);
            }
            if (gr.tensors[t].d_gpu_visible_ptr_table != nullptr) {
                next_vis_ptrs[t].resize(gr.n_expert, nullptr);
            }
        }
        bool dma_mutated_fence = false;
        try {
            run_device_swap_fence(ops, launch, [&](const q4_launch &l_copy) {
                for (PendingSwap &ps : pending) {
                    for (size_t t = 0; t < n_t; ++t) {
                        std::copy(gr.tensors[t].d_ptrs.begin(), gr.tensors[t].d_ptrs.end(), next_d_ptrs[t].begin());
                        if (!next_vram_ptrs[t].empty()) {
                            std::fill(next_vram_ptrs[t].begin(), next_vram_ptrs[t].end(), nullptr);
                            const size_t n_copy = std::min(gr.tensors[t].d_vram_ptrs.size(), next_vram_ptrs[t].size());
                            std::copy_n(gr.tensors[t].d_vram_ptrs.begin(), n_copy, next_vram_ptrs[t].begin());
                        }
                        if (!next_vis_ptrs[t].empty()) {
                            std::fill(next_vis_ptrs[t].begin(), next_vis_ptrs[t].end(), nullptr);
                            const size_t n_copy = std::min(gr.tensors[t].d_gpu_visible_ptrs.size(), next_vis_ptrs[t].size());
                            std::copy_n(gr.tensors[t].d_gpu_visible_ptrs.begin(), n_copy, next_vis_ptrs[t].begin());
                        }
                    }
                    uint64_t off = 0;
                    for (size_t t = 0; t < n_t; ++t) {
                        const uint8_t *cold_dev = (ps.ram_dev_ptr != nullptr) ? (ps.ram_dev_ptr + off) : nullptr;
                        next_d_ptrs[t][ps.sw.hot_expert]  = ps.vram_ptr + off;
                        next_d_ptrs[t][ps.sw.cold_expert] = cold_dev;
                        if (!next_vram_ptrs[t].empty()) {
                            next_vram_ptrs[t][ps.sw.hot_expert]  = ps.vram_ptr + off;
                            next_vram_ptrs[t][ps.sw.cold_expert] = nullptr;
                        }
                        if (!next_vis_ptrs[t].empty()) {
                            next_vis_ptrs[t][ps.sw.hot_expert]  = ps.vram_ptr + off;
                            next_vis_ptrs[t][ps.sw.cold_expert] = integrated_ ? cold_dev : nullptr;
                        }
                        off += gr.tensors[t].spec.aligned_bytes;
                    }
                    try {
                        std::memcpy(ps.stage_i, ps.ram_ptr, static_cast<size_t>(gr.expert_bytes));
                        ps.d2h_attempted = true;
                        ops.copy(l_copy, ps.ram_ptr, ps.vram_ptr, static_cast<size_t>(gr.expert_bytes));
                        ops.sync(l_copy);
                        ps.d2h_verified = true;

                        ps.h2d_attempted = true;
                        ops.copy(l_copy, ps.vram_ptr, ps.stage_i, static_cast<size_t>(gr.expert_bytes));
                        for (size_t t = 0; t < n_t; ++t) {
                            auto &tr = gr.tensors[t];
                            if (tr.d_ptr_table != nullptr) {
                                ops.copy(l_copy, tr.d_ptr_table, next_d_ptrs[t].data(),
                                         static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
                                if (tr.d_vram_ptr_table != nullptr) {
                                    ops.copy(l_copy, tr.d_vram_ptr_table, next_vram_ptrs[t].data(),
                                             static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
                                }
                                if (tr.d_gpu_visible_ptr_table != nullptr) {
                                    ops.copy(l_copy, tr.d_gpu_visible_ptr_table, next_vis_ptrs[t].data(),
                                             static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
                                }
                            }
                        }
                        ops.sync(l_copy);
                    } catch (...) {
                        bool rb_ok = true;
                        try { ops.sync(l_copy); } catch (...) { rb_ok = false; }
                        if (rb_ok) {
                            if (ps.h2d_attempted) {
                                if (!ps.d2h_verified) {
                                    rb_ok = false;
                                } else {
                                    try {
                                        ops.copy(l_copy, ps.vram_ptr, ps.ram_ptr, static_cast<size_t>(gr.expert_bytes));
                                        ops.sync(l_copy);
                                    } catch (...) {
                                        rb_ok = false;
                                    }
                                }
                            }
                            if (rb_ok && ps.d2h_attempted) {
                                std::memcpy(ps.ram_ptr, ps.stage_i, static_cast<size_t>(gr.expert_bytes));
                            }
                            if (rb_ok) {
                                try { sync_ptr_tables(ops, l_copy, gr, /*do_sync=*/true); } catch (...) { rb_ok = false; }
                            }
                        }
                        if (!rb_ok) {
                            quarantine_all_locked();
                            const uint64_t fail_gen = std::max(policy_.residency_generation(), exposed_gen_before) + 1u;
                            residency_gen_.store(fail_gen, std::memory_order_release);
                            structural_residency_gen_.fetch_add(1u, std::memory_order_release);
                        } else if (done > 0) {
                            const uint64_t next_gen = std::max(policy_.residency_generation(), exposed_gen_before + 1u);
                            residency_gen_.store(next_gen, std::memory_order_release);
                        }
                        throw;
                    }
                    commit_one_swap_locked(ps);
                    for (size_t t = 0; t < n_t; ++t) {
                        auto &tr = gr.tensors[t];
                        if (tr.d_vram_ptr_table != nullptr) {
                            tr.d_vram_ptrs.swap(next_vram_ptrs[t]);
                            next_vram_ptrs[t].resize(gr.n_expert, nullptr);
                        }
                        if (tr.d_gpu_visible_ptr_table != nullptr) {
                            tr.d_gpu_visible_ptrs.swap(next_vis_ptrs[t]);
                            next_vis_ptrs[t].resize(gr.n_expert, nullptr);
                        }
                    }
                    dma_mutated_fence = true;
                    ++done;
                }
            });
        } catch (...) {
            if (dma_mutated_fence) {
                quarantine_all_locked();
                const uint64_t fail_gen = std::max(policy_.residency_generation(), exposed_gen_before) + 1u;
                residency_gen_.store(fail_gen, std::memory_order_release);
                structural_residency_gen_.fetch_add(1u, std::memory_order_release);
            }
            throw;
        }
    }

    if (done > 0) {
        const uint64_t next_gen = std::max(policy_.residency_generation(), exposed_gen_before + 1u);
        residency_gen_.store(next_gen, std::memory_order_release);
    }
    return done;
}

ExpertPool::RamSlotAllocResult ExpertPool::alloc_ram_slot_locked(q4_dev_ops &ops, uint64_t expert_bytes) {
    if (integrated_) return RamSlotAllocResult{};
    const uint64_t need = align_up(expert_bytes);
    if (need == 0u) return RamSlotAllocResult{};
    const bool can_pageable = allow_pageable_ram_ && (!has_ram_cap_ || ram_cap_bytes_ > 0u);

    uint64_t reserved_b             = 0;
    bool     reserved_pageable_flag = false;
    void    *p                      = nullptr;
    bool     pageable               = false;

    const uint64_t pin_rem = (ram_pin_cap_ > pinned_ram_bytes_) ? (ram_pin_cap_ - pinned_ram_bytes_) : 0ull;
    if (!ram_pin_exhausted_ && pin_rem >= need) {
        bool pin_budget_ok = true;
        if (shared_ram_budget_) {
            if (!shared_ram_budget_->try_reserve(need)) {
                pin_budget_ok = false;
            } else {
                reserved_b = need;
            }
        } else if (has_ram_cap_) {
            if (policy_.stats().ram_bytes + need > ram_cap_bytes_) {
                pin_budget_ok = false;
            }
        }
        if (pin_budget_ok) {
            try {
                p = alloc_tracked(static_cast<size_t>(need), q4_mem::host_mapped);
            } catch (...) {
                ram_pin_exhausted_ = true;
                p                  = nullptr;
            }
            if (!p && reserved_b > 0u && shared_ram_budget_) {
                shared_ram_budget_->release(reserved_b);
                reserved_b = 0;
            }
        }
    }

    if (p == nullptr && can_pageable) {
        // #2465 (@DarkSkar): Fall back to 64B/256B-aligned pageable RAM within usable host RAM budget
        // whenever pin cap is reached or host_mapped allocation fails.
        bool pg_budget_ok = true;
        if (shared_ram_budget_) {
            if (!shared_ram_budget_->try_reserve_pageable(need)) {
                pg_budget_ok = false;
            } else {
                reserved_b             = need;
                reserved_pageable_flag = true;
            }
        } else if (has_ram_cap_) {
            if (policy_.stats().ram_bytes + need > ram_cap_bytes_) {
                pg_budget_ok = false;
            }
        }
        if (pg_budget_ok) {
            try {
                p        = ::operator new(static_cast<size_t>(need), std::align_val_t{kAlign});
                pageable = (p != nullptr);
            } catch (...) {
                p        = nullptr;
                pageable = false;
            }
            if (!p && reserved_b > 0u && shared_ram_budget_) {
                shared_ram_budget_->release_pageable(reserved_b);
                reserved_b             = 0;
                reserved_pageable_flag = false;
            }
        }
    }

    if (!p) {
        return RamSlotAllocResult{};
    }

    uint8_t *hp = static_cast<uint8_t *>(p);
    uint8_t *dp = pageable ? nullptr : resolve_mapped_dev_ptr_locked(ops, hp);
    if (!can_pageable && dp == nullptr) {
        free_tracked(p, q4_mem::host_mapped);
        if (reserved_b > 0u && shared_ram_budget_) shared_ram_budget_->release(reserved_b);
        return RamSlotAllocResult{};
    }

    int32_t cid = -1;
    try {
        cid = register_chunk_locked(
            AllocChunk{p, need, q4_mem::host_mapped, pageable, /*live_refs=*/0u, reserved_b, /*temp_borrow=*/false,
                       reserved_pageable_flag});
    } catch (...) {
        if (pageable) {
            ::operator delete(p, std::align_val_t{kAlign});
            if (reserved_b > 0u && shared_ram_budget_) shared_ram_budget_->release_pageable(reserved_b);
        } else {
            free_tracked(p, q4_mem::host_mapped);
            if (reserved_b > 0u && shared_ram_budget_) shared_ram_budget_->release(reserved_b);
        }
        throw;
    }
    if (pageable) {
        pageable_ram_bytes_ += need;
    } else {
        pinned_ram_bytes_ += need;
        if (pinned_ram_bytes_ > pinned_ram_peak_bytes_) {
            pinned_ram_peak_bytes_ = pinned_ram_bytes_;
        }
    }
    const RamStorageKind kind =
        pageable ? RamStorageKind::Pageable : (dp != nullptr ? RamStorageKind::HostMapped : RamStorageKind::HostPinned);
    return RamSlotAllocResult{hp, dp, kind, cid};
}

bool ExpertPool::has_disk_source_locked(const GroupRuntime &gr) const {
    for (const auto &tr : gr.tensors) {
        if (!tr.spec.tensor || !tr.spec.tensor->data) return false;
    }
    if (source_file_ != nullptr && !persistent_mmap_lease_ && source_file_->is_unmapped()) {
        return false;
    }
    return true;
}

bool ExpertPool::ensure_disk_source_retained_locked(const GroupRuntime &gr) {
    if (!has_disk_source_locked(gr)) return false;
    if (source_file_ != nullptr && !persistent_mmap_lease_) {
        persistent_mmap_lease_ = source_file_->acquire_mmap_lease();
    }
    return true;
}

bool ExpertPool::ensure_group_disk_ring_locked(q4_dev_ops &ops, GroupRuntime &gr, uint32_t max_slots,
                                               uint64_t extra_dev_bytes, uint64_t *allocated_bytes_out) {
    if (allocated_bytes_out) *allocated_bytes_out = 0;
    if (gr.disk_ring_ptr != nullptr && gr.disk_ring_slots > 0u) return true;
    if (gr.expert_bytes == 0u || max_slots == 0u) return false;
    const uint32_t slots = std::min<uint32_t>(gr.n_expert, max_slots);
    const uint64_t bytes = align_up(static_cast<uint64_t>(slots) * gr.expert_bytes);
    if (!live_vram_fits_locked(ops, bytes + extra_dev_bytes)) return false;
    try {
        void *p = alloc_tracked(static_cast<size_t>(bytes), q4_mem::device);
        if (!p) return false;
        gr.disk_ring_ptr    = p;
        gr.disk_ring_slots  = slots;
        gr.disk_ring_bytes  = bytes;
        invalidate_access_cache_locked();
        gr.disk_ring_owner.assign(slots, -1);
        gr.disk_ring_slot_gen.assign(slots, 0ull);
        gr.disk_ring_cursor  = 0;
        gr.disk_ring_missing = false;
        if (allocated_bytes_out) *allocated_bytes_out = bytes;
        return true;
    } catch (...) {
        return false;
    }
}

uint64_t ExpertPool::reclaim_unused_vram_chunks_locked() {
    if (test_mutation_fault_ == MutationFaultPoint::PostMutateReclaim) {
        test_mutation_fault_ = MutationFaultPoint::None;
        throw std::bad_alloc();
    }
    // N1.1: Zero heap allocation during chunk reclamation via inline AllocChunk::live_refs.
    for (auto &ch : chunks_) {
        ch.live_refs = 0u;
    }
    for (uint32_t g = 0; g < groups_.size(); ++g) {
        const auto &gr = groups_[g];
        for (const auto &tr : gr.tensors) {
            if (tr.contiguous_vram && tr.contig_chunk_id >= 0 &&
                static_cast<size_t>(tr.contig_chunk_id) < chunks_.size()) {
                ++chunks_[static_cast<size_t>(tr.contig_chunk_id)].live_refs;
            }
        }
        for (uint32_t e = 0; e < gr.n_expert; ++e) {
            if (policy_.tier(g, e) != ExpertTier::Vram) continue;
            const int32_t s = policy_.slot(g, e);
            if (s >= 0 && static_cast<size_t>(s) < gr.vram_slot_chunk.size()) {
                const int32_t cid = gr.vram_slot_chunk[static_cast<size_t>(s)];
                if (cid >= 0 && static_cast<size_t>(cid) < chunks_.size()) {
                    ++chunks_[static_cast<size_t>(cid)].live_refs;
                }
            }
        }
    }

    uint64_t freed = 0;
    for (size_t i = 0; i < chunks_.size(); ++i) {
        auto &ch = chunks_[i];
        if (ch.ptr != nullptr && ch.kind == q4_mem::device && ch.live_refs == 0u) {
            // P0-7: Detach ch.ptr = nullptr BEFORE releasing so raw backends never double-free
            // and uncertain releases never falsely count bytes as reclaimed on retry;
            // count ch.bytes in freed ONLY when release succeeds!
            void *p              = ch.ptr;
            const uint64_t bytes = ch.bytes;
            ch.ptr               = nullptr;
            ch.bytes             = 0u;
            for (auto &gr : groups_) {
                for (size_t s = 0; s < gr.vram_slot_chunk.size(); ++s) {
                    if (gr.vram_slot_chunk[s] == static_cast<int32_t>(i)) {
                        gr.vram_slot_ptrs[s]  = nullptr;
                        gr.vram_slot_chunk[s] = -1;
                    }
                }
            }
            if (free_tracked(p, q4_mem::device)) {
                freed += bytes;
            }
        }
    }
    return freed;
}

uint64_t ExpertPool::reclaim_unused_ram_chunks_locked() noexcept {
    // N1.1: Strictly allocation-free noexcept cleanup using inline AllocChunk::live_refs.
    for (auto &ch : chunks_) {
        ch.live_refs = 0u;
    }
    for (const auto &gr : groups_) {
        for (int32_t cid : gr.ram_slot_chunk) {
            if (cid >= 0 && static_cast<size_t>(cid) < chunks_.size()) {
                ++chunks_[static_cast<size_t>(cid)].live_refs;
            }
        }
    }
    for (const auto &sp : async_spare_slots_) {
        if (sp.chunk_id >= 0 && static_cast<size_t>(sp.chunk_id) < chunks_.size()) {
            ++chunks_[static_cast<size_t>(sp.chunk_id)].live_refs;
        }
    }
    uint64_t freed = 0;
    for (size_t i = 0; i < chunks_.size(); ++i) {
        auto &ch = chunks_[i];
        if (ch.ptr != nullptr && ch.kind != q4_mem::device && ch.live_refs == 0u) {
            const uint64_t b = ch.bytes;
            if (ch.pageable) {
                ::operator delete(ch.ptr, std::align_val_t{kAlign});
                ch.ptr = nullptr;
                pageable_ram_bytes_ = sub_sat(pageable_ram_bytes_, b);
            } else {
                free_tracked(ch.ptr, ch.kind);
                pinned_ram_bytes_ = sub_sat(pinned_ram_bytes_, b);
            }
            if (ch.ram_reserved > 0u && shared_ram_budget_) {
                if (ch.ram_is_pageable_budget) {
                    shared_ram_budget_->release_pageable(ch.ram_reserved);
                } else {
                    shared_ram_budget_->release(ch.ram_reserved);
                }
            }
            ch.bytes                  = 0;
            ch.ram_reserved           = 0;
            ch.temp_borrow            = false;
            ch.ram_is_pageable_budget = false;
            freed                    += b;
        }
    }
    if (freed > 0) {
        invalidate_access_cache_locked();
    }
    return freed;
}

uint32_t ExpertPool::demote_contiguous_group_to_ram_locked(q4_dev_ops &ops, const q4_launch &l_copy, uint32_t g,
                                                           uint64_t *new_vram_spent_out, bool *ram_unavailable_out,
                                                           bool allow_clean_rollback) {
    invalidate_access_cache_locked();
    if (new_vram_spent_out) *new_vram_spent_out = 0;
    if (ram_unavailable_out) *ram_unavailable_out = false;
    auto &gr = groups_[g];
    if (gr.tensors.empty() || !gr.tensors[0].contiguous_vram) return 0;

    // Retain source mmap lease if still available (P0.3).
    if (source_file_ != nullptr && !persistent_mmap_lease_) {
        persistent_mmap_lease_ = source_file_->acquire_mmap_lease();
    }

    const size_t n_t             = gr.tensors.size();
    const size_t tbl_bytes       = static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *);
    const uint64_t new_tbl_cost  = static_cast<uint64_t>(n_t) * 2ull * align_up(tbl_bytes);
    const size_t total_ram_bytes = static_cast<size_t>(gr.n_expert) * static_cast<size_t>(gr.expert_bytes);

    uint64_t gross_vram = 0;
    std::vector<int32_t> seen_cids;
    for (const auto &tr : gr.tensors) {
        if (tr.contig_chunk_id >= 0 && static_cast<size_t>(tr.contig_chunk_id) < chunks_.size() &&
            std::find(seen_cids.begin(), seen_cids.end(), tr.contig_chunk_id) == seen_cids.end()) {
            seen_cids.push_back(tr.contig_chunk_id);
            gross_vram += chunks_[static_cast<size_t>(tr.contig_chunk_id)].bytes;
        }
    }
    if (gross_vram <= new_tbl_cost) return 0;
    if (ops.info(dev_).mem_free < new_tbl_cost) return 0;

    // Reserve aligned host RAM storage BEFORE allocating device tables or mutating group state.
    const auto ram_alloc = alloc_ram_slot_locked(ops, total_ram_bytes);
    if (ram_alloc.host_ptr == nullptr) {
        if (ram_unavailable_out) *ram_unavailable_out = true;
        return 0;
    }
    bool ram_committed = false;
    bool ram_retained  = false;
    struct RamChunkGuard {
        ExpertPool *self;
        int32_t     cid;
        bool       &committed;
        bool       &retained;
        ~RamChunkGuard() noexcept {
            if (!committed && !retained && cid >= 0 && static_cast<size_t>(cid) < self->chunks_.size()) {
                auto &ch = self->chunks_[static_cast<size_t>(cid)];
                if (ch.ptr != nullptr) {
                    const uint64_t b = ch.bytes;
                    if (ch.pageable) {
                        ::operator delete(ch.ptr, std::align_val_t{kAlign});
                        ch.ptr = nullptr;
                    } else {
                        self->free_tracked(ch.ptr, ch.kind);
                        self->pinned_ram_bytes_ = sub_sat(self->pinned_ram_bytes_, b);
                    }
                    if (ch.ram_reserved > 0u && self->shared_ram_budget_) {
                        self->shared_ram_budget_->release(ch.ram_reserved);
                    }
                    ch.bytes        = 0;
                    ch.ram_reserved = 0;
                    ch.temp_borrow  = false;
                }
            }
        }
    } ram_guard{this, ram_alloc.chunk_id, ram_committed, ram_retained};

    // P0.4 + P0-6: Allocate ALL new pointer tables and host vectors under RAII rollback guards BEFORE
    // mutating policy_, gr.ram_slot_*, or gr.tensors!
    std::vector<ScopedTrackedAlloc> new_d_tbls;
    std::vector<ScopedTrackedAlloc> new_dv_tbls;
    new_d_tbls.reserve(n_t);
    new_dv_tbls.reserve(n_t);
    try {
        for (size_t t = 0; t < n_t; ++t) {
            void *dt  = alloc_tracked(tbl_bytes, q4_mem::device);
            void *dvt = nullptr;
            try {
                dvt = alloc_tracked(tbl_bytes, q4_mem::device);
            } catch (...) {
                if (dt) free_tracked(dt, q4_mem::device);
                throw;
            }
            if (!dt || !dvt) {
                if (dt) free_tracked(dt, q4_mem::device);
                if (dvt) free_tracked(dvt, q4_mem::device);
                throw std::runtime_error("ExpertPool: pointer table allocation returned null");
            }
            new_d_tbls.emplace_back(dt, [this](void *&p) { free_tracked(p, q4_mem::device); });
            new_dv_tbls.emplace_back(dvt, [this](void *&p) { free_tracked(p, q4_mem::device); });
        }
    } catch (...) {
        if (allow_clean_rollback) return 0;
        throw;
    }

    uint8_t *ram_base     = ram_alloc.host_ptr;
    uint8_t *ram_dev_base = ram_alloc.dev_ptr;

    std::vector<std::vector<const uint8_t *>> next_h_ptrs(n_t, std::vector<const uint8_t *>(gr.n_expert, nullptr));
    std::vector<std::vector<const uint8_t *>> next_d_ptrs(n_t, std::vector<const uint8_t *>(gr.n_expert, nullptr));
    std::vector<std::vector<const uint8_t *>> next_vram_ptrs(n_t, std::vector<const uint8_t *>(gr.n_expert, nullptr));

    // Reserve RAM slot vectors and quarantine retention capacity BEFORE issuing any async copy.
    const size_t base_slot = gr.ram_slot_ptrs.size();
    gr.ram_slot_ptrs.reserve(base_slot + gr.n_expert);
    gr.ram_slot_dev_ptrs.reserve(base_slot + gr.n_expert);
    gr.ram_slot_kind.reserve(base_slot + gr.n_expert);
    gr.ram_slot_chunk.reserve(base_slot + gr.n_expert);
    quarantined_allocs_.reserve(quarantined_allocs_.size() + 1u + 2u * n_t);
    quarantined_ptr_bufs_.reserve(quarantined_ptr_bufs_.size() + 2u * n_t);

    bool any_copy_issued = false;
    try {
        for (uint32_t e = 0; e < gr.n_expert; ++e) {
            uint8_t *ram_ptr     = ram_base + static_cast<uint64_t>(e) * gr.expert_bytes;
            uint8_t *ram_dev_ptr = (ram_dev_base != nullptr) ? (ram_dev_base + static_cast<uint64_t>(e) * gr.expert_bytes)
                                                             : nullptr;
            uint64_t off = 0;
            for (size_t t = 0; t < n_t; ++t) {
                const auto &tr         = gr.tensors[t];
                const uint8_t *src_dev = tr.wdesc.data + static_cast<uint64_t>(e) * tr.spec.slice_bytes;
                any_copy_issued        = true;
                ops.copy(l_copy, ram_ptr + off, src_dev, static_cast<size_t>(tr.spec.slice_bytes));
                next_h_ptrs[t][e] = ram_ptr + off;
                next_d_ptrs[t][e] = (ram_dev_ptr != nullptr) ? (ram_dev_ptr + off) : nullptr;
                off += tr.spec.aligned_bytes;
            }
        }
        for (size_t t = 0; t < n_t; ++t) {
            any_copy_issued = true;
            ops.copy(l_copy, new_d_tbls[t].ptr, next_d_ptrs[t].data(), tbl_bytes);
            ops.copy(l_copy, new_dv_tbls[t].ptr, next_vram_ptrs[t].data(), tbl_bytes);
        }
        ops.sync(l_copy);
    } catch (...) {
        bool drain_ok = true;
        if (any_copy_issued) {
            try { ops.sync(l_copy); } catch (...) { drain_ok = false; }
        }
        if (!drain_ok) {
            // P0.4: l_copy failed to drain -> quarantine pool and retain pageable/pinned RAM chunk,
            // new device pointer tables, and host pointer source vectors without freeing active DMA targets.
            quarantine_all_locked();
            ram_retained = true;
            retain_undrained_chunk_locked(ram_alloc.chunk_id);
            for (size_t t = 0; t < n_t; ++t) {
                if (new_d_tbls[t].ptr != nullptr) {
                    void *p = new_d_tbls[t].release();
                    retain_undrained_alloc_locked(p, tbl_bytes, q4_mem::device, false);
                }
                if (new_dv_tbls[t].ptr != nullptr) {
                    void *p = new_dv_tbls[t].release();
                    retain_undrained_alloc_locked(p, tbl_bytes, q4_mem::device, false);
                }
                retain_undrained_ptr_buf_locked(std::move(next_d_ptrs[t]));
                retain_undrained_ptr_buf_locked(std::move(next_vram_ptrs[t]));
            }
            throw;
        }
        if (allow_clean_rollback) {
            // P0-6: l_copy drained cleanly, live group was untouched, RAII frees staged tables & RAM slab.
            return 0;
        }
        throw;
    }

    // Commit atomically (all operations below are strictly no-throw, P0.4).
    ram_committed = true;
    uint32_t n_dem = 0;
    for (uint32_t e = 0; e < gr.n_expert; ++e) {
        uint8_t *ram_ptr     = ram_base + static_cast<uint64_t>(e) * gr.expert_bytes;
        uint8_t *ram_dev_ptr = (ram_dev_base != nullptr) ? (ram_dev_base + static_cast<uint64_t>(e) * gr.expert_bytes)
                                                         : nullptr;
        const int32_t new_ram_slot = static_cast<int32_t>(gr.ram_slot_ptrs.size());
        gr.ram_slot_ptrs.push_back(ram_ptr);
        gr.ram_slot_dev_ptrs.push_back(ram_dev_ptr);
        gr.ram_slot_kind.push_back(ram_alloc.kind);
        gr.ram_slot_chunk.push_back(ram_alloc.chunk_id);
        detach_ring_owner_locked(gr, e);
        if (policy_.apply_demotion(g, e, new_ram_slot)) {
            ++n_dem;
        }
    }
    for (size_t t = 0; t < n_t; ++t) {
        auto &tr = gr.tensors[t];
        tr.h_ptrs.swap(next_h_ptrs[t]);
        tr.d_ptrs.swap(next_d_ptrs[t]);
        tr.d_vram_ptrs.swap(next_vram_ptrs[t]);
        tr.d_gpu_visible_ptrs.clear();
        tr.d_ptr_table             = new_d_tbls[t].release();
        tr.d_vram_ptr_table        = new_dv_tbls[t].release();
        tr.d_gpu_visible_ptr_table = nullptr;
        tr.d_ptr_bytes             = align_up(tbl_bytes);
        tr.wdesc.data              = nullptr;
        tr.wdesc.experts           = static_cast<const uint8_t *const *>(tr.d_ptr_table);
        tr.wdesc.expert_stride     = 0;
        tr.wdesc_vram              = tr.wdesc;
        tr.wdesc_vram.experts      = static_cast<const uint8_t *const *>(tr.d_vram_ptr_table);
        tr.wdesc_gpu_visible       = integrated_ ? tr.wdesc : tr.wdesc_vram;
        tr.contiguous_vram         = false;
        tr.contig_chunk_id         = -1;
    }
    if (new_vram_spent_out) *new_vram_spent_out = new_tbl_cost;
    return n_dem;
}

uint32_t ExpertPool::demote_contiguous_group_to_disk_locked(q4_dev_ops &ops, const q4_launch &l_copy, uint32_t g,
                                                             uint64_t *new_vram_spent_out) {
    invalidate_access_cache_locked();
    if (new_vram_spent_out) *new_vram_spent_out = 0;
    auto &gr = groups_[g];
    if (gr.tensors.empty() || !gr.tensors[0].contiguous_vram) return 0;
    if (!ensure_disk_source_retained_locked(gr)) return 0;

    // Require net VRAM savings AND simultaneous live VRAM headroom above the reserve floor
    // for new pointer tables + bounded 1-slot disk ring BEFORE mutating the contiguous group.
    const size_t tbl_bytes = static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *);
    const uint64_t new_tbl_cost =
        static_cast<uint64_t>(gr.tensors.size()) * 2ull * align_up(tbl_bytes);
    const uint64_t ring_cost = (gr.disk_ring_ptr == nullptr) ? align_up(gr.expert_bytes) : 0ull;
    uint64_t gross_vram = 0;
    std::vector<int32_t> seen_cids;
    for (const auto &tr : gr.tensors) {
        if (tr.contig_chunk_id >= 0 && static_cast<size_t>(tr.contig_chunk_id) < chunks_.size() &&
            std::find(seen_cids.begin(), seen_cids.end(), tr.contig_chunk_id) == seen_cids.end()) {
            seen_cids.push_back(tr.contig_chunk_id);
            gross_vram += chunks_[static_cast<size_t>(tr.contig_chunk_id)].bytes;
        }
    }
    if (gross_vram <= new_tbl_cost + ring_cost) return 0;
    if (!live_vram_fits_locked(ops, new_tbl_cost + ring_cost)) return 0;

    uint64_t ring_alloc_bytes = 0;
    const bool created_ring = (gr.disk_ring_ptr == nullptr);
    if (!ensure_group_disk_ring_locked(ops, gr, 1u, new_tbl_cost, &ring_alloc_bytes)) return 0;

    std::vector<void *> new_tbls(gr.tensors.size(), nullptr);
    std::vector<void *> new_vram_tbls(gr.tensors.size(), nullptr);
    try {
        for (size_t t = 0; t < gr.tensors.size(); ++t) {
            new_tbls[t]      = alloc_tracked(tbl_bytes, q4_mem::device);
            new_vram_tbls[t] = alloc_tracked(tbl_bytes, q4_mem::device);
            if (!new_tbls[t] || !new_vram_tbls[t]) {
                throw std::runtime_error("ExpertPool: pointer table allocation returned null");
            }
        }
    } catch (...) {
        for (size_t t = 0; t < gr.tensors.size(); ++t) {
            if (new_tbls[t]) free_tracked(new_tbls[t], q4_mem::device);
            if (new_vram_tbls[t]) free_tracked(new_vram_tbls[t], q4_mem::device);
        }
        if (created_ring && gr.disk_ring_ptr != nullptr) {
            free_tracked(gr.disk_ring_ptr, q4_mem::device);
            gr.disk_ring_ptr   = nullptr;
            gr.disk_ring_slots = 0;
            gr.disk_ring_bytes = 0;
            gr.disk_ring_owner.clear();
            gr.disk_ring_slot_gen.clear();
            gr.disk_ring_cursor = 0;
        }
        return 0;
    }

    uint32_t n_dem = 0;
    for (uint32_t e = 0; e < gr.n_expert; ++e) {
        detach_ring_owner_locked(gr, e);
        if (policy_.apply_demotion_to_disk(g, e)) {
            for (auto &tr : gr.tensors) {
                tr.h_ptrs[e] = nullptr;
                tr.d_ptrs[e] = nullptr;
            }
            ++n_dem;
        }
    }
    try {
        upload_and_commit_ptr_tables_locked(ops, l_copy, gr, new_tbls, new_vram_tbls, /*do_sync=*/true);
    } catch (...) {
        try { ops.sync(l_copy); } catch (...) {}
        for (size_t t = 0; t < gr.tensors.size(); ++t) {
            auto &tr              = gr.tensors[t];
            tr.d_ptr_table        = nullptr;
            tr.d_vram_ptr_table   = nullptr;
            tr.d_ptr_bytes        = 0;
            tr.wdesc.experts      = nullptr;
            tr.wdesc_vram.experts = nullptr;
            if (new_tbls[t]) free_tracked(new_tbls[t], q4_mem::device);
            if (new_vram_tbls[t]) free_tracked(new_vram_tbls[t], q4_mem::device);
        }
        quarantine_locked("demote_contiguous_group_to_disk_locked: pointer table sync failed", static_cast<int32_t>(g));
        throw;
    }
    if (new_vram_spent_out) *new_vram_spent_out = new_tbl_cost + ring_alloc_bytes;
    return n_dem;
}

uint32_t ExpertPool::demote_cold_vram_experts(q4_dev_ops &ops, const q4_launch &launch, uint64_t target_bytes,
                                              uint64_t *bytes_reclaimed_out) {
    ScopedDmaLease              dlk(this, dma_lease_mtx_);
    std::lock_guard<std::mutex> lk(pool_mtx_);
    throw_if_poisoned();
    if (bytes_reclaimed_out) *bytes_reclaimed_out = 0;
    if (corrupted_.load(std::memory_order_acquire) || is_quarantined_locked()) {
        throw std::runtime_error("ExpertPool::demote_cold_vram_experts: pool quarantined or corrupted after prior failure");
    }
    if (!finalized_ || target_bytes == 0 || groups_.empty()) return 0;
    ensure_not_quarantined_locked();
    invalidate_access_cache_locked();
    if (vision_borrow_active_.load(std::memory_order_acquire)) {
        throw std::runtime_error("ExpertPool::demote_cold_vram_experts: blocked while a VisionVramLease is active");
    }
    if (!async_flights_.empty()) {
        drain_async_swaps_locked(ops, launch);
    }

    // Chunk-coherent victim selection: emptying whole VRAM chunks immediately returns real
    // device memory via reclaim_unused_vram_chunks_locked() instead of scattering demotions
    // across many slabs and freeing zero bytes back to the GPU driver.
    // Contiguous W1/W2 groups are scored ONCE, deducting actual destination costs (new device
    // pointer tables + 1-slot disk ring whenever host RAM cannot absorb the group) so planning
    // and reported bytes_reclaimed reflect true NET VRAM recovered.
    struct ChunkInfo {
        size_t   cid            = 0;
        uint64_t chunk_bytes    = 0;
        uint64_t gross_bytes    = 0;
        uint64_t tbl_cost       = 0;
        uint64_t disk_ring_cost = 0;
        uint64_t group_ram_need = 0;
        uint32_t group_id       = 0;
        uint64_t sum_recent     = 0;
        bool     contiguous     = false;
        bool     can_disk       = false;
        std::vector<std::pair<uint32_t, uint32_t>> members;
    };
    std::vector<ChunkInfo> chunk_map(chunks_.size());
    for (size_t i = 0; i < chunks_.size(); ++i) {
        chunk_map[i].cid         = i;
        chunk_map[i].chunk_bytes = (chunks_[i].ptr != nullptr && chunks_[i].kind == q4_mem::device)
                                       ? chunks_[i].bytes
                                       : 0ull;
        chunk_map[i].gross_bytes = chunk_map[i].chunk_bytes;
    }
    for (uint32_t g = 0; g < groups_.size(); ++g) {
        const auto &gr = groups_[g];
        if (!gr.tensors.empty() && gr.tensors[0].contiguous_vram) {
            const int32_t primary_cid = gr.tensors[0].contig_chunk_id;
            if (primary_cid >= 0 && static_cast<size_t>(primary_cid) < chunk_map.size()) {
                uint64_t gross_bytes = 0;
                std::vector<int32_t> seen_cids;
                for (const auto &tr : gr.tensors) {
                    if (tr.contig_chunk_id >= 0 &&
                        static_cast<size_t>(tr.contig_chunk_id) < chunks_.size() &&
                        chunks_[static_cast<size_t>(tr.contig_chunk_id)].ptr != nullptr &&
                        chunks_[static_cast<size_t>(tr.contig_chunk_id)].kind == q4_mem::device &&
                        std::find(seen_cids.begin(), seen_cids.end(), tr.contig_chunk_id) == seen_cids.end()) {
                        seen_cids.push_back(tr.contig_chunk_id);
                        gross_bytes += chunks_[static_cast<size_t>(tr.contig_chunk_id)].bytes;
                    }
                }
                const size_t tbl_bytes = static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *);
                const uint64_t tbl_cost =
                    static_cast<uint64_t>(gr.tensors.size()) * 2ull * align_up(tbl_bytes);
                const uint64_t ring_cost = (gr.disk_ring_ptr == nullptr) ? align_up(gr.expert_bytes) : 0ull;
                auto &ci = chunk_map[static_cast<size_t>(primary_cid)];
                ci.contiguous     = true;
                ci.group_id       = g;
                ci.gross_bytes    = gross_bytes;
                ci.tbl_cost       = tbl_cost;
                ci.disk_ring_cost = ring_cost;
                ci.group_ram_need = align_up(static_cast<uint64_t>(gr.n_expert) * gr.expert_bytes);
                ci.can_disk       = has_disk_source_locked(gr);
                ci.chunk_bytes    = sub_sat(gross_bytes, tbl_cost);
                for (uint32_t e = 0; e < gr.n_expert; ++e) {
                    if (policy_.tier(g, e) == ExpertTier::Vram) {
                        ci.sum_recent += policy_.recent_picks(g, e);
                        ci.members.emplace_back(g, e);
                    }
                }
            }
            continue;
        }
        for (uint32_t e = 0; e < gr.n_expert; ++e) {
            if (policy_.tier(g, e) != ExpertTier::Vram) continue;
            const int32_t s = policy_.slot(g, e);
            if (s < 0 || static_cast<size_t>(s) >= gr.vram_slot_chunk.size()) continue;
            const int32_t cid = gr.vram_slot_chunk[static_cast<size_t>(s)];
            if (cid >= 0 && static_cast<size_t>(cid) < chunk_map.size()) {
                auto &ci = chunk_map[static_cast<size_t>(cid)];
                ci.sum_recent += policy_.recent_picks(g, e);
                ci.members.emplace_back(g, e);
            }
        }
    }

    std::vector<size_t> active_cids;
    active_cids.reserve(chunks_.size());
    for (size_t i = 0; i < chunk_map.size(); ++i) {
        if (chunk_map[i].chunk_bytes > 0u && !chunk_map[i].members.empty()) {
            active_cids.push_back(i);
        }
    }

    uint64_t rem_ram_plan = UINT64_MAX;
    if (!(allow_pageable_ram_ && !has_ram_cap_)) {
        if (shared_ram_budget_) {
            rem_ram_plan = shared_ram_budget_->remaining_bytes();
        } else if (has_ram_cap_) {
            rem_ram_plan = sub_sat(ram_cap_bytes_, policy_.stats().ram_bytes);
        }
    }
    std::vector<uint8_t> planned_ring_paid(groups_.size(), 0u);

    std::vector<std::pair<uint32_t, uint32_t>> victims;
    uint64_t planned_reclaim = 0;
    if (!active_cids.empty()) {
        // Coldest chunk first (lowest average recent picks per live expert), breaking ties by
        // highest chunk id first so tail slabs are released cleanly.
        std::sort(active_cids.begin(), active_cids.end(), [&](size_t a, size_t b) {
            const auto &ca = chunk_map[a];
            const auto &cb = chunk_map[b];
            const uint64_t lhs = ca.sum_recent * cb.members.size();
            const uint64_t rhs = cb.sum_recent * ca.members.size();
            if (lhs != rhs) return lhs < rhs;
            return ca.cid > cb.cid;
        });
        for (size_t cid : active_cids) {
            const auto &ci = chunk_map[cid];
            if (ci.contiguous) {
                uint64_t est_cost = ci.tbl_cost;
                if (rem_ram_plan >= ci.group_ram_need) {
                    if (rem_ram_plan != UINT64_MAX) rem_ram_plan -= ci.group_ram_need;
                } else if (ci.can_disk) {
                    if (!planned_ring_paid[ci.group_id]) {
                        est_cost += ci.disk_ring_cost;
                        planned_ring_paid[ci.group_id] = 1u;
                    }
                } else {
                    continue;
                }
                const uint64_t net_gain = sub_sat(ci.gross_bytes, est_cost);
                if (net_gain == 0u) continue;
                victims.push_back(ci.members.front());
                planned_reclaim += net_gain;
            } else {
                uint64_t est_cost = 0;
                bool all_feasible = true;
                uint64_t trial_ram = rem_ram_plan;
                std::vector<uint32_t> new_ring_groups;
                for (const auto &[mg, me] : ci.members) {
                    (void) me;
                    const uint64_t need_r = align_up(groups_[mg].expert_bytes);
                    if (trial_ram >= need_r) {
                        if (trial_ram != UINT64_MAX) trial_ram -= need_r;
                    } else if (has_disk_source_locked(groups_[mg])) {
                        if (groups_[mg].disk_ring_ptr == nullptr && !planned_ring_paid[mg] &&
                            std::find(new_ring_groups.begin(), new_ring_groups.end(), mg) == new_ring_groups.end()) {
                            new_ring_groups.push_back(mg);
                            est_cost += align_up(groups_[mg].expert_bytes);
                        }
                    } else {
                        all_feasible = false;
                        break;
                    }
                }
                if (!all_feasible) continue;
                const uint64_t net_gain = sub_sat(ci.gross_bytes, est_cost);
                if (net_gain == 0u) continue;
                rem_ram_plan = trial_ram;
                for (uint32_t mg : new_ring_groups) planned_ring_paid[mg] = 1u;
                victims.insert(victims.end(), ci.members.begin(), ci.members.end());
                planned_reclaim += net_gain;
            }
            if (planned_reclaim >= target_bytes) break;
        }
    } else {
        victims = policy_.propose_demotions(target_bytes);
    }
    if (victims.empty()) return 0;

    if (test_mutation_fault_ == MutationFaultPoint::PreReserveSlotExtend) {
        test_mutation_fault_ = MutationFaultPoint::None;
        throw std::bad_alloc();
    }

    if (source_file_ != nullptr && !persistent_mmap_lease_) {
        persistent_mmap_lease_ = source_file_->acquire_mmap_lease();
    }

    const uint64_t exposed_gen_before = residency_gen_.load(std::memory_order_acquire);
    uint32_t demoted        = 0;
    uint64_t demoted_bytes  = 0;
    uint64_t new_vram_spent = 0;
    uint64_t net_reclaimed  = 0;
    bool     reconciled     = false;
    bool     clean_abort    = false;
    std::vector<uint8_t> dirty_disk_groups(groups_.size(), 0u);
    const uint64_t byte_limit = planned_reclaim > 0u ? UINT64_MAX : target_bytes;

    // P0.4 + R3: Scope guard reconciles DMA stage cache, generation, unused VRAM chunks, and budget whenever
    // at least one victim committed before a later victim or run_device_swap_fence throws; on normal exit,
    // allow_throw=true lets PostMutateReclaim throw, quarantine/corrupt, and advance residency_gen_.
    auto reconcile_demotions = [&](bool allow_throw) {
        if (reconciled || demoted == 0u) return;
        reconciled = true;
        invalidate_dma_stage_cache_locked();
        ++dma_stage_bank_gen_;
        uint64_t gross_reclaimed = 0;
        try {
            gross_reclaimed = reclaim_unused_vram_chunks_locked();
        } catch (...) {
            gross_reclaimed = 0;
            if (allow_throw) {
                quarantine_all_locked();
                const uint64_t fail_gen = std::max(policy_.residency_generation(), exposed_gen_before) + 1u;
                residency_gen_.store(fail_gen, std::memory_order_release);
                structural_residency_gen_.fetch_add(1u, std::memory_order_release);
                throw;
            }
        }
        net_reclaimed = sub_sat(gross_reclaimed, new_vram_spent);
        const uint64_t next_gen = std::max(policy_.residency_generation(), exposed_gen_before + 1u);
        residency_gen_.store(next_gen, std::memory_order_release);
        structural_residency_gen_.fetch_add(1u, std::memory_order_release);
        {
            uint64_t live_chunk_vram = 0u;
            for (const auto &ch : chunks_) {
                if (ch.ptr != nullptr && ch.kind == q4_mem::device) {
                    live_chunk_vram = add_sat(live_chunk_vram, ch.bytes);
                }
            }
            vram_budget_.expert_vram_allocated = live_chunk_vram;
        }
        ++late_alloc_spills_;
        spill_bytes_reclaimed_ += net_reclaimed;
        if (bytes_reclaimed_out) *bytes_reclaimed_out = net_reclaimed;
    };
    struct DemoteReconcileGuard {
        decltype(reconcile_demotions) &fn;
        ~DemoteReconcileGuard() noexcept {
            try { fn(false); } catch (...) {}
        }
    } reconcile_guard{reconcile_demotions};

    // Pre-compute remaining aligned bytes for non-contiguous victims so bulk RAM slabs
    // batch-allocate up to 128 MiB per cudaHostAlloc instead of one call per victim expert,
    // without ever over-allocating past the remaining victims or violating SharedRamBudget.
    std::vector<uint64_t> noncontig_suffix(victims.size() + 1u, 0ull);
    for (size_t vi = victims.size(); vi > 0u; --vi) {
        const auto &[vg, ve] = victims[vi - 1u];
        uint64_t add_b = 0ull;
        if (vg < groups_.size() && policy_.tier(vg, ve) == ExpertTier::Vram &&
            (groups_[vg].tensors.empty() || !groups_[vg].tensors[0].contiguous_vram)) {
            add_b = align_up(groups_[vg].expert_bytes);
        }
        noncontig_suffix[vi - 1u] = add_b + noncontig_suffix[vi];
    }

    struct DemoteRamSlab {
        ExpertPool    *self        = nullptr;
        uint8_t       *base_host   = nullptr;
        uint8_t       *base_dev    = nullptr;
        RamStorageKind kind        = RamStorageKind::None;
        int32_t        chunk_id    = -1;
        uint64_t       used        = 0;
        uint64_t       size        = 0;
        bool           has_commits = false;

        void release_if_uncommitted_noexcept() noexcept {
            if (chunk_id >= 0 && !has_commits && static_cast<size_t>(chunk_id) < self->chunks_.size()) {
                auto &ch = self->chunks_[static_cast<size_t>(chunk_id)];
                if (ch.ptr != nullptr) {
                    const uint64_t b = ch.bytes;
                    if (ch.pageable) {
                        ::operator delete(ch.ptr, std::align_val_t{kAlign});
                        ch.ptr = nullptr;
                    } else {
                        self->free_tracked(ch.ptr, ch.kind);
                        self->pinned_ram_bytes_ = sub_sat(self->pinned_ram_bytes_, b);
                    }
                    if (ch.ram_reserved > 0u && self->shared_ram_budget_) {
                        self->shared_ram_budget_->release(ch.ram_reserved);
                    }
                    ch.bytes        = 0;
                    ch.ram_reserved = 0;
                    ch.temp_borrow  = false;
                }
                base_host = nullptr;
                base_dev  = nullptr;
                kind      = RamStorageKind::None;
                chunk_id  = -1;
                used      = 0;
                size      = 0;
            }
        }

        ~DemoteRamSlab() noexcept { release_if_uncommitted_noexcept(); }

        RamSlotAllocResult take(q4_dev_ops &ops, uint64_t expert_bytes, uint64_t rem_bytes_needed) {
            const uint64_t need = align_up(expert_bytes);
            if (need == 0u) return RamSlotAllocResult{};
            if (base_host != nullptr && used + need <= size) {
                RamSlotAllocResult r{};
                r.host_ptr = base_host + used;
                r.dev_ptr  = (base_dev != nullptr) ? (base_dev + used) : nullptr;
                r.kind     = kind;
                r.chunk_id = chunk_id;
                used      += need;
                return r;
            }
            release_if_uncommitted_noexcept();

            constexpr uint64_t kMaxBatchSlab = 128ull << 20;
            uint64_t want = std::min<uint64_t>(kMaxBatchSlab, std::max<uint64_t>(need, align_up(rem_bytes_needed)));
            const bool can_pageable = self->allow_pageable_ram_ && !self->has_ram_cap_;
            if (can_pageable) {
                const uint64_t pin_rem = (self->ram_pin_cap_ > self->pinned_ram_bytes_)
                                             ? (self->ram_pin_cap_ - self->pinned_ram_bytes_)
                                             : 0ull;
                if (!self->ram_pin_exhausted_ && pin_rem >= need) {
                    want = std::min<uint64_t>(want, (pin_rem / need) * need);
                }
            } else if (self->shared_ram_budget_) {
                const uint64_t rem_b = self->shared_ram_budget_->remaining_bytes();
                if (rem_b < need) return RamSlotAllocResult{};
                want = std::min<uint64_t>(want, (rem_b / need) * need);
            } else if (self->has_ram_cap_) {
                const uint64_t rem_b = sub_sat(self->ram_cap_bytes_, self->policy_.stats().ram_bytes);
                if (rem_b < need) return RamSlotAllocResult{};
                want = std::min<uint64_t>(want, (rem_b / need) * need);
            }
            if (want < need) want = need;

            RamSlotAllocResult slab = self->alloc_ram_slot_locked(ops, want);
            if (slab.host_ptr == nullptr && want > need) {
                want = need;
                slab = self->alloc_ram_slot_locked(ops, need);
            }
            if (slab.host_ptr == nullptr) return RamSlotAllocResult{};

            base_host   = slab.host_ptr;
            base_dev    = slab.dev_ptr;
            kind        = slab.kind;
            chunk_id    = slab.chunk_id;
            size        = self->chunks_[static_cast<size_t>(chunk_id)].bytes;
            used        = need;
            has_commits = false;

            RamSlotAllocResult r{};
            r.host_ptr = base_host;
            r.dev_ptr  = base_dev;
            r.kind     = kind;
            r.chunk_id = chunk_id;
            return r;
        }

        void commit_slice() noexcept { has_commits = true; }
        void rollback_slice(uint64_t expert_bytes) noexcept {
            const uint64_t need = align_up(expert_bytes);
            used                = (used >= need) ? (used - need) : 0u;
            if (!has_commits && used == 0u) {
                release_if_uncommitted_noexcept();
            }
        }
        void detach_retained() noexcept {
            base_host   = nullptr;
            base_dev    = nullptr;
            kind        = RamStorageKind::None;
            chunk_id    = -1;
            used        = 0;
            size        = 0;
            has_commits = false;
        }
    };

    // #2166 per-device swap event fence guards VRAM demotion to host_mapped/pageable RAM or bounded Disk staging.
    run_device_swap_fence(ops, launch, [&](const q4_launch &l_copy) {
        DemoteRamSlab batch_ram_slab{this};
        for (size_t vi = 0; vi < victims.size(); ++vi) {
            const auto &[g, e] = victims[vi];
            if (demoted_bytes >= byte_limit) break;
            if (g >= groups_.size()) continue;
            auto &gr = groups_[g];
            if (policy_.tier(g, e) != ExpertTier::Vram) continue;

            // If this group was contiguous VRAM, demote the whole contiguous group directly to
            // host RAM (respecting SharedRamBudget), or fall back to bounded Disk staging ONLY
            // when host RAM was unavailable (never after a mid-demotion GPU table/copy rollback).
            if (!gr.tensors.empty() && gr.tensors[0].contiguous_vram) {
                uint64_t spent          = 0;
                bool     ram_unavail    = false;
                uint32_t nd = demote_contiguous_group_to_ram_locked(
                    ops, l_copy, g, &spent, &ram_unavail, /*allow_clean_rollback=*/(demoted == 0u));
                if (nd == 0u && ram_unavail) {
                    nd = demote_contiguous_group_to_disk_locked(ops, l_copy, g, &spent);
                }
                new_vram_spent += spent;
                demoted += nd;
                demoted_bytes += static_cast<uint64_t>(nd) * gr.expert_bytes;
                continue;
            }

            const int32_t old_vram_slot = policy_.slot(g, e);
            if (old_vram_slot < 0 || static_cast<uint32_t>(old_vram_slot) >= gr.vram_slot_ptrs.size()) continue;
            uint8_t *vram_ptr = gr.vram_slot_ptrs[static_cast<uint32_t>(old_vram_slot)];
            if (!vram_ptr) continue;

            // Slice a RAM slot out of a bulk 128 MiB batch slab (honoring pinned headroom, P1.9,
            // SharedRamBudget, and full rollback/quarantine safety) instead of per-victim cudaHostAlloc.
            uint64_t rem_need = noncontig_suffix[vi];
            if (byte_limit != UINT64_MAX) {
                rem_need = std::min<uint64_t>(rem_need, align_up(sub_sat(byte_limit, demoted_bytes)));
            }
            const auto ram_alloc = batch_ram_slab.take(ops, gr.expert_bytes, rem_need);
            if (ram_alloc.host_ptr != nullptr) {
                bool slot_committed = false;
                bool slot_retained  = false;
                struct SlotSliceGuard {
                    DemoteRamSlab *slab;
                    uint64_t       expert_bytes;
                    bool          &committed;
                    bool          &retained;
                    ~SlotSliceGuard() noexcept {
                        if (retained) {
                            slab->detach_retained();
                        } else if (!committed) {
                            slab->rollback_slice(expert_bytes);
                        }
                    }
                } slot_guard{&batch_ram_slab, gr.expert_bytes, slot_committed, slot_retained};

                uint8_t *ram_ptr     = ram_alloc.host_ptr;
                uint8_t *ram_dev_ptr = ram_alloc.dev_ptr;

                // P0.4: Pre-allocate ALL temporary pointer tables and reserve slot/quarantine vectors BEFORE
                // issuing any async copy or mutating policy_!
                const size_t n_t = gr.tensors.size();
                std::vector<std::vector<const uint8_t *>> next_d_ptrs(n_t);
                std::vector<std::vector<const uint8_t *>> next_vram_ptrs(n_t);
                std::vector<std::vector<const uint8_t *>> next_vis_ptrs(n_t);
                uint64_t off = 0;
                for (size_t t = 0; t < n_t; ++t) {
                    const uint8_t *ram_dp = (ram_dev_ptr != nullptr) ? (ram_dev_ptr + off) : nullptr;
                    next_d_ptrs[t]        = gr.tensors[t].d_ptrs;
                    next_d_ptrs[t][e]     = ram_dp;
                    if (gr.tensors[t].d_vram_ptr_table != nullptr) {
                        next_vram_ptrs[t] = gr.tensors[t].d_vram_ptrs;
                        next_vram_ptrs[t].resize(gr.n_expert, nullptr);
                        next_vram_ptrs[t][e] = nullptr;
                    }
                    if (gr.tensors[t].d_gpu_visible_ptr_table != nullptr) {
                        next_vis_ptrs[t] = gr.tensors[t].d_gpu_visible_ptrs;
                        next_vis_ptrs[t].resize(gr.n_expert, nullptr);
                        next_vis_ptrs[t][e] = integrated_ ? ram_dp : nullptr;
                    }
                    off += gr.tensors[t].spec.aligned_bytes;
                }
                gr.ram_slot_ptrs.reserve(gr.ram_slot_ptrs.size() + 1u);
                gr.ram_slot_dev_ptrs.reserve(gr.ram_slot_dev_ptrs.size() + 1u);
                gr.ram_slot_kind.reserve(gr.ram_slot_kind.size() + 1u);
                gr.ram_slot_chunk.reserve(gr.ram_slot_chunk.size() + 1u);
                quarantined_allocs_.reserve(quarantined_allocs_.size() + 1u);
                quarantined_ptr_bufs_.reserve(quarantined_ptr_bufs_.size() + 3u * n_t);

                bool any_copy_issued = false;
                bool tbl_touched     = false;
                try {
                    any_copy_issued = true;
                    ops.copy(l_copy, ram_ptr, vram_ptr, static_cast<size_t>(gr.expert_bytes));
                    for (size_t t = 0; t < n_t; ++t) {
                        auto &tr = gr.tensors[t];
                        if (tr.d_ptr_table != nullptr) {
                            tbl_touched = true;
                            ops.copy(l_copy, tr.d_ptr_table, next_d_ptrs[t].data(),
                                     static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
                            if (tr.d_vram_ptr_table != nullptr) {
                                ops.copy(l_copy, tr.d_vram_ptr_table, next_vram_ptrs[t].data(),
                                         static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
                            }
                            if (tr.d_gpu_visible_ptr_table != nullptr) {
                                ops.copy(l_copy, tr.d_gpu_visible_ptr_table, next_vis_ptrs[t].data(),
                                         static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
                            }
                        }
                    }
                    ops.sync(l_copy);
                } catch (...) {
                    bool drain_ok = true;
                    if (any_copy_issued) {
                        try { ops.sync(l_copy); } catch (...) { drain_ok = false; }
                    }
                    bool rb_ok = drain_ok;
                    if (drain_ok && tbl_touched) {
                        try { sync_ptr_tables(ops, l_copy, gr, /*do_sync=*/true); } catch (...) { rb_ok = false; }
                    }
                    if (!drain_ok) {
                        // P0.4: l_copy failed to drain -> retain pageable/pinned ram_ptr chunk and host pointer
                        // vectors in pool quarantine so SlotSliceGuard NEVER calls ::operator delete or
                        // free_tracked on an active D2H target!
                        slot_retained = true;
                        retain_undrained_chunk_locked(ram_alloc.chunk_id);
                        for (size_t t = 0; t < n_t; ++t) {
                            retain_undrained_ptr_buf_locked(std::move(next_d_ptrs[t]));
                            retain_undrained_ptr_buf_locked(std::move(next_vram_ptrs[t]));
                            retain_undrained_ptr_buf_locked(std::move(next_vis_ptrs[t]));
                        }
                    }
                    if (!drain_ok || !rb_ok) {
                        quarantine_all_locked();
                        const uint64_t fail_gen = std::max(policy_.residency_generation(), exposed_gen_before) + 1u;
                        residency_gen_.store(fail_gen, std::memory_order_release);
                        structural_residency_gen_.fetch_add(1u, std::memory_order_release);
                        throw;
                    }
                    if (demoted == 0u && tbl_touched) {
                        // P0-6: l_copy synced cleanly BEFORE pointer-table restore on q4_queue_copy,
                        // and tables were restored coherently with zero experts mutated -> return 0u cleanly.
                        clean_abort = true;
                        break;
                    }
                    throw;
                }

                // Strictly no-throw commit after GPU copy + pointer table upload + sync succeeded!
                const int32_t new_ram_slot = static_cast<int32_t>(gr.ram_slot_ptrs.size());
                slot_committed             = true;
                batch_ram_slab.commit_slice();
                gr.ram_slot_ptrs.push_back(ram_ptr);
                gr.ram_slot_dev_ptrs.push_back(ram_dev_ptr);
                gr.ram_slot_kind.push_back(ram_alloc.kind);
                gr.ram_slot_chunk.push_back(ram_alloc.chunk_id);
                detach_ring_owner_locked(gr, e);

                if (policy_.apply_demotion(g, e, new_ram_slot)) {
                    off = 0;
                    for (size_t t = 0; t < n_t; ++t) {
                        auto &tr = gr.tensors[t];
                        tr.h_ptrs[e] = ram_ptr + off;
                        tr.d_ptrs.swap(next_d_ptrs[t]);
                        if (tr.d_vram_ptr_table != nullptr) {
                            tr.d_vram_ptrs.swap(next_vram_ptrs[t]);
                        }
                        if (tr.d_gpu_visible_ptr_table != nullptr) {
                            tr.d_gpu_visible_ptrs.swap(next_vis_ptrs[t]);
                        }
                        off += tr.spec.aligned_bytes;
                    }
                    ++demoted;
                    demoted_bytes += gr.expert_bytes;
                    residency_gen_.store(policy_.residency_generation(), std::memory_order_release);
                    structural_residency_gen_.fetch_add(1u, std::memory_order_release);
                }
            } else {
                uint64_t ring_spent = 0;
                if (ensure_disk_source_retained_locked(gr) &&
                    ensure_group_disk_ring_locked(ops, gr, 1u, 0, &ring_spent)) {
                    new_vram_spent += ring_spent;
                    detach_ring_owner_locked(gr, e);
                    // RAM budget is full (e.g. --ram-gb 0): fall back to bounded Disk staging with retained source.
                    if (policy_.apply_demotion_to_disk(g, e)) {
                        for (auto &tr : gr.tensors) {
                            tr.h_ptrs[e] = nullptr;
                            tr.d_ptrs[e] = nullptr;
                        }
                        dirty_disk_groups[g] = 1u;
                        ++demoted;
                        demoted_bytes += gr.expert_bytes;
                    }
                }
            }
        }
        if (!clean_abort) {
            for (uint32_t g = 0; g < groups_.size(); ++g) {
                if (dirty_disk_groups[g]) {
                    sync_ptr_tables(ops, l_copy, groups_[g], /*do_sync=*/false);
                }
            }
        }
    });

    if (clean_abort) {
        return 0u;
    }

    reconcile_demotions(true);
    return demoted;
}

ExpertPool::VisionVramLease::~VisionVramLease() noexcept {
    if (active && pool != nullptr) {
        if (ops != nullptr) {
            try {
                (void) pool->restore_vram_after_vision(*ops, launch, *this);
            } catch (...) {
                active = false;
                pool->clear_vision_borrow_active_noexcept();
            }
        } else {
            active = false;
            pool->clear_vision_borrow_active_noexcept();
        }
    }
}

ExpertPool::VisionVramLease::VisionVramLease(VisionVramLease &&other) noexcept
    : pool(other.pool),
      ops(other.ops),
      launch(other.launch),
      items(std::move(other.items)),
      requested_bytes(other.requested_bytes),
      borrowed_bytes(other.borrowed_bytes),
      reclaimed_experts(other.reclaimed_experts),
      restored_experts(other.restored_experts),
      restored_bytes(other.restored_bytes),
      restore_ms(other.restore_ms),
      unrestored_disk_experts(other.unrestored_disk_experts),
      missing_disk_ring_groups(other.missing_disk_ring_groups),
      exact_parity_restored(other.exact_parity_restored),
      acquired_mmap_lease(other.acquired_mmap_lease),
      active(other.active) {
    other.pool                = nullptr;
    other.ops                 = nullptr;
    other.acquired_mmap_lease = false;
    other.active              = false;
}

ExpertPool::VisionVramLease &ExpertPool::VisionVramLease::operator=(VisionVramLease &&other) noexcept {
    if (this == &other) return *this;
    if (active && pool != nullptr) {
        if (ops != nullptr) {
            try {
                (void) pool->restore_vram_after_vision(*ops, launch, *this);
            } catch (...) {
                active = false;
                pool->clear_vision_borrow_active_noexcept();
            }
        } else {
            active = false;
            pool->clear_vision_borrow_active_noexcept();
        }
    }
    pool                     = other.pool;
    ops                      = other.ops;
    launch                   = other.launch;
    items                    = std::move(other.items);
    requested_bytes          = other.requested_bytes;
    borrowed_bytes           = other.borrowed_bytes;
    reclaimed_experts        = other.reclaimed_experts;
    restored_experts         = other.restored_experts;
    restored_bytes           = other.restored_bytes;
    restore_ms               = other.restore_ms;
    unrestored_disk_experts  = other.unrestored_disk_experts;
    missing_disk_ring_groups = other.missing_disk_ring_groups;
    exact_parity_restored    = other.exact_parity_restored;
    acquired_mmap_lease      = other.acquired_mmap_lease;
    active                   = other.active;
    other.pool                = nullptr;
    other.ops                 = nullptr;
    other.acquired_mmap_lease = false;
    other.active              = false;
    return *this;
}

uint32_t ExpertPool::VisionVramLease::restore() {
    if (!active || pool == nullptr || ops == nullptr) return restored_experts;
    return pool->restore_vram_after_vision(*ops, launch, *this);
}

uint64_t ExpertPool::demotable_vram_bytes() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!finalized_ || groups_.empty() || integrated_ ||
        pool_quarantined_.load(std::memory_order_acquire) ||
        vision_borrow_active_.load(std::memory_order_acquire)) {
        return 0ull;
    }

    struct ChunkDesc {
        uint64_t gross_bytes    = 0;
        uint64_t tbl_cost       = 0;
        uint64_t group_ram_need = 0;
        bool     contiguous     = false;
        bool     can_disk       = false;
        std::vector<std::pair<uint32_t, uint32_t>> members;
    };
    std::vector<ChunkDesc> cmap(chunks_.size());
    for (size_t i = 0; i < chunks_.size(); ++i) {
        if (chunks_[i].ptr != nullptr && chunks_[i].kind == q4_mem::device) {
            cmap[i].gross_bytes = chunks_[i].bytes;
        }
    }
    for (uint32_t g = 0; g < groups_.size(); ++g) {
        const auto &gr = groups_[g];
        if (!gr.tensors.empty() && gr.tensors[0].contiguous_vram) {
            const int32_t primary_cid = gr.tensors[0].contig_chunk_id;
            if (primary_cid >= 0 && static_cast<size_t>(primary_cid) < cmap.size()) {
                uint64_t gross = 0;
                std::vector<int32_t> seen_cids;
                for (const auto &tr : gr.tensors) {
                    if (tr.contig_chunk_id >= 0 && static_cast<size_t>(tr.contig_chunk_id) < chunks_.size() &&
                        chunks_[static_cast<size_t>(tr.contig_chunk_id)].ptr != nullptr &&
                        chunks_[static_cast<size_t>(tr.contig_chunk_id)].kind == q4_mem::device &&
                        std::find(seen_cids.begin(), seen_cids.end(), tr.contig_chunk_id) == seen_cids.end()) {
                        seen_cids.push_back(tr.contig_chunk_id);
                        gross += chunks_[static_cast<size_t>(tr.contig_chunk_id)].bytes;
                    }
                }
                const size_t   tbl_bytes = static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *);
                const uint64_t tbl_cost  = static_cast<uint64_t>(gr.tensors.size()) * 2ull * align_up(tbl_bytes);
                auto          &cd        = cmap[static_cast<size_t>(primary_cid)];
                cd.contiguous            = true;
                cd.gross_bytes           = gross;
                cd.tbl_cost              = tbl_cost;
                cd.group_ram_need        = align_up(static_cast<uint64_t>(gr.n_expert) * gr.expert_bytes);
                cd.can_disk              = has_disk_source_locked(gr);
                for (uint32_t e = 0; e < gr.n_expert; ++e) {
                    if (policy_.tier(g, e) == ExpertTier::Vram) cd.members.emplace_back(g, e);
                }
            }
            continue;
        }
        for (uint32_t e = 0; e < gr.n_expert; ++e) {
            if (policy_.tier(g, e) != ExpertTier::Vram) continue;
            const int32_t s = policy_.slot(g, e);
            if (s < 0 || static_cast<size_t>(s) >= gr.vram_slot_chunk.size()) continue;
            const int32_t cid = gr.vram_slot_chunk[static_cast<size_t>(s)];
            if (cid >= 0 && static_cast<size_t>(cid) < cmap.size()) {
                cmap[static_cast<size_t>(cid)].members.emplace_back(g, e);
            }
        }
    }

    uint64_t rem_ram = live_host_ram_headroom_locked();
    if (shared_ram_budget_) {
        rem_ram = (std::min<uint64_t>)(rem_ram, shared_ram_budget_->remaining_bytes());
    } else if (has_ram_cap_) {
        rem_ram = (std::min<uint64_t>)(rem_ram, sub_sat(ram_cap_bytes_, policy_.stats().ram_bytes));
    }

    uint64_t total_net = 0;
    for (const auto &cd : cmap) {
        if (cd.gross_bytes == 0u || cd.members.empty()) continue;
        if (cd.contiguous) {
            if (rem_ram >= cd.group_ram_need) {
                rem_ram -= cd.group_ram_need;
                total_net += sub_sat(cd.gross_bytes, cd.tbl_cost);
            } else if (cd.can_disk) {
                total_net += sub_sat(cd.gross_bytes, cd.tbl_cost);
            }
        } else {
            uint64_t trial_ram = rem_ram;
            bool     feasible  = true;
            for (const auto &[mg, me] : cd.members) {
                (void) me;
                const uint64_t need_r = align_up(groups_[mg].expert_bytes);
                if (trial_ram >= need_r) {
                    trial_ram -= need_r;
                } else if (!has_disk_source_locked(groups_[mg])) {
                    feasible = false;
                    break;
                }
            }
            if (feasible) {
                rem_ram = trial_ram;
                total_net += cd.gross_bytes;
            }
        }
    }
    return total_net;
}

ExpertPool::VisionVramLease ExpertPool::borrow_vram_for_vision(q4_dev_ops &ops, const q4_launch &launch,
                                                               uint64_t shortfall_bytes) {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    VisionVramLease lease{};
    lease.pool            = this;
    lease.ops             = &ops;
    lease.launch          = launch;
    lease.requested_bytes = shortfall_bytes;
    ensure_not_quarantined_locked();
    if (vision_borrow_active_.load(std::memory_order_acquire)) {
        throw std::runtime_error("ExpertPool::borrow_vram_for_vision: another VisionVramLease is already active");
    }
    if (!finalized_ || shortfall_bytes == 0u || groups_.empty() || integrated_) return lease;
    if (!async_flights_.empty()) {
        drain_async_swaps_locked(ops, launch);
    }

    const bool had_persistent_lease = static_cast<bool>(persistent_mmap_lease_);

    struct ChunkInfo {
        size_t   cid            = 0;
        uint64_t gross_bytes    = 0;
        uint64_t tbl_cost       = 0;
        uint64_t group_ram_need = 0;
        uint32_t group_id       = 0;
        uint64_t sum_recent     = 0;
        bool     contiguous     = false;
        bool     can_disk       = false;
        std::vector<std::pair<uint32_t, uint32_t>> members;
    };
    std::vector<ChunkInfo> chunk_map(chunks_.size());
    for (size_t i = 0; i < chunks_.size(); ++i) {
        chunk_map[i].cid = i;
        if (chunks_[i].ptr != nullptr && chunks_[i].kind == q4_mem::device) {
            chunk_map[i].gross_bytes = chunks_[i].bytes;
        }
    }
    for (uint32_t g = 0; g < groups_.size(); ++g) {
        const auto &gr = groups_[g];
        if (!gr.tensors.empty() && gr.tensors[0].contiguous_vram) {
            const int32_t primary_cid = gr.tensors[0].contig_chunk_id;
            if (primary_cid >= 0 && static_cast<size_t>(primary_cid) < chunk_map.size()) {
                uint64_t gross_bytes = 0;
                std::vector<int32_t> seen_cids;
                for (const auto &tr : gr.tensors) {
                    if (tr.contig_chunk_id >= 0 &&
                        static_cast<size_t>(tr.contig_chunk_id) < chunks_.size() &&
                        chunks_[static_cast<size_t>(tr.contig_chunk_id)].ptr != nullptr &&
                        chunks_[static_cast<size_t>(tr.contig_chunk_id)].kind == q4_mem::device &&
                        std::find(seen_cids.begin(), seen_cids.end(), tr.contig_chunk_id) == seen_cids.end()) {
                        seen_cids.push_back(tr.contig_chunk_id);
                        gross_bytes += chunks_[static_cast<size_t>(tr.contig_chunk_id)].bytes;
                    }
                }
                const size_t   tbl_bytes = static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *);
                const uint64_t tbl_cost  = static_cast<uint64_t>(gr.tensors.size()) * 2ull * align_up(tbl_bytes);
                auto          &ci        = chunk_map[static_cast<size_t>(primary_cid)];
                ci.contiguous            = true;
                ci.group_id              = g;
                ci.gross_bytes           = gross_bytes;
                ci.tbl_cost              = tbl_cost;
                ci.group_ram_need        = align_up(static_cast<uint64_t>(gr.n_expert) * gr.expert_bytes);
                ci.can_disk              = has_disk_source_locked(gr);
                for (uint32_t e = 0; e < gr.n_expert; ++e) {
                    if (policy_.tier(g, e) == ExpertTier::Vram) {
                        ci.sum_recent += policy_.recent_picks(g, e);
                        ci.members.emplace_back(g, e);
                    }
                }
            }
            continue;
        }
        for (uint32_t e = 0; e < gr.n_expert; ++e) {
            if (policy_.tier(g, e) != ExpertTier::Vram) continue;
            const int32_t s = policy_.slot(g, e);
            if (s < 0 || static_cast<size_t>(s) >= gr.vram_slot_chunk.size()) continue;
            const int32_t cid = gr.vram_slot_chunk[static_cast<size_t>(s)];
            if (cid >= 0 && static_cast<size_t>(cid) < chunk_map.size()) {
                auto &ci = chunk_map[static_cast<size_t>(cid)];
                ci.sum_recent += policy_.recent_picks(g, e);
                ci.members.emplace_back(g, e);
            }
        }
    }

    std::vector<size_t> active_cids;
    active_cids.reserve(chunks_.size());
    for (size_t i = 0; i < chunk_map.size(); ++i) {
        if (chunk_map[i].gross_bytes > 0u && !chunk_map[i].members.empty()) {
            active_cids.push_back(i);
        }
    }
    if (active_cids.empty()) return lease;

    // Coldest VRAM chunks first (lowest average recent picks per live expert), breaking ties by
    // highest chunk id first so tail slabs are vacated cleanly.
    std::sort(active_cids.begin(), active_cids.end(), [&](size_t a, size_t b) {
        const auto    &ca  = chunk_map[a];
        const auto    &cb  = chunk_map[b];
        const uint64_t lhs = ca.sum_recent * cb.members.size();
        const uint64_t rhs = cb.sum_recent * ca.members.size();
        if (lhs != rhs) return lhs < rhs;
        return ca.cid > cb.cid;
    });

    struct ChunkPlan {
        size_t              cid          = 0;
        bool                contiguous   = false;
        uint32_t            group_id     = 0;
        uint8_t            *ram_base     = nullptr;
        uint8_t            *ram_dev_base = nullptr;
        int32_t             ram_chunk_id = -1;
        // Pre-allocated pointer tables for contiguous groups when live free VRAM >= tbl_cost.
        std::vector<void *> pre_tbls;
        std::vector<void *> pre_vram_tbls;
        // Per-member target tier (1 = RAM from ram_base, 0 = Disk).
        std::vector<uint8_t> use_ram;
    };

    std::vector<ChunkPlan> plans;
    auto free_uncommitted_plan_tables = [&]() noexcept {
        for (auto &cp : plans) {
            for (void *&p : cp.pre_tbls) {
                if (p != nullptr) {
                    free_tracked(p, q4_mem::device);
                    p = nullptr;
                }
            }
            for (void *&p : cp.pre_vram_tbls) {
                if (p != nullptr) {
                    free_tracked(p, q4_mem::device);
                    p = nullptr;
                }
            }
            cp.pre_tbls.clear();
            cp.pre_vram_tbls.clear();
        }
    };
    struct PlanTableGuard {
        decltype(free_uncommitted_plan_tables) &fn;
        ~PlanTableGuard() noexcept { fn(); }
    } plan_tbl_guard{free_uncommitted_plan_tables};

    uint64_t rem_ram_plan = live_host_ram_headroom_locked();
    if (shared_ram_budget_) {
        rem_ram_plan = (std::min<uint64_t>)(rem_ram_plan, shared_ram_budget_->remaining_bytes());
    } else if (has_ram_cap_) {
        rem_ram_plan = (std::min<uint64_t>)(rem_ram_plan, sub_sat(ram_cap_bytes_, policy_.stats().ram_bytes));
    }

    uint64_t planned_reclaim = 0;

    for (size_t cid : active_cids) {
        const auto &ci = chunk_map[cid];
        if (ci.contiguous) {
            const uint64_t net_gain = sub_sat(ci.gross_bytes, ci.tbl_cost);
            if (net_gain == 0u) continue;
            const auto  &gr        = groups_[ci.group_id];
            const size_t tbl_bytes = static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *);

            ChunkPlan cp{};
            cp.cid        = cid;
            cp.contiguous = true;
            cp.group_id   = ci.group_id;

            // Pre-check/allocate tiny pointer tables safely BEFORE mutating/freeing contiguous VRAM
            // whenever raw live free VRAM already covers tbl_cost. If free < tbl_cost, defer table
            // allocation until immediately after freeing the contiguous VRAM chunk (reclaiming MiBs).
            uint64_t raw_free_now = 0;
            try { raw_free_now = ops.info(dev_).mem_free; } catch (...) { raw_free_now = 0; }
            if (raw_free_now >= ci.tbl_cost) {
                cp.pre_tbls.assign(gr.tensors.size(), nullptr);
                cp.pre_vram_tbls.assign(gr.tensors.size(), nullptr);
                bool pre_ok = true;
                try {
                    for (size_t t = 0; t < gr.tensors.size(); ++t) {
                        cp.pre_tbls[t]      = alloc_tracked(tbl_bytes, q4_mem::device);
                        cp.pre_vram_tbls[t] = alloc_tracked(tbl_bytes, q4_mem::device);
                        if (!cp.pre_tbls[t] || !cp.pre_vram_tbls[t]) {
                            pre_ok = false;
                            break;
                        }
                    }
                } catch (...) {
                    pre_ok = false;
                }
                if (!pre_ok) {
                    for (size_t t = 0; t < gr.tensors.size(); ++t) {
                        if (cp.pre_tbls[t]) free_tracked(cp.pre_tbls[t], q4_mem::device);
                        if (cp.pre_vram_tbls[t]) free_tracked(cp.pre_vram_tbls[t], q4_mem::device);
                    }
                    cp.pre_tbls.clear();
                    cp.pre_vram_tbls.clear();
                    continue;
                }
            }

            bool ok = false;
            if (rem_ram_plan >= ci.group_ram_need) {
                auto [hp, dp, rcid] = alloc_temp_ram_chunk_locked(ops, ci.group_ram_need);
                if (hp != nullptr) {
                    cp.ram_base     = hp;
                    cp.ram_dev_base = dp;
                    cp.ram_chunk_id = rcid;
                    cp.use_ram.assign(ci.members.size(), 1u);
                    rem_ram_plan = sub_sat(rem_ram_plan, ci.group_ram_need);
                    ok = true;
                }
            }
            if (!ok && ci.can_disk && ensure_disk_source_retained_locked(groups_[ci.group_id])) {
                cp.use_ram.assign(ci.members.size(), 0u);
                ok = true;
            }
            if (!ok) {
                for (void *p : cp.pre_tbls) {
                    if (p) free_tracked(p, q4_mem::device);
                }
                for (void *p : cp.pre_vram_tbls) {
                    if (p) free_tracked(p, q4_mem::device);
                }
                continue;
            }
            plans.push_back(std::move(cp));
            planned_reclaim += net_gain;
        } else {
            // Check how many members can park in a single temp RAM chunk vs Disk fallback.
            std::vector<uint8_t> use_ram(ci.members.size(), 0u);
            uint64_t ram_need     = 0;
            uint64_t trial_ram    = rem_ram_plan;
            bool     all_can_disk = true;
            bool     all_feasible = true;
            for (size_t mi = 0; mi < ci.members.size(); ++mi) {
                const uint32_t mg     = ci.members[mi].first;
                const uint64_t need_r = align_up(groups_[mg].expert_bytes);
                const bool     can_d  = has_disk_source_locked(groups_[mg]);
                if (!can_d) all_can_disk = false;
                if (trial_ram >= need_r) {
                    use_ram[mi] = 1u;
                    ram_need += need_r;
                    trial_ram -= need_r;
                } else if (can_d) {
                    use_ram[mi] = 0u;
                } else {
                    all_feasible = false;
                    break;
                }
            }
            if (!all_feasible) continue;

            ChunkPlan cp{};
            cp.cid        = cid;
            cp.contiguous = false;

            if (ram_need > 0u) {
                auto [hp, dp, rcid] = alloc_temp_ram_chunk_locked(ops, ram_need);
                if (hp != nullptr) {
                    cp.ram_base     = hp;
                    cp.ram_dev_base = dp;
                    cp.ram_chunk_id = rcid;
                    cp.use_ram      = std::move(use_ram);
                    rem_ram_plan    = trial_ram;
                } else if (all_can_disk) {
                    // OS pin/headroom/device_ptr refused temp RAM chunk -> fall back cleanly to Disk.
                    cp.use_ram.assign(ci.members.size(), 0u);
                } else {
                    continue;
                }
            } else {
                cp.use_ram = std::move(use_ram);
            }

            bool disk_ok = true;
            for (size_t mi = 0; mi < ci.members.size(); ++mi) {
                if (cp.use_ram[mi] == 0u && !ensure_disk_source_retained_locked(groups_[ci.members[mi].first])) {
                    disk_ok = false;
                    break;
                }
            }
            if (!disk_ok) {
                (void) reclaim_unused_temp_ram_chunks_locked();
                continue;
            }

            plans.push_back(std::move(cp));
            planned_reclaim += ci.gross_bytes;
        }
        if (planned_reclaim >= shortfall_bytes) break;
    }

    bool any_plan_uses_disk = false;
    for (const auto &cp : plans) {
        for (uint8_t ur : cp.use_ram) {
            if (ur == 0u) {
                any_plan_uses_disk = true;
                break;
            }
        }
        if (any_plan_uses_disk) break;
    }
    if (plans.empty()) {
        if (!had_persistent_lease) {
            persistent_mmap_lease_.reset();
        }
        free_uncommitted_plan_tables();
        (void) reclaim_unused_temp_ram_chunks_locked();
        return lease;
    }
    if (!had_persistent_lease && !any_plan_uses_disk) {
        persistent_mmap_lease_.reset();
    }

    // Pre-reserve ALL vectors mutated inside run_device_swap_fence so vector reallocation can
    // never throw mid-DMA-queue.
    size_t total_planned_items = 0;
    size_t total_contig_plans  = 0;
    std::vector<size_t> add_ram_slots(groups_.size(), 0u);
    for (const auto &cp : plans) {
        const auto &ci = chunk_map[cp.cid];
        total_planned_items += ci.members.size();
        if (cp.contiguous) {
            ++total_contig_plans;
            if (cp.ram_base != nullptr && cp.group_id < groups_.size()) {
                add_ram_slots[cp.group_id] += ci.members.size();
            }
        } else if (cp.ram_base != nullptr) {
            for (size_t mi = 0; mi < ci.members.size(); ++mi) {
                if (cp.use_ram[mi] != 0u && ci.members[mi].first < groups_.size()) {
                    ++add_ram_slots[ci.members[mi].first];
                }
            }
        }
    }
    lease.items.reserve(total_planned_items);
    std::vector<uint8_t> dirty_groups(groups_.size(), 0u);
    std::vector<size_t>  demoted_contig_plans;
    demoted_contig_plans.reserve(total_contig_plans);
    for (uint32_t g = 0; g < groups_.size(); ++g) {
        auto &gr = groups_[g];
        if (add_ram_slots[g] > 0u) {
            if (gr.ram_slot_dev_ptrs.size() < gr.ram_slot_ptrs.size()) {
                gr.ram_slot_dev_ptrs.resize(gr.ram_slot_ptrs.size(), nullptr);
            }
            if (gr.ram_slot_chunk.size() < gr.ram_slot_ptrs.size()) {
                gr.ram_slot_chunk.resize(gr.ram_slot_ptrs.size(), -1);
            }
            const size_t cap = gr.ram_slot_ptrs.size() + add_ram_slots[g];
            gr.ram_slot_ptrs.reserve(cap);
            gr.ram_slot_dev_ptrs.reserve(cap);
            gr.ram_slot_chunk.reserve(cap);
        }
        for (auto &tr : gr.tensors) {
            tr.d_vram_ptrs.reserve(gr.n_expert);
        }
    }

    bool any_contig_policy_mutated = false;

    try {
        // #2166 per-device swap event fence ensures all prior compute kernels finish reading
        // every victim VRAM chunk before any D2H copy or VRAM chunk release.
        run_device_swap_fence(ops, launch, [&](const q4_launch &l_copy) {
            for (size_t pi = 0; pi < plans.size(); ++pi) {
                const auto &cp = plans[pi];
                const auto &ci = chunk_map[cp.cid];
                if (cp.contiguous) {
                    const uint32_t g  = cp.group_id;
                    auto          &gr = groups_[g];
                    if (gr.tensors.empty() || !gr.tensors[0].contiguous_vram) continue;

                    const bool to_ram = (cp.ram_base != nullptr);
                    for (uint32_t e = 0; e < gr.n_expert; ++e) {
                        if (policy_.tier(g, e) != ExpertTier::Vram) continue;
                        const int32_t  pre_slot = policy_.slot(g, e);
                        const uint64_t pre_cd   = policy_.cooldown_until(g, e);
                        if (to_ram) {
                            uint8_t *ram_ptr     = cp.ram_base + static_cast<uint64_t>(e) * gr.expert_bytes;
                            uint8_t *ram_dev_ptr = cp.ram_dev_base + static_cast<uint64_t>(e) * gr.expert_bytes;
                            uint64_t off         = 0;
                            for (auto &tr : gr.tensors) {
                                const uint8_t *src_dev = tr.wdesc.data + static_cast<uint64_t>(e) * tr.spec.slice_bytes;
                                ops.copy(l_copy, ram_ptr + off, src_dev, static_cast<size_t>(tr.spec.slice_bytes));
                                off += tr.spec.aligned_bytes;
                            }
                            const int32_t rslot = assign_ram_slot_locked(gr, ram_ptr, ram_dev_ptr, cp.ram_chunk_id);
                            if (policy_.apply_demotion(g, e, rslot)) {
                                any_contig_policy_mutated = true;
                                uint64_t poff = 0;
                                for (auto &tr : gr.tensors) {
                                    tr.h_ptrs[e] = ram_ptr + poff;
                                    tr.d_ptrs[e] = ram_dev_ptr + poff;
                                    poff += tr.spec.aligned_bytes;
                                }
                                lease.items.push_back(BorrowedExpertItem{
                                    g, e, ExpertTier::Vram, pre_slot, pre_cd, /*was_contiguous_vram=*/true,
                                    ExpertTier::Ram, rslot, cp.ram_chunk_id});
                            }
                        } else {
                            if (policy_.apply_demotion_to_disk(g, e)) {
                                any_contig_policy_mutated = true;
                                for (auto &tr : gr.tensors) {
                                    tr.h_ptrs[e] = nullptr;
                                    tr.d_ptrs[e] = nullptr;
                                }
                                lease.items.push_back(BorrowedExpertItem{
                                    g, e, ExpertTier::Vram, pre_slot, pre_cd, /*was_contiguous_vram=*/true,
                                    ExpertTier::Disk, -1, -1});
                            }
                        }
                    }
                    demoted_contig_plans.push_back(pi);
                } else {
                    uint64_t ram_off = 0;
                    for (size_t mi = 0; mi < ci.members.size(); ++mi) {
                        const uint32_t g = ci.members[mi].first;
                        const uint32_t e = ci.members[mi].second;
                        if (g >= groups_.size()) continue;
                        auto &gr = groups_[g];
                        if (policy_.tier(g, e) != ExpertTier::Vram) continue;
                        const int32_t  pre_slot = policy_.slot(g, e);
                        const uint64_t pre_cd   = policy_.cooldown_until(g, e);
                        if (cp.use_ram[mi] != 0u && cp.ram_base != nullptr) {
                            if (pre_slot < 0 || static_cast<uint32_t>(pre_slot) >= gr.vram_slot_ptrs.size()) continue;
                            uint8_t *vram_ptr = gr.vram_slot_ptrs[static_cast<uint32_t>(pre_slot)];
                            if (!vram_ptr) continue;
                            const uint64_t need_r      = align_up(gr.expert_bytes);
                            uint8_t       *ram_ptr     = cp.ram_base + ram_off;
                            uint8_t       *ram_dev_ptr = cp.ram_dev_base + ram_off;
                            ram_off += need_r;

                            ops.copy(l_copy, ram_ptr, vram_ptr, static_cast<size_t>(gr.expert_bytes));
                            const int32_t rslot = assign_ram_slot_locked(gr, ram_ptr, ram_dev_ptr, cp.ram_chunk_id);
                            if (policy_.apply_demotion(g, e, rslot)) {
                                uint64_t off = 0;
                                for (auto &tr : gr.tensors) {
                                    tr.h_ptrs[e] = ram_ptr + off;
                                    tr.d_ptrs[e] = ram_dev_ptr + off;
                                    off += tr.spec.aligned_bytes;
                                }
                                dirty_groups[g] = 1u;
                                lease.items.push_back(BorrowedExpertItem{
                                    g, e, ExpertTier::Vram, pre_slot, pre_cd, /*was_contiguous_vram=*/false,
                                    ExpertTier::Ram, rslot, cp.ram_chunk_id});
                            }
                        } else {
                            if (policy_.apply_demotion_to_disk(g, e)) {
                                for (auto &tr : gr.tensors) {
                                    tr.h_ptrs[e] = nullptr;
                                    tr.d_ptrs[e] = nullptr;
                                }
                                dirty_groups[g] = 1u;
                                lease.items.push_back(BorrowedExpertItem{
                                    g, e, ExpertTier::Vram, pre_slot, pre_cd, /*was_contiguous_vram=*/false,
                                    ExpertTier::Disk, -1, -1});
                            }
                        }
                    }
                }
            }
            for (uint32_t g = 0; g < groups_.size(); ++g) {
                if (dirty_groups[g]) {
                    sync_ptr_tables(ops, l_copy, groups_[g], /*do_sync=*/false);
                }
            }
        });
    } catch (...) {
        // Synchronize copy & compute queues BEFORE any table retry or chunk reclamation.
        q4_launch l_copy = launch;
        l_copy.queue     = q4_queue_copy;
        q4_launch l_comp = launch;
        l_comp.queue     = q4_queue_compute;
        bool copy_synced = false;
        try {
            ops.sync(l_copy);
            copy_synced = true;
        } catch (...) {
        }
        try {
            ops.sync(l_comp);
        } catch (...) {
        }

        // Sync every dirty group independently so one failing group never skips the rest.
        bool all_tables_synced = copy_synced;
        for (uint32_t g = 0; g < groups_.size(); ++g) {
            if (!dirty_groups[g]) continue;
            try {
                sync_ptr_tables(ops, l_copy, groups_[g], /*do_sync=*/true);
            } catch (...) {
                all_tables_synced = false;
                quarantine_locked("borrow_vram_for_vision: dirty group sync_ptr_tables failed on unwind",
                                  static_cast<int32_t>(g));
            }
        }
        if (!copy_synced) {
            quarantine_locked("borrow_vram_for_vision: copy-queue sync failed on unwind");
        }
        if (any_contig_policy_mutated) {
            all_tables_synced = false;
            quarantine_locked("borrow_vram_for_vision: contiguous group partially mutated before unwind");
        }

        // Pre-allocated pointer tables were never uploaded or referenced by GPU; safe to release.
        free_uncommitted_plan_tables();

        // Only reclaim unused VRAM / temp_borrow RAM chunks if copy queue synced AND every dirty
        // group synced its pointer table cleanly; otherwise retain backing chunks and keep pool quarantined.
        if (copy_synced && all_tables_synced) {
            (void) reclaim_unused_vram_chunks_locked();
            (void) reclaim_unused_temp_ram_chunks_locked();
        }
        if (!had_persistent_lease && policy_.stats().disk_experts == 0u && policy_.stats().ram_experts == 0u &&
            !(has_ram_cap_ && ram_cap_bytes_ == 0u)) {
            persistent_mmap_lease_.reset();
        }
        residency_gen_.store(policy_.residency_generation(), std::memory_order_release);
        structural_residency_gen_.fetch_add(1u, std::memory_order_release);
        vram_budget_.expert_vram_allocated = policy_.stats().vram_bytes;
        throw;
    }

    // Commit contiguous group pointer tables safely:
    //   - Groups with pre-allocated tables upload & commit BEFORE freeing their contiguous VRAM chunk.
    //   - Groups whose raw free VRAM was < tbl_cost free their contiguous VRAM chunk first to create
    //     space, then allocate & upload tables.
    // Never assign tr.d_ptr_table / tr.wdesc.experts until both alloc and sync succeed; on any
    // failure after demotion, sync copy queue, null fields before free_tracked, quarantine, and throw.
    q4_launch l_copy = launch;
    l_copy.queue     = q4_queue_copy;
    uint64_t gross_reclaimed = 0;
    uint64_t new_vram_spent  = 0;

    std::vector<size_t> deferred_contig_plans;
    deferred_contig_plans.reserve(demoted_contig_plans.size());

    for (size_t pi : demoted_contig_plans) {
        auto          &cp        = plans[pi];
        const uint32_t g         = cp.group_id;
        auto          &gr        = groups_[g];
        const size_t   tbl_bytes = static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *);

        if (!cp.pre_tbls.empty()) {
            try {
                upload_and_commit_ptr_tables_locked(ops, l_copy, gr, cp.pre_tbls, cp.pre_vram_tbls, /*do_sync=*/true);
                cp.pre_tbls.clear();
                cp.pre_vram_tbls.clear();
                new_vram_spent += static_cast<uint64_t>(gr.tensors.size()) * 2ull * align_up(tbl_bytes);
            } catch (...) {
                bool copy_synced = false;
                try {
                    ops.sync(l_copy);
                    copy_synced = true;
                } catch (...) {
                }
                for (size_t t = 0; t < gr.tensors.size(); ++t) {
                    auto &tr              = gr.tensors[t];
                    tr.d_ptr_table        = nullptr;
                    tr.d_vram_ptr_table   = nullptr;
                    tr.d_ptr_bytes        = 0;
                    tr.wdesc.experts      = nullptr;
                    tr.wdesc_vram.experts = nullptr;
                }
                if (copy_synced) {
                    free_uncommitted_plan_tables();
                } else {
                    for (size_t t = 0; t < cp.pre_tbls.size(); ++t) {
                        if (cp.pre_tbls[t]) {
                            (void) add_chunk_locked(
                                AllocChunk{cp.pre_tbls[t], align_up(tbl_bytes), q4_mem::device, false, 0u, 0u, false});
                            cp.pre_tbls[t] = nullptr;
                        }
                        if (cp.pre_vram_tbls[t]) {
                            (void) add_chunk_locked(
                                AllocChunk{cp.pre_vram_tbls[t], align_up(tbl_bytes), q4_mem::device, false, 0u, 0u, false});
                            cp.pre_vram_tbls[t] = nullptr;
                        }
                    }
                    cp.pre_tbls.clear();
                    cp.pre_vram_tbls.clear();
                }
                quarantine_locked("borrow_vram_for_vision: contiguous pointer-table sync failed", static_cast<int32_t>(g));
                residency_gen_.store(policy_.residency_generation(), std::memory_order_release);
                structural_residency_gen_.fetch_add(1u, std::memory_order_release);
                vram_budget_.expert_vram_allocated = policy_.stats().vram_bytes;
                throw;
            }
        } else {
            for (auto &tr : gr.tensors) {
                tr.contiguous_vram     = false;
                tr.contig_chunk_id     = -1;
                tr.wdesc.data          = nullptr;
                tr.wdesc.expert_stride = 0;
            }
            deferred_contig_plans.push_back(pi);
        }
    }

    // Reclaim all vacated VRAM chunks (chunked slabs + pre-table-committed & deferred contiguous chunks).
    gross_reclaimed += reclaim_unused_vram_chunks_locked();
    (void) reclaim_unused_temp_ram_chunks_locked();

    // Allocate & upload pointer tables for any deferred contiguous groups (where free VRAM < tbl_cost before reclaim).
    for (size_t pi : deferred_contig_plans) {
        const uint32_t      g         = plans[pi].group_id;
        auto               &gr        = groups_[g];
        const size_t        tbl_bytes = static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *);
        std::vector<void *> new_tbls(gr.tensors.size(), nullptr);
        std::vector<void *> new_vram_tbls(gr.tensors.size(), nullptr);
        try {
            for (size_t t = 0; t < gr.tensors.size(); ++t) {
                new_tbls[t]      = alloc_tracked(tbl_bytes, q4_mem::device);
                new_vram_tbls[t] = alloc_tracked(tbl_bytes, q4_mem::device);
                if (!new_tbls[t] || !new_vram_tbls[t]) {
                    throw std::runtime_error("ExpertPool: pointer table allocation returned null");
                }
            }
            upload_and_commit_ptr_tables_locked(ops, l_copy, gr, new_tbls, new_vram_tbls, /*do_sync=*/true);
            new_vram_spent += static_cast<uint64_t>(gr.tensors.size()) * 2ull * align_up(tbl_bytes);
        } catch (...) {
            bool copy_synced = false;
            try {
                ops.sync(l_copy);
                copy_synced = true;
            } catch (...) {
            }
            for (size_t t = 0; t < gr.tensors.size(); ++t) {
                auto &tr              = gr.tensors[t];
                tr.d_ptr_table        = nullptr;
                tr.d_vram_ptr_table   = nullptr;
                tr.d_ptr_bytes        = 0;
                tr.wdesc.experts      = nullptr;
                tr.wdesc_vram.experts = nullptr;
                if (copy_synced) {
                    if (new_tbls[t]) {
                        free_tracked(new_tbls[t], q4_mem::device);
                        new_tbls[t] = nullptr;
                    }
                    if (new_vram_tbls[t]) {
                        free_tracked(new_vram_tbls[t], q4_mem::device);
                        new_vram_tbls[t] = nullptr;
                    }
                } else {
                    if (new_tbls[t]) {
                        (void) add_chunk_locked(
                            AllocChunk{new_tbls[t], align_up(tbl_bytes), q4_mem::device, false, 0u, 0u, false});
                        new_tbls[t] = nullptr;
                    }
                    if (new_vram_tbls[t]) {
                        (void) add_chunk_locked(
                            AllocChunk{new_vram_tbls[t], align_up(tbl_bytes), q4_mem::device, false, 0u, 0u, false});
                        new_vram_tbls[t] = nullptr;
                    }
                }
            }
            quarantine_locked("borrow_vram_for_vision: post-demotion contiguous pointer-table creation/sync failed",
                              static_cast<int32_t>(g));
            residency_gen_.store(policy_.residency_generation(), std::memory_order_release);
            structural_residency_gen_.fetch_add(1u, std::memory_order_release);
            vram_budget_.expert_vram_allocated = policy_.stats().vram_bytes;
            throw;
        }
    }

    const uint64_t net_reclaimed = sub_sat(gross_reclaimed, new_vram_spent);
    lease.borrowed_bytes         = net_reclaimed;
    lease.reclaimed_experts      = static_cast<uint32_t>(lease.items.size());
    lease.acquired_mmap_lease    = (!had_persistent_lease && static_cast<bool>(persistent_mmap_lease_));
    lease.active                 = (lease.reclaimed_experts > 0u);
    if (lease.reclaimed_experts > 0u) {
        vision_borrow_active_.store(true, std::memory_order_release);
        residency_gen_.store(policy_.residency_generation(), std::memory_order_release);
        structural_residency_gen_.fetch_add(1u, std::memory_order_release);
        uint64_t live_chunk_vram = 0u;
        for (const auto &ch : chunks_) {
            if (ch.ptr != nullptr && ch.kind == q4_mem::device) {
                live_chunk_vram = add_sat(live_chunk_vram, ch.bytes);
            }
        }
        vram_budget_.expert_vram_allocated = live_chunk_vram;
        ++late_alloc_spills_;
        spill_bytes_reclaimed_ += net_reclaimed;
    } else if (!had_persistent_lease) {
        persistent_mmap_lease_.reset();
    }
    return lease;
}

uint32_t ExpertPool::restore_vram_after_vision(q4_dev_ops &ops, const q4_launch &launch, VisionVramLease &lease) {
    const auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(pool_mtx_);
    if (!lease.active) return lease.restored_experts;
    invalidate_access_cache_locked();
    lease.active = false;

    uint32_t             restored_experts = 0;
    uint64_t             restored_bytes   = 0;
    std::vector<uint8_t> item_restored(lease.items.size(), 0u);

    // Phase 3 scope guard: ALWAYS runs on every exit path (normal, ops.info throw, or copy throw)
    // to clear vision_borrow_active_, reclaim unused chunks when safe, verify pointer tables and
    // disk staging rings, release temporary mmap lease, and synchronize residency_gen_ & stats.
    struct Phase3Guard {
        ExpertPool                         *self;
        q4_dev_ops                         &ops_ref;
        VisionVramLease                    &lease_ref;
        std::chrono::steady_clock::time_point start_tp;
        std::vector<uint8_t>               &restored_flags;
        uint32_t                           &restored_cnt;
        uint64_t                           &restored_b;
        bool                                allow_reclaim = true;

        ~Phase3Guard() noexcept {
            self->vision_borrow_active_.store(false, std::memory_order_release);
            if (self->finalized_ && !self->groups_.empty()) {
                if (allow_reclaim) {
                    (void) self->reclaim_unused_vram_chunks_locked();
                    (void) self->reclaim_unused_temp_ram_chunks_locked();
                }

                // Verify no non-contiguous group was left without a device pointer table.
                for (uint32_t g = 0; g < self->groups_.size(); ++g) {
                    const auto &gr = self->groups_[g];
                    if (!gr.tensors.empty() && !gr.tensors[0].contiguous_vram && gr.tensors[0].d_ptr_table == nullptr) {
                        self->quarantine_locked(
                            "restore_vram_after_vision: non-contiguous group has null device pointer table",
                            static_cast<int32_t>(g));
                    }
                }

                // Never discard ensure_group_disk_ring_locked failure when Disk-tier experts remain.
                uint32_t unrestored_disk   = 0;
                uint32_t missing_ring_grps = 0;
                std::vector<uint8_t> checked_ring_grp(self->groups_.size(), 0u);
                for (size_t i = 0; i < lease_ref.items.size(); ++i) {
                    if (i < restored_flags.size() && restored_flags[i]) continue;
                    const auto &it = lease_ref.items[i];
                    if (it.group < self->groups_.size() &&
                        self->policy_.tier(it.group, it.expert) == ExpertTier::Disk) {
                        ++unrestored_disk;
                        if (!checked_ring_grp[it.group]) {
                            checked_ring_grp[it.group] = 1u;
                            auto &gr                   = self->groups_[it.group];
                            if (gr.disk_ring_ptr == nullptr || gr.disk_ring_slots == 0u) {
                                bool ring_ok = false;
                                try {
                                    ring_ok = self->ensure_group_disk_ring_locked(ops_ref, gr, 1u);
                                } catch (...) {
                                    ring_ok = false;
                                }
                                if (!ring_ok || gr.disk_ring_ptr == nullptr || gr.disk_ring_slots == 0u) {
                                    gr.disk_ring_missing = true;
                                    ++missing_ring_grps;
                                    std::fprintf(
                                        stderr,
                                        "maya-core: warning: ExpertPool group %u retained Disk-tier experts after "
                                        "vision restore without a disk staging ring (external VRAM contention)\n",
                                        it.group);
                                } else {
                                    gr.disk_ring_missing = false;
                                }
                            } else {
                                gr.disk_ring_missing = false;
                            }
                        }
                    }
                }
                lease_ref.unrestored_disk_experts  = unrestored_disk;
                lease_ref.missing_disk_ring_groups = missing_ring_grps;

                if (lease_ref.acquired_mmap_lease && self->policy_.stats().disk_experts == 0u &&
                    self->policy_.stats().ram_experts == 0u &&
                    !(self->has_ram_cap_ && self->ram_cap_bytes_ == 0u)) {
                    self->persistent_mmap_lease_.reset();
                }

                // Compute exact pre-borrow tier/slot/contiguous parity for --repeatable callers.
                bool exact_ok = (restored_cnt == lease_ref.reclaimed_experts) &&
                                !self->pool_quarantined_.load(std::memory_order_acquire);
                if (exact_ok) {
                    for (const auto &it : lease_ref.items) {
                        if (it.group >= self->groups_.size() || it.expert >= self->groups_[it.group].n_expert) {
                            exact_ok = false;
                            break;
                        }
                        const auto &gr       = self->groups_[it.group];
                        const bool is_contig = !gr.tensors.empty() && gr.tensors[0].contiguous_vram;
                        if (self->policy_.tier(it.group, it.expert) != it.pre_borrow_tier ||
                            self->policy_.slot(it.group, it.expert) != it.pre_borrow_slot ||
                            is_contig != it.was_contiguous_vram) {
                            exact_ok = false;
                            break;
                        }
                    }
                }
                lease_ref.exact_parity_restored = exact_ok;

                self->residency_gen_.store(self->policy_.residency_generation(), std::memory_order_release);
                self->structural_residency_gen_.fetch_add(1u, std::memory_order_release);
                self->vram_budget_.expert_vram_allocated = self->policy_.stats().vram_bytes;
            }
            lease_ref.restored_experts = restored_cnt;
            lease_ref.restored_bytes   = restored_b;
            lease_ref.restore_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_tp).count();
        }
    } p3{this, ops, lease, t0, item_restored, restored_experts, restored_bytes, true};

    if (!finalized_ || lease.items.empty() || groups_.empty()) {
        return 0u;
    }

    // Phase 1: Try restoring any whole formerly-contiguous VRAM groups back to contiguous VRAM
    // (preserving zero-indirection fast path and exact byte footprint when VRAM fits).
    std::unordered_map<uint32_t, std::vector<size_t>> contig_groups;
    for (size_t i = 0; i < lease.items.size(); ++i) {
        const auto &it = lease.items[i];
        if (it.was_contiguous_vram && it.group < groups_.size()) {
            contig_groups[it.group].push_back(i);
        }
    }
    for (const auto &kv : contig_groups) {
        const uint32_t g   = kv.first;
        const auto    &idx = kv.second;
        auto          &gr  = groups_[g];
        if (idx.size() != gr.n_expert || gr.tensors.empty() || gr.tensors[0].contiguous_vram) continue;

        bool     can_contig   = true;
        uint64_t contig_total = 0;
        for (const auto &tr : gr.tensors) {
            if (!tr.spec.native_ok || !tr.spec.tensor) {
                can_contig = false;
                break;
            }
            contig_total += align_up(static_cast<uint64_t>(tr.spec.tensor->nbytes));
        }
        if (!can_contig) continue;
        for (size_t ii : idx) {
            const auto      &it    = lease.items[ii];
            const ExpertTier cur_t = policy_.tier(g, it.expert);
            if (cur_t == ExpertTier::Vram) {
                can_contig = false;
                break;
            }
            if (cur_t == ExpertTier::Disk && !has_disk_source_locked(gr)) {
                can_contig = false;
                break;
            }
        }
        uint64_t live_headroom = 0;
        try {
            live_headroom = live_vram_headroom_locked(ops);
        } catch (...) {
            live_headroom = 0;
        }
        if (!can_contig || live_headroom < contig_total) continue;

        std::vector<void *> new_ptrs(gr.tensors.size(), nullptr);
        bool                alloc_ok = true;
        try {
            for (size_t t = 0; t < gr.tensors.size(); ++t) {
                new_ptrs[t] = alloc_tracked(static_cast<size_t>(gr.tensors[t].spec.tensor->nbytes), q4_mem::device);
                if (!new_ptrs[t]) {
                    alloc_ok = false;
                    break;
                }
            }
        } catch (...) {
            alloc_ok = false;
        }
        if (!alloc_ok) {
            for (void *p : new_ptrs) {
                if (p) free_tracked(p, q4_mem::device);
            }
            continue;
        }

        // Map expert -> lease item index for deterministic restore.
        std::vector<size_t> exp_to_item(gr.n_expert, SIZE_MAX);
        for (size_t ii : idx) exp_to_item[lease.items[ii].expert] = ii;

        try {
            run_device_swap_fence(ops, launch, [&](const q4_launch &l_copy) {
                for (size_t t = 0; t < gr.tensors.size(); ++t) {
                    auto    &tr  = gr.tensors[t];
                    uint8_t *dst = static_cast<uint8_t *>(new_ptrs[t]);
                    for (uint32_t e = 0; e < gr.n_expert; ++e) {
                        uint8_t *dst_e = dst + static_cast<uint64_t>(e) * tr.spec.slice_bytes;
                        if (policy_.tier(g, e) == ExpertTier::Ram && tr.h_ptrs[e] != nullptr) {
                            ops.copy(l_copy, dst_e, tr.h_ptrs[e], static_cast<size_t>(tr.spec.slice_bytes));
                        } else {
                            copy_expert_from_source(ops, l_copy, tr.spec, e, dst_e, /*dst_is_device=*/true);
                        }
                    }
                }
            });
        } catch (...) {
            q4_launch lc = launch;
            lc.queue     = q4_queue_copy;
            q4_launch lcomp = launch;
            lcomp.queue     = q4_queue_compute;
            bool copy_synced = false;
            try {
                ops.sync(lc);
                copy_synced = true;
            } catch (...) {
            }
            try {
                ops.sync(lcomp);
            } catch (...) {
            }
            if (copy_synced) {
                for (void *p : new_ptrs) {
                    if (p) free_tracked(p, q4_mem::device);
                }
            } else {
                for (size_t t = 0; t < new_ptrs.size(); ++t) {
                    if (new_ptrs[t]) {
                        (void) add_chunk_locked(AllocChunk{
                            new_ptrs[t], align_up(static_cast<uint64_t>(gr.tensors[t].spec.tensor->nbytes)),
                            q4_mem::device, false, 0u, 0u, false});
                    }
                }
                p3.allow_reclaim = false;
                quarantine_locked("restore_vram_after_vision Phase 1: copy-queue sync failed on unwind",
                                  static_cast<int32_t>(g));
            }
            continue;
        }

        // Commit contiguous VRAM restoration and release temporary pointer tables.
        for (size_t t = 0; t < gr.tensors.size(); ++t) {
            auto          &tr     = gr.tensors[t];
            const uint64_t nbytes = static_cast<uint64_t>(tr.spec.tensor->nbytes);
            const int32_t  cid    = add_chunk_locked(
                AllocChunk{new_ptrs[t], align_up(nbytes), q4_mem::device, false, 0u, 0u, false});
            if (tr.d_ptr_table != nullptr) {
                free_tracked(tr.d_ptr_table, q4_mem::device);
                tr.d_ptr_table = nullptr;
                tr.d_ptr_bytes = 0;
            }
            if (tr.d_vram_ptr_table != nullptr) {
                free_tracked(tr.d_vram_ptr_table, q4_mem::device);
                tr.d_vram_ptr_table = nullptr;
            }
            if (tr.d_gpu_visible_ptr_table != nullptr) {
                free_tracked(tr.d_gpu_visible_ptr_table, q4_mem::device);
                tr.d_gpu_visible_ptr_table = nullptr;
            }
            tr.d_vram_ptrs.clear();
            tr.d_gpu_visible_ptrs.clear();
            tr.contiguous_vram     = true;
            tr.contig_chunk_id     = cid;
            tr.wdesc.data          = static_cast<const uint8_t *>(new_ptrs[t]);
            tr.wdesc.experts       = nullptr;
            tr.wdesc.expert_stride = tr.spec.slice_bytes;
            tr.wdesc_vram          = q4_wdesc{};
            tr.wdesc_gpu_visible   = q4_wdesc{};
            for (uint32_t e = 0; e < gr.n_expert; ++e) {
                const uint8_t *ep = tr.wdesc.data + static_cast<uint64_t>(e) * tr.spec.slice_bytes;
                tr.h_ptrs[e]      = ep;
                tr.d_ptrs[e]      = ep;
            }
        }
        for (uint32_t e = 0; e < gr.n_expert; ++e) {
            const size_t ii = exp_to_item[e];
            const auto  &it = lease.items[ii];
            (void) policy_.apply_promotion_to_vram(g, e, it.pre_borrow_slot, it.pre_cooldown_until);
            item_restored[ii] = 1u;
            ++restored_experts;
        }
        restored_bytes += contig_total;
    }

    // Phase 2: Restore all remaining chunked items (and any contiguous group that couldn't fit
    // contiguously) into fresh VRAM slabs strictly respecting live effective_reserve_bytes.
    // Order RAM-parked items first so temporary host_mapped RAM chunks empty & release first!
    std::vector<size_t> rem_indices;
    rem_indices.reserve(lease.items.size());
    for (size_t i = 0; i < lease.items.size(); ++i) {
        if (item_restored[i]) continue;
        const auto &it = lease.items[i];
        if (it.group >= groups_.size() || it.expert >= groups_[it.group].n_expert) continue;
        if (policy_.tier(it.group, it.expert) == ExpertTier::Vram) continue;
        if (policy_.tier(it.group, it.expert) == ExpertTier::Ram) rem_indices.push_back(i);
    }
    for (size_t i = 0; i < lease.items.size(); ++i) {
        if (item_restored[i]) continue;
        const auto &it = lease.items[i];
        if (it.group >= groups_.size() || it.expert >= groups_[it.group].n_expert) continue;
        if (policy_.tier(it.group, it.expert) == ExpertTier::Disk) rem_indices.push_back(i);
    }

    if (!rem_indices.empty()) {
        uint64_t total_expert_bytes = 0;
        for (const auto &gr : groups_) {
            total_expert_bytes += static_cast<uint64_t>(gr.n_expert) * gr.expert_bytes;
        }
        q4_dev_info di{};
        bool        info_ok = false;
        try {
            di      = ops.info(dev_);
            info_ok = true;
        } catch (...) {
            info_ok = false;
        }
        if (info_ok) {
            const uint64_t max_chunk       = (di.max_alloc > 0u) ? (std::min<uint64_t>)(di.max_alloc, 4ull << 30) : (4ull << 30);
            uint64_t vram_chunk_gran = (total_expert_bytes < (16ull << 20)) ? kAlign : (64ull << 20);
#if defined(_WIN32)
            if (!di.integrated && di.backend == "hip" && total_expert_bytes >= (16ull << 20)) {
                vram_chunk_gran = win_hip_vram_chunk_gran(di.mem_total, max_chunk, groups_.size());
            }
#endif

            std::unordered_map<uint64_t, uint64_t> rem_bytes_by_size;
            for (size_t ii : rem_indices) {
                const uint64_t eb = align_up(groups_[lease.items[ii].group].expert_bytes);
                rem_bytes_by_size[eb] += eb;
            }

            struct RestoreSlabAlloc {
                ExpertPool *self;
                q4_dev_ops &ops;
                uint64_t    max_chunk_bytes;
                uint64_t    chunk_granularity;
                uint8_t    *cur_ptr      = nullptr;
                uint64_t    cur_used     = 0;
                uint64_t    cur_size     = 0;
                int32_t     cur_chunk_id = -1;

                std::pair<uint8_t *, int32_t> take(uint64_t bytes, uint64_t rem_same_bytes) {
                    const uint64_t need = align_up(bytes);
                    if (cur_ptr && cur_used + need <= cur_size) {
                        uint8_t *p = cur_ptr + cur_used;
                        cur_used += need;
                        return {p, cur_chunk_id};
                    }
                    uint64_t headroom = 0;
                    try {
                        headroom = self->live_vram_headroom_locked(ops);
                    } catch (...) {
                        return {nullptr, -1};
                    }
                    if (headroom < need) return {nullptr, -1};
                    const uint64_t gran = (std::min<uint64_t>)(max_chunk_bytes, chunk_granularity);
                    uint64_t       csz  = need;
                    if (gran > need) csz = (gran / need) * need;
                    if (rem_same_bytes >= need) {
                        const uint64_t rem_aligned = (rem_same_bytes / need) * need;
                        if (rem_aligned >= need && rem_aligned < csz) csz = rem_aligned;
                    }
                    if (csz > headroom) csz = (headroom / need) * need;
                    if (csz < need) return {nullptr, -1};

                    void *p = nullptr;
                    try {
                        p = self->alloc_tracked(static_cast<size_t>(csz), q4_mem::device);
                    } catch (...) {
                        return {nullptr, -1};
                    }
                    if (!p) return {nullptr, -1};
                    cur_chunk_id =
                        self->add_chunk_locked(AllocChunk{p, csz, q4_mem::device, false, 0u, 0u, false});
                    cur_ptr      = static_cast<uint8_t *>(p);
                    cur_used     = need;
                    cur_size     = csz;
                    return {cur_ptr, cur_chunk_id};
                }
            } rslab{this, ops, max_chunk, vram_chunk_gran};

            struct PlannedRestore {
                size_t   item_idx = 0;
                uint8_t *dst_ptr  = nullptr;
                int32_t  dst_cid  = -1;
            };
            std::vector<PlannedRestore> planned;
            planned.reserve(rem_indices.size());

            for (size_t ii : rem_indices) {
                const auto      &it    = lease.items[ii];
                auto            &gr    = groups_[it.group];
                const uint64_t   eb    = align_up(gr.expert_bytes);
                const ExpertTier cur_t = policy_.tier(it.group, it.expert);
                const bool       readable =
                    (cur_t == ExpertTier::Ram && !gr.tensors.empty() && gr.tensors[0].h_ptrs[it.expert] != nullptr) ||
                    (cur_t == ExpertTier::Disk && has_disk_source_locked(gr));
                if (!readable) {
                    rem_bytes_by_size[eb] = sub_sat(rem_bytes_by_size[eb], eb);
                    continue;
                }
                const auto [ptr, cid] = rslab.take(gr.expert_bytes, rem_bytes_by_size[eb]);
                rem_bytes_by_size[eb] = sub_sat(rem_bytes_by_size[eb], eb);
                if (ptr == nullptr) continue;  // External VRAM contention -> leave safely in RAM/Disk
                planned.push_back(PlannedRestore{ii, ptr, cid});
            }

            if (!planned.empty()) {
                // Ensure any formerly-contiguous group falling back to chunked restore has committed
                // device pointer tables BEFORE promoting experts into it.
                q4_launch l_copy = launch;
                l_copy.queue     = q4_queue_copy;
                std::vector<uint8_t> table_bad_group(groups_.size(), 0u);
                for (const auto &pr : planned) {
                    const uint32_t g  = lease.items[pr.item_idx].group;
                    auto          &gr = groups_[g];
                    if (table_bad_group[g]) continue;
                    if (!gr.tensors.empty() && gr.tensors[0].d_ptr_table == nullptr && !gr.tensors[0].contiguous_vram) {
                        const size_t        tbl_bytes = static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *);
                        std::vector<void *> new_tbls(gr.tensors.size(), nullptr);
                        std::vector<void *> new_vram_tbls(gr.tensors.size(), nullptr);
                        try {
                            for (size_t t = 0; t < gr.tensors.size(); ++t) {
                                new_tbls[t]      = alloc_tracked(tbl_bytes, q4_mem::device);
                                new_vram_tbls[t] = alloc_tracked(tbl_bytes, q4_mem::device);
                                if (!new_tbls[t] || !new_vram_tbls[t]) {
                                    throw std::runtime_error("ExpertPool: restore pointer table alloc returned null");
                                }
                            }
                            upload_and_commit_ptr_tables_locked(ops, l_copy, gr, new_tbls, new_vram_tbls, /*do_sync=*/true);
                        } catch (...) {
                            bool copy_synced = false;
                            try {
                                ops.sync(l_copy);
                                copy_synced = true;
                            } catch (...) {
                            }
                            for (size_t t = 0; t < gr.tensors.size(); ++t) {
                                auto &tr              = gr.tensors[t];
                                tr.d_ptr_table        = nullptr;
                                tr.d_vram_ptr_table   = nullptr;
                                tr.d_ptr_bytes        = 0;
                                tr.wdesc.experts      = nullptr;
                                tr.wdesc_vram.experts = nullptr;
                                if (copy_synced) {
                                    if (new_tbls[t]) {
                                        free_tracked(new_tbls[t], q4_mem::device);
                                        new_tbls[t] = nullptr;
                                    }
                                    if (new_vram_tbls[t]) {
                                        free_tracked(new_vram_tbls[t], q4_mem::device);
                                        new_vram_tbls[t] = nullptr;
                                    }
                                } else {
                                    if (new_tbls[t]) {
                                        (void) add_chunk_locked(AllocChunk{new_tbls[t], align_up(tbl_bytes), q4_mem::device, 0u, false});
                                        new_tbls[t] = nullptr;
                                    }
                                    if (new_vram_tbls[t]) {
                                        (void) add_chunk_locked(AllocChunk{new_vram_tbls[t], align_up(tbl_bytes), q4_mem::device, 0u, false});
                                        new_vram_tbls[t] = nullptr;
                                    }
                                }
                            }
                            table_bad_group[g] = 1u;
                            quarantine_locked("restore_vram_after_vision Phase 2: pointer-table creation/sync failed",
                                              static_cast<int32_t>(g));
                        }
                    }
                }

                // Pre-reserve vram_slot_ptrs/vram_slot_chunk and d_vram_ptrs BEFORE run_device_swap_fence.
                std::vector<size_t> add_vram_slots(groups_.size(), 0u);
                for (const auto &pr : planned) {
                    const uint32_t g = lease.items[pr.item_idx].group;
                    if (!table_bad_group[g]) ++add_vram_slots[g];
                }
                for (uint32_t g = 0; g < groups_.size(); ++g) {
                    auto &gr = groups_[g];
                    if (add_vram_slots[g] > 0u) {
                        if (gr.vram_slot_chunk.size() < gr.vram_slot_ptrs.size()) {
                            gr.vram_slot_chunk.resize(gr.vram_slot_ptrs.size(), -1);
                        }
                        const size_t cap = gr.vram_slot_ptrs.size() + add_vram_slots[g];
                        gr.vram_slot_ptrs.reserve(cap);
                        gr.vram_slot_chunk.reserve(cap);
                    }
                    for (auto &tr : gr.tensors) {
                        tr.d_vram_ptrs.reserve(gr.n_expert);
                    }
                }

                std::vector<uint8_t> dirty_groups(groups_.size(), 0u);
                try {
                    run_device_swap_fence(ops, launch, [&](const q4_launch &l_cp) {
                        for (const auto &pr : planned) {
                            const auto    &it = lease.items[pr.item_idx];
                            const uint32_t g  = it.group;
                            const uint32_t e  = it.expert;
                            if (table_bad_group[g]) continue;
                            auto            &gr    = groups_[g];
                            const ExpertTier cur_t = policy_.tier(g, e);
                            if (cur_t == ExpertTier::Vram) continue;

                            uint64_t off = 0;
                            if (cur_t == ExpertTier::Ram && !gr.tensors.empty() && gr.tensors[0].h_ptrs[e] != nullptr) {
                                for (auto &tr : gr.tensors) {
                                    ops.copy(l_cp, pr.dst_ptr + off, tr.h_ptrs[e],
                                             static_cast<size_t>(tr.spec.slice_bytes));
                                    off += tr.spec.aligned_bytes;
                                }
                            } else {
                                for (auto &tr : gr.tensors) {
                                    copy_expert_from_source(ops, l_cp, tr.spec, e, pr.dst_ptr + off,
                                                            /*dst_is_device=*/true);
                                    off += tr.spec.aligned_bytes;
                                }
                            }

                            const int32_t vslot =
                                assign_vram_slot_locked(gr, pr.dst_ptr, pr.dst_cid, it.pre_borrow_slot);
                            if (policy_.apply_promotion_to_vram(g, e, vslot, it.pre_cooldown_until)) {
                                uint64_t ptr_off = 0;
                                for (auto &tr : gr.tensors) {
                                    tr.h_ptrs[e] = pr.dst_ptr + ptr_off;
                                    tr.d_ptrs[e] = pr.dst_ptr + ptr_off;
                                    ptr_off += tr.spec.aligned_bytes;
                                }
                                for (int32_t &ow : gr.disk_ring_owner) {
                                    if (ow == static_cast<int32_t>(e)) ow = -1;
                                }
                                dirty_groups[g]            = 1u;
                                item_restored[pr.item_idx] = 1u;
                                ++restored_experts;
                                restored_bytes += gr.expert_bytes;
                            }
                        }
                        for (uint32_t g = 0; g < groups_.size(); ++g) {
                            if (dirty_groups[g]) {
                                sync_ptr_tables(ops, l_cp, groups_[g], /*do_sync=*/false);
                            }
                        }
                    });
                } catch (...) {
                    q4_launch lc = launch;
                    lc.queue     = q4_queue_copy;
                    q4_launch lcomp = launch;
                    lcomp.queue     = q4_queue_compute;
                    bool copy_synced = false;
                    try {
                        ops.sync(lc);
                        copy_synced = true;
                    } catch (...) {
                    }
                    try {
                        ops.sync(lcomp);
                    } catch (...) {
                    }

                    bool all_tables_synced = copy_synced;
                    for (uint32_t g = 0; g < groups_.size(); ++g) {
                        if (!dirty_groups[g]) continue;
                        try {
                            sync_ptr_tables(ops, lc, groups_[g], /*do_sync=*/true);
                        } catch (...) {
                            all_tables_synced = false;
                            quarantine_locked("restore_vram_after_vision Phase 2: dirty group sync_ptr_tables failed on unwind",
                                              static_cast<int32_t>(g));
                        }
                    }
                    if (!copy_synced) {
                        quarantine_locked("restore_vram_after_vision Phase 2: copy-queue sync failed on unwind");
                    }
                    if (!copy_synced || !all_tables_synced) {
                        p3.allow_reclaim = false;
                    }
                    throw;
                }
            }
        }
    }

    return restored_experts;
}

LateAllocDecision ExpertPool::check_late_vram_alloc(q4_dev_ops &ops, const q4_launch &launch, uint64_t request_bytes,
                                                    LateAllocKind kind, bool essential) {
    throw_if_poisoned();
    LateAllocDecision dec{};
    uint64_t reserve_floor      = 0;
    uint64_t driver_margin      = 0;
    uint64_t protected_reserve  = 0;
    bool     explicit_drv       = false;
    bool     discrete           = false;
    bool     quarantined        = false;
    {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        quarantined       = is_quarantined_locked() || corrupted_.load(std::memory_order_acquire);
        discrete          = !integrated_;
        driver_margin     = vram_budget_.driver_margin_bytes;
        reserve_floor     = vram_budget_.effective_reserve_bytes;
        explicit_drv      = ext_reserve_.explicit_driver_margin;
        // User, vision, drafter, AND any explicit user-configured driver margin are strictly protected (P1.1).
        protected_reserve = explicit_drv ? reserve_floor : sub_sat(reserve_floor, driver_margin);
    }
    const q4_dev_info live_di = ops.info(launch.dev);
    if (discrete && live_di.backend == "hip") {
        // Preserve HIP's 512 MiB late-alloc safety floor alongside protected reserves.
        reserve_floor = std::max<uint64_t>(reserve_floor, 512ull << 20);
    }

    dec.live_free_before    = live_di.mem_free;
    dec.live_free_after     = live_di.mem_free;
    dec.reserve_floor_bytes = reserve_floor;

    if (quarantined) {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        ++late_alloc_denials_;
        dec.allowed = false;
        dec.reason  = "denied_pool_quarantined";
        return dec;
    }
    if (live_di.mem_free == 0u && request_bytes > 0u) {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        ++late_alloc_denials_;
        dec.allowed = false;
        dec.reason  = "denied_unknown_or_zero_free_memory";
        return dec;
    }

    // Headroom check: sufficient free VRAM above the full effective reserve floor (incl. driver margin, P1.1).
    if (live_di.mem_free >= reserve_floor && (live_di.mem_free - reserve_floor) >= request_bytes) {
        dec.allowed = true;
        dec.reason  = "ok";
        return dec;
    }

    // Tight reserve on discrete card:
    //   - For non-essential expert slot growth, deny immediately.
    //   - For KV grow / scratch expand, attempt graceful spill/demotion of cold VRAM experts to
    //     RAM/Disk first to reclaim real VRAM headroom before deciding admission.
    //   - Never silently consume default driver margin without demotion, and NEVER eat into protected
    //     user/vision/drafter or explicit driver reserve bytes (P1.1).
    if (discrete) {
        const uint64_t need_total = add_sat(request_bytes, reserve_floor);
        const uint64_t shortfall  = sub_sat(need_total, live_di.mem_free);

        if (kind == LateAllocKind::ExpertSlotGrow && !essential) {
            {
                std::lock_guard<std::mutex> lk(pool_mtx_);
                ++late_alloc_denials_;
            }
            dec.allowed = false;
            dec.reason  = "denied_low_reserve_expert_slot_grow";
            return dec;
        }

        if (shortfall > 0 && finalized_ && !vision_borrow_active_.load(std::memory_order_acquire) &&
            !is_quarantined_locked()) {
            uint64_t reclaimed = 0;
            const uint32_t n_dem = demote_cold_vram_experts(ops, launch, shortfall, &reclaimed);
            if (const char *st = std::getenv("MAYA_Q4_W31A_STATS"); st && st[0] == '1') {
                const q4_dev_info dbg_di = ops.info(launch.dev);
                std::fprintf(stderr,
                             "w31a_late: kind=%d req=%.1fMiB free_before=%.1fMiB floor=%.1fMiB shortfall=%.1fMiB "
                             "dem=%u reclaimed=%.1fMiB free_after=%.1fMiB\n",
                             static_cast<int>(kind),
                             static_cast<double>(request_bytes) / (1024.0 * 1024.0),
                             static_cast<double>(live_di.mem_free) / (1024.0 * 1024.0),
                             static_cast<double>(reserve_floor) / (1024.0 * 1024.0),
                             static_cast<double>(shortfall) / (1024.0 * 1024.0),
                             n_dem,
                             static_cast<double>(reclaimed) / (1024.0 * 1024.0),
                             static_cast<double>(dbg_di.mem_free) / (1024.0 * 1024.0));
            }
            if (n_dem > 0) {
                dec.spilled_experts = true;
                dec.experts_demoted = n_dem;
                dec.bytes_reclaimed = reclaimed;
            }
            const q4_dev_info post_di = ops.info(launch.dev);
            dec.live_free_after       = post_di.mem_free;
            if (post_di.mem_free >= reserve_floor && (post_di.mem_free - reserve_floor) >= request_bytes) {
                dec.allowed = true;
                dec.reason  = "allowed_after_spill_to_cpu_ram_lane";
                return dec;
            }
            // Essential allocation may dip into default (non-explicit) driver margin ONLY AFTER cold VRAM
            // experts were actually demoted to reclaim VRAM, and NEVER into protected reserve bytes (P1.1)!
            if (essential && !explicit_drv && dec.spilled_experts && post_di.mem_free >= protected_reserve &&
                (post_di.mem_free - protected_reserve) >= request_bytes) {
                dec.allowed = true;
                dec.reason  = "essential_allowed_within_driver_margin_after_spill";
                return dec;
            }
        }

        {
            std::lock_guard<std::mutex> lk(pool_mtx_);
            ++late_alloc_denials_;
        }
        dec.allowed = false;
        dec.reason  = dec.spilled_experts ? "denied_protected_reserve_even_after_spill" : "denied_protected_reserve";
        return dec;
    }

    // Integrated APU unified memory: allow unless device literally cannot satisfy request_bytes.
    dec.allowed = (live_di.mem_free >= request_bytes);
    if (!dec.allowed) {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        ++late_alloc_denials_;
        dec.reason = "denied_apu_insufficient_free";
    } else {
        dec.reason = "ok_apu";
    }
    return dec;
}

void ExpertPool::cool() {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    policy_.cool();
}

void ExpertPool::reset_cold(q4_dev_ops &ops, const q4_launch &launch) {
    ScopedDmaLease              dlk(this, dma_lease_mtx_);
    std::lock_guard<std::mutex> lk(pool_mtx_);
    throw_if_poisoned();
    ensure_not_quarantined_locked();
    if (vision_borrow_active_.load(std::memory_order_acquire)) {
        throw std::runtime_error("ExpertPool::reset_cold: blocked while a VisionVramLease is active");
    }
    if (!finalized_) {
        policy_.reset_cold();
        extra_vram_hits_.store(0u, std::memory_order_relaxed);
        extra_ram_hits_.store(0u, std::memory_order_relaxed);
        extra_disk_hits_.store(0u, std::memory_order_relaxed);
        return;
    }
    if (!async_flights_.empty()) {
        drain_async_swaps_locked(ops, launch);
    }
    bool any_disk_staged = false;
    for (const auto &gr : groups_) {
        for (int32_t ow : gr.disk_ring_owner) {
            if (ow >= 0) {
                any_disk_staged = true;
                break;
            }
        }
        if (any_disk_staged) break;
    }
    const bool had_moves =
        (policy_.stats().promotions > 0 || policy_.stats().demotions > 0 || needs_cold_restore_ || any_disk_staged);
    const uint64_t exposed_gen_before = residency_gen_.load(std::memory_order_acquire);
    invalidate_dma_stage_cache_locked();
    ++dma_stage_bank_gen_;
    if (!had_moves) {
        policy_.reset_cold();
        extra_vram_hits_.store(0u, std::memory_order_relaxed);
        extra_ram_hits_.store(0u, std::memory_order_relaxed);
        extra_disk_hits_.store(0u, std::memory_order_relaxed);
        (void) reclaim_unused_temp_ram_chunks_locked();
        (void) reclaim_unused_vram_chunks_locked();
        residency_gen_.store(std::max(policy_.residency_generation(), exposed_gen_before), std::memory_order_release);
        structural_residency_gen_.fetch_add(1u, std::memory_order_release);
        return;
    }

    // P0.4: Keep movement history intact (do NOT call policy_.reset_cold()) until restoration completes!
    needs_cold_restore_ = true;

    // P0.3 + P0.4: Perform ALL snapshots, VRAM slot allocations, and host pointer-table allocations
    // BEFORE writing any live slot or mutating policy_!
    // On unmapped groups, snapshot EVERY endangered live RAM and VRAM source so cyclic slot swaps
    // (e.g. VRAM 0, RAM A=2, RAM B=0) never overwrite an unread source during expert-order restore!
    struct RestoredGroupState {
        std::vector<std::vector<const uint8_t *>> next_h_ptrs;
        std::vector<std::vector<const uint8_t *>> next_d_ptrs;
        std::vector<std::vector<const uint8_t *>> next_vram_ptrs;
        std::vector<std::vector<const uint8_t *>> next_vis_ptrs;
        bool                                      touched      = false;
        bool                                      any_unmapped = false;
    };
    std::vector<RestoredGroupState>                restored(groups_.size());
    std::vector<std::vector<std::vector<uint8_t>>> snapshots(groups_.size());

    struct NewVramSlot {
        uint32_t g   = 0;
        uint32_t vs  = 0;
        int32_t  cid = -1;
        uint8_t *ptr = nullptr;
    };
    std::vector<NewVramSlot> new_vram_slots;
    bool vram_slots_committed = false;
    bool vram_slots_retained  = false;
    struct NewVramSlotsGuard {
        ExpertPool               *self;
        std::vector<NewVramSlot> &slots;
        bool                     &committed;
        bool                     &retained;
        ~NewVramSlotsGuard() noexcept {
            if (committed || retained) return;
            for (const auto &s : slots) {
                if (s.cid >= 0 && static_cast<size_t>(s.cid) < self->chunks_.size()) {
                    auto &ch = self->chunks_[static_cast<size_t>(s.cid)];
                    if (ch.ptr != nullptr) {
                        self->free_tracked(ch.ptr, q4_mem::device);
                        ch.bytes = 0;
                    }
                }
            }
        }
    } vram_slots_guard{this, new_vram_slots, vram_slots_committed, vram_slots_retained};

    for (uint32_t g = 0; g < groups_.size(); ++g) {
        auto &gr = groups_[g];
        if (gr.tensors.empty() || gr.tensors[0].contiguous_vram) continue;
        const size_t n_t    = gr.tensors.size();
        restored[g].touched = true;
        bool any_unmapped   = false;
        for (const auto &tr : gr.tensors) {
            if (!tr.spec.tensor || !tr.spec.tensor->data) {
                any_unmapped = true;
                break;
            }
        }
        restored[g].any_unmapped = any_unmapped;

        // Pre-allocate ALL host pointer vectors BEFORE any GPU/RAM mutation (P0.4).
        restored[g].next_h_ptrs.assign(n_t, std::vector<const uint8_t *>(gr.n_expert, nullptr));
        restored[g].next_d_ptrs.assign(n_t, std::vector<const uint8_t *>(gr.n_expert, nullptr));
        restored[g].next_vram_ptrs.assign(n_t, std::vector<const uint8_t *>(gr.n_expert, nullptr));
        restored[g].next_vis_ptrs.assign(n_t, std::vector<const uint8_t *>(gr.n_expert, nullptr));

        // Pre-allocate any missing initial VRAM slots BEFORE mutating payloads or policy_.
        uint32_t max_vs = static_cast<uint32_t>(gr.vram_slot_ptrs.size());
        for (uint32_t e = 0; e < gr.n_expert; ++e) {
            if (policy_.init_tier(g, e) == ExpertTier::Vram) {
                const int32_t slot = policy_.init_slot(g, e);
                if (slot >= 0 && static_cast<uint32_t>(slot) + 1u > max_vs) {
                    max_vs = static_cast<uint32_t>(slot) + 1u;
                }
            }
        }
        gr.vram_slot_ptrs.reserve(max_vs);
        gr.vram_slot_chunk.reserve(max_vs);
        for (uint32_t e = 0; e < gr.n_expert; ++e) {
            if (policy_.init_tier(g, e) == ExpertTier::Vram) {
                const int32_t slot = policy_.init_slot(g, e);
                if (slot >= 0) {
                    const uint32_t vs = static_cast<uint32_t>(slot);
                    const bool exists = (vs < gr.vram_slot_ptrs.size() && gr.vram_slot_ptrs[vs] != nullptr);
                    bool already_pending = false;
                    for (const auto &ns : new_vram_slots) {
                        if (ns.g == g && ns.vs == vs) {
                            already_pending = true;
                            break;
                        }
                    }
                    if (!exists && !already_pending) {
                        const uint64_t need_b = align_up(gr.expert_bytes);
                        if (!integrated_) {
                            const q4_dev_info rdi    = ops.info(dev_);
                            const uint64_t    rfloor = effective_bank_reserve_locked(0u);
                            if (rdi.mem_free < rfloor || (rdi.mem_free - rfloor) < need_b) {
                                quarantine_locked("ExpertPool::reset_cold: insufficient VRAM headroom above reserve floor",
                                                  static_cast<int32_t>(g));
                                throw std::runtime_error(
                                    "ExpertPool::reset_cold: insufficient VRAM headroom above reserve floor to restore cold slot");
                            }
                        }
                        ScopedTrackedAlloc sp(alloc_tracked(static_cast<size_t>(need_b), q4_mem::device),
                                              [this](void *&p) { free_tracked(p, q4_mem::device); });
                        if (!sp.ptr) {
                            quarantine_locked("ExpertPool::reset_cold: VRAM slot allocation returned null",
                                              static_cast<int32_t>(g));
                            throw std::runtime_error("ExpertPool::reset_cold: VRAM slot allocation returned null");
                        }
                        const int32_t cid = register_chunk_locked(
                            AllocChunk{sp.ptr, need_b, q4_mem::device, false, 0u, 0u, false});
                        new_vram_slots.push_back(NewVramSlot{g, vs, cid, static_cast<uint8_t *>(sp.release())});
                    }
                }
            }
        }

        if (any_unmapped) {
            // P0.3 + P0.4: Snapshot EVERY live non-Disk expert (BOTH RAM and VRAM sources!) before any write so
            // cyclic slot swaps can never overwrite an unread source. If D2H snapshot capture fails to drain,
            // retain pageable snapshot buffers in pool quarantine instead of freeing them on unwind!
            snapshots[g].resize(gr.n_expert);
            bool any_vram_snap = false;
            try {
                for (uint32_t e = 0; e < gr.n_expert; ++e) {
                    const ExpertTier itier = policy_.init_tier(g, e);
                    if (itier == ExpertTier::Disk || itier == ExpertTier::Unowned) continue;
                    const ExpertTier ctier = policy_.tier(g, e);
                    if (ctier == ExpertTier::Ram) {
                        const int32_t rs = policy_.slot(g, e);
                        if (rs < 0 || static_cast<uint32_t>(rs) >= gr.ram_slot_ptrs.size() ||
                            gr.ram_slot_ptrs[static_cast<uint32_t>(rs)] == nullptr) {
                            throw std::runtime_error("ExpertPool::reset_cold: source unmapped and RAM copy missing");
                        }
                        snapshots[g][e].resize(static_cast<size_t>(gr.expert_bytes));
                        std::memcpy(snapshots[g][e].data(), gr.ram_slot_ptrs[static_cast<uint32_t>(rs)],
                                    static_cast<size_t>(gr.expert_bytes));
                    } else if (ctier == ExpertTier::Vram) {
                        const int32_t vs = policy_.slot(g, e);
                        if (vs < 0 || static_cast<uint32_t>(vs) >= gr.vram_slot_ptrs.size() ||
                            gr.vram_slot_ptrs[static_cast<uint32_t>(vs)] == nullptr) {
                            throw std::runtime_error("ExpertPool::reset_cold: source unmapped and VRAM copy missing");
                        }
                        snapshots[g][e].resize(static_cast<size_t>(gr.expert_bytes));
                        any_vram_snap = true;
                        ops.copy(launch, snapshots[g][e].data(), gr.vram_slot_ptrs[static_cast<uint32_t>(vs)],
                                 static_cast<size_t>(gr.expert_bytes));
                    } else {
                        throw std::runtime_error("ExpertPool::reset_cold: source unmapped for disk expert");
                    }
                }
                if (any_vram_snap) {
                    ops.sync(launch);
                }
            } catch (...) {
                if (any_vram_snap) {
                    bool snap_drain_ok = true;
                    try { ops.sync(launch); } catch (...) { snap_drain_ok = false; }
                    if (!snap_drain_ok) {
                        quarantine_all_locked();
                        const uint64_t fail_gen = std::max(policy_.residency_generation(), exposed_gen_before) + 1u;
                        residency_gen_.store(fail_gen, std::memory_order_release);
                        structural_residency_gen_.fetch_add(1u, std::memory_order_release);
                        for (auto &gs : snapshots) {
                            for (auto &buf : gs) {
                                retain_undrained_host_buf_locked(std::move(buf));
                            }
                        }
                    }
                }
                throw;
            }
        }
    }

    auto resolve_init_vram_ptr = [&](uint32_t g, uint32_t vs) -> uint8_t * {
        if (vs < groups_[g].vram_slot_ptrs.size() && groups_[g].vram_slot_ptrs[vs] != nullptr) {
            return groups_[g].vram_slot_ptrs[vs];
        }
        for (const auto &ns : new_vram_slots) {
            if (ns.g == g && ns.vs == vs) return ns.ptr;
        }
        return nullptr;
    };

    // Populate pre-allocated pointer tables BEFORE payload writes so zero allocations occur inside the fence!
    for (uint32_t g = 0; g < groups_.size(); ++g) {
        if (!restored[g].touched) continue;
        auto &gr         = groups_[g];
        const size_t n_t = gr.tensors.size();
        for (uint32_t e = 0; e < gr.n_expert; ++e) {
            const ExpertTier tier = policy_.init_tier(g, e);
            const int32_t    slot = policy_.init_slot(g, e);
            uint8_t *base         = nullptr;
            uint8_t *dev_base     = nullptr;
            if (tier == ExpertTier::Vram && slot >= 0) {
                base     = resolve_init_vram_ptr(g, static_cast<uint32_t>(slot));
                dev_base = base;
            } else if (tier == ExpertTier::Ram && slot >= 0 && static_cast<uint32_t>(slot) < gr.ram_slot_ptrs.size()) {
                const uint32_t rs = static_cast<uint32_t>(slot);
                base     = gr.ram_slot_ptrs[rs];
                dev_base = (rs < gr.ram_slot_dev_ptrs.size()) ? gr.ram_slot_dev_ptrs[rs] : nullptr;
            }
            if (base != nullptr) {
                uint64_t off = 0;
                for (size_t t = 0; t < n_t; ++t) {
                    const uint8_t *dp                = (dev_base != nullptr) ? (dev_base + off) : nullptr;
                    restored[g].next_h_ptrs[t][e]    = base + off;
                    restored[g].next_d_ptrs[t][e]    = dp;
                    restored[g].next_vram_ptrs[t][e] = (tier == ExpertTier::Vram) ? dp : nullptr;
                    restored[g].next_vis_ptrs[t][e]  = (integrated_ || tier != ExpertTier::Ram) ? dp : nullptr;
                    off += gr.tensors[t].spec.aligned_bytes;
                }
            }
        }
    }

    // Reload initial slots deterministically behind #2166 per-device swap event fence.
    // P0.4: Pre-reserve quarantine retention storage so failure paths cannot fail to retain undrained buffers!
    {
        size_t snap_cnt = 0;
        size_t ptr_cnt  = 0;
        for (const auto &gs : snapshots) {
            for (const auto &buf : gs) {
                if (!buf.empty()) ++snap_cnt;
            }
        }
        for (const auto &rg : restored) {
            ptr_cnt += rg.next_d_ptrs.size() + rg.next_vram_ptrs.size() + rg.next_vis_ptrs.size();
        }
        quarantined_allocs_.reserve(quarantined_allocs_.size() + new_vram_slots.size());
        quarantined_host_bufs_.reserve(quarantined_host_bufs_.size() + snap_cnt);
        quarantined_ptr_bufs_.reserve(quarantined_ptr_bufs_.size() + ptr_cnt);
    }

    // P0.4: If ANY failure occurs after overwriting live payloads or pointer tables, quarantine ALL pool readers;
    // if l_copy/launch fail to drain, retain new_vram_slots and pageable snapshots/pointer buffers without freeing!
    bool any_payload_mutated = false;
    try {
        run_device_swap_fence(ops, launch, [&](const q4_launch &l_copy) {
            for (uint32_t g = 0; g < groups_.size(); ++g) {
                if (!restored[g].touched) continue;
                auto &gr         = groups_[g];
                const size_t n_t = gr.tensors.size();
                for (uint32_t e = 0; e < gr.n_expert; ++e) {
                    const ExpertTier tier = policy_.init_tier(g, e);
                    const int32_t    slot = policy_.init_slot(g, e);
                    uint8_t *base         = nullptr;
                    bool is_dev           = false;
                    if (tier == ExpertTier::Vram && slot >= 0) {
                        base   = resolve_init_vram_ptr(g, static_cast<uint32_t>(slot));
                        is_dev = true;
                    } else if (tier == ExpertTier::Ram && slot >= 0 &&
                               static_cast<uint32_t>(slot) < gr.ram_slot_ptrs.size()) {
                        base   = gr.ram_slot_ptrs[static_cast<uint32_t>(slot)];
                        is_dev = false;
                    }
                    if (base == nullptr) continue;
                    const uint8_t *snap_src =
                        (!snapshots[g].empty() && !snapshots[g][e].empty()) ? snapshots[g][e].data() : nullptr;
                    uint64_t off = 0;
                    for (size_t t = 0; t < n_t; ++t) {
                        const auto &tr = gr.tensors[t];
                        any_payload_mutated = true;
                        if (tr.spec.tensor != nullptr && tr.spec.tensor->data != nullptr) {
                            copy_expert_from_source(ops, l_copy, tr.spec, e, base + off, is_dev);
                        } else if (snap_src != nullptr) {
                            if (is_dev) {
                                ops.copy(l_copy, base + off, snap_src + off, static_cast<size_t>(tr.spec.slice_bytes));
                            } else {
                                std::memcpy(base + off, snap_src + off, static_cast<size_t>(tr.spec.slice_bytes));
                            }
                        } else {
                            throw std::runtime_error("ExpertPool::reset_cold: source tensor unavailable");
                        }
                        off += tr.spec.aligned_bytes;
                    }
                }
                for (size_t t = 0; t < n_t; ++t) {
                    auto &tr = gr.tensors[t];
                    if (tr.d_ptr_table != nullptr) {
                        any_payload_mutated = true;
                        ops.copy(l_copy, tr.d_ptr_table, restored[g].next_d_ptrs[t].data(),
                                 static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
                        if (tr.d_vram_ptr_table != nullptr) {
                            ops.copy(l_copy, tr.d_vram_ptr_table, restored[g].next_vram_ptrs[t].data(),
                                     static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
                        }
                        if (tr.d_gpu_visible_ptr_table != nullptr) {
                            ops.copy(l_copy, tr.d_gpu_visible_ptr_table, restored[g].next_vis_ptrs[t].data(),
                                     static_cast<size_t>(gr.n_expert) * sizeof(const uint8_t *));
                        }
                    }
                }
            }
            ops.sync(l_copy);
        });
    } catch (...) {
        bool drain_ok = true;
        q4_launch lc  = launch;
        lc.queue      = q4_queue_copy;
        try { ops.sync(lc); } catch (...) { drain_ok = false; }
        try { ops.sync(launch); } catch (...) { drain_ok = false; }
        if (!drain_ok) {
            quarantine_all_locked();
            const uint64_t fail_gen = std::max(policy_.residency_generation(), exposed_gen_before) + 1u;
            residency_gen_.store(fail_gen, std::memory_order_release);
            structural_residency_gen_.fetch_add(1u, std::memory_order_release);
            vram_slots_retained = true;
            for (const auto &s : new_vram_slots) {
                retain_undrained_chunk_locked(s.cid);
            }
            for (auto &gs : snapshots) {
                for (auto &buf : gs) {
                    retain_undrained_host_buf_locked(std::move(buf));
                }
            }
            for (auto &rg : restored) {
                for (auto &v : rg.next_d_ptrs) {
                    retain_undrained_ptr_buf_locked(std::move(v));
                }
                for (auto &v : rg.next_vram_ptrs) {
                    retain_undrained_ptr_buf_locked(std::move(v));
                }
                for (auto &v : rg.next_vis_ptrs) {
                    retain_undrained_ptr_buf_locked(std::move(v));
                }
            }
        } else if (any_payload_mutated) {
            quarantine_all_locked();
            const uint64_t fail_gen = std::max(policy_.residency_generation(), exposed_gen_before) + 1u;
            residency_gen_.store(fail_gen, std::memory_order_release);
            structural_residency_gen_.fetch_add(1u, std::memory_order_release);
        }
        throw;
    }

    // Restoration succeeded: strictly no-throw commit of VRAM slots, policy, pointers, ring state,
    // and allocation-free reclamation of appended RAM/temp/VRAM slots (P0.4 + P1.9 + N1.1)!
    vram_slots_committed = true;
    for (const auto &ns : new_vram_slots) {
        auto &gr = groups_[ns.g];
        if (ns.vs >= gr.vram_slot_ptrs.size()) {
            gr.vram_slot_ptrs.resize(ns.vs + 1u, nullptr);
            gr.vram_slot_chunk.resize(ns.vs + 1u, -1);
        }
        gr.vram_slot_ptrs[ns.vs]  = ns.ptr;
        gr.vram_slot_chunk[ns.vs] = ns.cid;
    }
    policy_.reset_cold();
    extra_vram_hits_.store(0u, std::memory_order_relaxed);
    extra_ram_hits_.store(0u, std::memory_order_relaxed);
    extra_disk_hits_.store(0u, std::memory_order_relaxed);
    needs_cold_restore_ = false;
    for (uint32_t g = 0; g < groups_.size(); ++g) {
        auto &gr = groups_[g];
        if (restored[g].touched) {
            for (size_t t = 0; t < gr.tensors.size(); ++t) {
                auto &tr = gr.tensors[t];
                tr.h_ptrs.swap(restored[g].next_h_ptrs[t]);
                tr.d_ptrs.swap(restored[g].next_d_ptrs[t]);
                if (tr.d_vram_ptr_table != nullptr) {
                    tr.d_vram_ptrs.swap(restored[g].next_vram_ptrs[t]);
                }
                if (tr.d_gpu_visible_ptr_table != nullptr) {
                    tr.d_gpu_visible_ptrs.swap(restored[g].next_vis_ptrs[t]);
                }
            }
            if (gr.disk_ring_ptr != nullptr) {
                std::fill(gr.disk_ring_owner.begin(), gr.disk_ring_owner.end(), -1);
                std::fill(gr.disk_ring_slot_gen.begin(), gr.disk_ring_slot_gen.end(), 0ull);
                gr.disk_ring_cursor = 0;
            }
            std::fill(gr.expert_ring_slot.begin(), gr.expert_ring_slot.end(), -1);
            std::fill(gr.expert_ring_gen.begin(), gr.expert_ring_gen.end(), 0ull);
        }
        if (gr.ram_slot_ptrs.size() > gr.init_ram_slots) {
            gr.ram_slot_ptrs.resize(gr.init_ram_slots);
            gr.ram_slot_dev_ptrs.resize(gr.init_ram_slots);
            gr.ram_slot_kind.resize(gr.init_ram_slots);
            gr.ram_slot_chunk.resize(gr.init_ram_slots);
        }
    }
    (void) reclaim_unused_ram_chunks_locked();
    (void) reclaim_unused_temp_ram_chunks_locked();
    (void) reclaim_unused_vram_chunks_locked();
    const uint64_t next_gen = std::max(policy_.residency_generation(), exposed_gen_before + 1u);
    residency_gen_.store(next_gen, std::memory_order_release);
    structural_residency_gen_.fetch_add(1u, std::memory_order_release);
    invalidate_access_cache_locked();
    {
        uint64_t live_chunk_vram = 0u;
        for (const auto &ch : chunks_) {
            if (ch.ptr != nullptr && ch.kind == q4_mem::device) {
                live_chunk_vram = add_sat(live_chunk_vram, ch.bytes);
            }
        }
        vram_budget_.expert_vram_allocated = live_chunk_vram;
    }
}

void ExpertPool::save_profile(const std::string &path) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    policy_.save_profile(path);
}

ExpertPoolStats ExpertPool::stats_snapshot() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    ExpertPoolStats st         = policy_.stats();
    const uint64_t ev          = extra_vram_hits_.load(std::memory_order_relaxed);
    const uint64_t er          = extra_ram_hits_.load(std::memory_order_relaxed);
    const uint64_t ed          = extra_disk_hits_.load(std::memory_order_relaxed);
    st.vram_hits              += ev;
    st.ram_hits               += er;
    st.disk_hits              += ed;
    st.lookups                += ev + er + ed;
    if (finalized_) {
        // Report actual live device weight chunk bytes so partial demotion never
        // misattributes still-resident VRAM chunks to scratch (P1-6).
        uint64_t live_chunk_vram = 0u;
        for (const auto &ch : chunks_) {
            if (ch.ptr != nullptr && ch.kind == q4_mem::device) {
                live_chunk_vram = add_sat(live_chunk_vram, ch.bytes);
            }
        }
        st.vram_bytes = live_chunk_vram;
    }
    st.swap_fences             = total_swap_fences_;
    st.residency_generation    = residency_gen_.load(std::memory_order_acquire);
    st.late_alloc_denials      = late_alloc_denials_;
    st.late_alloc_spills       = late_alloc_spills_;
    st.spill_bytes_reclaimed   = spill_bytes_reclaimed_;
    return st;
}

ExpertPoolStats ExpertPool::trunk_stats_snapshot(uint32_t n_trunk_layers) const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    ExpertPoolStats st{};
    const auto &all_st         = policy_.stats();
    const uint64_t ev          = extra_vram_hits_.load(std::memory_order_relaxed);
    const uint64_t er          = extra_ram_hits_.load(std::memory_order_relaxed);
    const uint64_t ed          = extra_disk_hits_.load(std::memory_order_relaxed);
    st.lookups                 = all_st.lookups + ev + er + ed;
    st.vram_hits               = all_st.vram_hits + ev;
    st.ram_hits                = all_st.ram_hits + er;
    st.disk_hits               = all_st.disk_hits + ed;
    st.promotions              = all_st.promotions;
    st.demotions               = all_st.demotions;
    st.swap_fences             = total_swap_fences_;
    st.residency_generation    = residency_gen_.load(std::memory_order_acquire);
    st.late_alloc_denials      = late_alloc_denials_;
    st.late_alloc_spills       = late_alloc_spills_;
    st.spill_bytes_reclaimed   = spill_bytes_reclaimed_;
    for (uint32_t g = 0; g < groups_.size(); ++g) {
        const auto &gr = groups_[g];
        const bool is_draft = (gr.layer_id >= n_trunk_layers);
        for (uint32_t e = 0; e < gr.n_expert; ++e) {
            const ExpertTier t = policy_.tier(g, e);
            if (t == ExpertTier::Unowned) {
                ++st.unowned_experts;
                continue;
            }
            if (is_draft) {
                if (t == ExpertTier::Vram) {
                    ++st.draft_vram_experts;
                    st.draft_vram_bytes += gr.expert_bytes;
                } else if (t == ExpertTier::Ram) {
                    ++st.draft_ram_experts;
                    st.draft_ram_bytes += gr.expert_bytes;
                } else {
                    ++st.draft_disk_experts;
                    st.draft_disk_bytes += gr.expert_bytes;
                }
                continue;
            }
            ++st.total_experts;
            if (t == ExpertTier::Vram) {
                ++st.vram_experts;
                st.vram_bytes += gr.expert_bytes;
            } else if (t == ExpertTier::Ram) {
                ++st.ram_experts;
                st.ram_bytes += gr.expert_bytes;
            } else {
                ++st.disk_experts;
                st.disk_bytes += gr.expert_bytes;
            }
        }
    }
    return st;
}

void ExpertPool::release() noexcept {
    // P0.4: Never self-deadlock if a buggy callback invokes release() re-entrantly on the lease-owning thread.
    // Publish quarantine via std::atomic so concurrent readers cannot race without pool_mtx_.
    if (is_dma_lease_held_by_this_thread(this)) {
        quarantine_all_locked();
        return;
    }
    std::lock_guard<std::mutex> dlk(dma_lease_mtx_);
    std::lock_guard<std::mutex> lk(pool_mtx_);
    release_locked();
}

void ExpertPool::release_locked() noexcept {
    invalidate_access_cache_locked();
    // P0.4 + F5.1.3: If the pool was quarantined or retains undrained/deferred allocations, prove BOTH
    // compute and copy queues drain cleanly before freeing pageable/undrained allocations! If drain still
    // fails, park pageable host vectors in an immortal store and defer ops_-owned allocations through
    // release_checked / adopt_deferred_release / retain_unadopted_release rather than risking UAF.
    bool drain_ok = true;
    const bool had_quarantine =
        is_quarantined_locked() || corrupted_.load(std::memory_order_acquire) ||
        !quarantined_allocs_.empty() || !deferred_allocs_.empty() ||
        !quarantined_host_bufs_.empty() || !quarantined_ptr_bufs_.empty();
    if (ops_ != nullptr && had_quarantine) {
        q4_launch l_comp{};
        l_comp.dev   = dev_;
        l_comp.queue = q4_queue_compute;
        q4_launch l_copy = l_comp;
        l_copy.queue     = q4_queue_copy;
        try { ops_->sync(l_comp); } catch (...) { drain_ok = false; }
        try { ops_->sync(l_copy); } catch (...) { drain_ok = false; }
    }

    if (drain_ok) {
        for (auto &qa : quarantined_allocs_) {
            if (qa.ptr != nullptr) {
                if (qa.pageable) {
                    ::operator delete(qa.ptr, std::align_val_t{kAlign});
                    qa.ptr = nullptr;
                } else if (ops_ != nullptr) {
                    free_tracked(qa.ptr, qa.kind);
                }
            }
        }
        quarantined_allocs_.clear();
        quarantined_host_bufs_.clear();
        quarantined_ptr_bufs_.clear();
    } else {
        struct ImmortalUndrainedStore {
            std::mutex                                mtx;
            std::vector<std::vector<uint8_t>>         host_bufs;
            std::vector<std::vector<const uint8_t *>> ptr_bufs;
        };
        static auto *immortal = new ImmortalUndrainedStore();
        try {
            std::lock_guard<std::mutex> ilk(immortal->mtx);
            for (auto &b : quarantined_host_bufs_) {
                if (!b.empty()) immortal->host_bufs.push_back(std::move(b));
            }
            for (auto &v : quarantined_ptr_bufs_) {
                if (!v.empty()) immortal->ptr_bufs.push_back(std::move(v));
            }
            if (!swap_tmp_.empty()) {
                immortal->host_bufs.push_back(std::move(swap_tmp_));
            }
        } catch (...) {
        }
        quarantined_allocs_.clear();
        quarantined_host_bufs_.clear();
        quarantined_ptr_bufs_.clear();
    }

    if (ops_ != nullptr && (!async_flights_.empty() || !async_tbl_ring_.empty())) {
        q4_launch l_comp{};
        l_comp.dev   = dev_;
        l_comp.queue = q4_queue_compute;
        q4_launch l_copy = l_comp;
        l_copy.queue     = q4_queue_copy;
        try { ops_->sync(l_comp); } catch (...) { drain_ok = false; }
        try { ops_->sync(l_copy); } catch (...) { drain_ok = false; }
        for (auto &fl : async_flights_) {
            if (fl.ev_done >= 0 && drain_ok) {
                try { ops_->event_free(fl.ev_done); } catch (...) {}
            }
            fl.ev_done = -1;
        }
        async_flights_.clear();
        for (auto &rs : async_tbl_ring_) {
            if (rs.ev_used >= 0 && drain_ok) {
                try { ops_->event_free(rs.ev_used); } catch (...) {}
            }
            rs.ev_used = -1;
            if (rs.h_ptr != nullptr) {
                free_tracked(rs.h_ptr, q4_mem::host_pinned);
                rs.h_ptr = nullptr;
            }
        }
        async_tbl_ring_.clear();
        async_tbl_slot_bytes_ = 0;
        async_tbl_cursor_     = 0;
    } else {
        async_flights_.clear();
        async_tbl_ring_.clear();
        async_tbl_slot_bytes_ = 0;
        async_tbl_cursor_     = 0;
    }
    async_spare_slots_.clear();
    async_spare_eb_ = 0;

    if (ops_ != nullptr) {
        for (auto &gr : groups_) {
            for (auto &tr : gr.tensors) {
                if (tr.d_ptr_table != nullptr) {
                    free_tracked(tr.d_ptr_table, q4_mem::device);
                    tr.d_ptr_table = nullptr;
                    tr.d_ptr_bytes = 0;
                }
                if (tr.d_vram_ptr_table != nullptr) {
                    free_tracked(tr.d_vram_ptr_table, q4_mem::device);
                    tr.d_vram_ptr_table = nullptr;
                }
                if (tr.d_gpu_visible_ptr_table != nullptr) {
                    free_tracked(tr.d_gpu_visible_ptr_table, q4_mem::device);
                    tr.d_gpu_visible_ptr_table = nullptr;
                }
                tr.h_ptrs.clear();
                tr.d_ptrs.clear();
                tr.d_vram_ptrs.clear();
                tr.d_gpu_visible_ptrs.clear();
                tr.wdesc             = q4_wdesc{};
                tr.wdesc_vram        = q4_wdesc{};
                tr.wdesc_gpu_visible = q4_wdesc{};
            }
            if (gr.disk_ring_leased) {
                gr.disk_ring_ptr = nullptr;
                if (gr.disk_ring_own_ptr != nullptr) {
                    free_tracked(gr.disk_ring_own_ptr, q4_mem::device);
                    gr.disk_ring_own_ptr = nullptr;
                }
                gr.disk_ring_own_bytes = 0;
                gr.disk_ring_own_slots = 0;
            } else if (gr.disk_ring_ptr != nullptr) {
                free_tracked(gr.disk_ring_ptr, q4_mem::device);
                gr.disk_ring_ptr   = nullptr;
                gr.disk_ring_bytes = 0;
            }
            gr.disk_ring_leased  = false;
            gr.disk_ring_slots   = 0;
            gr.disk_ring_missing = false;
            gr.disk_ring_owner.clear();
            gr.disk_ring_slot_gen.clear();
            gr.expert_ring_slot.clear();
            gr.expert_ring_gen.clear();
            gr.disk_ring_gen_seq = 0;
            gr.disk_ring_cursor  = 0;
            gr.vram_slot_ptrs.clear();
            gr.vram_slot_chunk.clear();
            gr.ram_slot_ptrs.clear();
            gr.ram_slot_dev_ptrs.clear();
            gr.ram_slot_kind.clear();
            gr.ram_slot_chunk.clear();
            gr.init_ram_slots = 0;
        }
        for (auto &ch : chunks_) {
            if (ch.ptr != nullptr) {
                if (ch.pageable) {
                    if (drain_ok) {
                        ::operator delete(ch.ptr, std::align_val_t{kAlign});
                    }
                    ch.ptr = nullptr;
                } else {
                    free_tracked(ch.ptr, ch.kind);
                }
                ch.bytes = 0;
            }
            if (ch.ram_reserved > 0u && shared_ram_budget_) {
                if (ch.ram_is_pageable_budget) {
                    shared_ram_budget_->release_pageable(ch.ram_reserved);
                } else {
                    shared_ram_budget_->release(ch.ram_reserved);
                }
                ch.ram_reserved           = 0;
                ch.ram_is_pageable_budget = false;
            }
        }
        chunks_.clear();
        pinned_ram_bytes_       = 0;
        pinned_ram_peak_bytes_  = 0;
        pageable_ram_bytes_     = 0;
        usable_ram_budget_bytes_ = 0;
        pin_budget_bytes_       = 0;
    } else {
        for (auto &ch : chunks_) {
            if (ch.ram_reserved > 0u && shared_ram_budget_) {
                if (ch.ram_is_pageable_budget) {
                    shared_ram_budget_->release_pageable(ch.ram_reserved);
                } else {
                    shared_ram_budget_->release(ch.ram_reserved);
                }
                ch.ram_reserved           = 0;
                ch.ram_is_pageable_budget = false;
            }
        }
        chunks_.clear();
        pinned_ram_bytes_       = 0;
        pinned_ram_peak_bytes_  = 0;
        pageable_ram_bytes_     = 0;
        usable_ram_budget_bytes_ = 0;
        pin_budget_bytes_       = 0;
    }
    if (ops_ != nullptr && stage_arena_ptr_ != nullptr) {
        free_tracked(stage_arena_ptr_, q4_mem::device);
    }
    stage_arena_ptr_           = nullptr;
    stage_arena_bytes_         = 0;
    stage_arena_planned_bytes_ = 0;
    stage_arena_holder_        = -1;
    if (pageable_ram_tier_counted_ != 0u) {
        g_pageable_ram_tier_bytes.fetch_sub(pageable_ram_tier_counted_, std::memory_order_acq_rel);
        pageable_ram_tier_counted_ = 0;
    }
    groups_.clear();
    policy_.clear();
    if (ops_ != nullptr) {
        for (uint32_t b = 0; b < kDmaBanks; ++b) {
            if (dma_comp_ev_[b] >= 0) {
                if (drain_ok) {
                    try { ops_->event_free(dma_comp_ev_[b]); } catch (...) {}
                }
                dma_comp_ev_[b] = -1;
            }
            if (dma_copy_ev_[b] >= 0) {
                if (drain_ok) {
                    try { ops_->event_free(dma_copy_ev_[b]); } catch (...) {}
                }
                dma_copy_ev_[b] = -1;
            }
            if (dma_stage_vram_[b] != nullptr) {
                free_tracked(dma_stage_vram_[b], q4_mem::device);
                dma_stage_vram_[b] = nullptr;
            }
            if (dma_host_stage_[b] != nullptr) {
                free_tracked(dma_host_stage_[b], q4_mem::host_pinned);
                dma_host_stage_[b] = nullptr;
            }
            if (dma_h_mask_sel_[b] != nullptr) {
                free_tracked(dma_h_mask_sel_[b], q4_mem::host_pinned);
                dma_h_mask_sel_[b] = nullptr;
            }
            if (dma_d_mask_sel_[b] != nullptr) {
                free_tracked(dma_d_mask_sel_[b], q4_mem::device);
                dma_d_mask_sel_[b] = nullptr;
            }
            if (dma_h_ptrs_[b] != nullptr) {
                free_tracked(dma_h_ptrs_[b], q4_mem::host_pinned);
                dma_h_ptrs_[b] = nullptr;
            }
            if (dma_d_ptrs_[b] != nullptr) {
                free_tracked(dma_d_ptrs_[b], q4_mem::device);
                dma_d_ptrs_[b] = nullptr;
            }
        }
        if (dma_h_sel_ != nullptr) {
            free_tracked(dma_h_sel_, q4_mem::host_pinned);
            dma_h_sel_ = nullptr;
        }
        if (dma_h_vram_sel_ != nullptr) {
            free_tracked(dma_h_vram_sel_, q4_mem::host_pinned);
            dma_h_vram_sel_ = nullptr;
        }
        if (dma_d_vram_sel_ != nullptr) {
            free_tracked(dma_d_vram_sel_, q4_mem::device);
            dma_d_vram_sel_ = nullptr;
        }
        if (dma_stage_copy_ev_ >= 0) {
            if (drain_ok) {
                try { ops_->event_free(dma_stage_copy_ev_); } catch (...) {}
            }
            dma_stage_copy_ev_ = -1;
        }
    }
    // F0.3: Clear decode cache, cached expert size, LRU clock, growth flag, and bump monotonic bank gen!
    invalidate_dma_stage_cache_locked();
    ++dma_stage_bank_gen_;
    dma_stage_bank_bytes_      = 0;
    dma_host_stage_bytes_      = 0;
    dma_stage_cur_             = 0;
    dma_stage_disabled_.store(false, std::memory_order_release);
    dma_stage_grown_           = false;
    dma_stage_quarantined_.store(false, std::memory_order_release);
    pool_quarantined_.store(false, std::memory_order_release);
    needs_cold_restore_        = false;
    vram_budget_override_used_ = false;
    allow_pageable_ram_        = false;
    dma_lru_calls_             = 0;
    dma_stage_hits_            = 0;
    dma_stage_misses_          = 0;
    dma_h_sel_bytes_           = 0;
    dma_vram_sel_bytes_        = 0;
    dma_mask_sel_bytes_        = 0;
    dma_ptrs_bytes_            = 0;
    ram_pin_cap_               = UINT64_MAX;
    ram_pin_exhausted_         = false;
    if (swap_tmp_pinned_ != nullptr && ops_ != nullptr) {
        free_tracked(swap_tmp_pinned_, q4_mem::host_pinned);
    }
    swap_tmp_pinned_       = nullptr;
    swap_tmp_pinned_bytes_ = 0;
    swap_tmp_.clear();
    if (ops_ != nullptr && !deferred_allocs_.empty()) {
        size_t keep_n = 0u;
        for (size_t i = 0; i < deferred_allocs_.size(); ++i) {
            const DeferredAlloc da = deferred_allocs_[i];
            if (da.ptr == nullptr) continue;
            bool freed = false;
            if (drain_ok) {
                const q4_release_outcome r = ops_->release_checked(dev_, da.ptr, da.kind, nullptr);
                freed = r.freed;
            }
            if (freed) {
                ops_->release_retained_release_slots(1u);
                if (on_free_) on_free_(da.kind);
                continue;
            }
            const bool adopted = ops_->adopt_deferred_release(
                dev_, da.ptr, da.kind, deferred_reclaim_cb_, deferred_reclaim_user_);
            if (adopted) {
                ops_->release_retained_release_slots(1u);
                if (on_deferred_adopted_) on_deferred_adopted_(da.kind);
                continue;
            }
            // F5.1.3: Adoption returned false -- keep da intact in deferred_allocs_ (never clear pointer/list)
            // so a subsequent release() or ~ExpertPool() transfer to ops_ can still retire it!
            if (keep_n != i) {
                deferred_allocs_[keep_n] = da;
            }
            ++keep_n;
        }
        deferred_allocs_.resize(keep_n);
    }
    per_device_fences_.clear();
    residency_gen_.store(0, std::memory_order_release);
    structural_residency_gen_.fetch_add(1u, std::memory_order_release);
    extra_vram_hits_.store(0u, std::memory_order_relaxed);
    extra_ram_hits_.store(0u, std::memory_order_relaxed);
    extra_disk_hits_.store(0u, std::memory_order_relaxed);
    corrupted_.store(false, std::memory_order_release);
    total_swap_fences_     = 0;
    late_alloc_denials_    = 0;
    late_alloc_spills_     = 0;
    spill_bytes_reclaimed_ = 0;
    if (!aux_pinned_reserved_.empty()) {
        if (shared_ram_budget_) {
            for (const auto &kv : aux_pinned_reserved_) {
                shared_ram_budget_->release_aux_pinned(kv.second);
            }
        }
        aux_pinned_reserved_.clear();
    }
    device_alloc_sizes_.clear();
    live_device_bytes_.store(0, std::memory_order_release);
    peak_device_bytes_.store(0, std::memory_order_release);
    vram_budget_           = VramBudgetBreakdown{};
    if (deferred_allocs_.empty()) {
        ops_ = nullptr;
    }
    source_file_           = nullptr;
    finalized_             = false;
    test_mutation_fault_   = MutationFaultPoint::None;
    persistent_mmap_lease_.reset();
    quarantine_reason_.clear();
    vision_borrow_active_.store(false, std::memory_order_release);
    poisoned_.store(false, std::memory_order_release);
    pcie_split_costs_ = maya::policy::CpuVsPcieSplitCosts{};
}

}  // namespace maya::exec
