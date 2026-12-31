// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "include/maya/multi_gpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#endif

namespace maya::multigpu {

std::string tp_plan::check() const {
    if (devices == 0) return "no devices";
    if (shards.size() != devices) return "shard count differs from devices";
    uint64_t next = 0;
    for (uint32_t i = 0; i < devices; ++i) {
        const auto &s = shards[i];
        if (s.device != i) return "shard device order is not contiguous";
        if (s.begin != next || s.end < s.begin || s.end > total) return "shard range disagrees with previous";
        next = s.end;
    }
    if (next != total) return "shards do not cover the total";
    return {};
}

tp_plan plan_uneven_tp(uint32_t devices, uint64_t units) {
    if (devices == 0) throw std::invalid_argument("multi-gpu: devices must be positive");
    tp_plan plan{};
    plan.devices = devices;
    plan.total = units;
    plan.shards.resize(devices);
    const uint64_t base = units / devices;
    const uint64_t extra = units % devices;
    uint64_t cursor = 0;
    for (uint32_t d = 0; d < devices; ++d) {
        const uint64_t count = base + (d < extra ? 1 : 0);
        plan.shards[d] = tp_shard{d, cursor, cursor + count};
        cursor += count;
    }
    return plan;
}

tp_plan plan_weighted_layer_split(const std::vector<device_profile> &profiles, uint64_t total_layers,
                                  uint64_t bytes_per_layer) {
    if (profiles.empty()) throw std::invalid_argument("multi-gpu: weighted layer split requires >= 1 device");
    const uint32_t n = static_cast<uint32_t>(profiles.size());
    std::vector<uint64_t> cap_layers(n, total_layers);
    double weight_sum = 0.0;
    std::vector<double> weights(n, 0.0);
    uint64_t total_cap = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (profiles[i].free_vram == 0)
            throw std::invalid_argument("multi-gpu: device " + std::to_string(i) + " has zero free VRAM");
        if (!std::isfinite(profiles[i].relative_speed) || profiles[i].relative_speed <= 0.0)
            throw std::invalid_argument("multi-gpu: device " + std::to_string(i) + " has invalid speed weight");
        if (bytes_per_layer > 0) {
            cap_layers[i] = profiles[i].free_vram / bytes_per_layer;
        }
        total_cap += std::min(cap_layers[i], total_layers);
        // Combine VRAM capacity and relative speed smoothly (geometric mean keeps a fast tiny card
        // from being over-assigned beyond VRAM while giving faster roomy cards proportionally more layers).
        weights[i] = std::sqrt(static_cast<double>(profiles[i].free_vram)) * profiles[i].relative_speed;
        weight_sum += weights[i];
    }
    if (bytes_per_layer > 0 && total_cap < total_layers) {
        throw std::invalid_argument("multi-gpu: aggregate free VRAM cannot hold requested layers");
    }
    if (!(weight_sum > 0.0)) throw std::invalid_argument("multi-gpu: zero aggregate split weight");

    std::vector<uint64_t> counts(n, 0);
    std::vector<double> rem(n, 0.0);
    uint64_t assigned = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const double exact = static_cast<double>(total_layers) * (weights[i] / weight_sum);
        uint64_t c = static_cast<uint64_t>(std::floor(exact));
        if (c > cap_layers[i]) c = cap_layers[i];
        counts[i] = c;
        rem[i] = exact - static_cast<double>(c);
        assigned += c;
    }
    // Distribute remaining layers by largest fractional remainder (ties -> lower device index) within cap.
    while (assigned < total_layers) {
        uint32_t best = std::numeric_limits<uint32_t>::max();
        double best_r = -std::numeric_limits<double>::infinity();
        for (uint32_t i = 0; i < n; ++i) {
            if (counts[i] >= cap_layers[i]) continue;
            if (rem[i] > best_r) {
                best_r = rem[i];
                best = i;
            }
        }
        if (best == std::numeric_limits<uint32_t>::max()) {
            throw std::invalid_argument("multi-gpu: unable to fit remaining layers within VRAM caps");
        }
        ++counts[best];
        rem[best] -= 1.0;
        ++assigned;
    }

    tp_plan plan{};
    plan.devices = n;
    plan.total = total_layers;
    plan.shards.resize(n);
    uint64_t cursor = 0;
    for (uint32_t i = 0; i < n; ++i) {
        plan.shards[i] = tp_shard{i, cursor, cursor + counts[i]};
        cursor += counts[i];
    }
    return plan;
}

tp_plan plan_lead_helper_layer_split(const std::vector<device_profile> &profiles, uint64_t total_layers,
                                     uint64_t bytes_per_layer, uint64_t lead_extra_bytes) {
    if (profiles.empty()) throw std::invalid_argument("multi-gpu: lead-helper split requires >= 1 device");
    std::vector<device_profile> adjusted = profiles;
    if (lead_extra_bytes > 0) {
        if (adjusted[0].free_vram <= lead_extra_bytes) {
            throw std::invalid_argument("multi-gpu: Lead GPU lacks VRAM headroom for embed+head");
        }
        adjusted[0].free_vram -= lead_extra_bytes;
    }
    return plan_weighted_layer_split(adjusted, total_layers, bytes_per_layer);
}

half_chunk_split plan_half_chunk_split(uint32_t total_tokens, uint32_t stages, uint32_t min_split_tokens) {
    half_chunk_split out{};
    out.total = total_tokens;
    const uint32_t eff_min = std::max<uint32_t>(2u, min_split_tokens);
    if (stages >= 2u && total_tokens >= eff_min) {
        out.first      = total_tokens / 2u;
        out.second     = total_tokens - out.first;
        out.overlapped = true;
    } else {
        out.first      = total_tokens;
        out.second     = 0u;
        out.overlapped = false;
    }
    return out;
}

int host_all_reduce(const tp_plan &plan, const float *const *partials, uint64_t elements, float *out) {
    if (!plan.check().empty() || !partials || !out) return -1;
    for (uint32_t d = 0; d < plan.devices; ++d) {
        if (!partials[d]) return -1;
    }
    for (uint64_t i = 0; i < elements; ++i) {
        double acc = 0.0;
        for (uint32_t d = 0; d < plan.devices; ++d) acc += static_cast<double>(partials[d][i]);
        out[i] = static_cast<float>(acc);
    }
    return 0;
}

std::string ep_plan::check() const {
    if (devices == 0) return "no devices";
    if (owner.size() != experts) return "owner count differs from experts";
    if (load.size() != devices) return "load count differs from devices";
    std::vector<uint64_t> counted(devices, 0);
    for (uint32_t e = 0; e < experts; ++e) {
        if (owner[e] >= devices) return "expert owner out of range";
        ++counted[owner[e]];
    }
    if (counted.size() != load.size()) return "internal load size";
    return {};
}

bool ep_plan::within_capacity(const uint64_t *capacities) const {
    if (!capacities) return false;
    for (uint32_t d = 0; d < devices; ++d) {
        if (load[d] > capacities[d]) return false;
    }
    return true;
}

ep_plan plan_expert_parallel(uint32_t devices, const uint64_t *expert_bytes, uint32_t experts,
                             const uint64_t *capacities) {
    if (devices == 0) throw std::invalid_argument("multi-gpu: expert parallel needs a device");
    if (experts > 0 && !expert_bytes) throw std::invalid_argument("multi-gpu: missing expert sizes");
    ep_plan plan{};
    plan.devices = devices;
    plan.experts = experts;
    plan.owner.assign(experts, 0);
    plan.load.assign(devices, 0);
    for (uint32_t e = 0; e < experts; ++e) {
        const uint64_t size = expert_bytes[e];
        uint32_t best = std::numeric_limits<uint32_t>::max();
        uint64_t best_load = std::numeric_limits<uint64_t>::max();
        for (uint32_t d = 0; d < devices; ++d) {
            if (capacities && plan.load[d] + size > capacities[d]) continue;
            if (plan.load[d] < best_load) {
                best_load = plan.load[d];
                best = d;
            }
        }
        if (best == std::numeric_limits<uint32_t>::max()) {
            // No device has room: place on the least-loaded one and let the
            // capacity check report the overflow.
            for (uint32_t d = 0; d < devices; ++d) {
                if (plan.load[d] < best_load) {
                    best_load = plan.load[d];
                    best = d;
                }
            }
        }
        plan.owner[e] = best;
        plan.load[best] += size;
    }
    return plan;
}

std::string pipeline_plan::check() const {
    if (stages == 0) return "no stages";
    if (microbatches == 0) return "no microbatches";
    if (stage_latency_ns.size() != stages) return "latency count differs from stages";
    if (steps.size() != static_cast<size_t>(stages) * microbatches) return "step count mismatch";
    if (!layer_plan.check().empty() && layer_plan.total != 0) return "layer plan invalid";
    for (uint64_t lat : stage_latency_ns) {
        if (lat > slot_ns) return "stage latency exceeds the slot";
    }
    uint64_t expect_makespan = 0;
    for (const auto &s : steps) {
        if (s.stage >= stages || s.microbatch >= microbatches) return "step out of range";
        if (s.end_ns < s.start_ns || s.end_ns - s.start_ns != stage_latency_ns[s.stage]) return "step latency mismatch";
        const uint64_t expect_start = (static_cast<uint64_t>(s.microbatch) + s.stage) * slot_ns;
        if (s.start_ns != expect_start) return "step start disagrees with the pipeline slot";
        expect_makespan = std::max(expect_makespan, s.end_ns);
    }
    if (expect_makespan != makespan_ns) return "makespan mismatch";
    return {};
}

pipeline_plan plan_token_pipeline(uint32_t stages, const uint64_t *stage_latency_ns, uint32_t microbatches,
                                  uint64_t hop_ns, uint32_t layers) {
    if (stages == 0 || microbatches == 0 || !stage_latency_ns)
        throw std::invalid_argument("multi-gpu: invalid pipeline shape");
    pipeline_plan plan{};
    plan.stages = stages;
    plan.microbatches = microbatches;
    plan.stage_latency_ns.assign(stage_latency_ns, stage_latency_ns + stages);
    uint64_t max_latency = 0;
    for (uint64_t lat : plan.stage_latency_ns) max_latency = std::max(max_latency, lat);
    if (max_latency > std::numeric_limits<uint64_t>::max() - hop_ns)
        throw std::invalid_argument("multi-gpu: latency overflow");
    plan.slot_ns = max_latency + hop_ns;
    plan.steps.resize(static_cast<size_t>(stages) * microbatches);
    for (uint32_t m = 0; m < microbatches; ++m) {
        for (uint32_t s = 0; s < stages; ++s) {
            const uint64_t start = (static_cast<uint64_t>(m) + s) * plan.slot_ns;
            const uint64_t end = start + plan.stage_latency_ns[s];
            plan.steps[static_cast<size_t>(m) * stages + s] = pipeline_step{m, s, start, end};
            plan.makespan_ns = std::max(plan.makespan_ns, end);
        }
    }
    if (layers > 0) plan.layer_plan = plan_uneven_tp(stages, layers);
    return plan;
}

struct HelperDevice::impl {
    helper_config cfg{};
    uint32_t next_id = 1;
    struct Pending {
        helper_request req{};
        uint64_t submitted_ns = 0;
    };
    std::map<uint32_t, Pending> queue;
    uint64_t completed = 0;
    uint64_t timed_out = 0;
    uint64_t failed = 0;
    uint64_t busy = 0;
    uint64_t missing = 0;
};

HelperDevice::HelperDevice(helper_config cfg) : p_(new impl) {
    if (cfg.max_inflight == 0) throw std::invalid_argument("helper device: max_inflight must be positive");
    p_->cfg = cfg;
}

HelperDevice::~HelperDevice() = default;

uint32_t HelperDevice::device() const { return p_->cfg.device_index; }
uint32_t HelperDevice::inflight() const { return static_cast<uint32_t>(p_->queue.size()); }
uint64_t HelperDevice::completed() const { return p_->completed; }
uint64_t HelperDevice::timed_out() const { return p_->timed_out; }
uint64_t HelperDevice::failed() const { return p_->failed; }
uint64_t HelperDevice::busy_rejects() const { return p_->busy; }
uint64_t HelperDevice::missing_rejects() const { return p_->missing; }

uint32_t HelperDevice::submit(const helper_request &request, uint64_t now_ns) {
    if (!p_->cfg.handler) {
        ++p_->missing;
        return 0;
    }
    if (p_->queue.size() >= p_->cfg.max_inflight) {
        ++p_->busy;
        return 0;
    }
    const uint32_t id = p_->next_id++;
    p_->queue.emplace(id, impl::Pending{request, now_ns});
    return id;
}

helper_status HelperDevice::poll(uint32_t task_id, uint32_t *result_code, bool *fallback) {
    if (fallback) *fallback = false;
    if (result_code) *result_code = 0;
    const auto it = p_->queue.find(task_id);
    if (it == p_->queue.end()) {
        ++p_->missing;
        if (fallback) *fallback = true;
        return helper_status::missing;
    }
    const helper_request req = it->second.req;
    uint64_t elapsed = 0;
    uint32_t code = 0;
    const int rc = p_->cfg.handler(p_->cfg.context, req, &elapsed, &code);
    p_->queue.erase(it);
    if (result_code) *result_code = code;
    if (rc != 0) {
        ++p_->failed;
        if (fallback) *fallback = true;
        return helper_status::failed;
    }
    if (elapsed > p_->cfg.timeout_ns) {
        ++p_->timed_out;
        if (fallback) *fallback = true;
        return helper_status::timeout;
    }
    ++p_->completed;
    return helper_status::ok;
}

helper_status HelperDevice::run(const helper_request &request, uint64_t now_ns, uint32_t *result_code,
                                bool *fallback) {
    if (!p_->cfg.handler) {
        ++p_->missing;
        if (fallback) *fallback = true;
        if (result_code) *result_code = 0;
        return helper_status::missing;
    }
    const uint32_t id = submit(request, now_ns);
    if (id == 0) {
        if (fallback) *fallback = true;
        if (result_code) *result_code = 0;
        return helper_status::busy;
    }
    return poll(id, result_code, fallback);
}

std::string HelperDevice::check() const {
    if (p_->cfg.max_inflight == 0) return "zero max_inflight";
    if (p_->queue.size() > p_->cfg.max_inflight) return "queue exceeds max_inflight";
    for (const auto &[id, pending] : p_->queue) {
        if (id == 0) return "zero task id";
        (void) pending;
    }
    return {};
}

// -----------------------------------------------------------------------------
// ChunkSignalSync (#1948, #2105)
// -----------------------------------------------------------------------------

namespace {

inline uint32_t load_flag_acquire(const uint32_t *p) {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(*reinterpret_cast<const volatile long *>(p));
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

inline void store_flag_release(uint32_t *p, uint32_t v) {
#if defined(_MSC_VER)
    *reinterpret_cast<volatile long *>(p) = static_cast<long>(v);
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

inline void cpu_relax() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

}  // namespace

struct ChunkSignalSync::impl {
    struct Entry {
        uint32_t *flags = nullptr;
        int32_t n = 0;
        int32_t stride = 0;
        uint32_t seq = 0;
    };

    std::atomic<bool> aborted{false};
    std::atomic<bool> timed_out{false};
    uint64_t host_timeout_ms = 0;
    mutable std::mutex mu;
    std::vector<Entry> entries;

    void wake_locked() const {
        for (const Entry &e : entries) {
            if (!e.flags || e.n <= 0) continue;
            for (int32_t i = 0; i < e.n; ++i) {
                uint32_t *p = e.flags + static_cast<size_t>(i) * static_cast<size_t>(e.stride);
                if (static_cast<int32_t>(load_flag_acquire(p) - e.seq) < 0) {
                    store_flag_release(p, e.seq);
                }
            }
        }
    }
};

ChunkSignalSync::ChunkSignalSync() : p_(new impl) {}
ChunkSignalSync::~ChunkSignalSync() = default;

uint64_t ChunkSignalSync::default_timeout_ms() {
    const char *raw = std::getenv("MAYA_CHUNK_SYNC_TIMEOUT_MS");
    if (raw && *raw) {
        char *end = nullptr;
        const long long v = std::strtoll(raw, &end, 10);
        if (end && end != raw && v > 0) {
            return static_cast<uint64_t>(v);
        }
    }
    return 30000ull;
}

void ChunkSignalSync::reset_run(uint64_t host_timeout_ms) {
    std::lock_guard<std::mutex> lk(p_->mu);
    p_->host_timeout_ms = host_timeout_ms;
    p_->aborted.store(false, std::memory_order_release);
    p_->timed_out.store(false, std::memory_order_release);
    p_->entries.clear();
}

void ChunkSignalSync::reset_run_bounded(uint64_t timeout_ms) {
    reset_run(timeout_ms > 0 ? timeout_ms : default_timeout_ms());
}

bool ChunkSignalSync::register_wait_deadline(uint32_t *flags, int32_t n, int32_t stride, uint32_t seq,
                                             uint64_t timeout_ms) {
    const uint64_t effective_ms = timeout_ms > 0 ? timeout_ms : default_timeout_ms();
    if (flags == nullptr || n <= 0) return !is_aborted();
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        if (p_->aborted.load(std::memory_order_acquire)) return false;
        p_->entries.push_back(impl::Entry{flags, n, stride, seq});
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(effective_ms);
    for (int32_t i = 0; i < n; ++i) {
        const uint32_t *p = flags + static_cast<size_t>(i) * static_cast<size_t>(stride);
        int spins = 0;
        while (static_cast<int32_t>(load_flag_acquire(p) - seq) < 0) {
            if (is_aborted()) return false;
            if (++spins > 200) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    const uint32_t cur = load_flag_acquire(p);
                    if (static_cast<int32_t>(cur - seq) >= 0) break;
                    p_->timed_out.store(true, std::memory_order_release);
                    std::fprintf(stderr,
                                 "maya-core: chunk hand-off timed out after %llu ms at %u waiting for %u\n",
                                 static_cast<unsigned long long>(effective_ms), cur, seq);
                    abort_and_wake();
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            } else {
                cpu_relax();
            }
        }
    }
    return !is_aborted();
}

bool ChunkSignalSync::register_wait(uint32_t *flags, int32_t n, int32_t stride, uint32_t seq) {
    if (p_->host_timeout_ms > 0 && flags != nullptr && n > 0) {
        return register_wait_deadline(flags, n, stride, seq, p_->host_timeout_ms);
    }

    std::lock_guard<std::mutex> lk(p_->mu);
    if (p_->aborted.load(std::memory_order_acquire)) return false;
    if (flags == nullptr || n <= 0) return true;
    p_->entries.push_back(impl::Entry{flags, n, stride, seq});
    return true;
}

void ChunkSignalSync::abort_and_wake() {
    std::lock_guard<std::mutex> lk(p_->mu);
    p_->aborted.store(true, std::memory_order_release);
    p_->wake_locked();
}

bool ChunkSignalSync::is_aborted() const { return p_->aborted.load(std::memory_order_acquire); }
bool ChunkSignalSync::is_timed_out() const { return p_->timed_out.load(std::memory_order_acquire); }
const char *ChunkSignalSync::abort_reason() const {
    return is_timed_out() ? "chunk hand-off timed out" : "chunk run aborted";
}

}  // namespace maya::multigpu
