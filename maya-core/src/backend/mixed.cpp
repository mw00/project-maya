// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/packs.md
#include "mixed.h"
#include <algorithm>
#include <array>
#include <limits>
#include <map>

namespace q4 {
namespace {
// The prototype has two layer intervals. Each context contains just one
// device (local slot zero). Only host memory travels between runtimes.
class Split final : public q4_dev_ops {
    std::array<std::unique_ptr<q4_dev_ops>, 2> devices;
    std::vector<unsigned char> staging;

    struct Event { int device, local; };
    std::map<int, Event> events;
    int next = 1;

    q4_dev_ops &at(int d) const { return *devices.at(static_cast<size_t>(d)); }
    static q4_launch local(q4_launch l) {
        l.dev = 0;
        return l;
    }

public:
    Split(const maya_backend_ops_v1 *cuda, const maya_backend_ops_v1 *sycl, const gpu_backend_options &options) {
        if (!options.devices.empty() && options.devices.size() != 2)
            throw error("select one device from each pack");
        for (int d = 0; d < 2; ++d) {
            gpu_backend_options opt;
            opt.devices = {options.devices.empty() ? 0 : options.devices[d]};
            opt.repeatable = true;
            devices[d] = open_backend(d == 0 ? cuda : sycl, opt);
            if (at(d).n_devices() != 1) throw error("expected one device from each pack");
        }
    }
    ~Split() override {
        (void) retry_retained_releases();
        // P1.9: Forward any still-unresolved retained records onto the owning child device backend
        // (whose slots were pre-reserved during alloc / reserve_retained_release_slots) before children destroy.
        forward_retained_releases([this](int d, void *p, q4_mem kind,
                                         maya_reclaim_cb_v1 cb, void *user) noexcept -> bool {
            if (d < 0 || d >= 2 || !devices[static_cast<size_t>(d)]) return false;
            return devices[static_cast<size_t>(d)]->retain_unadopted_release(0, p, kind, cb, user);
        });
    }
    void reserve_retained_release_slots(size_t extra_slots) override {
        q4_dev_ops::reserve_retained_release_slots(extra_slots);
        try {
            if (devices[0]) devices[0]->reserve_retained_release_slots(extra_slots);
            try {
                if (devices[1]) devices[1]->reserve_retained_release_slots(extra_slots);
            } catch (...) {
                if (devices[0]) devices[0]->release_retained_release_slots(extra_slots);
                throw;
            }
        } catch (...) {
            q4_dev_ops::release_retained_release_slots(extra_slots);
            throw;
        }
    }
    void release_retained_release_slots(size_t count = 1u) noexcept override {
        q4_dev_ops::release_retained_release_slots(count);
        if (devices[0]) devices[0]->release_retained_release_slots(count);
        if (devices[1]) devices[1]->release_retained_release_slots(count);
    }
    int n_devices() const override { return 2; }
    std::string fast_entries(int d) const override { return at(d).fast_entries(0); }
    q4_dev_info info(int d) const override {
        auto result = at(d).info(0);
        result.graphs = false;
        return result;
    }
    void *alloc(int d, size_t n, q4_mem kind) override {
        // The current mapped tier shares a single allocation across layers.
        // A mapping made by one vendor is not visible to the other device.
        if (kind == q4_mem::host_mapped)
            throw error("mixed layer split requires device-resident experts and cache");
        q4_dev_ops &child = at(d);
        child.reserve_retained_release_slots(1u);
        try {
            return child.alloc(0, n, kind);
        } catch (...) {
            child.release_retained_release_slots(1u);
            throw;
        }
    }
    void release(int d, void *p, q4_mem kind) override {
        at(d).release(0, p, kind);
        if (p != nullptr) at(d).release_retained_release_slots(1u);
    }
    q4_release_outcome release_checked(int d, void *p, q4_mem kind,
                                       std::string *err_out = nullptr) noexcept override {
        if (err_out != nullptr) err_out->clear();
        if (p == nullptr) return {true, false, false};
        if (d < 0 || d >= 2 || !devices[static_cast<size_t>(d)]) return {false, true, false};
        const q4_release_outcome r = devices[static_cast<size_t>(d)]->release_checked(0, p, kind, err_out);
        if (r.freed) {
            devices[static_cast<size_t>(d)]->release_retained_release_slots(1u);
        }
        return r;
    }
    bool adopt_deferred_release(int d, void *p, q4_mem kind,
                                maya_reclaim_cb_v1 on_reclaimed, void *user) noexcept override {
        if (d < 0 || d >= 2 || !devices[static_cast<size_t>(d)]) return false;
        const bool ok = devices[static_cast<size_t>(d)]->adopt_deferred_release(0, p, kind, on_reclaimed, user);
        if (ok) {
            devices[static_cast<size_t>(d)]->release_retained_release_slots(1u);
        }
        return ok;
    }
    void reserve_fast(int d, uint64_t bytes) override { at(d).reserve_fast(0, bytes); }
    void reserve_fitq(int d, uint64_t bytes) override { at(d).reserve_fitq(0, bytes); }
    uint64_t fitq_scratch_generation(int d) const override { return at(d).fitq_scratch_generation(0); }
    uint64_t graph_scratch_generation(int d) const override { return at(d).graph_scratch_generation(0); }
    void reserve_tc(int d, const q4_tc_budget &budget) override { at(d).reserve_tc(0, budget); }
    void copy(const q4_launch &l, void *dst, const void *src, size_t n) override {
        at(l.dev).copy(local(l), dst, src, n);
    }
    void copy_peer(int d, void *dst, int s, const void *src, size_t n) override {
        const q4_launch compute{};
        if (s == d) return at(s).copy(compute, dst, src, n);
        // Pageable copies are synchronous by contract. Bound temporary RAM
        // independently of the model size, even for a large weight transfer.
        const size_t chunk = std::min<size_t>(n, 8u << 20);
        staging.resize(chunk);
        for (size_t i = 0; i < n;) {
            const size_t bytes = std::min(chunk, n - i);
            at(s).copy(compute, staging.data(), static_cast<const unsigned char *>(src) + i, bytes);
            at(d).copy(compute, static_cast<unsigned char *>(dst) + i, staging.data(), bytes);
            i += bytes;
        }
    }
    void fill(const q4_launch &l, void *dst, int b, size_t n) override { at(l.dev).fill(local(l), dst, b, n); }
    int event_record(const q4_launch &l) override {
        while (events.count(next)) next = next == std::numeric_limits<int>::max() ? 1 : next + 1;
        const auto id = next;
        events.emplace(id, Event{l.dev, at(l.dev).event_record(local(l))});
        next = next == std::numeric_limits<int>::max() ? 1 : next + 1;
        return id;
    }
    void event_wait(const q4_launch &l, int id) override {
        const auto &e = events.at(id);
        if (l.dev == e.device) at(e.device).event_wait(local(l), e.local);
        else q4_dev_wait(at(e.device), e.local);
    }
    bool event_done(int id) override {
        const auto &e = events.at(id);
        return at(e.device).event_done(e.local);
    }
    void event_free(int id) override {
        const auto it = events.find(id);
        if (it == events.end()) return;
        at(it->second.device).event_free(it->second.local);
        events.erase(it);
    }
    void sync(const q4_launch &l) override { at(l.dev).sync(local(l)); }
    void graph_begin(const q4_launch &) override { throw error("mixed capture unavailable"); }
    int graph_end(const q4_launch &) override { throw error("mixed capture unavailable"); }
    void graph_launch(const q4_launch &, int) override { throw error("mixed capture unavailable"); }
    void graph_free(int) override {}

#define MAYA_ROUTE(name, type) \
    void name(const q4_launch &l, const type &a) override { at(l.dev).name(local(l), a); }
    Q4_DEV_FAMILIES(MAYA_ROUTE)
    MAYA_ROUTE(fb, q4a_fb)
#undef MAYA_ROUTE
};
} // namespace

std::unique_ptr<q4_dev_ops> open_mixed(const maya_backend_ops_v1 *cuda, const maya_backend_ops_v1 *sycl,
                                       const gpu_backend_options &options) {
    return std::make_unique<Split>(cuda, sycl, options);
}
} // namespace q4
