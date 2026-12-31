// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "include/maya/multi_gpu.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace maya::multigpu;

void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(std::string("multi-gpu test failed: ") + what);
}

template<class F>
void refuses(F action) {
    try {
        action();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("expected multi-gpu refusal");
}

void tp_checks() {
    tp_plan p = plan_uneven_tp(3, 10);
    require(p.check().empty(), "tp plan check");
    require(p.shards.size() == 3 && p.shards[0].begin == 0 && p.shards[0].end == 4 &&
                p.shards[1].begin == 4 && p.shards[1].end == 7 && p.shards[2].begin == 7 && p.shards[2].end == 10,
            "uneven split 4,3,3");
    require(p.shards[0].device == 0 && p.shards[2].device == 2, "device order");
    tp_plan q = plan_uneven_tp(4, 2);
    require(q.shards[0].count() == 1 && q.shards[1].count() == 1 && q.shards[2].count() == 0 &&
                q.shards[3].count() == 0 && q.check().empty(),
            "two units over four devices");
    tp_plan one = plan_uneven_tp(1, 7);
    require(one.shards.size() == 1 && one.shards[0].count() == 7, "single device");
    refuses([] { plan_uneven_tp(0, 5); });
    tp_plan bad = p;
    bad.shards[1].begin = 3;
    require(!bad.check().empty(), "tampered plan caught");

    const uint64_t n = 6;
    std::vector<std::vector<float>> parts(3, std::vector<float>(n));
    for (uint32_t d = 0; d < 3; ++d) {
        for (uint64_t i = 0; i < n; ++i) {
            parts[d][i] = static_cast<float>(static_cast<int>((d + 1) * (i + 2)) % 7 - 3) * 0.1f;
        }
    }
    const float *ptrs[3] = {parts[0].data(), parts[1].data(), parts[2].data()};
    std::vector<float> out(n), out2(n);
    require(host_all_reduce(p, ptrs, n, out.data()) == 0, "host all reduce");
    require(host_all_reduce(p, ptrs, n, out2.data()) == 0, "host all reduce repeat");
    require(std::memcmp(out.data(), out2.data(), n * sizeof(float)) == 0, "reduce deterministic bits");
    for (uint64_t i = 0; i < n; ++i) {
        const double want = static_cast<double>(parts[0][i]) + parts[1][i] + parts[2][i];
        require(static_cast<double>(out[i]) == static_cast<float>(want), "reduce exactness");
    }
    const float *missing[3] = {parts[0].data(), nullptr, parts[2].data()};
    require(host_all_reduce(p, missing, n, out.data()) == -1, "null partial refused");
    require(host_all_reduce(p, nullptr, n, out.data()) == -1, "null partial list refused");
    require(host_all_reduce(p, ptrs, n, nullptr) == -1, "null output refused");
}

void expert_checks() {
    const uint64_t sizes[8] = {7, 4, 9, 2, 5, 8, 1, 6};
    ep_plan p = plan_expert_parallel(3, sizes, 8);
    require(p.check().empty(), "expert plan check");
    require(p.owner.size() == 8 && p.load.size() == 3, "expert plan sizes");
    uint64_t total = 0, load_sum = 0;
    for (uint32_t e = 0; e < 8; ++e) {
        require(p.owner[e] < 3, "owner in range");
        total += sizes[e];
    }
    for (uint64_t l : p.load) load_sum += l;
    require(total == load_sum, "expert bytes conserved");
    uint64_t mn = p.load[0], mx = p.load[0];
    for (uint64_t l : p.load) {
        mn = std::min(mn, l);
        mx = std::max(mx, l);
    }
    require(mx - mn <= 9, "greedy balance spread");
    ep_plan again = plan_expert_parallel(3, sizes, 8);
    require(again.owner == p.owner && again.load == p.load, "expert plan deterministic");

    const uint64_t caps[3] = {8, 8, 8};
    const uint64_t small[4] = {5, 5, 5, 5};
    ep_plan capped = plan_expert_parallel(3, small, 4, caps);
    require(capped.owner.size() == 4, "capped plan assigns all");
    require(!capped.within_capacity(caps), "capacity overflow reported");
    const uint64_t fit[3] = {5, 5, 5};
    const uint64_t easy[3] = {5, 5, 5};
    ep_plan fitted = plan_expert_parallel(3, easy, 3, fit);
    require(fitted.within_capacity(fit) && fitted.load[0] == 5 && fitted.load[1] == 5 && fitted.load[2] == 5,
            "capacity fits");
    require(!fitted.within_capacity(nullptr), "null capacities");
    refuses([&] { plan_expert_parallel(0, sizes, 8); });
    refuses([&] { plan_expert_parallel(2, nullptr, 4); });
    ep_plan bad = p;
    bad.owner[0] = 9;
    require(!bad.check().empty(), "tampered owner caught");
}

void pipeline_checks() {
    const uint64_t lat[3] = {10, 20, 10};
    pipeline_plan p = plan_token_pipeline(3, lat, 4, 5, 12);
    require(p.check().empty(), "pipeline plan check");
    require(p.stages == 3 && p.microbatches == 4 && p.slot_ns == 25, "pipeline header");
    require(p.steps.size() == 12, "step count");
    require(p.makespan_ns == 135, "makespan formula");
    require(p.layer_plan.check().empty() && p.layer_plan.total == 12 && p.layer_plan.shards.size() == 3 &&
                p.layer_plan.shards[0].count() == 4 && p.layer_plan.shards[2].end == 12,
            "layer partition");
    // Same stage never overlaps and each microbatch visits stages in order with the hop.
    for (uint32_t m = 0; m < 4; ++m) {
        for (uint32_t st = 0; st < 3; ++st) {
            const pipeline_step &cur = p.steps[m * 3 + st];
            require(cur.microbatch == m && cur.stage == st, "step order");
            require(cur.end_ns - cur.start_ns == lat[st], "step duration");
            if (st > 0) {
                const pipeline_step &pr = p.steps[m * 3 + st - 1];
                require(cur.start_ns >= pr.end_ns + 5, "hop latency ordered");
            }
        }
    }
    // Stage work intervals do not overlap across microbatches.
    for (uint32_t st = 0; st < 3; ++st) {
        for (uint32_t m = 1; m < 4; ++m) {
            const pipeline_step &a = p.steps[(m - 1) * 3 + st];
            const pipeline_step &b = p.steps[m * 3 + st];
            require(b.start_ns >= a.end_ns, "stage intervals disjoint");
        }
    }
    const uint64_t lat4[4] = {10, 20, 10, 5};
    pipeline_plan p4 = plan_token_pipeline(4, lat4, 1, 0);
    require(p4.check().empty() && p4.makespan_ns == 65, "four-step schedule");
    require(p4.layer_plan.total == 0, "no layers requested");
    refuses([&] { plan_token_pipeline(0, lat, 2, 0); });
    refuses([] { plan_token_pipeline(3, nullptr, 2, 0); });
    refuses([&] { plan_token_pipeline(3, lat, 0, 0); });
    pipeline_plan bad = p;
    bad.steps[0].start_ns += 1;
    require(!bad.check().empty(), "tampered step caught");
}

struct FakeHelper {
    uint64_t elapsed = 0;
    uint32_t code = 0;
    int rc = 0;
};

int fake_handler(void *ctx, const helper_request &req, uint64_t *elapsed, uint32_t *code) {
    auto *f = static_cast<FakeHelper *>(ctx);
    *elapsed = f->elapsed + req.task_id;
    *code = f->code + req.layer;
    return f->rc;
}

void helper_checks() {
    FakeHelper fake{};
    helper_config cfg{};
    cfg.device_index = 4;
    cfg.max_inflight = 2;
    cfg.timeout_ns = 1000;
    cfg.handler = fake_handler;
    cfg.context = &fake;
    HelperDevice h(cfg);
    require(h.device() == 4 && h.inflight() == 0 && h.check().empty(), "helper initial");
    const helper_request r1{3, 10, 128, nullptr};
    const helper_request r2{4, 20, 128, nullptr};
    const helper_request r3{5, 30, 128, nullptr};
    const uint32_t id1 = h.submit(r1, 100);
    const uint32_t id2 = h.submit(r2, 100);
    require(id1 == 1 && id2 == 2 && h.inflight() == 2, "helper submit");
    require(h.submit(r3, 100) == 0 && h.busy_rejects() == 1, "helper busy at max inflight");
    uint32_t code = 0;
    bool fallback = true;
    fake.elapsed = 10;
    fake.code = 100;
    require(h.poll(id1, &code, &fallback) == helper_status::ok, "helper ok");
    require(code == 103 && !fallback && h.completed() == 1 && h.inflight() == 1, "helper ok results");
    require(h.poll(999, &code, &fallback) == helper_status::missing && fallback && h.missing_rejects() == 1,
            "helper missing task");
    const uint32_t id3 = h.submit(r3, 200);
    require(id3 == 3 && h.inflight() == 2, "helper resubmit");
    fake.elapsed = 2000;
    require(h.poll(id3, &code, &fallback) == helper_status::timeout, "helper timeout");
    require(fallback && h.timed_out() == 1, "helper timeout fallback");
    // Failure path through run().
    fake.elapsed = 5;
    fake.rc = 7;
    require(h.run(r1, 300, &code, &fallback) == helper_status::failed && fallback, "helper failure");
    require(h.failed() == 1 && h.completed() == 1 && h.timed_out() == 1, "helper counters");
    fake.rc = 0;
    fake.elapsed = 0;
    require(h.run(r1, 400, &code, &fallback) == helper_status::ok && !fallback, "helper run ok");
    require(h.check().empty(), "helper final check");
    refuses([&] {
        helper_config bad{};
        bad.max_inflight = 0;
        HelperDevice d(bad);
    });
    helper_config none{};
    none.handler = nullptr;
    HelperDevice m(none);
    require(m.submit(r1, 0) == 0 && m.missing_rejects() == 1, "helper submit without handler");
    require(m.run(r1, 0, &code, &fallback) == helper_status::missing && fallback, "helper run without handler");
}
}  // namespace

int main() {
    try {
        tp_checks();
        expert_checks();
        pipeline_checks();
        helper_checks();
        std::cout << "Multi-GPU planner checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
