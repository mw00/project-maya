// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/packs.md
#include "packs/fake.h"
#include "src/backend/mixed.h"
#include <cstdio>
#include <cstring>

namespace {
struct Context {
    int requested = -1, copies = 0, released = 0, destroyed = 0;
};
Context slots[2];

template<int N>
maya_backend_ops_v1 fixture() {
    auto t = pack_fixture::table();
    t.create = [](const int32_t *ids, size_t count, uint8_t repeat, void **out) -> const char * {
        if (count != 1 || !repeat) return "bad device selection";
        *out = &slots[N];
        slots[N].requested = ids[0];
        return nullptr;
    };
    t.destroy = [](void *ctx) { ++static_cast<Context *>(ctx)->destroyed; };
    t.n_devices = [](void *, int32_t *n) -> const char * { *n = 1; return nullptr; };
    t.copy = [](void *ctx, const q4_launch *l, void *dst, const void *src, size_t n) -> const char * {
        if (ctx != &slots[N] || l->dev != 0 || l->queue != q4_queue_compute) return "foreign queue";
        ++slots[N].copies;
        std::memcpy(dst, src, n);
        return nullptr;
    };
    t.event_record = [](void *, const q4_launch *l, int32_t *ev) -> const char * {
        if (l->dev || l->queue != q4_queue_copy || !l->mode.verify_window) return "bad launch";
        *ev = 42;
        return nullptr;
    };
    t.event_done = [](void *, int32_t ev, uint8_t *done) -> const char * {
        *done = 1;
        return ev == 42 ? nullptr : "foreign event";
    };
    t.event_free = [](void *ctx, int32_t ev) -> const char * {
        if (ev != 42 || ctx != &slots[N]) return "bad owner";
        ++slots[N].released;
        return nullptr;
    };
    return t;
}
} // namespace

int main() {
    const auto a = fixture<0>(), b = fixture<1>();
    q4::gpu_backend_options options;
    options.devices = {3, 1};
    auto split = q4::open_mixed(&a, &b, options);
    if (split->n_devices() != 2 || slots[0].requested != 3 || slots[1].requested != 1) return 1;
    std::vector<unsigned char> src((8u << 20) + 1, 11), dst(src.size());
    src.back() = 32;
    split->copy_peer(1, dst.data(), 0, src.data(), src.size());
    if (src != dst || slots[0].copies != 2 || slots[1].copies != 2) return 2;
    dst.front() = 50;
    split->copy_peer(0, src.data(), 1, dst.data(), 1);
    if (src != dst) return 3;

    q4_launch l{0, q4_queue_copy};
    l.mode.verify_window = 1;
    int e = split->event_record(l);
    l.dev = 1;
    int f = split->event_record(l);
    if (e == f || !split->event_done(f)) return 4;
    split->event_wait(l, e);
    split->event_free(f);
    split->event_free(e);
    split.reset();
    for (const auto &c : slots)
        if (c.released != 1 || c.destroyed != 1) return 5;
    std::puts("mixed pack routing passed");
    return 0;
}
