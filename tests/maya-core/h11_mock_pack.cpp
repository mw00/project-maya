// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/packs.md
//
// Tiny mock dynamic backend pack library built in multiple variants via
// Q4_H11_MOCK_KIND to exercise real dlopen(RTLD_NOW|RTLD_LOCAL) / LoadLibraryExW
// loading, semver ABI handshake, build_id verification, symbol isolation,
// mixed-vendor routing, and routed custom blob execution.

#include "q4_dev.h"
#include "q4_gpu_caps.h"
#include "src/backend/pack_abi.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#ifndef Q4_H11_MOCK_KIND
#define Q4_H11_MOCK_KIND 0
#endif

// Q4_H11_MOCK_KIND values:
//   0 = valid_cuda      (v2, vendor="cuda", id="cuda12", major=1, minor=2, build="h11-build-2026", 2 devs, tag=101)
//   1 = valid_sycl      (v2, vendor="sycl", id="sycl",   major=1, minor=1, build="h11-build-2026", 2 devs, tag=202)
//   2 = abi_mismatch    (v2, major=2, minor=0)
//   3 = build_mismatch  (v2, build="h11-wrong-build-9999")
//   4 = missing_entry   (valid shared library exporting NO maya_backend_entry*)
//   5 = v1_valid_hip    (v1 only, id="hip-rocm6", major=1, build="h11-build-2026", 1 dev, tag=303)

#if Q4_H11_MOCK_KIND == 4

extern "C" MAYA_PACK_EXPORT int h11_not_a_pack_entry(void) {
    return 42;
}

#else

#if Q4_H11_MOCK_KIND == 0
static constexpr int kVendorTag = 101;
static constexpr const char *kVendorName = "cuda";
static constexpr const char *kPackId = "cuda12";
static constexpr const char *kArchName = "sm_89_mock";
static constexpr const char *kBuildId = "h11-build-2026";
static constexpr uint32_t kAbiMajor = MAYA_PACK_ABI_MAJOR;
static constexpr uint32_t kAbiMinor = 2u;
static constexpr int32_t kNumDevices = 2;
#elif Q4_H11_MOCK_KIND == 1
static constexpr int kVendorTag = 202;
static constexpr const char *kVendorName = "sycl";
static constexpr const char *kPackId = "sycl";
static constexpr const char *kArchName = "bmg_g21_mock";
static constexpr const char *kBuildId = "h11-build-2026";
static constexpr uint32_t kAbiMajor = MAYA_PACK_ABI_MAJOR;
static constexpr uint32_t kAbiMinor = 1u;
static constexpr int32_t kNumDevices = 2;
#elif Q4_H11_MOCK_KIND == 2
static constexpr int kVendorTag = 901;
static constexpr const char *kVendorName = "cuda";
static constexpr const char *kPackId = "cuda12";
static constexpr const char *kArchName = "sm_99_badabi";
static constexpr const char *kBuildId = "h11-build-2026";
static constexpr uint32_t kAbiMajor = MAYA_PACK_ABI_MAJOR + 1u;
static constexpr uint32_t kAbiMinor = 0u;
static constexpr int32_t kNumDevices = 1;
#elif Q4_H11_MOCK_KIND == 3
static constexpr int kVendorTag = 902;
static constexpr const char *kVendorName = "cuda";
static constexpr const char *kPackId = "cuda12";
static constexpr const char *kArchName = "sm_89_badbuild";
static constexpr const char *kBuildId = "h11-wrong-build-9999";
static constexpr uint32_t kAbiMajor = MAYA_PACK_ABI_MAJOR;
static constexpr uint32_t kAbiMinor = 1u;
static constexpr int32_t kNumDevices = 1;
#elif Q4_H11_MOCK_KIND == 5
static constexpr int kVendorTag = 303;
static constexpr const char *kVendorName = "hip";
static constexpr const char *kPackId = "hip-rocm6";
static constexpr const char *kArchName = "gfx1100_mock";
static constexpr const char *kBuildId = "h11-build-2026";
static constexpr uint32_t kAbiMajor = MAYA_PACK_ABI_MAJOR;
static constexpr int32_t kNumDevices = 1;
#endif

// Intentionally identical exported symbol across multiple mock packs to test
// RTLD_LOCAL isolation (zero cross-pack symbol bleed).
extern "C" MAYA_PACK_EXPORT int h11_symbol_bleed_probe(void) {
    return kVendorTag;
}

namespace {

struct MockBlobArgs {
    uint64_t input;
    uint64_t output;
    uint32_t count;
    uint32_t bias;
};

struct MockGraphAction {
    uint32_t fn = 0;
    uint32_t grid = 0;
    uint32_t block = 0;
    uint32_t lds = 0;
    std::vector<uint8_t> args;
};

struct MockContext {
    int32_t device_index = 0;
    std::map<void *, std::vector<uint8_t>> allocs;
    std::vector<std::vector<uint8_t>> modules;
    std::vector<std::pair<uint32_t, size_t>> fns;
    bool capturing = false;
    std::vector<MockGraphAction> pending_graph;
    std::map<int32_t, std::vector<MockGraphAction>> graphs;
    int32_t next_graph = 1;
    int32_t next_event = 1;
    std::map<int32_t, bool> events;
};

template <class... Args>
const char *stub_unused(Args...) {
    return "mock op not implemented";
}

void run_mock_reverse_blob(const MockBlobArgs &a, uint32_t grid) {
    const auto *in = reinterpret_cast<const uint32_t *>(static_cast<uintptr_t>(a.input));
    auto *out = reinterpret_cast<uint32_t *>(static_cast<uintptr_t>(a.output));
    for (uint32_t row = 0; row < grid; ++row) {
        const size_t base = static_cast<size_t>(row) * a.count;
        for (uint32_t i = 0; i < a.count; ++i) {
            out[base + i] = in[base + (a.count - 1u - i)] + a.bias;
        }
    }
}

const char *mock_probe(void *user, maya_device_sink_v1 sink) {
    static const q4_gpu_caps caps{};
    const int tag = h11_symbol_bleed_probe();
    for (int32_t i = 0; i < kNumDevices; ++i) {
        std::string name = std::string("mock-") + kVendorName + "-dev" + std::to_string(i);
        maya_device_info_v1 d{};
        d.backend = kVendorName;
        d.name = name.c_str();
        d.arch = kArchName;
        d.pci = "0000:00:00.0";
        d.index = i;
        d.warp = 32;
        d.n_cu = 16 + i;
        d.cc = 89;
        d.mem_total = 8ULL << 30;
        d.mem_free = 6ULL << 30;
        d.max_alloc = 4ULL << 30;
        d.lds_max = 48u * 1024u;
        d.clock_khz = static_cast<uint32_t>(tag * 1000 + i);
        d.graphs = 1;
        d.caps = &caps;
        if (sink(user, &d) != 0) return "device sink rejected";
    }
    return nullptr;
}

const char *mock_create(const int32_t *ids, size_t count, uint8_t, void **out) {
    if (!out || count != 1 || !ids) return "mock create requires exactly 1 device";
    if (ids[0] < 0 || ids[0] >= kNumDevices) return "mock device index out of range";
    auto *ctx = new MockContext{};
    ctx->device_index = ids[0];
    *out = ctx;
    return nullptr;
}

void mock_destroy(void *raw) {
    delete static_cast<MockContext *>(raw);
}

const char *mock_n_devices(void *, int32_t *n) {
    if (!n) return "null n";
    *n = 1;
    return nullptr;
}

const char *mock_info(void *raw, int32_t dev, void *user, maya_device_sink_v1 sink) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || dev != 0) return "invalid local device";
    static const q4_gpu_caps caps{};
    const int tag = h11_symbol_bleed_probe();
    std::string name = std::string("mock-") + kVendorName + "-dev" + std::to_string(ctx->device_index);
    maya_device_info_v1 d{};
    d.backend = kVendorName;
    d.name = name.c_str();
    d.arch = kArchName;
    d.pci = "0000:00:00.0";
    d.index = ctx->device_index;
    d.warp = 32;
    d.n_cu = 16 + ctx->device_index;
    d.cc = 89;
    d.mem_total = 8ULL << 30;
    d.mem_free = 6ULL << 30;
    d.max_alloc = 4ULL << 30;
    d.lds_max = 48u * 1024u;
    d.clock_khz = static_cast<uint32_t>(tag * 1000 + ctx->device_index);
    d.graphs = 1;
    d.caps = &caps;
    return sink(user, &d) ? "info sink rejected" : nullptr;
}

const char *mock_alloc(void *raw, int32_t dev, size_t bytes, uint8_t, void **out) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || dev != 0 || !out) return "invalid alloc";
    std::vector<uint8_t> buf(std::max<size_t>(1u, bytes), 0u);
    void *ptr = buf.data();
    ctx->allocs.emplace(ptr, std::move(buf));
    *out = ptr;
    return nullptr;
}

const char *mock_release(void *raw, int32_t dev, void *ptr, uint8_t) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || dev != 0) return "invalid release";
    if (!ptr) return nullptr;
    auto it = ctx->allocs.find(ptr);
    if (it == ctx->allocs.end()) return "foreign pointer released";
    ctx->allocs.erase(it);
    return nullptr;
}

const char *mock_copy(void *raw, const q4_launch *l, void *dst, const void *src, size_t n) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || !l || l->dev != 0) return "invalid copy";
    if (n > 0) std::memcpy(dst, src, n);
    return nullptr;
}

const char *mock_copy_peer(void *raw, int32_t d, void *dst, int32_t s, const void *src, size_t n) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || d != 0 || s != 0) return "invalid peer copy";
    if (n > 0) std::memcpy(dst, src, n);
    return nullptr;
}

const char *mock_fill(void *raw, const q4_launch *l, void *dst, int32_t b, size_t n) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || !l || l->dev != 0) return "invalid fill";
    if (n > 0) std::memset(dst, b, n);
    return nullptr;
}

const char *mock_event_record(void *raw, const q4_launch *l, int32_t *ev) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || !l || l->dev != 0 || !ev) return "invalid event_record";
    const int32_t id = ctx->next_event++;
    ctx->events[id] = true;
    *ev = id;
    return nullptr;
}

const char *mock_event_wait(void *raw, const q4_launch *l, int32_t ev) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || !l || l->dev != 0 || ctx->events.count(ev) == 0) return "invalid event_wait";
    return nullptr;
}

const char *mock_event_done(void *raw, int32_t ev, uint8_t *done) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || !done || ctx->events.count(ev) == 0) return "invalid event_done";
    *done = 1;
    return nullptr;
}

const char *mock_event_free(void *raw, int32_t ev) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || ctx->events.erase(ev) == 0) return "invalid event_free";
    return nullptr;
}

const char *mock_sync(void *raw, const q4_launch *l) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || !l || l->dev != 0) return "invalid sync";
    return nullptr;
}

const char *mock_graph_begin(void *raw, const q4_launch *l) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || !l || l->dev != 0 || ctx->capturing) return "invalid graph_begin";
    ctx->capturing = true;
    ctx->pending_graph.clear();
    return nullptr;
}

const char *mock_graph_end(void *raw, const q4_launch *l, int32_t *out) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || !l || l->dev != 0 || !ctx->capturing || !out) return "invalid graph_end";
    ctx->capturing = false;
    const int32_t id = ctx->next_graph++;
    ctx->graphs.emplace(id, std::move(ctx->pending_graph));
    ctx->pending_graph.clear();
    *out = id;
    return nullptr;
}

const char *mock_graph_launch(void *raw, const q4_launch *l, int32_t g) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || !l || l->dev != 0) return "invalid graph_launch";
    auto it = ctx->graphs.find(g);
    if (it == ctx->graphs.end()) return "unknown graph";
    for (const auto &act : it->second) {
        if (act.args.size() != sizeof(MockBlobArgs)) return "bad recorded blob args";
        MockBlobArgs a{};
        std::memcpy(&a, act.args.data(), sizeof(a));
        run_mock_reverse_blob(a, act.grid);
    }
    return nullptr;
}

const char *mock_graph_free(void *raw, int32_t g) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx) return "invalid graph_free";
    ctx->graphs.erase(g);
    return nullptr;
}

const char *mock_load_blob(void *raw, int32_t dev, const void *img, size_t bytes, uint32_t *out) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || dev != 0 || !img || bytes < 16 || !out) return "invalid load_kernel_blob";
    const auto *p = static_cast<const uint8_t *>(img);
    ctx->modules.emplace_back(p, p + bytes);
    *out = static_cast<uint32_t>(ctx->modules.size());
    return nullptr;
}

const char *mock_get_fn(void *raw, uint32_t mod, const char *name, size_t bytes, uint32_t *out) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || mod == 0 || mod > ctx->modules.size() || !name || !*name || !out) return "invalid get_kernel_fn";
    ctx->fns.emplace_back(mod, bytes);
    *out = static_cast<uint32_t>(ctx->fns.size());
    return nullptr;
}

const char *mock_launch_custom(void *raw, const q4_launch *l, uint32_t fn,
                               uint32_t grid, uint32_t block, const void *args,
                               size_t bytes, uint32_t lds) {
    auto *ctx = static_cast<MockContext *>(raw);
    if (!ctx || !l || l->dev != 0 || fn == 0 || fn > ctx->fns.size() || !args) return "invalid launch_custom";
    if (bytes != ctx->fns[fn - 1].second || bytes != sizeof(MockBlobArgs)) return "arg size mismatch";
    if (ctx->capturing) {
        MockGraphAction act{};
        act.fn = fn;
        act.grid = grid;
        act.block = block;
        act.lds = lds;
        const auto *p = static_cast<const uint8_t *>(args);
        act.args.assign(p, p + bytes);
        ctx->pending_graph.push_back(std::move(act));
        return nullptr;
    }
    MockBlobArgs a{};
    std::memcpy(&a, args, sizeof(a));
    run_mock_reverse_blob(a, grid);
    return nullptr;
}

maya_backend_ops_v1 make_ops() {
    maya_backend_ops_v1 t{};
    t.abi_major = MAYA_BACKEND_ABI_MAJOR;
    t.struct_size = sizeof(t);
    t.probe = mock_probe;
    t.create = mock_create;
    t.destroy = mock_destroy;
    t.n_devices = mock_n_devices;
    t.info = mock_info;
    t.alloc = mock_alloc;
    t.release = mock_release;
    t.copy = mock_copy;
    t.copy_peer = mock_copy_peer;
    t.fill = mock_fill;
    t.event_record = mock_event_record;
    t.event_wait = mock_event_wait;
    t.event_done = mock_event_done;
    t.event_free = mock_event_free;
    t.sync = mock_sync;
    t.graph_begin = mock_graph_begin;
    t.graph_end = mock_graph_end;
    t.graph_launch = mock_graph_launch;
    t.graph_free = mock_graph_free;
    t.load_kernel_blob = mock_load_blob;
    t.get_kernel_fn = mock_get_fn;
    t.launch_custom = mock_launch_custom;
#define H11_MOCK_FAM(name, type) t.name = stub_unused;
    Q4_DEV_FAMILIES(H11_MOCK_FAM)
#undef H11_MOCK_FAM
    t.fb = stub_unused;
    return t;
}

} // namespace

#if Q4_H11_MOCK_KIND == 5
extern "C" MAYA_PACK_EXPORT const maya_pack_v1 *maya_backend_entry(void) {
    static const maya_backend_ops_v1 ops = make_ops();
    static const maya_pack_v1 pack{
        kAbiMajor,
        sizeof(maya_pack_v1),
        kPackId,
        kBuildId,
        &ops,
    };
    return &pack;
}
#else
extern "C" MAYA_PACK_EXPORT const maya_pack_v2 *maya_backend_entry_v2(void) {
    static const maya_backend_ops_v1 ops = make_ops();
    static const maya_pack_v2 pack{
        kAbiMajor,
        kAbiMinor,
        sizeof(maya_pack_v2),
        0u,
        kPackId,
        kVendorName,
        kBuildId,
        &ops,
    };
    return &pack;
}
#endif

#endif // Q4_H11_MOCK_KIND == 4
