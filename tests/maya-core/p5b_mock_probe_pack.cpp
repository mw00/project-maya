// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/packs.md, docs/maya-core/SPEC.md
// Project Maya - Phase 5B H2 mock backend pack for functional probe verification.

#include "gpu/q4a_norm.h"
#include "q4_dev.h"
#include "src/backend/pack_abi.h"

#include <cstdlib>
#include <cstring>
#include <new>

#ifndef P5B_PACK_VARIANT
#define P5B_PACK_VARIANT 0
#endif

#ifndef P5B_MOCK_BUILD_ID
#define P5B_MOCK_BUILD_ID "p5b-test-build"
#endif

// Variant codes:
// 0  = good v2 CUDA pack (exact vector add + mul, ABI 1.1, installed pack_id "cuda12")
// 1  = bad arithmetic v2 CUDA pack (injects +0.5f error)
// 2  = CPU fallback v2 CUDA pack (claims vendor "cuda" but device reports "cpu")
// 3  = wrong device v2 HIP pack (platform-valid HIP pack_id, vendor "hip", device reports "cuda")
// 4  = v1-only CUDA pack (exports maya_backend_entry only, no v2 entry, installed pack_id "cuda12")
// 5  = bad ABI major v2 CUDA pack (abi_major = 99)
// 6  = zero devices v2 CUDA pack (probe reports 0 devices)
// 7  = post-create device substitution (probe reports cuda sm_120, ops->info reports different PCI/arch)
// 8  = bad ABI minor v2 CUDA pack (abi_major = 1, abi_minor = 0)
// 9  = skip zero-result lane (P2-01: omits writing index 31 where expected output is 0.0f)
// 10 = teardown failure v2 CUDA pack (ops->release returns error)
// 11 = wrong context topology v2 CUDA pack (ops->n_devices reports 2 instead of requested 1)
// 12 = real CUDA/HIP enumeration contract (N-P0-01: probe leaves pci/arch empty, ops->info populates both)
// 13 = SYCL/emulated no-PCI contract (P0-06: both probe and ops->info leave pci empty, vendor "sycl")
// 14 = non-installed fixture pack ID (P0-04: pack_id "cuda-cu12", rejected unless allow_fixture_pack_id=true)
// 15 = empty vendor on v2 pack (P0-04: vendor="", rejected without silent inference)
// 16 = multi-device empty-enum-PCI contract (N-P0-01/P0-06: 2 devices with empty enum pci, live info selects dev 1)
// 17 = stale build_id v2 CUDA pack (P0-04: fails installed Q4_PACK_BUILD pin, passes diagnostic override)
// 18 = wrong-OS HIP installed pack ID (P1-08: "hip-win" on Linux / "hip-rocm7" on Windows, valid hip device)
// 19 = mixed-PCI multi-device pack (R3-P1-01: dev 0 has populated PCI + fails create; dev 1 & 2 have empty enum PCI)
// 20 = empty-enum-PCI returning local context index 0 (P0-06: 2 identical cards, live info reports index=0)
// 21 = empty-enum-PCI returning matching nonzero index (P0-06: 2 identical cards, live info reports index=dev_index)
// 22 = empty-enum-PCI returning contradicting nonzero index (P0-06: 2 identical cards, live info reports index=2)
// 23 = empty-enum-PCI returning unknown index -1 (P0-06: 2 identical cards, live info reports index=-1)

namespace {

struct mock_ctx {
    int32_t dev_index = 0;
    uint8_t repeatable = 1;
};

maya_backend_error mock_probe(void *user, maya_device_sink_v1 sink) {
    if (!sink) return "null sink";
#if P5B_PACK_VARIANT == 6
    (void)user;
    return nullptr;
#elif P5B_PACK_VARIANT == 16
    static const q4_gpu_caps kCaps{};
    for (int32_t idx = 0; idx < 2; ++idx) {
        maya_device_info_v1 info{};
        info.backend = "cuda";
        info.name = idx == 0 ? "Mock RTX 5090 A" : "Mock RTX 5090 B";
        info.arch = "";
        info.pci = "";
        info.index = idx;
        info.warp = 32;
        info.n_cu = 170;
        info.cc = 120;
        info.mem_total = 32ull << 30;
        info.mem_free = 30ull << 30;
        info.max_alloc = 28ull << 30;
        info.graphs = 1;
        info.caps = &kCaps;
        sink(user, &info);
    }
    return nullptr;
#elif P5B_PACK_VARIANT == 19
    static const q4_gpu_caps kCaps{};
    for (int32_t idx = 0; idx < 3; ++idx) {
        maya_device_info_v1 info{};
        info.backend = "cuda";
        info.name = idx == 0 ? "Mock RTX 5090 Populated"
                             : (idx == 1 ? "Mock RTX 5090 Empty1" : "Mock RTX 5090 Empty2");
        info.arch = idx == 0 ? "sm_120" : "";
        info.pci = idx == 0 ? "0000:01:00.0" : "";
        info.index = idx;
        info.warp = 32;
        info.n_cu = 170;
        info.cc = 120;
        info.mem_total = 32ull << 30;
        info.mem_free = 30ull << 30;
        info.max_alloc = 28ull << 30;
        info.graphs = 1;
        info.caps = &kCaps;
        sink(user, &info);
    }
    return nullptr;
#elif P5B_PACK_VARIANT == 20 || P5B_PACK_VARIANT == 21 || P5B_PACK_VARIANT == 22 || P5B_PACK_VARIANT == 23
    static const q4_gpu_caps kCaps{};
    for (int32_t idx = 0; idx < 2; ++idx) {
        maya_device_info_v1 info{};
        info.backend = "cuda";
        info.name = "Mock RTX 5090 Identical";
        info.arch = "";
        info.pci = "";
        info.index = idx;
        info.warp = 32;
        info.n_cu = 170;
        info.cc = 120;
        info.mem_total = 32ull << 30;
        info.mem_free = 30ull << 30;
        info.max_alloc = 28ull << 30;
        info.graphs = 1;
        info.caps = &kCaps;
        sink(user, &info);
    }
    return nullptr;
#else
    maya_device_info_v1 info{};
#if P5B_PACK_VARIANT == 2
    info.backend = "cpu";
    info.name = "Sneaky CPU Fallback";
    info.arch = "x86_64";
    info.pci = "0000:01:00.0";
#elif P5B_PACK_VARIANT == 3
    info.backend = "cuda";
    info.name = "Wrong Vendor Device";
    info.arch = "sm_120";
    info.pci = "0000:01:00.0";
#elif P5B_PACK_VARIANT == 18
    info.backend = "hip";
    info.name = "Mock Radeon Wrong OS Pack ID";
    info.arch = "gfx1201";
    info.pci = "0000:03:00.0";
#elif P5B_PACK_VARIANT == 12
    // N-P0-01: Real q4g_ctx.cu enumeration leaves arch & pci empty during probe().
    info.backend = "cuda";
    info.name = "Mock RTX 5090";
    info.arch = "";
    info.pci = "";
#elif P5B_PACK_VARIANT == 13
    // P0-06: Real SYCL enumeration leaves arch & pci empty.
    info.backend = "sycl";
    info.name = "Mock Intel Arc B580";
    info.arch = "";
    info.pci = "";
#else
    info.backend = "cuda";
    info.name = "Mock RTX 5090";
    info.arch = "sm_120";
    info.pci = "0000:01:00.0";
#endif
    info.index = 0;
    info.warp = 32;
    info.n_cu = 170;
    info.cc = 120;
    info.mem_total = 32ull << 30;
    info.mem_free = 30ull << 30;
    info.max_alloc = 28ull << 30;
    info.graphs = 1;
    static const q4_gpu_caps kCaps{};
    info.caps = &kCaps;
    sink(user, &info);
    return nullptr;
#endif
}

maya_backend_error mock_create(const int32_t *devs, size_t n_devs, uint8_t repeatable, void **out) {
    if (!out || n_devs == 0 || !devs) return "invalid create args";
#if P5B_PACK_VARIANT == 19
    if (devs[0] == 0) return "mock candidate 0 unavailable";
#endif
    auto *c = new (std::nothrow) mock_ctx();
    if (!c) return "oom";
    c->dev_index = devs[0];
    c->repeatable = repeatable;
    *out = c;
    return nullptr;
}

void mock_destroy(void *ctx) {
    delete static_cast<mock_ctx *>(ctx);
}

maya_backend_error mock_n_devices(void *ctx, int32_t *out) {
    if (!ctx || !out) return "invalid n_devices args";
#if P5B_PACK_VARIANT == 11
    *out = 2;
#else
    *out = 1;
#endif
    return nullptr;
}

maya_backend_error mock_info(void *ctx, int32_t dev, void *user, maya_device_sink_v1 sink) {
    if (!ctx || dev != 0 || !sink) return "invalid device";
#if P5B_PACK_VARIANT == 7
    // Post-create substitution: device info differs from pre-create probe!
    maya_device_info_v1 info{};
    info.backend = "cuda";
    info.name = "Mock RTX 5090";
    info.arch = "sm_80";
    info.pci = "0000:99:00.0";
    info.index = 0;
    info.warp = 32;
    info.n_cu = 108;
    info.cc = 80;
    info.mem_total = 24ull << 30;
    info.mem_free = 20ull << 30;
    info.max_alloc = 18ull << 30;
    static const q4_gpu_caps kCaps{};
    info.caps = &kCaps;
    sink(user, &info);
    return nullptr;
#elif P5B_PACK_VARIANT == 12
    // N-P0-01: Real q4g_ctx.cu populates arch & pci inside ops->info(ctx, 0, ...) AFTER create().
    maya_device_info_v1 info{};
    info.backend = "cuda";
    info.name = "Mock RTX 5090";
    info.arch = "sm_120";
    info.pci = "0000:01:00.0";
    info.index = 0;
    info.warp = 32;
    info.n_cu = 170;
    info.cc = 120;
    info.mem_total = 32ull << 30;
    info.mem_free = 30ull << 30;
    info.max_alloc = 28ull << 30;
    static const q4_gpu_caps kCaps{};
    info.caps = &kCaps;
    sink(user, &info);
    return nullptr;
#elif P5B_PACK_VARIANT == 16
    const auto * mc = static_cast<const mock_ctx *>(ctx);
    maya_device_info_v1 info{};
    info.backend = "cuda";
    info.name = mc->dev_index == 0 ? "Mock RTX 5090 A" : "Mock RTX 5090 B";
    info.arch = "sm_120";
    info.pci = mc->dev_index == 0 ? "0000:01:00.0" : "0000:81:00.0";
    info.index = mc->dev_index;
    info.warp = 32;
    info.n_cu = 170;
    info.cc = 120;
    info.mem_total = 32ull << 30;
    info.mem_free = 30ull << 30;
    info.max_alloc = 28ull << 30;
    static const q4_gpu_caps kCaps{};
    info.caps = &kCaps;
    sink(user, &info);
    return nullptr;
#elif P5B_PACK_VARIANT == 19
    const auto * mc = static_cast<const mock_ctx *>(ctx);
    maya_device_info_v1 info{};
    info.backend = "cuda";
    info.name = mc->dev_index == 0 ? "Mock RTX 5090 Populated"
                                   : (mc->dev_index == 1 ? "Mock RTX 5090 Empty1" : "Mock RTX 5090 Empty2");
    info.arch = "sm_120";
    info.pci = mc->dev_index == 0 ? "0000:01:00.0"
                                  : (mc->dev_index == 1 ? "0000:81:00.0" : "0000:82:00.0");
    info.index = mc->dev_index;
    info.warp = 32;
    info.n_cu = 170;
    info.cc = 120;
    info.mem_total = 32ull << 30;
    info.mem_free = 30ull << 30;
    info.max_alloc = 28ull << 30;
    static const q4_gpu_caps kCaps{};
    info.caps = &kCaps;
    sink(user, &info);
    return nullptr;
#elif P5B_PACK_VARIANT == 20 || P5B_PACK_VARIANT == 21 || P5B_PACK_VARIANT == 22 || P5B_PACK_VARIANT == 23
    const auto * mc = static_cast<const mock_ctx *>(ctx);
    maya_device_info_v1 info{};
    info.backend = "cuda";
    info.name = "Mock RTX 5090 Identical";
    info.arch = "sm_120";
    info.pci = mc->dev_index == 0 ? "0000:01:00.0" : "0000:81:00.0";
#if P5B_PACK_VARIANT == 20
    info.index = 0;               // Local context ordinal 0 (P0-06)!
#elif P5B_PACK_VARIANT == 21
    info.index = mc->dev_index;   // Nonzero matching ordinal without enum PCI proof (P0-06)!
#elif P5B_PACK_VARIANT == 22
    info.index = 2;               // Contradicting nonzero ordinal (P0-06)!
#else
    info.index = -1;              // Unknown live ordinal (P0-06)!
#endif
    info.warp = 32;
    info.n_cu = 170;
    info.cc = 120;
    info.mem_total = 32ull << 30;
    info.mem_free = 30ull << 30;
    info.max_alloc = 28ull << 30;
    static const q4_gpu_caps kCaps{};
    info.caps = &kCaps;
    sink(user, &info);
    return nullptr;
#else
    return mock_probe(user, sink);
#endif
}

maya_backend_error mock_alloc(void *ctx, int32_t dev, size_t bytes, uint8_t, void **out) {
    if (!ctx || dev != 0 || !out || bytes == 0) return "invalid alloc args";
    void *p = std::malloc(bytes);
    if (!p) return "oom";
    *out = p;
    return nullptr;
}

maya_backend_error mock_release(void *ctx, int32_t dev, void *p, uint8_t) {
    if (!ctx || dev != 0) return "invalid release args";
    std::free(p);
#if P5B_PACK_VARIANT == 10
    return "mock release teardown failure";
#else
    return nullptr;
#endif
}

maya_backend_error mock_copy(void *ctx, const struct q4_launch *, void *dst, const void *src, size_t n) {
    if (!ctx || !dst || !src) return "invalid copy args";
    std::memcpy(dst, src, n);
    return nullptr;
}

maya_backend_error mock_copy_peer(void *ctx, int32_t, void *dst, int32_t, const void *src, size_t n) {
    if (!ctx || !dst || !src) return "invalid copy_peer args";
    std::memcpy(dst, src, n);
    return nullptr;
}

maya_backend_error mock_fill(void *ctx, const struct q4_launch *, void *dst, int32_t byte_val, size_t n) {
    if (!ctx || !dst) return "invalid fill args";
    std::memset(dst, byte_val & 0xFF, n);
    return nullptr;
}

maya_backend_error mock_event_record(void *ctx, const struct q4_launch *, int32_t *ev) {
    if (!ctx || !ev) return "invalid event_record";
    *ev = 1;
    return nullptr;
}

maya_backend_error mock_event_wait(void *ctx, const struct q4_launch *, int32_t) {
    return ctx ? nullptr : "null ctx";
}

maya_backend_error mock_event_done(void *ctx, int32_t, uint8_t *done) {
    if (!ctx || !done) return "invalid event_done";
    *done = 1;
    return nullptr;
}

maya_backend_error mock_event_free(void *ctx, int32_t) {
    return ctx ? nullptr : "null ctx";
}

maya_backend_error mock_sync(void *ctx, const struct q4_launch *) {
    return ctx ? nullptr : "null ctx";
}

maya_backend_error mock_graph_begin(void *ctx, const struct q4_launch *) { return ctx ? nullptr : "null ctx"; }
maya_backend_error mock_graph_end(void *ctx, const struct q4_launch *, int32_t *g) {
    if (!ctx || !g) return "invalid graph_end";
    *g = 1;
    return nullptr;
}
maya_backend_error mock_graph_launch(void *ctx, const struct q4_launch *, int32_t) { return ctx ? nullptr : "null ctx"; }
maya_backend_error mock_graph_free(void *ctx, int32_t) { return ctx ? nullptr : "null ctx"; }

maya_backend_error mock_load_kernel_blob(void *ctx, int32_t, const void *, size_t, uint32_t *out) {
    if (!ctx || !out) return "invalid load_kernel_blob";
    *out = 1u;
    return nullptr;
}
maya_backend_error mock_get_kernel_fn(void *ctx, uint32_t, const char *, size_t, uint32_t *out) {
    if (!ctx || !out) return "invalid get_kernel_fn";
    *out = 1u;
    return nullptr;
}
maya_backend_error mock_launch_custom(void *ctx, const struct q4_launch *, uint32_t,
                                      uint32_t, uint32_t, const void *, size_t, uint32_t) {
    return ctx ? nullptr : "null ctx";
}

maya_backend_error mock_elem(void *ctx, const struct q4_launch *, const struct q4a_elem *a) {
    if (!ctx || !a || !a->a || !a->y || a->rows <= 0 || a->n <= 0) return "invalid elem args";
    for (int32_t r = 0; r < a->rows; ++r) {
        const float *pa = a->a + static_cast<size_t>(r) * static_cast<size_t>(a->lda);
        const float *pb = a->b ? (a->b + static_cast<size_t>(r) * static_cast<size_t>(a->ldb)) : nullptr;
        float *py = a->y + static_cast<size_t>(r) * static_cast<size_t>(a->ldy);
        for (int32_t i = 0; i < a->n; ++i) {
#if P5B_PACK_VARIANT == 9
            // P2-01: Omit writing zero-result lane (index 31) so NaN sentinel catches it!
            if (i == 31) continue;
#endif
            if (a->op == q4_elem_add) {
                if (!pb) return "elem add missing b";
                py[i] = pa[i] + pb[i];
            } else if (a->op == q4_elem_mul) {
                if (!pb) return "elem mul missing b";
                float v = pa[i] * pb[i];
#if P5B_PACK_VARIANT == 1
                if (i == 7) v += 0.5f;  // Planted arithmetic error.
#endif
                py[i] = v;
            } else if (a->op == q4_elem_copy) {
                py[i] = pa[i];
            } else {
                return "unsupported elem op in mock";
            }
        }
    }
    return nullptr;
}

template <class Arg>
maya_backend_error stub_kernel(void *ctx, const struct q4_launch *, const Arg *) {
    return ctx ? nullptr : "null ctx";
}

// Thread-safe function-local constant ops initialization (P0-06).
const maya_backend_ops_v1 *make_ops() {
    static const maya_backend_ops_v1 ops = []() {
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
#define BIND_STUB(name, type) t.name = &stub_kernel<struct type>;
        Q4_DEV_FAMILIES(BIND_STUB)
#undef BIND_STUB
        t.fb = &stub_kernel<struct q4a_fb>;
        t.load_kernel_blob = mock_load_kernel_blob;
        t.get_kernel_fn = mock_get_kernel_fn;
        t.launch_custom = mock_launch_custom;
        t.elem = mock_elem;
        return t;
    }();
    return &ops;
}

}  // namespace

extern "C" {

#if P5B_PACK_VARIANT == 4
MAYA_PACK_EXPORT const maya_pack_v1 *maya_backend_entry(void) {
    static const maya_pack_v1 pack = {
        MAYA_PACK_ABI_MAJOR,
        static_cast<uint32_t>(sizeof(maya_pack_v1)),
        "cuda12",
        P5B_MOCK_BUILD_ID,
        make_ops(),
    };
    return &pack;
}
#else
MAYA_PACK_EXPORT const maya_pack_v2 *maya_backend_entry_v2(void) {
    static const maya_pack_v2 pack = {
#if P5B_PACK_VARIANT == 5
        99u,
#else
        MAYA_PACK_ABI_MAJOR,
#endif
#if P5B_PACK_VARIANT == 8
        0u,
#else
        MAYA_PACK_ABI_MINOR,
#endif
        static_cast<uint32_t>(sizeof(maya_pack_v2)),
        0u,
#if P5B_PACK_VARIANT == 3
#if defined(_WIN32)
        "hip-win",
#else
        "hip-rocm7",
#endif
        "hip",
#elif P5B_PACK_VARIANT == 18
#if defined(_WIN32)
        "hip-rocm7",
#else
        "hip-win",
#endif
        "hip",
#elif P5B_PACK_VARIANT == 13
        "sycl",
        "sycl",
#elif P5B_PACK_VARIANT == 14
        "cuda-cu12",
        "cuda",
#elif P5B_PACK_VARIANT == 15
        "cuda12",
        "",
#else
        "cuda12",
        "cuda",
#endif
#if P5B_PACK_VARIANT == 17
        "p5b-stale-build-old",
#else
        P5B_MOCK_BUILD_ID,
#endif
        make_ops(),
    };
    return &pack;
}
#endif

}  // extern "C"
