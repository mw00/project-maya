// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/packs.md
#pragma once
#include "src/backend/pack_abi.h"
#include "q4_gpu_caps.h"

namespace pack_fixture {
template<class... Args>
const char *unexpected(Args...) { return "unexpected operation on test device"; }

inline maya_backend_ops_v1 table() {
    maya_backend_ops_v1 t{};
    t.abi_major = MAYA_BACKEND_ABI_MAJOR;
    t.struct_size = sizeof t;
    t.probe = [](void *user, maya_device_sink_v1 sink) -> const char * {
        q4_gpu_caps caps{};
        maya_device_info_v1 d{};
        d.name = "test card";
        d.backend = "cuda";
        d.arch = "fixture";
        d.caps = &caps;
        return sink(user, &d) ? "test device rejected" : nullptr;
    };
    t.create = unexpected;
    t.destroy = [](void *) {};
    t.n_devices = unexpected;
    t.info = unexpected;
    t.alloc = unexpected;
    t.release = unexpected;
    t.copy = unexpected;
    t.copy_peer = unexpected;
    t.fill = unexpected;
    t.event_record = unexpected;
    t.event_wait = unexpected;
    t.event_done = unexpected;
    t.event_free = unexpected;
    t.sync = unexpected;
    t.graph_begin = unexpected;
    t.graph_end = unexpected;
    t.graph_launch = unexpected;
    t.graph_free = unexpected;
    t.load_kernel_blob = unexpected;
    t.get_kernel_fn = unexpected;
    t.launch_custom = unexpected;
#define FIXTURE_OP(name, type) t.name = unexpected;
    Q4_DEV_FAMILIES(FIXTURE_OP)
#undef FIXTURE_OP
    t.fb = unexpected;
    return t;
}
} // namespace pack_fixture
