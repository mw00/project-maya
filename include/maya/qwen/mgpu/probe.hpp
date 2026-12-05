// include/strata/mgpu/probe.hpp - the topology probe: fills a DeviceSet from the real devices.  GPU builds (CUDA, and HIP through the shim).
//
// One probe replaces the copies in peer_experts.cpp (p2p_topology_safe, p2p_copies_data), ink_runner.cuh (probe_p2p), hy4_gpu_model.hip.h
// (the data and speed test) and the PCIe parsing of terminal/setup.py.  It MEASURES: copy bandwidth and 64-byte latency to and from pinned host
// memory, device memory bandwidth, kernel access to mapped host memory, and for every ordered pair the staged route, the peer copy where P2P is
// proven, and the flag round trip through mapped host memory (the doorbell's path).
//
// Safety (#2666: on two RTX A4000 behind a host bridge, enabling peer access and copying made the peer's context fault): peer access is enabled
// only for a pair that passes the topology rule (a shared PCIe bridge, or native P2P atomics) and is switched off again afterwards unless
// `keep_peer_access` is set.  STRATA_PEER_NO_P2P=1 (as in the engine) or allow_p2p = false never enables it.  Nothing here allocates on a device
// beyond a few hundred MiB while it measures; the buffers are freed before the call returns.
#pragma once

#include "maya/qwen/mgpu/device_set.hpp"

#include <vector>

namespace maya::qwen::mgpu {

struct ProbeOptions {
    std::vector<int> devices;          // runtime ordinals to probe; empty = all
    bool measure = true;               // false: only what the runtime and the OS say (no copies, no kernels)
    size_t bw_bytes = 64u << 20;       // size of a bandwidth copy
    int reps = 5;                      // repeats of a bandwidth copy (best taken) / of a latency sample set (median taken)
    int lat_samples = 200;             // 64-byte hops per latency figure
    bool allow_p2p = true;             // false: never enable peer access
    bool force_p2p = false;            // try peer access even where the host-bridge rule (#2666) says no; that can fault a CUDA context on some boards: use it on a machine you can lose
    bool keep_peer_access = false;     // leave peer access enabled on the pairs that were proven
    bool doorbell = true;              // measure the mapped-flag round trip (skipped on a card with a display watchdog unless force_doorbell)
    bool force_doorbell = false;
};

DeviceSet probe(const ProbeOptions& opt = ProbeOptions());

}  // namespace strata::mgpu
