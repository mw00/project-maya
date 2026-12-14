// src/core/glm_fast_path.cu - the glm5-next FAST decode path (Glm5Model members).
//
// The same model as Glm5Model::step_layers (the correctness-first reference, MAYA_GLM_SLOW=1), run
// as ~11 fused launches per layer (maya/kernels/glm_fast.hpp) on a private non-blocking stream per
// device, with NO host synchronisation inside a token except where an expert is missing:
//
//   * every weight pointer is resolved once at load (no string lookups per layer per token);
//   * the router runs on the device and looks its experts up in a DEVICE table (layer x expert ->
//     VRAM slot pointer); an all-resident layer never waits for the host;
//   * every route is published to a host-mapped ring; a per-device SERVICE thread keeps the LFU
//     counts and, when a route has misses, reads the missing experts from the shards (pread into
//     pinned staging, in parallel), DMAs them into victim slots OF THAT LAYER on a copy stream and
//     answers through host-mapped memory - the device spins in a one-block wait kernel meanwhile.
//
// Victims come only from the requesting layer's own slot partition, so no kernel can be reading a
// slot while it is overwritten: the device is parked in that layer's wait kernel, the layer's
// resident experts are excluded, and every other layer's slots are untouched.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"
#include "glm_fast_state.hpp"
#include "vram_late.hpp"   // (#1026: the reserve held for the whole run)
#include "glm_dsa_fast.hpp"   // glm-dsa B2.4
#include "glm_residual.hpp"   // glm-dsa B2.3
#include "glm_tier_numa.hpp"   // glm-dsa B8.2-B8.4
#include "maya/core/expert_cache.hpp"
#include "maya/core/glm_helper_link.hpp"
#include "maya/core/glm_model.hpp"
#if defined(MAYA_USE_HIP)
#include "maya/kernels/glm_hip_hc.hpp"
#include "maya/kernels/glm_hip_down.hpp"
#include "maya/kernels/glm_hip_kda.hpp"
#include "maya/kernels/glm_hip_mla.hpp"
#endif
#include "maya/core/glm_dsa_split.hpp"   // glm-dsa B6.3
#include "maya/core/glm_dsa_spec.hpp"   // glm-dsa B11.2 / B11.3
#include "maya/core/glm_ngram_draft.hpp"   // glm-dsa B14.13
#include "maya/core/glm_cpu_affinity.hpp"   // glm-dsa B15.5
#include "maya/core/glm_numa_diag.hpp"
#include "maya/kernels/glmd_graph.hpp"   // glm-dsa B15.6
#include "maya/kernels/glmd_mmq_pad.hpp"   // glm-dsa B15.2
#include "maya/core/glm_mtp_state.hpp"   // glm-dsa B15.3
#include "maya/core/glm_heat_evict.hpp"   // glm-dsa B15.8
#include "maya/core/glm_warm_seq.hpp"   // glm-dsa B8.1 (warm)
#include "maya/core/glm_req_knobs.hpp"   // glm-dsa request knobs
#include "maya/kernels/glm_fast.hpp"
#include "maya/kernels/iq_kernels.hpp"
#include "maya/kernels/cpu/native_expert.hpp"
#include "maya/kernels/cpu/kq_avx512.hpp"
#include "maya/kernels/cpu/exl3_cpu.hpp"
#include "maya/kernels/cpu/exl3_ref.hpp"
#include "maya/platform/env_switch.hpp"
#include "maya/platform/idle_gate.hpp"
#include "maya/platform/stall_watch.hpp"   // #860: the drafting decode's stall report

#include "ggml.h"

#include <cuda_profiler_api.h>
#if !defined(MAYA_USE_HIP)
#include <nvtx3/nvToolsExt.h>
#endif

#include <algorithm>
#include <cctype>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <sstream>
#include <mutex>
#include <thread>
#include <vector>
// (popcount via glmfast::popcount32 for C++17 nvcc compatibility)
#ifndef _WIN32
#include <unistd.h>
#else
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#if defined(MAYA_USE_HIP)
#include <dxgi.h>
#else
#include <dxgi1_4.h>
#include "maya/core/win_pin_plan.hpp"   // (the automatic RAM tier's margin under the pinning budget, #1366)
#endif
#include "maya/platform/commit.hpp"
#include "maya/platform/dedicated.hpp"
#if defined(MAYA_USE_HIP)
#include "maya/platform/gpu_shared.hpp"
#endif
#endif
#ifdef __linux__
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#endif

namespace gf = maya::kernels::glmf;

// NON_LOCAL is the process's WDDM system-memory budget, not free VRAM.
// Match CUDA's adapter by LUID; adapter 0 need not be the CUDA device.
static bool glm_pin_budget(int device, uint64_t& budget, uint64_t& usage) {
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        (void)0;
        return false;
    }
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return false;
    bool found = false;
    for (UINT i = 0; !found; ++i) {
        IDXGIAdapter1* adapter = nullptr;
        if (FAILED(factory->EnumAdapters1(i, &adapter))) break;
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && std::memcmp(&desc.AdapterLuid, prop.luid, sizeof prop.luid) == 0) {
            IDXGIAdapter3* a3 = nullptr;
            if (SUCCEEDED(adapter->QueryInterface(IID_PPV_ARGS(&a3)))) {
                DXGI_QUERY_VIDEO_MEMORY_INFO info{};
                if (SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info))) {
                    budget = info.Budget;
                    usage = info.CurrentUsage;
                    found = true;
                }
                a3->Release();
            }
        }
        adapter->Release();
    }
    factory->Release();
    return found;
#else
    (void) device;
    (void) budget;
    (void) usage;
    return false;
#endif
}

#if defined(MAYA_USE_HIP) && defined(_WIN32)
// A Windows APU's room for more pinned buffers (maya/platform/gpu_shared.hpp): its shared GPU memory, less what all
// its users hold of it now (the desktop's, this process's pinned buffers, its device memory past the carve-out), less
// `later` (pinned after this measurement), less glmfast::apu_shared_margin (an eighth of the limit, at least 1 GB: the
// runtime's own buffers, what is allocated after the tier, the counters' sampling).  -1: not an integrated GPU, the limit unknown, or MAYA_GLM_APU_SHARED_CHECK=0.  Counters that
// cannot be read: half the limit, less `later`.  glm-dsa only (glm_fast_path's RAM tier).
static int64_t apu_shared_room(int dev, int64_t later) {
    if (const char* v = getenv("MAYA_GLM_APU_SHARED_CHECK"); v != nullptr && std::atoi(v) == 0) return -1;
    int integrated = 0;
    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) != cudaSuccess) {
        (void)0;
        return -1;
    }
    if (integrated == 0) return -1;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        (void)0;
        return -1;
    }
    const int64_t limit = (int64_t) maya::platform::shared_limit_bytes(prop.luid);
    if (limit <= 0) return -1;
    const int64_t used = maya::platform::shared_usage_bytes();
    const int64_t margin = maya::core::glmfast::apu_shared_margin(limit);
    const int64_t room = std::max<int64_t>(0, used >= 0 ? limit - used - later - margin : limit / 2 - later);
    const double G = 1073741824.0;
    if (used >= 0)
        std::fprintf(stderr, "glm fast: CUDA%d shared GPU memory %.2f GB, %.2f GB of it in use: %.2f GB for the RAM "
                             "tier (%.2f GB more is pinned after it, %.2f GB kept free)\n",
                     dev, (double) limit / G, (double) used / G, (double) room / G, (double) later / G,
                     (double) margin / G);
    else
        std::fprintf(stderr, "glm fast: CUDA%d shared GPU memory %.2f GB, its use unknown (no GPU memory counters): "
                             "%.2f GB for the RAM tier (half of it, less %.2f GB pinned after the tier)\n",
                     dev, (double) limit / G, (double) room / G, (double) later / G);
    return room;
}
#endif

namespace maya::core {

using glmfast::cpu_relax;
using glmfast::Workers;

// the spec path's head group is the parts [0, h) with h = half the split (MAYA_GLM_SPEC_HEAD=<parts> overrides), the
// TAIL GROUP the rest.  fast_setup asks for h alone: it runs before the parts are linked (split_next_ is set after
// every part has loaded), so it counts them instead of walking the chain.
static int spec_head_parts(int n, bool dsa) {
    // glm-dsa B11.2: the priced head ({GPU0} vs {GPU0,GPU1}) when MAYA_GLM_SPEC_HEAD is unset or "auto"
    if (dsa) return std::max(1, std::min(n - 1, glmspec::spec_head_parts(n, getenv("MAYA_GLM_SPEC_HEAD"), true)));
    int h = n / 2;
    if (const char* e = getenv("MAYA_GLM_SPEC_HEAD")) h = std::atoi(e);
    return std::max(1, std::min(n - 1, h));
}

// The NUMA nodes this machine has (sysfs "online" list), and the most of this process's CPUs on any one of them;
// {} / 0 when unknown or on a single node.
static std::vector<int> numa_nodes() {
    std::vector<int> nodes;
#ifdef __linux__
    std::string list;
    std::ifstream("/sys/devices/system/node/online") >> list;
    std::stringstream ss(list);
    std::string r;
    while (std::getline(ss, r, ',')) {
        const size_t d = r.find('-');
        const int a = std::atoi(r.c_str()), b = d == std::string::npos ? a : std::atoi(r.c_str() + d + 1);
        for (int n = a; n <= b && n < 256; ++n) nodes.push_back(n);
    }
#endif
    return nodes;
}

// this process's CPUs on each NUMA node (sysfs cpulist), node by node; {} when unknown or on a single node
static std::vector<std::vector<int>> numa_node_cpu_lists() {
    std::vector<std::vector<int>> out;
#ifdef __linux__
    const auto nodes = numa_nodes();
    if (nodes.size() < 2) return out;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return out;
    for (int n : nodes) {
        std::string list;
        std::ifstream("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist") >> list;
        std::stringstream ss(list);
        std::string r;
        std::vector<int> cpus;
        while (std::getline(ss, r, ',')) {
            const size_t d = r.find('-');
            const int a = std::atoi(r.c_str()), b = d == std::string::npos ? a : std::atoi(r.c_str() + d + 1);
            for (int c = a; c <= b && c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        }
        if (!cpus.empty()) out.push_back(std::move(cpus));
    }
#endif
    return out;
}

// this process's CPUs (its affinity mask) by NUMA node: {node, CPUs}, node by node - one group (node -1) without NUMA
static std::vector<std::pair<int, std::vector<int>>> cpu_groups() {
    std::vector<std::pair<int, std::vector<int>>> out;
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return out;
    for (int n : numa_nodes()) {
        std::string list;
        std::ifstream("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist") >> list;
        std::stringstream ss(list);
        std::string r;
        std::vector<int> cpus;
        while (std::getline(ss, r, ',')) {
            const size_t d = r.find('-');
            const int a = std::atoi(r.c_str()), b = d == std::string::npos ? a : std::atoi(r.c_str() + d + 1);
            for (int c = a; c <= b && c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        }
        if (!cpus.empty()) out.push_back({n, std::move(cpus)});
    }
    if (out.empty()) {
        std::vector<int> cpus;
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set)) cpus.push_back(c);
        if (!cpus.empty()) out.push_back({-1, std::move(cpus)});
    }
#endif
    return out;
}

// this process's CPUs by L3 cache (a Ryzen's CCDs on one NUMA node): {index, CPUs}, empty without the sysfs entries
static std::vector<std::pair<int, std::vector<int>>> cpu_l3_groups() {
    std::vector<std::pair<int, std::vector<int>>> out;
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return out;
    std::vector<std::string> seen;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &set)) continue;
        std::string list;
        std::ifstream("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache/index3/shared_cpu_list") >> list;
        if (list.empty()) return {};
        const auto it = std::find(seen.begin(), seen.end(), list);
        if (it == seen.end()) {
            seen.push_back(list);
            out.push_back({(int) out.size(), {c}});
        } else {
            out[(size_t) (it - seen.begin())].second.push_back(c);
        }
    }
#endif
    return out;
}

// a CPU's physical core (package, core id): its SMT siblings share it
static std::pair<int, int> cpu_core(int cpu) {
    int pkg = cpu, core = cpu;
#ifdef __linux__
    const std::string t = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
    std::ifstream(t + "physical_package_id") >> pkg;
    std::ifstream(t + "core_id") >> core;
#endif
    return {pkg, core};
}

// the NUMA node a GPU hangs off (sysfs, by its PCI address), -1 when unknown (a VM, or no NUMA)
static int gpu_numa_node(int dev) try {
    int node = -1;
#ifdef __linux__
    char bus[32] = {0};
    /* DPCT1007: Migration of cudaDeviceGetPCIBusId is not supported. */
    if (maya::gpuport::pci_bus_id(bus, (int)sizeof bus, dev) != 0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        return -1;
    }
    std::string b(bus);
    for (char& ch : b) ch = (char) std::tolower((unsigned char) ch);
    std::ifstream("/sys/bus/pci/devices/" + b + "/numa_node") >> node;
#else
    (void) dev;
#endif
    return node;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// Part `part` of a split across `n` GPUs (`gpu_node`: each part's GPU's NUMA node): the CPUs its pool runs on - no
// other part's, on any machine - with the node it is on (-1: none known) and how many of them to leave free.  Whole
// NUMA nodes while there are as many as parts: each part on its GPU's node when the GPUs hang off distinct nodes,
// else part i on node i.  With fewer nodes than parts (one socket), the parts on a node share it out in runs of whole
// physical cores (SMT siblings together).  The 4 CPUs a node keeps free (the main thread's event wait, the service
// and warm-up threads, as one GPU's pool leaves) are shared by its parts.  {} with nothing to give.
static std::vector<int> part_cpus(int part, int n, const std::vector<int>& gpu_node, int& node, int& spare, bool dsa) {
    const auto groups = cpu_groups();
    node = -1;
    spare = 4;
    if (groups.empty() || n < 1 || part < 0 || part >= n) return {};
    std::vector<int> group_node;
    for (const auto& gr : groups) group_node.push_back(gr.first);
    // Maya's rule for n <= nodes; glm-dsa B6.3: 3 parts on 2 nodes by the GPU's node (glm_dsa_split.hpp)
    const std::vector<int> grp = glm_part_groups(group_node, gpu_node, n, dsa);
    int k = 0, slot = 0;   // the parts on this part's node, and this part's place among them
    for (int i = 0; i < n; ++i)
        if (grp[(size_t) i] == grp[(size_t) part]) {
            if (i == part) slot = k;
            ++k;
        }
    const auto& g = groups[(size_t) grp[(size_t) part]];
    node = g.first;
    spare = (4 + k - 1) / k;
    if (k == 1) return g.second;
    std::vector<std::pair<std::pair<int, int>, int>> by_core;
    for (int c : g.second) by_core.push_back({cpu_core(c), c});
    std::sort(by_core.begin(), by_core.end());
    std::vector<std::vector<int>> cores;
    for (size_t i = 0; i < by_core.size(); ++i) {
        if (i == 0 || by_core[i].first != by_core[i - 1].first) cores.emplace_back();
        cores.back().push_back(by_core[i].second);
    }
    std::vector<int> out;
    const size_t a = cores.size() * (size_t) slot / (size_t) k, b = cores.size() * (size_t) (slot + 1) / (size_t) k;
    for (size_t j = a; j < b; ++j) out.insert(out.end(), cores[j].begin(), cores[j].end());
    std::sort(out.begin(), out.end());
    return out;
}

static int numa_node_cpus() {
    int best = 0;
    for (const auto& c : numa_node_cpu_lists()) best = std::max(best, (int) c.size());
    return best;
}

// The RAM tier's pinned memory spread page by page over every NUMA node: mmap + mbind(MPOL_INTERLEAVE) (+ transparent
// huge pages), then cudaHostRegister - the pages are placed when the registration faults them in, so the policy
// holds.  cudaHostAlloc's pages come from the driver node by node whatever the thread's policy (a 112 GB tier: 57.6 GB
// on one node, 72.7 GB on the other, each expert on ONE of them), and the CPU lane reads every expert with all its
// threads through that node's memory controllers only (2-socket Xeon, Q3_K experts, 44 threads: 216 us an expert
// node-local, 152 us interleaved).  Mapped, so the device reads its host pointers as it does cudaHostAlloc's.
// nullptr: one node, MAYA_GLM_NUMA=0, no host-pointer access for registered memory, or a failure.
// MAYA_GLM_ROW_HALVES=1 (Part 8 Opt 09, ported): ROW halves - each RAM-tier slot keeps its layout ([gate | up | down],
// contiguous for the device, the warm-up and the prompt path) but its pages alternate nodes: gate rows [0, n_ff/2), up
// rows [0, n_ff/2) and down rows [0, n_embd/2) on the first node, the other halves on the second.  The CPU lane then
// reads each half with that node's threads (lane_experts) - no expert byte crosses QPI.  E5-2690 v4: 22 threads on
// interleaved pages 18.6 GB/s, each socket on its own half ~15.7 GB/s at once
struct RowLayout {
    size_t stride, gu, doff, blob;   // a slot, the gate (= up) part, where down starts, the blob
};
struct RowHalves {
    const uint8_t* a;
    const uint8_t* b;
    RowLayout l;
    int n0, n1;
};
static RowHalves g_rh[32];
static std::atomic<int> g_rh_n{0};
static const RowHalves* row_halves_of(const void* p) {
    const int n = g_rh_n.load(std::memory_order_acquire);
    const uint8_t* q = (const uint8_t*) p;
    for (int i = 0; i < n; ++i)
        if (q >= g_rh[i].a && q < g_rh[i].b) return &g_rh[i];
    return nullptr;
}
// the node of the CPU this thread runs on now (-1: unknown)
static int cpu_node_now() {
#ifdef __linux__
    static const std::vector<int> node_of_cpu = [] {
        std::vector<int> t(CPU_SETSIZE, -1);
        for (int n : numa_nodes()) {
            std::string list;
            std::ifstream("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist") >> list;
            std::stringstream ss(list);
            std::string r;
            while (std::getline(ss, r, ',')) {
                const size_t d = r.find('-');
                const int a = std::atoi(r.c_str()), b = d == std::string::npos ? a : std::atoi(r.c_str() + d + 1);
#pragma unroll
                for (int c = a; c <= b && c < CPU_SETSIZE; ++c)
                    t[(size_t)c] = n;
            }
        }
        return t;
    }();
    const int c = sched_getcpu();
    return c >= 0 && c < CPU_SETSIZE ? node_of_cpu[(size_t) c] : -1;
#else
    return -1;
#endif
}

static void* numa_pinned(size_t bytes, const RowLayout* rl = nullptr) {
#ifdef __linux__
    const char* v = getenv("MAYA_GLM_NUMA");
    const auto nodes = numa_nodes();
    if ((v != nullptr && std::atoi(v) == 0) || nodes.size() < 2) return nullptr;
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (!maya::gpuport::can_register_host_memory()) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        return nullptr;
    }
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    unsigned long mask[4] = {0, 0, 0, 0};
    for (int n : nodes) mask[n / 64] |= 1ul << (n % 64);
    static const bool halves = getenv("MAYA_GLM_ROW_HALVES") != nullptr && std::atoi(getenv("MAYA_GLM_ROW_HALVES")) != 0;
    if (halves && rl != nullptr) {
        // 4 KB pages (a 2 MB page would span both halves); each range preferred on its node: a full node spills
        const size_t pg = 4096, gh = rl->gu / 2, dh = (rl->blob - rl->doff) / 2;
        const bool aligned = rl->stride % pg == 0 && rl->gu % (2 * pg) == 0 && rl->doff % pg == 0 && dh % pg == 0 &&
                             rl->doff == 2 * rl->gu && rl->blob <= rl->stride && (rl->blob - rl->doff) % 2 == 0 &&
                             bytes % rl->stride == 0;
        if (aligned) {
            const int n0 = nodes[0], n1 = nodes[1];
            const auto bind = [&](size_t off, size_t len, int node) {
                if (len == 0) return true;
                unsigned long m[4] = {0, 0, 0, 0};
                m[node / 64] = 1ul << (node % 64);
                return syscall(SYS_mbind, (char*) p + off, len, 1 /* MPOL_PREFERRED */, m, (unsigned long) (sizeof m * 8),
                               0u) == 0;
            };
            bool ok = true;
            for (size_t o = 0; ok && o < bytes; o += rl->stride)
                ok = bind(o, gh, n0) && bind(o + gh, gh, n1) && bind(o + rl->gu, gh, n0) && bind(o + rl->gu + gh, gh, n1) &&
                     bind(o + rl->doff, dh, n0) && bind(o + rl->doff + dh, rl->stride - rl->doff - dh, n1);
            if (ok) {
                madvise(p, bytes, MADV_NOHUGEPAGE);
                for (size_t o = 0; o < bytes; o += 4096) ((volatile char*) p)[o] = 0;   // placed now, by the policies
                /* DPCT1027: The call to cudaHostRegister was replaced with 0 because SYCL currently does not support registering of existing host memory for use by device. Use USM to allocate memory for use by host and device. */
                if ((dpct::err0)1 != 0) {
                    /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                    munmap(p, bytes);
                    return nullptr;
                }
                const int i = g_rh_n.load();
                if (i < 32) {
                    g_rh[i] = {(const uint8_t*) p, (const uint8_t*) p + bytes, *rl, n0, n1};
                    g_rh_n.store(i + 1, std::memory_order_release);
                }
                std::fprintf(stderr, "glm fast: CUDA%d RAM arena %.2f GB in row halves (nodes %d / %d, %zu slots)\n", dev,
                             bytes / 1073741824.0, n0, n1, bytes / rl->stride);
                static std::atomic<bool> nb_warned{false};
                if (!nb_warned.load(std::memory_order_relaxed) && maya::core::glmnuma::proc_numa_balancing_enabled() &&
                    !nb_warned.exchange(true, std::memory_order_relaxed)) {
                    std::fprintf(stderr, "glm fast: note - kernel.numa_balancing=1 is active while MAYA_GLM_ROW_HALVES=1 "
                                         "pins row halves across NUMA nodes (auto-migration can erode node-local placement; "
                                         "consider sysctl kernel.numa_balancing=0)\n");
                }
                return p;
            }
            std::fprintf(stderr, "glm fast: CUDA%d row halves: mbind refused - interleaved\n", dev);
        } else {
            std::fprintf(stderr, "glm fast: CUDA%d row halves: this layout's halves are not whole pages (stride %zu gu %zu "
                                 "doff %zu blob %zu) - interleaved\n", dev, rl->stride, rl->gu, rl->doff, rl->blob);
        }
    }
    // huge pages only while free 2 MB blocks cover the tier (/proc/buddyinfo, orders 9 and up): otherwise every 2 MB
    // fault of a MADV_HUGEPAGE region compacts memory on the spot (transparent_hugepage/defrag "madvise") and mostly
    // fails - a split's second card, pinning its tier after the first card's had taken most of the RAM and the page
    // cache the rest (0.28 GB left in 2 MB blocks), sat in the kernel for over 10 minutes at ~10 MB/s.  4 KB pages
    // reclaim the cache as they fault in (the CPU lane reads them 6-8% slower than huge ones)
    size_t huge_free = 0;
    bool huge_known = false;
    if (FILE* bf = std::fopen("/proc/buddyinfo", "r")) {
        char line[512];
        while (std::fgets(line, sizeof line, bf)) {
            const char* z = std::strstr(line, "zone");
            if (z == nullptr) continue;
            z += 4;
            while (*z == ' ') ++z;
            while (*z != ' ' && *z != '\0') ++z;   // the zone's name
            unsigned long long c[16] = {};
            int k = 0;
            char* end = nullptr;
            for (const char* q = z; k < 16; ++k, q = end) {
                c[k] = std::strtoull(q, &end, 10);
                if (end == q) break;
            }
            for (int o = 9; o < k; ++o) huge_free += (size_t) c[o] << (o + 12);
            huge_known = true;
        }
        std::fclose(bf);
    }
    if (!huge_known || huge_free >= bytes + ((size_t) 1 << 30)) madvise(p, bytes, MADV_HUGEPAGE);
    // (the registration faults the pages in, one thread: faulting them from 16 threads first started ~40 s sooner but
    // left fewer huge pages - the CPU lane read its experts 6-8% slower, 2-socket Xeon 6152)
    // fault in before registering: cudaHostRegister holds the driver lock, stalling other parts' copies
    if (syscall(SYS_mbind, p, bytes, 3 /* MPOL_INTERLEAVE */, mask, (unsigned long) (sizeof mask * 8), 0u) != 0) {
        munmap(p, bytes);
        return nullptr;
    }
    for (size_t o = 0; o < bytes; o += 4096) ((volatile char*) p)[o] = 0;
    /* DPCT1027: The call to cudaHostRegister was replaced with 0 because SYCL currently does not support registering of existing host memory for use by device. Use USM to allocate memory for use by host and device. */
    if ((dpct::err0)1 != 0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        munmap(p, bytes);
        return nullptr;
    }
    return p;
#else
    (void) bytes;
    return nullptr;
#endif
}

#ifdef _WIN32
// the NUMA node most of [p, p + bytes) physically sits on (-1 unknown).  On a 2-socket host
// a cudaHostAlloc tier lands on one side or the other as a start-to-start lottery, and the
// side it picks sets the whole run's decode: the GPU fetches every RAM-tier expert over PCIe,
// and from the far node those fetches cross the inter-socket link (#56: 0.73 ms an expert with
// the tier on the GPU's node against 0.86 on the other one, ~30% tok/s on a 2-socket Xeon +
// one V100; single- and many-thread plain reads are symmetric, so it is the DMA path).
// Windows offers no way to place a range this size (VirtualAllocExNuma honors its node only
// for fresh whole allocations - a tier larger than a node cannot have one - and committing a
// reserved range or first-touching pages follows no node), so this only makes the lottery
// visible: the log line tells which mode a start drew, and a launcher may restart on it.
static int win_arena_node(const void* p, size_t bytes) {
    using QWSE_t = BOOL (WINAPI*)(HANDLE, PVOID, DWORD);
    static QWSE_t qwse = []() -> QWSE_t {
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        return k32 ? (QWSE_t) (void*) GetProcAddress(k32, "K32QueryWorkingSetEx") : nullptr;
    }();
    if (qwse == nullptr || p == nullptr || bytes < 4096) return -1;
    const size_t pages = bytes / 4096, step = pages / 512 ? pages / 512 : 1;   // ~512 samples
    unsigned long long hits[64] = {};
    unsigned char buf[16 * 64];
    int total = 0;
    for (size_t chunk = 0; chunk * 64 * step < pages; ++chunk) {
        DWORD n = 0;
        for (size_t i = 0; i < 64 && (chunk * 64 + i) * step < pages; ++i, ++n) {
            const ULONG64 a = ((ULONG64) p) + (ULONG64) ((chunk * 64 + i) * step * 4096);
            memcpy(buf + i * 16, &a, 8);
        }
        if (n == 0 || !qwse(GetCurrentProcess(), buf, DWORD(n * 16))) break;
        for (DWORD i = 0; i < n; ++i) {
            if ((buf[i * 16 + 8] & 1) == 0) continue;   // invalid
            const int node = (int) (buf[i * 16 + 10] & 0x3f);   // Node: bits 16..21 (19H1+ layout; 22, 23: Locked, LargePage)
            if (node >= 0 && node < 64) { hits[node]++; total++; }
        }
    }
    if (total < 32) return -1;
    int best = -1;
    for (int n = 0; n < 64; ++n)
        if (best < 0 || hits[n] > hits[best]) best = n;
    return best >= 0 && hits[best] * 4 > (unsigned long long) total * 3 ? best : -1;   // 75% majority
}
#endif

int64_t glmfast::zfs_arc_reclaimable() {
#ifdef __linux__
    FILE* f = std::fopen("/proc/spl/kstat/zfs/arcstats", "r");   // (rows "name type value" after two header lines)
    if (f == nullptr) return 0;
    long long size = -1, cmin = -1;
    char line[256], name[64];
    while (std::fgets(line, sizeof line, f)) {
        int type = 0;
        long long v = 0;
        if (std::sscanf(line, "%63s %d %lld", name, &type, &v) != 3) continue;
        if (std::strcmp(name, "size") == 0) size = v;
        else if (std::strcmp(name, "c_min") == 0) cmin = v;
    }
    std::fclose(f);
    return size > 0 && cmin >= 0 && size > cmin ? (int64_t) (size - cmin) : 0;
#else
    return 0;
#endif
}

// the RAM free now: MemAvailable and ZFS's reclaimable ARC (Windows: the smaller of the free RAM and the free commit,
// which pinning is charged to); 0 when unknown
static int64_t avail_ram_now() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (int64_t) std::min(ms.ullAvailPhys, ms.ullAvailPageFile) : 0;
#else
    long long kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f))
            if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
        std::fclose(f);
    }
    return kb > 0 ? (int64_t) kb * 1024 + glmfast::zfs_arc_reclaimable() : 0;
#endif
}

// the RAM the tier leaves free for the OS, the server and the page cache (MAYA_GLM_RAM_HEADROOM_GB): 6 GB, 16 GB
// where the GPU's memory is the system's
static int64_t ram_headroom_b(bool unified) {
    double head_gb = unified ? 16.0 : 6.0;
    if (const char* h = getenv("MAYA_GLM_RAM_HEADROOM_GB")) head_gb = std::max(0.0, std::atof(h));
    return (int64_t) (head_gb * 1073741824.0);
}

static void numa_pinned_free(void* p, size_t bytes) {
#ifdef __linux__
    /* DPCT1026: The call to cudaHostUnregister was removed because SYCL currently does not support registering of existing host memory for use by device. Use USM to allocate memory for use by host and device. */
    munmap(p, bytes);
#else
    (void) p;
    (void) bytes;
#endif
}

// The RAM tier's sizing pins through these: MAYA_GLM_PIN_CAP_MB=<MB> (tests) refuses what would take the bytes they
// hold past it - a Windows pinning cap where there is none.  (The parts of a split pin one after another.)
static int64_t g_pin_held = 0;
static dpct::err0 pin_alloc(void **p, size_t bytes, unsigned flags) try {
    static const int64_t cap = getenv("MAYA_GLM_PIN_CAP_MB") ? std::atoll(getenv("MAYA_GLM_PIN_CAP_MB")) << 20 : -1;
    if (cap >= 0 && g_pin_held + (int64_t)bytes > cap) return 2;
    const dpct::err0 e =
        DPCT_CHECK_ERROR(*p = (void *)maya::gpuport::held_malloc(
                             bytes, dpct::get_in_order_queue()));
    if (e == 0) g_pin_held += (int64_t)bytes;
    return e;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
static void pin_free(void* p, size_t bytes) {
    maya::gpuport::held_free((void *) p, dpct::get_in_order_queue());
    g_pin_held -= (int64_t) bytes;
}
constexpr size_t kPinRoom = (size_t) 512 << 20;   // what a tier leaves pinnable above it (the driver's own buffers)

// How much more pins now, up to `limit` bytes: probes of 1 GB, then of 256 MB, until one is refused (freed again).
// Measured at a pinning cap's first refusal, it sizes the tier's classes from there on: the steps down (3%, then 12%)
// landed up to a step under the cap, and the slots left under it held experts the disk then served (a Windows PC with
// 128 GB: the tier 2.5 GB under its cap, 6-13 disk reads a token instead of 0.5-1, decode 11-18 tok/s instead of
// 18-23 - #129).  Windows with an NVIDIA card: no further than the process's pinning budget left (glmfast::
// pin_probe_limit) - the cap the refusal would find, without the refusal that left a device unusable (#1366)
static int64_t pin_room(int64_t limit, int device) try {
    uint64_t budget = 0, usage = 0;
    const bool have = glm_pin_budget(device, budget, usage);
    limit = glmfast::pin_probe_limit(limit, have, budget, usage);
    std::vector<std::pair<void*, size_t>> probes;
    int64_t got = 0;
    for (const size_t probe : {(size_t) 1 << 30, (size_t) 256 << 20})
        for (void* q = nullptr; got + (int64_t) probe <= limit; q = nullptr) {
            /* DPCT1048: The original value cudaHostAllocDefault is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
            if (pin_alloc(&q, probe, 0) != 0) {
                /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                break;
            }
            probes.push_back({q, probe});
            got += (int64_t) probe;
        }
    for (const auto& [q, bytes] : probes) pin_free(q, bytes);
    return got;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// a start-time upload of pageable host data through a pinned buffer of ours (the disk staging): a pageable copy needs
// pinned buffers of the driver's own, and with the RAM tiers just under a pinning cap (Windows) the warmed tables'
// upload found none and stopped the start (#105).  No staging: the plain copy
static dpct::err0 upload_staged(uint8_t *stage, size_t stage_bytes, void *dst,
                                const void *src, size_t bytes) try {
    if (stage == nullptr || stage_bytes == 0) return DPCT_CHECK_ERROR(
        dpct::get_in_order_queue().memcpy(dst, src, bytes).wait());
    dpct::err0 e = 0;
    for (size_t o = 0; e == 0 && o < bytes; o += stage_bytes) {
        const size_t len = std::min(stage_bytes, bytes - o);
        std::memcpy(stage, (const uint8_t*) src + o, len);
        e = DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                 .memcpy((uint8_t *)dst + o, stage, len)
                                 .wait());
    }
    return e;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

namespace glmfast {

// [off, off + len) of a shard into dst: O_DIRECT through an aligned per-thread bounce buffer when the shard has a
// direct fd (no page cache), a buffered pread otherwise, the mapping as the last resort
void read_slice(const Glm5Model::Shard& sh, uint64_t off, size_t len, uint8_t* dst) {
#ifndef _WIN32
    if (sh.fd_direct >= 0) {
        // freed when its thread ends
        struct Bounce {
            uint8_t* p = nullptr;
            size_t cap = 0;
            ~Bounce() { std::free(p); }
        };
        static thread_local Bounce bb;
        uint8_t*& bounce = bb.p;
        size_t& cap = bb.cap;
        const uint64_t a0 = off & ~(uint64_t) 4095, a1 = (off + len + 4095) & ~(uint64_t) 4095;
        const size_t need = (size_t) (a1 - a0);
        if (cap < need) {
            std::free(bounce);
            bounce = (uint8_t*) std::aligned_alloc(4096, need);
            cap = bounce ? need : 0;
        }
        if (bounce != nullptr) {
            size_t got = 0;
            while (got < need) {
                const ssize_t r = pread(sh.fd_direct, bounce + got, need - got, (off_t) (a0 + got));
                if (r <= 0) break;   // EOF: the last aligned read is short where the file ends
                got += (size_t) r;
            }
            if (got >= (size_t) (off - a0) + len) {
                std::memcpy(dst, bounce + (off - a0), len);
                return;
            }
        }
    }
    size_t done = 0;
    while (done < len) {
        const ssize_t r = pread(sh.fd, dst + done, len - done, (off_t) (off + done));
        if (r <= 0) {
            if (sh.base == nullptr) {   // the views went after the load (pack_release_views): nothing to fall back to
                std::fprintf(stderr, "glm fast: an expert read of %s failed - MAYA_GLM_KEEP_MAP=1 keeps the mapping "
                                     "to fall back to\n", sh.path.c_str());
                std::abort();
            }
            std::memcpy(dst + done, sh.base + off + done, len - done);
            return;
        }
        done += (size_t) r;
    }
#else
    // Windows: the unbuffered handle the same way (sector-aligned offset, size and buffer), the mapping otherwise.
    // The handle is overlapped (reads from many threads run at once): each read waits on this thread's own event
    if (sh.h_direct != nullptr) {
        // freed and closed when its thread ends
        struct Bounce {
            uint8_t* p = nullptr;
            size_t cap = 0;
            HANDLE ev = CreateEventA(nullptr, TRUE, FALSE, nullptr);
            ~Bounce() {
                _aligned_free(p);
                if (ev != nullptr) CloseHandle(ev);
            }
        };
        static thread_local Bounce bb;
        uint8_t*& bounce = bb.p;
        size_t& cap = bb.cap;
        const HANDLE done_ev = bb.ev;
        const uint64_t a0 = off & ~(uint64_t) 4095, a1 = (off + len + 4095) & ~(uint64_t) 4095;
        const size_t need = (size_t) (a1 - a0);
        if (cap < need) {
            _aligned_free(bounce);
            bounce = (uint8_t*) _aligned_malloc(need, 4096);
            cap = bounce ? need : 0;
        }
        if (bounce != nullptr && done_ev != nullptr) {
            size_t got = 0;
            while (got < need) {
                OVERLAPPED ov{};
                const uint64_t at = a0 + got;
                ov.Offset = (DWORD) at;
                ov.OffsetHigh = (DWORD) (at >> 32);
                ov.hEvent = done_ev;
                const DWORD want = (DWORD) std::min<size_t>(need - got, (size_t) 1 << 30);
                DWORD r = 0;
                if (!ReadFile((HANDLE) sh.h_direct, bounce + got, want, nullptr, &ov) &&
                    GetLastError() != ERROR_IO_PENDING) break;   // EOF: the last aligned read is short
                if (!GetOverlappedResult((HANDLE) sh.h_direct, &ov, &r, TRUE) || r == 0) break;
                got += (size_t) r;
            }
            if (got >= (size_t) (off - a0) + len) {
                std::memcpy(dst, bounce + (off - a0), len);
                return;
            }
        }
    }
    if (sh.base == nullptr) {   // the views went after the load (pack_release_views): nothing to fall back to
        std::fprintf(stderr, "glm fast: an expert read of %s failed (error %lu) - MAYA_GLM_KEEP_MAP=1 keeps the "
                             "mapping to fall back to\n", sh.path.c_str(), (unsigned long) GetLastError());
        std::abort();
    }
    std::memcpy(dst, sh.base + off, len);
#endif
}

}  // namespace glmfast

using glmfast::read_slice;

static float* fa_take(uint8_t*& at, size_t floats) {
    float* p = (float*) at;
    at += (floats * sizeof(float) + 255u) & ~(size_t) 255u;
    return p;
}
static void* fa_take_b(uint8_t*& at, size_t bytes) {
    void* p = at;
    at += (bytes + 255u) & ~(size_t) 255u;
    return p;
}

namespace {
void cpu_win_alloc(Glm5Model::FastState* F, const Glm5Geometry& g, bool exl3);   // (after X3Rows)
}  // namespace

bool Glm5Model::fast_setup(std::string &err) try {
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    auto* F = new FastState();
    fast_ = F;
    // Not on Windows: there an APU's GPU memory is a fixed carve-out (AMD's Variable Graphics Memory, or the BIOS)
    // that Windows does not count as RAM, so it is sized like a discrete card - the pool from what the runtime reports
    // free, the RAM tier from the free RAM and commit (below).  On Linux an integrated device's memory IS the system's
    // (Ryzen AI Max APUs, and GB10 / Grace on CUDA): the pool is sized from the RAM that is actually available.
#if !defined(_WIN32)
    int integrated = 0;
    if (DPCT_CHECK_ERROR(integrated =
                             dpct::get_device(dev_).get_integrated()) == 0)
        F->unified_memory = integrated != 0;
    else
        /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
        0;
#endif
    const Glm5Geometry& g = g_;
    if (const char* why = g.n_expert > 0 ? gf::moe_limits_error(g.n_embd, g.n_exp_used, g.n_expert) : nullptr) {
        err = std::string("glm fast: ") + why;   // B2.1: the routing ring's limits, refused up front
        return false;
    }
    F->timing = getenv("MAYA_GLM_TIMING") != nullptr;
    F->prof_on = getenv("MAYA_GLM_PROF") != nullptr;
    if (F->prof_on) F->pskip = (uint64_t) std::max(0, std::atoi(getenv("MAYA_GLM_PROF")));
    if (const char* pn = getenv("MAYA_GLM_PREFETCH_N")) {
        F->max_pf = std::max(0, std::min(gf::kSpares - 1, std::atoi(pn)));
        if (F->max_pf > 0 && getenv("MAYA_GLM_PF_CE") != nullptr && std::atoi(getenv("MAYA_GLM_PF_CE")) != 0) {
            int lo = 0, hi = 0;
            /* DPCT1026: The call to cudaDeviceGetStreamPriorityRange was removed because SYCL currently does not support get queue priority range. */
            /* DPCT1025: The SYCL queue is created ignoring the flag and priority options. */
            if (DPCT_CHECK_ERROR(
                    F->pfce_stream =
                        dpct::get_current_device().create_queue(true)) == 0 &&
                DPCT_CHECK_ERROR(
                    F->pf_flag_d = (unsigned int *)sycl::malloc_device(
                        64, dpct::get_in_order_queue())) == 0 &&
                /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
                DPCT_CHECK_ERROR(
                    F->pfce_seq_h = sycl::malloc_host<unsigned int>(
                        gf::kRingSize, dpct::get_in_order_queue())) == 0) {
                dpct::get_in_order_queue().memset(F->pf_flag_d, 0, 64).wait();
                F->pf_ce = true;
                std::fprintf(stderr, "glm fast: CUDA%d prefetch copies on a copy engine (MAYA_GLM_PF_CE)\n", dev_);
            } else {
                /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                std::fprintf(stderr,
                             "glm fast: CUDA%d MAYA_GLM_PF_CE: buffers did not "
                             "allocate - the SM copy\n",
                             dev_);
            }
        }
        // said at start: the prefetch's settings are read once and nothing else shows them (#6)
        if (F->max_pf > 0) {
            const char* at = getenv("MAYA_GLM_PREFETCH_AT");
            const char* bl = getenv("MAYA_GLM_PREFETCH_BLOCKS");
            const char* rk = getenv("MAYA_GLM_PREFETCH_RANK");
            std::fprintf(stderr, "glm fast: CUDA%d prefetch on: up to %d of the next layer's predicted experts a layer%s, "
                                 "the copy at %s, %s blocks, %s\n", dev_, F->max_pf,
                         std::atoi(pn) > F->max_pf ? " (MAYA_GLM_PREFETCH_N is at most 2)" : "",
                         at != nullptr && (std::strcmp(at, "fetch") == 0 || std::strcmp(at, "cpu") == 0) ? at : "route",
                         bl != nullptr ? bl : "half the SMs'",
                         rk != nullptr ? (std::string("prediction ranks 1-") + rk).c_str() : "any prediction rank");
        }
    }
    // RAM-resident mode (--glm-ram-resident / MAYA_GLM_RAM_RESIDENT=1): the RAM tier's per-class cap grows by
    // ram_slack slots per MoE layer so it holds EVERY expert VRAM does not; nothing is ever dropped to disk and the
    // start fails when the tier cannot hold them all - the disk is the pack's home, never a read source at runtime
    F->ram_resident = getenv("MAYA_GLM_RAM_RESIDENT") != nullptr && std::atoi(getenv("MAYA_GLM_RAM_RESIDENT")) != 0;
    if (const char* rs = getenv("MAYA_GLM_RAM_SLACK")) F->ram_slack = std::max(0, std::atoi(rs));
    else if (F->ram_resident) F->ram_slack = 16;
    /* DPCT1025: The SYCL queue is created ignoring the flag and priority options. */
    if (DPCT_CHECK_ERROR(
            F->cs = dpct::get_current_device().create_queue(true)) != 0 ||
        /* DPCT1025: The SYCL queue is created ignoring the flag and priority options. */
        DPCT_CHECK_ERROR(
            F->copy = dpct::get_current_device().create_queue(true)) != 0 ||
        /* DPCT1025: The SYCL queue is created ignoring the flag and priority options. */
        DPCT_CHECK_ERROR(
            F->ps = dpct::get_current_device().create_queue(true)) != 0 ||
        DPCT_CHECK_ERROR(F->ev_hop = new sycl::event()) != 0 ||
        DPCT_CHECK_ERROR(F->ev_pred = new sycl::event()) != 0 ||
        DPCT_CHECK_ERROR(F->ev_pf = new sycl::event()) != 0 ||
        DPCT_CHECK_ERROR(F->ev_pf_prev = new sycl::event()) != 0 ||
        DPCT_CHECK_ERROR(F->ev_done = new sycl::event()) != 0) {
        err = "glm fast: streams/events did not create";
        return false;
    }
    // an EXL3 pack: its kernels' scratch on the compute stream now (a graph capture cannot allocate it)
    if (exl3_ && !maya::kernels::exl3::prepare(F->cs)) {
        err = "glm fast: the EXL3 scratch did not allocate";
        return false;
    }

    // ---- the weights, resolved once
    const int NL = g.n_layers + 1;   // every per-layer table: the trunk + the NextN block's slot
    F->L.assign((size_t) NL, FastState::Layer{});
    std::string missing;
    for (int il = l0_; il < lt_; ++il) {
        if (g.arch == GlmArch::GlmDsa) { fast_bind_dsa(il, missing); continue; }   // glm-dsa B2.4
        const bool is_mtp = il == mtp_il_;
        auto& Ly = F->L[(size_t) il];
        const std::string P = "blk." + std::to_string(il) + ".";
        const auto f32 = [&](const char* n) -> const float* {
            auto it = w_.find(P + n);
            if (it == w_.end()) { missing += P + n + " (f32) "; return nullptr; }
            return it->second;
        };
        const auto b16 = [&](const char* n) -> const uint16_t* {
            auto it = w16_.find(P + n);
            if (it == w16_.end()) { missing += P + n + " (bf16) "; return nullptr; }
            return it->second;
        };
        const auto q = [&](const char* n) -> WSlot {
            auto it = ws_map_.find(P + n);
            if (it == ws_map_.end() || it->second.type == 0 ||
                !(g.arch == GlmArch::GlmDsa ? gf::mv_supported_ext(it->second.type) : gf::mv_supported(it->second.type))) {
                missing += P + n + " (quant) ";
                return WSlot{};
            }
            return it->second;
        };
        // a projection a GGUF keeps unquantized (BF16 - e.g. attn_kv_a_mqa in some community GGUFs) where Maya's
        // quants quantize it: the BF16 copy; the jobs that take these pass the float activation as well
        const auto q_or_b16 = [&](const char* n, int64_t n_in, int64_t n_out) -> WSlot {
            const auto it = ws_map_.find(P + n);
            if (it == ws_map_.end() || it->second.type == 0) {
                const auto b = w16_.find(P + n);
                if (b != w16_.end()) return WSlot{nullptr, gf::kTypeBF16, b->second, n_in, n_out};
            }
            return q(n);
        };
        Ly.recr = is_mtp ? false : g.is_recr(il);
        Ly.moe = il >= g.dense_lead;
        Ly.mtp = is_mtp;
        // the FFN width: the model's, or this tensor-parallel member's slice of the layer (glm_tp.cu)
        Ly.ff = g.n_ff_exp;
        Ly.ffd = g.n_ff_dense;
        Ly.f0 = 0;
        if (tp_on() && il < (int) tp_.f0.size()) {
            Ly.f0 = tp_.f0[(size_t) il];
            (Ly.moe ? Ly.ff : Ly.ffd) = tp_.f1[(size_t) il] - tp_.f0[(size_t) il];
        }
        if (is_mtp) {
            // no hyper-connections: eh_proj in, plain residuals, the shared head's norm out
            Ly.eh = q("nextn.eh_proj.weight");
            Ly.enorm = f32("nextn.enorm.weight");
            Ly.hnorm = f32("nextn.hnorm.weight");
            Ly.shnorm = f32("nextn.shared_head_norm.weight");
        } else {
            Ly.hc_attn_fn = b16("hc_attn_fn.weight");
            Ly.hc_ffn_fn = b16("hc_ffn_fn.weight");
            Ly.hc_attn_scale = f32("hc_attn_scale.weight");
            Ly.hc_attn_base = f32("hc_attn_base.weight");
            Ly.hc_ffn_scale = f32("hc_ffn_scale.weight");
            Ly.hc_ffn_base = f32("hc_ffn_base.weight");
        }
        Ly.attn_norm = f32("attn_norm.weight");
        Ly.ffn_norm = f32("ffn_norm.weight");
        if (Ly.recr) {
            Ly.q = q("attn_q.weight");
            Ly.k = q("attn_k.weight");
            Ly.v = q("attn_v.weight");
            Ly.f_a = b16("ssm_f_a.weight");
            Ly.g_a = b16("ssm_g_a.weight");
            Ly.f_b = b16("ssm_f_b.weight");
            Ly.g_b = b16("ssm_g_b.weight");
            Ly.beta = b16("ssm_beta.weight");
            Ly.conv[0] = f32("ssm_conv1d_q.weight");
            Ly.conv[1] = f32("ssm_conv1d_k.weight");
            Ly.conv[2] = f32("ssm_conv1d_v.weight");
            Ly.dt_bias = f32("ssm_dt.bias");
            Ly.ssm_a = f32("ssm_a");
            Ly.ssm_norm = f32("ssm_norm.weight");
        } else {
            Ly.q_a = q_or_b16("attn_q_a.weight", g.n_embd, g.q_lora);
            Ly.q_b = q("attn_q_b.weight");
            Ly.kv_a = q_or_b16("attn_kv_a_mqa.weight", g.n_embd, g.kv_lora);
            Ly.q_a_norm = f32("attn_q_a_norm.weight");
            Ly.kv_a_norm = f32("attn_kv_a_norm.weight");
            Ly.k_norm_w = f32("indexer.k_norm.weight");
            Ly.k_norm_b = f32("indexer.k_norm.bias");
            Ly.ape = f32("indexer_compressor_ape.weight");
            Ly.idx_k = b16("indexer.attn_k.weight");
            Ly.idx_gate = b16("indexer_compressor_gate.weight");
            if (const auto xi = ws_map_.find(P + "indexer.attn_q_b.weight");
                xi != ws_map_.end() && xi->second.type == maya::kernels::exl3::kTypeEXL3)
                Ly.idx_q_b_x = xi->second;   // an EXL3 pack quantizes it
            else
                Ly.idx_q_b = b16("indexer.attn_q_b.weight");
            Ly.idx_proj = b16("indexer.proj.weight");
            Ly.k_b = b16("attn_k_b.weight");
            Ly.v_b = b16("attn_v_b.weight");
        }
        Ly.out = q("attn_output.weight");
        if (Ly.moe) {
            Ly.router = b16("ffn_gate_inp.weight");
            Ly.router_w = Ly.router;   // glm-dsa B2.4: the router jobs take their type from the slot (BF16 here)
            Ly.router_bias = f32("exp_probs_b.bias");
            Ly.sh_gate = q("ffn_gate_shexp.weight");
            Ly.sh_up = q("ffn_up_shexp.weight");
            Ly.sh_down = q("ffn_down_shexp.weight");
            const auto& nl = pack_layers_[(size_t) il];
            if (nl.layer < 0) {
                missing += P + "native experts ";
            } else if (nl.x_cb >= 0) {
                // EXL3: the blob is [gate | up | down], a part [trellis | suh | svh]
                Ly.exl3 = true;
                Ly.gu_type = Ly.d_type = maya::kernels::exl3::kTypeEXL3;
                Ly.gu_bytes = nl.x_part(0);
                Ly.dn_bytes = nl.x_part(2);
                Ly.down_off = 2 * Ly.gu_bytes;
                Ly.blob = 2 * Ly.gu_bytes + Ly.dn_bytes;
                Ly.xl.cb = nl.x_cb;
                for (int r = 0; r < 3; ++r) {
                    const size_t base = r == 0 ? 0 : r == 1 ? Ly.gu_bytes : Ly.down_off;
                    Ly.xl.trellis[r] = base;
                    Ly.xl.suh[r] = base + nl.x_piece(r, 0);
                    Ly.xl.svh[r] = base + nl.x_piece(r, 0) + nl.x_piece(r, 1);
                    Ly.xl.k2[r] = nl.x_k2[r];
                }
            } else {
                Ly.gu_type = nl.fmt.gu_type;
                Ly.d_type = nl.fmt.d_type;
                Ly.gu_bytes = (size_t) nl.fmt.gu_row * (size_t) Ly.ff;
                Ly.d_row = Ly.ff == g.n_ff_exp ? nl.fmt.d_row : gf::row_bytes(Ly.d_type, Ly.ff);
                Ly.dn_bytes = Ly.d_row * (size_t) g.n_embd;
                Ly.down_off = 2 * Ly.gu_bytes;
                Ly.blob = 2 * Ly.gu_bytes + Ly.dn_bytes;
                Ly.src_gu = (size_t) nl.fmt.gu_row * (size_t) g.n_ff_exp;
                Ly.src_d_row = nl.fmt.d_row;
                Ly.src_dn = (size_t) nl.fmt.d_row * (size_t) g.n_embd;
                if (!gf::moe_supported(Ly.gu_type) || !gf::moe_supported(Ly.d_type) ||
                    gf::row_bytes(Ly.gu_type, g.n_embd) != nl.fmt.gu_row ||
                    gf::row_bytes(Ly.d_type, g.n_ff_exp) != nl.fmt.d_row)
                    missing += P + "expert types " + std::to_string(Ly.gu_type) + "/" + std::to_string(Ly.d_type) + " ";
            }
        } else {
            Ly.ffn_gate = q("ffn_gate.weight");
            Ly.ffn_up = q("ffn_up.weight");
            Ly.ffn_down = q("ffn_down.weight");
        }
    }
    // every bound layer has the FFN width its launches are sized from (both loaders set Layer::ff / ffd; a loader
    // that leaves them at 0 would fail every request with refused launches - #1200); a tensor-parallel slice is its own
    for (int il = l0_; il < lt_ && !tp_on(); ++il)
        if (const auto& Ly = F->L[(size_t) il]; (Ly.moe ? Ly.ff : Ly.ffd) <= 0)
            missing += "blk." + std::to_string(il) + " FFN width (not set by the loader) ";
    if (!missing.empty()) {
        err = "glm fast: unresolved weights: " + missing.substr(0, 600);
        return false;
    }

    // ---- the activation arena
    const int64_t E = g.n_embd, DI = g.d_inner(), FF = g.n_ff_exp * g.n_shared;
    const int64_t max_pools = std::max<int64_t>(1, max_ctx_ / g.idx_kpool);
    const size_t q8 = 36;   // bytes per q8_1 block
    size_t need = 0;
    {
        // generous upper bound, carved below
        need = (size_t) (4 * E + 64 + 32 * 26 + 128 + 6 * DI + 4 * 128 + 2 * DI + 2 * g.q_lora + 2 * g.kv_lora +
                         4 * g.idx_key + 64 + (int64_t) g.n_head * g.qk_nope + (int64_t) g.idx_heads * g.idx_key +
                         max_pools + g.n_sel_max() + 2 * g.n_expert + 2 * FF + 2 * g.n_ff_dense + 2 * E + 64) *
                   sizeof(float);
        need += (size_t) (E + DI + g.q_lora + (int64_t) g.n_head * g.v_head + FF + 8 * g.n_ff_exp + g.n_ff_dense + E) /
                32 * q8;
        need += 64 * 256 + (size_t) (2 * NL * g.n_expert + NL * gf::kSpares) * sizeof(unsigned long long) +
                8 * 16 + (size_t) (g.arch == GlmArch::GlmDsa ? gf::kMaxEmbd : 4096) * 4 + 4 * 256 + (size_t) g.n_expert * 4 + 256 + 4 * 256;
        need += (size_t) gf::kAhead * g.n_expert * sizeof(float) + 256 + (size_t) E * sizeof(float) + 256;
        need += (size_t) g.n_sel_max() * sizeof(int) + 256;   // slot_cells
    }
    if (DPCT_CHECK_ERROR(F->arena = (void *)sycl::malloc_device(
                             need, dpct::get_in_order_queue())) != 0) {
        err = "glm fast: the activation arena did not allocate";
        return false;
    }
    dpct::get_in_order_queue().memset(F->arena, 0, need).wait();
    glmd::graph_generation_bump("moe activation arena");   // glm-dsa B15.6
    F->arena_bytes = need;
    uint8_t* at = (uint8_t*) F->arena;
    F->x = fa_take(at, E);
    F->mixer = fa_take(at, E);
    F->ffn = fa_take(at, E);
    F->pre = fa_take(at, 8);
    F->post = fa_take(at, 8);
    F->comb = fa_take(at, 16);
    F->part = fa_take(at, (size_t) (4 * E / 512) * 26 + 64);   // 25 partials per block + the norm's per-block sums
    F->counter = (unsigned int*) fa_take_b(at, 64);
    F->xq = fa_take_b(at, (size_t) E / 32 * q8);
    for (int i = 0; i < 3; ++i) F->proj[i] = fa_take(at, DI);
    for (int i = 0; i < 3; ++i) F->conv[i] = fa_take(at, DI);
    F->fa = fa_take(at, g.kda_head_dim);
    F->ga = fa_take(at, g.kda_head_dim);
    F->beta = fa_take(at, g.n_head);
    F->g1 = fa_take(at, DI);
    F->g2 = fa_take(at, DI);
    F->gated_q = fa_take_b(at, (size_t) DI / 32 * q8);
    F->qr_raw = fa_take(at, g.q_lora);
    F->qr = fa_take(at, g.q_lora);
    F->qr_q = fa_take_b(at, (size_t) g.q_lora / 32 * q8);
    F->kv_raw = fa_take(at, g.kv_lora);
    F->ik_raw = fa_take(at, g.idx_key);
    F->ig_raw = fa_take(at, g.idx_key);
    F->iw = fa_take(at, g.idx_heads);
    F->q = fa_take(at, (size_t) g.n_head * g.qk_nope);
    F->iq = fa_take(at, (size_t) g.idx_heads * g.idx_key);
    F->score = fa_take(at, (size_t) max_pools);
    F->cells = (int*) fa_take(at, (size_t) g.n_sel_max());
    F->slot_cells = (int*) fa_take(at, (size_t) g.n_sel_max());
    F->attn_q = fa_take_b(at, (size_t) g.n_head * g.v_head / 32 * q8);
    F->rlog = fa_take(at, g.n_expert);
    F->plog = fa_take(at, g.n_expert);
    F->alog = fa_take(at, (size_t) gf::kAhead * g.n_expert);
    F->sh_out = fa_take(at, E);
    F->sh_g = fa_take(at, FF);
    F->sh_u = fa_take(at, FF);
    F->sh_hq = fa_take_b(at, (size_t) FF / 32 * q8);
    F->hq = fa_take_b(at, (size_t) 8 * g.n_ff_exp / 32 * q8);
    F->dg = fa_take(at, g.n_ff_dense);
    F->du = fa_take(at, g.n_ff_dense);
    F->dhq = fa_take_b(at, (size_t) g.n_ff_dense / 32 * q8);
    F->head_x = fa_take(at, E);
    F->head_xq = fa_take_b(at, (size_t) E / 32 * q8);
    F->emb = fa_take(at, E);
    F->tok = (int*) fa_take_b(at, 64);
    F->n_keys = NL * g.n_expert;
    F->tab = (unsigned long long*) fa_take_b(
        at, (size_t) (2 * F->n_keys + NL * gf::kSpares) * sizeof(unsigned long long));
    F->md.tab = F->tab;
    F->md.n_keys = F->n_keys;
    const int scr_slots = gf::win_scratch_slots();
    F->md.scratch = (unsigned long long*) fa_take_b(at, (size_t) scr_slots * sizeof(unsigned long long));
    F->md.fetch_src = (unsigned long long*) fa_take_b(at, 8 * sizeof(unsigned long long));
    for (int b2 = 0; b2 < 2; ++b2) {
        F->pf_buf[b2] = (unsigned long long*) fa_take_b(at, 16 * sizeof(unsigned long long));
        F->pf_n_buf[b2] = (int*) fa_take_b(at, 64);
    }
    F->md.plan_ptr = (unsigned long long*) fa_take_b(at, 8 * sizeof(unsigned long long));
    F->md.plan_w = fa_take(at, 8);
    F->md.plan_id = (int*) fa_take(at, 8);
    F->md.seq = (unsigned int*) fa_take_b(at, 64);
    F->md.wait_seq = (unsigned int*) fa_take_b(at, 64);
    F->md.cpu_part = fa_take(at, E);
    F->md.cpu_flag = (int*) fa_take_b(at, 64);
    if ((size_t) (at - (uint8_t*) F->arena) > need) {
        err = "glm fast: the activation arena overflowed its estimate";
        return false;
    }
    if (g.arch == GlmArch::GlmDsa && !fast_dsa_arena(err)) return false;   // glm-dsa B2.4
    if (mtp_il_ >= 0) {
        if (DPCT_CHECK_ERROR(
                F->mtp_h = sycl::malloc_device<float>(
                    (size_t)g.n_embd, dpct::get_in_order_queue())) != 0 ||
            DPCT_CHECK_ERROR(F->mtp_catq = (void *)sycl::malloc_device(
                                 (size_t)2 * g.n_embd / 32 * 36,
                                 dpct::get_in_order_queue())) != 0 ||
            DPCT_CHECK_ERROR(
                F->mtp_logits = sycl::malloc_device<float>(
                    (size_t)g.n_vocab, dpct::get_in_order_queue())) != 0 ||
            DPCT_CHECK_ERROR(F->mtp_tok = (int *)sycl::malloc_device(
                                 64, dpct::get_in_order_queue())) != 0 ||
            /* DPCT1048: The original value cudaHostAllocDefault is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
            DPCT_CHECK_ERROR(F->mtp_tok_h = (int *)sycl::malloc_host(
                                 64, dpct::get_in_order_queue())) != 0 ||
            DPCT_CHECK_ERROR(F->ev_mtp = new sycl::event()) != 0) {
            err = "glm fast: the NextN block's buffers did not allocate";
            return false;
        }
        glmd::graph_generation_bump("NextN rows");   // glm-dsa B15.6
    }

    // ---- host-mapped routing ring + response, pinned staging for the embedding / hop / token
    // The ring: CUDA keeps kRingSize entries of sizeof(MoeRequest) (x kMaxEmbd floats wide); HIP sizes it from the model
    // (gf::ring_entries_for / ring_stride_for): GLM-5.3-Flash 64 entries of 4096 floats, glm-dsa 128 of 6144 - a decode
    // round's routes (every layer once + a verify window's drafts) fit as before, the host-mapped footprint 1 / 3 MB
    // instead of 8.4 MB (on the gfx1151 APU the big ring cost the Flash drafting decode ~0.8 %)
#if defined(MAYA_USE_HIP)
    F->md.ring_n = gf::ring_entries_for(NL + kWinMax);
    F->md.ring_stride = gf::ring_stride_for(g.n_embd);
#else
    F->md.ring_n = (unsigned int) gf::kRingSize;
    F->md.ring_stride = (unsigned int) sizeof(gf::MoeRequest);
#endif
    const size_t ring_bytes = (size_t) F->md.ring_n * F->md.ring_stride;
    void* hp = nullptr;
    /* DPCT1048: The original value cudaHostAllocMapped is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
    if (DPCT_CHECK_ERROR(
            hp = (void *)sycl::malloc_host(ring_bytes + sizeof(int),
                                           dpct::get_in_order_queue())) != 0) {
        err = "glm fast: the routing ring did not allocate";
        return false;
    }
    std::memset(hp, 0, ring_bytes + sizeof(int));
    F->ring_h = (gf::MoeRequest*) hp;
    void* dp = nullptr;
    dp = (void *)hp;
    F->md.ring = dp;
    F->route_error_h = (volatile int*) ((char*) hp + ring_bytes);
    F->md.route_error = (volatile int*) ((char*) dp + ring_bytes);
    if (DPCT_CHECK_ERROR(F->md.route_err_d = (int *)sycl::malloc_device(
                             64, dpct::get_in_order_queue())) != 0 ||
        DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                             .memset(F->md.route_err_d, 0, 64)
                             .wait()) != 0) {
        err = "glm fast: the route error flag did not allocate";
        return false;
    }
    /* DPCT1048: The original value cudaHostAllocMapped is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
    if (DPCT_CHECK_ERROR(
            hp = (void *)sycl::malloc_host(sizeof(gf::MoeResponse),
                                           dpct::get_in_order_queue())) != 0) {
        err = "glm fast: the routing response did not allocate";
        return false;
    }
    std::memset(hp, 0, sizeof(gf::MoeResponse));
    F->resp_h = (gf::MoeResponse*) hp;
    dp = (void *)hp;
    F->md.resp = dp;
    // the stall report's view of the device's given-up waits (#860); without it the waits only stay unreported
    /* DPCT1048: The original value cudaHostAllocMapped is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
    if (DPCT_CHECK_ERROR(F->wait_diag_h = sycl::malloc_host<unsigned int>(
                             8, dpct::get_in_order_queue())) == 0) {
        std::memset(F->wait_diag_h, 0, 8 * sizeof(unsigned int));
        void* wd = nullptr;
        if (DPCT_CHECK_ERROR(wd = (void *)F->wait_diag_h) == 0)
            F->md.wait_diag = (unsigned int *)wd;
    } else {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        F->wait_diag_h = nullptr;
    }
    /* DPCT1048: The original value cudaHostAllocDefault is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
    if (DPCT_CHECK_ERROR(F->emb_h = sycl::malloc_host<float>(
                             (size_t)E, dpct::get_in_order_queue())) != 0 ||
        /* DPCT1048: The original value cudaHostAllocDefault is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        DPCT_CHECK_ERROR(
            F->hop_h = (float *)sycl::malloc_host(
                glmres::res_hop_bytes(g), dpct::get_in_order_queue())) != 0 ||
        /* DPCT1048: The original value cudaHostAllocDefault is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        DPCT_CHECK_ERROR(F->tok_h = (int *)sycl::malloc_host(
                             64, dpct::get_in_order_queue())) != 0) {
        err = "glm fast: pinned staging did not allocate";
        return false;
    }

    // a DFlash drafter: the verify window's buffers and the recurrent-state backup before the pool takes the VRAM
    // (what they and the MTP decode's below take, measured for the VRAM report)
    size_t win_free0 = 0, win_total = 0;
    /* DPCT1106: 'cudaMemGetInfo' was migrated with the Intel extensions for device information which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    dpct::get_current_device().get_memory_info(win_free0, win_total);
    if (dflash_on_ && !win_reserve(err)) return false;
    // the pipelined MTP decode over a split (MAYA_GLM_SPEC_WIN, decode_spec_pipe in glm_mtp.cu): every part gets
    // the verify window's buffers and its own recurrent-state backup (the window commits restore/replay per part),
    // and the NextN block's part also the cache rows' buffers and the draft head; all before the pool takes the card
    if (!dflash_on_ && g_.nextn > 0) {
        if (spec_win_mode() != 0) {
            if (!win_reserve(err) || !spec_kda_reserve(err)) return false;
            if (mtp_il_ >= 0 && l1_ == g_.n_layers) {
                if (!mtp_cache_setup(err)) return false;
                mtp_draft_setup(true);   // (the chain's token_embd only where the room allows; else step by step)
            }
        }
    }
    // the one-GPU MTP decode (glm_mtp.cu; load_pack loaded the NextN block for it): the same window, the NextN cache
    // fill's rows, the draft head and the chain's token_embd - before the pool too; without them, token by token
    const bool mtp_want = mtp_decode_wanted(dev_, n_parts_, g_.arch == GlmArch::GlmDsa, auto_helper_dev_ >= 0);
#if defined(MAYA_USE_HIP)
    const bool hip_split_match_slots = auto_helper_dev_ >= 0 && n_parts_ == 1 && l0_ == 0 && !dflash_on_ &&
                                       seq_count() == 1 && g_.arch != GlmArch::GlmDsa;
#else
    constexpr bool hip_split_match_slots = false;
#endif
    if (mtp_il_ >= 0 && split_next_ == nullptr && l0_ == 0 && !dflash_on_ && (mtp_want || hip_split_match_slots)) {
        std::string werr;
        if (win_reserve(werr) && mtp_cache_setup(werr)) {
            if (mtp_want) mtp_dec_ = true;
            mtp_draft_setup();
        } else {
            std::fprintf(stderr, "glm mtp: CUDA%d %s - decoding token by token\n", dev_, werr.c_str());
        }
    }
    // several conversations drafting with the NextN block (MAYA_GLM_MULTI_MTP, glm_mtp_rows.cu): the commit's replay
    // scratch on every part; on the part with the block, its cache rows' buffers and the draft head's rows - the
    // drafts are fed from the host (no token_embd on the device) - before the pool too
    if (multi_mtp_setting() > 0 && !dflash_on_) {
        if (!mtpw_setup(err)) return false;
        if (mtp_il_ >= 0 && !mtp_dec_) {
            if (!mtp_cache_setup(err)) return false;
            // the draft vocabulary's rows are gathered from a GGUF-typed head; an EXL3 head drafts over all of it
            if (ws_map_.at("output.weight").type < (int) GGML_TYPE_COUNT) mtp_draft_setup(false);
        }
    }
    // (the draft vocabulary's rows for the speculative decode on a split of 3+ GPUs, or 2 GPUs with
    // MAYA_GLM_SPEC_DRAFT_VOCAB=1; a two-GPU split otherwise drafts over the whole head, as up to v1.1.51 - #860)
    if (mtp_il_ >= 0 && F->mtp_dv == 0 && F->mtp_emb_h == nullptr &&
        (n_parts_ != 2 || maya::platform::env_switch("MAYA_GLM_SPEC_DRAFT_VOCAB")) &&
        ws_map_.find("output.weight") != ws_map_.end() &&
        ws_map_.at("output.weight").type < (int) GGML_TYPE_COUNT) {
        mtp_draft_setup(false);
    }
    {
        size_t f1 = 0, t1 = 0;
        /* DPCT1106: 'cudaMemGetInfo' was migrated with the Intel extensions for device information which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        dpct::get_current_device().get_memory_info(f1, t1);
        F->win_bytes = win_free0 > f1 ? win_free0 - f1 : 0;
    }
    // a NextN block on a split: the head group's recurrent-state backups, same place and same reason - the spec path
    // would take them on its first decode step, when the pool holds all but the reserve and the reserve is not all
    // allocatable.  The head group is the parts [0, h) that kda_all walks; h comes from part_/n_parts_ because
    // split_next_ is linked only after every part has loaded.
    if (!dflash_on_ && g_.nextn > 0 && n_parts_ > 1 && part_ < spec_head_parts(n_parts_, g_.arch == GlmArch::GlmDsa) &&
        !maya::platform::env_switch("MAYA_GLM_NO_MTP") && !maya::platform::env_switch("MAYA_GLM_NO_SPEC") &&
        !spec_kda_reserve(err))
        return false;
    // ---- the expert pool: per-layer partitions (equal quota per layer within its size class)
    size_t blob_max = 0;
    int n_moe = 0;
    for (int il = l0_; il < lt_; ++il)
        if (F->L[(size_t) il].moe) {
            // (a tensor-parallel member stages the whole expert and keeps its slice: glm_tp.cu tp_compact)
            const auto& Lb = F->L[(size_t) il];
            blob_max = std::max(blob_max, tp_on() ? std::max(Lb.blob, 2 * Lb.src_gu + Lb.src_dn) : Lb.blob);
            ++n_moe;
        }
    F->lp.assign((size_t) NL, FastState::LayerPool{});
    F->slot_of.assign((size_t) NL * g.n_expert, -1);
    if (n_moe > 0) {
        // the scratch slots: a fetched expert that found no spare lands here (8 by default, 16 with MAYA_GLM_WIN_SCRATCH_16=1)
        const size_t sstride = (blob_max + 255u) & ~(size_t) 255u;
        if (DPCT_CHECK_ERROR(F->scratch = (uint8_t *)sycl::malloc_device(
                                 (size_t)scr_slots * sstride,
                                 dpct::get_in_order_queue())) != 0) {
            err = "glm fast: the scratch slots did not allocate";
            return false;
        }
        F->scratch_bytes = (size_t) scr_slots * sstride;
        glmd::graph_generation_bump("moe scratch slots");   // glm-dsa B15.6
        {
            unsigned long long sp[16];
            for (int i = 0; i < scr_slots; ++i) sp[i] = (unsigned long long) (F->scratch + (size_t) i * sstride);
            dpct::get_in_order_queue()
                .memcpy(F->md.scratch, sp,
                        (size_t)scr_slots * sizeof(unsigned long long))
                .wait();
        }
        // MAYA_GLM_GROUP_EXPERTS (the batched rows' experts, each once for its group: glm_rows.cu): every row of a
        // group routes before the group's experts run, so a row's fetched experts cannot share the 8 slots above (the
        // verify window redoes itself token by token when its tokens take one twice; a batched step cannot) - row i
        // has slots [8 i, 8 i + 8) of rows_scr, row 0 the ones above.  The rows' route state (plans, the CPU lane's
        // answer slots, the grouping) is the verify window's, its rows a window's tokens (win_alloc).  Both before the
        // pool takes the card.
        if (glmfast::group_experts_on() && rows_ != nullptr) {
            // (MAYA_GLM_MULTI_MTP: a group's verify windows take more rows than it has conversations - the rows past
            // the conversations' own name earlier rows' slots, and group only while every expert is in VRAM)
            const int mm = multi_mtp_setting() > 0 ? multi_mtp_cap() : 0;
            const int R = std::min(mm > 0 ? 8 : rows_max(), n_parts_ > 1 ? split_rows_setting() : seq_count());
            const int RT = std::max(R, mm);
            if (R >= 2) {
                const size_t extra = (size_t) (R - 1) * 8 * sstride;
                std::vector<unsigned long long> sp((size_t) RT * 8);
                if (DPCT_CHECK_ERROR(
                        F->rows_scratch = (uint8_t *)sycl::malloc_device(
                            extra, dpct::get_in_order_queue())) != 0 ||
                    DPCT_CHECK_ERROR(
                        F->rows_scr = sycl::malloc_device<unsigned long long>(
                            sp.size(), dpct::get_in_order_queue())) != 0) {
                    /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                    err = "glm fast: the grouped rows' scratch slots (" +
                          std::to_string(extra >> 20) + " MB) did not allocate";
                    return false;
                }
                for (size_t i = 0; i < sp.size(); ++i) {
                    const size_t j = i % ((size_t) R * 8);
                    sp[i] = (unsigned long long) (j < 8 ? F->scratch + j * sstride : F->rows_scratch + (j - 8) * sstride);
                }
                dpct::get_in_order_queue()
                    .memcpy(F->rows_scr, sp.data(),
                            sp.size() * sizeof(unsigned long long))
                    .wait();
                F->scratch_bytes += extra;
                size_t f0 = 0, f1 = 0, tot = 0;
                /* DPCT1106: 'cudaMemGetInfo' was migrated with the Intel extensions for device information which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                dpct::get_current_device().get_memory_info(f0, tot);
                if (!win_alloc(kWinMax, err)) return false;
                /* DPCT1106: 'cudaMemGetInfo' was migrated with the Intel extensions for device information which may not be supported by all compilers or runtimes. You may need to adjust the code. */
                dpct::get_current_device().get_memory_info(f1, tot);
                F->win_bytes += f0 > f1 ? f0 - f1 : 0;
                cpu_win_alloc(F, g, exl3_);   // the merged CPU lane's rows (win_cpu_merged)
                F->rows_group = R;
                F->rows_scr_rows = RT;
                std::fprintf(stderr, "glm fast: CUDA%d grouped rows' experts (MAYA_GLM_GROUP_EXPERTS): up to %d rows, "
                             "%.0f MB of scratch slots and %.0f MB of route state\n", dev_, R, (double) extra / 1e6,
                             (double) (f0 > f1 ? f0 - f1 : 0) / 1e6);
            }
        }
        // a parallel split load: the parts pin their prompt paths, size their pools and plan their RAM tiers one at a
        // time, in part order - the first part's RAM measurement then sees none of the later parts' prompt staging, as
        // when they load one after another (it took that staging twice: once pinned, once in the headroom)
        if (split_load_ != nullptr) split_load_->wait(part_);
        // a layer's slot stride: MMQ-addressable (glmfast::expert_stride), so the prompt path multiplies the pool
        // partition in place
        const auto slot_stride = [&](int il) {
            const auto& Ly = F->L[(size_t) il];
            return glmfast::expert_stride(Ly.blob, Ly.gu_type, Ly.d_type);
        };
        // the pool's floor (a route's experts and the spares, every layer) and its largest slot: the budget's terms
        size_t stride_sum = 0, stride_max = 0;
        for (int il = l0_; il < lt_; ++il)
            if (F->L[(size_t) il].moe) {
                stride_sum += slot_stride(il);
                stride_max = std::max(stride_max, slot_stride(il));
            }
        const size_t floor_b = (size_t) (g.n_exp_used + gf::kSpares + 2) * stride_sum;
        // ... and all it can ever take: every expert with the spares and a prompt's room, ~15% more (Maya-S on a Radeon
        // 8065S lends a prompt 25 slots a layer beside its 291) - a budget beyond that is not checked
        const size_t all_b = (size_t) (g.n_expert + gf::kSpares) * stride_sum / 20 * 23;
        // --expert-cache auto: the budget checked once written, before the prompt path sizes its chunk from it
        pool_check(floor_b, stride_max, all_b);
        // the batched prompt path: its sizes (it borrows the pool's tail, see below)
        if (!prefill_setup(err)) return false;
        // #924 / #1035 (Windows, a discrete Radeon, one GPU): the pinning cap measured now, while the card still has
        // room - searched for once the expert pool fills the card, Windows' refusal left the device unusable (the
        // warmed tables' upload then failed).  Probed up to what the RAM tier could take (the free RAM less the
        // headroom, or the size set) with the room kept above it and the small buffers pinned before it; the tier
        // is sized under it below (glmfast::pin_cap_before_pool)
        int64_t pre_more = -1, pre_held = 0;
        const int64_t pre_small = (int64_t) (FastState::kMaxUpd * (sizeof(int) + sizeof(unsigned long long))) +
                                  (int64_t) g.n_exp_used * (int64_t) sstride;   // (the table updates', the staging)
        {
#if defined(MAYA_USE_HIP) && defined(_WIN32)
            const bool win_hip = true;
#else
            const bool win_hip = false;
#endif
            int integrated = 0;
            /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
            if (DPCT_CHECK_ERROR(integrated =
                                     dpct::get_device(dev_).get_integrated()) !=
                0) 0;
            if (glmfast::pin_cap_before_pool(win_hip, integrated != 0 || F->unified_memory, n_parts_,
                                             getenv("MAYA_GLM_PIN_MEASURE_FIRST"))) {
                const char* rg = getenv("MAYA_GLM_RAM_GB");
                const char* rm = getenv("MAYA_GLM_PIN_ROOM_MB");
                int64_t want = ram_budget_ >= 0 ? ram_budget_
                             : rg != nullptr  ? (int64_t) (std::atof(rg) * 1073741824.0)
                                              : std::max<int64_t>(0, avail_ram_now() - ram_headroom_b(F->unified_memory));
                want += glmfast::pin_cap_room(true, want, rm != nullptr ? std::atoll(rm) : -1) + pre_small;
                const auto t0 = std::chrono::steady_clock::now();
                pre_held = g_pin_held;
                pre_more = pin_room(want, dev_);
                std::fprintf(stderr, "glm fast: CUDA%d pinning measured before the expert pool: %.2f GB more pin%s (%.1f s)\n",
                             dev_, (double) pre_more / 1073741824.0,
                             pre_more + ((int64_t) 256 << 20) <= want ? ", Windows' limit" : ", all the RAM tier can take",
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
        }
        size_t free_b = 0, total_b = 0;
        /* DPCT1106: 'cudaMemGetInfo' was migrated with the Intel extensions for device information which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        dpct::get_current_device().get_memory_info(free_b, total_b);
        {
            const double G = 1073741824.0, used = (double) (total_b - free_b);
            const size_t scr_b = (size_t) scr_slots * sstride;
            const double known = (double) (w_arena_bytes_ + state_bytes_ + sc_bytes_ + F->arena_bytes + scr_b);
            std::fprintf(stderr, "glm fast: CUDA%d VRAM before the expert pool: %.2f of %.2f GB in use - dense weights %.2f, "
                                 "state/KV (%lld ctx) %.2f, activations %.2f, other (context, MTP, scratch, prompt path) "
                                 "%.2f\n", dev_, used / G, (double) total_b / G, (double) w_arena_bytes_ / G,
                         (long long) max_ctx_, (double) state_bytes_ / G,
                         (double) (sc_bytes_ + F->arena_bytes + scr_b) / G, (used - known) / G);
        }
        // the budget: the free VRAM less the reserve (--vram-reserve-mib), or --expert-cache N's (pool_budget), less
        // what this PC's start and requests allocated after the pool before (#1026: late_read)
        late_read(free_b, total_b, floor_b, stride_max);
        pool_b_ = part_budget(free_b, total_b, floor_b, stride_max);
        const size_t reserve = pool_b_.reserve;
        size_t avail = pool_b_.avail;
        if (pool_b_.adapted)
            std::fprintf(stderr, "glm fast: CUDA%d the default %d MiB VRAM reserve leaves the expert pool too few slots "
                                 "on this card: a %zu MiB reserve instead\n", dev_, 700, reserve >> 20);
        if (pool_b_.fixed > 0)
            std::fprintf(stderr, "glm fast: CUDA%d --expert-cache %lld: at most %.2f GB for the expert pool\n", dev_,
                         (long long) pool_b_.fixed, (double) pool_b_.fixed * (double) stride_max / 1073741824.0);
        // the prompt path's MMQ context keeps a scratch pool (llama.cpp's stream-k fixup tiles) that it fills lazily,
        // out of free VRAM, on the first product of a chunk - so what the pool leaves free must cover it (the prompt
        // path's own borrow is the tail, which this shrinks and prefill_setup sizes the chunk against)
        if (pf_ != nullptr) {
            const size_t sc = mmq_scratch_reserve();
            if (sc > 0) {
                avail -= std::min(avail, sc);
                std::fprintf(stderr, "glm fast: CUDA%d the prompt path's MMQ scratch pool keeps %.0f MB of the free VRAM "
                                     "(MAYA_GLM_MMQ_RESERVE_MB): the expert pool is sized without it\n",
                             dev_, (double) sc / 1048576.0);
            }
        }
        size_t room_u = 0;   // a unified-memory host: what its RAM leaves for a pool, before the experts' cap
#if !defined(_WIN32)
        if (F->unified_memory) {
            // Measure after dense/KV/scratch and pinned prompt staging are allocated.  The runtime's free figure counts
            // the model's file-backed page cache as used (on a GB10 it reads ~2 GB free with the 90 GB pack cached),
            // but MemAvailable leaves the reclaimable cache out - the pool may take it, and the kernel evicts the
            // cache as the experts are read back in.  Prompt device buffers borrow the pool, so their budget is not
            // subtracted again.
            long long avail_kb = 0;
            if (FILE* mf = std::fopen("/proc/meminfo", "r")) {
                char line[256];
                while (std::fgets(line, sizeof line, mf))
                    if (std::sscanf(line, "MemAvailable: %lld kB", &avail_kb) == 1) break;
                std::fclose(mf);
            }
            if (avail_kb > 0) avail_kb += (long long) (glmfast::zfs_arc_reclaimable() >> 10);
            double head_gb = 16.0;
            if (const char* h = getenv("MAYA_GLM_RAM_HEADROOM_GB")) head_gb = std::max(0.0, std::atof(h));
            size_t expert_bytes = 0;
            for (int il = l0_; il < lt_; ++il) {
                const auto& Ly = F->L[(size_t) il];
                if (Ly.moe) expert_bytes += (size_t) g.n_expert * glmfast::expert_stride(Ly.blob, Ly.gu_type, Ly.d_type);
            }
            if (avail_kb > 0 && expert_bytes > 0) {
                room_u = glmfast::expert_pool_budget(true, free_b, (size_t) avail_kb * 1024, reserve,
                                                     (size_t) (head_gb * 1073741824.0), ~size_t{0});
                if (pf_ != nullptr) room_u -= std::min(room_u, mmq_scratch_reserve());
                avail = glmfast::expert_pool_budget(true, free_b, (size_t) avail_kb * 1024, reserve,
                                                    (size_t) (head_gb * 1073741824.0), expert_bytes);
                std::fprintf(stderr, "glm fast: CUDA%d unified memory: MemAvailable %.2f GB, headroom %.2f GB + "
                                     "%zu MB reserve, experts need %.2f GB, pool budget %.2f GB\n", dev_,
                             (double) avail_kb / 1048576.0, head_gb, reserve >> 20,
                             (double) expert_bytes / 1073741824.0, (double) avail / 1073741824.0);
            }
        }
#endif
        if (const char* cap = getenv("MAYA_GLM_POOL_GB")) {
            avail = std::min(avail, (size_t) (std::atof(cap) * 1073741824.0));
            room_u = std::min(room_u, (size_t) (std::atof(cap) * 1073741824.0));
        }
        // MAYA_GLM_VRAM_GB=<n>: behave like a card with n GB - the cap counts everything this process already
        // holds on the device (context, dense weights, state, arenas), so the pool gets what such a card would have
        if (const char* vc = getenv("MAYA_GLM_VRAM_GB")) {
            const size_t cap = (size_t) (std::atof(vc) * 1073741824.0);
            const size_t used = total_b - free_b;
            const size_t room = cap > used + reserve ? cap - used - reserve : 0;
            std::fprintf(stderr, "glm fast: CUDA%d VRAM cap %.1f GB: %.2f GB already in use, %.2f GB left for experts\n",
                         dev_, (double) cap / 1073741824.0, (double) used / 1073741824.0, (double) room / 1073741824.0);
            avail = std::min(avail, room);
            room_u = std::min(room_u, room);
        }
        if (pool_b_.fixed > 0) avail = std::min(avail, (size_t) pool_b_.fixed * stride_max);   // (an APU's too)
        if (pool_b_.fixed > 0) room_u = std::min(room_u, (size_t) pool_b_.fixed * stride_max);
        // every layer gets the same number of slots: avail / sum(blob over layers)
        size_t blob_sum = 0;
        for (int il = l0_; il < lt_; ++il)
            if (F->L[(size_t) il].moe) blob_sum += F->L[(size_t) il].blob;
        int per = (int) std::min<size_t>((size_t) g.n_expert, avail / std::max<size_t>(1, blob_sum));
        // keep a whole number of 256-byte-aligned blobs
        while (per > 0) {
            size_t tot = 0;
            for (int il = l0_; il < lt_; ++il)
                if (F->L[(size_t) il].moe) tot += (size_t) per * slot_stride(il);
            if (tot <= avail) break;
            --per;
        }
        // NO POOL (a small card: the VRAM left after the dense weights and the state holds fewer slots a layer than a
        // route has experts): the start used to stop here.  It goes on without a pool instead - no expert is resident
        // in VRAM, none is promoted, and every routed expert of every token is served the way a miss already is: the
        // CPU lane computes it from the RAM tier, or it crosses PCIe into the device's 8 scratch slots (the lane's own
        // measured split; a disk-only one through the staging buffers) - the same kernels and the same bytes as any
        // other start's misses, only for all of them.  Slower, never wrong.  The batched prompt path has no tail to
        // borrow (token by token) and the one-GPU MTP decode's verify rows would each cost their experts in full
        // (off).  Only where the start would stop: a pool that holds a route starts as before.  Not on a layer split,
        // with a DFlash drafter or with --parallel (their windows and rows share the scratch slots; untested), nor
        // on unified memory (its pool is RAM: none left means none for the RAM tier either), nor - until one is tested -
        // an EXL3 pack or a glm-dsa model: those keep the refusal.
        // MAYA_GLM_NO_POOL=0 keeps the refusal everywhere.
        bool no_pool = false;
        std::string np_note;   // the refusal's: why the start without a pool is not taken
        if (per < g.n_exp_used) {
            const char* const np_env = getenv("MAYA_GLM_NO_POOL");
            const char* const np_why = np_env != nullptr && std::atoi(np_env) == 0 ? "MAYA_GLM_NO_POOL=0 is set"
                                       : n_parts_ != 1     ? "the model is split over several GPUs"
                                       : dflash_on_        ? "a DFlash drafter is loaded - start without it"
                                       : seq_count() > 1   ? "--parallel is above 1 - start with --parallel 1"
                                       : F->unified_memory ? "this GPU's memory is the system's RAM"
                                       : exl3_             ? "it is not tested with EXL3 packs yet"
                                       : g_.arch == GlmArch::GlmDsa ? "it is not tested with GLM-5.3 (744B) yet"
                                                           : nullptr;
            no_pool = np_why == nullptr;
            if (!no_pool)
                np_note = std::string(". The start without an expert pool (every expert from RAM, slower) is not "
                                      "available here: ") + np_why;
        }
        if (no_pool) {
            const size_t need = (size_t) g.n_exp_used * stride_sum;
            const size_t short_mib = ((need > avail ? need - avail : 0) >> 20) + 1;
            std::fprintf(stderr, "glm fast: CUDA%d: no room for an expert pool (%d slots a layer fit, a route needs %d - "
                                 "about %zu MiB short; the budget was %zu MiB, the free VRAM less the %zu MiB reserve): "
                                 "starting WITHOUT one - every expert is computed on the CPU from RAM or streamed to "
                                 "the GPU for its token. The model is the same; decoding and prompt reading are much "
                                 "slower than on a card that holds a pool\n",
                         dev_, per, g.n_exp_used, short_mib, avail >> 20, reserve >> 20);
            if (mtp_dec_) {
                mtp_dec_ = false;
                std::fprintf(stderr, "glm fast: CUDA%d: no expert pool - MTP drafting is off (a verify row would cost "
                                     "its experts in full)\n", dev_);
            }
            per = 0;
            avail = 0;
        } else if (per < g.n_exp_used) {
            // what is short, and what makes room
            const size_t need = (size_t) g.n_exp_used * stride_sum;
            const size_t short_mib = ((need > avail ? need - avail : 0) >> 20) + 1;
            // (#899) a smaller reserve is named only where it can make the room (glmfast::reserve_hint); a reserve set
            // by hand also keeps the start from lowering the default one on a small card (pool_reserve)
            const std::string res_flag = part_ > 0 && getenv("MAYA_GLM_RESERVE_LATER_MB") ? "--vram-reserve-later-mib"
                                                                                           : "--vram-reserve-mib";
            const size_t res_mib = reserve >> 20;
            const glmfast::ReserveHint hint =
                glmfast::reserve_hint(pool_b_.reserve_given, avail, need > avail ? need - avail : 0, reserve);
            const bool res_helps = hint == glmfast::ReserveHint::smaller;
            const std::string by_hand = "a reserve set by hand also turns off the start's automatic lowering of the "
                                        "default reserve on a small card (leave " + res_flag + " out to get it)";
            err = "glm fast: CUDA" + std::to_string(dev_) + " has no room for the expert pool: " + std::to_string(per) +
                  " slots a layer, at least " + std::to_string(g.n_exp_used) + " needed (about " +
                  std::to_string(short_mib) + " MiB more; the pool's budget was " + std::to_string(avail >> 20) +
                  " MiB, the free VRAM less the " + std::to_string(res_mib) + " MiB reserve). To make room: " +
                  (pool_b_.fixed > 0 ? "a larger --expert-cache (" + std::to_string(pool_b_.fixed) + " now) or auto, "
                                     : std::string()) +
                  (res_helps ? "a smaller " + res_flag + " (" + std::to_string(res_mib) + " now; " + by_hand + "), "
                             : std::string()) +
                  "a smaller --max-context, " + (kv_int8() ? "" : "--kv int8, ") +
                  (kv_ != nullptr ? "" : "--kv-streaming on, ") + "or close other programs that use the GPU" +
                  (hint == glmfast::ReserveHint::budget_zero || hint == glmfast::ReserveHint::short_beyond
                       ? ". A smaller " + res_flag + " cannot make this room: " +
                             (hint == glmfast::ReserveHint::budget_zero ? std::string("the budget measured 0 - the free VRAM read after the dense "
                                                       "weights and state was no more than the reserve, so the VRAM "
                                                       "is held by something else (the VRAM line above)")
                                         : "more is short than the whole " + std::to_string(res_mib) + " MiB reserve") +
                             "; " + by_hand
                       : std::string());
            err += np_note;
            return false;
        }
        // the prompt path borrows the pool's TAIL: the last k slots of every layer, laid out as one region after all
        // the main segments - the prompt path's buffers while a prompt runs, expert slots the rest of the time
        int k_extra = 0;
        const auto tail_slots = [&](size_t bytes) {
            return (int) ((bytes + stride_sum - 1) / std::max<size_t>(1, stride_sum));
        };
        // A COMPLETE pool where the budget holds one: every expert and the spares in each layer's main slots, the tail
        // the prompt path (and the vision encoder) borrows BEYOND them.  The cap of n_expert slots a layer, with the
        // tail carved out of it, left a pool that could hold everything short: Windows sizes the 8065S's 160 GB
        // carve-out like a discrete card (unified_memory is Linux's), so Maya-S's 288 slots kept 3 spares and lent
        // ~20 a layer to every long prompt - the warm-up held 285 of 288 experts (the rest from the SSD, 0.1-0.5 disk
        // reads a token, each a promotion that evicted a resident at the next boundary) and every prompt moved ~880
        // experts out (6 GB) and staged ~1900 from the SSD.  Complete, the warm-up loads all of them, a prompt lends
        // only the tail, the decode never misses, the RAM tier is staging only and the CPU lane has nothing to take.
        // Any device whose budget holds it (a discrete card too: the slots past the experts cost only budget nothing
        // else used).  A unified-memory host's budget is RAM's: where the RAM measured above (room_u: MemAvailable less
        // the headroom and the reserve) holds the complete pool it takes it as well (unified_complete_pool) - before,
        // its pool was the experts' bytes exactly, so every prompt borrowed slots that held experts (and a small
        // model's pool could lend nothing: token by token); short of that room it still is.
        // MAYA_GLM_COMPLETE_POOL=0: the capped pool (A/B); on by default on every GPU (complete_pool_on, #474).
        {
            int k_full = pf_ != nullptr ? tail_slots(prefill_borrow_bytes()) : 0;
            if (const char* v = getenv("MAYA_GLM_VISION_LEND_MB"); v != nullptr && dev_ == 0)
                k_full = std::max(k_full, tail_slots((size_t) std::max(0LL, std::atoll(v)) << 20));
            const bool uni = F->unified_memory;
            const int full = !no_pool && glmfast::complete_pool_on() && (!uni || glmfast::unified_complete_pool())
                                 ? glmfast::complete_pool_slots(uni ? room_u : avail, stride_sum, g.n_expert,
                                                                gf::kSpares, k_full)
                                 : 0;
            if (full > 0) {
                per = full;
                F->complete = true;
                if (uni) {
                    avail = room_u;
                    std::fprintf(stderr, "glm fast: CUDA%d unified memory: %.2f GB of RAM room holds the complete pool "
                                         "(every expert, the spares and the prompt path's tail)\n", dev_,
                                 (double) room_u / 1073741824.0);
                }
            }
        }
        if (no_pool)   // (whether prefill_setup above sized a chunk or not)
            std::fprintf(stderr, "glm prefill: CUDA%d no expert pool - the batched prompt path is off, prompts are read "
                                 "token by token\n", dev_);
        if (pf_ != nullptr) {
            k_extra = tail_slots(prefill_borrow_bytes());
            // First trim prestage; Auto can also take a smaller chunk on this part before the split settles its size.
            const int k_keep = pool_keep(g.n_exp_used);
            const int k_max = per - k_keep;
            if (k_extra > k_max && k_max > 0) k_extra = tail_slots(prefill_fit_pool(per));
            // (a prompt runs alone - no decode beside it, unlike the vision encoder's lending below - so its main
            // slots need little more than one route's experts and the spares)
            if (!no_pool && per - k_extra < k_keep)
                std::fprintf(stderr, "glm prefill: CUDA%d the pool (%d slots/layer, %d kept) cannot lend %zu MiB "
                                     "(%zu MiB available) - token by token\n", dev_, per, k_keep,
                             prefill_borrow_bytes() >> 20, ((size_t) std::max(0, k_max) * stride_sum) >> 20);
            if (no_pool || per - k_extra < k_keep) {
                prefill_destroy();
                k_extra = 0;
            }
        }
        // an on-demand vision encoder on the first GPU (the server sets MAYA_GLM_VISION_LEND_MB) borrows the same
        // tail while it encodes, so the tail there is the larger of the two needs
        vis_lend_ok_ = false;
        if (const char* v = getenv("MAYA_GLM_VISION_LEND_MB"); v != nullptr && dev_ == 0) {
            const size_t vb = (size_t) std::max(0LL, std::atoll(v)) << 20;
            if (vb > 0 && per - tail_slots(vb) >= g.n_exp_used + gf::kSpares + 8) {
                k_extra = std::max(k_extra, tail_slots(vb));
                vis_lend_ok_ = true;
            } else if (vb > 0) {
                std::fprintf(stderr, "glm fast: CUDA%d the pool (%d slots/layer) cannot lend %zu MB to the vision "
                                     "encoder\n", dev_, per, vb >> 20);
            }
        }
        // the expert profile (--expert-profile, Strata's profile.bin): read once per half, before the split below
        if (!profile_path_.empty() && profile_.empty()) {
            int64_t pslots = 0;
            std::string perr;
            if (!read_expert_profile(profile_path_, profile_layers(), g.n_expert, profile_, pslots, perr)) {
                err = "glm fast: --expert-profile: " + perr + glm_profile_hint(g.arch, profile_layers(), g.n_expert);   // glm-dsa W10
                return false;
            }
            if (l0_ == 0)
                std::fprintf(stderr, "glm fast: the expert profile %s ranks %zu (layer, expert) pairs\n",
                             profile_path_.c_str(), profile_.size());
        }
        // the slots PER LAYER: uniform, or - with the expert profile, else the pack's expert_counts.txt
        // (tools/glm_expert_prior.py) - by routing share: every layer gets a floor, then each further slot goes to the
        // layer whose next-most-routed expert serves the largest share of its lookups (early layers spread their
        // routing wide and gain the most).  MAYA_GLM_UNIFORM_SLOTS=1 keeps the uniform split (A/B).
        std::vector<int> nsl((size_t) NL, 0);
        for (int il = l0_; il < lt_; ++il)
            if (F->L[(size_t) il].moe) nsl[(size_t) il] = per;
        // When the APU can hold every expert, keep exactly that many slots in each
        // layer rather than spending the capped budget on uneven partitions/spares
        // (a complete pool likewise: every layer already holds all of its experts).
        if (getenv("MAYA_GLM_UNIFORM_SLOTS") == nullptr && !(F->unified_memory && per == g.n_expert) &&
            !F->complete && !no_pool) {
            std::vector<std::vector<double>> share((size_t) NL);
            // a profile's ranking as shares: each layer's experts in profile order, valued 1 / (1 + their rank in
            // the whole profile) - the split below then gives the next slot to the layer whose next expert ranks
            // highest, so VRAM fills in the profile's order (Strata's --expert-profile), above the floors
            for (size_t r = 0; r < profile_.size(); ++r) {
                const int il = profile_[r].first;
                if (il >= l0_ && il < lt_ && F->L[(size_t) il].moe) share[(size_t) il].push_back(1.0 / (1.0 + (double) r));
            }
            std::ifstream cf(profile_.empty() ? pack_dir_ + "/expert_counts.txt" : std::string());
            std::string line;
            while (std::getline(cf, line)) {
                std::istringstream ss(line);
                int il = -1;
                ss >> il;
                if (il < l0_ || il >= lt_ || !F->L[(size_t) il].moe) continue;
                std::vector<double> c;
                double v = 0, tot_c = 0;
                while (ss >> v) {
                    c.push_back(v);
                    tot_c += v;
                }
                if (tot_c <= 0) continue;
                std::sort(c.rbegin(), c.rend());
                for (double& x : c) x /= tot_c;
                share[(size_t) il] = std::move(c);
            }
            // a layer the counts do not cover (the NextN block) takes the mean profile of the others
            {
                std::vector<double> mean;
                int nm = 0;
                for (int il = l0_; il < lt_; ++il) {
                    const auto& sh = share[(size_t) il];
                    if (sh.empty()) continue;
                    if (mean.size() < sh.size()) mean.resize(sh.size(), 0.0);
                    for (size_t j = 0; j < sh.size(); ++j) mean[j] += sh[j];
                    ++nm;
                }
                if (nm > 0) {
                    for (double& x : mean) x /= nm;
                    for (int il = l0_; il < lt_; ++il)
                        if (F->L[(size_t) il].moe && share[(size_t) il].empty()) share[(size_t) il] = mean;
                }
            }
            bool all = true;
            for (int il = l0_; il < lt_; ++il)
                if (F->L[(size_t) il].moe && share[(size_t) il].empty()) all = false;
            if (all) {
                const int cap = g.n_expert + gf::kSpares;
                // the floor: a route's experts, the spares and the lendable tail, +16 when the budget has room for
                // it (a 24 GB card running the whole model has ~30 slots a layer: the +16 floor alone overran it)
                const int need = g.n_exp_used + gf::kSpares + k_extra;
                const int fl = std::min(cap, std::max(need, std::min(per, need + 16)));
                size_t used = 0;
                for (int il = l0_; il < lt_; ++il)
                    if (F->L[(size_t) il].moe) {
                        nsl[(size_t) il] = fl;
                        used += (size_t) fl * slot_stride(il);
                    }
                // the draft layer (the NextN block, loaded on a split's last part) runs on every drafted token, so a
                // miss there holds up each draft: it keeps at least the per-layer equal share, whatever its share of
                // the routes (2x V100, Maya-S: the shipped profile left it 56 slots against 154-206 for the layers
                // around it, decode 29.8 -> 28.6 tok/s).  The others hold the floor, so the budget has room for it.
                if (mtp_il_ >= l0_ && mtp_il_ < lt_ && F->L[(size_t) mtp_il_].moe && per > fl) {
                    used += (size_t) (per - fl) * slot_stride(mtp_il_);
                    nsl[(size_t) mtp_il_] = per;
                }
                // the value of layer l's next slot: the routing share of its next expert (spares past the 288th serve none)
                const auto gain = [&](int il) {
                    const auto& sh = share[(size_t) il];
                    const int j = nsl[(size_t) il] - gf::kSpares;
                    return (j >= 0 && j < (int) sh.size()) ? sh[(size_t) j] : 0.0;
                };
                for (;;) {
                    int best = -1;
                    double bg = -1.0;
                    for (int il = l0_; il < lt_; ++il) {
                        if (!F->L[(size_t) il].moe || nsl[(size_t) il] >= cap) continue;
                        if (used + slot_stride(il) > avail) continue;
                        const double gv = gain(il);
                        if (gv > bg) {
                            bg = gv;
                            best = il;
                        }
                    }
                    if (best < 0) break;
                    ++nsl[(size_t) best];
                    used += slot_stride(best);
                }
            }
        }
        size_t tot = 0, xtot = 0;
        int nmin = INT32_MAX, nmax = 0;
        for (int il = l0_; il < lt_; ++il)
            if (F->L[(size_t) il].moe) {
                tot += (size_t) nsl[(size_t) il] * slot_stride(il);
                xtot += (size_t) k_extra * slot_stride(il);
                nmin = std::min(nmin, nsl[(size_t) il]);
                nmax = std::max(nmax, nsl[(size_t) il]);
            }
        // the main slots in one allocation - or, where the driver caps a single allocation below them (Windows gives
        // a 160 GiB APU carve-out in blocks of at most ~96 GiB), in several, each holding whole layers: a layer's
        // slots are addressed from its own base (P.base), never across layers
        std::vector<uint8_t*> segs;
        std::vector<int> seg_of((size_t) NL, 0);
        const size_t main_bytes = tot - xtot;
        if (no_pool) {
            segs.push_back(nullptr);   // (no slots: nothing to allocate - P.base stays null and P.n 0 in every layer)
        } else if (uint8_t* one = nullptr; glmd::mmq_malloc((void**) &one, main_bytes) == 0) {   // glm-dsa B15.2: zeroed, 512-B tail
            segs.push_back(one);
        } else {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            size_t layer_max = 0;
            for (int il = l0_; il < lt_; ++il)
                if (F->L[(size_t) il].moe)
                    layer_max = std::max(layer_max, (size_t) (nsl[(size_t) il] - k_extra) * slot_stride(il));
            for (size_t cap = main_bytes / 2; segs.empty() && cap >= layer_max && layer_max > 0; cap /= 2) {
                std::vector<size_t> sizes(1, 0);
                for (int il = l0_; il < lt_; ++il) {
                    if (!F->L[(size_t) il].moe) continue;
                    const size_t lb = (size_t) (nsl[(size_t) il] - k_extra) * slot_stride(il);
                    if (sizes.back() > 0 && sizes.back() + lb > cap) sizes.push_back(0);
                    sizes.back() += lb;
                    seg_of[(size_t) il] = (int) sizes.size() - 1;
                }
                for (size_t sz : sizes) {
                    uint8_t* p = nullptr;
                    if (glmd::mmq_malloc((void**) &p, sz) != 0) {   // glm-dsa B15.2
                        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                        for (uint8_t *q : segs) DPCT_CHECK_ERROR(
                            sycl::free((void *) q, dpct::get_in_order_queue()));
                        segs.clear();
                        break;
                    }
                    segs.push_back(p);
                }
            }
            if (!segs.empty())
                std::fprintf(stderr, "glm fast: CUDA%d one allocation of %.2f GB did not allocate: the expert pool is in "
                                     "%zu\n", dev_, (double) main_bytes / 1073741824.0, segs.size());
        }
        if (segs.empty() || (xtot > 0 && glmd::mmq_malloc((void**) &F->xpool, xtot) != 0)) {   // glm-dsa B15.2
            for (uint8_t *q : segs)
                DPCT_CHECK_ERROR(sycl::free((void *) q, dpct::get_in_order_queue()));
            err = "glm fast: the expert pool (" + std::to_string(tot >> 20) + " MB) did not allocate";
            return false;
        }
        F->pool = segs[0];
        F->pool_more.assign(segs.begin() + 1, segs.end());
        F->pool_bytes = tot;
        F->xpool_bytes = xtot;
        uint8_t* b = F->pool;
        int cur_seg = 0;
        for (int il = l0_; il < lt_; ++il) {
            if (!F->L[(size_t) il].moe) continue;
            auto& P = F->lp[(size_t) il];
            const int nl = nsl[(size_t) il];
            if (seg_of[(size_t) il] != cur_seg) b = segs[(size_t) (cur_seg = seg_of[(size_t) il])];
            P.stride = slot_stride(il);
            P.n = nl;
            P.n_main = nl - k_extra;
            P.base = b;
            P.key.assign((size_t) nl, -1);
            P.tick.assign((size_t) nl, 0);
            P.st.assign((size_t) nl, FastState::kFree);
            b += (size_t) P.n_main * P.stride;
            F->pool_slots += nl;
        }
        uint8_t* xregion = F->xpool;
        b = xregion;
        for (int il = l0_; il < lt_; ++il) {
            if (!F->L[(size_t) il].moe) continue;
            auto& P = F->lp[(size_t) il];
            P.xbase = b;
            b += (size_t) k_extra * P.stride;
        }
        if (pf_ != nullptr && !prefill_bind(xregion, xtot, err)) return false;
        if (vis_lend_ok_)
            std::fprintf(stderr, "glm fast: CUDA%d the vision encoder borrows the pool's tail (%.2f GB) while it "
                                 "encodes\n", dev_, (double) xtot / 1073741824.0);
        F->cnt.assign((size_t) NL * g.n_expert, 0);
        F->usage.assign((size_t) NL * g.n_expert, 0);
        F->pred_of.assign((size_t) NL, std::array<int, 8>{-1, -1, -1, -1, -1, -1, -1, -1});
        const std::string draft_sl = mtp_il_ >= l0_ && mtp_il_ < lt_ && F->L[(size_t) mtp_il_].moe
                                         ? ", the draft layer " + std::to_string(nsl[(size_t) mtp_il_])
                                         : std::string();
        std::fprintf(stderr, "glm fast: CUDA%d layers [%d,%d) expert pool %.2f GB, %d-%d slots/layer%s (%lld total)%s\n",
                     dev_, l0_, l1_, (double) tot / 1073741824.0, nmin, nmax, draft_sl.c_str(),
                     (long long) F->pool_slots,
                     F->complete ? (" - complete: every expert, " + std::to_string(gf::kSpares) + " spares and " +
                                    std::to_string(k_extra) + " lendable slots a layer").c_str()
                                 : "");
        if (getenv("MAYA_GLM_TIMING") != nullptr) {
            std::string sl;
            for (int il = l0_; il < lt_; ++il)
                if (F->L[(size_t) il].moe) sl += std::to_string(il) + ":" + std::to_string(nsl[(size_t) il]) + " ";
            std::fprintf(stderr, "glm fast: CUDA%d slots per layer %s\n", dev_, sl.c_str());
        }

        // the model's clean page cache goes first (once): the experts are read with O_DIRECT, so it never serves the
        // engine, and on a 2-socket host it fills one node - MPOL_INTERLEAVE then falls back instead of reclaiming
        // (49 GB of the GGUF cached on node 1 left a 100 GB tier 78% on node 0: the CPU lane read one node's
        // controllers, ~60 instead of ~92 GB/s).  Pages some process still maps stay.  MAYA_GLM_DROP_CACHE=0 keeps it.
#ifdef __linux__   // (numa_nodes() is empty elsewhere; posix_fadvise is POSIX)
        {
            static std::atomic<bool> dropped{false};
            const char* dc = getenv("MAYA_GLM_DROP_CACHE");
            if ((dc == nullptr || std::atoi(dc) != 0) && numa_nodes().size() >= 2 && !dropped.exchange(true)) {
                for (const Shard& sh : pack_shards_)
                    if (sh.fd >= 0) posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED);
            }
        }
#endif
        // ---- the RAM tier: one pinned arena per blob size class, slots in proportion to the class's
        //      share of this half's expert bytes NOT already held by the VRAM pool
        F->layer_rc.assign((size_t) NL, -1);
        F->ram_of.assign((size_t) NL * g.n_expert, -1);
        F->left.assign((size_t) NL * g.n_expert, 0);
        // (a discrete linked helper's experts first, where MAYA_GLM_HELPER_PROMPT asks for it: the tier is sized without them)
        if (!fast_helper_plan(err)) return false;
        std::vector<size_t> cls_stride;
        std::vector<double> cls_weight;
        std::vector<int64_t> cls_required;
        for (int il = l0_; il < lt_; ++il) {
            if (!F->L[(size_t) il].moe) continue;
            const size_t st = (F->L[(size_t) il].blob + 4095u) & ~(size_t) 4095u;
            int c = -1;
            for (size_t k = 0; k < cls_stride.size(); ++k)
                if (cls_stride[k] == st) c = (int) k;
            if (c < 0) {
                c = (int) cls_stride.size();
                cls_stride.push_back(st);
                cls_weight.push_back(0.0);
                cls_required.push_back(0);
            }
            F->layer_rc[(size_t) il] = c;
            // (the experts its main slots cannot hold: the pool's lendable tail counts as not held - a prompt
            // borrows it, and the experts there go to RAM meanwhile, prefill_lend; and none of a planned linked
            // helper's: it holds them, and no tier slot will)
            const int64_t helper_n = F->helper_n_layer[(size_t) il];
            cls_weight[(size_t) c] +=
                (double) std::max<int64_t>(2, (int64_t) g.n_expert - F->lp[(size_t) il].n_main + gf::kSpares + 2 +
                                                F->ram_slack - helper_n) * (double) st;
            // Peak lending excludes the entire tail and the deferred-promotion
            // spares. Unlike disk tiers, full residency needs no read-ahead reserve.
            const int held = glmfast::warm_pool_slots(F->unified_memory, F->lp[(size_t) il].n_main,
                                                       g.n_expert, gf::kSpares);
            cls_required[(size_t) c] += std::max<int64_t>(0, (int64_t) g.n_expert - held - helper_n);
        }
        double wsum = 0;
        for (double w : cls_weight) wsum += w;
        int64_t budget = ram_budget_;
        // (a complete pool too: nothing is outside VRAM to hold - the 8065S's 32 GB of OS RAM keep ~0.6 GB more)
        const bool staging_only = glmfast::minimal_ram_tier(F->unified_memory || F->complete, nmin >= g.n_expert,
                                                           ram_budget_ >= 0 || getenv("MAYA_GLM_RAM_GB") != nullptr);
        const char* balanced_env = getenv("MAYA_GLM_RAM_BALANCED");
        const bool balanced_ram = glmfast::balanced_resident_ram(balanced_env && std::atoi(balanced_env) != 0,
                                                                  F->ram_resident, staging_only);
        if (balanced_ram && n_parts_ != 1) {
            err = "glm fast: MAYA_GLM_RAM_BALANCED currently requires one GPU";
            return false;
        }
        if (staging_only) {
            // Decode misses and pool-tail lending still need landing slots. Keep
            // only the existing per-class floor; do not duplicate the expert cache.
            budget = 0;
            std::fprintf(stderr, "glm fast: CUDA%d all experts fit in the GPU pool; RAM tier is staging only\n", dev_);
        }
        // the whole machine's budget is measured ONCE (the first half's pinning would shrink what the second
        // half sees): MemAvailable minus headroom for the OS, the server and the page cache the disk reads go
        // through; MAYA_GLM_RAM_GB pins it.  Each half takes its share of the MoE layers still unserved,
        // and whatever a half cannot use (its experts already fit) passes on to the next half.
        // The later parts' prompt path pins after this measurement (their token rows and landing ring, and the rows a
        // middle part hands on), and that came out of the headroom: one part's staging fits in it (two GPUs: 2x V100,
        // as v1.0.30), three parts' did not and froze a Linux desktop (#77).  What a third part on adds is set aside
        // here (estimated from this part's own sizes), and each later part measures again and leaves at least half
        // the headroom free.
        static int64_t total = -1, remaining = -1;
        static int remaining_layers = 0;
        static int64_t unpinned = 0;   // a parallel load: the earlier parts' planned tiers, none pinned yet
        if (g_.arch == GlmArch::GlmDsa && glmtier::budget_reset_due(part_)) total = -1, remaining = -1, remaining_layers = 0, unpinned = 0;   // glm-dsa B8.2: a reload measures again
        const auto pinned_pf = prefill_pinned();
        const int later = n_parts_ - 1 - part_;   // the parts that start after this one
        const int64_t unseen_pf = (int64_t) std::max(0, later - 1) * (int64_t) pinned_pf.staging +
                                  (int64_t) std::max(0, later - 1) * (int64_t) pinned_pf.hop;
        const int64_t head_b = ram_headroom_b(F->unified_memory);
        const bool fixed_ram = getenv("MAYA_GLM_RAM_GB") != nullptr;
        if (budget < 0) {
            if (total < 0) {
                if (const char* rg = getenv("MAYA_GLM_RAM_GB")) {
                    total = (int64_t) (std::atof(rg) * 1073741824.0);
                } else {
                    int64_t avail_kb = 0;
#ifdef _WIN32
                    MEMORYSTATUSEX ms{};
                    ms.dwLength = sizeof ms;
                    // pinned RAM is charged to the commit (RAM + page file), and under WDDM so is every allocation
                    // on the card - the pool above already took its share: the smaller of the two is what can pin
                    if (GlobalMemoryStatusEx(&ms)) {
                        avail_kb = (int64_t) (std::min(ms.ullAvailPhys, ms.ullAvailPageFile) >> 10);
                        // the commit, not the RAM, caps the tier: say so (issue #20 - a page file of 8 GB on a
                        // 128 GB PC left 27 GB of RAM free while the SSD served experts)
                        const double G = 1073741824.0, short_gb = ((double) ms.ullAvailPhys - (double) ms.ullAvailPageFile) / G;
                        if (short_gb > 2.0)
                            std::fprintf(stderr, "glm fast: WARNING - Windows' commit limit (RAM + page file) caps the RAM "
                                                 "tier %.0f GB below the free RAM (%.1f GB free, %.1f GB of commit left): "
                                                 "those experts are read from the SSD. Enlarge the page file by at "
                                                 "least %.0f GB (System > Advanced system settings > Performance > "
                                                 "Virtual memory) and restart Maya\n", short_gb,
                                         (double) ms.ullAvailPhys / G, (double) ms.ullAvailPageFile / G, short_gb + 4.0);
                    }
#else
                    if (FILE* mf = std::fopen("/proc/meminfo", "r")) {
                        char line[256];
                        while (std::fgets(line, sizeof line, mf))
                            if (std::sscanf(line, "MemAvailable: %lld kB", (long long*) &avail_kb) == 1) break;
                        std::fclose(mf);
                    }
                    if (const int64_t arc = glmfast::zfs_arc_reclaimable(); arc > 0 && avail_kb > 0) {
                        avail_kb += arc >> 10;
                        std::fprintf(stderr, "glm fast: ZFS's ARC holds %.1f GB above its floor: counted as free RAM "
                                             "(it gives it back under pressure)\n", (double) arc / 1073741824.0);
                    }
#endif
                    total = std::max<int64_t>(0, avail_kb * 1024 - head_b - unseen_pf);
                }
                remaining = total;
                remaining_layers =
#if defined(MAYA_USE_HIP)
                    g.n_layers - g.dense_lead + (mtp_il_ >= 0 ? g.nextn : 0);
#else
                    g.n_layers - g.dense_lead + (maya::platform::env_switch("MAYA_GLM_NO_MTP") ? 0 : g.nextn);
#endif
            }
            // the last half takes everything left (one device: the NextN block, counted above, is not loaded)
            budget = l1_ >= g.n_layers ? remaining
                                       : std::min<int64_t>(remaining, (int64_t) ((double) remaining * (double) n_moe /
                                                                                 (double) std::max(1, remaining_layers)));
            // a later part: no more than is free now, less what is still to come and half the headroom (a parallel
            // load: and less the earlier parts' tiers, planned but not pinned yet)
            if (part_ > 0 && !fixed_ram) {
                const int64_t now = avail_ram_now();
                if (now > 0)
                    budget = std::min<int64_t>(budget, std::max<int64_t>(0, now - unpinned - head_b / 2 - unseen_pf));
            }
        }
#if defined(MAYA_USE_HIP) && defined(_WIN32)
        // glm-dsa: on a Windows APU the tier, the disk staging pinned below and the room kept above them are shared GPU
        // memory, which Windows caps over all its users and HIP does not refuse past (apu_shared_room): GLM-5.3's
        // default 13.3 GB tier on a Radeon 8065S stopped the start
        if (g_.arch == GlmArch::GlmDsa && budget > 0) {
            const int64_t later = (int64_t) g.n_exp_used * (int64_t) sstride +
                                  (int64_t) (FastState::kMaxUpd * (sizeof(int) + sizeof(unsigned long long))) +
                                  (int64_t) kPinRoom;
            const int64_t room = apu_shared_room(dev_, later);
            if (room >= 0 && room < budget) {
                std::fprintf(stderr, "glm fast: CUDA%d the RAM tier %.2f GB instead of %.2f: Windows keeps what the GPUs "
                                     "map of system memory (shared GPU memory: the pinned buffers, and what does not "
                                     "fit in the APU's own memory) within its limit\n",
                             dev_, (double) room / 1073741824.0, (double) budget / 1073741824.0);
                budget = room;
            }
        }
#endif
        F->rc.assign(cls_stride.size(), FastState::RamClass{});
        std::vector<int64_t> cls_n(cls_stride.size(), 0), cls_cap(cls_stride.size(), 0);
        for (size_t c = 0; c < cls_stride.size() && wsum > 0; ++c) {
            int64_t n = (int64_t) ((double) budget * cls_weight[c] / wsum / (double) cls_stride[c]);
            n = std::max<int64_t>(n, 16);   // a floor so a miss always has somewhere to land
            // never more than the experts of the class that the VRAM pool does not hold, plus the free slots
            // fast_boundary keeps per class for disk reads and reads ahead.  When the pool holds every expert (a big
            // card: 288 of 288 slots a layer, or a split across many GPUs) that is a few spares' worth - below the floor
            // for a class of one layer (the NextN block), which then never allocated and stopped the start ("did not
            // allocate")
            cls_cap[c] = std::max<int64_t>(1, (int64_t) (cls_weight[c] / (double) cls_stride[c])) + 16;
            cls_n[c] = std::min<int64_t>(n, cls_cap[c]);
        }
        if (balanced_ram) {
            // Preserve the existing 512 MiB upload guard and leave room for the
            // update tables, disk staging, and a small allocation overhead. DXGI
            // is an upper bound only: successful driver pinning is still required.
            uint64_t wddm_budget = 0, wddm_usage = 0;
            const uint64_t fixed = FastState::kMaxUpd * (sizeof(int) + sizeof(unsigned long long)) + (4ull << 20);
            if (g.n_exp_used <= 0 || !sstride ||
                (uint64_t) g.n_exp_used > (std::numeric_limits<uint64_t>::max() - fixed) / sstride) {
                err = "glm fast: invalid balanced RAM staging size";
                return false;
            }
            const uint64_t future = (uint64_t) g.n_exp_used * sstride + fixed;
            const uint64_t guard = 512ull << 20;
            if (glm_pin_budget(dev_, wddm_budget, wddm_usage)) {
                const uint64_t free = wddm_budget > wddm_usage ? wddm_budget - wddm_usage : 0;
                const uint64_t after_future = free > future ? free - future : 0;
                const uint64_t usable = after_future > guard ? after_future - guard : 0;
                budget = (int64_t) std::min<uint64_t>((uint64_t) std::max<int64_t>(0, budget), usable);
                std::fprintf(stderr, "glm pin budget: Budget=%llu CurrentUsage=%llu future=%llu guard=%llu usable=%lld\n",
                             (unsigned long long) wddm_budget, (unsigned long long) wddm_usage,
                             (unsigned long long) future, (unsigned long long) guard, (long long) budget);
            }
            for (size_t c = 0; c < cls_stride.size(); ++c) {
                cls_required[c] = std::max<int64_t>(1, cls_required[c]);  // a landing slot even with a full pool
                std::fprintf(stderr, "glm RAM plan: class %zu stride=%zu mandatory=%lld preferred=%lld\n", c,
                             cls_stride[c], (long long) cls_required[c], (long long) cls_cap[c]);
            }
            if (!glmfast::ram_class_plan((uint64_t) std::max<int64_t>(0, budget), cls_stride, cls_required, cls_cap, cls_n)) {
                err = "glm fast: --glm-ram-resident: balanced RAM mandatory class capacity exceeds available pinned budget "
                      "(including lending and spares)";
                return false;
            }
        }
        // parallel load: take the planned size from the budget and let the next part plan; every part pins once all
        // have planned (a later part's measurement then sees no tier half pinned)
        if (split_load_ != nullptr) {
            int64_t planned = 0;
            for (size_t c = 0; c < cls_n.size(); ++c) planned += cls_n[c] * (int64_t) cls_stride[c];
            if (!staging_only && ram_budget_ < 0 && remaining >= 0) {
                remaining = std::max<int64_t>(0, remaining - planned);
                remaining_layers -= n_moe;
            }
            unpinned += planned;
            split_load_->pass(part_);
            split_load_->wait(n_parts_);
            // ... and then pin one after another, in part order: near a pinning cap (Windows) parts pinning at once
            // raced for the room under it - a 2x RTX 3080 box's first part shrank to 13.1 of its planned 21.5 GB while
            // the second pinned all of its 22.5 (#105).  In turn, only the part that reaches the cap gives way
            split_load_->wait_pin(part_);
        }
        // the small pinned buffers first - the table updates and the disk reads' staging (an expert a routed entry):
        // where the driver caps what can be pinned (Windows: an RTX 5090 Laptop with 64 GB, the cap reached at a 45.3
        // GB tier, #67) the tier below shrinks to fit instead of the start failing on them after it
        /* DPCT1048: The original value cudaHostAllocDefault is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        if (DPCT_CHECK_ERROR(
                F->upd_key_h = sycl::malloc_host<int>(
                    FastState::kMaxUpd, dpct::get_in_order_queue())) != 0 ||
            DPCT_CHECK_ERROR(
                F->upd_val_h = sycl::malloc_host<unsigned long long>(
                    FastState::kMaxUpd, dpct::get_in_order_queue())) != 0 ||
            DPCT_CHECK_ERROR(
                F->upd_key_d = sycl::malloc_device<int>(
                    FastState::kMaxUpd, dpct::get_in_order_queue())) != 0 ||
            DPCT_CHECK_ERROR(
                F->upd_val_d = sycl::malloc_device<unsigned long long>(
                    FastState::kMaxUpd, dpct::get_in_order_queue())) != 0) {
            err = "glm fast: the table update buffers did not allocate";
            return false;
        }
        F->stage.assign((size_t) g.n_exp_used, nullptr);
        for (auto& sbuf : F->stage)
            /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
            if (DPCT_CHECK_ERROR(sbuf = (unsigned char *)sycl::malloc_host(
                                     sstride, dpct::get_in_order_queue())) !=
                0) {
                err = "glm fast: pinned disk staging did not allocate";
                return false;
            }
        F->stage_bytes = sstride;
        // at a pinning cap's first refusal the room left under it is measured (pin_room), and from there on each class
        // takes its planned share of what is left - less the room kept above the tier (glmfast::pin_cap_room: 512 MB;
        // a discrete AMD card under Windows a tenth of the cap, #924 - until the cap is reached, of what is pinned)
#if defined(MAYA_USE_HIP) && defined(_WIN32)
        const bool amd_room = !F->unified_memory;
#else
        const bool amd_room = false;
#endif
        static const int64_t room_mb = getenv("MAYA_GLM_PIN_ROOM_MB") ? std::atoll(getenv("MAYA_GLM_PIN_ROOM_MB")) : -1;
        int64_t pin_left = -1, pin_cap = -1;
        const auto pin_keep = [&]() {
            return glmfast::pin_cap_room(amd_room, pin_cap >= 0 ? pin_cap : g_pin_held, room_mb);
        };
        const auto share = [&](size_t c) {
            int64_t planned = 0;
#pragma unroll
            for (size_t k = c; k < cls_n.size(); ++k) planned +=
                cls_n[k] * (int64_t)cls_stride[k];
            return glmfast::pin_cap_share(pin_left, pin_keep(), planned, cls_n[c]);
        };
        // a cap measured before the expert pool (#924): every class sized under it from the start, less what was pinned
        // since (the table updates, the staging) - no pin after the pool goes up to a refusal
        if (pre_more >= 0) {
            pin_left = glmfast::pin_left_since(pre_more, g_pin_held - pre_held + pre_small);
            pin_cap = g_pin_held + pin_left;
            std::fprintf(stderr, "glm fast: CUDA%d a pinning cap: %.2f GB more pin (measured before the expert pool), %s "
                                 "(%.2f GB kept free above it)\n",
                         dev_, (double) pin_left / 1073741824.0,
                         balanced_ram ? "mandatory RAM slots retained" : "the RAM tier sized to it",
                         (double) pin_keep() / 1073741824.0);
        }
        bool pre_refused = false;
        // a class pinned in pieces of at most MAYA_GLM_PIN_PIECE_MB (Windows: 1024 by default; 0: one block, as on
        // Linux): a block of many GB takes far more of Windows' per-process pinning budget than its size - 61 GB pin in
        // 1 GB pieces where the largest single block is ~21 GB - so a 2-GPU split's first part left its second 0 GB and
        // the start failed (#417)
        static const int64_t piece_mb = getenv("MAYA_GLM_PIN_PIECE_MB") ? std::atoll(getenv("MAYA_GLM_PIN_PIECE_MB"))
#ifdef _WIN32
                                                                          : 1024;
#else
                                                                          : maya::gpuport::held_piece_mb(dpct::get_in_order_queue());
#endif
        const auto pin_tier = [&](FastState::RamClass& R, int64_t n) -> void* {
            /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
            unsigned int pflags = 0;
#if defined(MAYA_USE_HIP)
            if (auto_helper_dev_ >= 0 || getenv("MAYA_GLM_EXPERT_HELPER") != nullptr)
                pflags = cudaHostAllocPortable | cudaHostAllocMapped | hipHostMallocNonCoherent;
#endif
            if (R.per_part <= 0) {
                void* q = nullptr;
                return pin_alloc(&q, (size_t)n * R.stride, pflags) == 0
                           ? q
                           : nullptr;
            }
            R.parts.clear();
            for (int64_t s = 0; s < n; s += R.per_part) {
                void* q = nullptr;
                const size_t bytes = (size_t) std::min<int64_t>(R.per_part, n - s) * R.stride;
                if (pin_alloc(&q, bytes, pflags) != 0) {
#pragma unroll
                    for (size_t i = 0; i < R.parts.size(); ++i)
                        pin_free(R.parts[i], (size_t) std::min<int64_t>(R.per_part, n - (int64_t) i * R.per_part) * R.stride);
                    R.parts.clear();
                    return nullptr;
                }
                R.parts.push_back((uint8_t*) q);
            }
            return R.parts.empty() ? nullptr : R.parts[0];
        };
        // The SYCL port, MAYA_GLM_EXPERT_HELPER=link: the shared tier as the loop above takes a pinned one, a held
        // block a piece with the descriptor the helper program inherits. A piece that is refused ends the start, as
        // maya's refused block does.
        const auto shared_tier = [&](FastState::RamClass& R, int64_t n) -> void* {
            R.parts.clear();
            const int64_t per = R.per_part > 0 ? R.per_part : n;
            for (int64_t s = 0; s < n; s += per) {
                void* const q = maya::core::hlink::shared_alloc((size_t) std::min<int64_t>(per, n - s) * R.stride);
                if (q == nullptr) return nullptr;
                R.parts.push_back((uint8_t*) q);
            }
            return R.parts.empty() ? nullptr : R.parts[0];
        };
        const auto unpin_tier = [&](FastState::RamClass& R, void* p, int64_t n) {
            if (R.per_part <= 0) {
                pin_free(p, (size_t) n * R.stride);
                return;
            }
#pragma unroll
            for (size_t i = 0; i < R.parts.size(); ++i)
                pin_free(R.parts[i], (size_t) std::min<int64_t>(R.per_part, n - (int64_t) i * R.per_part) * R.stride);
            R.parts.clear();
        };
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
        bool win_steps = false;   // (the automatic tier held under Windows' budget: its pins step down, below)
#endif
        for (size_t c = 0; c < cls_stride.size() && wsum > 0; ++c) {
            auto& R = F->rc[c];
            R.stride = cls_stride[c];
            R.per_part = piece_mb > 0 ? (int) std::max<int64_t>(1, (piece_mb << 20) / (int64_t) R.stride) : 0;
            int64_t n = cls_n[c];
            const int64_t cap = cls_cap[c];
            // Do not retry below mandatory lending/spare capacity in balanced resident mode.
            const int64_t least = balanced_ram ? cls_required[c] : std::min<int64_t>(16, cap);
            if (!balanced_ram && pin_left >= 0) n = std::max(least, std::min(n, share(c)));
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
            // Windows with an NVIDIA card: a class (and the room kept above it) past the process's pinning budget has
            // the cap measured now, under that budget, instead of after its pin is refused - on an RTX 3090 under
            // Windows 10 that refusal left the device unusable, and the start failed at any tier but a fixed one under
            // the cap (#1366).  The same search as after a refusal (below), so the tier comes out the same; a class
            // under the budget pins as before
            // The automatic tier (no MAYA_GLM_RAM_GB, no --glm-ram): never sized to the whole budget left - the
            // budget is an estimate, and on that RTX 3090 a tier of 41.50 GB against 41.68 GB left did not allocate
            // where 41.00 GB set by hand did (#1366 follow-up).  A margin of max(1.5 GB, 3%) stays under it
            // (winpin::cap), the budget is not probed (each probe pinned up to it and freed again), and a refused pin
            // is followed by steps down while the card still takes an allocation (below)
            if (!balanced_ram && pin_left < 0 && pre_more < 0 && !fixed_ram && ram_budget_ < 0) {
                uint64_t wb = 0, wu = 0;
                const bool have = glm_pin_budget(dev_, wb, wu);
                const int64_t cap_b = have && wb != 0 ? (int64_t) maya::core::winpin::cap(wb, wu) : -1;
                if (cap_b >= 0 && n * (int64_t) R.stride + pin_keep() > cap_b) {
                    int64_t planned = 0;
                    for (size_t k = c; k < cls_n.size(); ++k) planned += cls_n[k] * (int64_t) cls_stride[k];
                    pin_left = std::min<int64_t>(planned + glmfast::pin_cap_room(amd_room, g_pin_held + planned, room_mb),
                                                 cap_b);
                    pin_cap = g_pin_held + pin_left;
                    win_steps = true;
                    std::fprintf(stderr, "glm fast: CUDA%d a pinning cap: %.2f GB more pin (Windows' budget for this "
                                         "process %.2f GB, %.2f GB of it in use, %.2f GB of it kept unpinned), the RAM "
                                         "tier sized to it (%.2f GB kept free above it)\n",
                                 dev_, (double) pin_left / 1073741824.0, (double) wb / 1073741824.0,
                                 (double) wu / 1073741824.0,
                                 (double) maya::core::winpin::margin(wb > wu ? wb - wu : 0) / 1073741824.0,
                                 (double) pin_keep() / 1073741824.0);
                    n = std::max(least, std::min(n, share(c)));
                }
            }
            if (!balanced_ram && pin_left < 0 && pre_more < 0) {
                uint64_t wb = 0, wu = 0;   // (the WDDM budget and what of it is in use)
                const bool have = glm_pin_budget(dev_, wb, wu);
                if (glmfast::pin_plan_over_budget(n * (int64_t) R.stride + pin_keep(), have, wb, wu)) {
                    int64_t planned = 0;
                    for (size_t k = c; k < cls_n.size(); ++k) planned += cls_n[k] * (int64_t) cls_stride[k];
                    pin_left = pin_room(planned + glmfast::pin_cap_room(amd_room, g_pin_held + planned, room_mb), dev_);
                    pin_cap = g_pin_held + pin_left;
                    std::fprintf(stderr, "glm fast: CUDA%d a pinning cap: %.2f GB more pin (Windows' budget for this "
                                         "process %.2f GB, %.2f GB of it in use), the RAM tier sized to it (%.2f GB "
                                         "kept free above it)\n",
                                 dev_, (double) pin_left / 1073741824.0, (double) wb / 1073741824.0,
                                 (double) wu / 1073741824.0, (double) pin_keep() / 1073741824.0);
                    n = std::max(least, std::min(n, share(c)));
                }
            }
#endif
            void* p = nullptr;
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
            // The automatic tier held under Windows' budget (above): a class's pins - the tier, then the room kept
            // above it - and, should Windows refuse them all the same, 1/32 less a try (at least 512 MB) for the first
            // four, then 1/8 less, while the card still takes an allocation.  Where it does not (the RTX 3090 of
            // #1366: after a refused pin it took none, of any size), no smaller size is tried: the start ends in one
            // line naming the setting that keeps the tier under the refusal
            if (win_steps && !maya::core::hlink::wanted()) {
                const int64_t keep = pin_keep();
                const auto st = maya::core::winpin::pin_step_down(n, least, (int64_t) R.stride,
                    [&](int64_t m) {
                        if ((p = pin_tier(R, m)) == nullptr) {
                            (void)0;
                            return false;
                        }
                        bool room_ok = false;
                        if (keep != (int64_t) kPinRoom) {
                            room_ok = pin_room(keep, dev_) >= keep;
                        } else if (void* room = nullptr; pin_alloc(&room, kPinRoom, cudaHostAllocDefault) == cudaSuccess) {
                            pin_free(room, kPinRoom);
                            room_ok = true;
                        }
                        if (room_ok) return true;
                        (void)0;
                        unpin_tier(R, p, m);
                        p = nullptr;
                        return false;
                    },
                    [&]() {
                        void* q = nullptr;
                        if (cudaMalloc(&q, (size_t) 1 << 20) != cudaSuccess) {
                            (void)0;
                            return false;
                        }
                        cudaFree(q);
                        return true;
                    });
                if (st.end == maya::core::winpin::PinEnd::Dead) {
                    // (the tier's bytes with this class's refused size: what MAYA_GLM_RAM_GB counts)
                    const double asked = ((double) F->ram_bytes + (double) st.n * (double) R.stride) / 1073741824.0;
                    char m[480];
                    std::snprintf(m, sizeof m, "glm fast: Windows refused to pin the RAM tier's %.2f GB under its "
                                  "budget, and the card takes no allocation after that refusal (not a lack of VRAM) - "
                                  "MAYA_GLM_RAM_GB=%d in the config's \"env\" keeps the RAM tier under it",
                                  asked, maya::core::winpin::suggest_gb(asked));
                    err = m;
                    return false;
                }
                if (st.end == maya::core::winpin::PinEnd::Pinned) {
                    if (st.refused >= 0)
                        std::fprintf(stderr, "glm fast: CUDA%d Windows refused the RAM tier's %.2f GB under its budget; "
                                             "%.2f GB pinned instead (%d tries)\n",
                                     dev_, (double) st.refused * (double) R.stride / 1073741824.0,
                                     (double) st.n * (double) R.stride / 1073741824.0, st.tries);
                    n = st.n;
                } else {
                    p = nullptr;
                }
            } else
#endif
            // a refusal near a pinning cap: the size measured (above), and should that be refused too, 1/32 less a
            // try for the first four (a tier just over a cap loses ~3%, not the 12% of a 7/8 step), then 1/8 less
            for (int tries = 0; n >= least; ++tries) {
                RowLayout rl{R.stride, 0, 0, 0};   // (a layer of this class: its blob's parts, for ROW_HALVES)
                for (int il2 = l0_; il2 < lt_; ++il2)
                    if (F->L[(size_t) il2].moe && F->layer_rc[(size_t) il2] == (int) c && !F->L[(size_t) il2].exl3) {
                        rl = {R.stride, F->L[(size_t) il2].gu_bytes, F->L[(size_t) il2].down_off, F->L[(size_t) il2].blob};
                        break;
                    }
                // MAYA_GLM_EXPERT_HELPER=link: the tier in shared memory, which the helper program maps too. The
                // port takes it in pieces, a held block each (shared_tier)
                if (maya::core::hlink::wanted()) {
                    if ((p = shared_tier(R, n)) != nullptr) break;
                    err = "glm helper link: the shared RAM tier did not "
                          "allocate or register";
                    return false;
                }
                if ((p = numa_pinned((size_t) n * R.stride, rl.gu > 0 ? &rl : nullptr)) != nullptr) {   // (over every socket: numa_pinned)
                    R.registered = true;
                    R.per_part = 0;   // (one mapping)
                    break;
                }
                if ((p = pin_tier(R, n)) != nullptr) {
                    // (a cap measured before the pool: the class was sized under it with the room kept - not probed
                    // here, where a refusal would break a Radeon under Windows, #924)
                    if (pre_more >= 0 && !balanced_ram) break;
                    // ... and leave room under the cap: a pageable copy needs pinned buffers of the driver's own, and
                    // with two tiers pinned right up to it the warmed tables' upload failed (#105).  512 MB more that
                    // will not pin: a step less.  (A larger room is probed in pieces, pin_room.)
                    const int64_t keep = pin_keep();
                    if (keep != (int64_t) kPinRoom) {
                        if (pin_room(keep, dev_) >= keep) break;
                    /* DPCT1048: The original value cudaHostAllocDefault is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
                    } else if (void *room = nullptr;
                               pin_alloc(&room, kPinRoom, 0) == 0) {
                        pin_free(room, kPinRoom);
                        break;
                    }
                    /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                    unpin_tier(R, p, n);
                }
                /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                p = nullptr;
                if (pre_more >= 0 && !pre_refused) {
                    pre_refused = true;
                    std::fprintf(stderr, "glm fast: WARNING - CUDA%d: Windows refused the RAM tier's %.2f GB under the "
                                         "pinning cap measured before the expert pool (it moved since); on a Radeon "
                                         "this can stop the start (\"unspecified launch failure\") - if it does, set "
                                         "MAYA_GLM_RAM_GB a few GB under that cap\n",
                                 dev_, (double) n * (double) R.stride / 1073741824.0);
                }
                if (pin_left < 0) {
                    int64_t planned = 0;
                    for (size_t k = c; k < cls_n.size(); ++k) planned += cls_n[k] * (int64_t) cls_stride[k];
                    pin_left = pin_room(planned + glmfast::pin_cap_room(amd_room, g_pin_held + planned, room_mb), dev_);
                    pin_cap = g_pin_held + pin_left;
                    std::fprintf(stderr, "glm fast: CUDA%d a pinning cap: %.2f GB more pin, %s (%.2f GB kept free "
                                         "above it)\n",
                                 dev_, (double) pin_left / 1073741824.0,
                                 balanced_ram ? "mandatory RAM slots retained" : "the RAM tier sized to it",
                                 (double) pin_keep() / 1073741824.0);
                    if (!balanced_ram) {
                        const int64_t fit = share(c);
                        if (fit < n) {
                            n = std::max(least, fit);
                            continue;
                        }
                    }
                }
                const int64_t less = tries < 4 ? n * 31 / 32 : n * 7 / 8;
                n = (n > least && less < least) ? least : less;
            }
            if (p != nullptr && pin_left >= 0) pin_left = std::max<int64_t>(0, pin_left - n * (int64_t) R.stride);
            if (p == nullptr) {
                err = "glm fast: the pinned RAM tier did not allocate";
                return false;
            }
            R.base = (uint8_t*) p;
            R.n = (int) n;  // track ownership before a strict-capacity failure, so cleanup can free it
            if (balanced_ram) {
                uint64_t b = 0, u = 0;
                if (glm_pin_budget(dev_, b, u))
                    std::fprintf(stderr, "glm pin allocated: class %zu slots=%lld Budget=%llu CurrentUsage=%llu\n", c,
                                 (long long) n, (unsigned long long) b, (unsigned long long) u);
            }
            const int64_t required_cap = balanced_ram ? cls_required[c] : cap;
            // (an APU whose pool holds every expert keeps a staging-only tier: no expert is outside VRAM to hold)
            if (F->ram_resident && !staging_only && n < required_cap) {
                err = "glm fast: --glm-ram-resident: the RAM tier cannot hold every non-VRAM expert (class " +
                      std::to_string(c) + ": " + std::to_string(n) + " of " + std::to_string(required_cap) +
                      " slots pinned; raise MAYA_GLM_RAM_GB, its headroom, or lower --max-context)";
                return false;
            }
            R.key.assign((size_t) n, -1);
            R.st.assign((size_t) n, FastState::kRFree);
            R.tick.assign((size_t) n, 0);
            F->ram_bytes += (size_t) n * R.slot_bytes();
        }
        if (split_load_ != nullptr) split_load_->pass_pin(part_);
        if (split_load_ == nullptr && !staging_only && ram_budget_ < 0 && remaining >= 0) {
            remaining = std::max<int64_t>(0, remaining - (int64_t) F->ram_bytes);
            remaining_layers -= n_moe;
        }
        // pinned memory cannot be swapped out: say so when what is left free is short of the headroom (a parallel
        // load: once every part has pinned, ram_left_check)
        if (!staging_only && !fixed_ram && ram_budget_ < 0 && split_load_ != nullptr) {
            F->ram_check_head = head_b;
        } else if (!staging_only && !fixed_ram && ram_budget_ < 0) {
            const int64_t left = avail_ram_now();
            if (left > 0 && left - unseen_pf < head_b / 2)
                std::fprintf(stderr, "glm fast: WARNING - CUDA%d: %.1f GB of RAM free after its RAM tier, and the prompt "
                                     "path still pins up to %.1f GB: if the system swaps or stalls, set "
                                     "MAYA_GLM_RAM_GB lower\n", dev_, (double) left / 1073741824.0,
                             (double) unseen_pf / 1073741824.0);
        }
        int64_t ram_slots = 0;
        for (auto& R : F->rc) ram_slots += R.n;
        std::fprintf(stderr, "glm fast: CUDA%d RAM tier %.2f GB pinned, %lld slots\n", dev_,
                     (double) F->ram_bytes / 1073741824.0, (long long) ram_slots);
        if (F->ram_resident) {
            if (balanced_ram)
                std::fprintf(stderr, "glm fast: CUDA%d RAM-resident mode: mandatory lending/spares reserved; "
                                     "optional slack budgeted; disk evictions are OFF\n", dev_);
            else
                std::fprintf(stderr, "glm fast: CUDA%d RAM-resident mode: every non-VRAM expert gets a slot (+%d slack/layer); disk evictions are OFF\n",
                             dev_, F->ram_slack);
        }
        // the prompt path's lend cap (Strata's, from the share of the expert bytes held pinned), now that it is known
        if (pf_ != nullptr) {
            double held = (double) F->ram_bytes, all = 0;
            for (int il = l0_; il < lt_; ++il)
                if (F->L[(size_t) il].moe) {
                    const auto& P = F->lp[(size_t) il];
                    all += (double) g.n_expert * (double) P.stride;
                    held += (double) std::min(g.n_expert, P.n) * (double) P.stride;
                }
            prefill_settle(all > 0 ? std::min(1.0, held / all) : 1.0);
        }
        for (int il = l0_; il < lt_; ++il)
            if (F->L[(size_t) il].moe) F->all_bytes += (size_t) g.n_expert * (size_t) F->lp[(size_t) il].stride;
        F->upd_at.assign((size_t) (2 * F->n_keys + NL * gf::kSpares), 0);
        F->upd_gen.assign(F->upd_at.size(), 0u);
        // disk reads: three slices per expert in parallel, through the staging above when the RAM tier has no free slot
        F->workers.reset(new Workers(8));
        // MAYA_GLM_DISK_SKIP_FROM=<n>: a trunk expert at route rank >= n that is in neither VRAM nor the RAM tier is
        // left out of the token instead of read from the disk (an approximation: off by default).  Where the experts do
        // not fit in VRAM + RAM the disk reads are most of a token (a 3090 + 60 GB RAM beside one SATA SSD: ~13 reads,
        // 155 of 190 ms) and they fall on the low ranks (ranks 4-7 held 63% of them in a chat).
        if (const char* v = getenv("MAYA_GLM_DISK_SKIP_FROM")) F->disk_skip_from = std::max(0, std::min(8, std::atoi(v)));
        // MAYA_GLM_DISK_SKIP_W=<share>: also, at any rank, a disk-only expert whose share of the route's weights is
        // below this (the route's rank follows score + bias, the weight the score alone)
        if (const char* v = getenv("MAYA_GLM_DISK_SKIP_W")) F->disk_skip_w = (float) std::max(0.0, std::atof(v));
        // MAYA_GLM_MISS_SKIP_W=<share> (changes the answers): a routed expert NOT IN VRAM whose share of the route's
        // weights is below this is left out (no PCIe fetch, no CPU work), on layers from MAYA_GLM_MISS_SKIP_FROM
        // (default 0) on; a request's strata_tune miss_skip_w / miss_skip_from override both for it - TRUNK_KEEP's
        // idea by weight instead of rank.  GLM-5.3's late layers take it far better than its early ones (Maya-S24 on an
        // RTX 3090, layers 23+: 0.12 / 0.14 / 0.16 -> KL 0.037 / 0.052 / 0.075 against the full model, decode +7-13%)
        if (const char* v = getenv("MAYA_GLM_MISS_SKIP_W")) F->miss_w = (float) std::max(0.0, std::min(1.0, std::atof(v)));
        if (const char* v = getenv("MAYA_GLM_MISS_SKIP_FROM")) F->miss_from = std::max(0, std::atoi(v));
        if (F->miss_w > 0.0f)
            std::fprintf(stderr, "glm fast: CUDA%d light misses left out: weight share < %.3f on layers %d+ (changes the "
                                 "answers)\n", dev_, F->miss_w, F->miss_from);
        // LOOKAHEAD: the predictions per layer, a load state per RAM slot, and the reader threads
        if (const char* ah = getenv("MAYA_GLM_AHEAD")) F->n_ahead = std::max(0, std::min(gf::kAhead, std::atoi(ah)));
        if (g.n_expert > 512) F->n_ahead = 0;
        const char* ahr = getenv("MAYA_GLM_AHEAD_READ");
        F->ahead_read = F->n_ahead > 0 && (ahr == nullptr || std::atoi(ahr) != 0);
        std::array<std::array<short, 8>, gf::kAhead> none;
        for (auto& r : none) r.fill(-1);
        F->ah_pred.assign((size_t) NL, none);
        for (auto& R : F->rc) {
            F->rload.emplace_back(new std::atomic<uint64_t>[(size_t) R.n]);
            for (int s = 0; s < R.n; ++s) F->rload.back()[(size_t) s].store(0);
        }
        if (F->ahead_read)
            for (int i = 0; i < 2; ++i) F->ah_th.emplace_back([this] { fast_ahead_reader(); });
        const char* wv = getenv("MAYA_GLM_WARM");
        if ((wv == nullptr || std::atoi(wv) != 0) && !fast_warm(err)) return false;
#ifdef _WIN32
        // #56: which node the tier drew this start - visibility only, the engine cannot place it.  Only on a PC with two
        // NUMA nodes or more: on one node it tells nothing, and its "node 0 of 2 seen" (2: the tier's blocks, one an
        // expert size) read as two nodes to single-socket users (#114, #129, #147)
        if (ULONG highest_node = 0; GetNumaHighestNodeNumber(&highest_node) && highest_node > 0) {
            int tier_node = -1, seen = 0;
            bool agree = true;   // arenas on different nodes: no line
            for (const auto& R : F->rc)
                if (R.base != nullptr && R.n > 0) {
                    const int node = win_arena_node(R.base, R.part_slots(0) * R.stride);
                    if (node < 0) continue;
                    agree = agree && (tier_node < 0 || node == tier_node);
                    tier_node = node;
                    ++seen;
                }
            if (tier_node >= 0 && seen > 0 && agree) {
                int host_node = -1;
#if !defined(MAYA_USE_HIP)
                // cudaDevAttrHostNumaId (134) by its value: CUDA 12.0 and 12.1 do not name it
                if (cudaDeviceGetAttribute(&host_node, (cudaDeviceAttr) 134, dev_) != cudaSuccess || host_node < 0) {
                    host_node = -1;   // not reported on Volta + 582.78
                    (void) (void)0;   // the failed query's error must not reach a later launch check
                }
#endif
                std::fprintf(stderr, "glm fast: CUDA%d the RAM tier sits on node %d of %d seen%s\n",
                             dev_, tier_node, seen,
                             host_node >= 0 && host_node != tier_node
                                 ? (std::string(" (the GPU's host node is ") + std::to_string(host_node) +
                                    ": every RAM-tier fetch crosses the socket link)").c_str()
                                 : "");
            }
        }
#endif
        // RAM-resident mode is all-or-nothing: after the warm, every expert must be in VRAM or the RAM tier -
        // one that fits neither would be read from disk at runtime (MAYA_GLM_WARM=0 fills on demand: no check)
        if (F->ram_resident && (wv == nullptr || std::atoi(wv) != 0)) {
            int uncovered = 0, total = 0;
            for (int il = l0_; il < lt_; ++il) {
                if (!F->L[(size_t) il].moe) continue;
                total += g.n_expert;
                for (int e = 0; e < g.n_expert; ++e) {
                    const size_t key = (size_t) il * g.n_expert + e;
                    // (a planned helper computes its experts in decode wherever a prompt takes them from - but ssd reads the pack)
                    const bool helper = F->helper_planned && F->helper_prompt != maya::core::hlink::Prompt::Ssd &&
                                       F->helper.owns((int) key);
                    uncovered += F->slot_of[key] < 0 && F->ram_of[key] < 0 && !helper;
                }
            }
            if (uncovered > 0) {
                err = "glm fast: --glm-ram-resident: " + std::to_string(uncovered) +
                      " experts fit neither tier after the warm - raise MAYA_GLM_RAM_GB or lower --max-context" +
                      std::string(F->helper_planned && F->helper_prompt == maya::core::hlink::Prompt::Ssd
                                      ? " (MAYA_GLM_HELPER_PROMPT=ssd reads a helper's experts from the pack while a prompt runs: "
                                        "p2p or helper keeps them off the disk)"
                                      : "");
                return false;
            }
            F->ram_resident_warm = true;
            std::fprintf(stderr, "glm fast: CUDA%d RAM-resident verified: all %d experts are in VRAM or pinned RAM\n",
                         dev_, total);
        }
        F->lane_pending = true;
        // (a layer split checks its helpers once every part's is open: load_pack_split)
        if (!defer_lane_ && (!fast_setup_finish(err) || (n_parts_ == 1 && !fast_helper_check(err)))) return false;
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// A parallel split load checks the free RAM once every part has pinned its tier (a part's own check would see the
// others half pinned)
void Glm5Model::ram_left_check() const {
    for (const Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        const FastState* F = m->fast_;
        if (F == nullptr || F->ram_check_head <= 0) continue;
        const int64_t left = avail_ram_now();
        if (left > 0 && left < F->ram_check_head / 2)
            std::fprintf(stderr, "glm fast: WARNING - %.1f GB of RAM free after the split's RAM tiers: if the system "
                                 "swaps or stalls, set MAYA_GLM_RAM_GB lower\n", (double) left / 1073741824.0);
        return;
    }
}

static std::vector<int> cpu_list_env(const std::string& name);

bool Glm5Model::fast_setup_finish(std::string& err) {
    FastState* F = fast_;
    if (F == nullptr || !F->lane_pending) return true;
    F->lane_pending = false;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    if (!fast_cpu_lane_setup(err)) return false;   // keep the existing CPU pool/calibration for batched prefill
    if (n_parts_ == 1 && split_next_ == nullptr) (void) slot_bounce();   // AMD: at start-up (a split's: at its first switch)
    const char* h = getenv("MAYA_GLM_EXPERT_HELPER");
    if ((h != nullptr && h[0] != '\0') || auto_helper_dev_ >= 0)
        if (!fast_helper_setup(err)) return false;
    F->svc = std::thread([this] { fast_service(); });
    const std::vector<int> svc_cpus = cpu_list_env("MAYA_GLM_SVC_CPUS" + std::to_string(dev_));
    glmfast::pin_thread(F->svc.native_handle(), svc_cpus.empty() ? F->cpu_pin : svc_cpus);   // (the CPU lane's last worker: on its pool's node)
    return true;
}

// MAYA_GLM_HELPER_PROMPT = ssd | p2p | helper with a DISCRETE linked helper (glm_helper_link.hpp; ram, or nothing, is
// the first flow - fast_helper_setup_tiered, the helper after the tier is pinned; an integrated helper reads the tier
// in place, none of this is for it).  The helper is asked for its VRAM BEFORE the RAM tier is sized, and takes each
// layer's next-ranked experts after the pool's - round-robin over the layers, as the tier is filled - until that VRAM
// is used (helper_n_layer).  The tier is then sized for what neither the pool nor the helper holds: no host copy of a
// helper's expert is kept, and a prompt takes such an expert from the pack (ssd), out of the helper's VRAM through the
// link (p2p) or computed there (helper).  The link stays open, reserved and empty, until the warm streams the experts
// into it (fast_warm) - or fast_helper_setup, without a warm.
bool Glm5Model::fast_helper_plan(std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const char* word = getenv("MAYA_GLM_HELPER_PROMPT");
    F->helper_n_layer.assign((size_t) g.n_layers + 1, 0);
    if (word == nullptr || word[0] == '\0') return true;
    if (!maya::core::hlink::prompt_from(word, F->helper_prompt)) {
        err = std::string("glm fast: MAYA_GLM_HELPER_PROMPT=") + word + " is none of ram, ssd, p2p, helper";
        return false;
    }
    if (F->helper_prompt == maya::core::hlink::Prompt::Ram) return true;
    // (an EXL3 pack's experts are read by other calls than these paths make: the three-part reads of the reader and
    // of the fill, and the helper program's EXL3 prompt path names an expert by its address in the tier)
    if (exl3_) {
        err = std::string("glm fast: MAYA_GLM_HELPER_PROMPT=") + word + " does not take an EXL3 pack";
        return false;
    }
    if (!maya::core::hlink::wanted()) {
        err = std::string("glm fast: MAYA_GLM_HELPER_PROMPT=") + word + " is for a linked helper (MAYA_GLM_EXPERT_HELPER=link)";
        return false;
    }
    if (!fast_helper_rules(maya::core::GlmExpertHelper::kLinkDevice, err)) return false;
    if (!F->helper.open(maya::core::GlmExpertHelper::kLinkDevice, g.n_embd, g.n_ff_exp, {}, err)) return false;
    if (F->helper.integrated()) {
        F->helper.close();
        std::fprintf(stderr, "glm helper: an integrated helper reads the RAM tier in place - MAYA_GLM_HELPER_PROMPT=%s is "
                             "not for it; the tier is planned as before\n", word);
        F->helper_prompt = maya::core::hlink::Prompt::Ram;
        return true;
    }
    // (the request is left open: the helper answers what its VRAM holds)
    if (!F->helper.reserve(F->n_keys, (size_t) 1 << 60, err)) return false;
    const int NL = g.n_layers + 1;
    std::vector<int> next((size_t) NL, 0);   // the expert of each layer the helper's would come after: the pool's last taken, or past the end
    for (int il = l0_; il < lt_; ++il) {
        const auto& ly = F->L[(size_t) il];
        // (every insert of a planned helper travels through the link's stage)
        if (ly.moe && ly.blob > maya::core::hlink::kStage) {
            err = std::string("glm fast: MAYA_GLM_HELPER_PROMPT=") + word + ": an expert of layer " + std::to_string(il) +
                  " is larger than the link's stage (" + std::to_string(maya::core::hlink::kStage >> 20) + " MiB)";
            return false;
        }
        next[(size_t) il] = ly.moe && gf::moe_supported(ly.gu_type) && gf::moe_supported(ly.d_type)
                               ? glmfast::warm_pool_slots(F->unified_memory, F->lp[(size_t) il].n, g.n_expert, gf::kSpares)
                               : g.n_expert;
    }
    size_t left = F->helper.available();
    int experts = 0;
    const size_t room = left;
    for (bool progress = true; progress;) {
        progress = false;
        for (int il = l0_; il < lt_; ++il) {
            if (next[(size_t) il] >= g.n_expert) continue;
            const size_t stride = (F->L[(size_t) il].blob + 4095u) & ~(size_t) 4095u;
            if (stride > left) continue;
            left -= stride;
            ++next[(size_t) il];
            ++F->helper_n_layer[(size_t) il];
            ++experts;
            progress = true;
        }
    }
    F->helper_planned = true;
    std::fprintf(stderr, "glm helper: CUDA%d's linked helper (a discrete card) takes %d experts, %.2f GiB of the %.2f GiB "
                         "its VRAM holds, before the RAM tier is sized (MAYA_GLM_HELPER_PROMPT=%s): the tier holds only what "
                         "neither the pool nor the helper holds\n",
                 dev_, experts, (double) (room - left) / 1073741824.0, (double) room / 1073741824.0, word);
    return true;
}

// What an expert helper needs of this part (fast_helper_plan, fast_helper_setup): its device its own - not a trunk GPU
// or a part of the split - native GGUF experts (up to 8 per route), and an EXL3 pack's only with MAYA_GLM_HELPER_EXL3=1
// (opt-in, as DS4_HELPER_EXL3): the helper then owns the mul1 (cb 2) layers' experts - those the CPU lane's kernel
// takes, whose answer the device adds (cpu_fmt, fast_helper_setup)
bool Glm5Model::fast_helper_rules(int device, std::string& err) const {
    const char* hx = getenv("MAYA_GLM_HELPER_EXL3");
    const bool exl3_helper = exl3_ && hx != nullptr && std::strcmp(hx, "1") == 0;
    if (device == dev_ || std::find(split_devs_.begin(), split_devs_.end(), device) != split_devs_.end() ||
        (exl3_ && !exl3_helper) || g_.n_embd > (device == maya::core::GlmExpertHelper::kLinkDevice ? 8192 : 4096) ||
        g_.n_exp_used > 8) {
        err = "GLM expert helper: a device of its own (not a trunk GPU or a part of the split) and native GGUF experts "
              "(up to 8 per route)";
        return false;
    }
    return true;
}

// The first flow of an expert helper (no plan: MAYA_GLM_HELPER_PROMPT unset or ram, an integrated helper, a helper in
// this process): the link opens over the RAM tier once it is pinned, and takes the experts with no pool slot - those
// the tier holds, for an integrated helper, which then reads them in place; for a discrete card all of them, from the
// lead's copy, which it keeps.  resident: the experts the helper ended up holding.
bool Glm5Model::fast_helper_setup_tiered(int& resident, std::string& err) {
    FastState* F = fast_;
    // the helper's device is its own: not this part's, nor any part's of a layer split (each part opens its own
    // helper there - an integrated one aliases this part's RAM tier - over its own layers [l0_, lt_))
    const char* henv = getenv("MAYA_GLM_EXPERT_HELPER");
    const int device = maya::core::hlink::wanted() ? maya::core::GlmExpertHelper::kLinkDevice
                     : (henv != nullptr && henv[0] != '\0') ? std::atoi(henv)
                                                            : auto_helper_dev_;
    const bool a_part = device == dev_ || std::find(split_devs_.begin(), split_devs_.end(), device) != split_devs_.end();
    // an EXL3 pack's experts only with MAYA_GLM_HELPER_EXL3=1 (opt-in, as DS4_HELPER_EXL3): the helper then owns the
    // mul1 (cb 2) layers' experts - those the CPU lane's kernel takes, whose answer the device adds (cpu_fmt below)
    const char* hx = getenv("MAYA_GLM_HELPER_EXL3");
    const bool exl3_helper = exl3_ && hx != nullptr && std::strcmp(hx, "1") == 0;
    std::vector<std::pair<void*, size_t>> regions;
    for (const auto& r : F->rc)
        for (size_t i = 0; i < r.n_parts(); ++i) regions.push_back({r.part(i), r.part_slots(i) * r.stride});
    if (exl3_helper && device != maya::core::GlmExpertHelper::kLinkDevice) {   // (a linked helper: its own program's GPU)
        // a Pascal helper (sm_61 / 62: FP16 at 1/64 of its F32 rate) decodes with legacy-f32 - v1.1.8's kernels, the
        // same bits, ~5.5x faster there (a P4000, 6 experts: 3.87 -> 0.69 ms) - unless MAYA_GLM_EXL3_DECODE<n> or
        // MAYA_GLM_EXL3_DECODE names its kernels; the trunk GPUs keep their own choice
        int major = 0, minor = 0;
        major = dpct::get_device(device).get_major_version();
        minor = dpct::get_device(device).get_minor_version();
        if (major == 6 && (minor == 1 || minor == 2))
            std::fprintf(stderr, "glm helper: CUDA%d (sm_%d%d) decodes its EXL3 experts with %s\n", device, major, minor,
                         maya::kernels::exl3::prefer_legacy_f32(device)
                             ? "legacy-f32 (v1.1.8's kernels, the weights decoded in FP32: the same bits)"
                             : "the kernels MAYA_GLM_EXL3_DECODE names");
    }
    if (!F->helper.open(device, g_.n_embd, g_.n_ff_exp, regions, err, exl3_helper, dev_)) return false;
    // (an EXL3 layer's experts on the helper: mul1's, not the MTP layer's - the layers whose answer the device adds,
    // cpu_fmt.n_ff > 0 as the CPU lane sets it; the others stay with the trunk's PCIe fetch)
    const auto exl3_ok = [&](const FastState::Layer& ly) { return ly.exl3 && !ly.mtp && ly.xl.cb == 2; };
    std::vector<int> ranked;
    size_t requested = 0;
    for (int il = l0_; il < lt_; ++il) {
        const auto& ly = F->L[(size_t) il];
        if (!ly.moe) continue;
        if (ly.exl3 && !exl3_ok(ly)) {
            std::fprintf(stderr, "glm helper: layer %d's EXL3 experts stay off CUDA%d (%s)\n", il, device,
                         ly.mtp ? "the MTP layer" : ("codebook " + std::to_string(ly.xl.cb) + ", not mul1").c_str());
            continue;
        }
        if (!ly.exl3 && (!gf::moe_supported(ly.gu_type) || !gf::moe_supported(ly.d_type))) continue;
        const int c = F->layer_rc[(size_t) il];
        if (c < 0) continue;
        const auto& R = F->rc[(size_t) c];
        for (int e = 0; e < g_.n_expert; ++e) {
            const int key = il * g_.n_expert + e;
            if (F->slot_of[(size_t) key] >= 0) continue;
            const int rs = F->ram_of[(size_t) key];
            if (F->helper.integrated() && (rs < 0 || R.st[(size_t) rs] != FastState::kRHold)) continue;
            ranked.push_back(key);
            requested += R.stride;
        }
    }
    if (F->helper.integrated()) {
        // Reserve full RAM-tier capacity so experts parked by prefill_lend can be aliased without swapping.
        size_t tier_bytes = 0;
        for (const auto& R : F->rc) tier_bytes += (size_t) R.n * R.stride;
        requested = std::max(requested, tier_bytes);
    }
    if (!F->helper.reserve(F->n_keys, requested, err)) return false;
    std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) { return F->usage[(size_t) a] > F->usage[(size_t) b]; });
    for (int key : ranked) {
        const int il = key / g_.n_expert, e = key % g_.n_expert;
        auto& R = F->rc[(size_t) F->layer_rc[(size_t) il]];
        if (R.stride > F->helper.available()) continue;
        const int rs = F->ram_of[(size_t) key];
        const uint8_t* host = rs >= 0 ? R.slot((size_t) rs) : F->stage[0];
        if (rs < 0) for (int role = 0; role < 3; ++role) fast_read_part(il, e, role, F->stage[0], 0, 1);
        if (!F->helper.insert(key, host, F->L[(size_t) il].blob, R.stride, err)) return false;
        if (F->helper.integrated()) R.st[(size_t) rs] = FastState::kRHelper;
        ++resident;
    }
    return true;
}

// ---------------------------------------------------------------- the CPU lane
bool Glm5Model::fast_helper_setup(std::string& err) {
    FastState* F = fast_;
    const int device = maya::core::hlink::wanted() ? maya::core::GlmExpertHelper::kLinkDevice
                                                     : std::atoi(getenv("MAYA_GLM_EXPERT_HELPER"));
    if (!fast_helper_rules(device, err)) return false;
    // (an EXL3 layer's experts on the helper: mul1's, not the MTP layer's - the layers whose answer the device adds,
    // cpu_fmt.n_ff > 0 as the CPU lane sets it; the others stay with the trunk's PCIe fetch)
    const auto exl3_ok = [&](const FastState::Layer& ly) { return ly.exl3 && !ly.mtp && ly.xl.cb == 2; };
    int resident = 0;
    if (F->helper_planned) {
        // (MAYA_GLM_HELPER_PROMPT: fast_helper_plan opened and reserved this helper before the tier was sized, and the
        // warm streamed its experts in; without a warm they are read here, as the first flow's are)
        const auto& order = fast_warm_order();
        for (int il = l0_; il < lt_; ++il) {
            const int nv = glmfast::warm_pool_slots(F->unified_memory, F->lp[(size_t) il].n, g_.n_expert, gf::kSpares);
            const int nh = std::min(F->helper_n_layer[(size_t) il], std::max(0, g_.n_expert - nv));
            for (int j = 0; j < nh; ++j) {
                const int e = order[(size_t) il][(size_t) (nv + j)], key = il * g_.n_expert + e;
                if (F->helper.owns(key)) {
                    ++resident;
                    continue;
                }
                for (int role = 0; role < 3; ++role) fast_read_part(il, e, role, F->stage[0], 0, 1);
                if (!F->helper.insert(key, F->stage[0], F->L[(size_t) il].blob,
                                      F->rc[(size_t) F->layer_rc[(size_t) il]].stride, err))
                    return false;
                ++resident;
            }
        }
    } else if (!fast_helper_setup_tiered(resident, err)) {
        return false;
    }
    if (!glmfast::cuda_ok(
            DPCT_CHECK_ERROR(
                F->helper_owned_d = (uint8_t *)sycl::malloc_device(
                    (size_t)F->n_keys, dpct::get_in_order_queue())),
            "GLM helper ownership", err) ||
        /* DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in the original code the source host memory is pageable memory. If the memory is not pageable, call wait() on event return by memcpy API to ensure synchronization behavior. */
        !glmfast::cuda_ok(DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                              F->helper_owned_d, F->helper.owners().data(),
                              (size_t)F->n_keys).wait()),
                          "GLM helper ownership upload", err)) return false;
    F->md.helper_owned = F->helper_owned_d;
#if defined(MAYA_USE_HIP)
    if (F->helper.integrated() && !exl3_ && n_parts_ == 1) {
        std::vector<unsigned long long> hptrs;
        F->helper.fill_dev_ptrs(hptrs);
        if (cudaMalloc((void**) &F->helper_ptr_d, (size_t) F->n_keys * sizeof(unsigned long long)) == cudaSuccess &&
            cudaMemcpy(F->helper_ptr_d, hptrs.data(), (size_t) F->n_keys * sizeof(unsigned long long),
                       cudaMemcpyHostToDevice) == cudaSuccess) {
            F->md.helper_ptr = F->helper_ptr_d;
            std::vector<maya::kernels::glm_hip_mb::PeerLayerDesc> pdescs;
            for (int il = l0_; il < l1_; ++il) {
                const auto& ly = F->L[(size_t) il];
                if (!ly.moe || ly.exl3) continue;
                pdescs.push_back({ly.gu_type, ly.d_type, ly.down_off, ly.ff, g_.swiglu_exp});
            }
            std::string perr;
            (void) F->helper.peer_open(dev_, pdescs, perr);
            if (F->helper.peer_ready()) {
                if (mtp_il_ >= l0_ && mtp_il_ < lt_ && F->L[(size_t) mtp_il_].moe && !F->L[(size_t) mtp_il_].exl3) {
                    const auto& dly = F->L[(size_t) mtp_il_];
                    F->helper.peer_open_draft({dly.gu_type, dly.d_type, dly.down_off, dly.ff, g_.swiglu_exp});
                }
                if (F->peer_base_seq_d == nullptr) {
                    if (cudaMalloc((void**) &F->peer_base_seq_d, sizeof(uint32_t)) != cudaSuccess) {
                        (void) (void)0;
                        F->peer_base_seq_d = nullptr;
                    }
                }
            }
        } else {
            (void) (void)0;
            if (F->helper_ptr_d) { cudaFree(F->helper_ptr_d); F->helper_ptr_d = nullptr; }
        }
    }
#endif
    F->check_resident(l0_, lt_, g_.n_expert);
    win_lanes_stop();   // verify-window requests use the helper too, not the optional CPU window lanes
    if (F->cpu_ans_h == nullptr) {
        void* hp = nullptr;
        /* DPCT1048: The original value cudaHostAllocMapped is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(hp = (void *)sycl::malloc_host(
                                                   sizeof(gf::CpuAnswer),
                                                   dpct::get_in_order_queue())),
                              "GLM helper answer", err)) return false;
        F->cpu_ans_h = (gf::CpuAnswer*) hp;
        std::memset(hp, 0, sizeof(gf::CpuAnswer));
    }
    void* dp = nullptr;
    if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(dp = (void *)F->cpu_ans_h),
                          "GLM helper answer mapping", err) ||
        (F->cpu_seq_d == nullptr &&
         !glmfast::cuda_ok(
             DPCT_CHECK_ERROR(F->cpu_seq_d =
                                  (unsigned int *)sycl::malloc_device(
                                      64, dpct::get_in_order_queue())),
             "GLM helper sequence", err)) ||
        !glmfast::cuda_ok(
            DPCT_CHECK_ERROR(
                dpct::get_in_order_queue().memset(F->cpu_seq_d, 0, 64).wait()),
            "GLM helper sequence reset", err)) return false;
    F->md.cpu_seq = F->cpu_seq_d;
    F->md.cpu_ans = dp;
    if (F->cpu_fmt.size() != F->L.size()) F->cpu_fmt.assign(F->L.size(), maya::kernels::cpu::NativeFmt{});
    for (int il = l0_; il < lt_; ++il) {
        const auto& ly = F->L[(size_t) il];
        if (ly.moe && gf::moe_supported(ly.gu_type) && gf::moe_supported(ly.d_type)) {
            if (!maya::kernels::cpu::native_fmt(ly.gu_type, ly.d_type, g_.n_embd, g_.n_ff_exp,
                                                 F->cpu_fmt[(size_t) il], err)) return false;
        } else if (ly.moe && exl3_ok(ly)) {
            // EXL3: the device adds the host's answer (the helper's sum) only where cpu_fmt marks the layer (the
            // `lane` of fast_moe_experts, glm_window.cu, glm_rows.cu) - set exactly as fast_cpu_lane_setup does, so a
            // layer the CPU lane takes keeps the same entry, and only on the layers holding helper experts (with the
            // CPU lane off, cpu_plan 0: those layers' routes send the helper's keys to the host and nothing else)
            bool held = false;
            for (int e = 0; e < g_.n_expert && !held; ++e) held = F->helper.owns(il * g_.n_expert + e);
            if (held) {
                auto& f = F->cpu_fmt[(size_t) il];
                f.gu_type = f.d_type = maya::kernels::exl3::kTypeEXL3;
                f.n_embd = g_.n_embd;
                f.n_ff = g_.n_ff_exp;
            }
        }
    }
    F->cpu_retime = false;
    F->cal_key.clear();   // the CPU's decode timing must not re-plan the GPU helper's lane
    if (const char* ov = getenv("MAYA_GLM_HELPER_OVERLAP"); ov != nullptr && std::strcmp(ov, "1") == 0) {
        F->helper_overlap = true;
        std::fprintf(stderr, "glm helper: CUDA%d's experts run beside the CPU lane's in a route (MAYA_GLM_HELPER_OVERLAP)\n",
                     device);
    }
    if (n_parts_ > 1)
        std::fprintf(stderr, "glm helper: CUDA%d owns %d complementary experts in %.2f GiB of %s for part %d's layers "
                             "[%d, %d); CUDA%d keeps that part's trunk layers; prefill %s\n",
                     device, resident, (double) F->helper.used() / 1073741824.0,
                     F->helper.integrated() ? "mapped RAM (no extra weight copy)" : "VRAM (auto, 512 MiB headroom)",
                     part_, l0_, lt_, dev_, F->helper.pf_ready() ? "in-process exchange" : "unchanged");
    else
        std::fprintf(stderr, "glm helper: CUDA%d owns %d complementary experts in %.2f GiB of %s; "
                             "CUDA%d keeps all trunk layers and MTP; prefill %s\n",
                     device, resident, (double) F->helper.used() / 1073741824.0,
                     F->helper.integrated() ? "mapped RAM (no extra weight copy)" : "VRAM (auto, 512 MiB headroom)",
                     dev_, F->helper.pf_ready() ? "in-process exchange" : "unchanged");
    if (F->helper_planned)
        std::fprintf(stderr, "glm helper: CUDA%d's helper holds its %d experts in its VRAM alone - no tier slot has a copy: a "
                             "prompt takes them %s (MAYA_GLM_HELPER_PROMPT=%s)\n",
                     dev_, resident,
                     F->helper_prompt == maya::core::hlink::Prompt::Ssd    ? "from the pack"
                     : F->helper_prompt == maya::core::hlink::Prompt::P2p ? "out of its VRAM through the link"
                                                                         : "computed there",
                     maya::core::hlink::prompt_name(F->helper_prompt));
    return true;
}

// MAYA_GLM_HELPER_CHECK=<n> (a load-time self-check, off by default): a SAMPLE of the expert helper's work for this
// part - of each MoE layer it serves ([l0_, lt_)), up to n of the experts it owns (spread over them, n <= 8; not every
// owned expert): their bytes against the pack's own - the RAM tier's slot, or, for a helper that keeps a copy of its
// own (a discrete card: kCapOwn), that copy sent back over the link - then their weighted sum on a fixed input by the
// helper and by this part's GPU with the same kernels from the pack's bytes.  It tests the helper's keys and mapping (a
// layer split gives each part its own helper over its own layers; the split checks every part once all of them are open): a
// byte that differs, or a sum beyond 1e-5 relative (MAYA_GLM_HELPER_CHECK_TOL: a helper of another maker's kernels is not
// the same kernels - an MI50 beside a B60 differs by about 1e-4), fails the load.  Where the link has the prompt exchange
// the same experts go through its call too, a row each, and the rows summed are held to the same two references - at
// the call's own limit (MAYA_GLM_HELPER_CHECK_PROMPT_TOL, 0.1): the prompt products are not the decode call's, and on an
// MI50 with the XS pack's types they are up to 1.5 % from them, so the call is held where a fault shows (a wrong expert,
// row or weight: a large factor), not where two products differ.  Nothing
// is vacuous: a part without a helper (no
// MoE layer of its own) or whose helper owns nothing says so in its line, and the line counts the MoE layers, those
// holding helper experts and those checked (always equal).  The decode reads nothing the check touches.
bool Glm5Model::fast_helper_check(std::string &err) try {
    FastState* F = fast_;
    const char* hc = getenv("MAYA_GLM_HELPER_CHECK");
    if (F == nullptr || hc == nullptr) return true;
    const int per_layer = std::max(0, std::min(8, std::atoi(hc)));
    if (per_layer == 0) return true;
    // (the sum's limit, for a helper whose kernels are not this GPU's; the bytes are compared exactly whatever it is)
    const char* tv = getenv("MAYA_GLM_HELPER_CHECK_TOL");
    const double tol = tv != nullptr && std::atof(tv) > 0.0 ? std::atof(tv) : 1e-5;
    char tol_s[32];
    std::snprintf(tol_s, sizeof tol_s, "%g", tol);
    const char* pv = getenv("MAYA_GLM_HELPER_CHECK_PROMPT_TOL");
    const double ptol = pv != nullptr && std::atof(pv) > 0.0 ? std::atof(pv) : 0.1;
    char ptol_s[32];
    std::snprintf(ptol_s, sizeof ptol_s, "%g", ptol);
    const Glm5Geometry& g = g_;
    int moe_layers = 0;
    for (int il = l0_; il < lt_; ++il) moe_layers += F->L[(size_t) il].moe;
    if (F->helper.device() < 0) {
        std::fprintf(stderr, "glm helper check: CUDA%d part %d layers [%d, %d): NO helper (%d MoE layers) - nothing checked\n",
                     dev_, part_, l0_, lt_, moe_layers);
        return true;
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(dpct::select_device(dev_)),
                          "GLM helper check device", err)) return false;
    size_t max_blob = 0;
    for (int il = l0_; il < lt_; ++il)
        if (F->L[(size_t) il].moe) max_blob = std::max(max_blob, F->L[(size_t) il].blob);
    if (max_blob == 0 || F->stage.empty() || F->stage[0] == nullptr || F->stage_bytes < max_blob) {
        err = "GLM helper check: no staging buffer for an expert";
        return false;
    }
    uint8_t* blobs = nullptr;
    void *xq = nullptr, *hq = nullptr;
    float *x_d = nullptr, *out_d = nullptr;
    gf::MoeDev plan;
    const auto release = [&] {   // on this part's device, whatever the helper's call left current
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        sycl::free((void *) blobs, dpct::get_in_order_queue());
            sycl::free((void *) xq, dpct::get_in_order_queue());
            sycl::free((void *) hq, dpct::get_in_order_queue());
            sycl::free((void *) x_d, dpct::get_in_order_queue());
            sycl::free((void *) out_d, dpct::get_in_order_queue());
        sycl::free((void *) plan.plan_ptr, dpct::get_in_order_queue());
            sycl::free((void *) plan.plan_w, dpct::get_in_order_queue());
            sycl::free((void *) plan.cpu_flag, dpct::get_in_order_queue());
    };
    const auto fail = [&](const std::string& what) {
        if (!what.empty()) err = what;
        release();
        return false;
    };
    if (!glmfast::cuda_ok(
            DPCT_CHECK_ERROR(
                blobs = (uint8_t *)sycl::malloc_device(
                    (size_t)per_layer * max_blob, dpct::get_in_order_queue())),
            "GLM helper check blobs", err) ||
        !glmfast::cuda_ok(DPCT_CHECK_ERROR(xq = (void *)sycl::malloc_device(
                                               (size_t)g.n_embd / 32 * 36,
                                               dpct::get_in_order_queue())),
                          "GLM helper check input", err) ||
        !glmfast::cuda_ok(DPCT_CHECK_ERROR(hq = (void *)sycl::malloc_device(
                                               (size_t)8 * g.n_ff_exp / 32 * 36,
                                               dpct::get_in_order_queue())),
                          "GLM helper check rows", err) ||
        !glmfast::cuda_ok(
            DPCT_CHECK_ERROR(x_d = sycl::malloc_device<float>(
                                 (size_t)g.n_embd, dpct::get_in_order_queue())),
            "GLM helper check x", err) ||
        !glmfast::cuda_ok(
            DPCT_CHECK_ERROR(out_d = sycl::malloc_device<float>(
                                 (size_t)g.n_embd, dpct::get_in_order_queue())),
            "GLM helper check out", err) ||
        !glmfast::cuda_ok(
            DPCT_CHECK_ERROR(plan.plan_ptr =
                                 sycl::malloc_device<unsigned long long>(
                                     8, dpct::get_in_order_queue())),
            "GLM helper check plan", err) ||
        !glmfast::cuda_ok(
            DPCT_CHECK_ERROR(plan.plan_w = sycl::malloc_device<float>(
                                 8, dpct::get_in_order_queue())),
            "GLM helper check weights", err) ||
        !glmfast::cuda_ok(
            DPCT_CHECK_ERROR(plan.cpu_flag = sycl::malloc_device<int>(
                                 1, dpct::get_in_order_queue())),
            "GLM helper check flag", err) ||
        !glmfast::cuda_ok(
            DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                 .memset(plan.cpu_flag, 0, sizeof(int))
                                 .wait()),
            "GLM helper check flag", err))
        return fail("");
    // a fixed input (tests/hip/glm_expert_helper.cpp's kind of values), quantized once
    std::vector<float> x((size_t) g.n_embd), ref((size_t) g.n_embd), got((size_t) g.n_embd);
    uint32_t r = 47u;
    for (auto& v : x) {
        r = r * 1664525u + 1013904223u;
        v = (float) ((int) ((r >> 8) % 101u) - 50) * 0.01f;
    }
    dpct::queue_ptr s = F->cs;
    // (a helper that keeps its own copy sends an expert back over the link for the comparison)
    std::vector<uint8_t> fetched(F->helper.holds_by_key() ? max_blob : 0);
    std::vector<float> pf_rows((size_t) per_layer * g.n_embd);   // (the prompt path's call: a row an expert)
    int back = 0, prompt_layers = 0;
    double worst_prompt = 0.0, worst_own = 0.0;
    // (the input and the plans go on this part's stream, ordered with its kernels; the blobs come from pinned staging,
    // which cudaMemcpy finishes before it returns)
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(s->memcpy(x_d, x.data(),
                                                     x.size() * sizeof(float))),
                          "GLM helper check x", err))
        return fail("");
    gf::quantize_q8_1(x_d, xq, g.n_embd, s);
    int held = 0, layers = 0, experts = 0;
    double worst = 0.0;
    for (int il = l0_; il < lt_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (!Ly.moe) continue;
        std::vector<int> owned;
        for (int e = 0; e < g.n_expert; ++e)
            if (F->helper.owns(il * g.n_expert + e)) owned.push_back(e);
        if (owned.empty()) continue;   // (counted: held vs moe_layers in the line)
        ++held;
        const int n = std::min(per_layer, (int) owned.size());
        int keys[8];
        float w[8];
        unsigned long long ptr[8];
        for (int i = 0; i < n; ++i) {
            const int e = owned[(size_t) i * owned.size() / (size_t) n];
            keys[i] = il * g.n_expert + e;
            w[i] = (float) (i + 1) / (float) (n * (n + 1) / 2);
            for (int role = 0; role < 3; ++role) fast_read_part(il, e, role, F->stage[0], 0, 1);
            const int rs = F->ram_of[(size_t) keys[i]];
            if (rs >= 0) {
                const auto& R = F->rc[(size_t) F->layer_rc[(size_t) il]];
                if (std::memcmp(R.slot((size_t) rs), F->stage[0], Ly.blob) != 0)
                    return fail("GLM helper check: CUDA" + std::to_string(dev_) + "'s RAM tier holds other bytes than the "
                                "pack for layer " + std::to_string(il) + " expert " + std::to_string(e));
            } else if (!fetched.empty()) {
                uint8_t* dst = fetched.data();
                if (!F->helper.fetch(&keys[i], 1, &dst, err)) return fail(err);
                ++back;
                if (std::memcmp(fetched.data(), F->stage[0], Ly.blob) != 0)
                    return fail("GLM helper check: CUDA" + std::to_string(dev_) + "'s helper holds other bytes than the pack "
                                "for layer " + std::to_string(il) + " expert " + std::to_string(e));
            }
            ptr[i] = (unsigned long long) (blobs + (size_t) i * max_blob);
            /* DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in the original code the source host memory is pageable memory. If the memory is not pageable, call wait() on event return by memcpy API to ensure synchronization behavior. */
            if (!glmfast::cuda_ok(
                    DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                        blobs + (size_t)i * max_blob, F->stage[0], Ly.blob).wait()),
                    "GLM helper check upload", err))
                return fail("");
        }
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        if (!glmfast::cuda_ok(
                DPCT_CHECK_ERROR(
                    s->memcpy(plan.plan_ptr, ptr, (size_t)n * sizeof(ptr[0]))),
                "GLM helper check plan", err) ||
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            !glmfast::cuda_ok(DPCT_CHECK_ERROR(s->memcpy(
                                  plan.plan_w, w, (size_t)n * sizeof(float))),
                              "GLM helper check weights", err))
            return fail("");
        const int x3_errors = maya::kernels::exl3::launch_errors();
        if (Ly.exl3) {
            // EXL3: the trunk's decode call over the F32 input (fast_moe_experts), no CPU part, no shared expert
            maya::kernels::exl3::MoeArgs xa;
            xa.plan_ptr = plan.plan_ptr;
            xa.plan_w = plan.plan_w;
            xa.lay = Ly.xl;
            xa.k = n;
            xa.n_embd = g.n_embd;
            xa.n_ff = g.n_ff_exp;
            xa.limit = g.swiglu_exp;
            maya::kernels::exl3::moe_gate_up(xa, x_d, nullptr, s);
            maya::kernels::exl3::moe_down(xa, nullptr, nullptr, out_d, s);
        } else {
            gf::moe_gate_up(Ly.gu_type, plan, n, g.n_embd, g.n_ff_exp, g.swiglu_exp, xq, hq, nullptr, 0, nullptr, 0, nullptr, s);
            gf::moe_down(Ly.d_type, plan, n, g.n_embd, g.n_ff_exp, Ly.down_off, hq, nullptr, out_d, s);
        }
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        if (!glmfast::cuda_ok(
                DPCT_CHECK_ERROR(
                    s->memcpy(ref.data(), out_d, ref.size() * sizeof(float))),
                "GLM helper check result", err) ||
            !glmfast::cuda_ok(DPCT_CHECK_ERROR(s->wait()), "GLM helper check",
                              err))
            return fail("");
        if (Ly.exl3 && maya::kernels::exl3::launch_errors() != x3_errors)
            return fail("GLM helper check: CUDA" + std::to_string(dev_) + "'s EXL3 kernels did not run for layer " +
                        std::to_string(il));
        if (!(Ly.exl3 ? F->helper.compute_exl3(Ly.xl, g.swiglu_exp, n, keys, w, x.data(), got.data(), err)
                      : F->helper.compute(Ly.gu_type, Ly.d_type, Ly.down_off, g.swiglu_exp, n, keys, w, x.data(),
                                          got.data(), err)))
            return fail("");
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(dpct::select_device(dev_)),
                              "GLM helper check device", err)) return fail("");
        double d2 = 0.0, r2 = 0.0;
        bool finite = true;
        for (int j = 0; j < g.n_embd; ++j) {
            finite = finite && std::isfinite(got[(size_t) j]) && std::isfinite(ref[(size_t) j]);
            const double d = (double) got[(size_t) j] - (double) ref[(size_t) j];
            d2 += d * d;
            r2 += (double) ref[(size_t) j] * (double) ref[(size_t) j];
        }
        const double rel = r2 > 0.0 ? std::sqrt(d2 / r2) : (d2 > 0.0 ? INFINITY : 0.0);
        if (!finite || !(rel <= tol))
            return fail("GLM helper check: layer " + std::to_string(il) + "'s " + std::to_string(n) + " experts on CUDA" +
                        std::to_string(F->helper.device()) + " differ from CUDA" + std::to_string(dev_) + "'s own sum (rel_L2 " +
                        std::to_string(rel) + ", limit " + tol_s + ")");
        worst = std::max(worst, rel);
        ++layers;
        experts += n;
        // (the prompt path, where the link has the exchange: the same experts, a row each, by its call - the rows
        // summed, against the lead's kernels and against the helper's own decode call)
        if (F->helper.pf_cap() >= n && !Ly.exl3) {
            const int slot = 0, E = g.n_embd;
            for (int r = 0; r < n; ++r)
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(s->memcpy(
                                          F->helper.pf_x(slot) + (size_t)r * E,
                                          x_d, (size_t)E * sizeof(float))),
                                      "GLM helper check prompt input", err))
                    return fail("");
            const bool by_key = !F->helper.integrated();
            const auto& R = F->rc[(size_t) F->layer_rc[(size_t) il]];
            uint64_t* hk = F->helper.pf_ptrs(slot);
            int32_t* hc = F->helper.pf_cnts(slot);
            for (int r = 0; r < n; ++r) {
                F->helper.pf_rtok(slot)[r] = r;
                F->helper.pf_pos(slot)[r] = r;
                F->helper.pf_rw(slot)[r] = w[r];
                hc[r] = 1;
                hk[r] = by_key ? (uint64_t) keys[r] : (uint64_t) (uintptr_t) R.slot((size_t) F->ram_of[(size_t) keys[r]]);
            }
            if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(s->wait()),
                                  "GLM helper check prompt inputs",
                                  err)) return fail("");
            if (!F->helper.pf_post(Ly.gu_type, Ly.d_type, Ly.down_off, g.swiglu_exp, g.arch == GlmArch::GlmDsa, n, 1, n, n, 0,
                                   err, slot, nullptr, by_key) ||
                !F->helper.pf_wait(err))
                return fail("");
            const size_t ob = (size_t) n * E * sizeof(float);
            const float* rows_d = F->helper.pf_out_rows(slot, ob, s);
            if (rows_d == nullptr ||
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                !glmfast::cuda_ok(
                    DPCT_CHECK_ERROR(s->memcpy(pf_rows.data(), rows_d, ob)),
                    "GLM helper check prompt result", err) ||
                !glmfast::cuda_ok(DPCT_CHECK_ERROR(s->wait()),
                                  "GLM helper check prompt", err))
                return fail("");
            double dp2 = 0.0, dd2 = 0.0, pr2 = 0.0;
            bool pfinite = true;
            for (int j = 0; j < E; ++j) {
                double sum = 0.0;
                for (int r = 0; r < n; ++r) sum += pf_rows[(size_t) r * E + j];
                pfinite = pfinite && std::isfinite(sum);
                const double dp = sum - (double) ref[(size_t) j], dd = sum - (double) got[(size_t) j];
                dp2 += dp * dp;
                dd2 += dd * dd;
                pr2 += (double) ref[(size_t) j] * (double) ref[(size_t) j];
            }
            const double rel_prompt = pr2 > 0.0 ? std::sqrt(dp2 / pr2) : (dp2 > 0.0 ? INFINITY : 0.0);
            const double rel_own = pr2 > 0.0 ? std::sqrt(dd2 / pr2) : (dp2 > 0.0 ? INFINITY : 0.0);
            if (!pfinite || !(rel_prompt <= ptol))
                return fail("GLM helper check: layer " + std::to_string(il) + "'s " + std::to_string(n) +
                            " experts through the prompt exchange differ from CUDA" + std::to_string(dev_) +
                            "'s own sum (rel_L2 " + std::to_string(rel_prompt) + ", limit " + ptol_s + ")");
            worst_prompt = std::max(worst_prompt, rel_prompt);
            worst_own = std::max(worst_own, rel_own);
            ++prompt_layers;
        }
    }
    release();
    if (layers == 0)
        std::fprintf(stderr, "glm helper check: CUDA%d part %d layers [%d, %d): the helper on CUDA%d owns NO expert (%d MoE "
                             "layers) - nothing checked\n", dev_, part_, l0_, lt_, F->helper.device(), moe_layers);
    else {
        char prompt_s[160];
        if (prompt_layers == 0)
            std::snprintf(prompt_s, sizeof prompt_s, "; no prompt exchange on this link, the prompt path not checked");
        else
            std::snprintf(prompt_s, sizeof prompt_s, "; the prompt exchange's call on %d layers: max rel_L2 %.3g against the "
                                       "lead's kernels, %.3g against the helper's own decode call (limit %s)",
                          prompt_layers, worst_prompt, worst_own, ptol_s);
        std::fprintf(stderr, "glm helper check: CUDA%d part %d layers [%d, %d): %d of %d MoE layers hold helper experts, %d "
                             "checked, a sample of %d experts (up to %d a layer): the pack's bytes (%d of them sent back over the "
                             "link), and the helper on CUDA%d vs CUDA%d's own kernels max rel_L2 %.3g (limit %s)%s\n",
                     dev_, part_, l0_, lt_, held, moe_layers, layers, experts, per_layer, back, F->helper.device(), dev_, worst,
                     tol_s, prompt_s);
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Glm5Model::fast_helper_adapt(std::string& err) {
    FastState* F = fast_;
    if (F->helper.device() < 0 || F->bg_hold) return true;
    auto primary = F->slot_of;
    for (const auto& m : F->bg) if (m.up) primary[(size_t) m.key] = m.vslot;
    // A pending RAM read/copy is not a candidate until it lands.
    for (size_t key = 0; key < primary.size(); ++key) {
        const int rs = F->ram_of[key];
        if (rs < 0) continue;
        const auto& R = F->rc[(size_t) F->layer_rc[key / g_.n_expert]];
        if (R.st[(size_t) rs] != FastState::kRHold && R.st[(size_t) rs] != FastState::kRHelper) primary[key] = 0;
    }
    const auto swaps = F->helper.swaps(F->cnt, primary, g_.n_expert, 8);
    if (!swaps.empty()) F->helper.peer_sync();
    // MAYA_GLM_HELPER_KEEP_TEST=1 (debug, off by default): before the loop every swap's incoming expert gives its tier
    // slot up, so each swap takes the path of one whose incoming expert has no slot - on real traffic that path is
    // rare, a hot expert keeping its slot - and under MAYA_GLM_TIER_VERIFY=1 (fast_boundary) its tables are checked
    // at every boundary
    static const bool keep_test = [] {
        const char* v = getenv("MAYA_GLM_HELPER_KEEP_TEST");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (keep_test)
        for (const auto& s : swaps) {
            const int rs = F->ram_of[(size_t) s.in];
            if (rs < 0) continue;
            auto& R = F->rc[(size_t) F->layer_rc[(size_t) (s.in / g_.n_expert)]];
            R.st[(size_t) rs] = FastState::kRFree;
            R.key[(size_t) rs] = -1;
            F->ram_of[(size_t) s.in] = -1;
            const unsigned long long zero = 0;
            if (!glmfast::cuda_ok(
                    DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                         .memcpy(F->tab + F->rtab_key(s.in),
                                                 &zero, sizeof(zero))
                                         .wait()),
                    "helper keep test: the incoming expert's RAM entry",
                    err)) return false;
        }
    for (const auto& s : swaps) {
        const int il = s.in / g_.n_expert;
        auto& R = F->rc[(size_t) F->layer_rc[(size_t) il]];
        const int rs = F->ram_of[(size_t) s.in];
        // (a planned helper holds no tier slot for the expert it gives up: its bytes come out of the helper while it
        // still owns them, and go into the slot the incoming one leaves - one expert for another, the tier as large as
        // it was)
        const bool hand_over = F->helper_planned && rs >= 0;
        // (and where the incoming expert has no tier slot either, the outgoing one is kept: its bytes go into a free
        // slot of its layer's tier, so no later route reads them from the pack; with no free slot the swap is as it was)
        int keep = -1;
        const bool keep_in_tier = F->helper_planned && rs < 0 && !F->helper.integrated() && F->ram_of[(size_t) s.out] < 0;
        if (keep_in_tier)
            for (int s2 = 0; s2 < R.n && keep < 0; ++s2)
                if (R.st[(size_t) s2] == FastState::kRFree) keep = s2;
        const bool kept = keep >= 0;
        if (hand_over || kept) {
            const int out = s.out;
            uint8_t* dst = F->stage[0];
            if (!F->helper.fetch(&out, 1, &dst, err)) return false;
        }
        if (kept) {   // the stage takes the incoming expert below: its copy into the tier comes first
            std::memcpy(R.slot((size_t) keep), F->stage[0], F->L[(size_t) il].blob);
            R.key[(size_t) keep] = s.out;
            R.tick[(size_t) keep] = F->clock;
            R.st[(size_t) keep] = FastState::kRHold;
            F->ram_of[(size_t) s.out] = keep;
            const unsigned long long ptr = (unsigned long long) (R.slot((size_t) keep));
            if (!glmfast::cuda_ok(
                    DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                         .memcpy(F->tab + F->rtab_key(s.out),
                                                 &ptr, sizeof(ptr))
                                         .wait()),
                    "helper kept expert's RAM entry", err)) return false;
            ++F->helper_kept;
        } else if (keep_in_tier) {
            ++F->helper_unkept;
        }
        const uint8_t* src = rs >= 0 ? R.slot((size_t) rs) : F->stage[0];
        if (rs < 0) for (int role = 0; role < 3; ++role) fast_read_part(il, s.in % g_.n_expert, role, F->stage[0], 0, 1);
        if (!F->helper.replace(s.out, s.in, src, err)) return false;
        if (F->helper.integrated()) {
            const int dst = F->ram_of[(size_t) s.out];
            if (rs >= 0) {
                R.st[(size_t) dst] = FastState::kRHold;
                R.st[(size_t) rs] = FastState::kRHelper;
            } else {
                R.key[(size_t) dst] = s.in;
                R.tick[(size_t) dst] = F->clock;
                F->ram_of[(size_t) s.out] = -1;
                F->ram_of[(size_t) s.in] = dst;
                const unsigned long long zero = 0, ptr = (unsigned long long) (R.slot((size_t) dst));
                if (!glmfast::cuda_ok(
                        DPCT_CHECK_ERROR(
                            dpct::get_in_order_queue()
                                .memcpy(F->tab + F->rtab_key(s.out), &zero,
                                        sizeof(zero))
                                .wait()),
                        "helper old RAM entry", err) ||
                    !glmfast::cuda_ok(
                        DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                             .memcpy(F->tab + F->rtab_key(s.in),
                                                     &ptr, sizeof(ptr))
                                             .wait()),
                        "helper new RAM entry", err)) return false;
            }
        } else if (hand_over) {
            std::memcpy(R.slot((size_t) rs), F->stage[0], F->L[(size_t) il].blob);
            R.key[(size_t) rs] = s.out;
            R.tick[(size_t) rs] = F->clock;
            F->ram_of[(size_t) s.in] = -1;
            F->ram_of[(size_t) s.out] = rs;
            const unsigned long long zero = 0, ptr = (unsigned long long) (R.slot((size_t) rs));
            if (!glmfast::cuda_ok(
                    DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                         .memcpy(F->tab + F->rtab_key(s.in),
                                                 &zero, sizeof(zero))
                                         .wait()),
                    "helper incoming expert's RAM entry", err) ||
                !glmfast::cuda_ok(
                    DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                         .memcpy(F->tab + F->rtab_key(s.out),
                                                 &ptr, sizeof(ptr))
                                         .wait()),
                    "helper outgoing expert's RAM entry", err)) return false;
        }
        ++F->helper_swaps;
    }
    if (swaps.empty()) return true;
    /* DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in the original code the source host memory is pageable memory. If the memory is not pageable, call wait() on event return by memcpy API to ensure synchronization behavior. */
    if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                              F->helper_owned_d, F->helper.owners().data(),
                              (size_t)F->n_keys).wait()),
                          "helper adapted ownership", err))
        return false;
    if (F->helper_ptr_d != nullptr) {
        std::vector<unsigned long long> hptrs;
        F->helper.fill_dev_ptrs(hptrs);
        /* DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in the original code the source host memory is pageable memory. If the memory is not pageable, call wait() on event return by memcpy API to ensure synchronization behavior. */
        if (!glmfast::cuda_ok(
                DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                    F->helper_ptr_d, hptrs.data(),
                    (size_t)F->n_keys * sizeof(unsigned long long)).wait()),
                "helper adapted pointers", err))
            return false;
    }
    return true;
}

// EXL3 on the CPU lane, one (token, expert) entry's rows: the gate and up inputs xh = H(x * suh) and their 128-value
// block sums, the down input and its block sums, the expert's output, and the byte-sum products of the split-K pieces:
// gate/up in pieces of kX3GuIn inputs, down in pieces of kX3DnIn = 128 (one gate/up band), each over every column (the
// tile rows in memory order: exl3_cpu_rows_acc).  The pieces are fixed, so an entry's answer does not depend on how a
// pool cuts the work; lane_experts and win_cpu_merged both finish an entry with x3_gate_up_block / x3_down_block - the
// same code, so a merged window token's answer is lane_experts' bit for bit
namespace {
constexpr int kX3GuIn = 256, kX3DnIn = 128;
struct X3Rows {
    float* p;
    int E, FF;
    static size_t floats(int E, int FF) {
        return 3 * (size_t) E + FF + 2 * (size_t) (E / kX3GuIn) * FF + (size_t) (FF / kX3DnIn) * E +
               2 * (size_t) (E / 128) + (size_t) FF / 128;
    }
    float* x(int r) const { return p + (size_t) r * E; }
    float* xd() const { return p + 2 * (size_t) E; }
    float* dn() const { return p + 2 * (size_t) E + FF; }
    float* gu(int r, int q) const { return p + 3 * (size_t) E + FF + ((size_t) r * (E / kX3GuIn) + q) * FF; }
    float* dp(int q) const { return gu(2, 0) + (size_t) q * E; }
    float* xsb(int r) const { return dp(FF / kX3DnIn) + (size_t) r * (E / 128); }
    float* xds() const { return xsb(2); }
};

// a merged layer's CPU-lane rows (win_cpu_merged): each token's activation quant, each entry's h quant and rows - the
// window lanes' (win_lanes_make) and the grouped batched rows' (MAYA_GLM_GROUP_EXPERTS, fast_setup)
void cpu_win_alloc(Glm5Model::FastState* F, const Glm5Geometry& g, bool exl3) {
    namespace kc = maya::kernels::cpu;
    constexpr int kWinMax = Glm5Model::kWinMax;
    auto& C = F->cpu_win;
    if (!C.dn.empty()) return;
    C.act.assign((size_t) kWinMax * kc::kNativeActBytes, 0);
    C.hq.assign((size_t) kWinMax * 8 * kc::kNativeHBytes, 0);
    C.ff.assign((size_t) kWinMax * 8 * g.n_ff_exp, 0.0f);
    C.dn.assign((size_t) kWinMax * 8 * g.n_embd, 0.0f);
    if (exl3) C.x3.assign((size_t) kWinMax * 8 * X3Rows::floats(g.n_embd, g.n_ff_exp), 0.0f);
}

// matrix r (0 gate, 1 up, 2 down) of an EXL3 expert blob
maya::kernels::cpu::Exl3Part x3_part(const uint8_t* blob, const maya::kernels::exl3::ExpertLayout& xl, int r,
                                       int E, int FF) {
    maya::kernels::cpu::Exl3Part p;
    p.trellis = (const uint32_t*) (blob + xl.trellis[r]);
    p.suh = (const uint16_t*) (blob + xl.suh[r]);
    p.svh = (const uint16_t*) (blob + xl.svh[r]);
    p.k = r < 2 ? E : FF;
    p.n = r < 2 ? FF : E;
    p.k2 = xl.k2[r];
    return p;
}

// piece q of matrix r (0 gate, 1 up) for the entries R[0..n) of one expert: their inputs' blocks of that piece (x[i]:
// entry i's token input) - once a piece, before any of its columns' runs
void x3_gate_up_prep(const X3Rows* R, const float* const* x, int n, const maya::kernels::cpu::Exl3Part& p, int r,
                     int q) {
    namespace kc = maya::kernels::cpu;
    for (int i = 0; i < n; ++i)
        for (int b = q * (kX3GuIn / 128); b < (q + 1) * (kX3GuIn / 128); ++b)
            R[i].xsb(r)[b] = kc::exl3_cpu_prepare_block(p.suh + b * 128, x[i] + b * 128, R[i].x(r) + b * 128);
}

// ... then the piece's byte-sum products over the columns [c0, c1), the tile rows decoded once for all n
void x3_gate_up_rows(const X3Rows* R, int n, const maya::kernels::cpu::Exl3Part& p, int r, int q, int c0, int c1) {
    constexpr int kN = Glm5Model::kWinMax;
    const float* xh[kN];
    float* acc[kN];
    for (int i = 0; i < n; ++i) {
        xh[i] = R[i].x(r);
        acc[i] = R[i].gu(r, q);
    }
    maya::kernels::cpu::exl3_cpu_rows_acc_cols_n(p, xh, n, q * (kX3GuIn / 16), (q + 1) * (kX3GuIn / 16), c0, c1, acc);
}

// band b of the gate and up outputs from their pieces, the clamped swiglu, and that block of the down input
void x3_gate_up_block(const X3Rows& R, const maya::kernels::cpu::Exl3Part* pt, int b, float lim) {
    namespace kc = maya::kernels::cpu;
    float y[2][128], a[128];
    for (int r = 0; r < 2; ++r) {
        for (int j = 0; j < 128; ++j) a[j] = 0.0f;
        for (int q = 0; q < R.E / kX3GuIn; ++q) {
            const float* aq = R.gu(r, q) + b * 128;
            for (int j = 0; j < 128; ++j) a[j] += aq[j];
        }
        double xs = 0.0;   // (exl3_cpu_prepare's sum)
        for (int k = 0; k < R.E / 128; ++k) xs += R.xsb(r)[k];
        kc::exl3_cpu_band_out(pt[r], a, (float) xs, b * 128, y[r]);
    }
    float hb[128];
    for (int j = 0; j < 128; ++j) {
        float gv = y[0][j], uv = y[1][j];
        if (lim > 0.0f) {
            gv = std::min(gv, lim);
            uv = std::min(std::max(uv, -lim), lim);
        }
        hb[j] = gv / (1.0f + std::exp(-gv)) * uv;
    }
    R.xds()[b] = kc::exl3_cpu_prepare_block(pt[2].suh + b * 128, hb, R.xd() + (size_t) b * 128);
}

// down piece q's input (gate/up band q) for the entries R[0..n) of one expert - once a piece, before its columns' runs
void x3_down_prep(const X3Rows* R, int n, const maya::kernels::cpu::Exl3Part* pt, int q, float lim) {
    static_assert(kX3DnIn == 128, "a down piece's input is one gate/up band");
    for (int i = 0; i < n; ++i) x3_gate_up_block(R[i], pt, q, lim);
}

// ... then the piece's byte-sum products over the columns [c0, c1), decoded once for all n
void x3_down_rows(const X3Rows* R, int n, const maya::kernels::cpu::Exl3Part& pd, int q, int c0, int c1) {
    constexpr int kN = Glm5Model::kWinMax;
    const float* xh[kN];
    float* acc[kN];
    for (int i = 0; i < n; ++i) {
        xh[i] = R[i].xd();
        acc[i] = R[i].dp(q);
    }
    maya::kernels::cpu::exl3_cpu_rows_acc_cols_n(pd, xh, n, q * (kX3DnIn / 16), (q + 1) * (kX3DnIn / 16), c0, c1, acc);
}

// band b of the down output from its pieces
void x3_down_block(const X3Rows& R, const maya::kernels::cpu::Exl3Part& pd, int b) {
    float a[128];
    for (int j = 0; j < 128; ++j) a[j] = 0.0f;
    for (int q = 0; q < R.FF / kX3DnIn; ++q) {
        const float* aq = R.dp(q) + b * 128;
        for (int j = 0; j < 128; ++j) a[j] += aq[j];
    }
    float s = 0.0f;
    for (int j = 0; j < R.FF / 128; ++j) s += R.xds()[j];
    maya::kernels::cpu::exl3_cpu_band_out(pd, a, s, b * 128, R.dn() + (size_t) b * 128);
}

// n experts through their gate/up pieces, down pieces and output bands as ONE batch of jobs in that order: expert i's
// down pieces wait for its own gate/up columns, its bands for its down columns, never for another expert's - so the
// phases overlap, where a batch each waited for its slowest job (40 threads, ~6 RAM-tier experts: the down pieces' ~100
// jobs took three rounds for two and a third rounds' work).  A piece is cut by columns too, into as many runs as one
// round of the pool's threads holds (a lone expert's 16 down pieces left 20 of 36 threads idle for half its time): the
// first run of a piece prepares its input (gu_prep / dn_prep), the others wait for that; a down piece needs only the
// gate/up run holding its band, a band only the down runs holding its columns.  Each column's sums are the uncut
// piece's, so the answers do not depend on the cut.  A job waits only for jobs claimed before it, which run, so the
// pool cannot deadlock
template <class GP, class GR, class DP, class DR, class BandOut, class ExpDone, class TailFn>
void x3_jobs_tail(glmfast::Workers& pool, int n, int E, int FF, const GP& gu_prep, const GR& gu_rows,
                  const DP& dn_prep, const DR& dn_rows, const BandOut& out, int tail_n,
                  const ExpDone& on_exp_done, const TailFn& tail_fn) {
    constexpr int kRuns = 16;
    const int GQ = E / kX3GuIn, DQ = FF / kX3DnIn, DB = E / 128, GB = FF / 128;
    const int T = std::max(1, pool.active());
    static const int x3_oversub = [] {
        const char* v = getenv("MAYA_GLM_X3_OVERSUB");
        return v != nullptr ? std::clamp(std::atoi(v), 0, 4) : 0;
    }();
    const int cg_den = std::max(1, 2 * GQ * n), cd_den = std::max(1, DQ * n);
    const int CG = std::max(1, std::min({kRuns, GB, x3_oversub > 0 ? (x3_oversub * T + cg_den - 1) / cg_den : T / cg_den}));
    const int CD = std::max(1, std::min({kRuns, DB, x3_oversub > 0 ? (x3_oversub * T + cd_den - 1) / cd_den : T / cd_den}));
    // run c of C over B bands holds the bands [B c / C, B (c + 1) / C); band k is in run ((k + 1) C - 1) / B
    const auto run_of = [](int k, int C, int B) { return (int) (((int64_t) (k + 1) * C - 1) / B); };
    // the counters (a run's finished pieces, plus per-expert c_out) and flags (a piece's input prepared): cache-line padded
    struct alignas(64) PadAtomic {
        std::atomic<int> v;
    };
    static thread_local std::unique_ptr<PadAtomic[]> flags;
    static thread_local size_t n_flags = 0;
    const size_t per = (size_t) (CG + CD + 2 * GQ + DQ + 1), need = (size_t) n * per;
    if (n_flags < need) {
        flags.reset(new PadAtomic[need]);
        n_flags = need;
    }
    for (size_t k = 0; k < need; ++k) flags[k].v.store(0, std::memory_order_relaxed);
    PadAtomic* const fl = flags.get();
    const auto c_gu = [&](int i, int c) -> std::atomic<int>& { return fl[(size_t) i * per + c].v; };
    const auto c_dn = [&](int i, int c) -> std::atomic<int>& { return fl[(size_t) i * per + CG + c].v; };
    const auto f_gu = [&](int i, int r, int q) -> std::atomic<int>& { return fl[(size_t) i * per + CG + CD + r * GQ + q].v; };
    const auto f_dn = [&](int i, int q) -> std::atomic<int>& { return fl[(size_t) i * per + CG + CD + 2 * GQ + q].v; };
    const auto c_out = [&](int i) -> std::atomic<int>& { return fl[(size_t) i * per + CG + CD + 2 * GQ + DQ].v; };
    const auto spin = [](const std::atomic<int>& v, int want) {
        while (v.load(std::memory_order_acquire) < want) glmfast::cpu_relax();
    };
    const int a = n * 2 * GQ * CG, b = a + n * DQ * CD, ob = b + n * DB;
    pool.run(ob + tail_n, [&](int job) {
        if (job < a) {
            const int c = x3_oversub > 0 ? (job / (2 * GQ) % CG) : (job % CG);
            const int q = x3_oversub > 0 ? (job % GQ) : (job / CG % GQ);
            const int r = x3_oversub > 0 ? ((job / GQ) % 2) : (job / CG / GQ % 2);
            const int i = x3_oversub > 0 ? (job / (CG * 2 * GQ)) : (job / CG / GQ / 2);
            if (c == 0) {
                gu_prep(i, r, q);
                f_gu(i, r, q).store(1, std::memory_order_release);
            } else {
                spin(f_gu(i, r, q), 1);
            }
            gu_rows(i, r, q, 128 * (GB * c / CG), 128 * (GB * (c + 1) / CG));
            c_gu(i, c).fetch_add(1, std::memory_order_release);
        } else if (job < b) {
            const int j2 = job - a;
            const int c = x3_oversub > 0 ? (j2 / DQ % CD) : (j2 % CD);
            const int q = x3_oversub > 0 ? (j2 % DQ) : (j2 / CD % DQ);
            const int i = j2 / CD / DQ;
            if (c == 0) {
                // gate/up band q: the gate/up run holding its columns, gate and up, every piece
                spin(c_gu(i, run_of(q, CG, GB)), 2 * GQ);
                dn_prep(i, q);
                f_dn(i, q).store(1, std::memory_order_release);
            } else {
                spin(f_dn(i, q), 1);
            }
            dn_rows(i, q, 128 * (DB * c / CD), 128 * (DB * (c + 1) / CD));
            c_dn(i, c).fetch_add(1, std::memory_order_release);
        } else if (job < ob) {
            const int i = (job - b) / DB, k = (job - b) % DB;
            spin(c_dn(i, run_of(k, CD, DB)), DQ);
            out(i, k);
            if (tail_n > 0 && c_out(i).fetch_add(1, std::memory_order_acq_rel) + 1 == DB) {
                on_exp_done(i);
            }
        } else {
            tail_fn(job - ob);
        }
    });
}

template <class GP, class GR, class DP, class DR, class BandOut>
void x3_jobs(glmfast::Workers& pool, int n, int E, int FF, const GP& gu_prep, const GR& gu_rows, const DP& dn_prep,
             const DR& dn_rows, const BandOut& out) {
    x3_jobs_tail(pool, n, E, FF, gu_prep, gu_rows, dn_prep, dn_rows, out, 0, [](int) {}, [](int) {});
}

inline void win_combine_weighted(int n_embd, int ne, const float* w, const float* const* dn, float* out) {
    for (int r = 0; r < n_embd; ++r) {
        float m = 0.0f;
        for (int i = 0; i < ne; ++i) m += w[i] * dn[i][r];
        out[r] = m;
    }
}
}  // namespace

// ne RAM-tier experts of layer il (blob[i]: [gate | up | down] as in the tiers) on the CPU pool: out = sum_i w[i] *
// expert_i(x), in i order.  Gate/up rows then down rows, each split in row chunks across the pool and the caller.
// a route's CPU-lane experts on `pool` with the scratch rows act / hq / ff / dn / x3 (fast_cpu_experts: cpu_pool and
// the lane's own rows; a verify window's lanes: their pools and rows) - each row's dot is one job's, so the answer is
// the same bit for bit whatever the pool
// MAYA_GLM_LANE_PROF=1: the CPU lane's calls timed by stage (activation quant, gate/up, h quant, down, sum), with
// their experts a call, printed every 4096 calls (all parts together)
struct LaneProf {
    std::atomic<uint64_t> calls{0}, experts{0}, us[5] = {}, ne_hist[9] = {};
    static bool on() {
        static const bool v = getenv("MAYA_GLM_LANE_PROF") != nullptr;
        return v;
    }
    void add(int ne, const std::chrono::steady_clock::time_point* t) {
        for (int k = 0; k < 5; ++k)
            us[k].fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(t[k + 1] - t[k]).count(),
                            std::memory_order_relaxed);
        experts.fetch_add((uint64_t) ne, std::memory_order_relaxed);
        ne_hist[std::min(8, ne)].fetch_add(1, std::memory_order_relaxed);
        const uint64_t c = calls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (c % 4096 == 0) {
            const double n = (double) c;
            std::fprintf(stderr, "glm lane prof: %llu calls, %.2f experts a call | us a call: act %.1f, gate/up %.1f, h %.1f, "
                                 "down %.1f, sum %.1f | calls by experts 1-4: %llu %llu %llu %llu\n",
                         (unsigned long long) c, (double) experts.load() / n, us[0].load() / n / 1e3, us[1].load() / n / 1e3,
                         us[2].load() / n / 1e3, us[3].load() / n / 1e3, us[4].load() / n / 1e3,
                         (unsigned long long) ne_hist[1].load(), (unsigned long long) ne_hist[2].load(),
                         (unsigned long long) ne_hist[3].load(), (unsigned long long) ne_hist[4].load());
        }
    }
};
static LaneProf g_lane_prof;

void Glm5Model::lane_experts(glmfast::Workers& pool, uint8_t* act, uint8_t* hq, float* ff, float* dn, float* x3,
                             int il, int ne, const uint8_t* const* blob, const float* w, const float* x, float* out) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const auto& Ly = F->L[(size_t) il];
    const auto& nf = F->cpu_fmt[(size_t) il];
    namespace kc = maya::kernels::cpu;
    const int n_ff = g.n_ff_exp, n_embd = g.n_embd;
    if (glmtier::cpu_experts(*F, g, il, ne, blob, w, x, out)) return;   // glm-dsa B8.4: node-split experts
    // one job per pool thread: a contiguous run of the call's rows, the experts' gate/up rows end to end (then the
    // down rows likewise), the weighted sum after.  Each thread streams its share in one piece - 2-socket Xeon, 5
    // Q3_K experts from DRAM, 40 threads: 0.154 ms an expert vs 0.201 with 32/64-row jobs claimed in turn (the short
    // streams held the memory system to ~55 of the ~92 GB/s one socket reads; a pure read of the same jobs did too).
    // The run is cut in contiguous pieces claimed in turn, about 48 in all (MAYA_GLM_CPU_SPLIT=<pieces a thread>
    // overrides): with few threads a thread the disk readers or the service thread delay no longer holds up the whole
    // call, with many each still streams its share in one piece.  1x V100, 6-core i5, Maya-S decode: one piece a thread
    // 14.3 tok/s (the lane 34 ms a token), 2: 15.7, 4: 16.8, 8: 17.1 (21 ms; v1.0.11's 64-row jobs 16.8); the 2-socket
    // Xeon above, 40 threads: one piece each
    static const int kSplitStart = [] {   // glm-dsa request knobs: the start value
        const char* v = getenv("MAYA_GLM_CPU_SPLIT");
        return v ? std::max(1, std::min(64, std::atoi(v))) : 0;
    }();
    const int kSplit = glmknob::get(glmknob::CpuSplit, kSplitStart);   // glm-dsa request knobs: GEN cpu_split=
    if (Ly.exl3) {
        // EXL3 (mul1), in split-K pieces of 128-256 K weights (X3Rows), one batch of jobs (x3_jobs): per expert,
        // matrix and piece of the inputs, those inputs' blocks and the piece's byte-sum products over every column;
        // per expert and down piece, its gate/up band finished (the clamped swiglu, that block of the down input) and
        // the piece's products; per expert and band of 128 outputs, the down rows; then the weighted sum in i order.
        // x3: the caller's rows (8 experts' X3Rows), so the two window lanes run at once
        const int E = n_embd, FF = n_ff;
        const size_t per = X3Rows::floats(E, FF);
        const auto rows = [&](int i) { return X3Rows{x3 + (size_t) i * per, E, FF}; };
        const auto part = [&](int i, int r) { return x3_part(blob[i], Ly.xl, r, E, FF); };
        x3_jobs(
            pool, ne, E, FF,
            [&](int i, int r, int q) {
            const X3Rows R = rows(i);
            x3_gate_up_prep(&R, &x, 1, part(i, r), r, q);
            },
            [&](int i, int r, int q, int c0, int c1) {
            const X3Rows R = rows(i);
            x3_gate_up_rows(&R, 1, part(i, r), r, q, c0, c1);
        /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
            },
            [&](int i, int q) {
            const X3Rows R = rows(i);
            const kc::Exl3Part pt[3] = {part(i, 0), part(i, 1), part(i, 2)};
            x3_down_prep(&R, 1, pt, q, g.swiglu_exp);
            },
            [&](int i, int q, int c0, int c1) {
            const X3Rows R = rows(i);
            x3_down_rows(&R, 1, part(i, 2), q, c0, c1);
            },
            [&](int i, int b) { x3_down_block(rows(i), part(i, 2), b);
            });
        for (int r = 0; r < E; ++r) {
            float m = 0.0f;
            for (int i = 0; i < ne; ++i) m += w[i] * rows(i).dn()[r];
            out[r] = m;
        }
        return;
    }
    const int threads = pool.active();
    const int T = threads * (kSplit > 0 ? kSplit : std::max(1, std::min(8, 48 / std::max(1, threads))));
    const bool lprof = LaneProf::on();
    std::chrono::steady_clock::time_point lt[6];
    const auto mark = [&](int k) {
        if (lprof) lt[k] = std::chrono::steady_clock::now();
    };
    mark(0);
    kc::native_quant_act(nf, x, act);
    mark(1);
    // MAYA_GLM_ROW_HALVES' arenas (row_halves_of): the low half of each matrix's rows on node n0, the high half on n1.
    // Each phase's rows then go in two queues, one a node, and a thread takes its own node's jobs first, the other's
    // after - the rows and their arithmetic are the shared queue's below, so the answers are the same bit for bit
    const RowHalves* rh0 = ne <= 8 && n_ff % 2 == 0 && n_embd % 2 == 0 ? row_halves_of(blob[0]) : nullptr;
    for (int i = 1; rh0 != nullptr && i < ne; ++i)
        if (const RowHalves* rh = row_halves_of(blob[i]); rh == nullptr || rh->n0 != rh0->n0 || rh->n1 != rh0->n1)
            rh0 = nullptr;
    if (rh0 != nullptr) {
        const int J = std::max(1, T / 2);   // jobs a node and phase
        const int n0 = rh0->n0;
        // phase: rows [0, R) of each of the ne experts, half h of them ([0, R/2) or [R/2, R)) on node h's queue;
        // job j of a queue covers its flattened rows [tot * j / J, tot * (j + 1) / J)
        const auto phase = [&](int R, const auto& rows_fn) {
            const int half = R / 2, tot = ne * half;
            alignas(64) std::atomic<int> qp[2];
            qp[0].store(0, std::memory_order_relaxed);
            qp[1].store(0, std::memory_order_relaxed);
            pool.run(2 * J, [&](int) {
                const int me = cpu_node_now() == n0 ? 0 : 1;
                for (int t = 0; t < 2; ++t) {
                    const int h = t == 0 ? me : 1 - me;
                    const int j = qp[h].fetch_add(1, std::memory_order_acq_rel);
                    if (j >= J) continue;
                    const int q1 = (int) ((int64_t) tot * (j + 1) / J);
                    for (int q = (int) ((int64_t) tot * j / J); q < q1;) {
                        const int i = q / half, r0 = q % half, r1 = std::min(half, r0 + (q1 - q));
                        rows_fn(i, h * half + r0, h * half + r1);
                        q += r1 - r0;
                    }
                    return;
                }
            });
        };
        phase(n_ff, [&](int i, int r0, int r1) {
            const void* a[1] = {act};
            float* o[1] = {ff + (size_t) i * n_ff};
            kc::native_gu_rows_split(nf, blob[i], blob[i] + Ly.gu_bytes, a, 1, o, r0, r1, g.swiglu_exp);
        });
        mark(2);
        for (int i = 0; i < ne; ++i)
            kc::native_quant_h(nf, ff + (size_t) i * n_ff, hq + (size_t) i * kc::kNativeHBytes);
        mark(3);
        phase(n_embd, [&](int i, int r0, int r1) {
            const void* h[1] = {hq + (size_t) i * kc::kNativeHBytes};
            float* o[1] = {dn + (size_t) i * n_embd};
            kc::native_down_rows_split(nf, blob[i] + Ly.down_off, h, 1, o, r0, r1);
        });
        mark(4);
        for (int r = 0; r < n_embd; ++r) {
            float m = 0.0f;
            for (int i = 0; i < ne; ++i) m += w[i] * dn[(size_t) i * n_embd + r];
            out[r] = m;
        }
        mark(5);
        if (lprof) g_lane_prof.add(ne, lt);
        return;
    }
    const int gu_tot = ne * n_ff;
    pool.run(T, [&](int job) {
        const void* a[1] = {act};
        const int q1 = (int) ((int64_t) gu_tot * (job + 1) / T);
        for (int q = (int) ((int64_t) gu_tot * job / T); q < q1;) {
            const int i = q / n_ff, r0 = q % n_ff, r1 = std::min(n_ff, r0 + (q1 - q));
            float* o[1] = {ff + (size_t) i * n_ff};
            kc::native_gu_rows_split(nf, blob[i], blob[i] + Ly.gu_bytes, a, 1, o, r0, r1, g.swiglu_exp);
            q += r1 - r0;
        }
    });
    mark(2);
    for (int i = 0; i < ne; ++i)
        kc::native_quant_h(nf, ff + (size_t) i * n_ff, hq + (size_t) i * kc::kNativeHBytes);
    mark(3);
    const int dn_tot = ne * n_embd;
    pool.run(T, [&](int job) {
        const int q1 = (int) ((int64_t) dn_tot * (job + 1) / T);
        for (int q = (int) ((int64_t) dn_tot * job / T); q < q1;) {
            const int i = q / n_embd, r0 = q % n_embd, r1 = std::min(n_embd, r0 + (q1 - q));
            const void* h[1] = {hq + (size_t) i * kc::kNativeHBytes};
            float* o[1] = {dn + (size_t) i * n_embd};
            kc::native_down_rows_split(nf, blob[i] + Ly.down_off, h, 1, o, r0, r1);
            q += r1 - r0;
        }
    });
    mark(4);
    for (int r = 0; r < n_embd; ++r) {
        float m = 0.0f;
        for (int i = 0; i < ne; ++i) m += w[i] * dn[(size_t) i * n_embd + r];
        out[r] = m;
    }
    mark(5);
    if (lprof) g_lane_prof.add(ne, lt);
}

// A verify window's CPU lane (FastState::win_lane): the routes the service thread hands it, each run on the lane's pool
// with its own rows and answered into its token's slot.  The service thread goes on to the next token's route
// meanwhile, so a batched window's tokens run on both lanes - both sockets - at once.
struct Glm5Model::FastState::WinLane {
    struct Job {
        int il = 0, ne = 0;
        const uint8_t* blob[8] = {};
        float w[8] = {};
        const float* x = nullptr;
        gf::CpuAnswer* ans = nullptr;
        unsigned int seq = 0;
        // or a share of a merged window layer (win_cpu_merged): run on the lane's pool, `done` set after
        const std::function<void(glmfast::Workers&)>* fn = nullptr;
        std::atomic<int>* done = nullptr;
    };
    static constexpr unsigned kJobs = 16;   // a window's tokens at most (kWinMax)
    std::shared_ptr<glmfast::Workers> pool;
    std::vector<uint8_t> act, hq;
    std::vector<float> ff, dn, x3;   // (x3: an EXL3 pack's)
    Job q[kJobs];
    std::atomic<unsigned int> head{0}, tail{0};   // the service thread pushes at head, the lane takes at tail
    std::atomic<bool> quit{false};
    std::atomic<int> sleeping{0};
    std::mutex mu;
    std::condition_variable cv;
    std::thread th;
    void push(const Job& j) {
        const unsigned int h = head.load(std::memory_order_relaxed);
        while (h - tail.load(std::memory_order_acquire) >= kJobs) cpu_relax();
        q[h % kJobs] = j;
        head.store(h + 1);   // (seq_cst with the sleeping check: no lost wake-up)
        if (sleeping.load() > 0) {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_one();
        }
    }
    void stop() {
        quit.store(true);
        {
            std::lock_guard<std::mutex> lk(mu);
        }
        cv.notify_one();
        if (th.joinable()) th.join();
    }
};

// A batched verify window's CPU lane for one layer, merged (fast_service holds the window's routes of the layer until
// its last token's is in - the device waits for the answers only after all of them): each distinct RAM-tier expert's
// rows are read ONCE for all the tokens that routed to it, and the distinct experts are split over both window lanes
// (FastState::win_lane, a pool a socket).  With two lanes the lane is DRAM-bound (~78 GB/s together on the 2-socket
// Xeon, one lane alone ~65), so a shared expert read once is time saved; its rows' extra dots are what the second
// socket's cores are for.  Work is cut by cost - a row costs 1 + 0.8 per extra token with ggml's one-pair dots (two
// activations a row took 1.8x one), 1 + 0.3 with the multi-token rows (IQ3_S/IQ4_XS: 2 / 4 / 8 tokens 1.33x / 1.74x /
// 3.5x one, 40 threads of a Xeon 6152) - into the halves and the pieces, so no thread waits on the shared rows.
// native_*_rows_split give every token exactly ggml's dot (the multi-token rows are checked bit for bit against it)
// and each token's sum adds its own experts in its own order: every answer is fast_cpu_experts' for it alone, bit for
// bit.  MAYA_GLM_WIN_CPU=0: a token a lane instead.
// EXL3: the same with exl3_cpu_rows_acc_n, which decodes each tile row once for all the tokens of an expert (after
// exllamav3's CPU kernel, which takes up to 4 token rows) - an extra token costs ~0.2 of one (K 3, one thread of a
// Xeon 6152: 1 / 2 / 4 / 8 tokens 0.061 / 0.068 / 0.090 / 0.138 ms a band), so the second lane's socket adds its
// cores.  The entries' rows are lane_experts' (X3Rows, x3_gate_up_prep / _rows, x3_down_prep / _rows,
// x3_down_block): bit for bit its answers.
// A verify window's layer on the linked helper in one call (MAYA_GLM_LINK_WIN): the window's tokens as a little prompt
// on the prompt exchange - x rows, each helper expert's rows together (rtok: their tokens), the routes' rows and weights
// (pos / rw; -1: not the helper's) - the helper's weighted sum per token comes back in out; the experts it does not own
// run on this thread's CPU lane meanwhile and are added after it, as the per-token path adds them.
void Glm5Model::win_helper_merged(int il, int nb, const gf::MoeRequest* const* rq, gf::CpuAnswer* const* ans,
                                  const unsigned int* seq) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const auto& ly = F->L[(size_t) il];
    const int K = g.n_exp_used, E = g.n_embd, NE = g.n_expert;
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kMaxE = kWinMax * 8;
    const uint8_t* ublob[kMaxE];
    int u_n[kMaxE] = {}, nu = 0;
    int ent_u[kWinMax][8], ent_k[kWinMax][8], hn[kWinMax] = {};
    int cn[kWinMax] = {};
    const uint8_t* cblob[kWinMax][8];
    float cw[kWinMax][8];
    int32_t* pos = F->helper.pf_pos();
    float* rw = F->helper.pf_rw();
    const auto& RC = F->rc[(size_t) F->layer_rc[(size_t) il]];
    for (int j = 0; j < nb; ++j) {
        for (int i = 0; i < K; ++i) pos[j * K + i] = -1, rw[j * K + i] = 0.0f;
        for (int i = 0; i < K; ++i) {
            if (!((rq[j]->cpu_mask >> i) & 1u)) continue;
            const int key = il * NE + rq[j]->ids[i];
            if (F->helper.owns(key)) {
                // the helper's expert: its RAM-tier slot (the shared tier, which the helper reads in place)
                const int rs = F->ram_of[(size_t) key];
                const uint8_t* b = rs >= 0 && (RC.st[(size_t) rs] == FastState::kRHold ||
                                               RC.st[(size_t) rs] == FastState::kRHelper)
                                       ? RC.slot((size_t) rs) : nullptr;
                if (b == nullptr || !hlink::in_shared(b, ly.blob)) {   // (not expected: then the whole window per token)
                    F->helper_error = "glm link window: a helper expert outside the shared RAM tier";
                    F->helper_failed.store(true, std::memory_order_release);
                    b = nullptr;
                }
                if (b == nullptr) continue;
                int u = 0;
                while (u < nu && ublob[u] != b) ++u;
                if (u == nu) ublob[nu++] = b;
                ++u_n[u];
                ent_u[j][hn[j]] = u;
                ent_k[j][hn[j]++] = i;
            } else {   // the CPU lane's: its RAM-tier blob, as the per-token path takes it
                cblob[j][cn[j]] = (const uint8_t*) rq[j]->cpu_src[i];
                cw[j][cn[j]++] = rq[j]->w[i];
            }
        }
    }
    // the rows grouped per expert: expert u's rows start at base[u]
    int base[kMaxE], fill[kMaxE], rows = 0;
    for (int u = 0; u < nu; ++u) base[u] = rows, fill[u] = 0, rows += u_n[u];
    int32_t* rtok = F->helper.pf_rtok();
    for (int j = 0; j < nb; ++j)
        for (int h = 0; h < hn[j]; ++h) {
            const int u = ent_u[j][h], i = ent_k[j][h], r = base[u] + fill[u]++;
            rtok[r] = j;
            pos[j * K + i] = r;
            rw[j * K + i] = rq[j]->w[i];
        }
    bool posted = false;
    if (rows > 0) {
        uint64_t* hk = F->helper.pf_ptrs();
        int32_t* hc = F->helper.pf_cnts();
        for (int u = 0; u < nu; ++u) hk[u] = (uint64_t) (uintptr_t) ublob[u], hc[u] = u_n[u];
        float* x = F->helper.pf_x();
        for (int j = 0; j < nb; ++j) std::memcpy(x + (size_t) j * E, rq[j]->x, (size_t) E * sizeof(float));
        posted = F->helper.pf_post(ly.gu_type, ly.d_type, ly.down_off, g.swiglu_exp, g.arch == GlmArch::GlmDsa, nb, K,
                                   nu, rows, 0, F->helper_error);
        if (!posted) F->helper_failed.store(true, std::memory_order_release);
    }
    // the CPU lane's experts meanwhile (each token's own, in its plan order)
    static thread_local std::vector<float> cpu_buf;
    if (cpu_buf.size() < (size_t) kWinMax * E) cpu_buf.assign((size_t) kWinMax * E, 0.0f);
    const auto cpu_part = [&](int j) { return cpu_buf.data() + (size_t) j * E; };
    int cpu_ne = 0;
    for (int j = 0; j < nb; ++j)
        if (cn[j] > 0) {
            fast_cpu_experts(il, cn[j], cblob[j], cw[j], rq[j]->x, cpu_part(j));
            cpu_ne += cn[j];
        }
    bool got = posted;
    if (posted && !F->helper.pf_wait(F->helper_error)) {
        got = false;
        F->helper_failed.store(true, std::memory_order_release);
    }
    const float* out = F->helper.pf_out();
    for (int j = 0; j < nb; ++j) {
        float* p = ans[j]->part;
        if (got && hn[j] > 0) std::memcpy(p, out + (size_t) j * E, (size_t) E * sizeof(float));
        else std::fill_n(p, E, 0.0f);
        if (cn[j] > 0)
            for (int e = 0; e < E; ++e) p[e] += cpu_part(j)[e];
    }
    std::atomic_thread_fence(std::memory_order_release);
    for (int j = 0; j < nb; ++j) ans[j]->seq = seq[j];
    F->helper_experts.fetch_add((uint64_t) rows, std::memory_order_relaxed);
    F->helper_routes.fetch_add(rows > 0, std::memory_order_relaxed);
    F->helper_us.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                               std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
    if (cpu_ne > 0) {
        F->cpu_experts.fetch_add((uint64_t) cpu_ne, std::memory_order_relaxed);
        F->cpu_routes.fetch_add(1, std::memory_order_relaxed);
    }
}

// A verify window's layer on the linked helper in one call of the token path's kernels (MAYA_GLM_LINK_MULTI;
// GlmExpertHelper::win_post / win_wait): each token's helper experts as its own plan, in its route's order - what the
// call a token sends, for all the tokens at once.  The experts the helper does not own run on this thread's CPU lane
// meanwhile and are added after the helper's sum, as the call a token adds them: every answer is that path's bit for
// bit.  A call that cannot go (or fails) is answered as that path answers a failed call: no helper part, the helper
// marked failed.
void Glm5Model::win_helper_multi(int il, int nb, const gf::MoeRequest* const* rq, gf::CpuAnswer* const* ans,
                                 const unsigned int* seq) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const auto& ly = F->L[(size_t) il];
    const int K = g.n_exp_used, E = g.n_embd, NE = g.n_expert;
    const auto t0 = std::chrono::steady_clock::now();
    int hn[kWinMax] = {}, hkeys[kWinMax * 8];
    float hw[kWinMax * 8];
    const float* hx[kWinMax];
    float* hout[kWinMax];
    int cn[kWinMax] = {};
    const uint8_t* cblob[kWinMax][8];
    float cw[kWinMax][8];
    int rows = 0;
    for (int j = 0; j < nb; ++j) {
        hx[j] = rq[j]->x;
        hout[j] = ans[j]->part;
        for (int i = 0; i < K; ++i) {
            if (!((rq[j]->cpu_mask >> i) & 1u)) continue;
            const int key = il * NE + rq[j]->ids[i];
            if (F->helper.owns(key)) {
                hkeys[8 * j + hn[j]] = key;
                hw[8 * j + hn[j]++] = rq[j]->w[i];
                ++rows;
            } else {   // the CPU lane's: its RAM-tier blob, as the call a token takes it
                cblob[j][cn[j]] = (const uint8_t*) rq[j]->cpu_src[i];
                cw[j][cn[j]++] = rq[j]->w[i];
            }
        }
    }
    bool posted = false;
    if (rows > 0 && !F->helper_failed.load(std::memory_order_acquire)) {
        posted = F->helper.win_post(ly.gu_type, ly.d_type, ly.down_off, g.swiglu_exp, nb, hn, hkeys, hw, hx,
                                    F->helper_error);
        if (!posted) F->helper_failed.store(true, std::memory_order_release);
    }
    // the CPU lane's experts meanwhile (each token's own, in its plan order)
    static thread_local std::vector<float> cpu_buf;
    if (cpu_buf.size() < (size_t) kWinMax * E) cpu_buf.assign((size_t) kWinMax * E, 0.0f);
    const auto cpu_part = [&](int j) { return cpu_buf.data() + (size_t) j * E; };
    int cpu_ne = 0;
    for (int j = 0; j < nb; ++j)
        if (cn[j] > 0) {
            fast_cpu_experts(il, cn[j], cblob[j], cw[j], rq[j]->x, cpu_part(j));
            cpu_ne += cn[j];
        }
    // (tokens without a helper expert keep a zero part, as the call a token leaves it; a failed call zeroes all)
    for (int j = 0; j < nb; ++j)
        if (hn[j] == 0) std::fill_n(ans[j]->part, E, 0.0f);
    bool got = posted;
    if (posted && !F->helper.win_wait(nb, hn, hout, F->helper_error)) {
        got = false;
        F->helper_failed.store(true, std::memory_order_release);
    }
    for (int j = 0; j < nb; ++j) {
        float* p = ans[j]->part;
        if (!got && hn[j] > 0) std::fill_n(p, E, 0.0f);
        if (cn[j] > 0)
            for (int e = 0; e < E; ++e) p[e] += cpu_part(j)[e];
    }
    std::atomic_thread_fence(std::memory_order_release);
    for (int j = 0; j < nb; ++j) ans[j]->seq = seq[j];
    F->helper_experts.fetch_add((uint64_t) rows, std::memory_order_relaxed);
    F->helper_routes.fetch_add(rows > 0, std::memory_order_relaxed);
    F->helper_us.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                               std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
    if (cpu_ne > 0) {
        F->cpu_experts.fetch_add((uint64_t) cpu_ne, std::memory_order_relaxed);
        F->cpu_routes.fetch_add(1, std::memory_order_relaxed);
    }
}

void Glm5Model::win_cpu_merged(int il, int nb, const gf::MoeRequest* const* rq, gf::CpuAnswer* const* ans,
                               const unsigned int* seq) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const auto& Ly = F->L[(size_t) il];
    const auto& nf = F->cpu_fmt[(size_t) il];
    namespace kc = maya::kernels::cpu;
    const int n_ff = g.n_ff_exp, n_embd = g.n_embd, K = g.n_exp_used;
    auto& C = F->cpu_win;
    constexpr int kMaxE = kWinMax * 8;
    const auto t0 = std::chrono::steady_clock::now();
    // the tokens' CPU experts in plan order (their sums' order), each entry mapped to its distinct expert
    int ne[kWinMax] = {};
    float w[kWinMax][8];
    int ent[kWinMax][8];
    const uint8_t* ublob[kMaxE];
    int u_n[kMaxE] = {}, u_ent[kMaxE][kWinMax];
    int nu = 0;
    for (int j = 0; j < nb; ++j)
        for (int i = 0; i < K; ++i)
            if ((rq[j]->cpu_mask >> i) & 1u) {
                const uint8_t* b = (const uint8_t*) rq[j]->cpu_src[i];
                const int e = j * 8 + ne[j];
                w[j][ne[j]] = rq[j]->w[i];
                ent[j][ne[j]++] = e;
                int u = 0;
                while (u < nu && ublob[u] != b) ++u;
                if (u == nu) ublob[nu++] = b;
                u_ent[u][u_n[u]++] = e;
            }
    const size_t act_b = kc::kNativeActBytes, h_b = kc::kNativeHBytes;
    if (!Ly.exl3)
        for (int j = 0; j < nb; ++j) kc::native_quant_act(nf, rq[j]->x, C.act.data() + (size_t) j * act_b);
    // the distinct experts into two halves of about equal cost (greedy, costliest first)
    const double extra = Ly.exl3 ? 0.2 : kc::native_multi_rows_exact(nf.gu_type) ? 0.3 : 0.8;
    const auto cost = [&](int u) { return 1.0 + extra * (u_n[u] - 1); };
    int order[kMaxE], half[2][kMaxE], nh[2] = {0, 0};
    double load[2] = {0.0, 0.0};
    for (int u = 0; u < nu; ++u) order[u] = u;
    std::sort(order, order + nu, [&](int a, int b) { return cost(a) > cost(b); });
    // (MAYA_GLM_WIN_X3_POOLS=1: an EXL3 layer on the first lane's pool alone - A/B)
    static const int x3_pools = [] {
        const char* v = getenv("MAYA_GLM_WIN_X3_POOLS");
        return v != nullptr && std::atoi(v) == 1 ? 1 : 2;
    }();
    // a batched rows group (win_rows) or 1-socket merged window (MAYA_GLM_WIN_CPU_MERGE): every expert on F->cpu_pool
    const bool own = rq[0]->win_rows != 0 || F->win_lane[0] == nullptr || F->win_lane[1] == nullptr;
    for (int k = 0; k < nu; ++k) {
        const int h = own || (Ly.exl3 && x3_pools == 1) || load[0] <= load[1] ? 0 : 1;
        half[h][nh[h]++] = order[k];
        load[h] += cost(order[k]);
    }
    // one half on a pool: gate/up, the h quants, down - each cut into pieces of equal cost, about 2 a thread
    const auto run_half = [&](int h, glmfast::Workers& pool) {
        const int* hu = half[h];
        const int n = nh[h];
        if (n == 0) return;
        const int TJ = 2 * pool.active();
        const auto pieces = [&](int rows, const std::function<void(int u, int r0, int r1)>& fn) {
            double tot = 0;
#pragma unroll
            for (int k = 0; k < n; ++k) tot += rows * cost(hu[k]);
            pool.run(TJ, [&](int job) {
                const double lo = tot * job / TJ, hi = tot * (job + 1) / TJ;
                double s0 = 0;
                for (int k = 0; k < n; ++k) {
                    const int u = hu[k];
                    const double c = cost(u), s1 = s0 + rows * c;
                    if (s1 > lo && s0 < hi) {
                        // row r is this piece's when its start s0 + r c lies in [lo, hi)
                        const int r0 = std::max(0, (int) std::ceil((lo - s0) / c - 1e-9));
                        const int r1 = std::min(rows, (int) std::ceil((hi - s0) / c - 1e-9));
                        if (r1 > r0) fn(u, r0, r1);
                    }
                    s0 = s1;
                }
            });
        };
        /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
        pieces(n_ff, [&](int u, int r0, int r1) {
            const void* a[kWinMax];
            float* o[kWinMax];
#pragma unroll
            for (int k = 0; k < u_n[u]; ++k) {
                a[k] = C.act.data() + (size_t) (u_ent[u][k] / 8) * act_b;
                o[k] = C.ff.data() + (size_t) u_ent[u][k] * n_ff;
            }
            kc::native_gu_rows_split(nf, ublob[u], ublob[u] + Ly.gu_bytes, a, u_n[u], o, r0, r1, g.swiglu_exp);
        });
#pragma unroll
        for (int k = 0; k < n; ++k)
            for (int q = 0; q < u_n[hu[k]]; ++q) {
                const int e = u_ent[hu[k]][q];
                kc::native_quant_h(nf, C.ff.data() + (size_t) e * n_ff, C.hq.data() + (size_t) e * h_b);
            }
        /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
        pieces(n_embd, [&](int u, int r0, int r1) {
            const void* hh[kWinMax];
            float* o[kWinMax];
#pragma unroll
            for (int k = 0; k < u_n[u]; ++k) {
                hh[k] = C.hq.data() + (size_t) u_ent[u][k] * h_b;
                o[k] = C.dn.data() + (size_t) u_ent[u][k] * n_embd;
            }
            kc::native_down_rows_split(nf, ublob[u] + Ly.down_off, hh, u_n[u], o, r0, r1);
        });
    };
    // EXL3: lane_experts' jobs over a half's distinct experts, each piece's byte-sum products for all the expert's
    // tokens at once (jobs claimed in turn: an expert's jobs cost more the more tokens it serves)
    const size_t x3_per = X3Rows::floats(n_embd, n_ff);
    const auto x3_rows = [&](int e) { return X3Rows{C.x3.data() + (size_t) e * x3_per, n_embd, n_ff}; };
    const auto x3_p = [&](int u, int r) { return x3_part(ublob[u], Ly.xl, r, n_embd, n_ff); };
    static const bool fuse_combine = [] {
        const char* v = getenv("MAYA_GLM_WIN_FUSE_COMBINE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool fused_comb = fuse_combine && own && Ly.exl3 && nb >= 2 && nh[0] > 0 && F->cpu_pool != nullptr;
    struct alignas(64) TokRem {
        std::atomic<int> v;
    };
    TokRem tok_rem[kWinMax];
    if (fused_comb)
        for (int j = 0; j < nb; ++j) tok_rem[j].v.store(ne[j], std::memory_order_relaxed);
    const auto run_half_x3 = [&](int h, glmfast::Workers& pool, bool with_tail) {
        const int* hu = half[h];
        const int n = nh[h];
        if (n == 0) return;
        const auto ents = [&](int u, X3Rows* R) {
#pragma unroll
            for (int k = 0; k < u_n[u]; ++k) R[k] = x3_rows(u_ent[u][k]);
        };
        /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
        x3_jobs_tail(
            pool, n, n_embd, n_ff,
            [&](int i, int r, int q) {
            const int u = hu[i];
            X3Rows R[kWinMax] = {};
            const float* x[kWinMax];
            ents(u, R);
#pragma unroll
            for (int k = 0; k < u_n[u]; ++k) x[k] = rq[u_ent[u][k] / 8]->x;
            x3_gate_up_prep(R, x, u_n[u], x3_p(u, r), r, q);
        /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
            },
            [&](int i, int r, int q, int c0, int c1) {
            const int u = hu[i];
            X3Rows R[kWinMax] = {};
            ents(u, R);
            x3_gate_up_rows(R, u_n[u], x3_p(u, r), r, q, c0, c1);
        /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
            },
            [&](int i, int q) {
            const int u = hu[i];
            X3Rows R[kWinMax] = {};
            ents(u, R);
            const kc::Exl3Part pt[3] = {x3_p(u, 0), x3_p(u, 1), x3_p(u, 2)};
            x3_down_prep(R, u_n[u], pt, q, g.swiglu_exp);
        /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
            },
            [&](int i, int q, int c0, int c1) {
            const int u = hu[i];
            X3Rows R[kWinMax] = {};
            ents(u, R);
            x3_down_rows(R, u_n[u], x3_p(u, 2), q, c0, c1);
            },
            [&](int i, int b) {
            const int u = hu[i];
#pragma unroll
            for (int k = 0; k < u_n[u]; ++k)
                x3_down_block(x3_rows(u_ent[u][k]), x3_p(u, 2), b);
            },
            with_tail ? nb : 0,
            [&](int i) {
            const int u = hu[i];
#pragma unroll
            for (int k = 0; k < u_n[u]; ++k)
                tok_rem[u_ent[u][k] / 8].v.fetch_sub(1, std::memory_order_release);
            },
            [&](int j) {
            while (tok_rem[j].v.load(std::memory_order_acquire) > 0) glmfast::cpu_relax();
            float* out = ans[j]->part;
            const float* dn[8];
#pragma unroll
            for (int i = 0; i < ne[j]; ++i) dn[i] = x3_rows(ent[j][i]).dn();
            win_combine_weighted(n_embd, ne[j], w[j], dn, out);
            std::atomic_thread_fence(std::memory_order_release);
            ans[j]->seq = seq[j];
            });
    };
    // half 1 on the second lane, half 0 here on the first lane's pool (its thread is idle: no window token is queued)
    if (own) {
        if (Ly.exl3) run_half_x3(0, *F->cpu_pool, fused_comb);
        else run_half(0, *F->cpu_pool);
    } else {
        std::atomic<int> done{0};
        const std::function<void(glmfast::Workers&)> fn1 = [&](glmfast::Workers& pool) {
            if (Ly.exl3) run_half_x3(1, pool, false);
            else run_half(1, pool);
        };
        FastState::WinLane::Job j1;
        j1.fn = &fn1;
        j1.done = &done;
        F->win_lane[1]->push(j1);
        if (Ly.exl3) run_half_x3(0, *F->win_lane[0]->pool, false);
        else run_half(0, *F->win_lane[0]->pool);
        while (done.load(std::memory_order_acquire) == 0) cpu_relax();
    }
    if (!fused_comb) {
        for (int j = 0; j < nb; ++j) {
            float* out = ans[j]->part;
            const float* dn[8];
            for (int i = 0; i < ne[j]; ++i)
                dn[i] = Ly.exl3 ? x3_rows(ent[j][i]).dn() : C.dn.data() + (size_t) ent[j][i] * n_embd;
            win_combine_weighted(n_embd, ne[j], w[j], dn, out);
        }
        std::atomic_thread_fence(std::memory_order_release);
        for (int j = 0; j < nb; ++j) ans[j]->seq = seq[j];
    }
    F->cpu_experts.fetch_add((uint64_t) nu, std::memory_order_relaxed);
    F->cpu_routes.fetch_add((uint64_t) nb, std::memory_order_relaxed);
    F->cpu_us.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t0).count(),
                        std::memory_order_relaxed);
}

// a verify window's two CPU lanes (FastState::win_lane): lane 0 on pool p0, lane 1 on p1, their threads on the CPUs
// c0 / c1 (empty: unpinned), and the merged layer's rows.  One GPU: its own pool and a second one on another node;
// a two-GPU split's batched window: its pool and the other part's (idle while the window is on this part)
void Glm5Model::win_lanes_make(std::shared_ptr<glmfast::Workers> p0, std::shared_ptr<glmfast::Workers> p1,
                               const std::vector<int>& c0, const std::vector<int>& c1) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    namespace kc = maya::kernels::cpu;
    for (int k = 0; k < 2; ++k) {
        auto* L = new FastState::WinLane();
        L->pool = k == 0 ? p0 : p1;
        L->act.assign(kc::kNativeActBytes, 0);
        L->hq.assign((size_t) 8 * kc::kNativeHBytes, 0);
        L->ff.assign((size_t) 8 * g.n_ff_exp, 0.0f);
        L->dn.assign((size_t) 8 * g.n_embd, 0.0f);
        if (exl3_) L->x3.assign(8 * X3Rows::floats(g.n_embd, g.n_ff_exp), 0.0f);
        // its thread: spins 20 ms for the next route (a window's routes come back to back), then sleeps
        L->th = std::thread([this, F, L] {
            for (;;) {
                auto t0 = std::chrono::steady_clock::now();
                int spins = 0;
                while (L->tail.load() == L->head.load()) {
                    if (L->quit.load(std::memory_order_relaxed)) return;
                    cpu_relax();
                    if ((++spins & 255) == 0 &&
                        std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(20)) {
                        std::unique_lock<std::mutex> lk(L->mu);
                        L->sleeping.fetch_add(1);
                        L->cv.wait(lk, [&] { return L->quit.load() || L->tail.load() != L->head.load(); });
                        L->sleeping.fetch_sub(1);
                        t0 = std::chrono::steady_clock::now();
                    }
                }
                if (L->quit.load()) return;
                const unsigned int t = L->tail.load(std::memory_order_relaxed);
                const FastState::WinLane::Job& j = L->q[t % FastState::WinLane::kJobs];
                if (j.fn != nullptr) {
                    (*j.fn)(*L->pool);
                    j.done->store(1, std::memory_order_release);
                    L->tail.store(t + 1, std::memory_order_release);
                    continue;
                }
                const auto c0 = std::chrono::steady_clock::now();
                lane_experts(*L->pool, L->act.data(), L->hq.data(), L->ff.data(), L->dn.data(), L->x3.data(), j.il,
                             j.ne, j.blob, j.w, j.x, j.ans->part);
                std::atomic_thread_fence(std::memory_order_release);
                j.ans->seq = j.seq;
                F->cpu_experts.fetch_add((uint64_t) j.ne, std::memory_order_relaxed);
                F->cpu_routes.fetch_add(1, std::memory_order_relaxed);
                F->cpu_us.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - c0).count(),
                                    std::memory_order_relaxed);
                L->tail.store(t + 1, std::memory_order_release);
            }
        });
        glmfast::pin_thread(L->th.native_handle(), k == 0 ? c0 : c1);
        F->win_lane[k] = L;
    }
    cpu_win_alloc(F, g, exl3_);
}

void Glm5Model::win_lanes_stop() {
    if (fast_ == nullptr) return;
    for (auto*& L : fast_->win_lane)
        if (L != nullptr) {
            L->stop();
            delete L;
            L = nullptr;
        }
}

void Glm5Model::fast_cpu_experts(int il, int ne, const uint8_t* const* blob, const float* w, const float* x, float* out) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const auto& Ly = F->L[(size_t) il];
    const auto& nf = F->cpu_fmt[(size_t) il];
    namespace kc = maya::kernels::cpu;
    const int n_ff = g.n_ff_exp, n_embd = g.n_embd;
    lane_experts(*F->cpu_pool, F->cpu_act.data(), F->cpu_hq.data(), F->cpu_ff.data(), F->cpu_dn.data(),
                 F->cpu_x3.data(), il, ne, blob, w, x, out);
    // MAYA_GLM_CPU_LANE_VERIFY=1 (debug, slow): the same experts in double precision from ggml's dequantised rows;
    // the relative L2 distance of the lane's sum, accumulated and printed every 16 calls
    static const bool verify = getenv("MAYA_GLM_CPU_LANE_VERIFY") != nullptr;
    if (verify && !Ly.exl3) {
        static double e2 = 0, n2 = 0, worst = 0;
        static int calls = 0;
        const ggml_type_traits* tg = ggml_get_type_traits((ggml_type) Ly.gu_type);
        const ggml_type_traits* td = ggml_get_type_traits((ggml_type) Ly.d_type);
        std::vector<float> row((size_t) std::max(n_embd, n_ff));
        std::vector<double> hr((size_t) n_ff), ref((size_t) n_embd, 0.0);
        const double lim = g.swiglu_exp;
        for (int i = 0; i < ne; ++i) {
            for (int r = 0; r < n_ff; ++r) {
                double gs = 0.0, us = 0.0;
                tg->to_float(blob[i] + (size_t) r * nf.gu_row, row.data(), n_embd);
                for (int c = 0; c < n_embd; ++c) gs += (double) row[(size_t) c] * x[c];
                tg->to_float(blob[i] + Ly.gu_bytes + (size_t) r * nf.gu_row, row.data(), n_embd);
                for (int c = 0; c < n_embd; ++c) us += (double) row[(size_t) c] * x[c];
                gs = std::min(gs, lim);
                us = std::min(std::max(us, -lim), lim);
                hr[(size_t) r] = gs / (1.0 + std::exp(-gs)) * us;
            }
            for (int r = 0; r < n_embd; ++r) {
                double s = 0.0;
                td->to_float(blob[i] + Ly.down_off + (size_t) r * nf.d_row, row.data(), n_ff);
                for (int j = 0; j < n_ff; ++j) s += (double) row[(size_t) j] * hr[(size_t) j];
                ref[(size_t) r] += w[i] * s;
            }
        }
        double a = 0, b = 0;
        for (int r = 0; r < n_embd; ++r) {
            a += (out[r] - ref[(size_t) r]) * (out[r] - ref[(size_t) r]);
            b += ref[(size_t) r] * ref[(size_t) r];
        }
        e2 += a;
        n2 += b;
        worst = std::max(worst, std::sqrt(a / std::max(b, 1e-30)));
        if (++calls % 16 == 0)
            std::fprintf(stderr, "cpu lane verify (%d calls, layer %d): relative L2 error %.5f, worst call %.5f\n", calls, il,
                         std::sqrt(e2 / n2), worst);
    }
}

// The CPU lane's pool a split's parts share (fast_cpu_lane_setup): made by the first part, found by the later ones -
// one model a process; a reload, or another count, makes a new one.  Concurrent (Workers): the parts' routes run at
// once, a later part's jobs first (MAYA_GLM_CPU_CONCURRENT=0: one route at a time - A/B)
// MAYA_GLM_POOL_CPUS=<cpu,cpu,...>: the shared pool's workers one to a CPU, in that order (unset: unpinned);
// MAYA_GLM_SVC_CPUS<n>=<cpu,...>: CUDA<n>'s service thread (its routes' last worker) on those CPUs
static std::vector<int> cpu_list_env(const std::string& name) {
    std::vector<int> v;
    const char* e = getenv(name.c_str());
    if (e == nullptr) return v;
    std::stringstream ss(e);
    std::string t;
    while (std::getline(ss, t, ','))
        if (!t.empty()) v.push_back(std::atoi(t.c_str()));
    return v;
}

static std::shared_ptr<glmfast::Workers> shared_cpu_pool(int threads) {
    static std::mutex mu;
    static std::weak_ptr<glmfast::Workers> held;
    static const bool concurrent = [] {
        const char* v = getenv("MAYA_GLM_CPU_CONCURRENT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    std::lock_guard<std::mutex> lk(mu);
    std::shared_ptr<glmfast::Workers> p = held.lock();
    if (p == nullptr || p->size() != threads) {
        const std::vector<int> cpus = cpu_list_env("MAYA_GLM_POOL_CPUS");
        p = std::make_shared<glmfast::Workers>(threads - 1, 20000, cpus, concurrent, !cpus.empty());
        held = p;
    }
    return p;
}

// This process's physical cores (distinct package/core pairs among the CPUs it may run on); 0 when unknown.
static int physical_cores() {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return 0;
    std::vector<std::pair<int, int>> seen;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &set)) continue;
        const std::string b = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        int pk = -1, co = -1;
        std::ifstream(b + "physical_package_id") >> pk;
        std::ifstream(b + "core_id") >> co;
        if (co < 0) return 0;
        if (std::find(seen.begin(), seen.end(), std::make_pair(pk, co)) == seen.end()) seen.push_back({pk, co});
    }
    return (int) seen.size();
#elif defined(_WIN32)
    // Windows: the processor cores (each one entry, whatever its SMT threads)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return 0;
    std::vector<uint8_t> buf(len);
    auto* info = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) buf.data();
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &len)) return 0;
    int cores = 0;
    for (DWORD at = 0; at < len;) {
        auto* e = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) (buf.data() + at);
        if (e->Relationship == RelationProcessorCore) ++cores;
        at += e->Size;
    }
    return cores;
#else
    return 0;
#endif
}

// MAYA_GLM_CPU_CAL file: replace key's line with vals (empty: drop it)
static void cal_put(const std::string& file, const std::string& key, const std::string& vals) {
    std::string keep;
    if (FILE* cf = std::fopen(file.c_str(), "r")) {
        char line[2048];
        while (std::fgets(line, sizeof line, cf)) {
            const char* tab = std::strrchr(line, '\t');
            if (tab == nullptr || std::string(line, (size_t) (tab - line)) != key) keep += line;
        }
        std::fclose(cf);
    }
    if (!vals.empty()) keep += key + "\t" + vals + "\n";
    const std::string tmp = file + ".tmp";
    if (FILE* cf = std::fopen(tmp.c_str(), "w")) {
        const bool ok = std::fputs(keep.c_str(), cf) >= 0;
        if (std::fclose(cf) == 0 && ok) {
            std::error_code ec;
            std::filesystem::rename(tmp, file, ec);
        }
    }
}

// (" row <ms>": a prompt row's cost, after the numbers - a build before it reads the first four and passes over it)
static std::string cal_vals(double c, double p, double ps, double ref, double row) {
    char v[160];
    std::snprintf(v, sizeof v, ref > 0.0 ? "%.4f %.4f %.4f %.4f" : "%.4f %.4f %.4f", c, p, ps, ref);
    if (row > 0.0) std::snprintf(v + std::strlen(v), sizeof v - std::strlen(v), " row %.4f", row);
    return v;
}

// The one-pool lane (one GPU's pool, or the pool a split's GPUs share) on a PC with two NUMA nodes or more.  Left to
// the OS, its threads landed differently from start to start: a 2 x 20-core Xeon's 36 threads timed 0.131 ms an expert
// on some starts and 0.233 on others, nothing between (each timing its own plan, greedy answers and speed).  So the
// pool is pinned, one of two fixed ways:
//   spread  a thread a physical core, the same count on every node (cpus[i] is worker i's CPU; the rule)
//   packed  every thread on the CPUs of one node (the GPU's) - kept only where the timing measured it clearly faster
// lane_pin_cpus fills both; `rest` = one CPU of every core spread leaves free (the callers: the service threads).
// Empty lists (nothing is pinned, as before): one node, no NUMA, not Linux, too few cores, MAYA_GLM_CPU_PIN=0.
struct LanePin {
    std::vector<int> spread, packed, rest;
};
static LanePin lane_pin_cpus(int threads, int gpu_node) {
    LanePin P;
#ifdef __linux__
    if (const char* v = getenv("MAYA_GLM_CPU_PIN"); v != nullptr && v[0] != '\0' && std::atoi(v) == 0) return P;
    const auto groups = cpu_groups();
    if (groups.size() < 2 || threads < 2) return P;
    std::vector<std::vector<int>> first;   // by node: one CPU of each physical core
    for (const auto& g : groups) {
        std::vector<std::pair<int, int>> seen;
        first.emplace_back();
        for (int c : g.second)
            if (const auto k = cpu_core(c); std::find(seen.begin(), seen.end(), k) == seen.end()) {
                seen.push_back(k);
                first.back().push_back(c);
            }
    }
    for (int i = 0; i < threads; ++i) {
        const auto& f = first[(size_t) i % first.size()];
        if ((size_t) i / first.size() >= f.size()) return LanePin{};   // a node without the cores for its share
        P.spread.push_back(f[(size_t) i / first.size()]);
    }
    for (const auto& f : first)
        for (int c : f)
            if (std::find(P.spread.begin(), P.spread.end() - 1, c) == P.spread.end() - 1) P.rest.push_back(c);
    const auto* pk = &groups[0];
    for (const auto& g : groups)
        if (g.first == gpu_node) pk = &g;
    if ((int) pk->second.size() >= threads) P.packed = pk->second;
#else
    (void) threads, (void) gpu_node;
#endif
    return P;
}
// the shared pool's placement is one for the process: 0 not set yet, 1 spread, 2 packed
static std::atomic<int> g_shared_lane_pin{0};

// MAYA_GLM_LANE_WHERE=1 (a test's log line, Linux): where the lane's threads run right now - each takes one job that
// reads sched_getcpu() and holds its CPU for 3 ms, so every thread of the pool answers - and the NUMA nodes the
// timed experts' pages sit on (move_pages as a query).  One line: threads a node, cores holding two threads, pages a node.
static void lane_where(int dev, glmfast::Workers& pool, int threads, const std::vector<const uint8_t*>& blobs,
                       size_t blob, const char* when) {
#ifdef __linux__
    std::vector<int> at((size_t) threads, -1);
    pool.run(threads, [&](int i) {
        at[(size_t) i] = sched_getcpu();
#pragma unroll
        for (const auto t0 = std::chrono::steady_clock::now();
             std::chrono::steady_clock::now() - t0 <
             std::chrono::milliseconds(3);) {}
    });
    const auto groups = cpu_groups();
    std::string per_node, cpus;
    std::vector<std::pair<int, int>> cores;
    for (const auto& [node, list] : groups) {
        int n = 0;
        for (int c : at) n += std::find(list.begin(), list.end(), c) != list.end();
        per_node += " node " + std::to_string(node) + ": " + std::to_string(n);
    }
    for (int c : at) {
        cpus += " " + std::to_string(c);
        if (c >= 0) cores.push_back(cpu_core(c));
    }
    std::sort(cores.begin(), cores.end());
    const int distinct = (int) (std::unique(cores.begin(), cores.end()) - cores.begin());
    std::vector<void*> pages;
    for (const uint8_t* b : blobs)
        for (size_t off = 0; off < blob; off += blob / 8 + 1) pages.push_back((void*) ((uintptr_t) (b + off) & ~(uintptr_t) 4095));
    std::vector<int> status(pages.size(), -1);
    std::string mem = " ?";
    if (!pages.empty() && syscall(SYS_move_pages, 0, (unsigned long) pages.size(), pages.data(), nullptr, status.data(), 0) == 0) {
        mem.clear();
        for (const auto& g : groups) {
            int n = 0;
            for (int st : status) n += st == g.first;
            mem += " node " + std::to_string(g.first) + ": " + std::to_string(n);
        }
    }
    std::fprintf(stderr, "glm fast: CUDA%d CPU lane where (%s): %d threads -%s | %d cores, %d threads share one | timed "
                         "experts' pages -%s | CPUs%s\n", dev, when, threads, per_node.c_str(), distinct,
                 (int) cores.size() - distinct, mem.c_str(), cpus.c_str());
#else
    (void) dev, (void) pool, (void) threads, (void) blobs, (void) blob, (void) when;
#endif
}

// THE SAVED TIMING BELONGS TO THE PC, NOT TO THE BUILD.  Its key's first field used to be the build stamp, so every
// update timed the lane again; the timing wobbles with whatever else the PC does (one quiet V100 box: 0.13 ms an
// expert one start, 0.24 another), the expert split follows it, and a user's greedy answers changed once after each
// update.  Now the first field names the PC's CPU (kCalEpoch: raised by hand in a release whose lane kernels change
// speed on purpose) and the rest of the key the model, card, link and pool as before - an update reads the values the
// PC already plans with.  A line an older build saved (any other first field, the same rest) is taken over as it is:
// the newest one, so the answers stay those of the build in use before the update.
constexpr int kCalEpoch = 1;
static std::string cal_pc() {
    std::string cpu;
#if defined(_WIN32)
    if (const char* v = getenv("PROCESSOR_IDENTIFIER")) cpu = v;
#else
    if (FILE* f = std::fopen("/proc/cpuinfo", "r")) {
        char line[512];
        while (cpu.empty() && std::fgets(line, sizeof line, f))
            if (std::strncmp(line, "model name", 10) == 0)
                if (const char* c = std::strchr(line, ':')) cpu = c + 1;
        std::fclose(f);
    }
#endif
    std::string out;
    for (char ch : cpu)   // (one line, no tab or '|': the key's separators)
        if (ch != '\t' && ch != '\n' && ch != '\r' && ch != '|' && !(ch == ' ' && (out.empty() || out.back() == ' ')))
            out += ch;
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return "cal" + std::to_string(kCalEpoch) + " cpu " + (out.empty() ? "?" : out) + " x" +
           std::to_string(std::thread::hardware_concurrency());
}
// a key without its first field (the PC's, or an older build's stamp)
static std::string cal_rest(const std::string& key) {
    const size_t at = key.find(" | ");
    return at == std::string::npos ? std::string() : key.substr(at + 3);
}
// A timing taken again (maya --speed-calibration marks the saved line "redo"; MAYA_GLM_CPU_CAL_REDO=1) replaces a
// saved value only when the new one is clearly FASTER - by more than 25%.  Within 25% it is the same PC measured at
// another moment, and the plans (so the answers) stay as they are.  A slower one is not the PC's speed either: other
// work only ever adds time (the calibration keeps its fastest round for the same reason), and where the lane's
// threads land differs from start to start - a quiet two-socket box (2 x 20 cores, 36 lane threads) times an expert
// at 0.131 ms on one start and 0.233 ms on the next, nothing in between.  So the saved timing moves towards the PC's
// own speed, at most once or twice, and then stays whatever a later moment measures.  (MAYA_GLM_CPU_CAL_REDO=2: the
// new timing as it is - a PC that did get slower without its CPU, card or thread count changing.)  True: all kept
constexpr double kCalKeep = 1.25;
static bool cal_keep(const double* was, double* now, bool as_it_is) {
    bool same = true;
    for (int i = 0; i < 3; ++i) {
        const bool take = as_it_is ? std::fabs(now[i] - was[i]) > 5e-5 : !(was[i] > 0.0) || now[i] < was[i] / kCalKeep;
        if (take) same = false;
        else now[i] = was[i];
    }
    return same;
}

// the CPU lane's lane-call overhead the split plans with (ms a call), and the split itself: of f RAM-tier experts,
// the k the host computes so the slower lane finishes first - max(PCIe (f - k) p, overhead + k c); ties keep the PCIe
// lane.  `tab`: the k's, one per f, for the log
constexpr double kLaneOverMs = 0.04;
static unsigned long long lane_plan(double c_ms, double p_ms, std::string* tab = nullptr) {
    unsigned long long plan = 0;
    for (int f = 0; f <= 8; ++f) {
        int k = 0;
        double best = p_ms * f;
        for (int kk = 1; kk <= f; ++kk) {
            const double t = std::max(p_ms * (f - kk), kLaneOverMs + c_ms * kk);
            if (t < best - 1e-9) {
                best = t;
                k = kk;
            }
        }
        plan |= (unsigned long long) k << (4 * f);
        if (tab != nullptr) *tab += " " + std::to_string(k);
    }
    return plan;
}

// The CPU LANE, on by default: one thread per physical core (split evenly across the parts of a layer split);
// MAYA_GLM_CPU_LANE=<threads> sets the count, 0 turns it off; MAYA_GLM_CPU_LANE<n>=<threads> sets one GPU's own
// (CUDA<n>: a slow link wants more threads than a fast one).  Measures this machine once - one expert on the CPU
// pool vs one over PCIe - and derives the split: of f RAM-tier experts in a route, the k the host computes so that
// the slower of the two lanes finishes first (MAYA_GLM_CPU_PLAN=<digits for f = 0..8> overrides).  A CPU slower
// than the PCIe link at every f leaves the lane off.
bool Glm5Model::fast_cpu_lane_setup(std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    if (tp_on()) {   // tensor parallel (this version): every expert slice in VRAM, no CPU lane
        F->cpu_fmt.assign(F->L.size(), maya::kernels::cpu::NativeFmt{});
        return true;
    }
    const char* lv = getenv(("MAYA_GLM_CPU_LANE" + std::to_string(dev_)).c_str());
    const bool own_count = lv != nullptr;   // this card's own count: a pool of its own
    if (lv == nullptr) lv = getenv("MAYA_GLM_CPU_LANE");
    // a split of 3+ GPUs runs its parts one after another - a decode token visits the cards in turn, and the pipelined
    // speculative decode, which runs two at once, is a two-part one - so ONE pool serves every part, sized as one
    // GPU's (Strata: one expert pool for the process).  A pool per part, cores / parts each, left most of the CPU idle -
    // and as idle workers spin 20 ms after a batch, more threads a part would have spun against the card at work.
    // Maya-L on 9 GPUs, 88 vCPUs, fresh prompts (95.8% VRAM hits): 9 threads a card 0.74 ms a RAM-tier expert, 25.7
    // tok/s; one pool of 40 0.32 ms, 30.7 tok/s; an 8K prompt, whose chunks take the pool in turn, 1265 -> 1466 tok/s.
    // MAYA_GLM_CPU_SHARED=0: a pool per part (A/B); 1: one pool for a two-GPU split too.
    const char* shv = getenv("MAYA_GLM_CPU_SHARED");
    const bool shared = n_parts_ >= 2 && !own_count &&
                        (shv != nullptr && shv[0] != '\0' ? std::atoi(shv) != 0 : n_parts_ >= 3);
    int threads = 0;
    if (lv != nullptr) {
        threads = std::max(0, std::min(64, std::atoi(lv)));
    } else {
        int cores = physical_cores();
        // glm-dsa B15.5: the affinity mask, not the machine (glm-dsa only; Maya's hardware_concurrency otherwise)
        const int hw_cpus = g_.arch == GlmArch::GlmDsa ? glmaff::mask_cpus() : (int) std::thread::hardware_concurrency();
        if (cores <= 0) cores = hw_cpus / 2;
        threads = cores;
        // cores without SMT siblings (Intel's Arrow Lake, E-core parts): a thread a core spins on EVERY CPU, and the
        // disk readers, the service and the main thread wait for a time slice - two thirds of them leave the rest free
        // (24-core Ultra 9 275HX, Windows, 33 GB RAM tier, the same 36.6 disk reads a token: 24 threads 2.1 tok/s and
        // a disk wait 16.8 ms, 20 3.5 tok/s, 16 3.8 tok/s and 8.1 ms, 12 3.8 tok/s; shard views released: 24 threads
        // 5.7 tok/s, 16 7.6)
        if (const int logical = hw_cpus; logical > 0 && cores >= logical)   // glm-dsa B15.5
            threads = logical * 2 / 3;
        // one GPU: at most one NUMA node's worth, less 4 - a spinning pool on both sockets syncs across them, and the
        // CPUs left free keep the main thread's event wait, the service and warm-up threads off the spinning ones
        // (2-socket Xeon, 88 vCPUs, Q3_K experts: 88 threads 531 us an expert, 44 216 us, 44 with the RAM tier
        // interleaved 152 us - ~85 of the ~105 GB/s this host reads; a pool per socket, tried, did not add to that)
        if (n_parts_ == 1 || shared)
            if (const int node = numa_node_cpus(); node > 0 && threads > node - 4) threads = node - 4;
        if (shared)
            threads = std::min(threads, cores - (n_parts_ - 1));   // a core for each other part's service thread
        else
            threads /= std::max(1, n_parts_);   // a two-part split's parts can run at once: one pool each
        if (threads < 2) threads = 0;   // one core is the service thread's
    }
    // a split whose parts have a pool each (two GPUs, or MAYA_GLM_CPU_SHARED=0): each part's pool on CPUs of its own
    // (part_cpus: whole NUMA nodes while there are enough, runs of whole cores of a shared one otherwise), at most those
    // CPUs less the part's share of the 4 a node keeps free, like one GPU's - the shared pool is one GPU's, unpinned.  Unpinned, the parts' pools (half the vCPUs each) shared the cores: a part works while the other's idle
    // workers spin, and the 2-socket Xeon's 3090 + 5060 Ti split took 0.28 ms an expert where one GPU's pool took 0.15
    // (and with MTP drafting both parts run at once).  The RAM tier stays interleaved (one socket reading only its own
    // memory: 54 GB/s, interleaved 77).  By default only on a host with two NUMA nodes or more, where it measured
    // faster; on one node the unpinned pools sharing every core were (two V100s, one 14-core Xeon: 25.8 tok/s against
    // 24.7 pinned).  MAYA_GLM_CPU_PIN=1 / 0 pins / unpins on any host.
    std::vector<int> pin_cpus;
    int pin_node = -1;
    const char* pin_env = getenv("MAYA_GLM_CPU_PIN");
    const bool pin = pin_env != nullptr && pin_env[0] ? std::atoi(pin_env) != 0 : numa_nodes().size() >= 2;
    if (n_parts_ >= 2 && !shared && threads > 0 && pin) {
        std::vector<int> gpu_node;
        for (int d : split_devs_) gpu_node.push_back(gpu_numa_node(d));
        int spare = 4;
        pin_cpus = part_cpus(part_, n_parts_, gpu_node, pin_node, spare, g_.arch == GlmArch::GlmDsa);
        // a thread a physical core, as unpinned - their SMT siblings are the CPUs left free (one CCD of a 5900X a
        // part: 10 threads on its 6 cores 10.88 tok/s, 6 threads 11.45, #77); no siblings: those CPUs less the spare
        if (!pin_cpus.empty() && lv == nullptr) {
            std::vector<std::pair<int, int>> pc;
            for (int c : pin_cpus) pc.push_back(cpu_core(c));
            std::sort(pc.begin(), pc.end());
            const int n_cores = (int) (std::unique(pc.begin(), pc.end()) - pc.begin());
            threads = n_cores < (int) pin_cpus.size() ? std::max(2, n_cores)
                                                      : std::max(2, (int) pin_cpus.size() - spare);
        }
    }
    // MAYA_GLM_LANE_CPUS<n>=<cpu,...>: CUDA<n>'s own pool (a count of its own, MAYA_GLM_CPU_LANE<n>) on exactly
    // these CPUs - e.g. cores of BOTH sockets, so that with MAYA_GLM_ROW_HALVES each pool's threads read their own
    // node's half of every expert while the split's pools run at once (several conversations: every part busy)
    if (own_count && threads > 0) {
        const std::vector<int> mine = cpu_list_env("MAYA_GLM_LANE_CPUS" + std::to_string(dev_));
        if (!mine.empty()) {
            pin_cpus = mine;
            pin_node = -1;
        }
    }
    if (threads <= 0 || g.n_embd > (g.arch == GlmArch::GlmDsa ? gf::kMaxEmbd : 4096) || g.n_exp_used > 8) return true;   // glm-dsa B5.2: the CPU lane at 6144
    namespace kc = maya::kernels::cpu;
    F->cpu_fmt.assign(F->L.size(), kc::NativeFmt{});
    int il_cal = -1;
    for (int il = l0_; il < lt_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (!Ly.moe || Ly.mtp) continue;
        if (Ly.exl3) {
            // EXL3: the CPU kernel takes the mul1 codebook (the others stay on the PCIe lane); n_ff marks the layer
            if (Ly.xl.cb == 2) {
                auto& f = F->cpu_fmt[(size_t) il];
                f.gu_type = f.d_type = maya::kernels::exl3::kTypeEXL3;
                f.n_embd = g.n_embd;
                f.n_ff = g.n_ff_exp;
                if (il_cal < 0) il_cal = il;
            }
            continue;
        }
        std::string e2;
        kc::NativeFmt f;
        if (kc::native_fmt(Ly.gu_type, Ly.d_type, g.n_embd, g.n_ff_exp, f, e2) && f.h_bytes <= kc::kNativeHBytes)
            F->cpu_fmt[(size_t) il] = f;
        if (il_cal < 0 && F->cpu_fmt[(size_t) il].n_ff > 0) il_cal = il;
    }
    if (il_cal < 0) return true;
    if (const char* ck = getenv("MAYA_GLM_CPU_LANE_CHECK"))   // the check's layer (below)
        if (std::atoi(ck) > 0 && std::atoi(ck) < (int) F->cpu_fmt.size() && F->cpu_fmt[(size_t) std::atoi(ck)].n_ff > 0)
            il_cal = std::atoi(ck);
    // a calibration blob: a RAM-tier expert of that layer (the warm-up filled the tier; a class holds every layer of
    // its blob size) - or of the first later one whose experts the tier holds: the part's first layer can be whole in
    // VRAM (the slots go to the flattest routes first), and the lane then stayed off for every layer - its RAM-tier
    // experts crossed PCIe at ~1.8 ms each instead of ~0.2 on the CPU (EXL3-4.05bpw over 9 GPUs: a 4-layer part)
    const auto held_of = [&](int il) {
        if (il < 0 || il >= (int) F->layer_rc.size() || F->layer_rc[(size_t) il] < 0) return false;
        const auto& Rl = F->rc[(size_t) F->layer_rc[(size_t) il]];
#pragma unroll
        for (int s = 0; s < Rl.n; ++s)
            if (Rl.st[(size_t) s] == FastState::kRHold && Rl.key[(size_t) s] / g.n_expert == il) return true;
        return false;
    };
    if (getenv("MAYA_GLM_CPU_LANE_CHECK") == nullptr && !held_of(il_cal))
        for (int il = il_cal + 1; il < lt_; ++il)
            if (F->cpu_fmt[(size_t) il].n_ff > 0 && held_of(il)) {
                il_cal = il;
                break;
            }
    const auto& R = F->rc[(size_t) F->layer_rc[(size_t) il_cal]];
    // (up to 4 of them: a route's RAM-tier experts come several to a call, and one alone leaves most of the pool idle -
    // timed alone, a 40-thread pool's expert took 0.26 ms where a decode's calls ran them at 0.16, and the split
    // sent the 8th of 8 over PCIe, 2.1 ms on the critical path)
    // Each call takes the next 4 of up to 64 (~480 MB of Maya-S24's 7.5 MB experts): a decode reads its RAM-tier
    // experts from DRAM, and 4 timed again and again stay in the CPU's L3 - a 7950X (64 MB L3) timed 0.097 ms an
    // expert where decode ran them at ~0.16 (DRAM-bound, 47 of its 57 GB/s), and the split kept 4 and 5 of a layer's
    // RAM-tier experts on the CPU: 25.1 / 25.3 tok/s against 26.9 / 27.5 with one of them over PCIe
    constexpr int kCalSets = 16;
    std::vector<const uint8_t*> cal_all;
    for (int s = 0; s < R.n && (int) cal_all.size() < 4 * kCalSets; ++s)
        if (R.st[(size_t) s] == FastState::kRHold && R.key[(size_t) s] / g.n_expert == il_cal)
            cal_all.push_back(R.slot((size_t) s));
    const size_t cal_primary = cal_all.size();
    if (cal_primary > 0 && (int) cal_all.size() < 4 * kCalSets &&
        getenv("MAYA_GLM_CPU_LANE_CHECK") == nullptr && !F->L[(size_t) il_cal].exl3) {
        const auto& L0 = F->L[(size_t) il_cal];
        const auto& F0 = F->cpu_fmt[(size_t) il_cal];
        for (int s = 0; s < R.n && (int) cal_all.size() < 4 * kCalSets; ++s) {
            if (R.st[(size_t) s] != FastState::kRHold || R.key[(size_t) s] < 0) continue;
            const int il2 = R.key[(size_t) s] / g.n_expert;
            if (il2 == il_cal || il2 < l0_ || il2 >= lt_ || il2 >= (int) F->cpu_fmt.size()) continue;
            const auto& L2 = F->L[(size_t) il2];
            const auto& F2 = F->cpu_fmt[(size_t) il2];
            if (L2.exl3 || L2.blob != L0.blob || L2.gu_bytes != L0.gu_bytes || L2.down_off != L0.down_off ||
                F2.gu_type != F0.gu_type || F2.u_type != F0.u_type || F2.d_type != F0.d_type ||
                F2.n_embd != F0.n_embd || F2.n_ff != F0.n_ff)
                continue;
            cal_all.push_back(R.slot((size_t) s));
        }
        if (cal_all.size() > cal_primary)
            std::fprintf(stderr, "glm fast: CUDA%d CPU lane calibration sample expanded across compatible layers: "
                                 "%zu -> %zu experts (%.1f MiB)\n",
                         dev_, cal_primary, cal_all.size(), (double) (cal_all.size() * L0.blob) / 1048576.0);
    }
    if (cal_all.empty()) {   // nothing in RAM: the lane would never run (a complete pool: every expert in VRAM)
        std::fprintf(stderr, "glm fast: CUDA%d CPU lane off: the RAM tier holds no expert\n", dev_);
        return true;
    }
    const uint8_t* cal = cal_all[0];
    const int n_cal = (int) std::min<size_t>(4, cal_all.size());
    const int n_sets = (int) cal_all.size() / n_cal;   // (fewer than 64 held: the sets repeat sooner)
    auto cal_set = [&](int i) { return cal_all.data() + (size_t) (i % n_sets) * n_cal; };
    void* hp = nullptr;
    /* DPCT1048: The original value cudaHostAllocMapped is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
    if (DPCT_CHECK_ERROR(
            hp = (void *)sycl::malloc_host(sizeof(gf::CpuAnswer),
                                           dpct::get_in_order_queue())) != 0 ||
        DPCT_CHECK_ERROR(F->cpu_seq_d = (unsigned int *)sycl::malloc_device(
                             64, dpct::get_in_order_queue())) != 0) {
        err = "glm fast: the CPU lane's buffers did not allocate";
        return false;
    }
    std::memset(hp, 0, sizeof(gf::CpuAnswer));
    dpct::get_in_order_queue().memset(F->cpu_seq_d, 0, 64).wait();
    F->cpu_ans_h = (gf::CpuAnswer*) hp;
    void* dp = nullptr;
    dp = (void *)hp;
    F->cpu_act.assign(kc::kNativeActBytes, 0);
    F->cpu_hq.assign((size_t) 8 * kc::kNativeHBytes, 0);
    F->cpu_ff.assign((size_t) 8 * g.n_ff_exp, 0.0f);
    F->cpu_dn.assign((size_t) 8 * g.n_embd, 0.0f);
    if (exl3_)   // (fast_cpu_experts' EXL3 rows, per expert)
        F->cpu_x3.assign(8 * X3Rows::floats(g.n_embd, g.n_ff_exp), 0.0f);
    // the service thread is the pool's last worker; idle workers spin 20 ms (a decode's routes come ~1 ms apart)
    LanePin lpin;
    if (glmtier::lane_pools(*F, g, n_parts_, part_, own_count, lv != nullptr, threads, gpu_numa_node(dev_), dev_)) {
        // glm-dsa B8.3 / B8.4: a pinned pool per socket (MAYA_GLM_CPU_SHARED=socket) or the node-split pools
    } else if (shared) {
        F->cpu_pool = shared_cpu_pool(threads);
        if (getenv("MAYA_GLM_POOL_CPUS") == nullptr) lpin = lane_pin_cpus(threads, gpu_numa_node(dev_));
    } else {
        // MAYA_GLM_CPU_LANE_MAX=N, more than the lane's count: the pool holds N threads and starts with the lane's
        // count active (the rest sleep), so a request's cpu_threads can try up to N without a restart - the setup's
        // calibration (tools/calibrate_glm.py) measures counts above the engine's own with it.  A KVM guest's 16
        // vCPUs, no SMT siblings: two thirds of them (10) 14.9 tok/s, 14 18.4 (Maya-L, one 3090 Ti, #177)
        const char* mx = getenv("MAYA_GLM_CPU_LANE_MAX");
        const int pool_n = mx != nullptr ? std::max(threads, std::min(64, std::atoi(mx))) : threads;
        F->cpu_pool.reset(new glmfast::Workers(pool_n - 1, 20000, pin_cpus));
        if (pool_n > threads) {
            F->cpu_pool->set_active(threads);
            F->cpu_threads0 = threads;
        }
        F->cpu_node = pin_node;
        F->cpu_pin = pin_cpus;
        // one GPU's pool: only on request (MAYA_GLM_CPU_PIN=1) and without a drafter's two verify lanes (below) - its
        // unpinned pool is the same lottery on paper, but the pin was measured on a split's shared pool only
        if (n_parts_ == 1 && pin_cpus.empty() && pool_n == threads && !dflash_on_ && pin_env != nullptr &&
            pin_env[0] != '\0' && std::atoi(pin_env) != 0)
            lpin = lane_pin_cpus(threads, gpu_numa_node(dev_));
#ifdef __linux__
        static const bool pin_1s_env = [] {
            const char* v = getenv("MAYA_GLM_CPU_PIN_1S");
            return v != nullptr && std::atoi(v) != 0;
        }();
        if (pin_1s_env && n_parts_ == 1 && pin_cpus.empty() && pool_n == threads && lpin.spread.empty()) {
            const auto groups = cpu_groups();
            if (groups.size() == 1 && (int) groups[0].second.size() >= threads) {
                std::vector<int> first, rest;
                std::vector<std::pair<int, int>> seen;
                for (int c : groups[0].second) {
                    const auto k = cpu_core(c);
                    if (std::find(seen.begin(), seen.end(), k) == seen.end()) {
                        seen.push_back(k);
                        first.push_back(c);
                    } else {
                        rest.push_back(c);
                    }
                }
                std::vector<int> ordered = first;
                ordered.insert(ordered.end(), rest.begin(), rest.end());
                if ((int) ordered.size() >= threads) {
                    F->cpu_pool->pin(ordered, true);
                    F->cpu_pin = {ordered[(size_t) (threads - 1)]};
                    std::fprintf(stderr, "glm fast: CUDA%d CPU lane 1-socket 1-to-1 pinned (%d threads: %zu physical + %d SMT)\n",
                                 dev_, threads, std::min<size_t>((size_t) threads, first.size()),
                                 std::max(0, threads - (int) first.size()));
                }
            }
        }
#endif
    }
    // the one-pool lane's fixed placement (lane_pin_cpus): spread, or what the shared pool already took
    // (decided: by this PC's saved line or its timing - the shared pool's other parts follow)
    if (lpin.packed.empty() && shared && g_shared_lane_pin.load() == 2) lpin = LanePin{};   // (cannot follow: as it is)
    bool lane_decided = lpin.spread.empty() || (shared && g_shared_lane_pin.load() != 0);
    const auto lane_place = [&](bool packed, bool decided) {
        F->cpu_pool->pin(packed ? lpin.packed : lpin.spread, !packed);
        F->cpu_pin = packed ? lpin.packed : lpin.rest;
        F->lane_packed = packed;
        if (shared && decided) g_shared_lane_pin.store(packed ? 2 : 1);
        lane_decided = lane_decided || decided;
    };
    if (!lpin.spread.empty()) lane_place(shared && g_shared_lane_pin.load() == 2, false);
    // one GPU with a DFlash drafter on two NUMA nodes or more: a verify window's tokens on both sockets (win_lane) - the
    // pool then pinned to the GPU's node, a second one on another node.  A decode's one token keeps its node's pool
    // (one token's experts across both sockets measured no faster); a window's tokens are separate answers, so the
    // second socket is free work for them: 2-socket Xeon 6152, Maya-L's IQ3_S/IQ4_XS experts, 40 threads a socket -
    // each socket's expert 0.26 ms alone and with the other busy, two activations a row 1.8x one (the dots, not DRAM,
    // set the pace).  MAYA_GLM_WIN_LANES=0: one lane (A/B)
    // (by default both pools unpinned, the one GPU's pool as without the lanes - a decode's lone token ran ~7% slower
    // on the pool pinned to one node: 14.7 against 15.8 tok/s; MAYA_GLM_WIN_LANES=1: pinned)
    static const int win_lanes = [] {
        const char* v = getenv("MAYA_GLM_WIN_LANES");
        return v == nullptr ? 2 : std::atoi(v);
    }();
    // one NUMA node of several L3 domains (a Ryzen's two CCDs): the lanes a domain each (MAYA_GLM_WIN_L3=0: one lane,
    // the calibrated plan).  V100 + 7950X, Maya-S24, --spec 3: one lane 21.5 / 20.1 / 25.0 tok/s, two 24.4 / 23.9 / 28.0
    // (plain 24.5 / 27.7 / 26.3) - the window's RAM-tier experts on the CPU instead of over PCIe
    static const bool win_l3 = [] {
        const char* v = getenv("MAYA_GLM_WIN_L3");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (!shared && n_parts_ == 1 && dflash_on_ && win_lanes != 0) {
        auto groups = cpu_groups();
        if (win_l3 && groups.size() < 2) groups = cpu_l3_groups();   // (the GPU's lane: the first domain)
        if (groups.size() >= 2 && groups[0].first >= 0) {
            const int gn = gpu_numa_node(dev_);
            size_t a = 0;
            for (size_t i = 0; i < groups.size(); ++i)
                if (groups[i].first == gn) a = i;
            const size_t b = a == 0 ? 1 : 0;
            const std::vector<int>& ca = groups[a].second;
            const std::vector<int>& cb = groups[b].second;
            const int ta = std::max(2, std::min(threads, (int) ca.size() - 4));
            const int tb = std::max(2, std::min(threads, (int) cb.size() - 4));
            const bool lane_pin = win_lanes != 2;
            if (lane_pin) {
                F->cpu_pool.reset(new glmfast::Workers(ta - 1, 20000, ca));
                F->cpu_threads0 = 0;
                F->cpu_node = groups[a].first;
                F->cpu_pin = ca;
            }
            win_lanes_make(F->cpu_pool,
                           std::make_shared<glmfast::Workers>(tb - 1, 20000, lane_pin ? cb : std::vector<int>{}),
                           lane_pin ? ca : std::vector<int>{}, lane_pin ? cb : std::vector<int>{});
            if (lane_pin)
                std::fprintf(stderr, "glm fast: CUDA%d a verify window's tokens on two CPU lanes: %d threads on NUMA node "
                                     "%d, %d on node %d\n", dev_, ta, groups[a].first, tb, groups[b].first);
            else
                std::fprintf(stderr, "glm fast: CUDA%d a verify window's tokens on two CPU lanes of %d and %d threads, "
                                     "unpinned\n", dev_, F->cpu_pool->active(), tb);
        }
    }
    // H18: on 1-socket hosts with DFlash, allocate cpu_win so win_cpu_merged deduplicates verify-window CPU experts
    // on F->cpu_pool (MAYA_GLM_WIN_CPU_MERGE=1).
    static const bool win_cpu_merge_1s_setup = [] {
        const char* v = getenv("MAYA_GLM_WIN_CPU_MERGE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (win_cpu_merge_1s_setup && dflash_on_ && F->cpu_pool != nullptr && F->helper.device() < 0 &&
        F->cpu_win.dn.empty()) {
        cpu_win_alloc(F, g, exl3_);
        std::fprintf(stderr, "glm fast: CUDA%d verify-window CPU merge enabled on 1-socket pool "
                             "(MAYA_GLM_WIN_CPU_MERGE=1)\n", dev_);
    }
    // MAYA_GLM_CPU_CAL=<file>: reuse the timed values across starts and builds, keyed by the PC's CPU, model, layer,
    // card and pool (cal_pc)
    const char* calf = getenv("MAYA_GLM_CPU_CAL");
    std::string cal_key;
    double c_ms = 0.0, p_ms = 0.0, ps_ms = 0.0, r_ms = 0.0;
    bool cached = false, redo = false, taken_over = false, redo_as_it_is = false, saved_packed = false;
    if (calf != nullptr && *calf != '\0') {
        char bus[32] = "?";
        /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
        /* DPCT1007: Migration of cudaDeviceGetPCIBusId is not supported. */
        if (maya::gpuport::pci_bus_id(bus, (int)sizeof bus, dev_) != 0) 0;
        dpct::device_info prop{};
        if (DPCT_CHECK_ERROR(dpct::get_device(dev_).get_device_info(prop)) !=
            0) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            prop.get_name()[0] = 0;
        }
        std::error_code ec;
        const std::filesystem::path pd = std::filesystem::weakly_canonical(pack_dir_, ec);
        cal_key = cal_pc() + " | " + (ec ? pack_dir_ : pd.string()) +
                  " | layer " + std::to_string(il_cal) + " | " +
                  std::to_string(F->L[(size_t)il_cal].blob) + " B | " + bus +
                  " " + prop.get_name() + " | " + std::to_string(threads) +
                  (shared ? " threads shared" : " threads") + " | " +
                  std::to_string(n_cal);
        if (FILE* cf = std::fopen(calf, "r")) {
            // this PC's own line wins; else the newest line an older build saved for the same model, card and pool
            const std::string rest = cal_rest(cal_key);
            char line[2048];
            bool own = false;
            while (!own && std::fgets(line, sizeof line, cf)) {
                char* tab = std::strrchr(line, '\t');
                if (tab == nullptr) continue;
                *tab = 0;
                const bool mine = cal_key == line;
                if (!mine && (std::strncmp(line, "cal", 3) == 0 || cal_rest(line) != rest)) continue;
                double c = 0.0, p = 0.0, ps = 0.0, ref = 0.0;
                const int n = std::sscanf(tab + 1, "%lf %lf %lf %lf", &c, &p, &ps, &ref);
                if (n < 3 || !(c > 0.0) || !(p > 0.0) || !(ps > 0.0)) continue;
                c_ms = c, p_ms = p, ps_ms = ps;
                const char* rw = std::strstr(tab + 1, " row ");
                r_ms = rw != nullptr ? std::max(0.0, std::atof(rw + 5)) : 0.0;
                F->cal_ref = n >= 4 ? ref : 0.0;
                cached = true;
                own = mine;
                taken_over = !mine;
                redo = mine && std::strstr(tab + 1, "redo") != nullptr;
                saved_packed = std::strstr(tab + 1, " node") != nullptr;
            }
            std::fclose(cf);
        }
        if (const char* rv = getenv("MAYA_GLM_CPU_CAL_REDO")) {
            redo = redo || (cached && std::atoi(rv) != 0);
            redo_as_it_is = std::atoi(rv) == 2;
        }
        // a saved line is this PC's choice of placement too (" node": packed, measured faster here)
        if (cached && !lane_decided) lane_place(saved_packed && !lpin.packed.empty(), true);
        if (cached && taken_over) {
            cal_put(calf, cal_key, cal_vals(c_ms, p_ms, ps_ms, F->cal_ref, r_ms) + (F->lane_packed ? " node" : ""));
            std::fprintf(stderr, "glm fast: CUDA%d CPU lane: the timing an earlier version saved on this PC is kept "
                                 "(%.4f / %.4f / %.4f ms)\n", dev_, c_ms, p_ms, ps_ms);
        }
    }
    const size_t blob = F->L[(size_t) il_cal].blob;
    const double was[3] = {c_ms, p_ms, ps_ms};
    // A prompt row's cost on this lane (glm_prefill.cu's CPU share plans an expert at 2 x c_ms + row_ms a row).  With
    // repeatable answers - and by default (same_answers) - the plan never learned it and took kRowMs0, 0.05 ms - one
    // 3090 beside 2x Xeon 6152's - for every prompt: on 2x E5-2697 v2 (AVX, 128-bit rows: ~0.25 ms a row) the share
    // took about 5x the rows the CPU could finish before PCIe's copies, and an 8K prompt's start took 26.5 s against
    // 14.3 without the share.  Timed once here with the prompt path's own kernels on this pool, one RAM-tier expert's
    // gate/up and down rows for kRowCal tokens: (the fastest of 8 calls - 2 c_ms) / kRowCal, kept in the cal line
    // (" row") like the other timings.  Not where AVX-512's packed rows take a prompt's experts (kq_avx512: their own
    // cost - kRowMs0 is theirs) nor on EXL3 (0: the plan keeps kRowMs0).  MAYA_GLM_PREFILL_CPU_ROW_MS overrides it.
    // Opt-in (MAYA_GLM_PREFILL_CPU_ROW_TIMED=1): a timed row moves the CPU share and with it the greedy answers on
    // machines whose kRowMs0 plan was right; off, the plan takes kRowMs0 as before (a kept " row" stays in the line).
    const bool row_timed = maya::platform::env_switch("MAYA_GLM_PREFILL_CPU_ROW_TIMED");
    /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
    const auto time_rows = [&]() -> double {
        if (!row_timed) return 0.0;
        namespace kc = maya::kernels::cpu;
        const auto& Ly = F->L[(size_t) il_cal];
        const auto& nf = F->cpu_fmt[(size_t) il_cal];
        constexpr int kRowCal = 32, kGu = 32, kDn = 64;   // (kGu / kDn: the prompt path's row jobs)
        const int E = g.n_embd, nff = (int) nf.n_ff;
        if (Ly.exl3 || nff <= 0 || nff % kGu != 0 || E % kDn != 0 || cal_all.empty()) return 0.0;
        if (kc::kq_avx512_ok() && (kc::kq_type_ok(nf.gu_type) || kc::kq_type_ok(nf.d_type))) return 0.0;
#ifdef __linux__
        cpu_set_t self;   // (as time_c: this thread is the pool's last one)
        const bool held = !lpin.spread.empty() && !F->cpu_pin.empty() &&
                          pthread_getaffinity_np(pthread_self(), sizeof self, &self) == 0;
        if (held) glmfast::pin_thread(pthread_self(), F->cpu_pin);
        struct Back {
            bool on;
            cpu_set_t* set;
            ~Back() {
                if (on) pthread_setaffinity_np(pthread_self(), sizeof *set, set);
            }
        } back{held, &self};
#endif
        constexpr size_t kA = kc::kNativeActBytes, kH = kc::kNativeHBytes;
        std::vector<float> xs((size_t) kRowCal * E), ff((size_t) kRowCal * nff), outr((size_t) kRowCal * E);
        std::vector<uint8_t> act((size_t) kRowCal * kA), hq((size_t) kRowCal * kH);
        std::vector<const void*> a((size_t) kRowCal), h((size_t) kRowCal);
        std::vector<float*> fo((size_t) kRowCal), oo((size_t) kRowCal);
#pragma unroll
        for (int t = 0; t < kRowCal; ++t) {
#pragma unroll
            for (int i = 0; i < E; ++i) xs[(size_t)t * E + i] =
                0.01f * (float)(((i + 13 * t) * 37) % 101 - 50);
            a[(size_t) t] = act.data() + (size_t) t * kA;
            h[(size_t) t] = hq.data() + (size_t) t * kH;
            fo[(size_t) t] = ff.data() + (size_t) t * nff;
            oo[(size_t) t] = outr.data() + (size_t) t * E;
        }
        const auto one = [&](const uint8_t* ex) {   // (glm_prefill.cu's CPU rows for one expert, its native path)
            F->cpu_pool->run(kRowCal, [&](int t) { kc::native_quant_act(nf, xs.data() + (size_t) t * E, act.data() + (size_t) t * kA); });
            F->cpu_pool->run(nff / kGu, [&](int j) {
                kc::native_gu_rows_split(nf, ex, ex + Ly.gu_bytes, a.data(), kRowCal, fo.data(), j * kGu, (j + 1) * kGu,
                                         g.swiglu_exp);
            });
            F->cpu_pool->run(kRowCal, [&](int t) { kc::native_quant_h(nf, fo[(size_t) t], hq.data() + (size_t) t * kH); });
            F->cpu_pool->run(E / kDn, [&](int j) {
                kc::native_down_rows_split(nf, ex + Ly.down_off, h.data(), kRowCal, oo.data(), j * kDn, (j + 1) * kDn);
            });
        };
        size_t k = 0;
#pragma unroll
        for (const auto tw =
                 std::chrono::steady_clock::now(); // (100 ms of the same work
                                                   // for the clocks)
             std::chrono::steady_clock::now() - tw <
             std::chrono::milliseconds(100);)
            one(cal_all[k++ % cal_all.size()]);
        double best = 0.0;
        for (int i = 0; i < 8; ++i) {
            const uint8_t* ex = cal_all[k++ % cal_all.size()];
            const auto t0 = std::chrono::steady_clock::now();
            one(ex);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            best = i == 0 ? ms : std::min(best, ms);
        }
        return std::max(0.005, (best - 2.0 * c_ms) / kRowCal);
    };
    if (!cached || redo) {
    // ---- calibration, each lane alone: the CPU after 100 ms of the same work (an idle CPU's clocks take tens of ms to
    //      ramp up - a decode keeps them up), then five rounds of 16 runs ~100 ms apart (the same work between them
    //      keeps the clocks up), and an expert's time is the fastest round's median.  One round takes ~40 ms, so a
    //      burst of other work on the CPU (the OS reclaiming memory after the RAM tier was pinned, a desktop's
    //      background jobs) covered all of its runs at once: one start timed 0.63 ms an expert against the usual 0.32,
    //      its CPU lane took half its share and decode lost 16% for the engine's life (#56).  Interference only adds
    //      time, so the fastest round is the CPU's own speed.  (The middle round instead gave a 2x V100 split's first
    //      lane 0.85 ms an expert against the fastest round's 0.74, a plan with one RAM-tier expert less on the CPU,
    //      twice the PCIe fetches and decode 5-10% slower)
    const auto median16 = [](std::array<double, 16>& v) {
        std::sort(v.begin(), v.end());
        return 0.5 * (v[7] + v[8]);
    };
    std::vector<float> x((size_t) g.n_embd), out((size_t) g.n_embd);
    for (int i = 0; i < g.n_embd; ++i) x[(size_t) i] = 0.01f * (float) ((i * 37) % 101 - 50);
    const float w4[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    int set = 0;
    const auto busy = [&](int ms) {
#pragma unroll
        for (const auto tw = std::chrono::steady_clock::now();
             std::chrono::steady_clock::now() - tw <
             std::chrono::milliseconds(ms);)
            fast_cpu_experts(il_cal, n_cal, cal_set(set++), w4, x.data(), out.data());
    };
    std::array<double, 16> runs{};
    /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
    const auto time_c = [&] {
#ifdef __linux__
        // a pinned one-pool lane: this thread is the pool's last one while it times, so it sits where the service
        // threads will (left free, it shared a core with a pinned worker on some starts)
        cpu_set_t self;
        const bool held = !lpin.spread.empty() && !F->cpu_pin.empty() &&
                          pthread_getaffinity_np(pthread_self(), sizeof self, &self) == 0;
        if (held) glmfast::pin_thread(pthread_self(), F->cpu_pin);
        struct Back {
            bool on;
            cpu_set_t* set;
            ~Back() {
                if (on) pthread_setaffinity_np(pthread_self(), sizeof *set, set);
            }
        } back{held, &self};
#endif
        busy(100);
        double best = 0.0;
        for (int round = 0; round < 5; ++round) {
            if (round > 0) busy(100);
            for (int rep = 0; rep < 16; ++rep) {
                const uint8_t* const* cals = cal_set(set++);
                const auto t0 = std::chrono::steady_clock::now();
                fast_cpu_experts(il_cal, n_cal, cals, w4, x.data(), out.data());
                runs[(size_t) rep] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            const double med = median16(runs);
            best = round == 0 ? med : std::min(best, med);
        }
        return best / n_cal;   // an expert's share of a call
    };
    c_ms = time_c();
    // the one-pool lane on two NUMA nodes or more, once a PC (the saved line keeps the choice): timed spread (the rule)
    // and packed on the GPU's node; packed stays only where it is clearly faster (10%)
    if (!lane_decided) {
        double c_packed = 0.0;
        if (!lpin.packed.empty()) {
            lane_place(true, false);
            c_packed = time_c();
        }
        const bool packed = c_packed > 0.0 && c_packed < c_ms / 1.10;
        lane_place(packed, true);
        std::fprintf(stderr, "glm fast: CUDA%d CPU lane pinned: a thread a core over %zu NUMA nodes %.4f ms an expert, on "
                             "one node %.4f - %s (MAYA_GLM_CPU_PIN=0: left to the OS)\n",
                     dev_, cpu_groups().size(), c_ms, c_packed,packed ? "one node" : "over the nodes");
        if (packed) c_ms = c_packed;
    }
    const double r_was = r_ms;
    r_ms = time_rows();
    dpct::event_ptr e0 = nullptr, e1 = nullptr;
    e0 = new sycl::event();
    e1 = new sycl::event();
    // the link is timed with the GPU awake (maya::gpuport::busy_for, on a thread: compute kernels for the 1.5 s
    // its kernel spun): 400 ms for the clocks and the link to ramp up, then 1.1 s of it left for both measurements
    // below
    dpct::queue_ptr wake = &dpct::get_in_order_queue();
    std::jthread wake_thread;
    /* DPCT1025: The SYCL queue is created ignoring the flag and priority options. */
    if (DPCT_CHECK_ERROR(wake = dpct::get_current_device().create_queue(true)) == 0) {
        wake_thread = std::jthread([wake] {
            maya::gpuport::busy_for(*wake, std::chrono::nanoseconds(1500ull * 1000000ull));
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
    }
    for (int rep = 0; rep < 24; ++rep) {   // (8 to warm up, then 16 timed: their median, as the CPU's)
        dpct::sync_barrier(e0, F->cs);
        glmtier::h2d(F->tier.get(), il_cal, F->scratch, cal, blob, F->cs);   // glm-dsa B8.4
        dpct::sync_barrier(e1, F->cs);
        e1->wait_and_throw();
        float ms = 0.0f;
        ms = (e1->get_profiling_info<
                  sycl::info::event_profiling::command_end>() -
              e0->get_profiling_info<
                  sycl::info::event_profiling::command_start>()) /
             1000000.0f;
        if (rep >= 8) runs[(size_t) (rep - 8)] = ms;
    }
    p_ms = median16(runs);
    // ... and its streaming rate - copies back to back, the way the prompt path stages experts (a 3090 on PCIe 3.0 x8:
    // 2.09 ms for one copy, 1.57 a copy in a stream): the prompt's CPU / PCIe split plans with this one
    ps_ms = p_ms;
    {
        dpct::sync_barrier(e0, F->cs);
        for (int rep = 0; rep < 8; ++rep) glmtier::h2d(F->tier.get(), il_cal, F->scratch, cal, blob, F->cs);   // glm-dsa B8.4
        dpct::sync_barrier(e1, F->cs);
        e1->wait_and_throw();
        float ms = 0.0f;
        if (DPCT_CHECK_ERROR(
                ms = (e1->get_profiling_info<
                          sycl::info::event_profiling::command_end>() -
                      e0->get_profiling_info<
                          sycl::info::event_profiling::command_start>()) /
                     1000000.0f) == 0 &&
            ms > 0.0f) ps_ms = std::min(p_ms, (double)ms / 8.0);
    }
    if (wake_thread.joinable()) wake_thread.join();
    if (wake != &dpct::get_in_order_queue()) {
        wake->wait();
        dpct::get_current_device().destroy_queue(wake);
    }
    dpct::destroy_event(e0);
    dpct::destroy_event(e1);
    // repeatable answers: the timing as the cache keeps it (4 decimals), so the start that measured it plans the
    // prompts' CPU share exactly as every later start reading MAYA_GLM_CPU_CAL does
    // (and by default - glmfast::same_answers: the first start plans with the values every later start reads back)
    if (glmfast::repeatable(F->helper.linked()) || glmfast::same_answers())
        for (double* v : {&c_ms, &p_ms, &ps_ms, &r_ms}) *v = std::round(*v * 1e4) / 1e4;
    if (cached) {   // timed again on request: only a clearly faster value replaces what the PC plans with (cal_keep)
        double now[3] = {c_ms, p_ms, ps_ms};
        const bool same = cal_keep(was, now, redo_as_it_is);
        std::fprintf(stderr, "glm fast: CUDA%d CPU lane timed again: %.4f / %.4f / %.4f ms, saved %.4f / %.4f / %.4f - "
                             "%s", dev_, c_ms, p_ms, ps_ms, was[0], was[1], was[2],
                     same ? "none clearly faster (25%), the saved timing stays\n" : "now ");
        if (!same) std::fprintf(stderr, "%.4f / %.4f / %.4f\n", now[0], now[1], now[2]);
        c_ms = now[0], p_ms = now[1], ps_ms = now[2];
        if (!same) F->cal_ref = 0.0;
        if (same && r_was > 0.0) r_ms = r_was;   // (the row's cost goes with the timing the PC keeps)
    }
    if (!cal_key.empty()) cal_put(calf, cal_key, cal_vals(c_ms, p_ms, ps_ms, cached ? F->cal_ref : 0.0, r_ms) + (F->lane_packed ? " node" : ""));
    } else if (!(r_ms > 0.0)) {   // a kept line from before the row's cost: timed now, added to it
        r_ms = time_rows();
        if (glmfast::repeatable(F->helper.linked()) || glmfast::same_answers()) r_ms = std::round(r_ms * 1e4) / 1e4;
        if (r_ms > 0.0 && !cal_key.empty())
            cal_put(calf, cal_key, cal_vals(c_ms, p_ms, ps_ms, F->cal_ref, r_ms) + (F->lane_packed ? " node" : ""));
    }
    if (const char* wv = getenv("MAYA_GLM_LANE_WHERE"); wv != nullptr && std::atoi(wv) != 0)
        lane_where(dev_, *F->cpu_pool, F->cpu_pool->size(), cal_all, blob, !cached || redo ? "timed" : "not timed");
    // repeatable answers: every plan that splits experts between the CPU lane and PCIe (the decode's lane plan, the
    // prompts' staged split and prestage) sees the timing in coarse steps - powers of two - so two builds or installs
    // whose timing of the same CPU and link differs by a few percent (0.1072 vs 0.1112 ms an expert, one build to the
    // next) plan the same split and give the same answers.  A step's edges lie a factor 1.41 apart from its value; only
    // a timing within a few percent of an edge can still land either side.  The cache keeps the measured values
    // (MAYA_GLM_LANE_STEPS=0: the measured values, as before)
    if (glmfast::repeatable(F->helper.linked()) && glmfast::lane_steps()) {
        const double c0 = c_ms, p0 = p_ms, s0 = ps_ms;
        for (double* v : {&c_ms, &p_ms, &ps_ms, &r_ms})
            if (*v > 0.0) *v = std::exp2(std::round(std::log2(*v)));
        std::fprintf(stderr, "glm fast: CUDA%d repeatable answers: lane timing in steps %.4f/%.4f/%.4f -> %.4f/%.4f/%.4f "
                             "ms (MAYA_GLM_LANE_STEPS)\n", dev_, c0, p0, s0, c_ms, p_ms, ps_ms);
    }
    F->cpu_c_ms = c_ms;   // (the prompt path splits its staged experts by them too)
    F->cpu_p_ms = p_ms;
    F->cpu_ps_ms = ps_ms;
    F->cpu_row_ms = row_timed ? r_ms : 0.0;
    if (F->cpu_row_ms > 0.0)
        std::fprintf(stderr, "glm fast: CUDA%d CPU lane: a prompt row %.4f ms beyond an expert's 2 x %.4f (the prompt's "
                             "CPU share plans with it; MAYA_GLM_PREFILL_CPU_ROW_MS overrides)\n", dev_, r_ms, c_ms);
    // the split: k of f to the host minimises max(PCIe (f - k) p, lane overhead + k c) (lane_plan)
    unsigned long long plan = 0;
    std::string tab;
    const char* pv = getenv("MAYA_GLM_CPU_PLAN");
    // MAYA_GLM_PCIE_SHARE=<0..1> (setup's calibration): the share of a route's RAM-tier experts that go over PCIe
    const char* sv = getenv("MAYA_GLM_PCIE_SHARE");
    const double share = sv != nullptr ? std::max(0.0, std::min(1.0, std::atof(sv))) : -1.0;
    if (pv == nullptr && share < 0.0) {
        plan = lane_plan(c_ms, p_ms, &tab);
        F->cpu_retime = true;   // a split the timing chose: decode may time it again (lane_retime)
        F->rt_c_ms = c_ms;
    } else {
        for (int f = 0; f <= 8; ++f) {
            const int k = pv != nullptr ? (f < (int) std::strlen(pv) ? std::max(0, std::min(f, pv[f] - '0')) : 0)
                                        : f - (int) std::lround(share * f);
            plan |= (unsigned long long) k << (4 * f);
            tab += " " + std::to_string(k);
        }
    }
    if (plan == 0ull) {
        std::fprintf(stderr, "glm fast: CUDA%d CPU lane off: an expert %.3f ms on the CPU vs %.3f ms over PCIe\n", dev_,
                     c_ms, p_ms);
        win_lanes_stop();
        F->cpu_pool.reset();
        return true;
    }
    F->cpu_plan = plan;
    F->cpu_plan_start = plan;
    if (!cal_key.empty()) F->cal_file = calf, F->cal_key = cal_key;
    F->md.cpu_seq = F->cpu_seq_d;
    F->md.cpu_ans = dp;
    // the route counts that pick the coldest RAM-tier experts for the host, seeded with the tiers' LFU counts
    // (MAYA_GLM_CPU_COLD=0: the last ones in route order instead)
    const char* cv = getenv("MAYA_GLM_CPU_COLD");
    if ((cv == nullptr || std::atoi(cv) != 0) && F->cnt.size() == (size_t) F->n_keys) {
        if (DPCT_CHECK_ERROR(
                F->dcnt_d = sycl::malloc_device<unsigned int>(
                    (size_t)F->n_keys, dpct::get_in_order_queue())) != 0) {
            err = "glm fast: the CPU lane's route counts did not allocate";
            return false;
        }
        upload_staged(F->stage.empty() ? nullptr : F->stage[0], F->stage_bytes, F->dcnt_d, F->cnt.data(),
                      (size_t) F->n_keys * sizeof(unsigned int));
        F->md.dcnt = F->dcnt_d;
    }
    std::fprintf(stderr, "glm fast: CUDA%d CPU lane: %d threads%s, an expert %.3f ms on the CPU vs %.3f ms over PCIe -> "
                         "of 0..8 RAM-tier experts the CPU takes%s\n", dev_, threads,
                 shared ? " (one pool, shared by the split's GPUs)"
                 : pin_cpus.empty() ? ""
                 : (" on " + std::to_string(pin_cpus.size()) + " CPUs of its own" +
                    (pin_node >= 0 ? " (NUMA node " + std::to_string(pin_node) + ")" : std::string())).c_str(),
                 c_ms, p_ms, tab.c_str());
    if (cached && !redo) std::fprintf(stderr, "glm fast: CUDA%d CPU lane: those times from %s (not timed)\n", dev_, calf);
    // MAYA_GLM_CPU_LANE_CHECK=1: the calibration expert on one normalised input three ways - the device's decode
    // kernels, the CPU lane, and a double-precision reference from ggml's dequantised rows - and their distances
    if (getenv("MAYA_GLM_CPU_LANE_CHECK") != nullptr && F->L[(size_t) il_cal].exl3) {
        // EXL3: the device's kernels, the CPU lane, and the scalar reference (exl3_ref, double sums)
        namespace x3 = maya::kernels::exl3;
        const int E = g.n_embd, FFE = g.n_ff_exp;
        const auto& Ly = F->L[(size_t) il_cal];
        std::vector<float> xc((size_t) E), og((size_t) E), oc((size_t) E);
        double ss = 0;
        for (int i = 0; i < E; ++i) {
            xc[(size_t) i] = std::sin(0.71f * i) + ((i % 97) == 0 ? 6.0f : 0.0f);
            ss += (double) xc[(size_t) i] * xc[(size_t) i];
        }
        for (auto& v : xc) v = (float) (v / std::sqrt(ss / E));
        float *dx = nullptr, *dout = nullptr;
        dx = (float *)sycl::malloc_device((size_t)E * 4,
                                          dpct::get_in_order_queue());
        dout = (float *)sycl::malloc_device((size_t)E * 4,
                                            dpct::get_in_order_queue());
        dpct::get_in_order_queue().memcpy(dx, xc.data(), (size_t)E * 4).wait();
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        F->cs->memcpy(F->scratch, cal, blob);
        const unsigned long long sp = (unsigned long long) F->scratch;
        const float one = 1.0f;
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        F->cs->memcpy(F->md.plan_ptr, &sp, 8);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        F->cs->memcpy(F->md.plan_w, &one, 4);
        F->cs->memset(F->md.cpu_flag, 0, 4);
        x3::MoeArgs xa;
        xa.plan_ptr = F->md.plan_ptr;
        xa.plan_w = F->md.plan_w;
        xa.cpu_part = F->md.cpu_part;
        xa.cpu_flag = F->md.cpu_flag;
        xa.lay = Ly.xl;
        xa.k = 1;
        xa.n_embd = E;
        xa.n_ff = FFE;
        xa.limit = g.swiglu_exp;
        x3::moe_gate_up(xa, dx, nullptr, F->cs);
        x3::moe_down(xa, nullptr, nullptr, dout, F->cs);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        F->cs->memcpy(og.data(), dout, (size_t)E * 4);
        F->cs->wait();
        fast_cpu_experts(il_cal, 1, &cal, &one, xc.data(), oc.data());
        // the reference
        const auto ref_mv = [&](int r, const float* in, float* o) {
            const int k = r < 2 ? E : FFE, n = r < 2 ? FFE : E;
            std::vector<float> wt((size_t) k * n);
            kc::exl3_inner_k2((const uint32_t*) (cal + Ly.xl.trellis[r]), n / 16, k, n, Ly.xl.k2[r], Ly.xl.cb, wt.data());
            kc::exl3_mv(wt.data(), (const uint16_t*) (cal + Ly.xl.suh[r]), (const uint16_t*) (cal + Ly.xl.svh[r]), k, n,
                        in, o);
        };
        std::vector<float> gr((size_t) FFE), ur((size_t) FFE), hr((size_t) FFE), orf((size_t) E);
        ref_mv(0, xc.data(), gr.data());
        ref_mv(1, xc.data(), ur.data());
        const float lim = g.swiglu_exp;
        for (int r = 0; r < FFE; ++r) {
            const float gs = std::min(gr[(size_t) r], lim), us = std::min(std::max(ur[(size_t) r], -lim), lim);
            hr[(size_t) r] = gs / (1.0f + std::exp(-gs)) * us;
        }
        ref_mv(2, hr.data(), orf.data());
        double nr = 0, eg = 0, ec = 0, egc = 0;
        for (int r = 0; r < E; ++r) {
            nr += (double) orf[(size_t) r] * orf[(size_t) r];
            eg += (double) (og[(size_t) r] - orf[(size_t) r]) * (og[(size_t) r] - orf[(size_t) r]);
            ec += (double) (oc[(size_t) r] - orf[(size_t) r]) * (oc[(size_t) r] - orf[(size_t) r]);
            egc += (double) (og[(size_t) r] - oc[(size_t) r]) * (og[(size_t) r] - oc[(size_t) r]);
        }
        std::fprintf(stderr, "glm fast: CPU lane check (layer %d, EXL3 K %g/%g/%g): relative L2 error vs the reference: "
                             "device %.5f, CPU lane %.5f; device vs CPU lane %.5f\n", il_cal, Ly.xl.k2[0] / 2.0,
                     Ly.xl.k2[1] / 2.0, Ly.xl.k2[2] / 2.0, std::sqrt(eg / nr), std::sqrt(ec / nr), std::sqrt(egc / nr));
        sycl::free((void *) dx, dpct::get_in_order_queue());
        sycl::free((void *) dout, dpct::get_in_order_queue());
    } else if (getenv("MAYA_GLM_CPU_LANE_CHECK") != nullptr) {
        const int E = g.n_embd, FFE = g.n_ff_exp;
        const auto& Ly = F->L[(size_t) il_cal];
        const auto& nf = F->cpu_fmt[(size_t) il_cal];
        std::vector<uint8_t> cal_buf; const uint8_t* calu = glmtier::unified(F->tier.get(), il_cal, cal, cal_buf);   // glm-dsa B8.4: a split slot gathered
        float *dh = nullptr, *dw = nullptr, *dx = nullptr, *dout = nullptr;
        void *dxq = nullptr, *dhq = nullptr;
        dh = (float *)sycl::malloc_device((size_t)E * 4,
                                          dpct::get_in_order_queue());
        dw = (float *)sycl::malloc_device((size_t)E * 4,
                                          dpct::get_in_order_queue());
        dx = (float *)sycl::malloc_device((size_t)E * 4,
                                          dpct::get_in_order_queue());
        dout = (float *)sycl::malloc_device((size_t)E * 4,
                                            dpct::get_in_order_queue());
        dxq = (void *)sycl::malloc_device((size_t)E / 32 * 36,
                                          dpct::get_in_order_queue());
        dhq = (void *)sycl::malloc_device((size_t)8 * FFE / 32 * 36,
                                          dpct::get_in_order_queue());
        std::vector<float> h((size_t) E), ones((size_t) E, 1.0f), xc((size_t) E), og((size_t) E), oc((size_t) E);
        for (int i = 0; i < E; ++i) h[(size_t) i] = std::sin(0.71f * i) + ((i % 97) == 0 ? 6.0f : 0.0f);
        dpct::get_in_order_queue().memcpy(dh, h.data(), (size_t)E * 4).wait();
        dpct::get_in_order_queue()
            .memcpy(dw, ones.data(), (size_t)E * 4)
            .wait();
        gf::rms_q8(dh, nullptr, dw, g.norm_eps, E, dx, dxq, F->cs);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        F->cs->memcpy(F->scratch, calu, blob); // glm-dsa B8.4 (Maya: cal)
        const unsigned long long sp = (unsigned long long) F->scratch;
        const float one = 1.0f;
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        F->cs->memcpy(F->md.plan_ptr, &sp, 8);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        F->cs->memcpy(F->md.plan_w, &one, 4);
        F->cs->memset(F->md.cpu_flag, 0, 4);
        gf::moe_gate_up(Ly.gu_type, F->md, 1, E, FFE, g.swiglu_exp, dxq, dhq, nullptr, 0, nullptr, 0, nullptr, F->cs);
        gf::moe_down(Ly.d_type, F->md, 1, E, FFE, Ly.down_off, dhq, nullptr, dout, F->cs);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        F->cs->memcpy(xc.data(), dx, (size_t)E * 4);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        F->cs->memcpy(og.data(), dout, (size_t)E * 4);
        F->cs->wait();
        fast_cpu_experts(il_cal, 1, &cal, &one, xc.data(), oc.data());
        // the reference: rows dequantised by ggml, dots in double
        const ggml_type_traits* tg = ggml_get_type_traits((ggml_type) Ly.gu_type);
        const ggml_type_traits* td = ggml_get_type_traits((ggml_type) Ly.d_type);
        std::vector<float> row((size_t) std::max(E, FFE));
        std::vector<double> hr((size_t) FFE), orf((size_t) E);
        for (int r = 0; r < FFE; ++r) {
            double gs = 0.0, us = 0.0;
            tg->to_float(calu + (size_t) r * nf.gu_row, row.data(), E);   // glm-dsa B8.4 (Maya: cal)
            for (int i = 0; i < E; ++i) gs += (double) row[(size_t) i] * xc[(size_t) i];
            tg->to_float(calu + Ly.gu_bytes + (size_t) r * nf.gu_row, row.data(), E);   // glm-dsa B8.4 (Maya: cal)
            for (int i = 0; i < E; ++i) us += (double) row[(size_t) i] * xc[(size_t) i];
            const double lim = g.swiglu_exp;
            gs = std::min(gs, lim);
            us = std::min(std::max(us, -lim), lim);
            hr[(size_t) r] = gs / (1.0 + std::exp(-gs)) * us;
        }
        for (int r = 0; r < E; ++r) {
            double s = 0.0;
            td->to_float(calu + Ly.down_off + (size_t) r * nf.d_row, row.data(), FFE);   // glm-dsa B8.4 (Maya: cal)
            for (int j = 0; j < FFE; ++j) s += (double) row[(size_t) j] * hr[(size_t) j];
            orf[(size_t) r] = s;
        }
        double nr = 0, eg = 0, ec = 0, egc = 0;
        for (int r = 0; r < E; ++r) {
            nr += orf[(size_t) r] * orf[(size_t) r];
            eg += (og[(size_t) r] - orf[(size_t) r]) * (og[(size_t) r] - orf[(size_t) r]);
            ec += (oc[(size_t) r] - orf[(size_t) r]) * (oc[(size_t) r] - orf[(size_t) r]);
            egc += (double) (og[(size_t) r] - oc[(size_t) r]) * (og[(size_t) r] - oc[(size_t) r]);
        }
        std::fprintf(stderr, "glm fast: CPU lane check (layer %d, types %d/%d): relative L2 error vs the double "
                             "reference: device %.5f, CPU lane %.5f; device vs CPU lane %.5f\n", il_cal, Ly.gu_type,
                     Ly.d_type, std::sqrt(eg / nr), std::sqrt(ec / nr), std::sqrt(egc / nr));
        sycl::free((void *) dh, dpct::get_in_order_queue());
        sycl::free((void *) dw, dpct::get_in_order_queue());
        sycl::free((void *) dx, dpct::get_in_order_queue());
        sycl::free((void *) dout, dpct::get_in_order_queue());
        sycl::free((void *) dxq, dpct::get_in_order_queue());
        sycl::free((void *) dhq, dpct::get_in_order_queue());
    }
    return true;
}

// ---------------------------------------------------------------- the usage profile
// Where this machine's expert usage is kept between sessions: only MAYA_GLM_USAGE=<file> (opt-in; unset or 0: none).
// As in Strata, a start goes by the expert profile and nothing else is learned across starts unless asked for
// (--expert-profile-save).
std::string glmfast::usage_file() {
    const char* u = getenv("MAYA_GLM_USAGE");
    return u == nullptr || std::string(u) == "0" ? std::string() : std::string(u);
}

std::string Glm5Model::usage_path() const { return glmfast::usage_file(); }

// Every half's long-memory routes ("layer e:count ..."), one file, written whole and renamed into place.
bool Glm5Model::save_usage() {
    const std::string up = usage_path();
    if (up.empty() || fast_ == nullptr) return false;
    std::string out = "# strata expert usage: routes per expert across sessions (the warm-up fills the tiers in this "
                      "order)\n";
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        FastState* F = m->fast_;
        if (F == nullptr || F->usage.empty()) continue;
        std::vector<uint32_t> u;
        {
            std::lock_guard<std::mutex> lk(F->mu);
            u = F->usage;
        }
        const int NE = m->g_.n_expert;
        for (int il = m->l0_; il < m->lt_; ++il) {
            std::string line = std::to_string(il);
            bool any = false;
            for (int e = 0; e < NE; ++e) {
                const uint32_t n = u[(size_t) il * NE + e];
                if (n == 0) continue;
                line += " " + std::to_string(e) + ":" + std::to_string(n);
                any = true;
            }
            if (any) out += line + "\n";
        }
    }
    const std::string tmp = up + ".tmp";
    {
        std::ofstream f(tmp, std::ios::trunc);
        if (!f) return false;
        f << out;
        if (!f) return false;
    }
    std::error_code ec;   // replaces an existing file (std::rename fails over one on Windows: the usage never updated)
    std::filesystem::rename(tmp, up, ec);
    if (!ec) return true;
    std::error_code ec2;
    std::filesystem::remove(tmp, ec2);
    return false;
}

// ---------------------------------------------------------------- the expert profile and the routing trace
namespace glmfast {
namespace {
std::mutex g_route_mu;
std::FILE* g_route_file = nullptr;
}  // namespace
bool route_dumping() { return g_route_file != nullptr; }
void route_dump(int layer, int k, const int* ids, const float* w) {
    const int32_t rec[2] = {(int32_t) layer, (int32_t) k};
    std::lock_guard<std::mutex> lk(g_route_mu);
    if (g_route_file == nullptr) return;
    std::fwrite(rec, sizeof rec, 1, g_route_file);
    std::fwrite(ids, sizeof(int32_t), (size_t) k, g_route_file);
    std::fwrite(w, sizeof(float), (size_t) k, g_route_file);
}
}  // namespace glmfast

bool Glm5Model::set_routing_dump(const std::string& path, std::string& err) {
    std::lock_guard<std::mutex> lk(glmfast::g_route_mu);
    if (glmfast::g_route_file != nullptr) std::fclose(glmfast::g_route_file);
    glmfast::g_route_file = path.empty() ? nullptr : std::fopen(path.c_str(), "wb");
    if (!path.empty() && glmfast::g_route_file == nullptr) {
        err = "cannot write the routing trace " + path;
        return false;
    }
    return true;
}

// What the tiers learned, as a profile: every half's experts in VRAM now (a fetch in flight counts: it lands), the
// routes this run counted (and the usage file's, when MAYA_GLM_USAGE keeps one), then the profile this run started
// from.
bool Glm5Model::save_expert_profile(const std::string& path, std::string& err) {
    if (fast_ == nullptr) {
        err = "the expert profile needs the fast path";
        return false;
    }
    const int64_t NL = profile_layers(), NE = g_.n_expert;
    std::vector<uint8_t> resident((size_t) (NL * NE), 0);
    std::vector<double> heat((size_t) (NL * NE), 0.0);
    const std::vector<std::pair<int32_t, int32_t>>* prior = &profile_;   // (a half without MoE layers reads none)
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (prior->empty()) prior = &m->profile_;
        FastState* F = m->fast_;
        if (F == nullptr) continue;
        std::lock_guard<std::mutex> lk(F->mu);
        for (int il = m->l0_; il < m->lt_ && il < NL; ++il)
            for (int64_t e = 0; e < NE; ++e) {
                const size_t key = (size_t) (il * NE + e);
                if (key < F->slot_of.size() && F->slot_of[key] >= 0) resident[key] = 1;
                if (key < F->usage.size()) heat[key] = (double) F->usage[key];
            }
    }
    return write_expert_profile(path, NL, NE, rank_learned_profile(NL, NE, resident, heat, *prior), err);
}

// ---------------------------------------------------------------- load-time warm-up
// Each layer's experts, the most wanted first: the expert profile's order (--expert-profile; without one the pack's
// expert_prior.txt, written by tools/glm_expert_prior.py from routing traces; id order without either) - with a usage
// file (MAYA_GLM_USAGE, opt-in) this user's experts first, blended with the pack's routing profile.  The tiers fill
// by it (fast_warm: the pool, then a planned helper's, then the RAM tier), and a helper is planned by it before the
// tier is sized (fast_helper_plan): built at each ask, the plan's and the warm's.  With `say`, the line that names
// what leads the order - said by the warm alone: nothing else told which experts a start had put in its tiers.
const std::vector<std::vector<int>>& Glm5Model::fast_warm_order(bool say) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const int NL = g.n_layers + 1;
    std::vector<std::vector<int>>& order = F->warm_order;
    order.assign((size_t) NL, {});
    for (const auto& [il, e] : profile_)
        if (il >= 0 && il < NL && e >= 0 && e < g.n_expert) order[(size_t) il].push_back(e);
    if (profile_.empty()) {
        std::ifstream pf(pack_dir_ + "/expert_prior.txt");
        std::string line;
        while (std::getline(pf, line)) {
            std::istringstream ss(line);
            int il = -1, e = 0;
            ss >> il;
            if (il < 0 || il >= NL) continue;
            while (ss >> e)
                if (e >= 0 && e < g.n_expert) order[(size_t) il].push_back(e);
        }
    }
    size_t n_seeded = 0;
    for (const auto& o : order) n_seeded += o.size();
    const char* led = n_seeded == 0 ? "identifier order (no expert profile, and the pack has no expert_prior.txt)"
                         : profile_.empty() ? "the pack's prior order (expert_prior.txt)" : "the expert profile's order";
    // With a usage file (MAYA_GLM_USAGE, opt-in) THIS user's experts first: the usage of earlier sessions
    // (save_usage) leads each layer's order, ahead of the expert profile's, its counts become the long memory
    // again, and the LFU counts start from them scaled to at most 32 (enough to keep
    // the profile's experts against one-off routes, little enough that a new task takes over within ~100 tokens;
    // a restart then hits ~75% instead of ~67% over the first 50 tokens on one V100, simulated)
    // the routing profile's counts per expert id (expert_counts.txt), for the blend below
    std::vector<std::vector<double>> pcount((size_t) NL);
    {
        std::ifstream cf(pack_dir_ + "/expert_counts.txt");
        std::string line;
        while (std::getline(cf, line)) {
            std::istringstream ss(line);
            int il = -1;
            double c = 0;
            ss >> il;
            if (il < 0 || il >= NL) continue;
            while (ss >> c) pcount[(size_t) il].push_back(c);
        }
    }
    static const double profile_w = [] {
        const char* v = getenv("MAYA_GLM_PROFILE_WEIGHT");
        return v != nullptr ? std::max(0.0, std::atof(v)) : 1.0;
    }();
    int n_blend = 0;
    const std::string up = usage_path();
    int n_prof = 0;
    if (!up.empty()) {
        std::ifstream uf(up);
        std::string line;
        while (std::getline(uf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            int il = -1;
            ss >> il;
            if (il < l0_ || il >= lt_ || !F->L[(size_t) il].moe) continue;
            std::vector<std::pair<uint32_t, int>> v;
            std::string tok;
            while (ss >> tok) {
                const size_t c = tok.find(':');
                if (c == std::string::npos) continue;
                const int e = std::atoi(tok.substr(0, c).c_str());
                const uint32_t n = (uint32_t) std::strtoul(tok.substr(c + 1).c_str(), nullptr, 10);
                if (e >= 0 && e < g.n_expert && n > 0) v.emplace_back(n, e);
            }
            if (v.empty()) continue;
            std::sort(v.rbegin(), v.rend());
            std::vector<int> o;
            for (auto& p : v) {
                o.push_back(p.second);
                const size_t key = (size_t) il * g.n_expert + p.second;
                F->usage[key] = p.first;
                F->cnt[key] = (uint32_t) std::max<uint64_t>(1, (uint64_t) 32 * p.first / v.front().first);
            }
            // with the pack's routing profile (expert_counts.txt, tools/glm_expert_prior.py over a broad corpus): the
            // order is the blend of the two shares - this machine's history, and the profile, which corrects what the
            // history over-represents (one task, a benchmark) and ranks what it never routed
            if (!pcount[(size_t) il].empty() && profile_w > 0.0) {
                double ut = 0.0, pt = 0.0;
                for (auto& p : v) ut += p.first;
                for (double c : pcount[(size_t) il]) pt += c;
                if (ut > 0.0 && pt > 0.0) {
                    std::vector<double> score((size_t) g.n_expert, 0.0);
                    for (auto& p : v) score[(size_t) p.second] += p.first / ut;
                    for (size_t e = 0; e < pcount[(size_t) il].size() && e < score.size(); ++e)
                        score[e] += profile_w * pcount[(size_t) il][e] / pt;
                    o.resize((size_t) g.n_expert);
                    std::iota(o.begin(), o.end(), 0);
                    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return score[(size_t) a] > score[(size_t) b]; });
                    ++n_blend;
                }
            }
            o.insert(o.end(), order[(size_t) il].begin(), order[(size_t) il].end());
            order[(size_t) il].swap(o);
            ++n_prof;
        }
        if (n_prof > 0)
            std::fprintf(stderr, "glm fast: CUDA%d the tiers follow this machine's usage profile (%s, %d layers%s)\n", dev_,
                         up.c_str(), n_prof, n_blend > 0 ? ", blended with the pack's routing profile" : "");
    }
    for (int il = 0; il < NL; ++il) {
        auto& o = order[(size_t) il];
        std::vector<char> seen((size_t) g.n_expert, 0);
        std::vector<int> clean;
        for (int e : o)
            if (!seen[(size_t) e]) {
                seen[(size_t) e] = 1;
                clean.push_back(e);
            }
        for (int e = 0; e < g.n_expert; ++e)
            if (!seen[(size_t) e]) clean.push_back(e);
        o.swap(clean);
    }
    if (say)
        std::fprintf(stderr, "glm fast: CUDA%d the tiers fill in %s%s\n", dev_,
                     n_prof > 0 ? "this machine's usage order first, then " : "", led);
    return order;
}

// VRAM and the pinned RAM tier together hold (nearly) every routed expert, so the whole model is streamed from the
// shards ONCE at load: each layer's experts in the expert profile's order (--expert-profile; without one the pack's
// expert_prior.txt, written by tools/glm_expert_prior.py from routing traces; id order without either) fill its VRAM
// slots - all but the spares - then a planned linked helper's (fast_helper_plan), and the rest fill the RAM tier (a
// few slots per class stay free for disk reads).  The
// first request then runs warm and the disk is touched again only for experts that fit nowhere.  MAYA_GLM_WARM=0
// skips it (the tiers fill on demand).
bool Glm5Model::fast_warm(std::string &err) try {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    // glm-dsa B8.1 (warm): MAYA_GLM_WARM_SEQ (glm-dsa default on) streams in file order on one thread, and a
    // parallel split's parts take turns at the disk (the wait is not timed)
    const bool seq = glmwarm::seq_on(g.arch == GlmArch::GlmDsa);
    glmwarm::Turn turn(*this, seq);
    size_t n_moved = 0, n_batches = 0, n_reads = 0, n_runs = 0;   // glm-dsa B8.1: the file-order warm-up's counters
    const auto t0 = std::chrono::steady_clock::now();
    const int NL = g.n_layers + 1;
    const auto& order = fast_warm_order(true);
    struct Job {
        int il, e;
        uint8_t* dst;    // the RAM slot, or the VRAM slot (staged)
        bool vram;
        bool helper = false;   // a planned linked helper's (fast_helper_plan): staged as a VRAM one, then the helper's
    };
    std::vector<Job> jobs;
    const size_t N = (size_t) F->n_keys;
    std::vector<unsigned long long> th(2 * N + (size_t) NL * gf::kSpares, 0ull);
    std::vector<int> next((size_t) NL, 0);
    for (int il = l0_; il < lt_; ++il) {
        if (!F->L[(size_t) il].moe) continue;
        auto& P = F->lp[(size_t) il];
        const int nv = glmfast::warm_pool_slots(F->unified_memory, P.n, g.n_expert, gf::kSpares);
        for (int j = 0; j < nv; ++j) {
            const int e = order[(size_t) il][(size_t) j];
            const int key = il * g.n_expert + e;
            P.key[(size_t) j] = e;
            P.st[(size_t) j] = FastState::kResident;
            F->slot_of[(size_t) key] = j;
            th[(size_t) key] = (unsigned long long) P.slot_ptr(j);
            jobs.push_back(Job{il, e, P.slot_ptr(j), true});
        }
        next[(size_t) il] = nv;
        // (a planned linked helper's: the next-ranked after the pool's, read through the staging as the VRAM ones; the
        // tier's round-robin below starts after them)
        const int nh = std::min(F->helper_n_layer[(size_t) il], std::max(0, g.n_expert - nv));
        for (int j = 0; j < nh; ++j)
            jobs.push_back(Job{il, order[(size_t) il][(size_t) (nv + j)], nullptr, true, true});
        next[(size_t) il] = nv + nh;
        // tensor parallel (this version): every member holds all its slices in VRAM - no RAM tier, no disk reads
        if (tp_on() && nv < g.n_expert) {
            err = "glm tp: CUDA" + std::to_string(dev_) + " holds " + std::to_string(nv) + " of layer " +
                  std::to_string(il) + "'s " + std::to_string(g.n_expert) +
                  " expert slices in VRAM - tensor parallel needs every one there for now (a shorter --max-context, "
                  "more GPUs, or the layer split)";
            return false;
        }
    }
    // the RAM tier, round-robin over the layers so every layer gets its share of a class that cannot hold all
    std::vector<int> rfree(F->rc.size(), 0), rcur(F->rc.size(), 0);
    for (size_t c = 0; c < F->rc.size(); ++c) rfree[c] = F->rc[c].n;
    for (bool progress = true; progress;) {
        progress = false;
        for (int il = l0_; il < lt_; ++il) {
            if (!F->L[(size_t) il].moe || next[(size_t) il] >= g.n_expert) continue;
            const int c = F->layer_rc[(size_t) il];
            auto& R = F->rc[(size_t) c];
            if (rfree[(size_t) c] <= (F->ram_resident ? 0 : 4)) continue;   // resident: no disk-read slots to keep
            while (rcur[(size_t) c] < R.n && R.st[(size_t) rcur[(size_t) c]] != FastState::kRFree) ++rcur[(size_t) c];
            if (rcur[(size_t) c] >= R.n) continue;
            const int s = rcur[(size_t) c]++;
            const int e = order[(size_t) il][(size_t) next[(size_t) il]++];
            const int key = il * g.n_expert + e;
            R.key[(size_t) s] = key;
            R.st[(size_t) s] = FastState::kRHold;
            F->ram_of[(size_t) key] = s;
            th[N + (size_t) key] = (unsigned long long) (R.slot((size_t) s));
            jobs.push_back(Job{il, e, R.slot((size_t) s), false});
            --rfree[(size_t) c];
            progress = true;
        }
    }
    // Experts in file order: the warm-up reads whole experts, and in the order the routes rank
    // them (layer round-robin), reads seek all over the model's files (a cold read from a disk at ~0.05-0.10 GB/s).
    // Sorting jobs by physical (shard, offset) turns ~37,000 random seeks into sequential streaming.
    std::vector<const uint8_t*> slot_order(jobs.size());   // (glm-dsa B8.1: the jobs the sort moves are counted)
    for (size_t i = 0; i < jobs.size(); ++i) slot_order[i] = jobs[i].dst;
    std::stable_sort(jobs.begin(), jobs.end(), [&](const Job& a, const Job& b) {
        const auto& na = pack_layers_[(size_t) a.il];
        const auto& nb = pack_layers_[(size_t) b.il];
        const int shard_a = na.x_cb >= 0 ? na.x_shard[(size_t) a.e * 9] : na.gate_shard;
        const uint64_t off_a = na.x_cb >= 0 ? na.x_off[(size_t) a.e * 9]
                                            : na.gate_off + (uint64_t) a.e * F->L[(size_t) a.il].gu_bytes;
        const int shard_b = nb.x_cb >= 0 ? nb.x_shard[(size_t) b.e * 9] : nb.gate_shard;
        const uint64_t off_b = nb.x_cb >= 0 ? nb.x_off[(size_t) b.e * 9]
                                            : nb.gate_off + (uint64_t) b.e * F->L[(size_t) b.il].gu_bytes;
        return std::make_pair(shard_a, off_a) < std::make_pair(shard_b, off_b);
    });
    for (size_t i = 0; i < jobs.size(); ++i) n_moved += jobs[i].dst != slot_order[i];
    // stream them: 8 experts per batch, 3 slices each in parallel; VRAM ones through the pinned staging
    size_t done_bytes = 0, total_bytes = 0;
    for (const auto& j : jobs) total_bytes += F->L[(size_t) j.il].blob;
    int last_pct = -1;
    std::vector<glmwarm::Piece> pc;   // glm-dsa B8.1: a file-order batch's reads
    for (size_t b = 0; b < jobs.size(); b += 8) {
        const int nb = (int) std::min<size_t>(8, jobs.size() - b);
        const auto piece = [&](int job) {   // (glm-dsa B8.1: named - the file-order warm-up calls it too)
            const Job& J = jobs[b + (size_t) (job / 3)];
            const int role = job % 3;
            const auto& Ly = F->L[(size_t) J.il];
            const auto& nl = pack_layers_[(size_t) J.il];
            if (nl.x_cb >= 0) {   // EXL3: the expert's nine pieces in as few reads as they allow (the first job of 3)
                if (role == 0) fast_read_expert_x3(J.il, J.e, J.vram ? F->stage[(size_t) (job / 3)] : J.dst);
                return;
            }
            const Shard& sh = pack_shards_[(size_t) (role == 0 ? nl.gate_shard : role == 1 ? nl.up_shard : nl.down_shard)];
            if (tp_on()) {   // tensor parallel: the whole expert into the staging, its slice kept below (tp_compact)
                const uint64_t so = role == 0   ? nl.gate_off + (uint64_t) J.e * Ly.src_gu
                                    : role == 1 ? nl.up_off + (uint64_t) J.e * Ly.src_gu
                                                : nl.down_off + (uint64_t) J.e * Ly.src_dn;
                read_slice(sh, so, role == 2 ? Ly.src_dn : Ly.src_gu,
                           F->stage[(size_t) (job / 3)] + (role == 0 ? 0 : role == 1 ? Ly.src_gu : 2 * Ly.src_gu));
                return;
            }
            const uint64_t off = role == 0   ? nl.gate_off + (uint64_t) J.e * Ly.gu_bytes
                                 : role == 1 ? nl.up_off + (uint64_t) J.e * Ly.gu_bytes
                                             : nl.down_off + (uint64_t) J.e * Ly.dn_bytes;
            const size_t len = role == 2 ? Ly.dn_bytes : Ly.gu_bytes;
            uint8_t* base = J.vram ? F->stage[(size_t) (job / 3)] : J.dst;
            uint8_t* d = base + (role == 0 ? 0 : role == 1 ? Ly.gu_bytes : 2 * Ly.gu_bytes);
            if (!glmtier::read_split(F->tier.get(), J.il, J.vram ? nullptr : J.dst, (size_t) (d - base), len, [&](uint8_t* b) { read_slice(sh, off, len, b); }))   // glm-dsa B8.4
            read_slice(sh, off, len, d);
        };
        if (seq) {   // glm-dsa B8.1 (warm): the batch's slices in file order, one after another on this thread
            pc.clear();
            for (int k = 0; k < nb; ++k) {
                const Job& J = jobs[b + (size_t) k];
                const auto& nl = pack_layers_[(size_t) J.il];
                const auto& Ly = F->L[(size_t) J.il];
                if (nl.x_cb >= 0) {   // (EXL3: the whole expert in one job, placed by its first piece)
                    pc.push_back(glmwarm::Piece{nl.x_shard[(size_t) J.e * 9], nl.x_off[(size_t) J.e * 9], 0, 3 * k});
                    continue;
                }
                const uint64_t e = (uint64_t) J.e;
                pc.push_back(glmwarm::Piece{nl.gate_shard, nl.gate_off + e * Ly.gu_bytes, Ly.gu_bytes, 3 * k});
                pc.push_back(glmwarm::Piece{nl.up_shard, nl.up_off + e * Ly.gu_bytes, Ly.gu_bytes, 3 * k + 1});
                pc.push_back(glmwarm::Piece{nl.down_shard, nl.down_off + e * Ly.dn_bytes, Ly.dn_bytes, 3 * k + 2});
            }
            glmwarm::read_order(pc);
            for (const glmwarm::Piece& p : pc) piece(p.job);
            ++n_batches;
            n_reads += pc.size();
            n_runs += glmwarm::runs(pc);
        } else {
            F->workers->run(nb * 3, piece);
        }
        for (int k = 0; k < nb; ++k) {
            const Job& J = jobs[b + (size_t) k];
            if (tp_on()) glmfast::tp_compact(F->stage[(size_t) k], F->L[(size_t) J.il], g.n_embd);
            if (J.helper) {
                // (out of the staging into the helper, through the link's stage: no host copy stays behind)
                if (!F->helper.insert(J.il * g.n_expert + J.e, F->stage[(size_t) k], F->L[(size_t) J.il].blob,
                                      F->rc[(size_t) F->layer_rc[(size_t) J.il]].stride, err))
                    return false;
            } else if (J.vram) {
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                F->copy->memcpy(J.dst, F->stage[(size_t)k],
                                F->L[(size_t)J.il].blob);
            }
            done_bytes += F->L[(size_t) J.il].blob;
        }
        F->copy->wait();
        const int pct = (int) (100.0 * (double) done_bytes / (double) std::max<size_t>(1, total_bytes));
        if (pct / 10 != last_pct / 10) {
            last_pct = pct;
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "glm fast: CUDA%d warming the expert tiers %d%% (%.1f of %.1f GB, %.0f s)\n", dev_, pct,
                         (double) done_bytes / 1e9, (double) total_bytes / 1e9, s);
        }
    }
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    if (const dpct::err0 ue = upload_staged(
            F->stage.empty() ? nullptr : F->stage[0], F->stage_bytes, F->tab,
            th.data(), th.size() * sizeof(unsigned long long));
        ue != 0) {
        /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
        /* DPCT1001: The statement could not be removed. */
        err =
            std::string("glm fast: the warmed expert tables did not upload (") +
            maya::gpuport::error_name(ue) + ")";
        return false;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // glm-dsa B8.1 (warm): the rate in MB/s (each part's ~13 MB/s printed as 0.01 GB/s) and the reads' order
    std::string how = "slot order, parallel reads";
    if (seq) {
        glmwarm::note(jobs.size(), n_moved, n_batches, n_reads, n_runs);
        how = "file order: " + std::to_string(n_reads) + " reads in " + std::to_string(n_runs) + " runs, " +
              std::to_string(n_moved) + " of " + std::to_string(jobs.size()) + " experts moved";
    }
    std::fprintf(stderr, "glm fast: CUDA%d tiers warm: %zu experts (%.1f GB) in %.0f s (%.1f MB/s; %s)\n", dev_,
                 jobs.size(), (double) total_bytes / 1e9, s, (double) total_bytes / 1e6 / std::max(1e-9, s),
                 how.c_str());
    if (glmwarm::sum_on()) glmwarm::print_digest(*this);   // glm-dsa B8.1: MAYA_GLM_WARM_SUM
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void Glm5Model::fast_destroy() {
    ckpt_join();   // (ckpt_save_snapshot reads snap_ / snap_pool_)
    FastState* F = fast_;
    if (F == nullptr) return;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    prefill_destroy();
    win_free();
    F->quit.store(true);
    if (F->svc.joinable()) F->svc.join();
    {
        std::lock_guard<std::mutex> lk(F->ah_mu);
        F->ah_quit = true;
    }
    F->ah_cv.notify_all();
    for (auto& t : F->ah_th) t.join();
    F->workers.reset();
    win_lanes_stop();   // (after the service thread: it hands them their routes)
    F->cpu_pool.reset();
    if (F->helper.device() >= 0) {
        std::fprintf(stderr, "glm helper: CUDA%d computed %llu experts in %llu routes, %.1f ms, %llu cache swaps, %llu outgoing experts kept in RAM, %llu left to the pack\n", F->helper.device(),
                     (unsigned long long) F->helper_experts.load(), (unsigned long long) F->helper_routes.load(),
                     (double) F->helper_us.load() / 1000.0, (unsigned long long) F->helper_swaps,
                     (unsigned long long) F->helper_kept, (unsigned long long) F->helper_unkept);
        if (F->helper_overlap)
            std::fprintf(stderr, "glm helper overlap: CUDA%d beside the CPU lane in %llu routes: the CPU lane's %.1f ms ran "
                                 "while the helper worked, then %.1f ms waiting for it; saved %s ms (each route's min of the "
                                 "two%s)\n", F->helper.device(), (unsigned long long) F->helper_ovl_routes.load(),
                         (double) F->helper_ovl_cpu_us.load() / 1000.0, (double) F->helper_ovl_wait_us.load() / 1000.0,
                         F->helper.profiling() ? std::to_string(F->helper_ovl_saved_us.load() / 1000).c_str() : "?",
                         F->helper.profiling() ? ", the helper's by its GPU events" : ": MAYA_GLM_PROF times the helper");
        F->helper.close();
    }
    if (F->helper_owned_d)
        sycl::free((void *) F->helper_owned_d, dpct::get_in_order_queue());
    if (F->helper_ptr_d)
        sycl::free((void *) F->helper_ptr_d, dpct::get_in_order_queue());
#if defined(MAYA_USE_HIP)
    if (F->peer_base_seq_d) cudaFree(F->peer_base_seq_d);
#endif
    if (F->cpu_ans_h) sycl::free((void *) F->cpu_ans_h, dpct::get_in_order_queue());
    if (F->cpu_seq_d) sycl::free((void *) F->cpu_seq_d, dpct::get_in_order_queue());
    if (F->dcnt_d) sycl::free((void *) F->dcnt_d, dpct::get_in_order_queue());
    if (F->spec_live_h) sycl::free(
        F->spec_live_h, dpct::get_in_order_queue()); // (MAYA_GLM_SPEC_CANCEL)
    if (F->spec_skip_d) sycl::free((void *) F->spec_skip_d, dpct::get_in_order_queue());
    if (F->prov_d) sycl::free(
        F->prov_d, dpct::get_in_order_queue()); // (provisional routes)
    if (F->defer_post) sycl::free(
        F->defer_post, dpct::get_in_order_queue()); // (MAYA_GLM_DEFER_CPU)
    if (F->timing && F->ah_routes > 0) {
        std::string ov;
        for (int d = 0; d < F->n_ahead; ++d)
            ov += " " + std::to_string(d + 1) + ":" +
                  std::to_string((double) F->ah_ov[d] / (double) std::max<uint64_t>(1, F->ah_npred[d])).substr(0, 4);
        std::string cov;
        for (int d = 0; d < F->n_ahead; ++d)
            cov += " " + std::to_string(d + 1) + ":" +
                   std::to_string(100.0 * (double) F->ah_disk_cov[d] / (double) std::max<uint64_t>(1, F->ah_disk))
                       .substr(0, 4) + "%";
        std::fprintf(stderr,
                     "glm fast ahead CUDA%d: of 8 experts predicted d layers early%s | disk misses %llu, named d early%s, "
                     "by any %.1f%% | reads issued %llu, used %llu (waited %llu, %.1f ms; taken over %llu), queue full %llu, "
                     "no free slot %llu\n",
                     dev_, ov.c_str(), (unsigned long long) F->ah_disk, cov.c_str(),
                     100.0 * (double) F->ah_disk_any / (double) std::max<uint64_t>(1, F->ah_disk),
                     (unsigned long long) F->ah_issued, (unsigned long long) F->ah_used,
                     (unsigned long long) F->ah_waited, (double) F->ah_wait_us.load() / 1000.0,
                     (unsigned long long) F->ah_stolen, (unsigned long long) F->ah_full,
                     (unsigned long long) F->ah_nofree);
    }
    if (F->timing && F->tokens > 0)
        std::fprintf(stderr, "glm fast timing: %llu tokens, %.2f ms/token\n", (unsigned long long) F->tokens,
                     F->ms / (double) F->tokens);
    if (F->timing && F->hits.load() + F->misses.load() > 0)
        std::fprintf(stderr,
                     "glm fast tiers CUDA%d: vram hits %llu, ram fetches %llu, disk reads %llu (%.2f%% vram hit) | "
                     "promotions %llu (scratch %llu) demotions %llu drops %llu prefetches %llu | disk waits %llu, %.1f ms\n",
                     dev_, (unsigned long long) F->hits.load(), (unsigned long long) F->ram_hits.load(),
                     (unsigned long long) F->disk_reads.load(),
                     100.0 * (double) F->hits.load() / (double) std::max<uint64_t>(1, F->hits.load() + F->misses.load()),
                     (unsigned long long) F->promotions.load(), (unsigned long long) F->scratch_uses.load(),
                     (unsigned long long) F->demotions.load(), (unsigned long long) F->drops.load(),
                     (unsigned long long) F->prefetches.load(), (unsigned long long) F->miss_layers.load(),
                     (double) F->miss_us.load() / 1000.0);
    if (F->timing && F->pred_n.load() > 0)
        std::fprintf(stderr, "glm fast predict CUDA%d: %.2f of 8 experts predicted one layer early; %.1f%% of the "
                             "non-resident ones (%llu)\n",
                     dev_, (double) F->pred_overlap.load() / (double) F->pred_n.load(),
                     100.0 * (double) F->pred_miss_hit.load() / (double) std::max<uint64_t>(1, F->pred_miss.load()),
                     (unsigned long long) F->pred_miss.load());
    if (F->prof_on && F->ptokens > 0) {
        std::vector<std::pair<double, std::string>> v;
        double tot = 0;
        for (auto& kv : F->pacc) {
            v.push_back({kv.second, kv.first});
            tot += kv.second;
        }
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "glm fast prof CUDA%d (%llu tokens, %.2f ms/token of GPU stream time):\n", dev_,
                     (unsigned long long) F->ptokens, tot / (double) F->ptokens);
        for (auto& e : v)
            std::fprintf(stderr, "  %-18s %7.3f ms/token  %5.1f%%\n", e.second.c_str(), e.first / (double) F->ptokens,
                         100.0 * e.first / tot);
    }
    for (auto e : F->pev) DPCT_CHECK_ERROR(dpct::destroy_event(e));
    snap_buf_free(snap_pool_, snap_host_);
    snap_buf_free(snap_, snap_host_);
    if (kda_bak_) {
        sycl::free((void *) kda_bak_, dpct::get_in_order_queue());
        kda_bak_ = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (spec_hop_h_[i])
            sycl::free((void *) spec_hop_h_[i], dpct::get_in_order_queue());
        if (spec_ev_hop_[i]) dpct::destroy_event(spec_ev_hop_[i]);
        spec_hop_h_[i] = nullptr;
        spec_ev_hop_[i] = nullptr;
    }
    if (spec_steps_ > 0)
        std::fprintf(stderr, "glm spec: %llu speculative positions, %.1f%% accepted\n", (unsigned long long) spec_steps_,
                     100.0 * (double) spec_hits_ / (double) spec_steps_);
    glmspec::report(this, true), glmspec::forget(this);   // glm-dsa B11.3
    glmheat::forget(this);   // glm-dsa B15.8: this part's heat table
    if (F->cs) F->cs->wait();
    if (F->copy) F->copy->wait();
    if (F->kda_graphs.captures || F->kda_graphs.replays)
        std::fprintf(stderr, "glm KDA graphs: %llu captures, %llu replays, %llu invalidations\n",
                     (unsigned long long) F->kda_graphs.captures,
                     (unsigned long long) F->kda_graphs.replays,
                     (unsigned long long) F->kda_graphs.invalidations);
    F->kda_graphs.clear();   // before the graph's buffers and streams are freed
    if (F->win_graphs.captures || F->win_graphs.replays)
        std::fprintf(stderr, "glm window graphs: %llu captures, %llu replays, %llu invalidations\n",
                     (unsigned long long) F->win_graphs.captures,
                     (unsigned long long) F->win_graphs.replays,
                     (unsigned long long) F->win_graphs.invalidations);
    F->win_graphs.clear();
    if (F->bnd_prof_n > 0)
        std::fprintf(stderr, "glm bnd prof CUDA%d (%llu calls, ms/call): wait_proc %.3f | drains_spares %.3f | "
                             "bg %.3f | flush %.3f | adapt %.3f\n", dev_, (unsigned long long) F->bnd_prof_n,
                     F->bnd_prof_t[0] / F->bnd_prof_n, F->bnd_prof_t[1] / F->bnd_prof_n,
                     F->bnd_prof_t[2] / F->bnd_prof_n, F->bnd_prof_t[3] / F->bnd_prof_n,
                     F->bnd_prof_t[4] / F->bnd_prof_n);
    for (auto& R : F->rc)
        if (R.base && R.registered) numa_pinned_free(R.base, (size_t) R.n * R.stride);
        else
            for (size_t i = 0; i < R.n_parts(); ++i)
                maya::gpuport::held_free(R.part(i), dpct::get_in_order_queue());
    for (auto &d : F->draining) DPCT_CHECK_ERROR(dpct::destroy_event(d.ev));
    for (auto &m : F->bg) DPCT_CHECK_ERROR(dpct::destroy_event(m.ev));
    for (auto e : F->ev_free) DPCT_CHECK_ERROR(dpct::destroy_event(e));
    for (auto* sb : F->stage)
        if (sb) sycl::free((void *) sb, dpct::get_in_order_queue());
    if (F->upd_key_h) sycl::free((void *) F->upd_key_h, dpct::get_in_order_queue());
    if (F->upd_val_h) sycl::free((void *) F->upd_val_h, dpct::get_in_order_queue());
    if (F->upd_key_d) sycl::free((void *) F->upd_key_d, dpct::get_in_order_queue());
    if (F->upd_val_d) sycl::free((void *) F->upd_val_d, dpct::get_in_order_queue());
    if (F->ring_h) sycl::free((void *) F->ring_h, dpct::get_in_order_queue());
    if (F->resp_h) sycl::free((void *) F->resp_h, dpct::get_in_order_queue());
    if (F->wait_diag_h) sycl::free((void *) F->wait_diag_h, dpct::get_in_order_queue());
    if (F->md.route_err_d)
        sycl::free((void *) F->md.route_err_d, dpct::get_in_order_queue());
    if (F->emb_h) sycl::free((void *) F->emb_h, dpct::get_in_order_queue());
    if (F->hop_h) sycl::free((void *) F->hop_h, dpct::get_in_order_queue());
    if (F->tok_h) sycl::free((void *) F->tok_h, dpct::get_in_order_queue());
    if (F->scratch) sycl::free((void *) F->scratch, dpct::get_in_order_queue());
    if (F->rows_scratch)
        sycl::free((void *) F->rows_scratch, dpct::get_in_order_queue());
    if (F->rows_scr) sycl::free((void *) F->rows_scr, dpct::get_in_order_queue());
    if (F->mtp_h) sycl::free((void *) F->mtp_h, dpct::get_in_order_queue());
    if (F->mtp_catq) sycl::free((void *) F->mtp_catq, dpct::get_in_order_queue());
    if (F->mtp_logits) sycl::free((void *) F->mtp_logits, dpct::get_in_order_queue());
    if (F->mtp_tok) sycl::free((void *) F->mtp_tok, dpct::get_in_order_queue());
    if (F->mtp_tok_h) sycl::free((void *) F->mtp_tok_h, dpct::get_in_order_queue());
    if (F->spec_q) sycl::free((void *) F->spec_q, dpct::get_in_order_queue());
    if (F->ev_mtp) dpct::destroy_event(F->ev_mtp);
    mtp_cache_free();
    mtp_dec_ = false;
    if (F->mtp_emb) sycl::free((void *) F->mtp_emb, dpct::get_in_order_queue());
    if (F->mtp_dx_w) sycl::free((void *) F->mtp_dx_w, dpct::get_in_order_queue());
    if (F->mtp_dx_ids) sycl::free((void *) F->mtp_dx_ids, dpct::get_in_order_queue());
    if (F->mtp_emb_h) sycl::free((void *) F->mtp_emb_h, dpct::get_in_order_queue());
    if (F->ev_mtp_emb) dpct::destroy_event(F->ev_mtp_emb);
    if (F->pool) sycl::free((void *) F->pool, dpct::get_in_order_queue());
    for (uint8_t *p : F->pool_more)
        DPCT_CHECK_ERROR(sycl::free((void *) p, dpct::get_in_order_queue()));
    if (F->xpool) sycl::free((void *) F->xpool, dpct::get_in_order_queue());
    if (F->arena) sycl::free((void *) F->arena, dpct::get_in_order_queue());
    if (F->ps) F->ps->wait();
    if (F->ev_hop) dpct::destroy_event(F->ev_hop);
    if (F->ev_done) dpct::destroy_event(F->ev_done);
    if (F->ev_pred) dpct::destroy_event(F->ev_pred);
    if (F->ev_pf) dpct::destroy_event(F->ev_pf);
    if (F->ev_pf_prev) dpct::destroy_event(F->ev_pf_prev);
    if (F->cs) dpct::get_current_device().destroy_queue(F->cs);
    if (F->copy) dpct::get_current_device().destroy_queue(F->copy);
    if (F->ps) dpct::get_current_device().destroy_queue(F->ps);
    delete F;
    fast_ = nullptr;
}

// the CPU lane's split as a share of a route's RAM-tier experts that go over PCIe (the mean over f = 1..8)
static double plan_share(unsigned long long plan) {
    double s = 0.0;
    for (int f = 1; f <= 8; ++f) s += (double) (f - (int) ((plan >> (4 * f)) & 15ull)) / f;
    return s / 8.0;
}

void Glm5Model::lane_drift_check() {
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        FastState* F = m->fast_;
        if (F == nullptr || F->cpu_pool == nullptr || F->cal_key.empty()) continue;
        // (repeatable answers, and the same answers on every start: the saved timing stays - a decode that drifts
        //  would drop it, the next start would time the lane at another moment and the answers would change;
        //  maya --speed-calibration times it again)
        if (glmfast::repeatable(F->helper.linked()) || glmfast::same_answers()) continue;
        const uint64_t e = F->cpu_experts.load(), us = F->cpu_us.load();
        if (e - F->drift_e0 < 2000) continue;
        const double ms = (double) (us - F->drift_us0) / 1000.0 / (double) (e - F->drift_e0);
        F->drift_e0 = e, F->drift_us0 = us;
        if (F->cal_ref <= 0.0) {   // first window after timing: the reference
            F->cal_ref = ms;
            cal_put(F->cal_file, F->cal_key, cal_vals(F->cpu_c_ms, F->cpu_p_ms, F->cpu_ps_ms, ms, F->cpu_row_ms) + (F->lane_packed ? " node" : ""));
            continue;
        }
        const int dir = ms > 1.15 * F->cal_ref ? 1 : ms < F->cal_ref / 1.15 ? -1 : 0;
        F->drift_n = dir != 0 && dir == F->drift_dir ? F->drift_n + 1 : dir != 0;
        F->drift_dir = dir;
        if (F->drift_n >= 5) {   // 5 requests in a row: the calibration is off, the next start times it
            std::fprintf(stderr, "glm fast: CUDA%d CPU lane: decode %.3f ms an expert vs %.3f at calibration - dropped from "
                                 "%s\n", m->dev_, ms, F->cal_ref, F->cal_file.c_str());
            cal_put(F->cal_file, F->cal_key, "");
            F->cal_key.clear();
        }
    }
}

// THE CPU LANE'S SPLIT, TIMED AGAIN IN DECODE.  The start-up timing is one moment, and a busy CPU then skews the split
// for the engine's life: one start timed 0.611 ms an expert against the usual ~0.24, and a near tie in a plan turned
// promotions off (16.3 against 19.4 tok/s).  Decode times the lane for real: (its time - the overhead a call x its
// calls) / its experts is an expert's cost on this CPU under load.  Over the first windows of 2,000 lane experts each
// (at most eight; the first one only warms up), when two in a row differ from the cost the split was planned with by
// more than 15% the same way, the split is planned again from their mean (the PCIe side keeps its start-up timing: the
// link is steady) - at most three times.  Only a split the timing
// chose (not MAYA_GLM_CPU_PLAN / MAYA_GLM_PCIE_SHARE, setup's tuning), and only from windows run on that split (a
// request's own pcie_frac is setup's calibration at work).  MAYA_GLM_CPU_RETIME=0 turns it off.
void Glm5Model::lane_retime() {
    static const bool on = [] {
        const char* v = getenv("MAYA_GLM_CPU_RETIME");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (!on) return;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        FastState* F = m->fast_;
        // (repeatable answers, and same_answers by default: no timed re-plan - a busy CPU's drift drops the kept
        //  timing instead, lane_drift_check, and the next start times it again)
        if (F != nullptr && (glmfast::repeatable(F->helper.linked()) || glmfast::same_answers())) continue;
        if (F == nullptr || F->cpu_pool == nullptr || !F->cpu_retime || F->rt_windows >= 8 || F->rt_changes >= 3)
            continue;
        const uint64_t e = F->cpu_experts.load(), us = F->cpu_us.load(), r = F->cpu_routes.load();
        if (F->cpu_plan != F->cpu_plan_start) {   // a request's own split: its window is not this one's
            F->rt_e0 = e, F->rt_us0 = us, F->rt_r0 = r;
            continue;
        }
        if (e - F->rt_e0 < 2000) continue;
        const double ms = ((double) (us - F->rt_us0) / 1000.0 - kLaneOverMs * (double) (r - F->rt_r0)) /
                          (double) (e - F->rt_e0);
        F->rt_e0 = e, F->rt_us0 = us, F->rt_r0 = r;
        // the first window warms the lane up (Maya-L on nine GPUs: 0.49-0.59 ms an expert, then 0.31-0.38 against the
        // start's 0.28) and is not used; after it a change takes two windows in a row off the same way, and plans with
        // their mean - one noisy window swung the split back and forth
        const int dir = !(ms > 0.0)                ? 0
                        : ms > 1.15 * F->rt_c_ms   ? 1
                        : ms < F->rt_c_ms / 1.15   ? -1
                                                   : 0;
        if (++F->rt_windows == 1 || dir == 0 || dir != F->rt_dir) {
            F->rt_dir = F->rt_windows == 1 ? 0 : dir;
            F->rt_prev_ms = ms;
            continue;
        }
        const double c_ms = 0.5 * (ms + F->rt_prev_ms);
        F->rt_dir = 0;
        std::string tab;
        const unsigned long long plan = lane_plan(c_ms, F->cpu_p_ms, &tab);
        const double was = F->rt_c_ms;
        F->rt_c_ms = c_ms;
        if (plan == 0ull || plan == F->cpu_plan_start) continue;   // (a lane that would stop stays: the CPU may recover)
        F->cpu_plan = F->cpu_plan_start = plan;   // (the next route reads it; set_pcie_share(-1) restores this one)
        ++F->rt_changes;
        std::fprintf(stderr, "glm fast: CUDA%d CPU lane timed again in decode: an expert %.3f ms (planned with %.3f) "
                             "-> RAM-tier experts to the CPU, of 0..8:%s (PCIe share %.2f)\n",
                     m->dev_, c_ms, was, tab.c_str(), plan_share(plan));
    }
}

double Glm5Model::pcie_share() const {
    return fast_ != nullptr && fast_->cpu_pool != nullptr ? plan_share(fast_->cpu_plan) : 1.0;
}

bool Glm5Model::set_pcie_share(double share) {
    bool any = false;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        FastState* F = m->fast_;
        if (F == nullptr || F->cpu_pool == nullptr) continue;
        unsigned long long plan = F->cpu_plan_start;
        if (share >= 0.0) {
            plan = 0;
            const double s = std::min(1.0, share);
            for (int f = 0; f <= 8; ++f) plan |= (unsigned long long) (f - (int) std::lround(s * f)) << (4 * f);
        }
        F->cpu_plan = plan;   // (the next route reads it; the boundary's background moves follow it too)
        any = true;
    }
    return any;
}

int Glm5Model::cpu_lane_threads() const {
    return fast_ != nullptr && fast_->cpu_pool != nullptr ? fast_->cpu_pool->active() : 0;
}

int Glm5Model::cpu_lane_threads_max() const {
    return fast_ != nullptr && fast_->cpu_pool != nullptr ? fast_->cpu_pool->size() : 0;
}

bool Glm5Model::set_cpu_lane_threads(int n) {
    bool any = false;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        FastState* F = m->fast_;
        if (F == nullptr || F->cpu_pool == nullptr) continue;
        F->cpu_pool->set_active(n > 0 ? n : F->cpu_threads0 > 0 ? F->cpu_threads0 : F->cpu_pool->size());
        any = true;
    }
    return any;
}

void Glm5Model::set_miss_skip(double w, int from) {
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
        if (m->fast_ != nullptr) {
            m->fast_->miss_w_req = w >= 0.0 ? (float) std::min(1.0, w) : -1.0f;
            m->fast_->miss_from_req = from >= 0 ? from : -1;
        }
}

void Glm5Model::set_read_chunks(int n) {
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
        if (m->fast_ != nullptr) m->fast_->read_chunks = n > 0 ? std::min(16, n) : 0;
}

Glm5Model::FastStats Glm5Model::fast_stats() const {
    FastStats s;
    for (const Glm5Model* m : all_parts()) {
        const FastState* F = m->fast_;
        if (F == nullptr) continue;
        s.hits += F->hits.load();
        s.misses += F->misses.load();
        s.miss_layers += F->miss_layers.load();
        s.ram_hits += F->ram_hits.load();
        s.disk_reads += F->disk_reads.load();
        s.disk_skips += F->disk_skips.load();
        s.promotions += F->promotions.load();
        s.cpu_experts += F->cpu_experts.load();
        s.cpu_ms += (double) F->cpu_us.load() / 1000.0;
        s.miss_ms += (double) F->miss_us.load() / 1000.0;
        s.disk_ms += (double) F->disk_us.load() / 1000.0;
        s.pool_slots += F->pool_slots;
        s.pool_gb += (double) F->pool_bytes / 1073741824.0;
        s.ram_gb += (double) F->ram_bytes / 1073741824.0;
        s.all_gb += (double) F->all_bytes / 1073741824.0;
        for (const auto& P : F->lp)
            for (char c : P.st) s.pool_used += c == FastState::kResident;
        for (const auto& R : F->rc) {
            s.ram_slots += R.n;
            for (char c : R.st) s.ram_used += c == FastState::kRHold || c == FastState::kRNew || c == FastState::kRHelper;
        }
    }
    if (fast_ != nullptr) {
        s.tokens = fast_->tokens;
        s.ms = fast_->ms;
    }
    return s;
}

std::vector<Glm5Model::VramReport> Glm5Model::vram_report() const try {
    std::vector<VramReport> out;
    int cur = 0;
    cur = dpct::get_current_device_id();
    for (const Glm5Model* m : all_parts()) {
        const FastState* F = m->fast_;
        VramReport r;
        r.dev = m->dev_;
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        size_t fr = 0, tot = 0;
        /* DPCT1106: 'cudaMemGetInfo' was migrated with the Intel extensions for device information which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        if (DPCT_CHECK_ERROR(
                dpct::get_current_device().get_memory_info(fr, tot)) == 0) {
            r.free = fr;
            r.total = tot;
        }
        char bus[32] = {};
        /* DPCT1007: Migration of cudaDeviceGetPCIBusId is not supported. */
        if (maya::gpuport::pci_bus_id(bus, (int)sizeof bus, m->dev_) == 0) r.pci =
            bus;
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        r.weights = m->w_arena_bytes_;
        r.kv = m->state_bytes_;
        r.kv_ram = m->kv_ != nullptr ? m->kv_->host_bytes : 0;
        r.act = m->sc_bytes_ + (F != nullptr ? F->arena_bytes + F->scratch_bytes : 0);
        r.drafter = m->mtp_arena_bytes_ + (m->dflash_ ? m->dflash_->bytes() : 0);
        if (F != nullptr) {
            r.window = F->win_bytes;
            r.pool = F->pool_bytes;
            r.tail = F->xpool_bytes;
            r.slots = F->pool_slots;
        }
        r.borrow = m->prefill_borrow_bytes();
        r.vision = m->vision_lend_bytes();
        r.ctx = m->max_ctx_;
        r.l0 = m->l0_;
        r.l1 = m->l1_;
        out.push_back(r);
    }
    /* DPCT1093: The "cur" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(cur);
    return out;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// a route's host bookkeeping (the service thread's, F->mu held): its experts' counts and ticks, the spare slots its
// promotions filled and the next layer's its prefetch claimed (resident from now on).  The number of its VRAM hits.
uint64_t Glm5Model::fast_book(const ProvRoute& r) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const int K = g.n_exp_used;
    const int il = r.il;
    const int* ids = r.ids;
    const unsigned int miss = r.miss, fetch = r.fetch, cpu = r.cpu, skip = r.skip, promo = r.promo;
    auto& P = F->lp[(size_t) il];
    auto& R = F->rc[(size_t) F->layer_rc[(size_t) il]];
    uint64_t nh = 0;
    glmheat::HeatTable* heat = glmheat::route(this, F->cnt.size(), il);   // glm-dsa B15.8 (null: off)
    for (int i = 0; i < K; ++i) {
        const int key = il * g.n_expert + ids[i];
        if (F->cnt[(size_t) key] < (1u << 24)) ++F->cnt[(size_t) key];
        if (heat) heat->hit((size_t) key);   // glm-dsa B15.8
        if (++F->usage[(size_t) key] >= (1u << 30))
            for (auto& u : F->usage) u >>= 1;
        const bool resident = (((miss | fetch | cpu | skip) >> i) & 1u) == 0;
        if (!F->tv_stale.empty()) {   // MAYA_GLM_TIER_VERIFY (debug): did this route read a stale RAM entry?
            if ((miss >> i) & 1u) F->tv_taint[(size_t) key] = 0;   // (read from disk again: its own bytes)
            const int ss = F->tv_stale[(size_t) key];
            if (ss >= 0 && (((fetch | cpu) >> i) & 1u)) {
                // a slot freed and not written since still has this expert's bytes; any other holds another's
                if (ss < R.n && R.st[(size_t) ss] == FastState::kRFree) {
                    F->tv_use_same.fetch_add(1, std::memory_order_relaxed);
                } else {
                    F->tv_use_wrong.fetch_add(1, std::memory_order_relaxed);
                    if ((promo >> i) & 1u) {
                        F->tv_taint[(size_t) key] = 1;
                        F->tv_promo_wrong.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } else if (resident && F->tv_taint[(size_t) key] != 0) {
                F->tv_taint_use.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (resident) {
            const int s = F->slot_of[(size_t) key];
            if (s >= 0) P.tick[(size_t) s] = r.clock;
            ++nh;
        } else {
            const int rs0 = F->ram_of[(size_t) key];   // used from the RAM tier: recent there
            if (rs0 >= 0) R.tick[(size_t) rs0] = r.clock;
        }
        if ((promo >> i) & 1u) {
            // the device filled one of this layer's spares with it: resident from now on
            const int s = P.slot_index(r.promo_ptr[i]);
            if (s >= 0 && s < P.n) {
                P.st[(size_t) s] = FastState::kResident;
                P.key[(size_t) s] = ids[i];
                P.tick[(size_t) s] = r.clock;
                F->slot_of[(size_t) key] = s;
                for (int j = 0; j < gf::kSpares; ++j)
                    if (P.spare[j] == s) P.spare[j] = -1;
                F->promotions.fetch_add(1, std::memory_order_relaxed);
            }
            // exclusive tiers: its RAM copy is released at the next boundary (the fetch reads it now)
            const int rs = F->ram_of[(size_t) key];
            if (rs >= 0 && R.st[(size_t) rs] == FastState::kRHold) R.st[(size_t) rs] = FastState::kRRelease;
        } else if (((fetch | miss) >> i) & 1u) {
            F->scratch_uses.fetch_add(1, std::memory_order_relaxed);
        }
    }
    F->cnt_events += (uint64_t) K;
    if (F->cnt_events >= 32768) {
        F->cnt_events = 0;
        for (auto& c : F->cnt) c >>= 1;
    }
    // the next layer's experts this route prefetched into that layer's spares: resident from now on
    const int npf = r.pf_n;
    if (npf > 0 && il + 1 < (int) F->lp.size()) {
        auto& P1 = F->lp[(size_t) il + 1];
        auto& R1 = F->rc[(size_t) F->layer_rc[(size_t) il + 1]];
        for (int q2 = 0; q2 < npf && q2 < 8; ++q2) {
            const int e = r.pf_ids[q2];
            const int key = (il + 1) * g.n_expert + e;
            const int s = P1.slot_index(r.pf_ptr[q2]);
            if (s < 0 || s >= P1.n) continue;
            P1.st[(size_t) s] = FastState::kResident;
            P1.key[(size_t) s] = e;
            P1.tick[(size_t) s] = r.clock;
            F->slot_of[(size_t) key] = s;
            for (int j = 0; j < gf::kSpares; ++j)
                if (P1.spare[j] == s) P1.spare[j] = -1;
            const int rs = F->ram_of[(size_t) key];
            if (rs >= 0 && R1.st[(size_t) rs] == FastState::kRHold) R1.st[(size_t) rs] = FastState::kRRelease;
            F->prefetches.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return nh;
}

// a provisional window's pending routes (gf::ProvLog; F->mu held): the kept tokens' bookkeeping in route order, the
// others dropped (a token past a wrong draft leaves no trace, whether it ran or skipped).  The keep comes from the
// main thread's commit (window_commit / win_pipe_end), before anything after the window is enqueued; wait: until it is
// out (an engine that never commits the window - an error - drops them after 10 s)
void Glm5Model::fast_prov_resolve(bool wait) {
    FastState* F = fast_;
    const unsigned int ser = F->prov_pend_ser;
    int keep = -1;
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        const uint64_t v = F->prov_keep[ser & 63u].load(std::memory_order_acquire);
        if ((unsigned int) (v >> 8) == ser) {
            keep = (int) (v & 255u);
            break;
        }
        if (!wait || F->quit.load(std::memory_order_relaxed) ||
            std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10))
            break;
        std::this_thread::yield();
    }
    if (keep < 0) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "glm window: CUDA%d - a pipelined window ended without its commit; its drafts' routes "
                                 "are dropped\n", dev_);
        keep = 1;
    }
    for (const auto& r : F->prov_pend) {
        if (r.t < keep) {
            fast_book(r);
            F->prov_kept.fetch_add(1, std::memory_order_relaxed);
        } else {
            F->prov_dropped.fetch_add(1, std::memory_order_relaxed);
        }
    }
    F->prov_pend.clear();
}

// ---------------------------------------------------------------- the service thread
//
// Consumes every route the device publishes, in order: LFU counts, the promotions the device made (an expert
// landed in a spare slot), and - the only case the device waits for - the experts that are on disk only: read
// into a free RAM-tier slot (or pinned staging) and answered with that source for the fetch kernel.
void Glm5Model::fast_service() {
    FastState* F = fast_;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    // on the pool a split's parts share: a later part's routes first - its token is the earlier one of a pipelined
    // window (each part holds the window's next token behind it)
    glmfast::Workers::set_thread_prio(part_);
    const Glm5Geometry& g = g_;
    const int K = g.n_exp_used;
    unsigned int next = 1;
    // Idle (through a prompt, between requests) the thread polls the ring with sleeps instead of spinning: it held one
    // core per GPU at 100% while the server waited (2x V100: 200% CPU idle), a core a 6-core PC's prompt lane and the
    // system then lacked, and the server's stall watchdog could never see a stuck engine as idle.  A decode's routes
    // come ~1 ms apart (two GPUs: half a token between a card's routes), so it spins all through one.  After
    // MAYA_GLM_SERVICE_IDLE_MS (200; 0 = spin always) without a route it polls every 0.1 ms (Windows' timer: 1 ms),
    // after 10x that every 2 ms - the first route after a quiet spell is answered up to one sleep later.  After
    // MAYA_GLM_SERVICE_DEEP_S (60; 0 = never) of quiet - a server nobody is talking to - it sleeps on the idle gate
    // for MAYA_GLM_SERVICE_DEEP_MS (100) at a time, ~10 wakeups a second instead of 500 (a core's worth of timer
    // interrupts a GPU on a quiet machine, issue #685); the thread that reads the engine's input pokes the gate at
    // each line, so the next request's first route finds the thread awake (maya/platform/idle_gate.hpp)
    static const int kIdleMs = [] {
        const char* v = getenv("MAYA_GLM_SERVICE_IDLE_MS");
        return v ? std::max(0, std::atoi(v)) : 200;
    }();
    static const int kDeepS = maya::platform::idle_env("MAYA_GLM_SERVICE_DEEP_S", 60);
    static const int kDeepMs = std::max(1, maya::platform::idle_env("MAYA_GLM_SERVICE_DEEP_MS", 100));
    // the two sleeps' lengths (issue #951): MAYA_GLM_SERVICE_NAP_US (100; Windows 1000) and
    // MAYA_GLM_SERVICE_SLEEP_MS (2) - longer sleeps wake an idle engine less, the first route after a quiet spell
    // waits up to one of them
    static const int kNapUs = maya::platform::idle_sleep_setting(
        getenv("MAYA_GLM_SERVICE_NAP_US"),
#ifdef _WIN32
        1000,
#else
        100,
#endif
        maya::platform::kIdleNapUsMin, maya::platform::kIdleNapUsMax);
    static const int kSleepMs = maya::platform::idle_sleep_setting(
        getenv("MAYA_GLM_SERVICE_SLEEP_MS"), 2, maya::platform::kIdleSleepMsMin, maya::platform::kIdleSleepMsMax);
    maya::platform::IdleGate& gate = maya::platform::idle_gate();
    uint64_t gate_seen = 0;
    auto last_route = std::chrono::steady_clock::now();
    int idle = 0;                        // 0 spinning, 1 short sleeps, 2 long sleeps, 3 the idle gate
    // a batched verify window's layer with two window lanes: its routes held until the layer's last token routed,
    // then answered together (win_cpu_merged; MAYA_GLM_WIN_CPU=0: each token to a lane as its route comes)
    static const bool win_merge = [] {
        const char* v = getenv("MAYA_GLM_WIN_CPU");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const gf::MoeRequest* w_rq[kWinMax];
    gf::CpuAnswer* w_ans[kWinMax];
    unsigned int w_seq[kWinMax];
    int w_n = 0, w_held = 0;   // the held routes with CPU-lane experts; all the held routes
    bool w_link = false;       // the held window goes to the linked helper in one call (MAYA_GLM_LINK_WIN)
    // MAYA_GLM_LINK_WIN=1 (opt-in; a linked helper, MAYA_GLM_EXPERT_HELPER=link): a verify window's routes are held
    // until the layer's last token routed, then its helper experts go to the helper in ONE call over the prompt
    // exchange (the window's rows grouped per expert, each expert read once for all its tokens) instead of one call
    // a token; the experts the helper does not own stay on the CPU lane meanwhile
    static const bool link_win = [] {
        const char* v = getenv("MAYA_GLM_LINK_WIN");
        return v != nullptr && std::atoi(v) != 0;
    }();
    // MAYA_GLM_LINK_MULTI (a linked helper whose program has the window call - GlmExpertHelper::win_cap): a verify
    // window's routes are held until the layer's last token routed, then all the tokens' helper experts go to the
    // helper in ONE call (win_helper_multi) - each token with its own plan on the token path's kernels, so every
    // answer is the call-a-token's bit for bit, and an expert several tokens route is read from RAM once instead of
    // once a token.  auto (the default): both ways are timed on this machine - the time from a layer's first route
    // reaching this thread to its last answer, kMultiBlock layers at a time in turn, kMultiBlocks blocks each, the
    // slowest block of each dropped - and the faster one stays; said once.  1 / 0 force.  The choice moves no bit of
    // any answer.
    static const int multi_env = [] {
        const char* v = getenv("MAYA_GLM_LINK_MULTI");
        if (v == nullptr || v[0] == '\0' || std::string(v) == "auto") return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    constexpr int kMultiBlock = 32, kMultiBlocks = 8, kMultiShapes = 6;
    // (a layer's shape: its first token and the window's end - a whole window's layer, or one staggered group's; each
    // shape is measured and decided for itself, so a window layout that changes meanwhile mixes nothing)
    struct MShape {
        int key = -1, mode = -1, layers = 0;   // mode: -1 measuring, 0 a call a token, 1 one call a layer
        double blk[2][kMultiBlocks] = {};      // each way's blocks, ms
    };
    MShape m_sh[kMultiShapes];
    MShape* m_s = nullptr;                  // the open layer's shape (null: none left - a call a token)
    const int m_mode = multi_env >= 0 ? multi_env : (F->helper.pf_local() ? 1 : -1);   // -1 measured a shape, 0 a call a token, 1 one call a layer
    bool m_cur = m_mode == 1;               // this layer's way (set at its first route)
    bool m_open = false, w_multi = false;   // inside a layer's routes; the held window goes to win_helper_multi
    int m_layer = -1;                       // the open layer
    std::chrono::steady_clock::time_point m_t0{}, m_t1{};   // the layer's first route here; its last route here
    // MAYA_GLM_PROF: each way's layers, and their time from the first route to the last route and from there to the
    // last answer (printed when this thread ends)
    const bool m_prof = getenv("MAYA_GLM_PROF") != nullptr;
    unsigned long long m_pn[2] = {};
    double m_pr[2] = {}, m_pa[2] = {};
    // MAYA_GLM_ROWS_MULTI=1: a batched step's group (MAYA_GLM_GROUP_EXPERTS - its rows are routed as a window's
    // tokens are, win / win_n the row and the group's rows) has its rows' helper experts go to the helper in ONE
    // call a layer, as MAYA_GLM_LINK_MULTI does a window's tokens (win_helper_multi): a row's answer is the
    // call-a-row's bit for bit.  One way, not measured (the call a row is n calls against one).  Off: a call a row.
    static const bool rows_multi = [] {
        const char* v = getenv("MAYA_GLM_ROWS_MULTI");
        return v != nullptr && std::atoi(v) != 0;
    }();
    bool m_rows = false;   // the open layer is a batched group's: one call, not among a window's measured shapes
    unsigned long long r_pn = 0;
    double r_pr = 0.0, r_pa = 0.0;
    const auto multi_open = [&](int first, int end, bool rows) {   // a layer's first route: its shape and its way
        m_open = true;
        m_s = nullptr;
        m_rows = rows;
        m_t0 = std::chrono::steady_clock::now();
        if (rows) {   // (a group's rows would take a window's shape: the first row and the count are both tokens')
            m_cur = true;
            return;
        }
        const int key = first * 64 + end;
        for (auto& sh : m_sh) {
            if (sh.key < 0) sh.key = key;
            if (sh.key == key) { m_s = &sh; break; }
        }
        const int mode = m_mode >= 0 ? m_mode : m_s != nullptr ? m_s->mode : 0;
        m_cur = mode == 1 || (mode < 0 && ((m_s->layers / kMultiBlock) & 1) != 0);
    };
    const auto multi_done = [&] {           // a layer's last answer is out
        if (!m_open) return;
        m_open = false;
        const auto now = std::chrono::steady_clock::now();
        if (m_prof) {
            unsigned long long& n = m_rows ? r_pn : m_pn[m_cur];
            double& r = m_rows ? r_pr : m_pr[m_cur];
            double& a = m_rows ? r_pa : m_pa[m_cur];
            ++n;
            r += std::chrono::duration<double, std::milli>(m_t1 - m_t0).count();
            a += std::chrono::duration<double, std::milli>(now - m_t1).count();
        }
        if (m_rows || m_mode >= 0 || m_s == nullptr || m_s->mode >= 0) return;
        MShape& sh = *m_s;
        const int b = sh.layers / kMultiBlock;
        sh.blk[b & 1][b >> 1] += std::chrono::duration<double, std::milli>(now - m_t0).count();
        if (++sh.layers < 2 * kMultiBlock * kMultiBlocks) return;
        double sum[2] = {}, worst[2] = {};
#pragma unroll
        for (int w = 0; w < 2; ++w)
#pragma unroll
            for (int i = 0; i < kMultiBlocks; ++i) sum[w] += sh.blk[w][i],
                worst[w] = std::max(worst[w], sh.blk[w][i]);
        const double per = (double) (kMultiBlock * (kMultiBlocks - 1));
        const double one = (sum[0] - worst[0]) / per, all = (sum[1] - worst[1]) / per;
        sh.mode = all < one ? 1 : 0;
        std::fprintf(stderr, "glm helper link: a window layer's helper experts measured (tokens %d to %d) - a call a token "
                             "%.3f ms, one call a layer %.3f ms (first route to last answer) -> %s "
                             "(MAYA_GLM_LINK_MULTI=1 / 0 force)\n", sh.key / 64, sh.key % 64 - 1, one, all,
                     sh.mode == 1 ? "one call a layer" : "a call a token");
    };
    const auto win_flush = [&] {
        if (w_n > 0 && w_multi) win_helper_multi(w_rq[0]->layer, w_n, w_rq, w_ans, w_seq);
        else if (w_n > 0 && w_link) win_helper_merged(w_rq[0]->layer, w_n, w_rq, w_ans, w_seq);
        else if (w_n > 0) win_cpu_merged(w_rq[0]->layer, w_n, w_rq, w_ans, w_seq);
        F->processed.fetch_add((uint64_t) w_held, std::memory_order_release);
        w_n = w_held = 0;
        multi_done();
    };
    unsigned int polls = 0;
    const unsigned int ring_n = F->md.ring_n, ring_stride = F->md.ring_stride;   // (fast_setup: the ring's shape)
#if defined(_WIN32) && defined(MAYA_USE_HIP)
    auto last_kick = last_route;
    unsigned int kick_polls = 0;
#endif
    while (!F->quit.load(std::memory_order_relaxed)) {
        if (idle == 3) gate_seen = gate.epoch();   // (before the look at the ring: a poke after it ends the sleep at once)
        gf::MoeRequest* rq = gf::ring_entry(F->ring_h, next, ring_n, ring_stride);
        const unsigned int sq = rq->seq;
        if (sq != next) {
            // an entry AHEAD of us means the device lapped the ring (only non-waiting routes can be lapped: a
            // disk miss parks the device until it is answered) - resync instead of waiting forever
            if ((int) (sq - next) > 0 && ((sq ^ next) & (ring_n - 1u)) == 0u) {
                F->ring_laps.fetch_add(1, std::memory_order_relaxed);
                F->processed.fetch_add((uint64_t) (sq - next), std::memory_order_release);
                next = sq;
            } else {
                F->svc_phase.store(0, std::memory_order_relaxed);
#if defined(_WIN32) && defined(MAYA_USE_HIP)
                // Windows' HIP runtime submits queued launches only when the host waits on the GPU (Linux submits
                // each): a route the main thread queued can sit there while this thread waits for it.  After 1 ms
                // without a route, submit what is queued - cudaStreamQuery does without waiting (not while a graph is
                // being captured on the stream).  Submitting every launch instead (GPU_FLUSH_ON_EXECUTION=1) cost
                // ~31 us a launch on a Radeon 8065S: decode 9.8 instead of 15.2 tokens/s
                if ((++kick_polls & 63u) == 0 || idle != 0) {
                    const auto now = std::chrono::steady_clock::now();
                    if (now - last_route > std::chrono::milliseconds(1) && now - last_kick > std::chrono::milliseconds(1)) {
                        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                        if (cudaStreamIsCapturing(F->cs, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone)
                            (void) cudaStreamQuery(F->cs);
                        (void) (void)0;
                        last_kick = now;
                    }
                }
#endif
                if (idle == 3) {
                    if (gate.sleep(kDeepMs, gate_seen)) {   // the engine was written to: awake, as after a route
                        idle = 0;
                        polls = 0;
                        last_route = std::chrono::steady_clock::now();
                    }
                } else if (idle == 2) {
                    if (kDeepS > 0 && std::chrono::steady_clock::now() - last_route > std::chrono::seconds(kDeepS))
                        idle = 3;
                    else
                        std::this_thread::sleep_for(std::chrono::milliseconds(kSleepMs));
                } else if (idle == 1) {
                    std::this_thread::sleep_for(std::chrono::microseconds(kNapUs));
                    if ((++polls & 255u) == 0 &&
                        std::chrono::steady_clock::now() - last_route > std::chrono::milliseconds(10 * kIdleMs))
                        idle = 2;
                } else {
                    cpu_relax();
                    if (kIdleMs > 0 && (++polls & 4095u) == 0 &&
                        std::chrono::steady_clock::now() - last_route > std::chrono::milliseconds(kIdleMs))
                        idle = 1;
                }
                continue;
            }
        }
        if (kIdleMs > 0) {
            idle = 0;
            last_route = std::chrono::steady_clock::now();
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        F->svc_next.store(next, std::memory_order_relaxed);   // (the stall report's view of this thread)
        F->svc_phase.store(1, std::memory_order_relaxed);
        // MAYA_GLM_PF_CE: this route's prefetch copies first, on the copy engine, then its seq into the flag on the
        // same stream (the flag lands after the experts; the next layer waits for it)
        if (F->pf_ce && rq->error == 0 && rq->pf_n > 0 && rq->layer + 1 < (int) F->layer_rc.size() &&
            F->layer_rc[(size_t) rq->layer + 1] >= 0) {
            const int il1 = rq->layer + 1;
            const auto& R1 = F->rc[(size_t) F->layer_rc[(size_t) il1]];
            const size_t bb = F->L[(size_t) il1].blob;
            for (int q2 = 0; q2 < rq->pf_n && q2 < 8; ++q2) {
                const int rs = F->ram_of[(size_t) il1 * g_.n_expert + rq->pf_ids[q2]];
                if (rs < 0 || rq->pf_ptr[q2] == 0ull) {
                    F->pfce_lost.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                F->pfce_stream->memcpy((void *)rq->pf_ptr[q2],
                                       R1.slot((size_t)rs), bb);
                F->pfce_copies.fetch_add(1, std::memory_order_relaxed);
            }
            unsigned int* sv = F->pfce_seq_h + (sq % gf::kRingSize);
            *sv = sq;
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            F->pfce_stream->memcpy(F->pf_flag_d, sv, sizeof(unsigned int));
            // Windows' HIP runtime holds queued work until the host waits on or queries its stream (docs/AMD_MAYA.md,
            // "Kernel submission"), and nothing else touches this one: without the query the flag never lands and the
            // next layer's moe_pf_wait spins on it ("token N waiting > 10 s" on an RX 7900 XT).  It returns at once;
            // "not ready" is not an error and is not left behind for the next check.
#if defined(MAYA_USE_HIP)
            if (cudaStreamQuery(F->pfce_stream) == cudaErrorNotReady) (void)0;
#endif
        }
        // (the lanes are made at the CPU lane's setup, after this thread started; an EXL3 pack's merged rows with them)
        // A batched rows step's group (MAYA_GLM_GROUP_EXPERTS, win_rows) is held the same way and merged on this part's
        // own pool - the other part works on its own group meanwhile; not with a helper GPU (it answers per route, or
        // in one call a layer: MAYA_GLM_ROWS_MULTI, m_ok below)
        const bool lheld = link_win && rq->win_n > 1 && rq->win_rows == 0 && F->cpu_ans_h != nullptr &&
                           F->helper.pf_cap() >= kWinMax && F->helper.integrated() &&   // (by tier address: the in-place reads)
                           !F->L[(size_t) rq->layer].exl3 &&
                           F->helper.pf_pair_ok(F->L[(size_t) rq->layer].gu_type, F->L[(size_t) rq->layer].d_type) &&
                           !F->helper_failed.load(std::memory_order_acquire);
        // the window call's layers (above): a window of several tokens, native experts, the helper's program has the
        // call - and (MAYA_GLM_ROWS_MULTI) a batched group's rows, each with its own plan.  A layer keeps one way
        // from its first route to its last answer
        const bool m_ok = !lheld && rq->win_n > 1 &&
                          (rq->win_rows != 0 ? rows_multi : m_mode != 0 || m_prof) && F->cpu_ans_h != nullptr &&
                          F->helper.win_cap() >= kWinMax && !F->L[(size_t) rq->layer].exl3 &&
                          !F->helper_failed.load(std::memory_order_acquire);
        if (m_open && w_held == 0 && rq->layer != m_layer) m_open = false;   // (a layer that never ended: not measured)
        if (m_ok && !m_open && rq->win_n - rq->win >= 2) {   // (two tokens or more)
            multi_open(rq->win, rq->win_n, rq->win_rows != 0);
            m_layer = rq->layer;
        }
        const bool mheld = (m_ok && m_open && m_cur) || (w_held > 0 && w_multi);   // (a layer begun held ends held)
        const bool m_last = m_open && rq->win >= rq->win_n - 1;   // (a call a token: the layer ends at this route)
        if (m_last) m_t1 = std::chrono::steady_clock::now();
        static const bool win_cpu_merge_1s = [] {
            const char* v = getenv("MAYA_GLM_WIN_CPU_MERGE");
            return v != nullptr && std::atoi(v) != 0;
        }();
        const bool held = lheld || mheld ||
                          (win_merge && rq->win_n > 0 && F->cpu_ans_h != nullptr && !F->cpu_win.dn.empty() &&
                           (!exl3_ || !F->cpu_win.x3.empty()) &&
                           (rq->win_rows != 0 || win_cpu_merge_1s
                                ? F->cpu_pool != nullptr && F->helper.device() < 0
                                : F->win_lane[0] != nullptr && F->win_lane[1] != nullptr));
        if (held && w_held == 0) w_link = lheld, w_multi = mheld;
        if (rq->error != 0) {
            if (held) {   // a window token's invalid route: nothing to compute, but it may be the layer's last
                ++w_held;
                if (rq->win >= rq->win_n - 1 || w_held >= kWinMax) win_flush();
            } else {
                F->processed.fetch_add(1, std::memory_order_release);
                if (m_last) multi_done();
            }
            ++next;
            continue;
        }
        {
            std::lock_guard<std::mutex> lk(F->mu);
            const int il = rq->layer;
            const unsigned int miss = rq->miss_mask, fetch = rq->fetch_mask, promo = rq->promo_mask;
            const unsigned int cpu = rq->cpu_mask;   // the CPU lane's experts: not in VRAM, computed below
            const unsigned int skip = rq->skip_mask;   // DISK SKIP: left out of this token (neither hit nor read)
            if (skip != 0u) F->disk_skips.fetch_add((uint64_t) glmfast::popcount32(skip), std::memory_order_relaxed);
            // a provisional route (gf::ProvLog: a pipelined window's token past its first) - pad_ = (serial << 4) | t:
            // its bookkeeping waits for the window's keep.  A route that is not of the pending window applies it first
            const unsigned int ptag = (unsigned int) rq->pad_;
            const int pt = (int) (ptag & 15u);
            const unsigned int pser = ptag >> 4;
            if (!F->prov_pend.empty() && (pt == 0 || pser != F->prov_pend_ser)) fast_prov_resolve(true);
            auto& P = F->lp[(size_t) il];
            auto& R = F->rc[(size_t) F->layer_rc[(size_t) il]];
            ++F->clock;
            int ids[8];
            for (int i = 0; i < K; ++i) ids[i] = rq->ids[i];
            if (glmfast::route_dumping()) glmfast::route_dump(il, K, ids, rq->w);   // --dump-routing
            // MAYA_GLM_ROUTE_LOG=<prefix>: "layer e0 .. e7 tier-mask" per route into <prefix>.<device> (cache studies)
            // - the tier masks are fetch, miss and cpu (bits over e0..e7), then " | n0 .. n15": the near misses, the
            //   route's next ranks after the top k, best first
            static const char* rlog = getenv("MAYA_GLM_ROUTE_LOG");
            if (rlog != nullptr) {
                static thread_local FILE* rf = std::fopen((std::string(rlog) + "." + std::to_string(dev_)).c_str(), "w");
                if (rf != nullptr) {
                    std::fprintf(rf, "%d", il);
                    for (int i = 0; i < K; ++i) std::fprintf(rf, " %d", ids[i]);
                    std::fprintf(rf, " %u %u %u |", fetch, miss, cpu);
                    for (int i = 0; i < 16 && rq->near_ids[i] >= 0; ++i) std::fprintf(rf, " %d", (int) rq->near_ids[i]);
                    std::fputc('\n', rf);
                }
            }
            // its bookkeeping (fast_book), or - a provisional route - kept for its window's commit
            ProvRoute rr;
            rr.t = pt;
            rr.il = il;
            for (int i = 0; i < K; ++i) {
                rr.ids[i] = ids[i];
                rr.promo_ptr[i] = rq->promo_ptr[i];
            }
            rr.miss = miss, rr.fetch = fetch, rr.cpu = cpu, rr.skip = skip, rr.promo = promo;
            rr.pf_n = rq->pf_n;
            for (int q2 = 0; q2 < rr.pf_n && q2 < 8; ++q2) {
                rr.pf_ids[q2] = rq->pf_ids[q2];
                rr.pf_ptr[q2] = rq->pf_ptr[q2];
            }
            rr.clock = F->clock;
            uint64_t nh = 0;
            if (pt > 0) {
                F->prov_pend.push_back(rr);
                F->prov_pend_ser = pser;
                for (int i = 0; i < K; ++i) nh += (((miss | fetch | cpu | skip) >> i) & 1u) == 0;
            } else {
                nh = fast_book(rr);
            }
            F->hits.fetch_add(nh, std::memory_order_relaxed);
            {
                // prediction quality: how many of this route's experts (and of its non-resident ones) the previous
                // layer's prediction named
                const auto& pv = F->pred_of[(size_t) il];
                if (pv[0] >= 0) {
                    uint64_t ov = 0, mh = 0;
                    for (int i = 0; i < K; ++i) {
                        bool in = false;
                        for (int q2 = 0; q2 < K; ++q2) in |= pv[(size_t) q2] == ids[i];
                        ov += in;
                        if ((((fetch | miss) >> i) & 1u) && in) ++mh;
                    }
                    F->pred_n.fetch_add(1, std::memory_order_relaxed);
                    F->pred_overlap.fetch_add(ov, std::memory_order_relaxed);
                    F->pred_miss.fetch_add((uint64_t) glmfast::popcount32((unsigned) (fetch | miss)), std::memory_order_relaxed);
                    F->pred_miss_hit.fetch_add(mh, std::memory_order_relaxed);
                }
                if (il + 1 < (int) F->pred_of.size())
                    for (int i = 0; i < K; ++i) F->pred_of[(size_t) il + 1][(size_t) i] = rq->pred[i];
            }
            F->ram_hits.fetch_add((uint64_t) glmfast::popcount32((unsigned) (fetch)), std::memory_order_relaxed);
            F->misses.fetch_add((uint64_t) glmfast::popcount32((unsigned) (fetch | miss | cpu)), std::memory_order_relaxed);
            // (a provisional route reads nothing ahead: what the lookahead reads stays in the RAM tier)
            if (F->n_ahead > 0 && pt == 0) fast_ahead_route(il, ids, miss, rq->ahead);
            if (miss != 0) {
                // ---- disk only: read each into a free RAM slot (it stays there unless it was promoted) or staging;
                //      one the LOOKAHEAD already read (or is reading) is answered from its RAM slot
                const auto t0 = std::chrono::steady_clock::now();
                const int cls = F->layer_rc[(size_t) il];
                int nm = 0, mi[8], nr = 0, rd[8], nw = 0, wt[8], ns = 0, sl[8];
                uint64_t stv[8];
                uint8_t* dst[8];
                for (int i = 0; i < K; ++i)
                    if ((miss >> i) & 1u) mi[nm++] = i;
                for (int m = 0; m < nm; ++m) {
                    const int key = il * g.n_expert + ids[mi[m]];
                    int rs = F->ram_of[(size_t) key];
                    if (rs >= 0 && (R.st[(size_t) rs] == FastState::kRLoad || R.st[(size_t) rs] == FastState::kRNew)) {
                        dst[m] = R.slot((size_t) rs);
                        if (R.st[(size_t) rs] == FastState::kRLoad) {
                            auto& ld = F->rload[(size_t) cls][(size_t) rs];
                            uint64_t v = ld.load(std::memory_order_acquire);
                            if ((v & 3u) == 0u && ld.compare_exchange_strong(v, v | 1u, std::memory_order_acq_rel)) {
                                rd[nr++] = m;   // still queued: read it here (the reader skips it)
                                sl[ns] = rs;
                                stv[ns++] = (v & ~(uint64_t) 3u) | 2u;
                                ++F->ah_stolen;
                            } else if ((v & 3u) != 2u) {
                                wt[nw++] = rs;   // a reader has it in hand
                            }
                            ++F->ah_used;
                        }
                        if (pt > 0) {
                            // (a provisional route leaves the RAM tier's state as it is: the read lands either way)
                        } else if ((promo >> mi[m]) & 1u) {   // promoted: a pure staging use, freed at the boundary
                            R.st[(size_t) rs] = FastState::kRRelease;
                            R.key[(size_t) rs] = -1;
                            F->ram_of[(size_t) key] = -1;
                        } else {
                            R.st[(size_t) rs] = FastState::kRNew;
                        }
                        continue;
                    }
                    // Demoted at the last boundary: its RAM copy is still landing (kRDemote until the next boundary makes
                    // it live), so the table has no entry for it - but its bytes are still in the VRAM slot the copy
                    // reads (kDraining until that boundary: nothing writes it), not a disk read away.  The fetch takes
                    // them from there (glmfast::drain_reads_vram): the same bytes, and no wait on the copy stream - on
                    // Windows that copy did not run while the device spun on this route's answer (#860).  Otherwise,
                    // or MAYA_GLM_DRAIN_WAIT=1 (A/B): wait for that drain's event and serve it from the RAM slot.  (The
                    // boundary runs only once this thread has caught up, so F->draining is not being edited here.)  A
                    // route that promotes it leaves a duplicate that the tier clean-up frees.
                    if (rs >= 0 && R.st[(size_t) rs] == FastState::kRDemote && R.key[(size_t) rs] == key) {
                        const int di = glmfast::drain_of(F->draining, cls, rs, key);
                        if (di >= 0) {
                            static const bool drain_wait = maya::platform::env_switch("MAYA_GLM_DRAIN_WAIT");
                            const auto& d = F->draining[(size_t) di];
                            if (!drain_wait && d.vslot >= 0 && d.vslot < P.n &&
                                glmfast::drain_reads_vram(d.il, il, P.st[(size_t) d.vslot], FastState::kDraining)) {
                                dst[m] = P.slot_ptr(d.vslot);
                                F->drain_vram.fetch_add(1, std::memory_order_relaxed);
                            } else {
                                F->svc_phase.store(4, std::memory_order_relaxed);   // (#860: the stall line's phase)
                                d.ev->wait_and_throw();
                                F->svc_phase.store(1, std::memory_order_relaxed);
                                dst[m] = R.slot((size_t) rs);
                            }
                            continue;
                        }
                    }
                    rd[nr++] = m;
                    rs = -1;
                    // (a provisional route reads into staging: a RAM slot it filled would outlive a cancelled token)
                    for (int s2 = 0; s2 < R.n && pt == 0; ++s2)
                        if (R.st[(size_t) s2] == FastState::kRFree) {
                            rs = s2;
                            break;
                        }
                    if (rs >= 0) {
                        R.key[(size_t) rs] = key;
                        R.tick[(size_t) rs] = F->clock;
                        R.st[(size_t) rs] = ((promo >> mi[m]) & 1u) ? FastState::kRRelease : FastState::kRNew;
                        F->ram_of[(size_t) key] = ((promo >> mi[m]) & 1u) ? -1 : rs;
                        dst[m] = R.slot((size_t) rs);
                        if ((promo >> mi[m]) & 1u) R.key[(size_t) rs] = -1;   // a pure staging use: freed at the boundary
                    } else {
                        dst[m] = F->stage[(size_t) m];
                    }
                }
                // each part in chunks across the workers: the O_DIRECT bounce copy of a whole part was ~0.4 ms of the
                // wait (Mercury: 3.6 -> 3.1 ms a disk wait at 8 chunks; MAYA_GLM_READ_CHUNKS overrides - a Windows
                // laptop on an Intel RST RAID read 15% faster with 4, #67 - and setup's calibration tries 4 and 2)
                static const int rch_env = [] {
                    const char* v = getenv("MAYA_GLM_READ_CHUNKS");
                    return std::max(1, std::min(16, v ? std::atoi(v) : 8));
                }();
                const int rch = F->read_chunks > 0 ? F->read_chunks : rch_env;
                const auto wait_ahead = [&] {   // the lookahead's reads in flight for this route land outside its jobs
                    const auto tw = std::chrono::steady_clock::now();
                    F->svc_phase.store(3, std::memory_order_relaxed);   // (#860: the stall line's phase)
#pragma unroll
                    for (int i = 0; i < nw; ++i)
                        while ((F->rload[(size_t) cls][(size_t) wt[i]].load(std::memory_order_acquire) & 3u) != 2u)
                            cpu_relax();
                    F->svc_phase.store(1, std::memory_order_relaxed);
                    F->ah_waited += (uint64_t) nw;
                    F->ah_wait_us.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                                std::chrono::steady_clock::now() - tw).count(),
                                            std::memory_order_relaxed);
                };
                // MAYA_GLM_STREAM_FETCH (on; =0 off - zephel01/Abyss d626d96, mw00 #570): the answer goes out BEFORE
                // the reads, each read job sets its chunk's bit of ready[] once the chunk is in the slot, and the
                // device's fetch copies the chunks as they land - the PCIe pull runs behind the SSD read instead of
                // after it.  The same bytes reach the same slots (the output is unchanged).  GGUF packs only (EXL3's
                // chunks are laid out differently), and at most 10 chunks a part (32 bits a ready word).
                static const bool stream_env = [] {
                    const char* v = getenv("MAYA_GLM_STREAM_FETCH");
                    return v == nullptr || std::atoi(v) != 0;
                }();
                const bool stream = stream_env && nr > 0 && 3 * rch <= 32 && pack_layers_[(size_t) il].x_cb < 0;
                gf::MoeResponse* Rp = F->resp_h;
                if (stream) {
                    static bool said = false;
                    if (!said) {
                        said = true;
                        std::fprintf(stderr, "glm fast: CUDA%d disk misses stream to the GPU behind their reads "
                                     "(%d chunks a part; MAYA_GLM_STREAM_FETCH=0 turns it off)\n", dev_, rch);
                    }
                    if (nw > 0) wait_ahead();
                    const auto& Lys = F->L[(size_t) il];
                    Rp->ptr_mask = 0;
                    Rp->n_upd = 0;
                    Rp->cpu = 0;
                    Rp->stream_mask = 0;
                    Rp->s_gu = (unsigned long long) Lys.gu_bytes;
                    Rp->s_dn = (unsigned long long) Lys.dn_bytes;
                    Rp->s_chunks = rch;
                    for (int m = 0; m < nm; ++m) {
                        Rp->ptr[mi[m]] = (unsigned long long) dst[m];
                        Rp->ptr_mask |= 1u << mi[m];
                        Rp->ready[mi[m]] = 0xffffffffu;   // (landed already)
                    }
                    for (int r2 = 0; r2 < nr; ++r2) {
                        Rp->ready[mi[rd[r2]]] = 0u;
                        Rp->stream_mask |= 1u << mi[rd[r2]];
                    }
                    std::atomic_thread_fence(std::memory_order_release);
                    Rp->seq = next;
                }
                F->workers->run(nr * 3 * rch, [&](int job) {
                    const int m = rd[job / (3 * rch)], part = job % (3 * rch);
                    fast_read_part(il, ids[mi[m]], part / rch, dst[m], part % rch, rch);
                    if (stream) {   // the chunk is in the slot: its bit tells the fetch kernel
                        // (the .cu files build as C++17: no std::atomic_ref - a lock-free atomic over the same word)
                        static_assert(sizeof(std::atomic<unsigned int>) == sizeof(unsigned int) &&
                                      std::atomic<unsigned int>::is_always_lock_free, "ready word");
                        std::atomic_thread_fence(std::memory_order_release);
                        reinterpret_cast<std::atomic<unsigned int>*>(&Rp->ready[mi[m]])
                            ->fetch_or(1u << part, std::memory_order_release);
                    }
                });
                for (int i = 0; i < ns; ++i) F->rload[(size_t) cls][(size_t) sl[i]].store(stv[i], std::memory_order_release);
                if (!stream) {
                    if (nw > 0) wait_ahead();
                    Rp->ptr_mask = 0;
                    Rp->n_upd = 0;
                    Rp->cpu = 0;
                    Rp->stream_mask = 0;
                    for (int m = 0; m < nm; ++m) {
                        Rp->ptr[mi[m]] = (unsigned long long) dst[m];
                        Rp->ptr_mask |= 1u << mi[m];
                    }
                    std::atomic_thread_fence(std::memory_order_release);
                    Rp->seq = next;
                }
                const uint64_t us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - t0).count();
                F->disk_reads.fetch_add((uint64_t) nr, std::memory_order_relaxed);   // read here (not ahead)
                for (int r2 = 0; r2 < nr; ++r2) ++F->diag_disk[F->left[(size_t) il * g.n_expert + ids[mi[rd[r2]]]] & 7];
                F->disk_us.fetch_add(us, std::memory_order_relaxed);
                F->miss_us.fetch_add(us, std::memory_order_relaxed);
                F->miss_layers.fetch_add(1, std::memory_order_relaxed);
                static const bool trace = getenv("MAYA_GLM_SVC_TRACE") != nullptr;
                if (trace)
                    std::fprintf(stderr, "svc CUDA%d seq %u layer %d disk %d %.2f ms\n", dev_, next, il, nm,
                                 (double) us / 1000.0);
            }
        }
        // ---- the CPU LANE: this route's host experts from their RAM-tier blobs (they stay in RAM until the next
        //      boundary: the device waits for this answer before its down combine, so the token cannot end first)
        if (held) {
            if (rq->cpu_mask != 0u) {
                w_rq[w_n] = rq;
                w_ans[w_n] = rq->win > 0 && rq->win < 16 && F->win.ans_h[rq->win] != nullptr ? F->win.ans_h[rq->win]
                                                                                            : F->cpu_ans_h;
                w_seq[w_n++] = next;
            }
            ++w_held;
            if (rq->win >= rq->win_n - 1 || w_held >= kWinMax) win_flush();
            ++next;
            continue;
        }
        if (rq->cpu_mask != 0u && F->cpu_ans_h != nullptr) {
            F->svc_phase.store(2, std::memory_order_relaxed);
            const auto t0 = std::chrono::steady_clock::now();
            const unsigned int cm = rq->cpu_mask;
            int ne = 0;
            const uint8_t* blob[8];
            float w[8];
            int hn = 0, helper_keys[8];
            float helper_w[8];
            for (int i = 0; i < g.n_exp_used; ++i)
                if ((cm >> i) & 1u) {
                    const int key = rq->layer * g.n_expert + rq->ids[i];
                    if (F->helper.owns(key)) {
                        helper_keys[hn] = key;
                        helper_w[hn++] = rq->w[i];
                    } else {
                        blob[ne] = (const uint8_t*) rq->cpu_src[i];
                        w[ne++] = rq->w[i];
                    }
                }
            // a verify window's token answers into its own slot (the device waits for them at the layer's end)
            gf::CpuAnswer* ans = F->cpu_ans_h;
            if (rq->win > 0 && rq->win < 16 && F->win.ans_h[rq->win] != nullptr) ans = F->win.ans_h[rq->win];
            if (F->helper.device() >= 0) {
                const auto& ly = F->L[(size_t) rq->layer];
                std::fill_n(ans->part, g.n_embd, 0.0f);
                if (F->helper_overlap) {
                    // MAYA_GLM_HELPER_OVERLAP: the helper's call is queued first - its result copies straight into
                    // ans->part (mapped pinned memory), which nothing else touches until the wait - then the CPU lane
                    // computes its experts into its own buffer, then the wait, then the one add per value the serial
                    // order makes too (helper + CPU lane: the same bits).  The wait comes before this route's answer is
                    // posted, so no call is pending at the next route nor at the boundary's helper swaps.
                    bool queued = false;
                    if (!F->helper_failed.load(std::memory_order_acquire) && hn > 0) {
                        queued = ly.exl3 ? F->helper.enqueue_exl3(ly.xl, g.swiglu_exp, hn, helper_keys, helper_w, rq->x,
                                                                  ans->part, F->helper_error)
                                         : F->helper.enqueue(ly.gu_type, ly.d_type, ly.down_off, g.swiglu_exp, hn,
                                                             helper_keys, helper_w, rq->x, ans->part, F->helper_error);
                        if (!queued) {   // (as the serial path's failure: no helper part, the CPU lane's still added)
                            std::fill_n(ans->part, g.n_embd, 0.0f);
                            F->helper_failed.store(true, std::memory_order_release);
                        }
                    }
                    float cpu_part[gf::kMaxEmbd];
                    uint64_t lane_us = 0;
                    if (ne > 0) {
                        const auto cpu_t0 = std::chrono::steady_clock::now();
                        fast_cpu_experts(rq->layer, ne, blob, w, rq->x, cpu_part);
                        lane_us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                      std::chrono::steady_clock::now() - cpu_t0).count();
                        F->cpu_experts.fetch_add((uint64_t) ne, std::memory_order_relaxed);
                        F->cpu_routes.fetch_add(1, std::memory_order_relaxed);
                        F->cpu_us.fetch_add(lane_us, std::memory_order_relaxed);
                    }
                    if (queued) {
                        const auto w0 = std::chrono::steady_clock::now();
                        if (!F->helper.wait(F->helper_error)) {
                            // Retire the request so the main GPU can finish and report the error, not spin forever.
                            std::fill_n(ans->part, g.n_embd, 0.0f);
                            F->helper_failed.store(true, std::memory_order_release);
                        } else if (ne > 0) {
                            const double gpu_ms = F->helper.last_gpu_ms();
                            if (gpu_ms >= 0.0)
                                F->helper_ovl_saved_us.fetch_add(std::min<uint64_t>(lane_us, (uint64_t) (gpu_ms * 1000.0)),
                                                                 std::memory_order_relaxed);
                        }
                        if (ne > 0) {
                            F->helper_ovl_routes.fetch_add(1, std::memory_order_relaxed);
                            F->helper_ovl_cpu_us.fetch_add(lane_us, std::memory_order_relaxed);
                            F->helper_ovl_wait_us.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                                                std::chrono::steady_clock::now() - w0).count(),
                                                            std::memory_order_relaxed);
                        }
                    }
                    if (ne > 0)
                        for (int j = 0; j < g.n_embd; ++j) ans->part[j] += cpu_part[j];
                } else {
                    if (F->helper_failed.load(std::memory_order_acquire) || (hn > 0 &&
                        !(ly.exl3 ? F->helper.compute_exl3(ly.xl, g.swiglu_exp, hn, helper_keys, helper_w, rq->x, ans->part,
                                                           F->helper_error)
                                  : F->helper.compute(ly.gu_type, ly.d_type, ly.down_off, g.swiglu_exp, hn, helper_keys,
                                                      helper_w, rq->x, ans->part, F->helper_error)))) {
                        // Retire the request so the main GPU can finish and report the error, not spin forever.
                        std::fill_n(ans->part, g.n_embd, 0.0f);
                        F->helper_failed.store(true, std::memory_order_release);
                    }
                    // Quantize on the CPU only when this route actually has CPU fallback.
                    if (ne > 0) {
                        const auto cpu_t0 = std::chrono::steady_clock::now();
                        float cpu_part[gf::kMaxEmbd];
                        fast_cpu_experts(rq->layer, ne, blob, w, rq->x, cpu_part);
                        for (int j = 0; j < g.n_embd; ++j) ans->part[j] += cpu_part[j];
                        F->cpu_experts.fetch_add((uint64_t) ne, std::memory_order_relaxed);
                        F->cpu_routes.fetch_add(1, std::memory_order_relaxed);
                        F->cpu_us.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                               std::chrono::steady_clock::now() - cpu_t0).count(), std::memory_order_relaxed);
                    }
                }
                F->helper_experts.fetch_add((uint64_t) hn, std::memory_order_relaxed);
                F->helper_routes.fetch_add(hn > 0, std::memory_order_relaxed);
                F->helper_us.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                          std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_release);
                ans->seq = next;
            } else if (rq->win_n > 0 && F->win_lane[0] != nullptr && F->win_lane[1] != nullptr) {
                // a batched window's token: its lane (token t on lane t % 2) answers it while this thread takes the
                // next token's route (the ring entry, rq->x with it, stays until the device has the answer)
                FastState::WinLane::Job j;
                j.il = rq->layer;
                j.ne = ne;
                for (int i = 0; i < ne; ++i) j.blob[i] = blob[i], j.w[i] = w[i];
                j.x = rq->x;
                j.ans = ans;
                j.seq = next;
                F->win_lane[rq->win & 1]->push(j);
            } else {
                fast_cpu_experts(rq->layer, ne, blob, w, rq->x, ans->part);
                std::atomic_thread_fence(std::memory_order_release);
                ans->seq = next;
                F->cpu_experts.fetch_add((uint64_t) ne, std::memory_order_relaxed);
                F->cpu_routes.fetch_add(1, std::memory_order_relaxed);
                F->cpu_us.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - t0).count(),
                                    std::memory_order_relaxed);
            }
        }
        F->processed.fetch_add(1, std::memory_order_release);
        if (m_last) multi_done();
        ++next;
    }
    if (m_prof && m_pn[0] + m_pn[1] > 0)
        for (int w = 0; w < 2; ++w)
            if (m_pn[w] > 0)
                std::fprintf(stderr, "glm helper link prof: %llu window layers with %s - first route to last route %.3f "
                                     "ms, last route to last answer %.3f ms a layer (this thread's clock)\n", m_pn[w],
                             w == 1 ? "one call a layer" : "a call a token", m_pr[w] / (double) m_pn[w],
                             m_pa[w] / (double) m_pn[w]);
    if (m_prof && r_pn > 0)
        std::fprintf(stderr, "glm helper link prof: %llu batched layers with one call a layer (MAYA_GLM_ROWS_MULTI) - "
                             "first route to last route %.3f ms, last route to last answer %.3f ms a layer (this "
                             "thread's clock)\n",
                     r_pn, r_pr / (double) r_pn, r_pa / (double) r_pn);
}

// a whole EXL3 expert into its blob: the nine pieces sorted by file offset, those less than 64 KB apart read as one
// range through a bounce buffer (the 3.05 bpw files keep an expert's three trellises together and its scales elsewhere:
// two reads instead of nine; files that keep the whole expert together: one)
void Glm5Model::fast_read_expert_x3(int il, int e, uint8_t* blob) {
    const auto& Ly = fast_->L[(size_t) il];
    const auto& nl = pack_layers_[(size_t) il];
    struct Piece {
        int sh;
        uint64_t off;
        size_t len;
        uint8_t* dst;
    } p[9];
    for (int r = 0; r < 3; ++r) {
        uint8_t* at = blob + (r == 0 ? 0 : r == 1 ? Ly.gu_bytes : Ly.down_off);
        for (int j = 0; j < 3; ++j) {
            const size_t i = (size_t) e * 9 + (size_t) r * 3 + (size_t) j;
            p[r * 3 + j] = Piece{nl.x_shard[i], nl.x_off[i], nl.x_piece(r, j), at};
            at += nl.x_piece(r, j);
        }
    }
    std::sort(p, p + 9, [](const Piece& a, const Piece& b) { return std::make_pair(a.sh, a.off) < std::make_pair(b.sh, b.off); });
    static thread_local std::vector<uint8_t> bounce;
    for (int a = 0; a < 9;) {
        int b = a + 1;
        uint64_t end = p[a].off + p[a].len;
        while (b < 9 && p[b].sh == p[a].sh && p[b].off <= end + (64u << 10)) {
            end = std::max<uint64_t>(end, p[b].off + p[b].len);
            ++b;
        }
        const Shard& sh = pack_shards_[(size_t) p[a].sh];
        if (b == a + 1) {
            read_slice(sh, p[a].off, p[a].len, p[a].dst);
        } else {
            bounce.resize((size_t) (end - p[a].off));
            read_slice(sh, p[a].off, (size_t) (end - p[a].off), bounce.data());
            for (int k = a; k < b; ++k) std::memcpy(p[k].dst, bounce.data() + (p[k].off - p[a].off), p[k].len);
        }
        a = b;
    }
}

// one part (0 gate, 1 up, 2 down) of expert e of layer il - or its chunk-th of n_chunks equal pieces - from the shards
// into its place in the blob at `blob`
void Glm5Model::fast_read_part(int il, int e, int role, uint8_t* blob, int chunk, int n_chunks) {
    const auto& Ly = fast_->L[(size_t) il];
    const auto& nl = pack_layers_[(size_t) il];
    if (nl.x_cb >= 0) {
        // EXL3: the part's three pieces (trellis, suh, svh) from wherever the safetensors keep them; the chunks split
        // the trellis, the scales come with the first
        size_t at = role == 0 ? 0 : role == 1 ? Ly.gu_bytes : Ly.down_off;
        for (int j = 0; j < 3; ++j) {
            const size_t i = (size_t) e * 9 + (size_t) role * 3 + (size_t) j;
            const size_t len = nl.x_piece(role, j);
            const Shard& xs = pack_shards_[(size_t) nl.x_shard[i]];
            if (j == 0) {
                const size_t piece = ((len + (size_t) n_chunks - 1) / (size_t) n_chunks + 4095) & ~(size_t) 4095;
                const size_t c0 = std::min(len, (size_t) chunk * piece), c1 = std::min(len, c0 + piece);
                if (c1 > c0) read_slice(xs, nl.x_off[i] + c0, c1 - c0, blob + at + c0);
            } else if (chunk == 0) {
                read_slice(xs, nl.x_off[i], len, blob + at);
            }
            at += len;
        }
        return;
    }
    const Shard& sh = pack_shards_[(size_t) (role == 0 ? nl.gate_shard : role == 1 ? nl.up_shard : nl.down_shard)];
    const uint64_t off = role == 0   ? nl.gate_off + (uint64_t) e * Ly.gu_bytes
                         : role == 1 ? nl.up_off + (uint64_t) e * Ly.gu_bytes
                                     : nl.down_off + (uint64_t) e * Ly.dn_bytes;
    const size_t len = role == 2 ? Ly.dn_bytes : Ly.gu_bytes;
    const size_t piece = ((len + (size_t) n_chunks - 1) / (size_t) n_chunks + 4095) & ~(size_t) 4095;
    const size_t c0 = std::min(len, (size_t) chunk * piece), c1 = std::min(len, c0 + piece);
    if (c1 > c0 && !glmtier::read_split(fast_->tier.get(), il, blob, (role == 0 ? 0 : role == 1 ? Ly.gu_bytes : 2 * Ly.gu_bytes) + c0, c1 - c0, [&](uint8_t* b) { read_slice(sh, off + c0, c1 - c0, b); }))   // glm-dsa B8.4
        read_slice(sh, off + c0, c1 - c0, blob + (role == 0 ? 0 : role == 1 ? Ly.gu_bytes : 2 * Ly.gu_bytes) + c0);
}

// ---- LOOKAHEAD, for the route of layer il (service thread, F->mu held): score the predictions made for this layer
//      d+1 layers earlier, keep this route's predictions for the layers after it, and queue a read of every
//      predicted expert that is on disk only (VRAM and RAM tiers both lack it) into a free RAM slot.  The slot is
//      kRLoad until it lands; the layer's own route then finds it through ram_of (the device still calls it a disk
//      miss: rtab learns of it at the next boundary).
void Glm5Model::fast_ahead_route(int il, const int* ids, unsigned int miss, const short (*ahead)[8]) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const int K = g.n_exp_used;
    ++F->ah_routes;
    auto& pr = F->ah_pred[(size_t) il];
    bool cov[8] = {false, false, false, false, false, false, false, false};
    for (int d = 0; d < F->n_ahead; ++d) {
        if (pr[(size_t) d][0] < 0) continue;
        ++F->ah_npred[d];
        for (int i = 0; i < K; ++i) {
            bool in = false;
            for (int q = 0; q < 8; ++q) in |= pr[(size_t) d][(size_t) q] == ids[i];
            F->ah_ov[d] += in;
            if (in && ((miss >> i) & 1u)) {
                ++F->ah_disk_cov[d];
                cov[i] = true;
            }
        }
        pr[(size_t) d].fill(-1);
    }
    for (int i = 0; i < K; ++i)
        if ((miss >> i) & 1u) {
            ++F->ah_disk;
            F->ah_disk_any += cov[i];
        }
    for (int d = 0; d < F->n_ahead; ++d) {
        const int la = il + 1 + d;
        if (ahead[d][0] < 0 || la >= (int) F->ah_pred.size()) continue;
        for (int i = 0; i < 8; ++i) F->ah_pred[(size_t) la][(size_t) d][(size_t) i] = ahead[d][i];
    }
    if (!F->ahead_read) return;
    constexpr int kMaxInflight = 4;
    bool queued = false;
    for (int d = 0; d < F->n_ahead; ++d) {   // the nearest layer first: its reads are the most urgent
        const int la = il + 1 + d;
        if (ahead[d][0] < 0 || la >= (int) F->layer_rc.size() || F->layer_rc[(size_t) la] < 0) continue;
        const int cls = F->layer_rc[(size_t) la];
        auto& R = F->rc[(size_t) cls];
        // (with DISK SKIP only the ranks a route would wait for: the lower ones are left out when not held)
        for (int i = 0; i < std::min(K, F->disk_skip_from); ++i) {
            const int e = ahead[d][i];
            if (e < 0) continue;
            const int key = la * g.n_expert + e;
            if (F->slot_of[(size_t) key] >= 0 || F->ram_of[(size_t) key] >= 0) continue;
            if (F->ah_inflight.load(std::memory_order_relaxed) >= kMaxInflight) {
                ++F->ah_full;
                continue;
            }
            int rs = -1;
            for (int s = 0; s < R.n; ++s)
                if (R.st[(size_t) s] == FastState::kRFree) {
                    rs = s;
                    break;
                }
            if (rs < 0) {
                ++F->ah_nofree;
                continue;
            }
            R.key[(size_t) rs] = key;
            R.st[(size_t) rs] = FastState::kRLoad;
            F->ram_of[(size_t) key] = rs;
            const uint64_t tag = ++F->ah_tag;
            F->rload[(size_t) cls][(size_t) rs].store(tag << 2, std::memory_order_release);
            F->ah_inflight.fetch_add(1, std::memory_order_relaxed);
            ++F->ah_issued;
            {
                std::lock_guard<std::mutex> lk(F->ah_mu);
                F->ah_q.push_back(FastState::AheadJob{cls, rs, la, e, tag});
            }
            queued = true;
        }
    }
    if (queued) F->ah_cv.notify_all();
}

// the LOOKAHEAD reader threads: one queued expert at a time into the RAM slot the service thread claimed for it - unless
// the route got there first and read it itself (the tag's phase moved on), or the slot was reused under a newer tag
void Glm5Model::fast_ahead_reader() {
    FastState* F = fast_;
    for (;;) {
        FastState::AheadJob j;
        {
            std::unique_lock<std::mutex> lk(F->ah_mu);
            F->ah_cv.wait(lk, [&] { return F->ah_quit || !F->ah_q.empty(); });
            if (F->ah_quit) return;
            j = F->ah_q.front();
            F->ah_q.erase(F->ah_q.begin());
        }
        auto& ld = F->rload[(size_t) j.rclass][(size_t) j.rslot];
        uint64_t want = j.tag << 2;
        if (ld.compare_exchange_strong(want, (j.tag << 2) | 1u, std::memory_order_acq_rel)) {
            uint8_t* blob = F->rc[(size_t) j.rclass].slot((size_t) j.rslot);
            for (int role = 0; role < 3; ++role) fast_read_part(j.il, j.e, role, blob);
            ld.store((j.tag << 2) | 2u, std::memory_order_release);
        }
        F->ah_inflight.fetch_sub(1, std::memory_order_relaxed);
    }
}

// ---------------------------------------------------------------- between tokens
//
// Every device idle, the service thread caught up: (1) RAM slots of promoted experts free up, disk reads of the
// last token become RAM residents; (2) demotions that landed make their RAM copy live and their VRAM slot free;
// (3) every layer's spares are refilled - from free slots, else by evicting the layer's least-used resident
// (demoted into the RAM tier when it beats the RAM tier's least-used, dropped otherwise); (4) the RAM tier keeps
// a few free slots for disk reads.  The table edits ride one small update kernel at the head of the next token.
bool Glm5Model::fast_boundary(std::string &err) try {
    FastState* F = fast_;
    if (F == nullptr || F->lp.empty() || F->rc.empty()) return true;
    static const bool bprof = getenv("MAYA_GLM_SPEC_PROF") != nullptr;
    auto bt0 = std::chrono::steady_clock::now();
    const auto blap = [&](int i) {
        if (!bprof) return;
        const auto t = std::chrono::steady_clock::now();
        F->bnd_prof_t[i] += std::chrono::duration<double, std::milli>(t - bt0).count();
        bt0 = t;
    };
    // Also catches an asynchronous failure before waiting for routes that may never have been published.
    if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(F->cs->wait()),
                          "glm boundary compute", err) ||
        !F->route_ok(err))
        return false;
    const Glm5Geometry& g = g_;
    while (F->processed.load(std::memory_order_acquire) < F->expected) cpu_relax();
    std::lock_guard<std::mutex> lk(F->mu);
    blap(0);
    // a committed window's provisional routes still pending (the service thread applies them at the next route): now,
    // so the tier moves below see the kept tokens' counts at every boundary alike
    if (!F->prov_pend.empty()) fast_prov_resolve(true);
    int nu = 0;
    bool ok = true;
    const auto flush = [&] {
        if (nu > 0 && ok) {
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            ok = glmfast::cuda_ok(
                     DPCT_CHECK_ERROR(F->cs->memcpy(F->upd_key_d, F->upd_key_h,
                                                    (size_t)nu * sizeof(int))),
                     "glm table keys", err) &&
                 /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                 glmfast::cuda_ok(DPCT_CHECK_ERROR(F->cs->memcpy(
                                      F->upd_val_d, F->upd_val_h,
                                      (size_t)nu * sizeof(unsigned long long))),
                                  "glm table values", err);
            if (ok) {
                gf::tab_update(F->tab, F->upd_key_d, F->upd_val_d, nu, F->cs);
                /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
                ok = glmfast::cuda_ok(0, "glm table update", err);
            }
            // Pinned sources belong to the DMA until THIS stream completes, including the final batch.
            const dpct::err0 e = DPCT_CHECK_ERROR(F->cs->wait());
            if (ok) ok = glmfast::cuda_ok(e, "glm table update sync", err);
        }
        nu = 0;
        ++F->upd_g;
    };
    ++F->upd_g;
    const auto upd = [&](size_t k, unsigned long long v) {
        if (!ok) return;
        if (F->upd_gen[k] == F->upd_g) {   // edited earlier in this batch: the last value is the one that counts
            F->upd_val_h[F->upd_at[k]] = v;
            return;
        }
        if (nu == FastState::kMaxUpd) {   // a full batch goes out first (the host buffers are reused after it ran)
            flush();
            if (!ok) return;
        }
        F->upd_gen[k] = F->upd_g;
        F->upd_at[k] = nu;
        F->upd_key_h[nu] = (int) k;
        F->upd_val_h[nu] = v;
        ++nu;
    };
    // the RAM tier's victim among its held experts: the least-used by the aged counts among those no route used in the
    // last `protect` routes (~64 tokens) - a newly hot expert keeps its place while its count catches up, instead of
    // going back to disk as the lowest count and being read again a moment later (real chats measured 7-11 disk reads
    // a token that way); all of them recent: the least recently used.  MAYA_GLM_RAM_EVICT=lfu: the plain least-used
    // (the old rule), =lru: the least recently used.  -1: none held.
    static const int ram_policy = [] {
        const char* v = getenv("MAYA_GLM_RAM_EVICT");
        return v == nullptr ? 0 : std::strcmp(v, "lfu") == 0 ? 1 : std::strcmp(v, "lru") == 0 ? 2 : 0;
    }();
    static const uint64_t protect_tok = [] {
        const char* v = getenv("MAYA_GLM_RAM_PROTECT");
        return (uint64_t) (v ? std::max(0, std::atoi(v)) : 64);
    }();
    const uint64_t protect = protect_tok * (uint64_t) (g.arch == GlmArch::GlmDsa ? g.n_moe_layers() : 42);   // glm-dsa B1.9 (Flash: Maya's x 42)
    const auto ram_victim = [&](const FastState::RamClass& R) -> int {
        int best = -1, oldest = -1;
        uint32_t bc = UINT32_MAX;
        uint64_t bt = UINT64_MAX;
        for (int s = 0; s < R.n; ++s) {
            if (R.st[(size_t) s] != FastState::kRHold) continue;
            const uint64_t t = R.tick[(size_t) s];
            if (t < bt) {
                bt = t;
                oldest = s;
            }
            if (ram_policy == 2) continue;
            if (ram_policy == 0 && t + protect > F->clock) continue;
            const uint32_t c = F->cnt[(size_t) R.key[(size_t) s]];
            if (c < bc || (c == bc && t < R.tick[(size_t) best])) {
                bc = c;
                best = s;
            }
        }
        return best >= 0 ? best : oldest;
    };
    static const bool tier_gc = [] {
        const char* v = getenv("MAYA_GLM_TIER_GC");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // (1)
    for (size_t c = 0; c < F->rc.size(); ++c) {
        auto& R = F->rc[c];
        for (int s = 0; s < R.n; ++s) {
            if (R.st[(size_t) s] == FastState::kRLoad) {
                // a LOOKAHEAD read nobody asked for yet: in the RAM tier once it landed
                if ((F->rload[c][(size_t) s].load(std::memory_order_acquire) & 3u) == 2u) {
                    R.st[(size_t) s] = FastState::kRHold;
                    upd(F->rtab_key(R.key[(size_t) s]), (unsigned long long) (R.slot((size_t) s)));
                }
            } else if (R.st[(size_t) s] == FastState::kRRelease) {
                const int key = R.key[(size_t) s];
                if (key >= 0) {
                    upd(F->rtab_key(key), 0ull);
                    if (F->ram_of[(size_t) key] == s) F->ram_of[(size_t) key] = -1;
                }
                R.key[(size_t) s] = -1;
                R.st[(size_t) s] = FastState::kRFree;
            } else if (R.st[(size_t) s] == FastState::kRNew) {
                R.st[(size_t) s] = FastState::kRHold;
                upd(F->rtab_key(R.key[(size_t) s]), (unsigned long long) (R.slot((size_t) s)));
            } else if (R.st[(size_t) s] == FastState::kRHold && tier_gc) {
                // exclusive tiers, kept (MAYA_GLM_TIER_GC=0: not): a held copy the tables lost (a route promoted or re-read the expert while its
                // demotion was still landing, which then held a second copy nothing points at) or of an expert VRAM
                // holds is freed; one that is the expert's only copy is adopted back.  Such copies piled up to ~12%
                // of the experts in no tier at all, the RAM tier full of duplicates (chats: ~5 disk reads a token)
                const int key = R.key[(size_t) s];
                const int ro = key >= 0 ? F->ram_of[(size_t) key] : -1;
                if (key >= 0 && ro == s && F->slot_of[(size_t) key] < 0) continue;   // the normal case
                if (key >= 0 && ro < 0 && F->slot_of[(size_t) key] < 0) {
                    F->ram_of[(size_t) key] = s;
                    upd(F->rtab_key(key), (unsigned long long) (R.slot((size_t) s)));
                    ++F->diag_adopt;
                    continue;
                }
                if (key >= 0 && (ro == s || ro < 0)) {
                    upd(F->rtab_key(key), 0ull);
                    if (ro == s) F->ram_of[(size_t) key] = -1;
                } else if (key >= 0) {
                    // the expert's copy is another RAM slot (ro): the device's entry may still be THIS slot, which is
                    // free from here on - the next expert written into it would be read as this one.  The entry goes to
                    // the other slot where that one is live, else it is cleared (its own landing sets it)
                    const char rst = R.st[(size_t) ro];
                    upd(F->rtab_key(key), rst == FastState::kRHold || rst == FastState::kRPin
                                              ? (unsigned long long) (R.slot((size_t) ro)) : 0ull);
                }
                R.key[(size_t) s] = -1;
                R.st[(size_t) s] = FastState::kRFree;
                ++F->diag_dup;
            }
        }
    }
    // (2)  (repeatable answers: a demotion lands exactly fixed_moves boundaries after it started, as step 5's moves;
    //      a prompt's lending - bg_hold - retires them all at once)
    std::vector<FastState::Drain> still;
    const int fixed_drains = glmfast::fixed_moves(F->helper.linked());
    for (auto& d : F->draining) {
        if (fixed_drains > 0 && !F->bg_hold && F->bnd_seq < d.seq + (uint64_t) fixed_drains) {
            still.push_back(d);
            continue;
        }
        const dpct::err0 de = fixed_drains > 0
                                  ? DPCT_CHECK_ERROR(d.ev->wait_and_throw())
                                  : dpct::sycl_event_query(d.ev);
        if (de != 0 && de != 1)
            return glmfast::cuda_ok(de, "glm demotion event", err);
        /* DPCT1002: Special case error handling if-stmt was detected. You may need to rewrite this code. */
        if (de == 1) {
            /* DPCT1001: The statement could not be removed. */
            still.push_back(d);
            continue;
        }
        auto& R = F->rc[(size_t) d.rclass];
        if (R.st[(size_t) d.rslot] == FastState::kRDemote && R.key[(size_t) d.rslot] == d.key) {
            R.st[(size_t) d.rslot] = FastState::kRHold;
            upd(F->rtab_key(d.key), (unsigned long long) (R.slot((size_t) d.rslot)));
            if (F->ram_resident) {   // the deferred half of the move: forget the VRAM copy only now
                upd(F->tab_key((size_t) d.key), 0ull);
                F->slot_of[(size_t) d.key] = -1;
            }
        }
        char& vst = F->lp[(size_t) d.il].st[(size_t) d.vslot];
        if (vst == FastState::kDraining) vst = FastState::kFree;   // (a lent slot stays lent)
        F->ev_free.push_back(d.ev);
    }
    F->draining.swap(still);
    // (3)
    for (int il = l0_; il < lt_; ++il) {
        if (F->bg_hold) break;   // lending retires moves without starting spare-refill demotions
        auto& P = F->lp[(size_t) il];
        if (P.n == 0) continue;
        auto& R = F->rc[(size_t) F->layer_rc[(size_t) il]];
        // this layer's demotions still draining (only this step pushes to F->draining, each one for a spare): as
        // many missing spares wait for them - their slots come free when (2) retires them.  Without this count a
        // drain that had not landed by the next boundary (always so with fixed moves: n boundaries) let this step
        // demote another resident for the same spare at every boundary until then - n demotions a refill, the VRAM
        // pool bled residents faster than the refill (5c) brought them back (Maya-S24, 2 GB pool: 254 of 599 slots)
        int spares_coming = 0;
        for (const auto& d : F->draining) spares_coming += d.il == il;
        for (int j = 0; j < gf::kSpares; ++j) {
            if (P.spare[j] >= 0) continue;
            int s = -1;
            for (int s2 = 0; s2 < P.n; ++s2)
                if (P.st[(size_t) s2] == FastState::kFree) {
                    s = s2;
                    break;
                }
            if (s >= 0) {
                P.st[(size_t) s] = FastState::kSpare;
                P.key[(size_t) s] = -1;
                P.spare[j] = s;
                upd(F->spare_key(il, j), (unsigned long long) P.slot_ptr(s));
                continue;
            }
            // A full unified pool needs spares only in empty slots (e.g. after
            // prompt lending). Never evict an expert just to reserve a spare.
            // (A complete pool's main slots hold every expert and the spares: none to find means none is needed.)
            if (glmfast::full_unified_pool(F->unified_memory, P.n, g.n_expert) ||
                glmfast::complete_pool(P.n_main, g.n_expert, gf::kSpares))
                break;
            if (spares_coming > 0) {   // a demotion for a spare is already on its way
                --spares_coming;
                continue;
            }
            // the least recently used resident of this layer goes (the engine's own rule now).  It is kept
            // MAYA_GLM_VRAM_EVICT=least (or 0): the least-used by the aged counts, recency breaking ties - route
            // traces replayed through these rules (Maya-M, 3090 + 3060 split): the aged counts keep experts that
            // were frequent a while ago, the smaller half's pool most of all (VRAM hits 55.7 -> 65.2 %, off-card
            // experts a token 57.7 -> 45.4 on the 3060; 71.8 -> 64.6 on the 3090), while the recency won the decode
            // there (+2.6%) and on Maya-S over 3x V100-16GB with an NVMe tier (24.8 -> 26.1 tok/s, interleaved runs).
            // With several conversations at once (--parallel) the default stays the aged counts: they take turns, and
            // the most recent one's experts pushed out what all of them use, and decode slowed there
            static const char* const ve = getenv("MAYA_GLM_VRAM_EVICT");
            const bool vram_lru = ve == nullptr ? seq_count() <= 1 : std::strcmp(ve, "lru") == 0;
            int v = -1;
            uint32_t bc = UINT32_MAX;
            uint64_t bt = UINT64_MAX;
            for (int s2 = 0; s2 < P.n; ++s2) {
                if (P.st[(size_t) s2] != FastState::kResident) continue;
                const uint32_t c = vram_lru ? 0u : F->cnt[(size_t) il * g.n_expert + P.key[(size_t) s2]];
                if (c < bc || (c == bc && P.tick[(size_t) s2] < bt)) {
                    bc = c;
                    bt = P.tick[(size_t) s2];
                    v = s2;
                }
            }
            if (v < 0) break;
            const int vkey = il * g.n_expert + P.key[(size_t) v];
            // demote it into the RAM tier: a free slot, else the RAM tier's victim (if colder than it)
            int rs = -1;
            uint32_t rc_min = UINT32_MAX;
            for (int s2 = 0; s2 < R.n; ++s2)
                if (R.st[(size_t) s2] == FastState::kRFree) {
                    rs = s2;
                    rc_min = 0;
                    break;
                }
            if (rs < 0 && F->ram_resident) {
                // no free RAM slot: keep the VRAM expert (nothing drops to disk); the spare is refilled later
                ++F->diag_resident_skip;
                break;
            }
            // resident mode keeps the VRAM table entry live until the demotion's copy lands (the slot is
            // kDraining, so nothing overwrites it): a route mid-flight still hits VRAM
            if (!F->ram_resident) {
                upd(F->tab_key(vkey), 0ull);
                F->slot_of[(size_t) vkey] = -1;
            }
            ++P.evictions;
            if (rs < 0) {
                rs = ram_victim(R);
                if (rs >= 0) rc_min = F->cnt[(size_t) R.key[(size_t) rs]];
            }
            if (rs >= 0 && (R.st[(size_t) rs] == FastState::kRFree || rc_min < bc)) {
                if (R.st[(size_t) rs] == FastState::kRHold) {
                    const int old = R.key[(size_t) rs];
                    F->left[(size_t) old] = 2;
                    ++F->diag_ram_evict;
                    upd(F->rtab_key(old), 0ull);
                    F->ram_of[(size_t) old] = -1;
                }
                R.key[(size_t) rs] = vkey;
                R.tick[(size_t) rs] = F->clock;
                R.st[(size_t) rs] = FastState::kRDemote;
                F->ram_of[(size_t) vkey] = rs;
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                F->copy->memcpy(R.slot((size_t)rs), P.slot_ptr(v),
                                F->L[(size_t)il].blob);
                dpct::event_ptr ev = F->get_event();
                dpct::sync_barrier(ev, F->copy);
                F->draining.push_back(FastState::Drain{il, v, vkey, F->layer_rc[(size_t) il], rs, ev, F->bnd_seq});
                P.st[(size_t) v] = FastState::kDraining;
                P.key[(size_t) v] = -1;
                F->demotions.fetch_add(1, std::memory_order_relaxed);
            } else {
                // colder than everything in RAM: dropped (disk only); the slot can be a spare right away - the
                // table edit that forgets it runs before any route of the next token
                P.st[(size_t) v] = FastState::kSpare;
                P.key[(size_t) v] = -1;
                P.spare[j] = v;
                upd(F->spare_key(il, j), (unsigned long long) P.slot_ptr(v));
                F->drops.fetch_add(1, std::memory_order_relaxed);
                F->left[(size_t) vkey] = 1;
                ++F->diag_drop;
            }
        }
    }
    // (4) a few free RAM slots per class for the next token's disk reads (and its reads ahead); RAM-resident
    // mode plans no disk reads, so no residents are evicted to keep landing room either
    static const char* kf = getenv("MAYA_GLM_RAM_FREE");
    const int keep_free = F->ram_resident ? 0 : kf ? std::max(1, std::atoi(kf)) : F->ahead_read ? 12 : 4;
    for (auto& R : F->rc) {
        int nfree = 0;
        for (char c : R.st) nfree += c == FastState::kRFree;
        while (nfree < keep_free) {
            const int best = ram_victim(R);
            if (best < 0) break;
            upd(F->rtab_key(R.key[(size_t) best]), 0ull);
            F->ram_of[(size_t) R.key[(size_t) best]] = -1;
            F->left[(size_t) R.key[(size_t) best]] = 2;
            ++F->diag_ram_evict;
            R.key[(size_t) best] = -1;
            R.st[(size_t) best] = FastState::kRFree;
            ++nfree;
        }
    }
    // (5) background moves between the tiers, over the copy stream.  Where the CPU lane takes every RAM-tier expert
    //     (two sockets beside an x8 link: 0.18 ms an expert on the CPU, 2.1 over PCIe) no route fetches one into VRAM
    //     any more, so the pool kept what the warm-up loaded - minus what each prompt's lending moved out (one 3090:
    //     1134 -> 1022 residents after a prompt, 9-15% hits).  (a) Landed moves go live: a promoted expert is
    //     resident and its RAM slot free (exclusive tiers); a demoted one lives in RAM and its VRAM slot is free.
    //     (b) Up to bg_n new moves: a layer's most used RAM-only expert is promoted into a free slot; with none free,
    //     the layer's least used resident is demoted when a RAM-only expert is used bg_ratio times as much (the slot
    //     takes the promotion at a later boundary).  Either way the expert stays live where it was until its copy
    //     landed - no window in which a route would go to disk.  MAYA_GLM_PROMOTE=<moves a boundary>, 0: off.
    //     MAYA_GLM_FIXED_MOVES=<n> (4 by default with repeatable answers - glmfast::repeatable, a linked helper; else
    //     0 = off): a move goes live exactly n boundaries after it started - waiting for its
    //     copy there if it is still on its way - and never earlier, so which experts sit in VRAM follows the routes
    //     alone, not how fast the copies ran: the same prompt gives the same placement token for token, and a lead
    //     beside a helper on another GPU (MAYA_GLM_EXPERT_HELPER=link) gives the same answer run to run.
    {
        blap(1);
        const int fixed_moves = glmfast::fixed_moves(F->helper.linked());
        ++F->bnd_seq;
        const int NE = g.n_expert;
        std::vector<FastState::BgMove> keep;
        for (auto& m : F->bg) {
            // (a prompt's lending retires every move at once - bg_hold - at a point the routes fix as well)
            if (fixed_moves > 0 && !F->bg_hold && F->bnd_seq < m.seq + (uint64_t) fixed_moves) {
                keep.push_back(m);
                continue;
            }
            const dpct::err0 me = fixed_moves > 0
                                      ? DPCT_CHECK_ERROR(m.ev->wait_and_throw())
                                      : dpct::sycl_event_query(m.ev);
            if (me != 0 && me != 1)
                return glmfast::cuda_ok(me, "glm background event", err);
            /* DPCT1002: Special case error handling if-stmt was detected. You may need to rewrite this code. */
            if (me == 1) {
                /* DPCT1001: The statement could not be removed. */
                keep.push_back(m);
                continue;
            }
            auto& P = F->lp[(size_t) m.il];
            auto& R = F->rc[(size_t) m.rclass];
            if (m.up && F->slot_of[(size_t) m.key] >= 0 && F->slot_of[(size_t) m.key] != m.vslot) {
                // a route fetched the expert from its RAM slot and kept it in a spare while this copy was on its way:
                // that slot is the resident one (the device's table says so) and this one is free again.  Taking this
                // one too left the expert in two slots under one key - evicted one after the other, each took the
                // table's entry with it and each left a RAM copy, and the RAM slot freed first was still the entry
                // the device read: the next expert written there was then computed under this one's name
                if (P.st[(size_t) m.vslot] == FastState::kLanding) {
                    P.st[(size_t) m.vslot] = FastState::kFree;
                    P.key[(size_t) m.vslot] = -1;
                }
                if (!F->helper.integrated() || !F->helper.owns(m.key)) {
                    if (R.st[(size_t) m.rslot] == FastState::kRPin) {
                        R.st[(size_t) m.rslot] = FastState::kRFree;
                        R.key[(size_t) m.rslot] = -1;
                    }
                    if (F->ram_of[(size_t) m.key] == m.rslot) F->ram_of[(size_t) m.key] = -1;
                    upd(F->rtab_key((size_t) m.key), 0ull);
                }
            } else if (m.up) {
                P.st[(size_t) m.vslot] = FastState::kResident;
                P.key[(size_t) m.vslot] = m.key % NE;
                P.tick[(size_t) m.vslot] = F->clock;
                F->slot_of[(size_t) m.key] = m.vslot;
                upd(F->tab_key((size_t) m.key), (unsigned long long) P.slot_ptr(m.vslot));
                if (!F->helper.integrated() || !F->helper.owns(m.key)) {
                    if (R.st[(size_t) m.rslot] == FastState::kRPin) {
                        R.st[(size_t) m.rslot] = FastState::kRFree;
                        R.key[(size_t) m.rslot] = -1;
                    }
                    if (F->ram_of[(size_t) m.key] == m.rslot) F->ram_of[(size_t) m.key] = -1;
                    upd(F->rtab_key((size_t) m.key), 0ull);
                }
                ++F->bg_up;
            } else {
                upd(F->tab_key((size_t) m.key), 0ull);
                if (F->slot_of[(size_t) m.key] == m.vslot) F->slot_of[(size_t) m.key] = -1;
                if (P.st[(size_t) m.vslot] == FastState::kDraining) {
                    P.st[(size_t) m.vslot] = FastState::kFree;
                    P.key[(size_t) m.vslot] = -1;
                }
                R.st[(size_t) m.rslot] = FastState::kRHold;
                R.tick[(size_t) m.rslot] = F->clock;
                F->ram_of[(size_t) m.key] = m.rslot;
                upd(F->rtab_key((size_t) m.key), (unsigned long long) (R.slot((size_t) m.rslot)));
                ++F->bg_down;
            }
            F->ev_free.push_back(m.ev);
        }
        F->bg.swap(keep);
        static const int bg_n = [] {
            const char* v = getenv("MAYA_GLM_PROMOTE");
            return v != nullptr ? std::max(0, std::atoi(v)) : 8;
        }();
        // (c) the REFILL: while layers have free VRAM slots - a prompt's lending ends with ~15 a layer free on a 24 GB
        //     card - each such layer promotes its hottest RAM-only experts into them, up to MAYA_GLM_PROMOTE_FILL a
        //     boundary in all (24: about a token's worth of the x8 link's copies; the CPU lane loses nothing to the DMA,
        //     a 3090 beside 2x Xeon 6152: 65.5 vs 68.1 GB/s with 6.25 GB/s of H2D beside it) instead of one a layer and
        //     bg_n in all (~80 tokens to refill)
        static const int bg_fill = [] {
            const char* v = getenv("MAYA_GLM_PROMOTE_FILL");
            return v != nullptr ? std::max(0, std::atoi(v)) : 24;
        }();
        // a pipelined window's boundary comes once for its tokens (not one a token): the budgets for them all
        const int bk = std::max(1, std::min(8, F->bnd_tokens.exchange(0)));
        const int bg_nk = bg_n * bk;
        const int bg_up_max = std::max(bg_n, bg_fill) * bk;
        constexpr uint32_t bg_ratio = 2;
        glmheat::HeatTable* heat = glmheat::boundary(this, F->cnt.size());   // glm-dsa B15.8 (null: off)
        bool lane_all = F->cpu_plan != 0ull;   // the CPU lane takes every RAM-tier expert of a route
        for (int f = 1; f <= g.n_exp_used && lane_all; ++f) lane_all = (int) ((F->cpu_plan >> (4 * f)) & 15ull) == f;
        // ... and so do a DFlash verify window's routes on two CPU lanes (glm_window.cu's all-CPU plan,
        // MAYA_GLM_WIN_ALLCPU): no route promotes then, so the swaps below keep the VRAM tier following the
        // conversation (without them the hit rate falls while DFlash drafts)
        static const bool win_all_cpu = [] {
            const char* v = getenv("MAYA_GLM_WIN_ALLCPU");
            return v == nullptr || std::atoi(v) != 0;
        }();
        static const int win_allcpu_max_t_bg = [] {
            const char* v = getenv("MAYA_GLM_WIN_ALLCPU_MAX_T");
            return v != nullptr ? std::atoi(v) : 0;
        }();
        if (!lane_all && dflash_on_ && F->cpu_plan != 0ull &&
            ((win_all_cpu && F->win_lane[0] != nullptr && F->win_lane[1] != nullptr) || win_allcpu_max_t_bg > 0))
            lane_all = true;
        // (the refill into FREE slots runs whatever the plan: a slot a prompt's lending gave back holds nothing - a
        // split whose cards send one of 7-8 RAM-tier experts over PCIe left ~13% of VRAM empty after a long prompt;
        // the swaps below stay with the all-CPU plan, beside which the routes' own promotions do not run)
        if (bg_n > 0 && !F->bg_hold && (int) F->bg.size() < 2 * bg_up_max) {
            struct Cand {
                uint32_t hot, cold;
                int il, e, rs, free_slot, cold_slot;
            };
            std::vector<Cand> cands;
            for (int il = l0_; il < lt_; ++il) {
                if (!F->L[(size_t) il].moe || F->layer_rc[(size_t) il] < 0) continue;
                const auto& P = F->lp[(size_t) il];
                const auto& R = F->rc[(size_t) F->layer_rc[(size_t) il]];
                int cs = -1;
                uint32_t cold = UINT32_MAX;
                int frees[8], nfree = 0;   // (refill: up to 8 a layer a boundary)
                for (int s2 = 0; s2 < P.n; ++s2) {
                    if (P.st[(size_t) s2] == FastState::kFree) {
                        if (nfree < (bg_fill > 0 ? 8 : 1)) frees[nfree++] = s2;
                    } else if (P.st[(size_t) s2] == FastState::kResident && P.key[(size_t) s2] >= 0) {
                        const uint32_t c = F->cnt[(size_t) il * NE + P.key[(size_t) s2]];
                        if (c < cold) {
                            cold = c;
                            cs = s2;
                        }
                    }
                }
                glmheat::window_victim(heat, P.n, P.st.data(), FastState::kResident, P.key.data(), P.tick.data(),
                                       (size_t) il * NE, cs, cold);   // glm-dsa B15.8: the LRU window's coldest
                // the layer's hottest RAM-only experts: one for each free slot (at least one: the demotion's candidate)
                const int want = std::max(1, nfree);
                std::array<Cand, 8> top{};
                int ntop = 0;
#if defined(MAYA_USE_HIP)
                // Integrated helper refills lent slots synchronously in prefill_return (static profile order);
                // disabling async mid-decode refill keeps T=1 / T=3 and PEER_ROUTE partitions bit-exact.
                const bool hlp_refill = false;
#else
                const bool hlp_refill = F->helper.integrated() && nfree > 0;
#endif
                for (int e = 0; e < NE; ++e) {
                    const size_t key = (size_t) il * NE + e;
                    if (F->slot_of[key] >= 0) continue;
                    const bool hown = F->helper.owns((int) key);
                    if (hown && !hlp_refill) continue;
                    const int rs = F->ram_of[key];
                    if (rs < 0) continue;
                    if (hown ? (R.st[(size_t) rs] != FastState::kRHelper) : (R.st[(size_t) rs] != FastState::kRHold)) continue;
                    const uint32_t h = glmheat::count(heat, key, F->cnt[key]);   // glm-dsa B15.8
                    if (ntop == want && h <= top[(size_t) ntop - 1].hot) continue;
                    int at = ntop < want ? ntop++ : ntop - 1;
                    while (at > 0 && top[(size_t) at - 1].hot < h) {
                        top[(size_t) at] = top[(size_t) at - 1];
                        --at;
                    }
                    top[(size_t) at] = Cand{h, cold, il, e, rs, -1, -1};
                }
                if (heat) std::sort(top.begin(), top.begin() + ntop, [](const Cand& a, const Cand& b) { return a.rs < b.rs; });   // glm-dsa B15.8
                for (int j = 0; j < ntop; ++j) {
                    Cand c = top[(size_t) j];
                    c.free_slot = j < nfree ? frees[j] : -1;
                    c.cold_slot = j == 0 ? cs : -1;
                    if (c.free_slot >= 0 || c.cold_slot >= 0) cands.push_back(c);
                }
            }
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.hot > b.hot; });
            int issued = 0, filled = 0;   // demotion moves (at most bg_n), promotions into free slots (bg_up_max)
            for (const auto& c : cands) {
                if (issued >= bg_nk && filled >= bg_up_max) break;
                if (c.free_slot >= 0 ? filled >= bg_up_max : issued >= bg_nk) continue;
                auto& P = F->lp[(size_t) c.il];
                const int rc = F->layer_rc[(size_t) c.il];
                auto& R = F->rc[(size_t) rc];
                if (c.free_slot >= 0) {
                    P.st[(size_t) c.free_slot] = FastState::kLanding;
                    if (R.st[(size_t) c.rs] != FastState::kRHelper) R.st[(size_t) c.rs] = FastState::kRPin;
                    // (one copy: glmtier::h2d below or the heat table's coalesced one - the port also issued Maya's plain
                    // cudaMemcpyAsync before them, every refill crossed the link twice)
                    dpct::event_ptr ev = F->get_event();
                    if (!glmheat::defer_up(heat, c.il, P.slot_ptr(c.free_slot), R.ptr(c.rs), F->L[(size_t) c.il].blob, ev)) {   // glm-dsa B15.8: coalesced below
                        glmtier::h2d(F->tier.get(), c.il, P.slot_ptr(c.free_slot), R.ptr(c.rs), F->L[(size_t) c.il].blob,
                                     F->copy);   // glm-dsa B8.4 (Maya: cudaMemcpyAsync H2D)
                        dpct::sync_barrier(ev, F->copy);
                    }
                    F->bg.push_back(FastState::BgMove{c.il, c.free_slot, c.il * NE + c.e, rc, c.rs, true, ev, F->bnd_seq});
                    ++filled;
                } else if (lane_all && c.cold_slot >= 0 && glmheat::swap_ok(heat, c.hot, c.cold, bg_ratio, c.il)) {   // glm-dsa B15.8 (off: Maya's rule)
                    int rs = -1;
                    for (int s2 = 0; s2 < R.n && rs < 0; ++s2)
                        if (R.st[(size_t) s2] == FastState::kRFree) rs = s2;
                    if (rs < 0) continue;
                    const int vkey = c.il * NE + P.key[(size_t) c.cold_slot];
                    P.st[(size_t) c.cold_slot] = FastState::kDraining;   // (still live in VRAM until the copy landed)
                    R.st[(size_t) rs] = FastState::kRDemote;
                    R.key[(size_t) rs] = vkey;
                    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                    F->copy->memcpy(R.slot((size_t)rs), P.slot_ptr(c.cold_slot),
                                    F->L[(size_t)c.il].blob);
                    dpct::event_ptr ev = F->get_event();
                    dpct::sync_barrier(ev, F->copy);
                    F->bg.push_back(FastState::BgMove{c.il, c.cold_slot, vkey, rc, rs, false, ev, F->bnd_seq});
                    ++issued;
                }
            }
            glmheat::flush_ups(heat, [&](int il, uint8_t* d, const uint8_t* h, size_t b) { glmtier::h2d(F->tier.get(), il, d, h, b, F->copy); }, [&](void* ev) {
                                                                                                                                                                 dpct::sync_barrier((dpct::event_ptr)ev, F->copy); }, [&](int il, const void* h) { return glmtier::h2d_plain(F->tier.get(), il, h); });   // glm-dsa B15.8
        }
    }
#if defined(_WIN32)
    // Windows (WDDM: CUDA's driver and HIP's runtime alike) submits queued work only when the host waits on or queries
    // its stream (maya-ds4's win_submit, #303): the moves just queued on the copy stream go out now, not at the next
    // boundary's query of their events.  It returns at once; "not ready" is not an error and is not left behind.
    // MAYA_GLM_WIN_SUBMIT=0: off (A/B).  (#860)
    static const bool win_submit = [] {
        const char* v = getenv("MAYA_GLM_WIN_SUBMIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (win_submit && (!F->draining.empty() || !F->bg.empty()) && cudaStreamQuery(F->copy) == cudaErrorNotReady)
        (void)0;
#endif
    blap(2);
    flush();
    blap(3);
    if (ok && !fast_helper_adapt(err)) return false;
    blap(4);
    if (bprof) ++F->bnd_prof_n;
    if (glmfast::dt_on()) {
        uint64_t hs = glmfast::dt_fnv(F->slot_of.data(), F->slot_of.size() * sizeof(int));
        uint64_t hr = glmfast::dt_fnv(F->ram_of.data(), F->ram_of.size() * sizeof(int));
        uint64_t hc = 1469598103934665603ull;
        for (const auto& R : F->rc) hc = glmfast::dt_fnv(R.st.data(), R.st.size(), glmfast::dt_fnv(R.key.data(), R.key.size() * sizeof(int), hc));
        uint64_t hv = 1469598103934665603ull;
        for (const auto& P : F->lp) hv = glmfast::dt_fnv(P.st.data(), P.st.size(), glmfast::dt_fnv(P.key.data(), P.key.size() * sizeof(int), hv));
        const auto& ow = F->helper.owners();
        const uint64_t ho = glmfast::dt_fnv(ow.data(), ow.size() * sizeof(ow[0]));
        std::fprintf(stderr, "DT bnd %llu slot=%016llx ram=%016llx rc=%016llx lp=%016llx own=%016llx bg=%zu dr=%zu sw=%llu\n",
                     (unsigned long long) F->bnd_seq, (unsigned long long) hs, (unsigned long long) hr,
                     (unsigned long long) hc, (unsigned long long) hv, (unsigned long long) ho, F->bg.size(),
                     F->draining.size(), (unsigned long long) F->helper_swaps);
    }
    // MAYA_GLM_TIER_VERIFY=1 (debug, off by default): the tables as the next token's routes find them, the device's
    // read back (the flush above ended with the stream idle) and checked against the host's - glm_fast_state.hpp
    static const bool tier_verify = [] {
        const char* v = getenv("MAYA_GLM_TIER_VERIFY");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (tier_verify && ok) {
        const size_t N = (size_t) F->n_keys;
        const int NE = g.n_expert;
        if (F->tv_tab.empty()) {
            F->tv_tab.assign(2 * N, 0ull);
            F->tv_flag.assign(N, 0);
            F->tv_taint.assign(N, 0);
            F->tv_rmap.resize(F->rc.size());
            for (size_t c = 0; c < F->rc.size(); ++c)
                for (int s = 0; s < F->rc[c].n; ++s) F->tv_rmap[c][(unsigned long long) F->rc[c].slot((size_t) s)] = s;
            F->tv_stale.assign(N, -1);
        }
        if (!glmfast::cuda_ok(
                DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                     .memcpy(F->tv_tab.data(), F->tab,
                                             2 * N * sizeof(unsigned long long))
                                     .wait()),
                "glm tier verify", err))
            return false;
        ++F->tv_n;
        int stale_now = 0, dup_now = 0, split_now = 0, vbad_now = 0;
        bool news = false;
        std::vector<int> first((size_t) NE);
        std::vector<uint8_t> two((size_t) NE);
        const auto flag = [&](size_t k, uint8_t bit, bool on, uint64_t& total) {
            const bool was = (F->tv_flag[k] & bit) != 0;
            if (on) F->tv_flag[k] |= bit;
            else F->tv_flag[k] &= (uint8_t) ~bit;
            if (on && !was) ++total;
            return on && !was && F->tv_lines < 200;
        };
        for (int il = l0_; il < lt_; ++il) {
            if (!F->L[(size_t) il].moe || F->layer_rc[(size_t) il] < 0) continue;
            const auto& P = F->lp[(size_t) il];
            const size_t c = (size_t) F->layer_rc[(size_t) il];
            const auto& R = F->rc[c];
            two.assign((size_t) NE, 0);
            first.assign((size_t) NE, -1);
            for (int s = 0; s < P.n; ++s) {
                if (P.st[(size_t) s] != FastState::kResident || P.key[(size_t) s] < 0 || P.key[(size_t) s] >= NE) continue;
                const int e = P.key[(size_t) s];
                if (first[(size_t) e] < 0) {
                    first[(size_t) e] = s;
                    continue;
                }
                two[(size_t) e] = 1;
                if (flag((size_t) il * NE + e, 1, true, F->tv_dup_new)) {
                    ++F->tv_lines;
                    news = true;
                    std::fprintf(stderr, "glm tier verify CUDA%d boundary %llu: TWO SLOTS layer %d expert %d: VRAM slots %d "
                                         "and %d (the host's table: %d)\n", dev_, (unsigned long long) F->bnd_seq, il, e,
                                 first[(size_t) e], s, F->slot_of[(size_t) il * NE + e]);
                }
            }
            for (int e = 0; e < NE; ++e) {
                const size_t k = (size_t) il * NE + e;
                if (two[(size_t) e] == 0) flag(k, 1, false, F->tv_dup_new);
                dup_now += two[(size_t) e];
                const unsigned long long v = F->tv_tab[k], r = F->tv_tab[N + k];
                bool vbad = false;
                if (v != 0ull) {
                    const int s = P.slot_index(v);
                    vbad = s < 0 || !(P.st[(size_t) s] == FastState::kDraining ||
                                      (P.st[(size_t) s] == FastState::kResident && P.key[(size_t) s] == e));
                }
                vbad_now += vbad;
                if (flag(k, 4, vbad, F->tv_vbad_new)) {
                    ++F->tv_lines;
                    news = true;
                    std::fprintf(stderr, "glm tier verify CUDA%d boundary %llu: VRAM ENTRY layer %d expert %d: points at "
                                         "slot %d, which does not hold it\n", dev_, (unsigned long long) F->bnd_seq, il, e,
                                 P.slot_index(v));
                }
                int stale = -1;
                bool split = false;
                if (r != 0ull) {
                    const auto it = F->tv_rmap[c].find(r);
                    const int s = it == F->tv_rmap[c].end() ? R.n : it->second;
                    if (s >= R.n || R.key[(size_t) s] != (int) k || R.st[(size_t) s] == FastState::kRFree) stale = s;
                    else split = F->ram_of[k] != s;
                }
                split_now += split;
                if (flag(k, 2, split, F->tv_split_new)) news = true;
                if (stale >= 0) {
                    ++stale_now;
                    if (F->tv_stale[k] < 0) {
                        ++F->tv_stale_new;
                        news = true;
                        if (F->tv_lines++ < 200) {
                            const int held = stale < R.n ? R.key[(size_t) stale] : -1;
                            std::fprintf(stderr, "glm tier verify CUDA%d boundary %llu: STALE layer %d expert %d: the device's "
                                                 "RAM entry points at slot %d, which holds key %d (state %d; the host's "
                                                 "table: %d)\n", dev_, (unsigned long long) F->bnd_seq, il, e, stale, held,
                                         stale < R.n ? (int) R.st[(size_t) stale] : -1, F->ram_of[k]);
                        }
                    }
                }
                F->tv_stale[k] = stale;
            }
        }
        if (news || F->tv_n % 64 == 0)
            std::fprintf(stderr, "glm tier verify CUDA%d: %llu boundaries | stale RAM entries %llu (now %d) | experts in two "
                                 "VRAM slots %llu (now %d) | entry-host splits %llu (now %d) | VRAM entries off %llu (now %d) "
                                 "| routes through a stale entry: %llu same bytes, %llu another expert's (%llu promoted) | "
                                 "routes on such a promoted copy %llu\n", dev_, (unsigned long long) F->tv_n,
                         (unsigned long long) F->tv_stale_new, stale_now, (unsigned long long) F->tv_dup_new, dup_now,
                         (unsigned long long) F->tv_split_new, split_now, (unsigned long long) F->tv_vbad_new, vbad_now,
                         (unsigned long long) F->tv_use_same.load(), (unsigned long long) F->tv_use_wrong.load(),
                         (unsigned long long) F->tv_promo_wrong.load(), (unsigned long long) F->tv_taint_use.load());
    }
    F->check_resident(l0_, lt_, g.n_expert);   // (the tables as the next token's routes find them)
    static const bool diag = getenv("MAYA_GLM_TIER_DIAG") != nullptr;
    static const int diag_every = getenv("MAYA_GLM_TIER_DIAG_EVERY") ? std::max(1, std::atoi(getenv("MAYA_GLM_TIER_DIAG_EVERY"))) : 64;
    if (diag && ++F->diag_b % diag_every == 0)
        std::fprintf(stderr, "glm tier diag CUDA%d (%llu boundaries): VRAM drops %llu, RAM evictions %llu, lend drops %llu (to RAM %llu, evicting %llu), background promotions %llu / demotions %llu, resident skips %llu | "
                             "disk reads of: never held %llu, dropped from VRAM %llu, evicted from RAM %llu, lend-dropped %llu, lend-evicted %llu\n",
                     dev_, (unsigned long long) F->diag_b, (unsigned long long) F->diag_drop,
                     (unsigned long long) F->diag_ram_evict, (unsigned long long) F->diag_lend,
                     (unsigned long long) F->diag_lend_park, (unsigned long long) F->diag_lend_evict,
                     (unsigned long long) F->bg_up,
                     (unsigned long long) F->bg_down, (unsigned long long) F->diag_resident_skip,
                     (unsigned long long) F->diag_disk[0], (unsigned long long) F->diag_disk[1],
                     (unsigned long long) F->diag_disk[2], (unsigned long long) F->diag_disk[3],
                     (unsigned long long) F->diag_disk[4]);
    if (diag && F->diag_b % 64 == 0) {
        // per RAM class: slots, held, free, and how many of its layers' experts are in no tier at all
        for (size_t c = 0; c < F->rc.size(); ++c) {
            const auto& R = F->rc[c];
            int held = 0, nfree = 0, out = 0, layers = 0;
            for (char st : R.st) {
                held += st == FastState::kRHold;
                nfree += st == FastState::kRFree;
            }
            for (int il = l0_; il < lt_; ++il) {
                if (!F->L[(size_t) il].moe || F->layer_rc[(size_t) il] != (int) c) continue;
                ++layers;
                for (int e = 0; e < g.n_expert; ++e)
                    out += F->slot_of[(size_t) il * g.n_expert + e] < 0 && F->ram_of[(size_t) il * g.n_expert + e] < 0;
            }
            std::fprintf(stderr, "glm tier diag class %zu (%d layers, %.2f MB): %d slots, %d held, %d free, %d experts in "
                                 "no tier\n", c, layers, (double) R.stride / 1e6, R.n, held, nfree, out);
        }
        std::fprintf(stderr, "glm tier diag clean-up: %llu duplicate RAM copies freed, %llu lost copies adopted\n",
                     (unsigned long long) F->diag_dup, (unsigned long long) F->diag_adopt);
    }
    return ok;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// GLM_CB_DIR seam dumps (the reference path's names, so the same diff script bisects both): synchronous,
// debug only - every token overwrites, so a run of n tokens leaves position n-1's seams
static void fast_dump(dpct::queue_ptr s, const std::string &name,
                      const float *dev, int64_t n) {
    static const char* dir = getenv("GLM_CB_DIR");
    if (!dir || !dir[0]) return;
    s->wait();
    std::vector<float> buf((size_t) n);
    dpct::get_in_order_queue()
        .memcpy(buf.data(), dev, (size_t)n * sizeof(float))
        .wait();
    if (FILE* f = std::fopen((std::string(dir) + "/" + name + ".f32").c_str(), "wb")) {
        std::fwrite(buf.data(), 4, (size_t) n, f);
        std::fclose(f);
    }
}

// ---------------------------------------------------------------- the forward
// ---- one DSA (MLA + indexer) mixer: F->x / F->xq -> F->mixer at position p (the trunk's DSA layers and the NextN block)
bool Glm5Model::fast_dsa(int il, int64_t p, std::string& err) {
    if (g_.arch == GlmArch::GlmDsa) return fast_dsa_glm(il, p, err);   // glm-dsa B4.6 (glm_dsa_mixer.cu)
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    dpct::queue_ptr s = F->cs;
    static const bool dumps = getenv("GLM_CB_DIR") != nullptr;
    const auto& Ly = F->L[(size_t) il];
    const float prescale = 1.0f / std::sqrt((float) (g.idx_key * g.idx_heads));
    gf::MvJob j[5];
    j[0] = {Ly.q_a.q, F->xq, F->x, F->qr_raw, nullptr, 1.0f, Ly.q_a.type, g.n_embd, g.q_lora};
    j[1] = {Ly.kv_a.q, F->xq, F->x, F->kv_raw, nullptr, 1.0f, Ly.kv_a.type, g.n_embd, g.kv_lora};
    j[2] = {Ly.idx_k, nullptr, F->x, F->ik_raw, nullptr, 1.0f, gf::kTypeBF16, g.n_embd, g.idx_key};
    j[3] = {Ly.idx_gate, nullptr, F->x, F->ig_raw, nullptr, 1.0f, gf::kTypeBF16, g.n_embd, g.idx_key};
    j[4] = {Ly.idx_proj, nullptr, F->x, F->iw, nullptr, prescale, gf::kTypeBF16, g.n_embd, g.idx_heads};
    if (!gf::mv(j, 5, s)) { err = "glm fast: dsa projections"; return false; }
    if (F->prof_on) F->mark("dsa_proj_mv");
    // the latent cache - with KV streaming the layer's VRAM slots, the whole cache being the host copy
    uint16_t* lat = (uint16_t*) (state_ + dsa_lat_[(size_t) il]);
    gf::DsaPrepArgs d;
    d.qr_raw = F->qr_raw;
    d.q_a_norm = Ly.q_a_norm;
    d.qr = F->qr;
    d.qr_q = F->qr_q;
    d.q_lora = g.q_lora;
    d.kv_raw = F->kv_raw;
    d.kv_norm = Ly.kv_a_norm;
    kv_prep_targets(kv_, il, lat, d);
    d.kv_lora = g.kv_lora;
    d.lat_q8 = lat_q8_;
    d.ik_raw = F->ik_raw;
    d.k_norm_w = Ly.k_norm_w;
    d.k_norm_b = Ly.k_norm_b;
    d.ik_cache = state_ + dsa_ik_[(size_t) il];
    d.ig_raw = F->ig_raw;
    d.ig_cache = state_ + dsa_ig_[(size_t) il];
    d.ape = Ly.ape;
    d.pooled = state_ + dsa_pool_[(size_t) il];
    d.idx_key = g.idx_key;
    d.kpool = g.idx_kpool;
    d.ring = ik_ring_;
    d.p = (int) p;
    d.eps = g.norm_eps;
    gf::dsa_prep(d, s);
    if (F->prof_on) F->mark("dsa_prep");
    // every pool selected (a context of at most idx_top_k positions): no scores, so no indexer query either
    const int pool_done = (int) ((p + 1) / g.idx_kpool);
    const bool all = pool_done <= g.top_pools_max() && gf::dsa_select_all_on();
    gf::MvJob j2[2];
    j2[0] = {Ly.q_b.q, F->qr_q, F->qr, F->q, nullptr, 1.0f, Ly.q_b.type, g.q_lora, g.n_head * g.qk_nope};
    j2[1] = Ly.idx_q_b_x.q != nullptr
                ? gf::MvJob{Ly.idx_q_b_x.q, F->qr_q, F->qr, F->iq, nullptr, 1.0f, Ly.idx_q_b_x.type, g.q_lora,
                            g.idx_heads * g.idx_key}
                : gf::MvJob{Ly.idx_q_b, nullptr, F->qr, F->iq, nullptr, 1.0f, gf::kTypeBF16, g.q_lora,
                            g.idx_heads * g.idx_key};
    if (!gf::mv(j2, all ? 1 : 2, s)) { err = "glm fast: dsa q"; return false; }
    if (F->prof_on) F->mark("dsa_q_mv");
    if (dumps) {
        fast_dump(s, "dsa_qr-" + std::to_string(il), F->qr, g.q_lora);
        fast_dump(s, "dsa_q-" + std::to_string(il), F->q, (int64_t) g.n_head * g.qk_nope);
        fast_dump(s, "dsa_iq-" + std::to_string(il), F->iq, (int64_t) g.idx_heads * g.idx_key);
    }
    const int top_pools = std::min(g.top_pools_max(), pool_done);
    const int n_sel = g.idx_kpool * top_pools + (g.idx_select_tail ? g.idx_kpool - 1 : 0);
    // dsa_score + dsa_select in one call where it runs (MAYA_GLM_DSA_INDEXER): the same cells
    if (all || pool_done == 0 ||
        !gf::dsa_indexer(F->iq, state_ + dsa_pool_[(size_t) il], F->iw, g.idx_key, g.idx_heads, pool_done,
                         g.idx_kpool, top_pools, n_sel, (int) p, F->score, F->cells, s)) {
        if (pool_done > 0 && !all) {
            gf::dsa_score(F->iq, state_ + dsa_pool_[(size_t) il], F->iw, g.idx_key, g.idx_heads, pool_done,
                          F->score, s, true);
            if (F->prof_on) F->mark("dsa_score");
        }
        if (all) gf::dsa_select_all(pool_done, g.idx_kpool, n_sel, (int) p, F->cells, s);
        else gf::dsa_select(F->score, pool_done, g.idx_kpool, top_pools, n_sel, (int) p, F->cells, s);
    }
    if (F->prof_on) F->mark("dsa_select");
    // KV streaming: the selected blocks into VRAM slots, the attention reading the selection in slot rows
    const int* cells = kv_attend_cells(kv_, il, lat, F->cells, n_sel, F->slot_cells, s);
    if (F->prof_on && cells != F->cells) F->mark("kv_resolve");
    // (with the profiler on, mla() marks its own steps)
    const gf::MlaMarks mla_marks = {[](void* f, const char* nm) { static_cast<FastState*>(f)->mark(nm); }, F};
    bool hip_mla_done = false;
#if defined(MAYA_USE_HIP)
    if (maya::kernels::glm_hip_mla::enabled() && g.kv_lora == 512 && (g.v_head & 31) == 0) {
        if (float* sp = maya::kernels::glm_hip_mla::scratch_pair(dev_, g.n_head)) {
            float* qa = sp;
            float* ctx = sp + (size_t) g.n_head * g.kv_lora;
            gf::mla_q_abs(F->q, 0, Ly.k_b, g.n_head, g.qk_nope, g.kv_lora, 1, qa, 0, s);
            if (F->prof_on) F->mark("mla_q_abs");
            if (maya::kernels::glm_hip_mla::attend_batch(qa, 0, lat, &cells, &n_sel, 1, g.n_head, g.qk_nope,
                                                         g.kv_lora, ctx, 0, s, lat_q8_)) {
                if (F->prof_on) F->mark("mla_attend");
                if (maya::kernels::glm_hip_mla::mla_out(ctx, 0, Ly.v_b, g.n_head, g.kv_lora, g.v_head, 1, F->attn_q,
                                                        0, s)) {
                    if (F->prof_on) F->mark("mla_out");
                    hip_mla_done = true;
                }
            }
        }
    }
#endif
    if (!hip_mla_done)
        gf::mla(F->q, Ly.k_b, Ly.v_b, lat, cells, n_sel, g.n_head, g.qk_nope, g.kv_lora, g.v_head, F->attn_q, s, lat_q8_,
                F->prof_on ? &mla_marks : nullptr, true);
    gf::MvJob o = {Ly.out.q, F->attn_q, nullptr, F->mixer, nullptr, 1.0f, Ly.out.type,
                   g.n_head * g.v_head, g.n_embd};
    if (!gf::mv(&o, 1, s)) { err = "glm fast: dsa output"; return false; }
    if (F->prof_on) F->mark("dsa_out_mv");
    return true;
}

// ---- one MoE FFN: F->x / F->xq -> F->ffn (routes, tiers, routed + shared experts)
// The NextN draft block leaves its experts that are not in VRAM out (no RAM pull, no disk wait): its draft only has
// to be a good guess - every token is the trunk's own - and its misses sat on the tail's critical path.
// MAYA_GLM_MTP_MISS=1 fetches them like the trunk; MAYA_GLM_MTP_KEEP=<n> fetches the missing ones among the
// route's n best-scored experts only (the route lists them in selection order) and leaves the rest out.  The default
// keeps 2: never slower than skipping all and drafts better (2x V100: 82-83% accepted against 76-81%, decode 28.0-28.2
// against 27.0-28.1 tok/s; RTX 3090 + 3060: 19.5 -> 20.6); KEEP=0 skips every missing one.
static int mtp_skip_from() {
    static const int v = [] {
        if (const char* k = getenv("MAYA_GLM_MTP_KEEP")) return std::max(0, std::min(8, std::atoi(k)));
        return getenv("MAYA_GLM_MTP_MISS") != nullptr ? 8 : 2;
    }();
    return glmknob::get(glmknob::MtpKeep, v);   // glm-dsa request knobs: GEN mtp_keep=
}

// MAYA_GLM_TRUNK_KEEP=<n> (opt-in, changes the answers): the model's own routes leave their experts that are not in
// VRAM out from route rank n on, as the draft block does above - for a RAM-bound split that would rather be faster than
// exact.  The lowest-ranked experts carry the least weight and are the coldest, so they are the ones most often off
// the card.  MAYA_GLM_TRUNK_KEEP_MAP=<digits>: the same per layer, character il for layer il ('1'..'8'; any other
// character, or a layer past the string's end, takes MAYA_GLM_TRUNK_KEEP) - GLM-5.3's early layers notice a left-out
// expert far more than its late ones.  Unset (8): every expert is computed, as before.  The verify windows (DFlash, the
// batched window) leave out the same ones, so a window's tokens are the token path's.
int glmfast::trunk_skip_from(int il) {
    static const int v = [] {
        const char* k = getenv("MAYA_GLM_TRUNK_KEEP");
        return k != nullptr ? std::max(1, std::min(8, std::atoi(k))) : 8;
    }();
    static const std::string map = [] {
        const char* m = getenv("MAYA_GLM_TRUNK_KEEP_MAP");
        return std::string(m != nullptr ? m : "");
    }();
    if (il >= 0 && il < (int) map.size() && map[(size_t) il] >= '1' && map[(size_t) il] <= '8')
        return map[(size_t) il] - '0';
    return v;
}

bool Glm5Model::fast_moe(int il, bool& pf_pending, std::string& err, bool cpu_wait) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    dpct::queue_ptr s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int FFs = Ly.ff * g.n_shared;
    gf::MvJob j[gf::kMaxMvJobs];
    int nj = 0;
    j[nj++] = {Ly.router_w, nullptr, F->x, F->rlog, nullptr, 1.0f, Ly.router_type, g.n_embd, g.n_expert};
#if defined(MAYA_USE_HIP)
    const bool split_router = F->win.peer_route_active;
#else
    constexpr bool split_router = false;
#endif
    if (!split_router) {
        j[nj++] = {Ly.sh_gate.q, F->xq, F->x, F->sh_g, nullptr, 1.0f, Ly.sh_gate.type, g.n_embd, FFs};
        j[nj++] = {Ly.sh_up.q, F->xq, F->x, F->sh_u, nullptr, 1.0f, Ly.sh_up.type, g.n_embd, FFs};
    }
    // the next layer's router on THIS layer's FFN input: its experts, one layer early
    // (only with prefetch on: the prediction costs a router GEMV and a second top-k per layer; glm-dsa request knobs: GEN
    // prefetch_n= for this request, else MAYA_GLM_PREFETCH_N's F->max_pf)
    const bool pred = glmknob::get(glmknob::PrefetchN, F->max_pf) > 0 && il + 1 < l1_ && F->L[(size_t) il + 1].moe;
    if (pred)
        j[nj++] = {F->L[(size_t) il + 1].router_w, nullptr, F->x, F->plog, nullptr, 1.0f,
                   F->L[(size_t) il + 1].router_type, g.n_embd, g.n_expert};
    // LOOKAHEAD: the next layers' routers on this input too (their disk-only experts are read ahead)
    int n_ah = 0;
    const float* ah_bias[gf::kAhead] = {nullptr, nullptr, nullptr, nullptr};
    for (int d = 0; d < F->n_ahead && il + 1 + d < l1_ && F->L[(size_t) il + 1 + d].moe && nj < gf::kMaxMvJobs; ++d) {
        const auto& La = F->L[(size_t) il + 1 + d];
        j[nj++] = {La.router_w, nullptr, F->x, F->alog + (size_t) d * g.n_expert, nullptr, 1.0f, La.router_type,
                   g.n_embd, g.n_expert};
        ah_bias[d] = La.router_bias;
        ++n_ah;
    }
    bool router_done = false;
#if defined(MAYA_USE_HIP)
    if (split_router && nj == 1 && j[0].type == gf::kTypeBF16)
        router_done = maya::kernels::glm_hip_mla::router_bf16(j[0].w, j[0].xf, g.n_embd, j[0].y, g.n_expert,
                                                               j[0].n_out, j[0].n_in, 1, s);
#endif
    if (!router_done && !gf::mv(j, nj, s)) { err = "glm fast: router / shared expert"; return false; }
    if (F->prof_on) F->mark("router_shexp_mv");
    moe_defer_wait_ = !cpu_wait;
    const bool ok = fast_moe_experts(il, {F->x, F->xq, F->rlog, F->sh_g, F->sh_u, F->ffn}, pred, n_ah, ah_bias,
                                     pf_pending, err);
    moe_defer_wait_ = false;
    return ok;
}

void Glm5Model::fast_moe_route(int il, const MoeIo& io, const gf::MoeDev& md, void* sh_hq, bool pred, int n_ah,
                               const float* const* ah_bias, bool lane, int win, int win_n, int win_rows) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const auto& Ly = F->L[(size_t) il];
    const int FFs = Ly.ff * g.n_shared;
    // MAYA_GLM_PROMOTE_MIN=<n>: a fetched expert is kept in VRAM only when its aged route count clears n.
    // Unset or <= 1: the old rule (keep it whenever a spare is free).
    static const int promote_min_start = [] {   // glm-dsa request knobs: the start value
        const char* v = getenv("MAYA_GLM_PROMOTE_MIN");
        return v ? std::max(0, std::atoi(v)) : 0;
    }();
    // MAYA_GLM_PREFETCH_RANK=<n>: prefetch only the prediction's first n ranks (unset: any of its top k)
    static const int pf_rank_start = [] {   // glm-dsa request knobs: the start value
        const char* v = getenv("MAYA_GLM_PREFETCH_RANK");
        return v != nullptr ? std::max(1, std::atoi(v)) : 0;
    }();
    // glm-dsa request knobs: this request's GEN promote_min= / prefetch_rank= / prefetch_n=, else the start values
    const int promote_min = glmknob::get(glmknob::PromoteMin, promote_min_start);
    const int pf_rank = glmknob::get(glmknob::PrefetchRank, pf_rank_start);
    const int max_pf = pred ? glmknob::get(glmknob::PrefetchN, F->max_pf) : 0;
    static const int near_n = getenv("MAYA_GLM_ROUTE_LOG") != nullptr ? 16 : 0;   // the route log's near misses
    // a pipelined window's token past its first, while its skip is armed: a provisional route (gf::ProvLog)
    const bool prov = F->prov_d != nullptr && F->win.pipe_t > 0 && F->win.from != nullptr && il != mtp_il_;
    gf::MoeDev md_r = md;
    if (md_r.peer_req != nullptr) md_r.peer_xq = io.xq;
    gf::moe_route(io.rlog, Ly.router_bias, g.n_expert, g.n_exp_used, g.w_scale, g.norm_w != 0, il, io.x,
                  g.n_embd, md_r, io.sh_g, io.sh_u, g.swiglu_shexp, FFs, sh_hq, F->cs,
                  pred ? F->plog : nullptr, pred ? F->L[(size_t) il + 1].router_bias : nullptr,
                  pred ? F->max_pf : 0, n_ah > 0 ? F->alog : nullptr, ah_bias, n_ah,
                  il == mtp_il_ ? mtp_skip_from() : glmfast::trunk_skip_from(il), lane ? F->cpu_plan : 0ull, promote_min,
                  pf_rank, near_n, win, nullptr, win_n, il == mtp_il_ ? 8 : F->disk_skip_from,
                  il == mtp_il_ ? 0.0f : F->disk_skip_w, il == mtp_il_ ? 0.0f : [&] {
                      const float w = F->miss_w_req >= 0.0f ? F->miss_w_req : F->miss_w;
                      const int from = F->miss_from_req >= 0 ? F->miss_from_req : F->miss_from;
                      return il >= from ? w : 0.0f;
                  }(), win_rows, il != mtp_il_,
                  g.arch == GlmArch::GlmDsa ? gf::kRouteNormHf : gf::kRouteNormClamp,   // glm-dsa B5.1
                  8, prov ? F->prov_d : nullptr, prov ? F->win.pipe_t : 0);
}

bool Glm5Model::fast_moe_experts(int il, const MoeIo &io, bool pred, int n_ah,
                                 const float *const *ah_bias, bool &pf_pending,
                                 std::string &err, bool rows) try {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    dpct::queue_ptr s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int FFs = Ly.ff * g.n_shared;
    // the prefetch list of THIS route lives in the buffer of this layer's parity (the side stream may still
    // read the previous layer's list while this route writes)
    gf::MoeDev md = F->md;
    md.pf_src = F->pf_buf[il & 1];
    md.pf_dst = F->pf_buf[il & 1] + 8;
    md.pf_n = F->pf_n_buf[il & 1];
    // the CPU lane splits this layer's RAM-tier experts when the CPU has a dot product for its types
    const bool lane = (F->cpu_plan != 0ull || F->helper.device() >= 0) && F->cpu_fmt[(size_t) il].n_ff > 0;
#if defined(MAYA_USE_HIP)
    if (F->win.peer_route_active) {
        maya::kernels::glm_hip_mb::PeerRouteArgs pa{};
        pa.mb_lead = F->helper.peer_mb_lead();
        pa.base_seq_d = F->peer_base_seq_d;
        pa.layer = il;
        pa.layer_idx = F->win.peer_idx;
        pa.T = 1;
        pa.n_expert = g.n_expert;
        pa.k = g.n_exp_used;
        pa.n_embd = g.n_embd;
        pa.n_ff_sh = FFs;
        pa.norm_w = g.norm_w != 0 ? 1 : 0;
        pa.norm_hf = g.arch == GlmArch::GlmDsa ? 1 : 0;
        pa.w_scale = g.w_scale;
        pa.sh_limit = g.swiglu_shexp;
        pa.logits = io.rlog;
        pa.bias = Ly.router_bias;
        pa.xq = (const uint8_t*) io.xq;
        pa.xq_bytes = (g.n_embd / 32) * 36;
        pa.tab = md.tab;
        pa.helper_ptr = md.helper_ptr;
        pa.plan_ptr = md.plan_ptr;
        pa.plan_w = md.plan_w;
        pa.plan_id = md.plan_id;
        pa.cpu_seq[0] = md.cpu_seq;
        pa.cpu_flag = md.cpu_flag;
        pa.route_error = md.route_error;
        pa.route_err_d = md.route_err_d;
        pa.sh_gate = nullptr;
        pa.sh_up = nullptr;
        pa.sh_hq = nullptr;
        pa.sh_hq_bytes = (FFs / 32) * 36;
        maya::kernels::glm_hip_mb::launch_peer_route(pa, s);
        if (F->prof_on) F->mark("moe_route");
        gf::MvJob j_sh[2];
        j_sh[0] = {Ly.sh_gate.q, io.xq, io.x, const_cast<float*>(io.sh_g), nullptr, 1.0f, Ly.sh_gate.type, g.n_embd, FFs};
        j_sh[1] = {Ly.sh_up.q, io.xq, io.x, const_cast<float*>(io.sh_u), nullptr, 1.0f, Ly.sh_up.type, g.n_embd, FFs};
        if (!gf::mv(j_sh, 2, s)) { err = "glm fast: shared expert gate/up"; return false; }
        maya::kernels::glm_hip_mb::launch_sh_swiglu_q8(io.sh_g, io.sh_u, (uint8_t*) F->sh_hq, FFs,
                                                       (FFs / 32) * 36, g.swiglu_shexp, 1, s);
    } else
#endif
    {
        fast_moe_route(il, io, md, F->sh_hq, pred, n_ah, ah_bias, lane);
        if (F->prof_on) F->mark("moe_route");
        ++F->expected;
    }
    // the side stream copies the next layer's predicted experts while this layer computes.  MAYA_GLM_PREFETCH_AT:
    // when that copy starts - "route" (the default: at once, beside this layer's own PCIe fetch and CPU lane),
    // "fetch" (after this layer's own fetch: the link is free) or "cpu" (after this layer's CPU-lane answer: RAM is
    // free too; the copy then runs beside the next layer's attention).  The prefetch lists are double-buffered by
    // layer parity and the next layer waits for this copy before its experts run, so any of the three is safe.
    static const int pf_at_start = [] {   // glm-dsa request knobs: the start value
        const char* v = getenv("MAYA_GLM_PREFETCH_AT");
        return v == nullptr ? 0 : std::strcmp(v, "fetch") == 0 ? 1 : std::strcmp(v, "cpu") == 0 ? 2 : 0;
    }();
    const int pf_at = glmknob::get(glmknob::PrefetchAt, pf_at_start);   // glm-dsa request knobs: GEN prefetch_at=
    const bool pf = pred && glmknob::get(glmknob::PrefetchN, F->max_pf) > 0;   // glm-dsa request knobs: pred and this request's prefetch count
    const auto issue_prefetch = [&] {
        if (F->pf_ce) {   // the copies are the service thread's (on its copy engine): only the need, for the next layer
            gf::moe_pf_need(md, (unsigned int*) (F->pf_n_buf[il & 1] + 4), s);
            return;
        }
        dpct::sync_barrier(F->ev_pred, s);
        maya::gpuport::stream_wait_event(F->ps, F->ev_pred);
        if (!glmtier::prefetch(F->tier.get(), md, il + 1, F->ps)) gf::moe_prefetch(md, F->L[(size_t) il + 1].blob, F->ps);   // glm-dsa B8.4
        dpct::sync_barrier(F->ev_pf, F->ps);
    };
    if (pf && pf_at == 0) issue_prefetch();
    // disk-only experts (rare once warm) park the device until the host has read them; everything not
    // in VRAM is then pulled over PCIe into its slot, and all 8 run from VRAM.  With every expert in VRAM
    // (all_resident) neither can happen and both launches are left out: an empty launch and its gap were
    // ~2.5 ms of a 54 ms Maya-S token on the 8065S (moe_wait 1.8 + moe_fetch 0.7 in MAYA_GLM_PROF)
    // MAYA_GLM_SKIP_EMPTY=1, a batched step's row (glm_rows.cu - the token path's launches are its graphs'): the
    // same per layer (FastState::layer_res: a layer whose every expert is in VRAM), and elsewhere the wait and the
    // fetch as one launch (gf::moe_wait_fetch): a batched step makes these launches once a row and layer, mostly empty
    const bool skip_empty = rows && glmfast::skip_empty_on();
    const bool empty = F->all_resident || (skip_empty && F->layer_resident(il));
    const bool skip_wf = empty || F->all_vram_or_helper;
    if (!skip_wf && skip_empty) {
        gf::moe_wait_fetch(md, g.n_embd, g.n_exp_used, Ly.blob, s);
    } else if (!skip_wf) {
        if (!F->ram_resident_warm) {
            gf::moe_wait(md, g.n_embd, s);
            if (F->prof_on) F->mark("moe_wait");
        }
        gf::moe_fetch(md, g.n_exp_used, Ly.blob, s);
        if (F->prof_on) F->mark("moe_fetch");
    }
    if (pf && pf_at == 1) issue_prefetch();
    // this layer's own prefetched experts (issued one layer ago) must have landed before they are read
    if (pf_pending) {
        if (F->pf_ce)
            gf::moe_pf_wait((const unsigned int*) (F->pf_n_buf[(il - 1) & 1] + 4), F->pf_flag_d, s);
        else
            maya::gpuport::stream_wait_event(s, F->ev_pf_prev);
    }
    pf_pending = false;
    if (Ly.exl3) {
        // EXL3: the shared expert's down first (its h is moe_route's q8_1), then the routed experts' gate/up/swiglu
        // and down over the F32 FFN input, summed in plan order with the CPU lane's part and the shared expert
        if (Ly.sh_down.q != nullptr) {
            const gf::MvJob sd = {Ly.sh_down.q, F->sh_hq, nullptr, F->sh_out, nullptr, 1.0f, Ly.sh_down.type, FFs,
                                  g.n_embd};
            if (!gf::mv(&sd, 1, s)) { err = "glm fast: shared expert down"; return false; }
        }
        maya::kernels::exl3::MoeArgs xa;
        xa.plan_ptr = md.plan_ptr;
        xa.plan_w = md.plan_w;
        xa.cpu_part = md.cpu_part;
        xa.cpu_flag = md.cpu_flag;
        xa.lay = Ly.xl;
        xa.k = g.n_exp_used;
        xa.n_embd = g.n_embd;
        xa.n_ff = g.n_ff_exp;
        xa.limit = g.swiglu_exp;
        maya::kernels::exl3::moe_gate_up(xa, io.x, nullptr, s);
        if (F->prof_on) F->mark("moe_gate_up");
        maya::kernels::exl3::moe_down(xa, nullptr, Ly.sh_down.q != nullptr ? F->sh_out : nullptr, io.ffn, s);
        if (F->prof_on) F->mark("moe_down");
    } else {
    // (the shared expert's down rides the gate/up launch: sh_out)
    bool sh_apart = false;   // glm-dsa B2.4 / B10.7: a shared down the fused dot cannot serve runs on its own into sh_out
    if (!glmdsa::shexp_down_apart(F->dsa.get(), Ly.sh_down, F->sh_hq, FFs, g.n_embd, F->sh_out, s, sh_apart)) {
        err = "glm fast: shared expert down";
        return false;
    }
    gf::moe_gate_up(Ly.gu_type, md, g.n_exp_used, g.n_embd, Ly.ff, g.swiglu_exp, io.xq, F->hq,
                    sh_apart ? nullptr : Ly.sh_down.q, Ly.sh_down.type, F->sh_hq, FFs, F->sh_out, s);
    if (F->prof_on) F->mark("moe_gate_up");
#if defined(MAYA_USE_HIP)
    if (!maya::kernels::glm_hip_down::moe_down(Ly.d_type, md, g.n_exp_used, g.n_embd, Ly.ff, Ly.down_off, F->hq,
                                               Ly.sh_down.q != nullptr ? F->sh_out : nullptr, io.ffn, s))
#endif
        gf::moe_down(Ly.d_type, md, g.n_exp_used, g.n_embd, Ly.ff, Ly.down_off, F->hq,
                     Ly.sh_down.q != nullptr ? F->sh_out : nullptr, io.ffn, s);
    if (F->prof_on) F->mark("moe_down");
    }
    // the CPU lane's experts last: the device's own down rows ran while the CPU worked (none: all in VRAM)
    if (lane && !empty && !moe_defer_wait_) {
#if defined(MAYA_USE_HIP)
        if (md.peer_req != nullptr)
            maya::kernels::glm_hip_mb::launch_wait_add_one(md.cpu_seq, (const gf::CpuAnswer*) md.cpu_ans, io.ffn, g.n_embd, s);
        else
#endif
            gf::moe_cpu_wait(md, g.n_embd, io.ffn, s);
        if (F->prof_on) F->mark("moe_cpu_wait");
    }
    if (pf && pf_at == 2) issue_prefetch();
    if (pf) {
        std::swap(F->ev_pf, F->ev_pf_prev);   // the next layer waits on THIS layer's prefetch
        pf_pending = true;
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// MAYA_GLM_KDA_GRAPH: GLM-5.3-Flash's decode layers replayed as CUDA graphs - the recurrent (KDA) layers whole, the
// DSA layers' FFN side (MAYA_GLM_DSA_FFN_GRAPH); the same kernels with the same arguments, so the same tokens, with
// fewer launches.  1 = on, 0 = off.  Unset: on in CUDA builds, unless MAYA_GLM_DEFER_CPU asks for its deferral (which
// needs direct launches); AMD (HIP) builds and the SYCL port keep direct launches unless it is 1.
// (read at every call, as before: tests/glm_pack_graph_test.cpp switches it within one process)
static bool kda_graph_wanted() {
    const char* e = getenv("MAYA_GLM_KDA_GRAPH");
    // the port keeps direct launches unless they are asked for, as maya's HIP build does
    // (sycl/tools/fixups.d/src/core/glm_fast_path.dp.py), and says which it does once
    const bool wanted = e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    static int said = -1;
    if (said != (int) wanted) {
        said = (int) wanted;
        std::fprintf(stderr, "glm KDA graphs: %s (MAYA_GLM_KDA_GRAPH is %s)\n", wanted ? "on, as maya's CUDA build" :
                     "off, direct launches: the port's default, as maya's HIP build", e && e[0] ? e : "unset");
    }
    return wanted;
}

bool Glm5Model::fast_layers(int64_t p, bool hop_in, std::string &err) try {
    if (!g_.mhc()) return fast_layers_plain(p, hop_in, err);   // glm-dsa B2.3: plain residual (glm_residual.cu)
    (void) hop_in;
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    dpct::queue_ptr s = F->cs;
    static const bool dumps = getenv("GLM_CB_DIR") != nullptr;
    bool pf_pending = false;
    float* Rc = state_;
    float* Ro = state_ + (int64_t) g.hc * g.n_embd;
    // the decode layers as CUDA graphs (kda_graph_wanted): a graphs=0 request, the spec gate, profiling, dumps,
    // prefetch, lookahead and the DFlash capture launch directly; so does an engine whose capture once failed
    bool graphs = kda_graph_wanted() && (!tp_on() || tp_p2p_on()) && !F->kda_graph_broken && (F->win.pipe_t < 8) && !F->spec_gate &&
                  !F->prof_on && !dumps && F->max_pf == 0 && F->n_ahead == 0 &&
                  getenv("GLM_DUMP_H") == nullptr && glmknob::get(glmknob::GraphsOff, 0) == 0;
    // the route kernel's per-request arguments, in the graphs' key (fast_moe_route reads the same values)
    const int key_pm = glmknob::get(glmknob::PromoteMin, -1);
    const float key_mw = F->miss_w_req;
    const int key_mf = F->miss_from_req;
    // a capture that failed (LayerGraphs::enqueue): this engine decodes with direct launches from now on
    const auto graph_fallback = [&](std::string& e) -> bool {
        if (!F->kda_graphs.capture_failed) return false;
        F->kda_graphs.capture_failed = false;
        F->kda_graph_broken = true;
        graphs = false;
        std::fprintf(stderr, "glm KDA graphs: capture failed (%s) - decoding with direct launches\n", e.c_str());
        e.clear();
        return true;
    };
    static const bool dsa_ffn_graphs = [] {
        const char* v = getenv("MAYA_GLM_DSA_FFN_GRAPH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    F->kda_graph_on = graphs;
    // MAYA_GLM_DEFER_CPU=1 (LOSSY, after lighttransport/Strata glm53f's expert deferral): a MoE layer's CPU-lane
    // experts are added after the NEXT layer's mixer instead of before its read - the CPU's work overlaps that layer's
    // attention; that attention misses them (the streams get them before its FFN-side read; the last layer waits)
    // 1 = the first part of a split only (!hop_in, as before); 2 = every part: each part has its own CPU lane, MoeDev and
    // defer_post, and a part's last layer is never deferred (il + 1 < l1_ below), so nothing deferred crosses a hop
    static const int defer_lvl = getenv("MAYA_GLM_DEFER_CPU") != nullptr ? std::atoi(getenv("MAYA_GLM_DEFER_CPU")) : 0;
    // (--ablate: a deferred CPU answer would join the streams unprojected - the projecting conversation waits instead)
    const bool defer = defer_lvl != 0 && (defer_lvl >= 2 || !hop_in) && !graphs && F->cpu_plan != 0ull && !F->all_resident &&
                       !ablating();
    if (defer && F->defer_post == nullptr &&
        DPCT_CHECK_ERROR(F->defer_post = sycl::malloc_device<float>(
                             8, dpct::get_in_order_queue())) != 0) {
        err = "glm fast: the deferred post weights did not allocate";
        return false;
    }
    bool deferred = false;   // the previous layer's CPU answer is still out
    const bool peer_mb = F->all_vram_or_helper && F->helper.peer_ready() && !F->all_resident &&
                         n_parts_ == 1 && F->win.pipe_t < 0 && !F->spec_gate && !dumps && !defer;
#if defined(MAYA_USE_HIP)
    const bool peer_route_on = peer_mb && maya::kernels::glm_hip_mb::route_enabled() &&
                               F->peer_base_seq_d != nullptr && F->helper_ptr_d != nullptr &&
                               g.n_expert <= 512 && g.n_exp_used <= 8;
#else
    const bool peer_route_on = false;
#endif
    const void* const saved_cpu_ans = F->md.cpu_ans;
    struct PeerGuard {
        FastState* F;
        const void* saved_ans;
        bool active;
        bool launched = false;
        bool committed = false;
        ~PeerGuard() {
            if (active) {
                if (launched && !committed) {
                    F->helper.peer_abort();
                    F->helper.peer_sync();
                }
                F->md.peer_req = nullptr;
                F->md.peer_xq = nullptr;
                F->md.cpu_ans = saved_ans;
                F->win.peer_route_active = false;
            }
        }
    } peer_guard{F, saved_cpu_ans, peer_mb};
    if (peer_mb) {
        auto* mbl = F->helper.peer_mb_lead();
        F->md.peer_req = &mbl->req[0];
        F->md.peer_xq = F->xq;
        F->md.cpu_ans = &mbl->ans[0];
#if defined(MAYA_USE_HIP)
        if (peer_route_on) {
            const uint32_t span = (uint32_t) F->helper.peer_layer_count();
            if (F->peer_seq_h > 0x7ffff000u - span) F->peer_seq_h = 0u;
            const uint32_t base_seq = F->peer_seq_h + 1u;
            F->peer_seq_h += span;
            F->win.peer_route_active = true;
            maya::kernels::glm_hip_mb::launch_set_base(F->peer_base_seq_d, base_seq, s);
            if (!F->helper.peer_launch(1, base_seq, err)) return false;
            peer_guard.launched = true;
        } else
#endif
        {
            if (!F->helper.peer_launch(1, (uint32_t) (F->expected + 1), err)) return false;
            peer_guard.launched = true;
        }
    }
    if (F->prof_on) F->mark("start");
    int peer_idx = 0;
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (Ly.moe) F->win.peer_idx = peer_idx++;
        // a pipelined window's token: is it past a wrong draft by now (its heavy kernels then do nothing).  The
        // window's first token never is (the first wrong draft is token 1 or later): its first layer here clears the
        // flag a cancelled token may have left, and its other layers go without the gate (a host-memory read each)
        if (F->win.pipe_t >= 0 && F->win.from != nullptr && F->win.skip_d != nullptr && (F->win.pipe_t > 0 || il == l0_))
            gf::skip_gate(F->win.from, F->win.pipe_t, F->win.skip_d, s);
        // the speculative pass of the two-half decode (MAYA_GLM_SPEC_CANCEL): was its draft found wrong meanwhile
        if (F->spec_gate) gf::skip_gate(F->spec_live_h, 0, F->spec_skip_d, s);
        /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
        const auto body = [&]() -> bool {
        // ---- the attention-side read (fused with the previous FFN's write)
        gf::HcArgs h;
        h.block_out = il == l0_ ? nullptr : F->ffn;
        h.R_old = Rc;
        h.R_new = Ro;
        h.post_in = F->post;
        h.comb_in = F->comb;
        h.pre = F->pre;
        h.post = F->post;
        h.comb = F->comb;
        h.w_fn = Ly.hc_attn_fn;
        h.w_scale = Ly.hc_attn_scale;
        h.w_base = Ly.hc_attn_base;
        h.norm_w = Ly.attn_norm;
        h.norm_eps = g.norm_eps;
        h.hc_eps = g.hc_eps;
        h.iters = g.sinkhorn_iters;
        h.n_embd = g.n_embd;
        h.x = F->x;
        h.xq = F->xq;
        h.part = F->part;
        h.counter = F->counter;
        if (il != l0_) ablate(F->ffn, 1, s);   // (--ablate: the previous FFN's write loses the direction)
#if defined(MAYA_USE_HIP)
        if (!maya::kernels::glm_hip_hc::hc(h, s))
#endif
            gf::hc(h, s);
        if (F->prof_on) F->mark("hc_attn");
        if (il != l0_) std::swap(Rc, Ro);
        // Rc: the layer's input - the DFlash drafter's feature when it reads this layer
        dflash_capture(il, Rc, 1, p, F->cap, F->cap_rows, s);
        if (dumps) {
            const std::string Ls = std::to_string(il);
            if (il != l0_) fast_dump(s, "l_out-" + std::to_string(il - 1), Rc, (int64_t) g.hc * g.n_embd);
            fast_dump(s, "attn_norm-" + Ls, F->x, g.n_embd);
        }

        if (Ly.recr) {
            const int DI = g.d_inner();
            // a pipelined window's token: the projections into its window input rows (window_commit replays the
            // kept tokens from them)
            float* pj[3] = {F->proj[0], F->proj[1], F->proj[2]};
            float *pfa = F->fa, *pga = F->ga, *pbeta = F->beta;
            if (F->win.pipe_t >= 0) win_kda_rows(il, F->win.pipe_t, pj, &pfa, &pga, &pbeta);
            gf::MvJob j[6];
            j[0] = {Ly.q.q, F->xq, F->x, pj[0], nullptr, 1.0f, Ly.q.type, g.n_embd, DI};
            j[1] = {Ly.k.q, F->xq, F->x, pj[1], nullptr, 1.0f, Ly.k.type, g.n_embd, DI};
            j[2] = {Ly.v.q, F->xq, F->x, pj[2], nullptr, 1.0f, Ly.v.type, g.n_embd, DI};
            j[3] = {Ly.f_a, nullptr, F->x, pfa, nullptr, 1.0f, gf::kTypeBF16, g.n_embd, g.kda_head_dim};
            j[4] = {Ly.g_a, nullptr, F->x, pga, nullptr, 1.0f, gf::kTypeBF16, g.n_embd, g.kda_head_dim};
            j[5] = {Ly.beta, nullptr, F->x, pbeta, nullptr, 1.0f, gf::kTypeBF16, g.n_embd, g.n_head};
            if (!gf::mv(j, 6, s)) { err = "glm fast: kda projections"; return false; }
            if (F->prof_on) F->mark("kda_proj_mv");
            gf::KdaPrepArgs k;
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                k.proj[i] = pj[i];
                k.conv_w[i] = Ly.conv[i];
                k.out[i] = F->conv[i];
            }
            k.conv_state = state_ + kda_conv_[(size_t) il];
            k.fa = pfa;
            k.ga = pga;
            k.f_b = Ly.f_b;
            k.g_b = Ly.g_b;
            k.dt_bias = Ly.dt_bias;
            k.ssm_a = Ly.ssm_a;
            k.lower_bound = g.kda_lb;
            k.g1 = F->g1;
            k.g2 = F->g2;
            k.n_head = g.n_head;
            k.head_dim = g.kda_head_dim;
            k.d_conv = g.d_conv;
#if defined(MAYA_USE_HIP)
            if (!maya::kernels::glm_hip_kda::kda_prep(k, s))
#endif
                gf::kda_prep(k, s);
            if (F->prof_on) F->mark("kda_prep");
            gf::kda_rec(F->conv[0], F->conv[1], F->conv[2], F->g1, pbeta, state_ + kda_S_[(size_t) il], F->g2,
                        Ly.ssm_norm, g.norm_eps, g.n_head, g.kda_head_dim, F->gated_q, s);
            if (F->prof_on) F->mark("kda_rec");
            gf::MvJob o = {Ly.out.q, F->gated_q, nullptr, F->mixer, nullptr, 1.0f, Ly.out.type, DI, g.n_embd};
            if (!gf::mv(&o, 1, s)) { err = "glm fast: kda output"; return false; }
            if (F->prof_on) F->mark("kda_out_mv");
        } else {
            if (!fast_dsa(il, p, err)) return false;
        }
        if (tp_on()) {
            tp_all_reduce(F->mixer, s);   // tensor parallel: the members' mixer parts, summed (glm_tp.cu)
            if (F->prof_on) F->mark("tp_ar");
        }

        if (deferred) {   // the previous layer's CPU experts, into the streams before they are read again
            gf::moe_cpu_wait_streams(F->md, g.n_embd, F->defer_post, Rc, g.hc, s);
            deferred = false;
            if (F->prof_on) F->mark("moe_cpu_wait");
        }
        // ---- the FFN-side read (fused with the mixer's write)
        /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
        const auto ffn_body = [&]() -> bool {
            gf::HcArgs hf = h;
            hf.block_out = F->mixer;
            hf.R_old = Rc;
            hf.R_new = Ro;
            hf.w_fn = Ly.hc_ffn_fn;
            hf.w_scale = Ly.hc_ffn_scale;
            hf.w_base = Ly.hc_ffn_base;
            hf.norm_w = Ly.ffn_norm;
            ablate(F->mixer, 1, s);   // (--ablate: the mixer's write)
#if defined(MAYA_USE_HIP)
            if (!maya::kernels::glm_hip_hc::hc(hf, s))
#endif
                gf::hc(hf, s);
            if (F->prof_on) F->mark("hc_ffn");
            std::swap(Rc, Ro);
            if (dumps) {
                const std::string Ls = std::to_string(il);
                fast_dump(s, "hc_attn_post-" + Ls, Rc, (int64_t) g.hc * g.n_embd);
                fast_dump(s, "ffn_norm-" + Ls, F->x, g.n_embd);
                fast_dump(s, "mixer-" + Ls, F->mixer, g.n_embd);
            }

            if (!Ly.moe) {
                gf::MvJob j[2];
                j[0] = {Ly.ffn_gate.q, F->xq, F->x, F->dg, nullptr, 1.0f, Ly.ffn_gate.type, g.n_embd, Ly.ffd};
                j[1] = {Ly.ffn_up.q, F->xq, F->x, F->du, nullptr, 1.0f, Ly.ffn_up.type, g.n_embd, Ly.ffd};
                if (!gf::mv(j, 2, s)) { err = "glm fast: dense ffn"; return false; }
                if (F->prof_on) F->mark("dense_gu_mv");
                gf::swiglu_q8(F->dg, F->du, g.swiglu_shexp, Ly.ffd, F->dhq, s);
                if (F->prof_on) F->mark("dense_swiglu");
                gf::MvJob dn = {Ly.ffn_down.q, F->dhq, nullptr, F->ffn, nullptr, 1.0f, Ly.ffn_down.type, Ly.ffd,
                                g.n_embd};
                if (!gf::mv(&dn, 1, s)) { err = "glm fast: dense ffn down"; return false; }
                if (F->prof_on) F->mark("dense_down_mv");
            } else {
                const bool def = defer && il + 1 < l1_ && F->cpu_fmt[(size_t) il].n_ff > 0;
                if (!fast_moe(il, pf_pending, err, !def)) return false;
                if (def) {   // this layer's FFN-side post weights (the next read overwrites them)
                    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                    s->memcpy(F->defer_post, F->post, 8 * sizeof(float));
                    deferred = true;
                }
            }
            if (tp_on()) {
                tp_all_reduce(F->ffn, s);   // tensor parallel: the members' FFN parts, summed (glm_tp.cu)
                if (F->prof_on) F->mark("tp_ar");
            }
            if (dumps) fast_dump(s, "ffn_out-" + std::to_string(il), F->ffn, g.n_embd);
            return true;
        };
        const bool layer_cap = cap_d_ != nullptr && il < (int) cap_k_.size() && cap_k_[(size_t) il] >= 0;
        if (graphs && !layer_cap && !Ly.recr && dsa_ffn_graphs) {
            bool replayed = false;
            float *const rc0 = Rc, *const ro0 = Ro;
            const glmfast::LayerGraphs::Key key{F->cpu_plan, Rc,     Ro,     F->all_resident, F->all_vram_or_helper, peer_mb, F->win.pipe_t, ablating(),
                                                key_pm,      key_mw, key_mf};
            if (!F->kda_graphs.enqueue(il + 100, key, s, F->expected, (Ly.moe && !peer_route_on) ? 1 : 0, ffn_body, replayed, err)) {
                if (!graph_fallback(err)) return false;
                Rc = rc0;   // (the capture ran the host's swaps; nothing ran on the device)
                Ro = ro0;
                return ffn_body();
            }
            if (replayed) std::swap(Rc, Ro);
            return true;
        }
        return ffn_body();
        };
        const bool layer_cap_k = cap_d_ != nullptr && il < (int) cap_k_.size() && cap_k_[(size_t) il] >= 0;
        if (graphs && !layer_cap_k && Ly.recr) {
            bool replayed = false;
            float *const rc0 = Rc, *const ro0 = Ro;
            const glmfast::LayerGraphs::Key key{F->cpu_plan, Rc,     Ro,     F->all_resident, F->all_vram_or_helper, peer_mb, F->win.pipe_t, ablating(),
                                                key_pm,      key_mw, key_mf};
            if (!F->kda_graphs.enqueue(il, key, s, F->expected, (Ly.moe && !peer_route_on) ? 1 : 0, body, replayed, err)) {
                if (!graph_fallback(err)) return false;
                Rc = rc0;
                Ro = ro0;
                if (!body()) return false;
            }
            // Capture executes the host pointer swaps; replay only executes device
            // work. Maintain the identical residual convention in both cases.
            if (replayed) {
                if (il != l0_) std::swap(Rc, Ro);
                std::swap(Rc, Ro);
            }
        } else if (!body()) {
            return false;
        }
        // Windows HIP: the queued layers go to the GPU now - the first at once (it waited for the boundary), then every
        // few (glmfast::submit_queued; never inside a capture: enqueue ended it)
        if (const int fe = glmfast::submit_every(); fe > 0 && (il - l0_) % fe == 0) glmfast::submit_queued(s);
    }
    // the last layer's write half: R (in the OTHER buffer) = post x ffn + comb . R
    ablate(F->ffn, 1, s);   // (--ablate: the part's last FFN write)
    gf::hc_post(F->ffn, Rc, F->post, F->comb, g.n_embd, Ro, s);
    if (F->prof_on) F->mark("hc_post_end");
    // keep the convention "the residual lives at state_" for the hop and the head: copy back
    if (Ro != state_)
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        s->memcpy(state_, Ro, (size_t)g.hc * g.n_embd * sizeof(float));
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
    /* DPCT1001: The statement could not be removed. */
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    { dpct::err0 e = 0; if (e != 0) {
        err = std::string("glm fast: ") + maya::gpuport::error_name(e);
        return false;
    } }
    peer_guard.committed = true;
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Glm5Model::fast_token(int32_t token, std::string &err) try {
    if (tp_on()) return fast_token_tp(token, err);   // tensor parallel: the whole group (glm_tp.cu)
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const int64_t p = pos_++;
    // between tokens (every device idle): finished promotions go live in the device tables
    Glm5Model* last = this;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        if (!m->fast_boundary(err)) return false;
        last = m;
    }
    // the one-GPU MTP decode's NextN cache: its entry p - 1 from the trunk's hidden state of p - 1 and this token (on
    // the part with the block, queued before this token's layers there)
    if (last->mtp_dec_) {
        /* DPCT1093: The "last->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(last->dev_);
        if (!last->mtp_fill_prev(token, p, err)) return false;
        last->mtp_hx_pos_ = -1;
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    // ---- the embedding row (host-dequantized from the shard mapping) -> the 4 streams
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
        err = "glm fast: no embedding dequantizer";
        return false;
    }
    tt->to_float(pack_emb_src_ + (size_t) token * ggml_row_size((ggml_type) pack_emb_type_, g.n_embd), F->emb_h,
                 g.n_embd);
    if (const float* img = image_row(p)) std::memcpy(F->emb_h, img, (size_t) g.n_embd * sizeof(float));   // an image
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    F->cs->memcpy(F->emb, F->emb_h, (size_t)g.n_embd * sizeof(float));
    glmres::res_embed(g, F->emb, state_, F->cs);   // glm-dsa B2.3 (mHC: gf::embed_streams)
    if (!fast_layers(p, false, err)) return false;
    // each later part of a split: the residual crosses over through the previous part's pinned hop buffer, the
    // copy ordered on the devices by an event (the host never waits between the parts)
    Glm5Model* tail = this;
    for (Glm5Model* B = split_next_.get(); B != nullptr; B = B->split_next_.get()) {
        FastState* FA = tail->fast_;
        FastState* FB = B->fast_;
        const size_t hop = glmres::res_hop_bytes(g);   // glm-dsa B2.3
        /* DPCT1093: The "tail->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(tail->dev_);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        FA->cs->memcpy(FA->hop_h, tail->state_, hop);
        dpct::sync_barrier(FA->ev_hop, FA->cs);
        /* DPCT1093: The "B->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(B->dev_);
        B->pos_ = pos_;
        maya::gpuport::stream_wait_event(FB->cs, FA->ev_hop);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        FB->cs->memcpy(B->state_, FA->hop_h, hop);
        if (!B->fast_layers(p, true, err)) return false;
        tail = B;
    }
    FastState* FT = tail->fast_;
    /* DPCT1093: The "tail->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(tail->dev_);
    glmres::res_head(g, tail->state_, tail->w_.at("output_norm.weight"), FT->head_x, FT->head_xq, FT->cs);   // glm-dsa B2.3
    tail->mtp_carry_note(p, FT->head_x, FT->cs);   // glm-dsa B15.3: the NextN carrier of this sequence
    // GLM_DUMP_H=<file> (debug): append every position's final hidden state (output_norm of the stream mean - what the
    // NextN/MTP block reads) as n_embd floats
    static const char* dh = getenv("GLM_DUMP_H");
    if (dh != nullptr && dh[0]) {
        FT->cs->wait();
        std::vector<float> hb((size_t) g.n_embd);
        dpct::get_in_order_queue()
            .memcpy(hb.data(), FT->head_x, hb.size() * sizeof(float))
            .wait();
        if (FILE* f = std::fopen(dh, "ab")) {
            std::fwrite(hb.data(), sizeof(float), hb.size(), f);
            std::fclose(f);
        }
    }
    const WSlot& ow = tail->ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, FT->head_xq, FT->head_x, tail->sc_ + tail->sc_logits, nullptr, 1.0f, ow.type, g.n_embd,
                   g.n_vocab};
    if (ow.type == 0) o.w = ow.f32;
    if (!gf::mv(&o, 1, FT->cs)) {
        err = "glm fast: output head (type " + std::to_string(ow.type) + ")";
        return false;
    }
    tail->dump_logits(tail->sc_ + tail->sc_logits, 1, FT->cs);
    gf::argmax(tail->sc_ + tail->sc_logits, g.n_vocab, FT->tok, FT->cs);
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    FT->cs->memcpy(FT->tok_h, FT->tok, sizeof(int));
    dpct::sync_barrier(FT->ev_done, FT->cs);
    // wait for the token (the service threads answer misses meanwhile)
    const auto tw = std::chrono::steady_clock::now();
    int reports = 0;
    dpct::err0 done;
    while ((done = dpct::sycl_event_query(FT->ev_done)) == 1) {
        std::this_thread::yield();
        if (std::chrono::steady_clock::now() - tw > std::chrono::seconds(10 + 60 * reports)) {
            ++reports;
            for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
                const FastState* Fm = m->fast_;
                unsigned int last = 0;
                for (unsigned int i = 0; i < Fm->md.ring_n; ++i) {
                    const gf::MoeRequest* rq = gf::ring_entry(Fm->ring_h, i, Fm->md.ring_n, Fm->md.ring_stride);
                    last = std::max(last, (unsigned int) rq->seq);
                }
                std::fprintf(stderr, "glm fast: token %lld waiting > 10 s - CUDA%d last route seq %u, last answer %u\n",
                             (long long) p, m->dev_, last, (unsigned int) Fm->resp_h->seq);
                // the stall's place: the service thread's route, the host's last CPU-lane answer, the card's waits
                // that gave up, and - with MAYA_GLM_PROF=1, maya's own event after every launch - the first phase
                // of this token that did not complete, with the phases around it
                {
                    const unsigned int at = Fm->svc_next.load(std::memory_order_relaxed);
                    const gf::MoeRequest* r0 =
                        gf::ring_entry(Fm->ring_h, at - 1u, Fm->md.ring_n, Fm->md.ring_stride);
                    const unsigned int* wd = Fm->wait_diag_h;
                    std::fprintf(stderr, "glm fast: CUDA%d the service thread is at route %u (phase %d); "
                                         "the route before: layer %d, miss mask %u, fetch mask %u, promo mask %u, "
                                         "CPU mask %u; the host's last CPU-lane answer %u; the card's waits that "
                                         "gave up: %u (kind %u, seq %u, saw %u)\n",
                                 m->dev_, at, Fm->svc_phase.load(std::memory_order_relaxed), r0->layer,
                                 (unsigned) r0->miss_mask, (unsigned) r0->fetch_mask, (unsigned) r0->promo_mask,
                                 (unsigned) r0->cpu_mask, Fm->cpu_ans_h ? (unsigned) Fm->cpu_ans_h->seq : 0u,
                                 wd ? wd[0] : 0u, wd ? wd[1] : 0u, wd ? wd[2] : 0u, wd ? wd[3] : 0u);
                    if (Fm->prof_on) {
                        size_t stuck = Fm->pn;
                        for (size_t i = 0; i < stuck; ++i)
                            if (maya::gpuport::event_state(*Fm->pev[i]) != "complete") stuck = i;
                        std::fprintf(stderr, "glm fast: CUDA%d this token's marked phases: %zu, the first not "
                                     "complete is [%zu]\n", m->dev_, Fm->pn, stuck);
                        for (size_t i = stuck > 3 ? stuck - 3 : 0; i < Fm->pn && i < stuck + 6; ++i)
                            std::fprintf(stderr, "   [%zu] %s: %s\n", i, Fm->pname[i],
                                         maya::gpuport::event_state(*Fm->pev[i]).c_str());
                    }
                }
            }
        }
    }
    if (!glmfast::cuda_ok(done, "glm token completion", err)) return false;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
        if (!m->fast_->route_ok(err)) return false;
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    const dpct::err0 e = 0;
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    if (e != 0) {
        /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
        /* DPCT1001: The statement could not be removed. */
        err = std::string("glm fast: ") + maya::gpuport::error_name(e);
        return false;
    }
    if (gf::launch_errors() > 0) {
        err = "glm fast: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
        return false;
    }
    last_tok_ = FT->tok_h[0];
    last->mtp_hx_pos_ = p;   // head_x: the trunk's hidden state of p (the MTP decode drafts from it)
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
        if (m->fast_ && m->fast_->prof_on) {
            /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(m->dev_);
            m->fast_->collect();
        }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// ---------------------------------------------------------------- the NextN draft block
// At position p (whose final hidden state the head left in head_x): eh_proj([enorm(emb(next)), hnorm(h_p)]) -> a DSA
// mixer and a MoE FFN with plain pre-norm residuals (the trunk's own kernels: fast_dsa / fast_moe on the block's layer
// index; its caches at p) -> shared_head_norm -> the output head -> argmax into mtp_tok[step] (mtp_tok_h[step] after
// ev_mtp when read_back).  The pipelined decode (decode_spec) calls it with the defaults: one step, the whole head.
// The one-GPU MTP decode (glm_mtp.cu) also:
//   - sub: the head over the draft vocabulary (its first mtp_dv rows in place and mtp_dx gathered ones, one launch) - a
//     draft only has to be a good guess, the verify window decides every token; the rows are the full head's own, so a
//     draft in the vocabulary is the one the full head makes.  The argmax writes the token id either way.
//   - next_tok < 0 (the chain): the token is the previous step's draft, still on the device - its embedding row comes
//     from token_embd there (embed_tok: the host's floats) and the step queues behind the one before it with no host
//     round trip.  Else the host dequantizes the token's row: through mtp_emb_h where the chain is set up (its last
//     copy out waited for alone), else through emb_h after a sync of the stream (it may still feed an earlier copy).
bool Glm5Model::fast_mtp(int64_t p, int32_t next_tok, std::string& err, int step, bool sub, bool read_back,
                         const float* emb_staged, bool head) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    dpct::queue_ptr s = F->cs;
    const int il = mtp_il_;
    if (F == nullptr || il < 0) {
        err = "glm mtp: no draft block on this half";
        return false;
    }
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd;
    static const bool full_head = [] {
        const char* v = getenv("MAYA_GLM_MTP_FULL_HEAD");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const bool sample_draft_on = mtp_sample_ != nullptr && F->spec_q != nullptr && step == 0;
    // (a two-GPU split: only where the caller asks for it, as up to v1.1.51 - its speculative decode drafts over the
    // whole head, #860.)  3+ GPUs (decode_spec asks nothing): the draft vocabulary while the answer stays in it, the
    // whole head while it does not - mtp_out_ (decode_spec keeps it) under decode_mtp's 2%.  One GPU: the caller's
    // choice (decode_mtp's own rule on mtp_out_; mtp_draft asks for the vocabulary)
    const bool sub_2gpu = n_parts_ == 2 && maya::platform::env_switch("MAYA_GLM_SPEC_DRAFT_VOCAB");
    sub = (sub || (!full_head && !sample_draft_on && (n_parts_ > 2 || sub_2gpu) && mtp_out_ < 0.02)) && F->mtp_dv > 0;
    mtp_hx_pos_ = -1;   // head_x becomes the block's own hidden state
    if (next_tok < 0) {
        if (F->mtp_emb == nullptr || step < 1) {
            err = "glm mtp: a chained draft step without token_embd on the device";
            return false;
        }
        gf::embed_tok(F->mtp_emb, F->mtp_emb_type, (int) g.n_vocab, F->mtp_tok + step - 1, E, F->emb, s);
    } else if (emb_staged != nullptr) {   // (the caller's pinned row, kept until this step ran)
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        s->memcpy(F->emb, emb_staged, (size_t)E * sizeof(float));
    } else {
        const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
        if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
            err = "glm mtp: no embedding dequantizer";
            return false;
        }
        const size_t row = (size_t) next_tok * ggml_row_size((ggml_type) pack_emb_type_, E);
        if (F->mtp_emb_h != nullptr) {
            if (F->mtp_emb_pending &&
                !glmfast::cuda_ok(
                    DPCT_CHECK_ERROR(F->ev_mtp_emb->wait_and_throw()),
                    "glm mtp embedding", err))
                return false;
            tt->to_float(pack_emb_src_ + row, F->mtp_emb_h, E);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            s->memcpy(F->emb, F->mtp_emb_h, (size_t)E * sizeof(float));
            dpct::sync_barrier(F->ev_mtp_emb, s);
            F->mtp_emb_pending = true;
        } else {
            if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(s->wait()),
                                  "glm mtp embedding sync", err) ||
                !F->route_ok(err))
                return false;   // emb_h may still feed an earlier copy
            tt->to_float(pack_emb_src_ + row, F->emb_h, E);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            s->memcpy(F->emb, F->emb_h, (size_t)E * sizeof(float));
        }
    }
    gf::mtp_in(F->emb, mtp_carry_row(p, F->head_x, s), Ly.enorm, Ly.hnorm, g.norm_eps, E, F->mtp_catq, s);   // glm-dsa B15.3 (Flash: head_x)
    gf::MvJob eh = {Ly.eh.q, F->mtp_catq, nullptr, F->mtp_h, nullptr, 1.0f, Ly.eh.type, 2 * E, E};
    if (!glmdsa::mv(F->dsa.get(), &eh, 1, s)) {   // glm-dsa B2.4: a BF16/F32 eh_proj reads the dequantized input
        err = "glm mtp: eh_proj";
        return false;
    }
    gf::rms_q8(F->mtp_h, nullptr, Ly.attn_norm, g.norm_eps, E, F->x, F->xq, s);
    if (glmfast::submit_every() > 0) glmfast::submit_queued(s);   // (Windows HIP: the GPU starts while the rest queues)
    if (!fast_dsa(il, p, err)) return false;
    gf::rms_q8(F->mtp_h, F->mixer, Ly.ffn_norm, g.norm_eps, E, F->x, F->xq, s);
    bool pf_pending = false;
#if defined(MAYA_USE_HIP)
    const bool mtp_peer = F->all_vram_or_helper && F->helper.peer_draft_ready() &&
                          F->peer_base_seq_d != nullptr && F->helper_ptr_d != nullptr &&
                          maya::kernels::glm_hip_mb::route_enabled() &&
                          g.n_expert <= 512 && g.n_exp_used <= 8 && n_parts_ == 1;
    const void* const saved_mtp_ans = F->md.cpu_ans;
    struct MtpPeerGuard {
        FastState* F;
        const void* saved_ans;
        bool active;
        bool launched = false;
        bool committed = false;
        ~MtpPeerGuard() {
            if (active) {
                if (launched && !committed) {
                    F->helper.peer_abort();
                    F->helper.peer_sync();
                }
                F->md.peer_req = nullptr;
                F->md.peer_xq = nullptr;
                F->md.cpu_ans = saved_ans;
                F->win.peer_route_active = false;
            }
        }
    } mtp_peer_guard{F, saved_mtp_ans, mtp_peer};
    if (mtp_peer) {
        auto* mbl = F->helper.peer_mb_lead();
        F->md.peer_req = &mbl->req[0];
        F->md.peer_xq = F->xq;
        F->md.cpu_ans = &mbl->ans[0];
        F->win.peer_route_active = true;
        F->win.peer_idx = 0;
        if (F->peer_seq_h >= 0x7ffff000u) F->peer_seq_h = 0u;
        const uint32_t seq = ++F->peer_seq_h;
        maya::kernels::glm_hip_mb::launch_set_base(F->peer_base_seq_d, seq, s);
        if (!F->helper.peer_launch_draft(seq, err)) return false;
        mtp_peer_guard.launched = true;
    }
#endif
    if (!fast_moe(il, pf_pending, err)) return false;
#if defined(MAYA_USE_HIP)
    mtp_peer_guard.committed = true;
#endif
    gf::rms_q8(F->mtp_h, F->ffn, Ly.shnorm, g.norm_eps, E, F->head_x, F->head_xq, s);
    if (!head) return true;   // (the caller runs the head: several conversations' steps through it at once)
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o[2];
    o[0] = {ow.q, F->head_xq, F->head_x, F->mtp_logits, nullptr, 1.0f, ow.type, E, g.n_vocab};
    if (ow.type == 0) o[0].w = ow.f32;
    int n_rows = g.n_vocab, n_jobs = 1;
    if (sub) {
        // the first mtp_dv rows and the gathered ones, their logits side by side
        o[0].n_out = F->mtp_dv;
        o[1] = o[0];
        o[1].w = F->mtp_dx_w;
        o[1].y = F->mtp_logits + F->mtp_dv;
        o[1].n_out = F->mtp_dx;
        n_rows = F->mtp_dv + F->mtp_dx;
        n_jobs = F->mtp_dx > 0 ? 2 : 1;
    }
    // MAYA_GLM_MTP_HEAD_SPLIT (A/B): the tail of the sub-vocabulary's sweep onto the pick helper (its hi half covers
    // the tail - no upload); the helper's slice lands back in this logits row, so the one argmax below is the
    // unsplit sweep's pick bit for bit.  Any miss: the unsplit sweep, as before
    static const bool hs_on = [] {
        const char* v = getenv("MAYA_GLM_MTP_HEAD_SPLIT");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const bool hs = hs_on && sub && mtp_head_split(&o[0], s);
    if (!gf::mv(o, n_jobs, s)) {
        err = "glm mtp: the head";
        return false;
    }
    if (hs) mtp_head_split_join(s);
    if (mtp_sample_ != nullptr && F->spec_q != nullptr && step == 0 && !sub)   // speculative sampling (decode_spec)
        maya::kernels::sample_draft(F->mtp_logits, 1, (int) g.n_vocab, *mtp_sample_,
                                      (maya::kernels::SpecList*) F->spec_q, F->mtp_tok, s);
    else
        gf::argmax(F->mtp_logits, n_rows, F->mtp_tok + step, s, sub ? F->mtp_dx_ids : nullptr, F->mtp_dv);
    // MAYA_GLM_MTP_HEAD_SPLIT_CHECK=1 (debug, slower - a stop a step): the unsplit sweep too, the picks compared
    static const bool hs_chk = getenv("MAYA_GLM_MTP_HEAD_SPLIT_CHECK") != nullptr;
    if (hs && hs_chk) {
        if (mtp_chk_lg_ == nullptr &&
            (DPCT_CHECK_ERROR(mtp_chk_tok_ = sycl::malloc_device<int>(
                                  1, dpct::get_in_order_queue())) != 0 ||
             /* DPCT1048: The original value cudaHostAllocDefault is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
             DPCT_CHECK_ERROR(mtp_chk_h_ = sycl::malloc_host<int>(
                                  2, dpct::get_in_order_queue())) != 0 ||
             DPCT_CHECK_ERROR(mtp_chk_lg_ = sycl::malloc_device<float>(
                                  (size_t)(F->mtp_dv + F->mtp_dx),
                                  dpct::get_in_order_queue())) != 0)) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            mtp_chk_lg_ = nullptr; // (the CHECK off this boot: a partial
                                   // allocation leaves nothing to use)
            mtp_chk_tok_ = nullptr;
            mtp_chk_h_ = nullptr;
        } else {
            gf::MvJob c[2];
            c[0] = {ow.q, F->head_xq, F->head_x, mtp_chk_lg_, nullptr, 1.0f, ow.type, E, F->mtp_dv};
            if (ow.type == 0) c[0].w = ow.f32;
            int cn = 1;
            if (F->mtp_dx > 0) {
                c[1] = c[0];
                c[1].w = F->mtp_dx_w;
                c[1].y = mtp_chk_lg_ + F->mtp_dv;
                c[1].n_out = F->mtp_dx;
                cn = 2;
            }
            gf::mv(c, cn, s);
            gf::argmax(mtp_chk_lg_, n_rows, mtp_chk_tok_, s, sub ? F->mtp_dx_ids : nullptr, F->mtp_dv);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            s->memcpy(mtp_chk_h_, F->mtp_tok + step, sizeof(int));
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            s->memcpy(mtp_chk_h_ + 1, mtp_chk_tok_, sizeof(int));
            s->wait();
            static std::atomic<long> n_cmp{0}, n_diff{0};
            ++n_cmp;
            if (mtp_chk_h_[0] != mtp_chk_h_[1]) {
                ++n_diff;
                std::fprintf(stderr, "glm mtp head split check: step %d picks %d against the unsplit %d\n", step,
                             mtp_chk_h_[0], mtp_chk_h_[1]);
            } else if (n_cmp.load() == 1) {
                std::fprintf(stderr, "glm mtp head split check: on (a stop a step, debug)\n");
            }
        }
    }
    if (read_back) {
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        s->memcpy(F->mtp_tok_h + step, F->mtp_tok + step, sizeof(int));
        dpct::sync_barrier(F->ev_mtp, s);
    }
    return true;
}

// A sampled (not greedy) token from this half's logits, drawn on its own stream and read back through the pinned
// token word.  On the default stream the draw ended in a device-wide sync, which also waited for the tier copies in
// flight on the copy stream every sampled token - and on Windows / HIP lost the prompt after the first token (#6,
// found by jerem91150).  The stream holds this position's forward and nothing after it (the split's tail drains
// before it takes its next position), so the logits read are the ones just computed.
int Glm5Model::fast_sample(maya::kernels::SamplerParams &sp,
                           std::string &err) try {
    FastState* F = fast_;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    pick_tokens(sc_ + sc_logits, 1, sp, nullptr, 0, d_tok_, F->cs);
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    F->cs->memcpy(F->tok_h, d_tok_, sizeof(int));
    if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(F->cs->wait()), "glm sampler",
                          err) ||
        !F->route_ok(err)) return -1;
    return F->tok_h[0];
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// Speculative sampling's verify (decode_spec, MAYA_GLM_SPEC_SAMPLE=1): this half's logits and the draft its NextN
// block drew (mtp_tok, the list it was drawn from in spec_q) -> the draft with probability min(1, p/q), else a draw from
// max(0, p - q); distributed as fast_sample's draw.  Same stream, same read-back as fast_sample.
int Glm5Model::fast_sample_verify(maya::kernels::SamplerParams &sp,
                                  std::string &err) try {
    FastState* F = fast_;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    if (F->spec_q == nullptr) {
        err = "glm sampler (verify): no draft list";
        return -1;
    }
    maya::kernels::sample_verify(sc_ + sc_logits, 1, (int) g_.n_vocab, sp, (const maya::kernels::SpecList*) F->spec_q,
                                   F->mtp_tok, d_tok_, F->cs);
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    F->cs->memcpy(F->tok_h, d_tok_, sizeof(int));
    if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(F->cs->wait()),
                          "glm sampler (verify)", err) ||
        !F->route_ok(err)) return -1;
    return F->tok_h[0];
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// the bytes the expert pool may take from what is free.  The reserve: VRAM kept free beside the pool (the context's own
// growth is already allocated in the state arena) for the driver, the sampler, kernel launches' local memory and what
// is allocated after the pool (the verify windows' graphs), 700 MiB (1024 on a unified-memory APU), the config's
// --vram-reserve-mib (MAYA_GLM_RESERVE_MB) - a split's later GPUs --vram-reserve-later-mib (MAYA_GLM_RESERVE_LATER_MB)
// where it is set.  --expert-cache auto (the default) takes the rest; a number N (MAYA_GLM_EXPERT_CACHE) caps the
// first GPU's pool at N of its largest expert slots (the later GPUs keep auto).  On a small card whose default reserve
// would leave the pool short of its floor (floor_b: a route's experts and the spares in every layer), auto lowers the
// reserve to what leaves exactly that, down to 300 MiB, and the start says so (`adapted`); a reserve set by hand is
// kept.
// MAYA_GLM_POOL_GB caps the pool; MAYA_GLM_VRAM_GB=<n> behaves like a card with n GB (the cap counts everything
// this process already holds on the device, so the pool gets what such a card would have).  The prompt path and the
// layer split search size from the same number, before the pool is carved (a discrete card's: fast_setup prices a
// unified-memory APU's pool from its RAM).
Glm5Model::PoolBudget Glm5Model::pool_budget(size_t free_b, size_t total_b, int part, size_t floor_b, size_t slot_b,
                                             bool unified) {
    PoolBudget b;
    const char* later = part > 0 ? getenv("MAYA_GLM_RESERVE_LATER_MB") : nullptr;
    const char* r = later != nullptr && later[0] ? later : getenv("MAYA_GLM_RESERVE_MB");
    b.reserve_given = r != nullptr && r[0];
    b.reserve = (size_t) (b.reserve_given ? std::max(0LL, std::atoll(r)) : unified ? 1024 : 700) << 20;
    if (const char* ec = getenv("MAYA_GLM_EXPERT_CACHE"); ec != nullptr && part == 0)
        b.fixed = std::max(0LL, std::atoll(ec));   // ("auto": 0)
    if (!unified)
        std::tie(b.reserve, b.adapted) =
            glmfast::pool_reserve(free_b, b.reserve, b.reserve_given, b.fixed > 0, floor_b, (size_t) 300 << 20);
    if (unified) {
        // The runtime's free figure counts the model's reclaimable page cache as used: size from MemAvailable instead
        // (the same number fast_setup logs, before its expert_bytes cap - the prompt path sizes against this too).
        const int64_t ram = avail_ram_now();
        double head_gb = 16.0;
        if (const char* h = getenv("MAYA_GLM_RAM_HEADROOM_GB")) head_gb = std::max(0.0, std::atof(h));
        const size_t head = (size_t) (head_gb * 1073741824.0);
        if (ram > 0) {
            const size_t room = (size_t) ram > head ? (size_t) ram - head : 0;
            b.avail = room > b.reserve ? room - b.reserve : 0;
        } else {
            b.avail = free_b > b.reserve ? free_b - b.reserve : 0;   // (no /proc/meminfo: the old figure)
        }
    } else {
        b.avail = glmfast::expert_pool_budget(false, free_b, 0, b.reserve, 0, 0);
    }
    if (b.fixed > 0 && slot_b > 0) b.avail = std::min(b.avail, (size_t) b.fixed * slot_b);

    if (const char* cap = getenv("MAYA_GLM_POOL_GB"))
        b.avail = std::min(b.avail, (size_t) (std::atof(cap) * 1073741824.0));
    if (const char* vc = getenv("MAYA_GLM_VRAM_GB")) {
        const size_t cap = (size_t) (std::atof(vc) * 1073741824.0);
        const size_t used = total_b - free_b;
        b.avail = std::min(b.avail, cap > used + b.reserve ? cap - used - b.reserve : (size_t) 0);
    }
    return b;
}

// The prompt path's MMQ scratch pool (mmq::Context -> llama.cpp's CachingPool) allocates its buffers lazily, on the
// first product of a chunk, and never gives them back: they are the stream-k fixup tiles of the launch (one float
// buffer of block_nums x J x I, tens of MB, and the ids tables of the MoE path).  Nothing sizes them today, so they
// land on free VRAM - and at a 16,384-token chunk on the head card (56 slots/layer, 4.53 GB pool + 2.89 GB held, ~110
// MB free) the first MoE product's allocation failed and ggml_cuda_error aborted the engine mid-prompt.  The number is
// a worst case read off a chunk of that size (MAYA_GLM_MMQ_RESERVE_MB, see its log line): both fast_setup (the pool)
// and prefill_setup (the lendable the chunk is chosen against) subtract it, so the pool it sizes is the pool it gets.
size_t Glm5Model::mmq_scratch_reserve() {
    static const size_t r = [] {
        const char* v = getenv("MAYA_GLM_MMQ_RESERVE_MB");
        return v != nullptr ? (size_t) std::max(0LL, std::atoll(v)) << 20 : (size_t) 0;
    }();
    return r;
}

// this part's budget: the one above, less what pool_check found short of the reserve once it was written
Glm5Model::PoolBudget Glm5Model::part_budget(size_t free_b, size_t total_b, size_t floor_b, size_t slot_b) const {
    PoolBudget b = pool_budget(free_b, total_b, part_, floor_b, slot_b, fast_ != nullptr && fast_->unified_memory);
    b.avail = b.avail > pool_short_ ? b.avail - pool_short_ : 0;
    // (#1026) ... and what this PC's start and requests allocated after the pool before (late_read) - never below the
    // pool's floor for it: a card that small keeps the pool and says it is short
    if (late_ > 0 && !b.adapted) b.avail = std::max(b.avail > late_ ? b.avail - late_ : 0, std::min(b.avail, floor_b));
    return b;
}

// (#1026) the reserve held for the whole run: this part's figure from the pack's vram-late.txt (MAYA_GLM_LATE_FILE /
// MAYA_VRAM_LATE_FILE: another file, =none: not kept; MAYA_GLM_LATE_MB / MAYA_VRAM_LATE_MB=n: n MiB, 0 the reserve
// alone), before the pool is carved.  The default reserve keeps v1.1.73's pool unless the figure uses it up; a card
// whose default reserve was lowered for the pool's floor (adapted) keeps it as it is.  A unified-memory APU (its pool
// is sized from RAM) is not measured.
void Glm5Model::late_read(size_t free_b, size_t total_b, size_t floor_b,
                          size_t slot_b) try {
    late_on_ = false;
    late_ = 0;
    if (fast_ == nullptr || fast_->unified_memory) return;
    const PoolBudget b = pool_budget(free_b, total_b, part_, floor_b, slot_b, false);
    dpct::device_info pr{};
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    if (DPCT_CHECK_ERROR(dpct::get_device(dev_).get_device_info(pr)) !=
        0)(void) 0;
    char buf[512];
    const char* ec = getenv("MAYA_GLM_EXPERT_CACHE");
    std::snprintf(
        buf, sizeof buf,
        "glm late|%s %x:%x %zu MiB|part %d of %d|pack %s|ctx %lld seqs %d "
        "cache %s reserve "
        /* DPCT1051: SYCL does not support a device property functionally compatible with pciBusID. It was migrated to -1. You may need to adjust the value of -1 for the specific device. */
        "%zu",
        pr.get_name(), (unsigned)-1, (unsigned)pr.get_device_id(),
        total_b >> 20, part_, n_parts_, pack_dir_.c_str(), (long long)max_ctx_,
        seq_count(), ec ? ec : "auto", b.reserve >> 20);
    late_key_ = buf;
    late_res_ = b.reserve;
    // (#1156: an AMD setup's own reserve is the default one - the default rule beside it)
    const bool asked = maya::vramlate::asked(b.reserve_given, b.reserve);
    late_given_ = asked;
    late_on_ = true;
    const std::string file = maya::vramlate::file_of(pack_dir_, "MAYA_GLM_LATE_FILE");
    const int64_t fixed = maya::vramlate::fixed_of("MAYA_GLM_LATE_MB");
    if (fixed >= 0) {
        late_ = (size_t) fixed << 20;
    } else if (!file.empty()) {
        const std::string v = maya::vramlate::get(file, late_key_);
        late_kept_ = v.empty() ? 0 : (size_t) std::max(0LL, std::atoll(v.c_str())) << 20;
        late_ = b.adapted ? 0 : std::min(maya::vramlate::kept_for(late_kept_, b.reserve, asked),
                                         maya::vramlate::cap_of(total_b));
    }
    // (what the pool can give up above its floor: a pool already there keeps no more free, and its start is not said
    //  short - a restart would not help)
    const size_t avail0 = b.avail > pool_short_ ? b.avail - pool_short_ : 0;
    late_room_ = b.adapted ? 0 : avail0 > floor_b ? avail0 - floor_b : 0;
    if (late_ > late_room_) {
        std::fprintf(stderr, "glm fast: CUDA%d the expert pool is at its floor: %zu of the %zu MiB measured can be kept "
                             "free beside the reserve on this card\n", dev_, late_room_ >> 20, late_ >> 20);
        late_ = late_room_;
    }
    if (late_ > 0)
        std::fprintf(stderr, "glm fast: CUDA%d keeps %zu MiB free beside the %zu MiB reserve%s\n", dev_, late_ >> 20,
                     b.reserve >> 20, maya::vramlate::why(fixed >= 0, asked).c_str());
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

int Glm5Model::late_check_part(bool loaded) try {
    if (!late_on_) return 0;
    size_t fr = 0, tot = 0;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    /* DPCT1106: 'cudaMemGetInfo' was migrated with the Intel extensions for device information which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    if (DPCT_CHECK_ERROR(dpct::get_current_device().get_memory_info(fr, tot)) !=
        0) {
        /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
        (void)0;
        return 0;
    }
    const size_t res = pool_b_.reserve > 0 ? pool_b_.reserve : late_res_;   // (the reserve the pool was carved with)
    if (loaded)
        std::fprintf(stderr, "glm fast: CUDA%d: %zu MiB of VRAM free with everything loaded (the reserve %zu MiB%s)\n",
                     dev_, fr >> 20, res >> 20,
                     late_ > 0 ? (", " + std::to_string(late_ >> 20) + " MiB more kept beside it").c_str() : "");
    if (maya::vramlate::fixed_of("MAYA_GLM_LATE_MB") >= 0) return 0;
    maya::vramlate::Gpu lg{late_, late_kept_, late_fr_min_};
    const maya::vramlate::Step st = maya::vramlate::check(lg, fr, tot, res, late_given_, late_room_ - std::min(late_room_, late_));
    late_fr_min_ = lg.fr_min, late_kept_ = lg.kept;
    if (!st.moved) return 0;
    const std::string file = maya::vramlate::file_of(pack_dir_, "MAYA_GLM_LATE_FILE");
    if (st.short_)
        std::fprintf(stderr, "glm fast: WARNING - CUDA%d: %zu MiB free, short of the %zu MiB reserve - the next start "
                             "keeps %lld MiB free beside it for what the start and the requests allocate after the "
                             "expert pool%s\n", dev_, fr >> 20, res >> 20, (long long) (st.want >> 20),
                     file.empty() ? " (MAYA_GLM_LATE_FILE=none: not kept)" : "");
    if (!file.empty()) maya::vramlate::put(file, late_key_, std::to_string(st.want >> 20));
    return loaded && st.short_ && !file.empty() ? (int) (st.want >> 20) : 0;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

int Glm5Model::late_check(bool loaded) try {
    int cur = 0;
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    if (DPCT_CHECK_ERROR(cur = dpct::get_current_device_id()) != 0)(void) 0;
    int short_mib = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) short_mib = std::max(short_mib, m->late_check_part(loaded));
    /* DPCT1093: The "cur" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(cur);
    return short_mib;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// --expert-cache auto: the budget is checked once it is WRITTEN.  Under Windows' WDDM an allocation is resident only
// once it is touched, and the free figure read before it can be ~1 GB high; a pool sized from it fills the card, and
// there an over-full card pages to system RAM instead of failing - the start looks normal and decode is several times
// slower (a verify window can wait on a page-in for good).  So the budget is allocated in 1 GiB pieces, zeroed, and
// the free VRAM read again: short of the reserve, the budget gives back the difference (the first two reads of nearly
// nothing free 1 GiB each, later ones a quarter) and is checked again, at most six times.  A piece the driver refuses
// (Windows also charges VRAM to the commit, RAM + page file) ends the budget at what it gave.  What was found short
// stays in pool_short_, so the prompt path's chunk and the pool are sized from the same figure.  A fixed
// --expert-cache N and a unified-memory APU (its budget is RAM's) are not checked.  MAYA_GLM_POOL_CHECK=0: off.
// Nor is a budget beyond all the pool can ever take (all_b: every expert of this part's layers with the spares and a
// prompt's room): such a pool cannot fill the card, and writing the whole budget - a Windows APU's carve-out, a Radeon
// 8065S's ~157 GB for Maya-S's ~106 - three times over took a start from ~60 to ~120 s.
#if defined(MAYA_USE_HIP) && defined(_WIN32)
// The dedicated video memory DXGI reports for the adapter with this HIP device's LUID (an APU: its carve-out), 0 when
// unknown.  MAYA_GLM_APU_DEDICATED_GB=<n> sets it (a test: a smaller carve-out), =0 turns the cap below off.
static size_t win_dedicated_bytes(int dev) {
    if (const char* v = getenv("MAYA_GLM_APU_DEDICATED_GB")) return (size_t) (std::atof(v) * 1073741824.0);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        (void)0;
        return 0;
    }
    return (size_t) maya::platform::dedicated_bytes(prop.luid);
}
#endif

void Glm5Model::pool_check(size_t floor_b, size_t slot_b, size_t all_b) try {
    if (fast_ == nullptr || fast_->unified_memory) return;
    if (const char* v = getenv("MAYA_GLM_POOL_CHECK"); v != nullptr && std::atoi(v) == 0) return;
    constexpr size_t kPiece = (size_t) 1 << 30;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    // An APU's GPU memory (Windows sizes its carve-out like a card's) is not checked either: there the frees of a
    // whole-budget write land late, and a Radeon 8065S's third write under --parallel 2 got none of its 154 GB - the
    // budget went with it and the start failed
    int integrated = 0;
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    if (DPCT_CHECK_ERROR(integrated =
                             dpct::get_device(dev_).get_integrated()) != 0) 0;
#if defined(MAYA_USE_HIP) && defined(_WIN32)
    // ... but it is kept within its DEDICATED memory: HIP's total there is the carve-out plus ~12 GB of shared system
    // memory, and a pool that fills into the shared part pages under Windows - a 96 GB carve-out with v1.1.10's
    // complete pool held 13.1 + 89.5 GB, and 8K-token prompts ran at 62 instead of 159 tok/s (#206).  What is in use
    // now (the dense weights, the state, the prompt path's room) and the pool's budget stay under the dedicated memory
    // less the reserve; the rest is short, as a written check's finding is.
    if (integrated != 0) {
        const size_t ded = win_dedicated_bytes(dev_);
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const PoolBudget b = part_budget(free_b, total_b, floor_b, slot_b);
        const size_t used = total_b - free_b, limit = ded > b.reserve ? ded - b.reserve : 0;
        if (ded > 0 && ded < total_b && b.fixed == 0 && used + b.avail > limit) {
            const size_t give = std::min(b.avail, used + b.avail - limit);
            pool_short_ += give;
            std::fprintf(stderr, "glm fast: CUDA%d Windows gives this APU's GPU %.2f GB of dedicated memory (HIP counts "
                                 "%.2f GB with shared memory): the expert pool stays within it, %.2f GB less\n",
                         dev_, (double) ded / 1073741824.0, (double) total_b / 1073741824.0,
                         (double) give / 1073741824.0);
        }
        // ... and within Windows' commit (RAM + page file), which every allocation on the APU's GPU is charged to
        // (DeepSeek's engine measured it: ds4_model.cu, commit_room) - with a page file smaller than the GPU's share
        // the pool took the commit the other programs need, or the driver refused it and the start failed.  The pool
        // keeps within what may still be committed less max(8 GB, 10% of the RAM), never below its floor; the experts
        // that keeps off the GPU are said here and to the server (commit_capped: NOTE / INFO gpu_commit_capped_gb, as
        // DeepSeek's), with the page file that keeps them on it.  MAYA_GLM_COMMIT_CAP_GB=<n> (a test): at most n GB
        // more may be committed.
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof ms;
        if (GlobalMemoryStatusEx(&ms)) {
            // (+ what a page file Windows manages may still grow by: commit_growth)
            size_t can = (size_t) ms.ullAvailPageFile + (size_t) maya::platform::commit_growth(ms.ullTotalPhys);
            if (const char* v = getenv("MAYA_GLM_COMMIT_CAP_GB")) can = std::min(can, (size_t) (std::atof(v) * 1e9));
            const PoolBudget b2 = part_budget(free_b, total_b, floor_b, slot_b);   // (the dedicated cap's included)
            const auto cap = glmfast::commit_pool_cap(b2.avail, floor_b, all_b, can, (size_t) ms.ullTotalPhys);
            if (cap.first < b2.avail) {
                pool_short_ += b2.avail - cap.first;
                commit_kept_ = cap.second;
                commit_limit_ = (size_t) ms.ullTotalPageFile;
                commit_ram_ = (size_t) ms.ullTotalPhys;
                const double gb = 1e9, margin = (double) glmfast::commit_margin(commit_ram_);
                const double room = std::max(0.0, (double) can - margin);   // (what the experts may still commit)
                if (cap.second > 0) {
                    const size_t hint = glmfast::pagefile_hint_gib(commit_limit_, commit_ram_, commit_kept_);
                    std::fprintf(stderr, "glm fast: CUDA%d WARNING: %.1f GB of experts stay off the GPU - Windows charges "
                                         "the GPU's memory to its commit (RAM + page file) and can commit only %.1f GB "
                                         "more for them (%.0f GB kept for the other programs). A page file of %zu GB "
                                         "(%zu MB; now %.0f GB) keeps them on the GPU: System > About > Advanced system "
                                         "settings > Performance > Advanced > Virtual memory, then restart\n",
                                 dev_, (double) cap.second / gb, room / gb, margin / gb, hint, hint * 1024,
                                 (double) (commit_limit_ > commit_ram_ ? commit_limit_ - commit_ram_ : 0) / 1073741824.0);
                } else {
                    std::fprintf(stderr, "glm fast: CUDA%d the expert pool stays within Windows' commit (%.1f GB more "
                                         "for it, %.0f GB kept for the other programs): its budget %.2f GB less, every "
                                         "expert still fits\n",
                                 dev_, room / gb, margin / gb, (double) (b2.avail - cap.first) / 1073741824.0);
                }
            }
        }
        return;
    }
#else
    if (integrated != 0) return;
#endif
    size_t free_b = 0, total_b = 0;
    /* DPCT1106: 'cudaMemGetInfo' was migrated with the Intel extensions for device information which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    dpct::get_current_device().get_memory_info(free_b, total_b);
    int zero_reads = 0;
    for (int attempt = 0; attempt < 6; ++attempt) {
        const PoolBudget b = part_budget(free_b, total_b, floor_b, slot_b);
        if (b.fixed > 0 || b.avail == 0) return;
        if (attempt == 0 && all_b > 0 && b.avail >= all_b) return;
        std::vector<void*> got;
        size_t have = 0;
        while (have < b.avail) {
            const size_t sz = std::min(kPiece, b.avail - have);
            void* p = nullptr;
            if (DPCT_CHECK_ERROR(p = (void *)sycl::malloc_device(
                                     sz, dpct::get_in_order_queue())) != 0) {
                /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                break;
            }
            dpct::get_in_order_queue().memset(p, 0, sz).wait();
            got.push_back(p);
            have += sz;
        }
        dpct::get_current_device().queues_wait_and_throw();
        if (have == 0) {
            // nothing to write at all: not a card that is short, but frees of a write before that have not landed -
            // the budget stays as it is (giving it all back left a start no pool)
            std::fprintf(stderr, "glm fast: CUDA%d the expert pool's check got no memory to write: the budget stays "
                                 "%.2f GB\n", dev_, (double) b.avail / 1073741824.0);
            return;
        }
        size_t fr = 0, tot = 0;
        /* DPCT1106: 'cudaMemGetInfo' was migrated with the Intel extensions for device information which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        dpct::get_current_device().get_memory_info(fr, tot);
        for (void *p : got)
            DPCT_CHECK_ERROR(sycl::free((void *) p, dpct::get_in_order_queue()));
#if defined(MAYA_USE_HIP) && !defined(_WIN32)
        // (#899) Linux HIP: the frees above can land late - the free VRAM read just after them still counted the
        // whole budget as in use, and the pool fast_setup sized next found 0 slots a layer (2x RX 9070, the head
        // part).  Wait until the free figure is back (within 256 MiB of the read before the write; a sync and a tiny
        // write each 5 ms, at most MAYA_GLM_POOL_CHECK_WAIT_MS, default 10000; 0: no wait).  CUDA builds: unchanged.
        {
            int wait_ms = 10000;
            if (const char* v = getenv("MAYA_GLM_POOL_CHECK_WAIT_MS")) wait_ms = std::max(0, std::atoi(v));
            void* probe = nullptr;
            if (cudaMalloc(&probe, 256) != cudaSuccess) {
                (void)0;
                probe = nullptr;
            }
            int polls = 0;
            const auto t0 = std::chrono::steady_clock::now();
            const size_t now = glmfast::await_check_frees(
                free_b, (size_t) 256 << 20, wait_ms / 5,
                [&] {
                    cudaDeviceSynchronize();
                    size_t f = 0, t = 0;
                    cudaMemGetInfo(&f, &t);
                    return f;
                },
                [&] {
                    if (probe != nullptr) cudaMemset(probe, 0, 256);   // (a submission retires the queue's old work)
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                },
                polls);
            if (probe != nullptr) cudaFree(probe);
            if (polls > 0) {
                const long long ms = (long long) std::chrono::duration_cast<std::chrono::milliseconds>(
                                         std::chrono::steady_clock::now() - t0).count();
                if (now + ((size_t) 256 << 20) >= free_b)
                    std::fprintf(stderr, "glm fast: CUDA%d the expert pool's check: its %.2f GB came back as free "
                                         "VRAM %lld ms after it was freed\n", dev_, (double) have / 1073741824.0, ms);
                else
                    std::fprintf(stderr, "glm fast: CUDA%d WARNING the expert pool's check: %.2f GB of its %.2f GB "
                                         "still read as in use %lld ms after it was freed (MAYA_GLM_POOL_CHECK=0 skips "
                                         "the check)\n", dev_, (double) (free_b - now) / 1073741824.0,
                                 (double) have / 1073741824.0, ms);
            }
        }
#endif
        // MAYA_GLM_POOL_CHECK_TEST_MB=N (a test): the free figure read before the budget ran N MiB high, as Windows'
        if (const char* t = getenv("MAYA_GLM_POOL_CHECK_TEST_MB")) {
            const size_t hi = (size_t) std::max(0LL, std::atoll(t)) << 20;
            fr = fr > hi ? fr - hi : 0;
        }
        const size_t give = glmfast::pool_give_back(b.avail, have, fr, b.reserve, zero_reads);
        if (give == 0) return;
        pool_short_ += give;
        if (have < b.avail)
            std::fprintf(stderr, "glm fast: CUDA%d the driver gave %.2f of the expert pool's %.2f GB (%zu MiB free then, "
                                 "reserve %zu MiB): %.2f GB less\n", dev_, (double) have / 1073741824.0,
                         (double) b.avail / 1073741824.0, fr >> 20, b.reserve >> 20, (double) give / 1073741824.0);
        else
            std::fprintf(stderr, "glm fast: CUDA%d only %zu MiB free once the expert pool's %.2f GB are written "
                                 "(reserve %zu MiB): %.2f GB less\n", dev_, fr >> 20, (double) b.avail / 1073741824.0,
                         b.reserve >> 20, (double) give / 1073741824.0);
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

std::vector<Glm5Model::PoolVram> Glm5Model::pool_vram() const {
    std::vector<PoolVram> v;
    for (const Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
        if (m->fast_ != nullptr)
            v.push_back({m->dev_, (int) (m->pool_b_.reserve >> 20), m->pool_b_.adapted, m->pool_b_.fixed});
    return v;
}

std::pair<size_t, size_t> Glm5Model::commit_capped() const {
    size_t kept = 0, limit = 0, ram = 0;
    for (const Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
        if (m->commit_kept_ > 0) {
            kept += m->commit_kept_;
            limit = m->commit_limit_;
            ram = m->commit_ram_;
        }
    return {kept, kept > 0 ? glmfast::pagefile_hint_gib(limit, ram, kept) : 0};
}

// The floor a lend leaves the pool: a layer keeps one route's experts and the device's spares, +2 for the token that
// lands as the loan is taken back (Strata's number, the same in the prompt path's sizing, the lend and its refusal).
// MAYA_GLM_PREFILL_KEEP=<slots> lowers it - the prompt path's buffers then take more of the pool and the chunk
// grows, at the resident cache's expense (the tail still serves decode between prompts); route + spares is the floor
// the pool's own sizing needs (fast_setup's `need`), so a smaller number is clamped up, not obeyed.
int Glm5Model::pool_keep(int n_exp_used) {
    const int floor_slots = n_exp_used + gf::kSpares;
    int keep = floor_slots + 2;
    if (const char* v = getenv("MAYA_GLM_PREFILL_KEEP")) {
        const int want = std::atoi(v);
        if (want > 0) keep = std::max(floor_slots, want);
    }
    return keep;
}

bool Glm5Model::has_mtp() const {
    for (const Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
        if (m->fast_ != nullptr && m->mtp_il_ >= 0) return true;
    return false;
}

int Glm5Model::mtp_draft(int32_t next_tok, std::string& err) {
    Glm5Model* t = nullptr;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
        if (m->fast_ != nullptr && m->mtp_il_ >= 0) t = m;
    if (t == nullptr) return -1;
    /* DPCT1093: The "t->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(t->dev_);
    // between tokens: the draft block's routes go through the same tiers, so the boundary runs first
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    if (!t->fast_boundary(err)) { dpct::select_device(dev_); return -1; }
    // (the vocabulary everywhere but on a two-GPU split, whatever the answer's script: the prompt's cache fill and the
    // tests read this draft, not a decode; MAYA_GLM_MTP_FULL_HEAD=1 still asks for the whole head)
    static const bool full_head = maya::platform::env_switch("MAYA_GLM_MTP_FULL_HEAD");
    if (!t->fast_mtp(t->pos_ - 1, next_tok, err, 0, t->n_parts_ != 2 && !full_head)) {
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        return -1;
    }
    if (!glmfast::wait_event(t->fast_->ev_mtp, "glm mtp completion", err) || !t->fast_->route_ok(err)) {
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        return -1;
    }
    const int d = t->fast_->mtp_tok_h[0];
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    if (gf::launch_errors() > 0) {
        err = "glm mtp: a kernel launch failed (see stderr)";
        return -1;
    }
    return d;
}

// ---------------------------------------------------------------- pipelined speculative decode (two halves + NextN)
// The two halves of a split take turns on one token, so each GPU idles half the time.  With the NextN block's draft
// for the token after next, the HEAD half runs that draft while the TAIL half finishes the current token: when the
// tail's token equals the draft, the head's work stands and both GPUs stay busy (a token costs the slower half);
// when it differs, the head restores its recurrent states (saved before the speculative token) and reruns the
// position with the real token.  Only the head speculates - the tail, the NextN block and the sampler see confirmed
// tokens only - so the output is exactly what the token-at-a-time decode would produce for the same samples.
bool Glm5Model::spec_ready() const {
    if (fast_ == nullptr || split_next_ == nullptr || maya::platform::env_switch("MAYA_GLM_NO_SPEC")) return false;
    if (glmspec::spec_bench_off()) return false;   // glm-dsa B15.7: no MTP drafts under random routing (bench mode)
    const Glm5Model* last = this;
    for (const Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->fast_ == nullptr) return false;
        last = m;
    }
    return last->mtp_il_ >= 0;
}

int Glm5Model::spec_win_mode() const try {
    const char* e = getenv("MAYA_GLM_SPEC_WIN");
    if (e != nullptr && e[0] != '\0') return std::atoi(e) != 0 ? 1 : 0;
#if defined(MAYA_USE_HIP)
    return 0;
#else
    // (#235) a split of three or more parts decodes as two groups that take turns; the pipelined window keeps every
    // part busy.  Volta only: every other GPU keeps the two-group decode and its tokens
    if (g_.arch == GlmArch::GlmDsa || !g_.mhc() || n_parts_ < 3 || (int) split_devs_.size() != n_parts_) return 0;
    for (const int d : split_devs_) {
        int major = 0, minor = 0;
        if (DPCT_CHECK_ERROR(major = dpct::get_device(d).get_major_version()) !=
                0 ||
            DPCT_CHECK_ERROR(minor = dpct::get_device(d).get_minor_version()) !=
                0 ||
            major != 7 || minor != 0)
            return 0;
    }
    return 1;
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Glm5Model::spec_plain_turn() {
    if (g_.arch != GlmArch::GlmDsa || !spec_ready()) return false;
    int n = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) ++n;
    if (!glmspec::tune_plain_turn(n, getenv("MAYA_GLM_SPEC_HEAD"))) return false;
    spec_plain_live_ = true;
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "glm spec tune: this decode goes token by token (MAYA_GLM_SPEC_TUNE_PLAIN: no drafting is "
                             "one of the measured candidates)\n");
    }
    return true;
}

// (only after spec_plain_turn said yes: any other plain loop leaves the tuner's clock alone)
void Glm5Model::spec_plain_end(int64_t produced) {
    if (!spec_plain_live_) return;
    spec_plain_live_ = false;
    glmspec::tune_end(produced);
}

Glm5Model* Glm5Model::spec_head_last() {
    int n = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) ++n;
    const int h = spec_head_parts(n, g_.arch == GlmArch::GlmDsa);
    Glm5Model* m = this;
    for (int i = 1; i < h; ++i) m = m->split_next_.get();
    return m;
}

Glm5Model* Glm5Model::spec_tail_last() {
    Glm5Model* m = this;
    while (m->split_next_) m = m->split_next_.get();
    return m;
}

bool Glm5Model::hop_to_next(Glm5Model* B, int64_t p, std::string& err) {
    const size_t hop = glmres::res_hop_bytes(g_);   // glm-dsa B2.3
    FastState* FA = fast_;
    FastState* FB = B->fast_;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    FA->cs->memcpy(FA->hop_h, state_, hop);
    dpct::sync_barrier(FA->ev_hop, FA->cs);
    /* DPCT1093: The "B->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(B->dev_);
    B->pos_ = p + 1;
    maya::gpuport::stream_wait_event(FB->cs, FA->ev_hop);
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    FB->cs->memcpy(B->state_, FA->hop_h, hop);
    return B->fast_layers(p, true, err);
}

// one recurrent layer's saved state: S (d_inner x head_dim) then the conv histories (3 x d_inner x (d_conv - 1))
static size_t spec_kda_run(const Glm5Geometry& g) {
    return ((size_t) g.d_inner() * g.kda_head_dim + (size_t) 3 * g.d_inner() * (g.d_conv - 1)) * sizeof(float);
}

// this part's share of the head's saved recurrent states (0: nothing recurrent here, so every caller may skip it)
size_t Glm5Model::spec_kda_bytes() const {
    int n_rec = 0;
    for (int il = l0_; il < l1_; ++il) n_rec += g_.is_recr(il);
    return (size_t) n_rec * spec_kda_run(g_);
}

// the same backup, taken at setup instead of on the spec path's first decode step: by then the pool holds all but the
// reserve, and the reserve is not all allocatable - the driver's own cost for a pool this size comes out of it, so a
// malloc a 700 MB reserve still satisfied fails at 200 (measured: a probe process could not even make a CUDA context).
// win_reserve takes a DFlash drafter's this way; a NextN block's head group takes its here, before the pools are sized.
bool Glm5Model::spec_kda_reserve(std::string &err) try {
    const size_t bytes = spec_kda_bytes();
    if (bytes == 0 || kda_bak_ != nullptr) return true;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    if (DPCT_CHECK_ERROR(kda_bak_ = (float *)sycl::malloc_device(
                             bytes, dpct::get_in_order_queue())) != 0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        kda_bak_ = nullptr;
        err = "glm spec: the recurrent-state backup did not allocate";
        return false;
    }
    std::fprintf(stderr, "glm spec: CUDA%d the head's recurrent-state backup (%.0f MB) before the expert pool\n", dev_,
                 (double) bytes / 1048576.0);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// the head's KDA states (S + conv history of every recurrent layer here: one contiguous run each) <-> kda_bak_
bool Glm5Model::spec_kda_copy(bool restore, bool parallel) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    if (restore && F->dsa) glmdsa::mixer_rollback(*F->dsa);   // glm-dsa B11.2: no stale selection after a rejected draft
    kda_bak_cur_ = false;
    const size_t bytes = spec_kda_bytes();
    if (bytes == 0) return true;
    if (kda_bak_ == nullptr &&
        DPCT_CHECK_ERROR(kda_bak_ = (float *)sycl::malloc_device(
                             bytes, dpct::get_in_order_queue())) != 0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        kda_bak_ = nullptr;
        return false;
    }
    // MAYA_GLM_KDA_BAK_PARALLEL=1 (A/B): the round's backup on this part's side stream - ev_bak_go orders it after
    // everything cs has queued (the last round's commit replay included), ev_bak_done joins it back onto cs right
    // here, so the copy overlaps whatever cs still has to run (the previous round's late tokens) instead of
    // serializing at the round head; every later cs enqueue - the round's first KDA write, the commit's replay,
    // a restore - sees the finished backup exactly as the on-stream copy's.  Not ready: the copy on cs, as before
    static const bool par = [] {
        const char* v = getenv("MAYA_GLM_KDA_BAK_PARALLEL");
        return v != nullptr && std::atoi(v) != 0;
    }();
    dpct::queue_ptr dst = F->cs;
    if (parallel && par && !restore &&
        F->cs_bak == &dpct::get_in_order_queue()) {
        /* DPCT1025: The SYCL queue is created ignoring the flag and priority options. */
        if (DPCT_CHECK_ERROR(
                F->cs_bak = dpct::get_current_device().create_queue(true)) ==
                0 &&
            DPCT_CHECK_ERROR(F->ev_bak_go = new sycl::event()) == 0 &&
            DPCT_CHECK_ERROR(F->ev_bak_done = new sycl::event()) == 0) {
            dpct::sync_barrier(F->ev_bak_go, F->cs);
            maya::gpuport::stream_wait_event(F->cs_bak, F->ev_bak_go);
            dst = F->cs_bak;
        } else {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            F->cs_bak = &dpct::get_in_order_queue(); // (no side stream: the
                                                     // backup on cs, as before)
        }
    }
    const size_t run = spec_kda_run(g) / sizeof(float);
    int k = 0;
    for (int il = l0_; il < l1_; ++il)
        if (g.is_recr(il)) {
            float* live = state_ + kda_S_[(size_t) il];
            float* bak = kda_bak_ + (size_t) k++ * run;
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            dst->memcpy(restore ? live : bak, restore ? bak : live,
                        run * sizeof(float));
        }
    if (dst != F->cs) {
        dpct::sync_barrier(F->ev_bak_done, dst);
        maya::gpuport::stream_wait_event(F->cs, F->ev_bak_done);
    }
    return true;
}

// the head half's layers for (p, token); the residual rows go to hop slot p & 1 (spec_ev_hop_ marks them)
bool Glm5Model::spec_head(int64_t p, int32_t token, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    static const bool sprof = getenv("MAYA_GLM_SPEC_PROF") != nullptr;
    auto t0 = std::chrono::steady_clock::now();
    const auto lap = [&](int i) {
        if (!sprof) return;
        const auto t = std::chrono::steady_clock::now();
        spec_t_[i] += std::chrono::duration<double, std::milli>(t - t0).count();
        t0 = t;
    };
    Glm5Model* hl = spec_head_last();
    // sync the FIRST head part (this) and enqueue its layers BEFORE waiting for the later head parts (hl): on a wrong
    // draft, CUDA0 finishes the redo q+2 ~8 ms before CUDA1 finishes q+2, so CUDA0 can start q+3 immediately in
    // parallel with CUDA1's q+2 pass using double-buffered hop slot hsl = spec_n_ & 1
    if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(F->cs->wait()), "glm spec head sync",
                          err) ||
        !F->route_ok(err)) return false;
    // MAYA_GLM_SPEC_CANCEL: a speculative pass (decode_spec says so) reads the live word before every layer; it is
    // set now, with the stream idle, so no earlier pass reads it any more.  Other passes (a redo, the confirmed token's)
    // have no gates and never skip.  A head group of one GPU only (decode_spec checks)
    const bool cancellable = F->spec_cancellable && hl == this && F->spec_live_h != nullptr && F->spec_skip_d != nullptr;
    F->spec_cancellable = false;
    if (cancellable) {
        *(volatile int*) F->spec_live_h = 1;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    lap(0);
    if (sprof) {
        if (spec_ev_[0] == nullptr)
            for (auto &e : spec_ev_) DPCT_CHECK_ERROR(e = new sycl::event());
        else if (spec_ev_live_) {
            float ms = 0.0f;
            ms = (spec_ev_[1]
                      ->get_profiling_info<
                          sycl::info::event_profiling::command_end>() -
                  spec_ev_[0]
                      ->get_profiling_info<
                          sycl::info::event_profiling::command_start>()) /
                 1000000.0f;
            spec_dev_ms_ += ms;
            ++spec_dev_n_;
        }
        if (spec_ev_live_) {
            float gap = 0.0f;
            dpct::sync_barrier(
                spec_ev_[2], F->cs); // now: the gap since the last token ended
            spec_ev_[2]->wait_and_throw();
            gap = (spec_ev_[2]
                       ->get_profiling_info<
                           sycl::info::event_profiling::command_end>() -
                   spec_ev_[1]
                       ->get_profiling_info<
                           sycl::info::event_profiling::command_start>()) /
                  1000000.0f;
            spec_gap_ms_ += gap;
        }
        dpct::sync_barrier(spec_ev_[0], F->cs);
    }
    if (F->prof_on) F->collect();
    if (!fast_boundary(err)) return false;
    lap(1);
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
    tt->to_float(pack_emb_src_ + (size_t) token * ggml_row_size((ggml_type) pack_emb_type_, g.n_embd), F->emb_h,
                 g.n_embd);
    if (const float* img = image_row(p)) std::memcpy(F->emb_h, img, (size_t) g.n_embd * sizeof(float));   // an image
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    F->cs->memcpy(F->emb, F->emb_h, (size_t)g.n_embd * sizeof(float));
    glmres::res_embed(g, F->emb, state_, F->cs);   // glm-dsa B2.3
    lap(2);
    if (cancellable) {
        F->spec_gate = true;            // a skip_gate before each layer ...
        gf::set_skip(F->spec_skip_d);   // ... and this pass's heavy kernels read its flag
    }
    const bool layers_ok = fast_layers(p, false, err);
    if (cancellable) {
        F->spec_gate = false;
        gf::set_skip(nullptr);
    }
    if (!layers_ok) return false;
    const size_t hop = (size_t) g.hc * g.n_embd * sizeof(float);
    const int hsl = (int) (spec_n_ & 1);
    const int sl = (int) (p & 1);
    if (this != hl) {
        // hand off to the next head part through this part's double-buffered hop slot hsl (alternates every spec_head
        // call, including redos at the same p, so CUDA0's next call never overwrites the slot CUDA1 is still reading)
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        F->cs->memcpy(spec_hop_h_[hsl], state_, hop);
        dpct::sync_barrier(spec_ev_hop_[hsl], F->cs);
        Glm5Model* prev = this;
        for (Glm5Model* m = split_next_.get(); m != nullptr && m != hl->split_next_.get();
             prev = m, m = m->split_next_.get()) {
            FastState* Fm = m->fast_;
            /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(m->dev_);
            if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(Fm->cs->wait()),
                                  "glm spec head part sync", err) ||
                !Fm->route_ok(err)) return false;
            if (Fm->prof_on) Fm->collect();
            if (!m->fast_boundary(err)) return false;
            m->pos_ = p + 1;
            maya::gpuport::stream_wait_event(Fm->cs, prev->spec_ev_hop_[hsl]);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            Fm->cs->memcpy(m->state_, prev->spec_hop_h_[hsl], hop);
            if (!m->fast_layers(p, true, err)) return false;
            const int out_sl = (m == hl) ? sl : hsl;
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            Fm->cs->memcpy(m->spec_hop_h_[out_sl], m->state_, hop);
            dpct::sync_barrier(m->spec_ev_hop_[out_sl], Fm->cs);
        }
    } else {
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        hl->fast_->cs->memcpy(hl->spec_hop_h_[sl], hl->state_, hop);
        dpct::sync_barrier(hl->spec_ev_hop_[sl], hl->fast_->cs);
    }
    lap(3);
    ++spec_n_;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    if (sprof) {
        dpct::sync_barrier(spec_ev_[1], F->cs);
        spec_ev_live_ = true;
    }
    return true;
}

// the tail half (this) for position p: waits on the head's hop slot ON THE DEVICE, then its layers, the head and the
// argmax/sampler (tok_h after ev_done)
bool Glm5Model::spec_tail(Glm5Model *head, int64_t p, std::string &err) try {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    static const bool sprof = getenv("MAYA_GLM_SPEC_PROF") != nullptr;
    auto t0 = std::chrono::steady_clock::now();
    const auto lap = [&](int i) {
        if (!sprof) return;
        const auto t = std::chrono::steady_clock::now();
        spec_t_[i] += std::chrono::duration<double, std::milli>(t - t0).count();
        t0 = t;
    };
    if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(F->cs->wait()), "glm spec tail sync",
                          err)) return false;
    lap(0);
    if (F->prof_on) F->collect();
    if (!fast_boundary(err)) return false;
    lap(1);
    ++spec_n_;
    pos_ = p + 1;
    const int sl = (int) (p & 1);
    const size_t hop = (size_t) g.hc * g.n_embd * sizeof(float);
    if (sprof) {
        if (spec_ev_[0] == nullptr)
            for (auto &e : spec_ev_) DPCT_CHECK_ERROR(e = new sycl::event());
        else if (spec_ev_live_) {
            float ms = 0.0f;
            ms = (spec_ev_[1]
                      ->get_profiling_info<
                          sycl::info::event_profiling::command_end>() -
                  spec_ev_[0]
                      ->get_profiling_info<
                          sycl::info::event_profiling::command_start>()) /
                 1000000.0f;
            spec_dev_ms_ += ms;
            ++spec_dev_n_;
        }
    }
    // enqueue this first tail part's (CUDA2's) layers BEFORE syncing the later tail parts (CUDA3): CUDA3 is busy
    // running fast_mtp for ~1.8 ms, and enqueueing CUDA2 first lets CUDA2 run its layers simultaneously with CUDA3's
    // fast_mtp pass
    maya::gpuport::stream_wait_event(F->cs, head->spec_ev_hop_[sl]);
    if (sprof) dpct::sync_barrier(spec_ev_[0], F->cs);
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    F->cs->memcpy(state_, head->spec_hop_h_[sl], hop);
    if (!fast_layers(p, true, err)) return false;
    // (a two-GPU split picks with the argmax here and samples on the host after it, as up to v1.1.51 - decode_spec, #860)
    const bool pick_here = n_parts_ != 2;
    const auto enqueue_pick = [&](Glm5Model* m, FastState* FL) {
        if (pick_here && m->mtp_sample_ != nullptr && FL->spec_q != nullptr) {
            maya::kernels::sample_verify(m->sc_ + m->sc_logits, 1, (int) g.n_vocab, *m->mtp_sample_,
                                           (const maya::kernels::SpecList*) FL->spec_q, FL->mtp_tok, m->d_tok_,
                                           FL->cs);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            FL->cs->memcpy(FL->tok_h, m->d_tok_, sizeof(int));
        } else if (pick_here && m->mtp_sample_ != nullptr) {
            m->pick_tokens(m->sc_ + m->sc_logits, 1, *m->mtp_sample_, nullptr, 0, m->d_tok_, FL->cs);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            FL->cs->memcpy(FL->tok_h, m->d_tok_, sizeof(int));
        } else {
            m->dump_logits(m->sc_ + m->sc_logits, 1, FL->cs);
            gf::argmax(m->sc_ + m->sc_logits, g.n_vocab, FL->tok, FL->cs);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            FL->cs->memcpy(FL->tok_h, FL->tok, sizeof(int));
        }
        dpct::sync_barrier(FL->ev_done, FL->cs);
    };
    if (split_next_) {
        // a tail GROUP: down its parts; the last one computes the head and the pick
        Glm5Model* m = this;
        for (; m->split_next_; m = m->split_next_.get()) {
            Glm5Model* next = m->split_next_.get();
            FastState* FA = m->fast_;
            FastState* FB = next->fast_;
            /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(m->dev_);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            FA->cs->memcpy(FA->hop_h, m->state_, hop);
            dpct::sync_barrier(FA->ev_hop, FA->cs);
            /* DPCT1093: The "next->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(next->dev_);
            if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(FB->cs->wait()),
                                  "glm spec tail part sync", err) ||
                !FB->route_ok(err)) return false;
            if (FB->prof_on) FB->collect();
            if (!next->fast_boundary(err)) return false;
            next->pos_ = p + 1;
            maya::gpuport::stream_wait_event(FB->cs, FA->ev_hop);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            FB->cs->memcpy(next->state_, FA->hop_h, hop);
            if (!next->fast_layers(p, true, err)) return false;
        }
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        FastState* FL = m->fast_;
        glmres::res_head(g, m->state_, m->w_.at("output_norm.weight"), FL->head_x, FL->head_xq, FL->cs);   // glm-dsa B2.3
        m->mtp_carry_note(p, FL->head_x, FL->cs);   // glm-dsa B15.3: the NextN carrier of this sequence
        const WSlot& owl = m->ws_map_.at("output.weight");
        gf::MvJob ol = {owl.q, FL->head_xq, FL->head_x, m->sc_ + m->sc_logits, nullptr, 1.0f, owl.type, g.n_embd,
                        g.n_vocab};
        if (owl.type == 0) ol.w = owl.f32;
        if (!gf::mv(&ol, 1, FL->cs)) {
            err = "glm spec: output head";
            return false;
        }
        enqueue_pick(m, FL);
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        return true;
    }
    glmres::res_head(g, state_, w_.at("output_norm.weight"), F->head_x, F->head_xq, F->cs);   // glm-dsa B2.3
    mtp_carry_note(p, F->head_x, F->cs);   // glm-dsa B15.3: the NextN carrier of this sequence
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, F->head_xq, F->head_x, sc_ + sc_logits, nullptr, 1.0f, ow.type, g.n_embd, g.n_vocab};
    if (ow.type == 0) o.w = ow.f32;
    if (!gf::mv(&o, 1, F->cs)) {
        err = "glm spec: output head";
        return false;
    }
    enqueue_pick(this, F);
    if (sprof) {
        dpct::sync_barrier(spec_ev_[1], F->cs);
        spec_ev_live_ = true;
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// ---- glm-dsa B11.2 (speed): a tail part's device span (MAYA_GLM_SPEC_PROF) and spec_tail around the draft
// (MAYA_GLM_SPEC_DRAFT_EARLY)
//
// SPEC_PROF: each tail part brackets its own work for a position with spec_ev_[0] (after its wait for the hop in,
// so the time it waited for the parts before it is not counted) and spec_ev_[1] (after its hop out, or the argmax on
// the last part); the next position takes the span once the part's stream is idle.  Before, only a one-part tail
// recorded the end, so a tail group printed DEVICE token 0.00 for its first part and nothing for the others.

// this part's span of its previous position into spec_dev_ms_ (its stream idle; on its device), the events made on
// first use - spec_head's head-side reading of spec_ev_ (the gap) stays its own
void Glm5Model::spec_dev_take() {
    if (spec_ev_[0] == nullptr) {
        for (auto &e : spec_ev_) DPCT_CHECK_ERROR(e = new sycl::event());
    } else if (spec_ev_live_) {
        float ms = 0.0f;
        ms = (spec_ev_[1]
                  ->get_profiling_info<
                      sycl::info::event_profiling::command_end>() -
              spec_ev_[0]
                  ->get_profiling_info<
                      sycl::info::event_profiling::command_start>()) /
             1000000.0f;
        spec_dev_ms_ += ms;
        ++spec_dev_n_;
    }
}

// hop_to_next in its two halves (the same calls in the same order): this part's residual into its pinned hop_h ...
void Glm5Model::spec_hop_out(bool prof) {
    FastState* FA = fast_;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    FA->cs->memcpy(FA->hop_h, state_,
                   glmres::res_hop_bytes(g_)); // glm-dsa B2.3
    dpct::sync_barrier(FA->ev_hop, FA->cs);
    if (prof) {
        dpct::sync_barrier(spec_ev_[1], FA->cs);
        spec_ev_live_ = true;
    }
}

// ... and this part (the one after A) waits for it on the device, copies it in and runs its layers at p
bool Glm5Model::spec_hop_in(Glm5Model* A, int64_t p, bool prof, std::string& err) {
    FastState* FB = fast_;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    pos_ = p + 1;
    maya::gpuport::stream_wait_event(FB->cs, A->fast_->ev_hop);
    if (prof) dpct::sync_barrier(spec_ev_[0], FB->cs);
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    FB->cs->memcpy(state_, A->fast_->hop_h,
                   glmres::res_hop_bytes(g_)); // glm-dsa B2.3
    return fast_layers(p, true, err);
}

// MAYA_GLM_SPEC_DRAFT_EARLY: decode_spec's step queues the tail group's parts before its last (front), runs the
// NextN draft on the last part while they compute, then queues the last part (back).  Each part's stream gets what
// spec_tail gives it, in the same order: the last part's stream runs the draft at q+1 (its carrier row still holds
// q+1: back notes q+2 only after the draft read it) and only then its boundary and position q+2, as when the draft
// ran before spec_tail.  Only the host's turn between the devices moves.  The head's hop slot for p must already
// carry the head's final p (a redo goes in before the front: the wait takes the event's latest record).
// front (this = the tail group's first part): its boundary, the boundaries of the parts in between, its layers and
// theirs, and the last hop's out half; a tail of one part: nothing (back runs spec_tail whole, after the draft)
bool Glm5Model::spec_tail_front(Glm5Model* head, int64_t p, std::string& err) {
    if (!split_next_) return true;
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    static const bool sprof = getenv("MAYA_GLM_SPEC_PROF") != nullptr;
    auto t0 = std::chrono::steady_clock::now();
    const auto lap = [&](int i) {
        if (!sprof) return;
        const auto t = std::chrono::steady_clock::now();
        spec_t_[i] += std::chrono::duration<double, std::milli>(t - t0).count();
        t0 = t;
    };
    if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(F->cs->wait()), "glm spec tail sync",
                          err)) return false;
    lap(0);
    if (F->prof_on) F->collect();
    if (!fast_boundary(err)) return false;
    lap(1);
    ++spec_n_;
    pos_ = p + 1;
    const int sl = (int) (p & 1);
    if (sprof) spec_dev_take();
    Glm5Model* last = spec_tail_last();
    for (Glm5Model* m = split_next_.get(); m != last; m = m->split_next_.get()) {   // the parts in between
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(m->fast_->cs->wait()),
                              "glm spec tail part sync", err) ||
            !m->fast_->route_ok(err) || !m->fast_boundary(err)) return false;
        m->pos_ = p + 1;
        if (sprof) m->spec_dev_take();
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    maya::gpuport::stream_wait_event(F->cs, head->spec_ev_hop_[sl]);
    if (sprof) dpct::sync_barrier(spec_ev_[0], F->cs);
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    F->cs->memcpy(state_, head->spec_hop_h_[sl],
                  glmres::res_hop_bytes(g)); // glm-dsa B2.3
    if (!fast_layers(p, true, err)) return false;
    Glm5Model* m = this;
    for (; m->split_next_.get() != last; m = m->split_next_.get()) {
        m->spec_hop_out(sprof);
        if (!m->split_next_->spec_hop_in(m, p, sprof, err)) return false;
    }
    m->spec_hop_out(sprof);   // the last part's predecessor: back takes its residual in
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    return true;
}

// back (this = the tail group's first part): the last part - idle (the draft done), its boundary, the hop in, its
// layers, the head and the argmax (tok_h after ev_done) and the NextN carrier of p
bool Glm5Model::spec_tail_back(Glm5Model *head, int64_t p,
                               std::string &err) try {
    if (!split_next_) return spec_tail(head, p, err);
    const Glm5Geometry& g = g_;
    static const bool sprof = getenv("MAYA_GLM_SPEC_PROF") != nullptr;
    Glm5Model* prev = this;
    while (prev->split_next_->split_next_) prev = prev->split_next_.get();
    Glm5Model* m = prev->split_next_.get();
    FastState* FL = m->fast_;
    /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(m->dev_);
    if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(FL->cs->wait()),
                          "glm spec tail part sync", err) ||
        !FL->route_ok(err) || !m->fast_boundary(err)) return false;
    if (sprof) m->spec_dev_take();
    if (!m->spec_hop_in(prev, p, sprof, err)) return false;
    glmres::res_head(g, m->state_, m->w_.at("output_norm.weight"), FL->head_x, FL->head_xq, FL->cs);   // glm-dsa B2.3
    m->mtp_carry_note(p, FL->head_x, FL->cs);   // glm-dsa B15.3: the NextN carrier of this sequence
    const WSlot& owl = m->ws_map_.at("output.weight");
    gf::MvJob ol = {owl.q, FL->head_xq, FL->head_x, m->sc_ + m->sc_logits, nullptr, 1.0f, owl.type, g.n_embd,
                    g.n_vocab};
    if (owl.type == 0) ol.w = owl.f32;
    if (!gf::mv(&ol, 1, FL->cs)) {
        err = "glm spec: output head";
        return false;
    }
    m->dump_logits(m->sc_ + m->sc_logits, 1, FL->cs);
    gf::argmax(m->sc_ + m->sc_logits, g.n_vocab, FL->tok, FL->cs);
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    FL->cs->memcpy(FL->tok_h, FL->tok, sizeof(int));
    dpct::sync_barrier(FL->ev_done, FL->cs);
    if (sprof) {
        dpct::sync_barrier(m->spec_ev_[1], FL->cs);
        m->spec_ev_live_ = true;
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Glm5Model::decode_spec(maya::kernels::SamplerParams &sp, int64_t max_new,
                            const std::function<bool(int)> &emit,
                            int64_t &produced, std::string &err) try {
    produced = 0;
    glmspec::tune_begin();   // glm-dsa B11.2: the head A/B's clock
    glmng::NgramSession ng(this);   // glm-dsa B14.13: n-gram drafts (MAYA_GLM_NGRAM_DRAFT), MTP the fallback
    if (!spec_ready()) {
        err = "glm spec: needs a split with the NextN block";
        return false;
    }
    Glm5Model* hl = spec_head_last();
    Glm5Model* B = hl->split_next_.get();     // the tail group's first part (spec_tail runs from it)
    Glm5Model* TL = spec_tail_last();         // its last: the token, the logits and the draft block live there
    // #860: a step that stalls past MAYA_GLM_STALL_S seconds (20; 0 = off) says on stderr where each part of the split
    // is - the device's given-up waits for the host, the service thread's routes and what it does.  Two atomic stores a
    // phase and a watcher thread that wakes once a second; nothing the decode computes changes
    /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
    maya::platform::StallWatch stall(maya::platform::stall_limit_s(),
                                     [this](const char *phase, double sec) {
        // (3, 4: the two places a route's service waits on something else - a look-ahead read another thread has in
        //  hand, the copy of an expert demoted at the last boundary)
        static const char* const svc[5] = {"waiting for a route", "on a route", "in its CPU lane",
                                           "on a route, waiting for a look-ahead read to land",
                                           "on a route, waiting for a demoted expert's copy"};
        static const char* const kinds[6] = {"-", "a route's answer", "the CPU lane's answer", "a deferred CPU answer",
                                             "a rows step's CPU answer", "a route's answer (wait+fetch)"};
        std::string line = "glm stall: a drafting step has run " + std::to_string((int) sec) + " s (" + phase + ")";
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
            FastState* Fm = m->fast_;
            if (Fm == nullptr) continue;
            const unsigned int done = Fm->svc_next.load(std::memory_order_relaxed);
            const int ph = std::min(4, std::max(0, Fm->svc_phase.load(std::memory_order_relaxed)));
            unsigned int posted = 0u;
            if (Fm->ring_h != nullptr)
                posted = ((volatile const gf::MoeRequest*) gf::ring_entry(Fm->ring_h, done + 1u, Fm->md.ring_n,
                                                                          Fm->md.ring_stride))->seq;
            const volatile unsigned int* wd = Fm->wait_diag_h;
            const unsigned int gave = wd != nullptr ? wd[0] : 0u, kind = wd != nullptr ? std::min(5u, (unsigned int) wd[1]) : 0u;
            char b[400];
            std::snprintf(b, sizeof(b),
                          " | CUDA%d layers [%d,%d): the service thread took route %u and is %s; the next entry is "
                          "%s; routes %llu issued, %llu served; the device gave up %u wait(s) for the host",
                          m->dev_, m->l0_, m->l1_, done, svc[ph],
                          posted == done + 1u ? "posted, not taken yet" : "not posted", (unsigned long long) Fm->expected,
                          (unsigned long long) Fm->processed.load(std::memory_order_relaxed), gave);
            line += b;
            if (gave > 0u) {
                std::snprintf(b, sizeof(b), " (the last: %s, wanted seq %u, saw %u)", kinds[kind], wd[2], wd[3]);
                line += b;
            }
            std::snprintf(b, sizeof(b), "; %llu demoted expert(s) read from VRAM",
                          (unsigned long long) Fm->drain_vram.load(std::memory_order_relaxed));
            line += b;
        }
        std::fprintf(stderr, "%s - MAYA_GLM_STALL_S=0 turns this line off\n", line.c_str());
                                     });
    const Glm5Geometry& g = g_;
    for (Glm5Model* m = this; m != hl->split_next_.get(); m = m->split_next_.get()) {
        if (m->spec_hop_h_[0] == nullptr) {
            /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(m->dev_);
            for (int i = 0; i < 2; ++i)
                if (DPCT_CHECK_ERROR(
                        m->spec_hop_h_[i] = sycl::malloc_host<float>(
                            (size_t)g.hc * g.n_embd,
                            dpct::get_in_order_queue())) != 0 ||
                    DPCT_CHECK_ERROR(m->spec_ev_hop_[i] = new sycl::event()) !=
                        0) {
                    err = "glm spec: the hop slots did not allocate";
                    return false;
                }
        }
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    // MAYA_GLM_SPEC_CANCEL=1 (opt-in): a wrong draft stops the head's speculative pass at its next layer (spec_head
    // arms a skip_gate before each of its layers) and the redo is enqueued at once, before the next draft - instead of
    // after the rest of a pass already known to be thrown away.  Only a head group of one GPU (two-GPU splits).
    static const bool cancel_env = [] {
        const char* v = getenv("MAYA_GLM_SPEC_CANCEL");
        return v != nullptr && std::atoi(v) != 0;
    }();
    bool cancel = cancel_env && hl == this;
    if (cancel && (fast_->spec_live_h == nullptr || fast_->spec_skip_d == nullptr)) {
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        if (fast_->spec_live_h == nullptr) {
            int* h = nullptr;
            /* DPCT1048: The original value cudaHostAllocMapped is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
            /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
            if (DPCT_CHECK_ERROR(h = (int *)sycl::malloc_host(
                                     64, dpct::get_in_order_queue())) == 0) {
                h[0] = 1;
                fast_->spec_live_h = h;
            } else {
                /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            }
        }
        if (fast_->spec_skip_d == nullptr) {
            if (DPCT_CHECK_ERROR(fast_->spec_skip_d = sycl::malloc_device<int>(
                                     1, dpct::get_in_order_queue())) == 0) {
                fast_->cs->memset(fast_->spec_skip_d, 0, sizeof(int));
            } else {
                /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                fast_->spec_skip_d = nullptr;
            }
        }
        if (fast_->spec_live_h == nullptr || fast_->spec_skip_d == nullptr) {
            std::fprintf(stderr, "glm spec: MAYA_GLM_SPEC_CANCEL - its buffers did not allocate; decoding without it\n");
            cancel = false;
        }
    }
    static bool cancel_said = false;
    if (cancel_env && !cancel_said) {
        cancel_said = true;
        std::fprintf(stderr, "glm spec: %s\n", cancel ? "a wrong draft cancels the head's speculative pass at its next layer "
                                                        "(MAYA_GLM_SPEC_CANCEL)"
                                                      : "MAYA_GLM_SPEC_CANCEL needs a head group of one GPU - not used");
    }
    // the head group's recurrent-state backups (each part on its own device and stream)
    const auto kda_all = [&](bool restore) -> bool {
#pragma unroll
        for (Glm5Model *m = this; m != hl->split_next_.get();
             m = m->split_next_.get()) {
            /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(m->dev_);
            if (!m->spec_kda_copy(restore)) return false;
        }
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        return true;
    };
    // MAYA_GLM_SPEC_SAMPLE=1 (opt-in): SPECULATIVE SAMPLING for sampled requests - the NextN block's draft is
    // DRAWN from its own distribution q and the model's token is the draft with probability min(1, p/q), else a draw
    // from max(0, p - q): the tokens keep the plain draw's distribution exactly, and a draft stands sum(min(p, q)) of
    // the time instead of p(argmax q).  A fixed seed still gives the same answer - but not the plain draw's answer.
    // Greedy requests (and penalties, which this path does not take) keep the argmax draft and the exact match.
    static const bool spec_sample_env =
        getenv("MAYA_GLM_SPEC_SAMPLE") != nullptr && std::atoi(getenv("MAYA_GLM_SPEC_SAMPLE")) != 0;
    const bool spec_sample = spec_sample_env && !sp.greedy && sp.temperature > 0.0f && sp.penalty_last_n <= 0;
    if (spec_sample && TL->fast_->spec_q == nullptr) {
        /* DPCT1093: The "TL->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(TL->dev_);
        if (DPCT_CHECK_ERROR(TL->fast_->spec_q = (void *)sycl::malloc_device(
                                 sizeof(maya::kernels::SpecList),
                                 dpct::get_in_order_queue())) != 0) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            TL->fast_->spec_q = nullptr;
            /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(dev_);
            err = "glm spec: the speculative-sampling list did not allocate";
            return false;
        }
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        std::fprintf(stderr, "glm spec: speculative sampling ON (MAYA_GLM_SPEC_SAMPLE) - sampled requests draw the draft "
                             "from the draft block and keep it with min(1, p/q)\n");
    }
    // A two-GPU split (#860) decodes as up to v1.1.51: a sampled token is picked on the host after the tail's pass (not
    // on the device inside it), and each round's draft is made and waited for before the redo and the tail's next
    // position, over the whole head (fast_setup / fast_mtp).  The on-device pick, the draft queued ahead of the tail and
    // the draft vocabulary (#795) stay with the splits of three GPUs or more they were measured on: since they came,
    // a two-GPU split (RTX PRO 5000 + RTX 4090, Windows) decoded at 0.1 tok/s and then failed with an illegal memory
    // access, where v1.1.51 and MAYA_GLM_NO_SPEC=1 did not.
    const bool v51 = n_parts_ == 2;
    // MAYA_GLM_SPEC_ENQUEUE_PAR=1 (a two-GPU split): the head's next speculative pass is enqueued from a thread of
    // its own while this one enqueues the tail's (step 4 of the loop below).  One thread hands the launches of both
    // passes to two cards otherwise, and where that handing is slow the host is the round's bound: on the SYCL port,
    // two B60s with a helper beside each, 26.9 of 32.75 ms a token.  Off: the round as it was.
    const bool enqueue_par = v51 && maya::platform::env_switch("MAYA_GLM_SPEC_ENQUEUE_PAR");
    const bool tail_samples = !v51 && !sp.greedy && sp.penalty_last_n <= 0;
    const bool sample_hook = tail_samples || spec_sample;   // (3+ GPUs: tail_samples - spec_sample is one of them)
    struct MtpSampleOff {   // fast_mtp / spec_tail draw only inside this request's decode
        Glm5Model* m;
        ~MtpSampleOff() { if (m != nullptr) m->mtp_sample_ = nullptr; }
    } mtp_sample_off{sample_hook ? TL : nullptr};
    if (sample_hook) TL->mtp_sample_ = &sp;
    bool have_draft = false;   // the verify needs a draft drawn for its position: none before the first one
    // the tail's token for its last position: the argmax/sample spec_tail left in tok_h, or a sample from its logits
    const auto take = [&](int& y) -> bool {
        if ((sp.greedy || (have_draft && !v51)) && sp.penalty_last_n <= 0) {
            /* DPCT1093: The "TL->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(TL->dev_);
            if (!glmfast::wait_event(TL->fast_->ev_done, "glm spec token", err)) return false;
            y = TL->fast_->tok_h[0];
        } else {
            // the prompt's first token (before spec_tail ran) or a request with repetition penalties
            y = (spec_sample && have_draft) ? TL->fast_sample_verify(sp, err) : TL->fast_sample(sp, err);
            if (y < 0) return false;
        }
#pragma unroll
        for (Glm5Model *m = this; m != nullptr; m = m->split_next_.get())
            if (!m->fast_->route_ok(err)) return false;
        y = forced(y);
        sp.counter += 1;
        last_tok_ = y;
        return true;
    };
    // a draft that is no token id would go on into spec_head's embedding lookup past the table's end: the confirmed
    // token in its place (glmfast::draft_id - a real id passes through untouched)
    const auto draft_ok = [&](int d, int32_t next) -> int {
        return glmfast::draft_id(d, next, g.n_vocab, "glm spec");
    };
    const auto draft = [&](int64_t p, int32_t next, int& d) -> bool {
        /* DPCT1093: The "TL->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(TL->dev_);
        if (!TL->fast_mtp(p, next, err)) return false;
        if (!glmfast::wait_event(TL->fast_->ev_mtp, "glm spec draft", err) || !TL->fast_->route_ok(err)) return false;
        d = draft_ok(TL->fast_->mtp_tok_h[0], next);
        have_draft = true;
        return true;
    };
    const auto check = [&]() -> bool {
        if (gf::launch_errors() > 0) {
            err = "glm spec: a kernel launch failed (see stderr)";
            return false;
        }
        return true;
    };
    // the draft vocabulary's misses (3+ GPUs: fast_mtp drafts over it while the answer stays in it): every emitted
    // token outside it moves the drafting part's mtp_out_, the share decode_mtp keeps on one GPU - above it the drafts
    // take the whole head (an answer in another script drafts as on two GPUs)
    const auto vocab_note = [&](int tok) {
        const std::vector<uint8_t>& vin = TL->mtp_vin_;
        const bool outside = !vin.empty() && tok >= 0 && tok < (int) vin.size() && !vin[(size_t) tok];
        TL->mtp_out_ += ((outside ? 1.0 : 0.0) - TL->mtp_out_) / 64.0;
    };
    // the prompt's last forward left position q = pos_ - 1 processed by both halves and its logits on the tail
    int64_t q = pos_ - 1;
    int y = -1;
    if (sp.greedy && sp.penalty_last_n <= 0 && last_tok_ >= 0) {
        y = forced(last_tok_);
        sp.counter += 1;
    } else {
        /* DPCT1093: The "TL->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(TL->dev_);
        dpct::sync_barrier(TL->fast_->ev_done, TL->fast_->cs);
        if (!take(y)) return false;
    }
    ++produced;
    ng.push(y);   // glm-dsa B14.13
    vocab_note(y);
    if (!emit(y) || produced >= max_new || q + 2 >= max_ctx_) return true;
    int d = -1;
    stall.step("the first draft");
    if (!draft(q, y, d)) return false;
    d = ng.pick(d);   // glm-dsa B14.13
    // the head: position q+1 with the confirmed token, then q+2 with the draft (states saved first)
    stall.phase("the head's first position");
    if (!spec_head(q + 1, y, err)) return false;
    stall.phase("the tail's first position");
    if (!B->spec_tail(hl, q + 1, err)) return false;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    if (!kda_all(false)) {
        err = "glm spec: the recurrent-state backup did not allocate";
        return false;
    }
    if (cancel) fast_->spec_cancellable = true;   // q+2 with the draft: speculative
    stall.phase("the head's speculative position");
    if (!spec_head(q + 2, d, err)) return false;
    bool ok = true;
    // glm-dsa B11.2 (speed): MAYA_GLM_SPEC_DRAFT_EARLY=1 takes the NextN draft off the tail's critical path - the
    // step settles the head's position first (stands, or restore + redo: that needs the tail's token only), queues the
    // tail group's parts before its last, runs the draft on the last part while they compute, then queues the last
    // part and the head's next position.  Off: the draft first, the tail group idle until it is done.  The tokens are
    // the same either way (every emitted token is the tail's, from confirmed tokens; each device's queue keeps its
    // order, spec_tail_front); read at each call
    const bool early = glmspec::spec_draft_early();
    // MAYA_GLM_SPEC_PROF=1: host time per phase of a step (debug)
    static const bool sprof = getenv("MAYA_GLM_SPEC_PROF") != nullptr;
    double tp[6] = {0, 0, 0, 0, 0, 0};
    int64_t np = 0;
    auto tnow = std::chrono::steady_clock::now();
    static const char* const lap_names[6] = {"wait tail", "draft", "redo", "enqueue tail", "enqueue head", "emit"};
    const auto lapn = [&](int i, int next) {   // next: the phase that follows (its NVTX range)
        if (!sprof) return;
        const auto t = std::chrono::steady_clock::now();
        tp[i] += std::chrono::duration<double, std::milli>(t - tnow).count();
        tnow = t;
#if !defined(MAYA_USE_HIP)
        /* DPCT1026: The call to nvtxRangePop was removed because it annotates source code to provide contextual information to the CUDA analysis tool. Consider using Intel(R) Instrumentation and Tracing Technology (ITT) API to implement a similar function. */
        /* DPCT1026: The call to nvtxRangePushA was removed because it annotates source code to provide contextual information to the CUDA analysis tool. Consider using Intel(R) Instrumentation and Tracing Technology (ITT) API to implement a similar function. */
#else
        (void) next;
#endif
    };
    const auto lap = [&](int i) { lapn(i, (i + 1) % 6); };
    // MAYA_GLM_NSYS=<from>,<to>: a profiler capture window over those steps (nsys --capture-range=cudaProfilerApi)
    int64_t nsys_from = -1, nsys_to = -1;
    if (const char* ns = getenv("MAYA_GLM_NSYS")) std::sscanf(ns, "%lld,%lld", (long long*) &nsys_from, (long long*) &nsys_to);
#if !defined(MAYA_USE_HIP)
    /* DPCT1026: The call to nvtxRangePushA was removed because it annotates source code to provide contextual information to the CUDA analysis tool. Consider using Intel(R) Instrumentation and Tracing Technology (ITT) API to implement a similar function. */
    if (sprof);
#endif
    for (;;) {
        // (1) the tail's token for position q+1 -> y (the truth for position q+2)
        int y2 = -1;
        lap(5);
        stall.step("the tail's token");
        if (!take(y2)) { ok = false; break; }
        lapn(0, early ? 2 : 1);
        ++produced;
        ng.push(y2);   // glm-dsa B14.13
        vocab_note(y2);
        const bool more = emit(y2) && produced < max_new && q + 3 < max_ctx_;
        if (!more) break;
        const bool wrong = d != y2;
        // the draft for q+2 against the truth: B11.3's acceptance (the NextN block's own draft - an n-gram one is the
        // n-gram chooser's - for MAYA_GLM_SPEC_LOG / _TRACE and the unload summary), then the n-gram chooser's verdict
        glmspec::note(this, 1, q + 2, ng.mtp_draft(d), y2);
        ng.verdict(d, y2);
        int d2 = -1;
        if (v51) {
            // two GPUs (#860): v1.1.51's round.  (MAYA_GLM_SPEC_CANCEL) a wrong draft: the head's speculative pass
            // for q+2 stops at its next layer, its states are restored behind it and the redo goes in now
            if (cancel && wrong) {
                *(volatile int*) fast_->spec_live_h = 0;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                kda_all(true);
                stall.phase("the head's redo");
                if (!spec_head(q + 2, y2, err)) { ok = false; break; }
                lap(2);
            }
            // (2) the draft for q+3 from (h_{q+1}, y2), made and waited for
            stall.phase("the draft");
            if (!draft(q + 1, y2, d2)) { ok = false; break; }
            d2 = draft_ok(ng.pick(d2), y2);   // glm-dsa B14.13 (off: the NextN draft, untouched)
            lap(1);
            // (3) the head's speculative position q+2 stands iff its draft was y2; else restore and redo it
            ++spec_steps_;
            if (!wrong) {
                ++spec_hits_;
            } else if (!cancel) {
                kda_all(true);
                stall.phase("the head's redo");
                if (!spec_head(q + 2, y2, err)) { ok = false; break; }
            }
            lap(2);
            // (4) the tail's next position goes in first (it waits for the head's hop on the device).
            //     MAYA_GLM_SPEC_ENQUEUE_PAR: the head's next speculative position (step 5 below) goes in from a thread
            //     of its own meanwhile - its backup, the speculative flag and spec_head, in the order they had - and
            //     what that thread throws is thrown again here, as step 5's would be.
            //     Nothing is computed elsewhere: the tail's pass reads the head's hop slot of the position before,
            //     the head's enqueue records the other slot, and the backup and the flag are the head's own.
            stall.phase("the tail's next position");
            std::string head_err;
            bool head_ok = true;
            std::exception_ptr head_exc;
            std::thread head_th;
            if (enqueue_par) {
                head_th = std::thread([&] {
                    try {
                        if (cancel) fast_->spec_cancellable = true;   // q+3 with the new draft: speculative
                        head_ok = kda_all(false) && spec_head(q + 3, d2, head_err);
                    } catch (...) {
                        head_exc = std::current_exception();
                    }
                });
            }
            const bool tail_ok = B->spec_tail(hl, q + 2, err);
            lap(3);
            if (enqueue_par) {
                head_th.join();
                if (head_exc) std::rethrow_exception(head_exc);
                /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
                dpct::select_device(dev_);     // as step 5 leaves this thread
                if (tail_ok) err = head_err;   // the tail's own reason stands when both failed
                if (!tail_ok || !head_ok) { ok = false; break; }
            } else {
                if (!tail_ok) { ok = false; break; }
                kda_all(false);
                if (cancel) fast_->spec_cancellable = true;   // q+3 with the new draft: speculative
            }
        } else {
            // a wrong draft: the head's standing speculative pass for q+2 is redone with the true token.  This must
            // go BEFORE the tail's q+2 enqueue: the tail's pass snapshots the head's hop event as it is enqueued, so
            // the redo's hop record has to be the one in place already.  (MAYA_GLM_SPEC_CANCEL: the head's
            // speculative pass stops at its next layer, its states are restored behind it and the redo goes in now -
            // the head redoes q+2 while the tail drafts)
            if (wrong) {
                if (cancel) {
                    *(volatile int*) fast_->spec_live_h = 0;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    kda_all(true);
                } else {
                    kda_all(true);
                }
                stall.phase("the head's redo");
                if (!spec_head(q + 2, y2, err)) { ok = false; break; }
                lap(2);
            }
            // (2) the draft for q+3 from (h_{q+1}, y2) is enqueued BEFORE the tail's q+2 pass: the drafter reads the
            //     tail's head_x for position q+1, which the q+2 pass's own head would overwrite once its kernels run
            //     (stream order).  The host waits for it after enqueuing the tail's pass below.
            int64_t dp = q + 1;
            /* DPCT1093: The "TL->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(TL->dev_);
            if (!TL->fast_mtp(dp, y2, err)) { ok = false; break; }
            // (4) the tail's next position goes in first: it waits for the head's hop on the device and starts its
            //     layers while the host waits for the draft (and the head group's next enqueue)
            stall.phase("the tail's next position");
            if (!B->spec_tail(hl, q + 2, err)) { ok = false; break; }
            lap(3);
            kda_all(false);
            if (cancel) fast_->spec_cancellable = true;   // q+3 with the new draft: speculative
            /* DPCT1093: The "TL->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(TL->dev_);
            if (!glmfast::wait_event(TL->fast_->ev_mtp, "glm spec draft", err)) { ok = false; break; }
            d2 = draft_ok(ng.pick(draft_ok(TL->fast_->mtp_tok_h[0], y2)), y2);   // glm-dsa B14.13 (as above)
            if (!TL->fast_->route_ok(err)) { ok = false; break; }
            lap(1);
            have_draft = true;
            // (3) the head's speculative position q+2 stood iff its draft was y2 (redone above otherwise)
            ++spec_steps_;
            if (!wrong) ++spec_hits_;
        }
        // (5) the head's next speculative position (its boundary waits for the head's current one); with
        //     MAYA_GLM_SPEC_ENQUEUE_PAR it went in from its own thread during step 4
        if (!enqueue_par) {
            /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(dev_);
            stall.phase("the head's next position");
            if (!spec_head(q + 3, d2, err)) { ok = false; break; }
        }
        lap(4);
        ++np;
        if (!check()) { ok = false; break; }
        ++q;
        d = d2;
    }
    stall.phase("the drain");
    // drain: both devices idle; the head may stand one or two positions past the tail - a request after this one
    // restores its snapshot or resets, so nothing else reads that state
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        std::string drain_err;
        if (!glmfast::cuda_ok(DPCT_CHECK_ERROR(m->fast_->cs->wait()),
                              "glm spec drain", drain_err) ||
            !m->fast_->route_ok(drain_err)) {
            if (ok) err = drain_err;
            ok = false;
        }
    }
    if (ok) glmfast::argmax_nonfinite_note(TL->dev_, "glm spec");   // (the drafts' and the tail's picks; said once)
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) m->pos_ = TL->pos_;
    // the head's recurrent states back to the tail's position (the backup after q+1): the whole model then stands at
    // pos_ exactly, so a snapshot taken now (the server's PAUSE) continues the sequence; a reset or a restore after
    // this overwrites them anyway
    if (ok && !kda_all(true)) ok = false;
    if (sprof && np > 0) {
        std::fprintf(stderr, "glm spec prof (%lld steps, ms/step%s): wait tail token %.2f | draft %.2f | redo %.2f | "
                             "enqueue tail %.2f | enqueue head %.2f | emit %.2f\n", (long long) np,
                     early ? ", draft early" : "", tp[0] / np, tp[1] / np, tp[2] / np, tp[3] / np, tp[4] / np,
                     tp[5] / np);
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
            if (m->spec_n_ > 0)
                std::fprintf(stderr, "glm spec prof CUDA%d (%lld calls, ms/call): sync %.3f | boundary %.3f | embed %.3f | "
                                     "enqueue layers %.3f | DEVICE token %.2f ms, gap before %.2f ms\n", m->dev_,
                             (long long) m->spec_n_, m->spec_t_[0] / m->spec_n_, m->spec_t_[1] / m->spec_n_,
                             m->spec_t_[2] / m->spec_n_, m->spec_t_[3] / m->spec_n_,
                             m->spec_dev_ms_ / (double) std::max<int64_t>(1, m->spec_dev_n_),
                             m->spec_gap_ms_ / (double) std::max<int64_t>(1, m->spec_dev_n_));
            else if (m->spec_dev_n_ > 0)   // glm-dsa B11.2: a tail part after the group's first (its device span)
                std::fprintf(stderr, "glm spec prof CUDA%d (%lld tokens): DEVICE token %.2f ms (tail part)\n", m->dev_,
                             (long long) m->spec_dev_n_, m->spec_dev_ms_ / (double) m->spec_dev_n_);
    }
    glmspec::report(this, false), glmspec::tune_end(produced);   // glm-dsa B11.2 / B11.3
    if (ok && !check()) ok = false;
    return ok;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// ---------------------------------------------------------------- conversation reuse
// The sequence state that cannot be rebuilt from the position alone is the KDA layers' recurrent state and conv
// history (one contiguous run per KDA layer in state_); the DSA caches are append-only, so restoring the position
// is enough for them (entries past it are rewritten as the new tokens arrive).
std::vector<int> Glm5Model::dsa_layers() const {
    std::vector<int> r;
    if (mtp_il_ >= 0) r.push_back(mtp_il_);
    for (int il = l0_; il < l1_; ++il)
        if (!g_.is_recr(il)) r.push_back(il);
    return r;
}

// the open pool's ik / ig rows at snap_pos_ (pool start .. + kpool - 2: contiguous in the ring, which is a multiple
// of kpool) <-> snap_pool_; on fast_->cs
bool Glm5Model::snap_buf_alloc(float **p, size_t floats, bool host) try {
    if (*p != nullptr || floats == 0) return true;
    const dpct::err0 e =
        host
            /* DPCT1048: The original value cudaHostAllocDefault is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
            ? DPCT_CHECK_ERROR(*p = sycl::malloc_host<float>(
                                   floats, dpct::get_in_order_queue()))
            : DPCT_CHECK_ERROR(*p = sycl::malloc_device<float>(
                                   floats, dpct::get_in_order_queue()));
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    if (e != 0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        /* DPCT1001: The statement could not be removed. */
        *p = nullptr;
        return false;
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void Glm5Model::snap_buf_free(float*& p, bool host) {
    if (p == nullptr) return;
    if (host) sycl::free((void *) p, dpct::get_in_order_queue());
    else sycl::free((void *) p, dpct::get_in_order_queue());
    p = nullptr;
}

void Glm5Model::snap_pool_copy(bool restore) {
    const Glm5Geometry& g = g_;
    const std::vector<int> ls = dsa_layers();
    const int64_t rows = lay_.open_rows();   // floats per cache (glm-dsa B4.2: 0 on a pool-less layout)
    if (ls.empty() || rows <= 0 || snap_pos_ < 0) return;
    if (!snap_buf_alloc(&snap_pool_, (size_t) ls.size() * 2 * (size_t) rows, snap_host_)) return;
    const int64_t at = (int64_t) g.idx_key * ((snap_pos_ - snap_pos_ % g.idx_kpool) % ik_ring_);
    for (size_t i = 0; i < ls.size(); ++i) {
        float* ring[2] = {state_ + dsa_ik_[(size_t) ls[i]] + at, state_ + dsa_ig_[(size_t) ls[i]] + at};
        for (int c = 0; c < 2; ++c) {
            float* keep = snap_pool_ + (i * 2 + (size_t) c) * rows;
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            fast_->cs->memcpy(restore ? ring[c] : keep,
                              restore ? keep : ring[c],
                              (size_t)rows * sizeof(float));
        }
    }
}

bool Glm5Model::snapshot_save() {
    ckpt_join();   // (ckpt_save_snapshot may still be copying the snapshot this overwrites)
    for (Glm5Model* m : all_parts()) {
        if (m->fast_ == nullptr) return false;
        const Glm5Geometry& g = m->g_;
        const size_t run = (size_t) m->lay_.kda_run();   // glm-dsa B4.1
        int n_rec = 0;
        for (int il = m->l0_; il < m->l1_; ++il) n_rec += g.is_recr(il);
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        if (!snap_buf_alloc(&m->snap_, (size_t) n_rec * run, m->snap_host_)) {
            /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(dev_);
            return false;
        }
        int k = 0;
        for (int il = m->l0_; il < m->l1_; ++il)
            if (g.is_recr(il))
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                m->fast_->cs->memcpy(m->snap_ + (size_t)k++ * run,
                                     m->state_ + m->kda_S_[(size_t)il],
                                     run * sizeof(float));
        m->snap_pos_ = pos_;
        m->mtp_carry_snapshot(false);   // glm-dsa B15.3: the NextN carrier's copy
        m->snap_pool_copy(false);
        m->fast_->cs->wait();
        if (m->snap_pool_ == nullptr && m->lay_.snap_pool_floats() > 0) {   // glm-dsa B4.2: pool-less needs none
            /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(dev_);
            return false;
        }
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    return true;
}

bool Glm5Model::snapshot_restore() {
    for (Glm5Model* m : all_parts())
        if (m->fast_ == nullptr || m->snap_pos_ < 0) return false;
    for (Glm5Model* m : all_parts()) {
        const Glm5Geometry& g = m->g_;
        const size_t run = (size_t) m->lay_.kda_run();   // glm-dsa B4.1
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        int k = 0;
        for (int il = m->l0_; il < m->l1_; ++il)
            if (g.is_recr(il))
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                m->fast_->cs->memcpy(m->state_ + m->kda_S_[(size_t)il],
                                     m->snap_ + (size_t)k++ * run,
                                     run * sizeof(float));
        m->snap_pool_copy(true);
        m->mtp_carry_snapshot(true);   // glm-dsa B15.3: the NextN carrier's copy
        m->fast_->cs->wait();
        m->pos_ = m->snap_pos_;
        m->mtp_hx_pos_ = -1;   // (head_x is the continuation's, not the snapshot's)
    }
    // the drafter's positions from here on belong to the previous continuation
    if (cap_d_ != nullptr) cap_d_->reset(pos_);
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    return true;
}

// ---------------------------------------------------------------- conversation checkpoints
// A checkpoint is the snapshot's content at another position, kept in (pageable) host RAM: each half's KDA runs in
// layer order, then its open pool's rows (per DSA layer kpool-1 ik rows, then kpool-1 ig rows; snap_pool_copy's layout).

// the open pool's rows at `pos` (pool start .. + kpool - 2: contiguous in the ring) <-> host; on fast_->cs
void Glm5Model::ckpt_pool_copy(int64_t pos, float* host, bool restore) {
    const Glm5Geometry& g = g_;
    const std::vector<int> ls = dsa_layers();
    const int64_t rows = (int64_t) (g.idx_kpool - 1) * g.idx_key;   // floats per cache
    if (ls.empty() || rows <= 0 || ik_ring_ <= 0) return;
    const int64_t at = (int64_t) g.idx_key * ((pos - pos % g.idx_kpool) % ik_ring_);
    for (size_t i = 0; i < ls.size(); ++i) {
        float* ring[2] = {state_ + dsa_ik_[(size_t) ls[i]] + at, state_ + dsa_ig_[(size_t) ls[i]] + at};
        for (int c = 0; c < 2; ++c) {
            float* keep = host + (i * 2 + (size_t) c) * rows;
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            fast_->cs->memcpy(restore ? ring[c] : keep,
                              restore ? keep : ring[c],
                              (size_t)rows * sizeof(float));
        }
    }
}

bool Glm5Model::ckpt_save_snapshot(int slot, std::string &err) try {
    ckpt_join();
    if (slot < 0) {
        err = "checkpoint: no slot";
        return false;
    }
    std::vector<Glm5Model*> ms;
    for (Glm5Model* m : all_parts()) {
        if (m->fast_ == nullptr || m->snap_pos_ < 0 || m->snap_pos_ != snap_pos_ ||
            (m->snap_ == nullptr && m->snap_pool_ == nullptr)) {
            err = "checkpoint: no snapshot to copy";
            return false;
        }
        ms.push_back(m);
    }
    // the host buffers here (an allocation failure is reported now); the copies on the thread
    for (Glm5Model* m : ms) {
        const Glm5Geometry& g = m->g_;
        const size_t run = (size_t) g.d_inner() * g.kda_head_dim + (size_t) 3 * g.d_inner() * (g.d_conv - 1);
        int n_rec = 0;
        for (int il = m->l0_; il < m->l1_; ++il) n_rec += g.is_recr(il);
        const size_t pool = m->dsa_layers().size() * 2 * (size_t) (g.idx_kpool - 1) * (size_t) g.idx_key;
        if ((int) m->ckpt_buf_.size() <= slot) {
            m->ckpt_buf_.resize((size_t) slot + 1);
            m->ckpt_pos_.resize((size_t) slot + 1, -1);
        }
        m->ckpt_pos_[(size_t) slot] = -1;
        try {
            m->ckpt_buf_[(size_t) slot].resize((size_t) n_rec * run + pool);
        } catch (const std::bad_alloc&) {
            m->ckpt_buf_[(size_t) slot].clear();
            m->ckpt_buf_[(size_t) slot].shrink_to_fit();
            err = "checkpoint: no RAM for it";
            return false;
        }
    }
    ckpt_th_ = std::thread([ms, slot] {
        bool ok = true;
        for (Glm5Model* m : ms) {
            const Glm5Geometry& g = m->g_;
            const size_t run = (size_t) g.d_inner() * g.kda_head_dim + (size_t) 3 * g.d_inner() * (g.d_conv - 1);
            int n_rec = 0;
#pragma unroll
            for (int il = m->l0_; il < m->l1_; ++il) n_rec += g.is_recr(il);
            const size_t pool = m->dsa_layers().size() * 2 * (size_t) (g.idx_kpool - 1) * (size_t) g.idx_key;
            std::vector<float>& b = m->ckpt_buf_[(size_t) slot];
            /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(m->dev_);
            dpct::queue_ptr st = &dpct::get_in_order_queue();
            /* DPCT1025: The SYCL queue is created ignoring the flag and priority options. */
            ok = ok &&
                 DPCT_CHECK_ERROR(
                     st = dpct::get_current_device().create_queue(true)) == 0;
            // the snapshot's layout is the checkpoint's: the KDA runs in layer order, then snap_pool_copy's rows
            if (ok && n_rec > 0)
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                ok = DPCT_CHECK_ERROR(
                         st->memcpy(b.data(), m->snap_,
                                    (size_t)n_rec * run * sizeof(float))) == 0;
            if (ok && pool > 0)
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                ok = DPCT_CHECK_ERROR(st->memcpy(b.data() + (size_t)n_rec * run,
                                                 m->snap_pool_,
                                                 pool * sizeof(float))) == 0;
            if (st) {
                ok = DPCT_CHECK_ERROR(st->wait()) == 0 && ok;
                dpct::get_current_device().destroy_queue(st);
            }
            if (!ok) {
                /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                break;
            }
        }
        for (Glm5Model* m : ms) m->ckpt_pos_[(size_t) slot] = ok ? m->snap_pos_ : -1;
    });
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Glm5Model::ckpt_positional() const {
    if (g_.arch != GlmArch::GlmDsa) return false;
    for (const Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->fast_ == nullptr || m->lay_.open_rows() > 0) return false;
        for (int il = m->l0_; il < m->l1_; ++il)
            if (m->g_.is_recr(il)) return false;
    }
    return true;
}

bool Glm5Model::ckpt_save(int slot, std::string& err) { return ckpt_save_at(slot, -1, err); }

bool Glm5Model::ckpt_save_at(int slot, int64_t at, std::string &err) try {
    ckpt_join();
    if (slot < 0) {
        err = "checkpoint: no slot";
        return false;
    }
    for (Glm5Model* m : all_parts())
        if (m->fast_ == nullptr) {
            err = "checkpoint: needs the fast path";
            return false;
        }
    if (at >= 0 && (at > pos_ || !ckpt_positional())) {
        err = "checkpoint: no state at position " + std::to_string(at) + " (now " + std::to_string(pos_) + ")";
        return false;
    }
    for (Glm5Model* m : all_parts()) {
        const Glm5Geometry& g = m->g_;
        const int64_t p = at >= 0 ? at : m->pos_;
        const size_t run = (size_t) g.d_inner() * g.kda_head_dim + (size_t) 3 * g.d_inner() * (g.d_conv - 1);
        int n_rec = 0;
        for (int il = m->l0_; il < m->l1_; ++il) n_rec += g.is_recr(il);
        const size_t pool = m->dsa_layers().size() * 2 * (size_t) (g.idx_kpool - 1) * (size_t) g.idx_key;
        if ((int) m->ckpt_buf_.size() <= slot) {
            m->ckpt_buf_.resize((size_t) slot + 1);
            m->ckpt_pos_.resize((size_t) slot + 1, -1);
        }
        std::vector<float>& b = m->ckpt_buf_[(size_t) slot];
        m->ckpt_pos_[(size_t) slot] = -1;
        try {
            b.resize((size_t) n_rec * run + pool);
        } catch (const std::bad_alloc&) {
            b.clear();
            b.shrink_to_fit();
            err = "checkpoint: no RAM for it";
            return false;
        }
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        int k = 0;
        for (int il = m->l0_; il < m->l1_; ++il)
            if (g.is_recr(il))
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                m->fast_->cs->memcpy(b.data() + (size_t)k++ * run,
                                     m->state_ + m->kda_S_[(size_t)il],
                                     run * sizeof(float));
        m->ckpt_pool_copy(p, b.data() + (size_t) n_rec * run, false);
        if (DPCT_CHECK_ERROR(m->fast_->cs->wait()) != 0) {
            /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
            /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
            err = std::string("checkpoint: ") + maya::gpuport::error_name(0);
            /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(dev_);
            return false;
        }
        m->ckpt_pos_[(size_t) slot] = p;
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Glm5Model::ckpt_restore(int slot, std::string &err) try {
    ckpt_join();
    for (Glm5Model* m : all_parts())
        if (m->fast_ == nullptr || slot < 0 || (int) m->ckpt_pos_.size() <= slot || m->ckpt_pos_[(size_t) slot] < 0 ||
            m->ckpt_pos_[(size_t) slot] != ckpt_pos_[(size_t) slot]) {
            err = "checkpoint: slot " + std::to_string(slot) + " holds none";
            return false;
        }
    for (Glm5Model* m : all_parts()) {
        const Glm5Geometry& g = m->g_;
        const size_t run = (size_t) g.d_inner() * g.kda_head_dim + (size_t) 3 * g.d_inner() * (g.d_conv - 1);
        int n_rec = 0;
        for (int il = m->l0_; il < m->l1_; ++il) n_rec += g.is_recr(il);
        const std::vector<float>& b = m->ckpt_buf_[(size_t) slot];
        const int64_t pos = m->ckpt_pos_[(size_t) slot];
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        int k = 0;
        for (int il = m->l0_; il < m->l1_; ++il)
            if (g.is_recr(il))
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                m->fast_->cs->memcpy(m->state_ + m->kda_S_[(size_t)il],
                                     b.data() + (size_t)k++ * run,
                                     run * sizeof(float));
        m->ckpt_pool_copy(pos, const_cast<float*>(b.data()) + (size_t) n_rec * run, true);
        if (DPCT_CHECK_ERROR(m->fast_->cs->wait()) != 0) {
            /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
            /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
            err = std::string("checkpoint restore: ") +
                  maya::gpuport::error_name(0);
            /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(dev_);
            return false;
        }
        m->pos_ = pos;
        m->mtp_hx_pos_ = -1;   // (head_x is not the checkpoint's)
    }
    // the drafter's positions from here on belong to the previous continuation (as snapshot_restore)
    if (cap_d_ != nullptr) cap_d_->reset(pos_);
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// ---------------------------------------------------------------- conversation slots
// A conversation set aside while others run: per half, the snapshot's KDA states (snap_, taken just before its prompt's
// last token) and every DSA cache's rows up to that position - the latents, the indexer's two key rows and the pools,
// the NextN block's too.  The file: a header (magic, halves, positions, per half its layer range and run sizes), then
// per half the KDA snapshot and the DSA runs in that order.
namespace {
constexpr uint64_t kSlotMagic = 0x3254534C4159414Dull;   // "MAYALST2" (v2: the ik / ig ring's open pool only)
constexpr int64_t kSlotChunk = (int64_t) 16 << 20;   // floats: slot_save / slot_load copy a run this much at a time

// (start, floats) of each DSA cache run a slot of n positions holds on one half, in file order: in the state arena, or a
// KV-streamed layer's latents in its host copy (kv_host[il])
std::vector<std::pair<float*, int64_t>> slot_dsa_runs(const GlmStateLayout& lay, const Glm5Geometry& g, bool fast_mode,
                                                      bool lat_q8, int l0, int l1,
                                                      int mtp_il, float* state, const std::vector<uint8_t*>* kv_host,
                                                      const std::vector<int64_t>& lat, const std::vector<int64_t>& ik,
                                                      const std::vector<int64_t>& ig, const std::vector<int64_t>& pool,
                                                      int64_t n, const Glm5Model::KvStream* kv = nullptr) {
    std::vector<std::pair<float*, int64_t>> r;
    if (lay.glm_dsa()) {   // glm-dsa B4.1 / B4.2: the descriptor's runs (MAYALST3); L1-6: streamed ones in the host copy
        for (const auto& [off, floats] : lay.slot_runs(n)) r.push_back({dsa_run_ptr(lay, kv, state, off), floats});
        return r;
    }
    // FP16 latents take half a float each, INT8 records lat8_rec_bytes / 4
    const int64_t lat_pp = lat_q8      ? (int64_t) gf::lat8_rec_bytes(g.kv_lora) / 4
                           : fast_mode ? g.kv_lora / 2
                                       : g.kv_lora;
    const int64_t pools = (n + g.idx_kpool - 1) / g.idx_kpool;
    const auto dsa = [&](size_t il) {
        const bool host = kv_host != nullptr && (*kv_host)[il] != nullptr;
        r.push_back({host ? (float*) (*kv_host)[il] : state + lat[il], n * lat_pp});
        r.push_back({state + pool[il], pools * g.idx_key});   // (ik / ig: the open pool's rows, in snap_pool_)
        (void) ik;
        (void) ig;
    };
    if (mtp_il >= 0) dsa((size_t) mtp_il);
    for (int il = l0; il < l1; ++il)
        if (!g.is_recr(il)) dsa((size_t) il);
    return r;
}
}  // namespace

// AMD: slot_save's and slot_load's bounce (kSlotChunk floats), pinned once and kept.  They copied through a 64 MiB
// vector made for each call instead; on ROCm (7.2.3, gfx1201) the copy leaves part of that pageable memory registered
// with the driver (an SVM range), so freeing the vector unmaps a range amdgpu still tracks and it stops every GPU queue
// of the process (kgd2kfd_quiesce_mm) - at every conversation switch, whatever the THP settings.  On gfx1201 such a
// stop sometimes hangs the MES and the host (ROCm/TheRock #9299, #9861).  nullptr (CUDA builds, or the allocation
// failed): the vector, as before.
float* Glm5Model::slot_bounce() {
#if defined(MAYA_USE_HIP)
    if (slot_bounce_ == nullptr && !slot_bounce_tried_) {
        slot_bounce_tried_ = true;
        if (DPCT_CHECK_ERROR(slot_bounce_ = sycl::malloc_host((size_t) kSlotChunk * sizeof(float), dpct::get_in_order_queue())) != 0) {
            (void) (void)0;
            slot_bounce_ = nullptr;
            std::fprintf(stderr, "glm slots: the pinned bounce (%lld MB) did not allocate - slots copy through pageable "
                                 "memory, as before\n", (long long) (kSlotChunk * (int64_t) sizeof(float) >> 20));
        } else {
            std::fprintf(stderr, "glm slots: pinned bounce %lld MB (AMD: conversation switches free no registered "
                                 "memory)\n", (long long) (kSlotChunk * (int64_t) sizeof(float) >> 20));
        }
    }
    return slot_bounce_;
#else
    return nullptr;
#endif
}

uint64_t Glm5Model::slot_save(const std::string& path, std::string& err) {
    std::vector<Glm5Model*> halves;
    for (Glm5Model* m : all_parts()) {
        if (m->fast_ == nullptr || m->snap_pos_ < 0 || m->snap_pos_ != snap_pos_) {
            err = "no snapshot to save";
            return 0;
        }
        halves.push_back(m);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        err = "cannot write " + path;
        return 0;
    }
    const int64_t n = snap_pos_;
    const auto put = [&](const void* p, size_t bytes) { f.write((const char*) p, (std::streamsize) bytes); };
    const uint32_t nh = (uint32_t) halves.size();
    const uint64_t magic = glm_slot_magic(lay_);   // glm-dsa B4.2: v3 carries the fingerprint
    put(&magic, 8);
    if (magic == kGlmSlotMagicV3) {
        const GlmStateFingerprint fp = state_fp();   // glm-dsa B15.3: + the NextN block and carrier words
        put(fp.data(), sizeof(fp));
    }
    put(&nh, 4);
    put(&n, 8);
    std::vector<float> buf;
    float* const bounce = slot_bounce();   // AMD: pinned once (nullptr: buf, as before)
    double t_sync = 0, t_copy = 0, t_write = 0;
    for (Glm5Model* m : halves) {
        const Glm5Geometry& g = m->g_;
        const int64_t run = m->lay_.kda_run();   // glm-dsa B4.1
        int32_t n_rec = 0;
        for (int il = m->l0_; il < m->l1_; ++il) n_rec += g.is_recr(il);
        const auto runs = slot_dsa_runs(m->lay_, g, m->fast_mode_, m->lat_q8_, m->l0_, m->l1_, m->mtp_il_, m->state_,
                                        m->kv_ != nullptr ? &m->kv_->host : nullptr, m->dsa_lat_, m->dsa_ik_,
                                        m->dsa_ig_, m->dsa_pool_, n, m->kv_);
        const int32_t hdr[4] = {m->l0_, m->l1_, n_rec, (int32_t) runs.size()};
        put(hdr, sizeof(hdr));
        put(&run, 8);
        for (const auto& r : runs) put(&r.second, 8);
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        auto tq = std::chrono::steady_clock::now();
        m->fast_->cs->wait();
        t_sync += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq).count();
        std::vector<std::pair<const float*, int64_t>> src;
        if (n_rec > 0) src.push_back({m->snap_, (int64_t) n_rec * run});
        const int64_t pool_rows = m->lay_.snap_pool_floats();   // glm-dsa B4.2
        if (pool_rows > 0) src.push_back({m->snap_pool_, pool_rows});
        for (const auto& r : runs) src.push_back({r.first, r.second});
        for (const auto& s : src) {
            constexpr int64_t kChunk = kSlotChunk;   // floats
            for (int64_t at = 0; at < s.second; at += kChunk) {
                const int64_t c = std::min(kChunk, s.second - at);
                if (bounce == nullptr) buf.resize((size_t) c);
                float* const bp = bounce != nullptr ? bounce : buf.data();
                tq = std::chrono::steady_clock::now();
                // (Default: a streamed layer's latents are pinned host memory)
                if (DPCT_CHECK_ERROR(
                        dpct::get_in_order_queue()
                            .memcpy(bp, s.first + at, (size_t)c * sizeof(float))
                            .wait()) != 0) {
                    /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
                    dpct::select_device(dev_);
                    err = "the state did not copy back";
                    return 0;
                }
                const auto tw = std::chrono::steady_clock::now();
                t_copy += std::chrono::duration<double, std::milli>(tw - tq).count();
                put(bp, (size_t) c * sizeof(float));
                t_write += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count();
            }
        }
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    if (magic == kGlmSlotMagicV3 && !mtp_slot_put(f, err)) return 0;   // glm-dsa B15.3: the MTP1 carrier trailer
    if (getenv("MAYA_GLM_SLOT_TIMING"))
        std::fprintf(stderr, "glm slots: save %lld positions - sync %.0f ms, copy %.0f ms, write %.0f ms\n",
                     (long long) n, t_sync, t_copy, t_write);
    f.flush();
    if (!f) {
        err = "writing " + path + " failed (disk full?)";
        return 0;
    }
    return (uint64_t) f.tellp();
}

bool Glm5Model::slot_load(const std::string& path, int64_t n_pos, std::string& err) {
    ckpt_join();   // (ckpt_save_snapshot reads snap_ / snap_pool_)
    dflash_reset();   // another conversation's state: the drafter's cached positions are not its
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot read " + path;
        return false;
    }
    const auto get = [&](void* p, size_t bytes) { return (bool) f.read((char*) p, (std::streamsize) bytes); };
    uint64_t magic = 0;
    uint32_t nh = 0;
    int64_t n = 0;
    std::vector<Glm5Model*> halves = all_parts();
    GlmStateFingerprint fp{};   // glm-dsa B4.2: v2 is Flash's (no fingerprint), v3 must match this model's
    const bool v2 = get(&magic, 8) && magic == kGlmSlotMagicV2 && !lay_.glm_dsa();
    const bool v3 = !v2 && magic == kGlmSlotMagicV3 && get(fp.data(), sizeof(fp)) && fp == state_fp();   // glm-dsa B15.3
    if (!(v2 || v3) || !get(&nh, 4) || !get(&n, 8) || nh != halves.size() || n != n_pos ||
        n <= 0 || n > max_ctx_) {
        err = "not a slot of this model";
        return false;
    }
    std::vector<float> buf;
    float* const bounce = slot_bounce();   // AMD: pinned once (nullptr: buf, as before)
    for (Glm5Model* m : halves) {
        if (m->fast_ == nullptr) {
            err = "no fast path";
            return false;
        }
        const Glm5Geometry& g = m->g_;
        const int64_t run = m->lay_.kda_run();   // glm-dsa B4.1
        int32_t n_rec = 0;
        for (int il = m->l0_; il < m->l1_; ++il) n_rec += g.is_recr(il);
        const auto runs = slot_dsa_runs(m->lay_, g, m->fast_mode_, m->lat_q8_, m->l0_, m->l1_, m->mtp_il_, m->state_,
                                        m->kv_ != nullptr ? &m->kv_->host : nullptr, m->dsa_lat_, m->dsa_ik_,
                                        m->dsa_ig_, m->dsa_pool_, n, m->kv_);
        int32_t hdr[4] = {};
        int64_t frun = 0;
        if (!get(hdr, sizeof(hdr)) || !get(&frun, 8) || hdr[0] != m->l0_ || hdr[1] != m->l1_ || hdr[2] != n_rec ||
            hdr[3] != (int32_t) runs.size() || frun != run) {
            err = "the slot's layout differs from this model's";
            return false;
        }
        for (const auto& r : runs) {
            int64_t fl = 0;
            if (!get(&fl, 8) || fl != r.second) {
                err = "the slot's layout differs from this model's";
                return false;
            }
        }
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        m->fast_->cs->wait();
        if (!snap_buf_alloc(&m->snap_, (size_t) n_rec * run, m->snap_host_)) {
            /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(dev_);
            err = "the snapshot did not allocate";
            return false;
        }
        std::vector<std::pair<float*, int64_t>> dst;
        if (n_rec > 0) dst.push_back({m->snap_, (int64_t) n_rec * run});
        const int64_t pool_rows = m->lay_.snap_pool_floats();   // glm-dsa B4.2
        if (pool_rows > 0) {
            if (!snap_buf_alloc(&m->snap_pool_, (size_t) pool_rows, m->snap_host_)) {
                /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
                dpct::select_device(dev_);
                err = "the snapshot did not allocate";
                return false;
            }
            dst.push_back({m->snap_pool_, pool_rows});
        }
        for (const auto& r : runs) dst.push_back({r.first, r.second});
        for (const auto& d : dst) {
            constexpr int64_t kChunk = kSlotChunk;
            for (int64_t at = 0; at < d.second; at += kChunk) {
                const int64_t c = std::min(kChunk, d.second - at);
                if (bounce == nullptr) buf.resize((size_t) c);
                float* const bp = bounce != nullptr ? bounce : buf.data();
                if (!get(bp, (size_t)c * sizeof(float)) ||
                    DPCT_CHECK_ERROR(
                        dpct::get_in_order_queue()
                            .memcpy(d.first + at, bp, (size_t)c * sizeof(float))
                            .wait()) != 0) {
                    /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
                    dpct::select_device(dev_);
                    err = "the slot did not read back";
                    return false;
                }
            }
        }
        m->kv_stream_reset_maps();   // KV streaming: the slots held the other conversation's blocks
        m->snap_pos_ = n;
    }
    if (v3) mtp_slot_get(f, n, true);   // glm-dsa B15.3: the carrier row of the NextN block
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    // the KDA states go from the snapshot into the live state, as snapshot_restore does (it also sets the position)
    if (!snapshot_restore()) {
        err = "the snapshot did not restore";
        return false;
    }
    return true;
}

// The RAM version of the two above: the same byte stream (header, per half, payload), but between
// caller-held vector<uint8_t> and the state directly - no file, no bounce buffer.  slot_save sizes the
// buffer exactly first (slot_dsa_runs is read-only, so the layout can be taken before any byte moves),
// and any allocation failure is caught (the caller falls back to the disk path).
uint64_t Glm5Model::slot_save(std::vector<uint8_t>& data, std::string& err) {
    std::vector<Glm5Model*> halves;
    for (Glm5Model* m : all_parts()) {
        if (m->fast_ == nullptr || m->snap_pos_ < 0 || m->snap_pos_ != snap_pos_) {
            err = "no snapshot to save";
            return 0;
        }
        halves.push_back(m);
    }
    const int64_t n = snap_pos_;
    // the layout of every half first: run sizes and the payload's exact total
    struct Half {
        Glm5Model* m;
        const Glm5Geometry* g;
        int64_t run = 0, pool_rows = 0;
        int32_t n_rec = 0;
        std::vector<std::pair<float*, int64_t>> runs;
    };
    std::vector<Half> hs;
    uint64_t total = 8 + 4 + 8;
    for (Glm5Model* m : halves) {
        const Glm5Geometry& g = m->g_;
        Half h;
        h.m = m;
        h.g = &g;
        h.run = (int64_t) g.d_inner() * g.kda_head_dim + (int64_t) 3 * g.d_inner() * (g.d_conv - 1);
        for (int il = m->l0_; il < m->l1_; ++il) h.n_rec += g.is_recr(il);
        h.runs = slot_dsa_runs(m->lay_, g, m->fast_mode_, m->lat_q8_, m->l0_, m->l1_, m->mtp_il_, m->state_,
                               m->kv_ != nullptr ? &m->kv_->host : nullptr, m->dsa_lat_, m->dsa_ik_,
                               m->dsa_ig_, m->dsa_pool_, n, m->kv_);
        h.pool_rows = (int64_t) m->dsa_layers().size() * 2 * (g.idx_kpool - 1) * g.idx_key;
        int64_t payload = (int64_t) h.n_rec * h.run + (h.pool_rows > 0 ? h.pool_rows : 0);
        for (const auto& r : h.runs) payload += r.second;
        total += 16 + 8 + 8 * (uint64_t) h.runs.size() + (uint64_t) payload * sizeof(float);
        hs.push_back(std::move(h));
    }
    if (data.size() < total) {
        try {
            data.resize(total);
        } catch (const std::bad_alloc&) {
            char m[160];
            std::snprintf(m, sizeof m, "the RAM slot does not fit (%.1f GB free for it)", (double) total / 1e9);
            err = m;
            return 0;
        }
    }
    double t_sync = 0, t_copy = 0;
    size_t pos = 0;
    const auto put = [&](const void* p, size_t bytes) {
        std::memcpy(data.data() + pos, p, bytes);
        pos += bytes;
    };
    const uint32_t nh = (uint32_t) halves.size();
    put(&kSlotMagic, 8);
    put(&nh, 4);
    put(&n, 8);
    for (const Half& h : hs) {
        const Glm5Model* m = h.m;
        const Glm5Geometry& g = *h.g;
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        auto tq = std::chrono::steady_clock::now();
        m->fast_->cs->wait();
        t_sync += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq).count();
        const int32_t hdr[4] = {m->l0_, m->l1_, h.n_rec, (int32_t) h.runs.size()};
        put(hdr, sizeof(hdr));
        put(&h.run, 8);
        for (const auto& r : h.runs) put(&r.second, 8);
        std::vector<std::pair<const float*, int64_t>> src;
        if (h.n_rec > 0) src.push_back({m->snap_, (int64_t) h.n_rec * h.run});
        if (h.pool_rows > 0) src.push_back({m->snap_pool_, h.pool_rows});
        for (const auto& r : h.runs) src.push_back({r.first, r.second});
        constexpr int64_t kChunk = (int64_t) 16 << 20;   // floats
        for (const auto& s : src)
            for (int64_t at = 0; at < s.second; at += kChunk) {
                const int64_t c = std::min(kChunk, s.second - at);
                const auto tc = std::chrono::steady_clock::now();
                if (DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                         .memcpy(data.data() + pos,
                                                 s.first + at,
                                                 (size_t)c * sizeof(float))
                                         .wait()) != 0) {
                    /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
                    dpct::select_device(dev_);
                    err = "the state did not copy back";
                    return 0;
                }
                t_copy += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
                pos += (size_t) c * sizeof(float);
            }
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    if (lay_.glm_dsa()) {   // glm-dsa B15.3: the NextN carrier row after the halves (slot_load reads it back)
        std::ostringstream os(std::ios::binary);
        if (!mtp_slot_put(os, err)) return 0;
        const std::string t = os.str();
        data.insert(data.end(), t.begin(), t.end());
        total += t.size();
    }
    if (getenv("MAYA_GLM_SLOT_TIMING"))
        std::fprintf(stderr, "glm slots: save %lld positions to RAM - sync %.0f ms, copy %.0f ms\n",
                     (long long) n, t_sync, t_copy);
    return total;
}

bool Glm5Model::slot_load(const std::vector<uint8_t>& data, int64_t n_pos, std::string& err) {
    ckpt_join();   // (ckpt_save_snapshot reads snap_ / snap_pool_)
    dflash_reset();   // another conversation's state: the drafter's cached positions are not its
    size_t pos = 0;
    const auto get = [&](void* p, size_t bytes) {
        if (pos + bytes > data.size()) return false;
        std::memcpy(p, data.data() + pos, bytes);
        pos += bytes;
        return true;
    };
    uint64_t magic = 0;
    uint32_t nh = 0;
    int64_t n = 0;
    std::vector<Glm5Model*> halves = all_parts();
    if (!get(&magic, 8) || !get(&nh, 4) || !get(&n, 8) || magic != kSlotMagic || nh != halves.size() || n != n_pos ||
        n <= 0 || n > max_ctx_) {
        err = "not a slot of this model";
        return false;
    }
    for (Glm5Model* m : halves) {
        if (m->fast_ == nullptr) {
            err = "no fast path";
            return false;
        }
        const Glm5Geometry& g = m->g_;
        const int64_t run = (int64_t) g.d_inner() * g.kda_head_dim + (int64_t) 3 * g.d_inner() * (g.d_conv - 1);
        int32_t n_rec = 0;
        for (int il = m->l0_; il < m->l1_; ++il) n_rec += g.is_recr(il);
        const auto runs = slot_dsa_runs(m->lay_, g, m->fast_mode_, m->lat_q8_, m->l0_, m->l1_, m->mtp_il_, m->state_,
                                        m->kv_ != nullptr ? &m->kv_->host : nullptr, m->dsa_lat_, m->dsa_ik_,
                                        m->dsa_ig_, m->dsa_pool_, n_pos, m->kv_);
        int32_t hdr[4] = {};
        int64_t frun = 0;
        if (!get(hdr, sizeof(hdr)) || !get(&frun, 8) || hdr[0] != m->l0_ || hdr[1] != m->l1_ || hdr[2] != n_rec ||
            hdr[3] != (int32_t) runs.size() || frun != run) {
            err = "the slot's layout differs from this model's";
            return false;
        }
        for (const auto& r : runs) {
            int64_t fl = 0;
            if (!get(&fl, 8) || fl != r.second) {
                err = "the slot's layout differs from this model's";
                return false;
            }
        }
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        m->fast_->cs->wait();
        if (!snap_buf_alloc(&m->snap_, (size_t) n_rec * run, m->snap_host_)) {
            /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(dev_);
            err = "the snapshot did not allocate";
            return false;
        }
        std::vector<std::pair<float*, int64_t>> dst;
        if (n_rec > 0) dst.push_back({m->snap_, (int64_t) n_rec * run});
        const int64_t pool_rows = (int64_t) m->dsa_layers().size() * 2 * (g.idx_kpool - 1) * g.idx_key;
        if (pool_rows > 0) {
            if (!snap_buf_alloc(&m->snap_pool_, (size_t) pool_rows, m->snap_host_)) {
                /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
                dpct::select_device(dev_);
                err = "the snapshot did not allocate";
                return false;
            }
            dst.push_back({m->snap_pool_, pool_rows});
        }
        for (const auto& r : runs) dst.push_back({r.first, r.second});
        for (const auto& d : dst) {
            constexpr int64_t kChunk = (int64_t) 16 << 20;
            for (int64_t at = 0; at < d.second; at += kChunk) {
                const int64_t c = std::min(kChunk, d.second - at);
                if ((uint64_t)pos + (uint64_t)c * sizeof(float) > data.size() ||
                    DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                         .memcpy(d.first + at,
                                                 data.data() + pos,
                                                 (size_t)c * sizeof(float))
                                         .wait()) != 0) {
                    /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
                    dpct::select_device(dev_);
                    err = "the slot did not read back";
                    return false;
                }
                pos += (size_t) c * sizeof(float);
            }
        }
        m->kv_stream_reset_maps();   // KV streaming: the slots held the other conversation's blocks
        m->snap_pos_ = n;
    }
    if (lay_.glm_dsa() && pos < data.size()) {   // glm-dsa B15.3: the carrier trailer (slot_save below wrote it)
        std::istringstream is(std::string((const char*) data.data() + pos, data.size() - pos), std::ios::binary);
        mtp_slot_get(is, n, true);
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    // the KDA states go from the snapshot into the live state, as snapshot_restore does (it also sets the position)
    if (!snapshot_restore()) {
        err = "the snapshot did not restore";
        return false;
    }
    return true;
}

bool Glm5Model::forward_fast(const std::vector<int32_t> &tokens,
                             std::vector<float> &logits_out,
                             std::string &err) try {
    FastState* F = fast_;
    for (int32_t t : tokens) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!fast_token(t, err)) return false;
        F->ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++F->tokens;
    }
    if (host_logits_) {
        Glm5Model* tail = this;
        while (tail->split_next_) tail = tail->split_next_.get();
        /* DPCT1093: The "tail->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(tail->dev_);
        logits_out.resize((size_t) g_.n_vocab);
        if (DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                 .memcpy(logits_out.data(),
                                         tail->sc_ + tail->sc_logits,
                                         (size_t)g_.n_vocab * sizeof(float))
                                 .wait()) != 0) {
            err = "glm fast: logits copy";
            return false;
        }
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}  // namespace maya::core
