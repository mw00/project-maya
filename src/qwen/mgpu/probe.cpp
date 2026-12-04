// src/mgpu/probe.cpp - the topology probe (probe.hpp).  Measures, never assumes; a failed measurement is a warning and a zero, not an abort.
#include "maya/qwen/mgpu/probe.hpp"

#include "probe_kernels.hpp"
#include "rt_util.hpp"
#include "maya/qwen/mgpu/device_guard.hpp"
#include "maya/qwen/mgpu/pcie_link.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace maya::qwen::mgpu {

namespace {

using Clock = std::chrono::steady_clock;

double us_since(Clock::time_point t0) { return std::chrono::duration<double, std::micro>(Clock::now() - t0).count(); }

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

std::string fmt_ver(int v) {
    char b[48];
    std::snprintf(b, sizeof(b), "%d.%d", v / 1000, (v % 1000) / 10);
    return b;
}

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

struct Timer {   // device-side timing of work on one stream
    rt::Event a, b;
    bool init(int dev) { return a.create(dev, true) && b.create(dev, true); }
    void start(cudaStream_t s) { cudaEventRecord(a.get(), s); }
    // milliseconds, or -1 when the events failed
    double stop(cudaStream_t s) {
        cudaEventRecord(b.get(), s);
        if (cudaEventSynchronize(b.get()) != cudaSuccess) { (void) cudaGetLastError(); return -1.0; }
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, a.get(), b.get()) != cudaSuccess) { (void) cudaGetLastError(); return -1.0; }
        return (double) ms;
    }
};

// best GB/s of `reps` copies of n bytes on stream s (current device = the stream's)
double best_copy_gbps(Timer& t, cudaStream_t s, void* dst, const void* src, size_t n, cudaMemcpyKind kind, int reps, double traffic_factor = 1.0) {
    if (cudaMemcpyAsync(dst, src, n, kind, s) != cudaSuccess) { (void) cudaGetLastError(); return 0.0; }   // warm-up
    if (cudaStreamSynchronize(s) != cudaSuccess) { (void) cudaGetLastError(); return 0.0; }
    double best = 0.0;
    for (int r = 0; r < std::max(1, reps); ++r) {
        t.start(s);
        if (cudaMemcpyAsync(dst, src, n, kind, s) != cudaSuccess) { (void) cudaGetLastError(); return best; }
        const double ms = t.stop(s);
        if (ms > 0.0) best = std::max(best, traffic_factor * (double) n / (ms * 1e6));
    }
    return best;
}

// median microseconds of a 64-byte copy plus the stream sync
double copy_latency_us(cudaStream_t s, void* dst, const void* src, cudaMemcpyKind kind, int samples) {
    std::vector<double> v;
    for (int i = 0; i < samples + 10; ++i) {
        const auto t0 = Clock::now();
        if (cudaMemcpyAsync(dst, src, 64, kind, s) != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) { (void) cudaGetLastError(); return 0.0; }
        if (i >= 10) v.push_back(us_since(t0));   // the first ten warm the path
    }
    return median(std::move(v));
}

// ---------------------------------------------------------------------------------------------------------------- one device

void probe_static(int ordinal, DeviceInfo& d, std::vector<std::string>& warn) {
    d.ordinal = ordinal;
    cudaDeviceProp prop;
    std::memset(&prop, 0, sizeof(prop));
    if (cudaGetDeviceProperties(&prop, ordinal) == cudaSuccess) d.name = prop.name;
    else { (void) cudaGetLastError(); warn.push_back("device " + std::to_string(ordinal) + ": properties unavailable"); }
    char bdf[64] = {};
    if (cudaDeviceGetPCIBusId(bdf, (int) sizeof(bdf), ordinal) == cudaSuccess) d.pci_bdf = bdf;
    else (void) cudaGetLastError();
    for (char& c : d.pci_bdf) c = (char) std::tolower((unsigned char) c);
    int v = 0;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, ordinal) == cudaSuccess) d.sms = v;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrClockRate, ordinal) == cudaSuccess && v > 0) d.clock_ghz = (double) v / 1e6;
    (void) cudaGetLastError();
    if (cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, ordinal) == cudaSuccess) d.uma = v != 0;
    (void) cudaGetLastError();
#if defined(MAYA_QWEN_USE_HIP)
    std::string arch = prop.gcnArchName;
    arch = arch.substr(0, arch.find(':'));
    d.arch_name = arch;
    d.cc_major = d.cc_minor = d.arch = 0;
#else
    int maj = 0, min = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, ordinal);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, ordinal);
    (void) cudaGetLastError();
    d.cc_major = maj;
    d.cc_minor = min;
    d.arch = maj * 10 + min;
    d.arch_name = "sm_" + std::to_string(d.arch);
#endif
    // a kernel watchdog means a display (or WDDM) shares the card: a long spinning kernel can be killed by the OS
    if (cudaDeviceGetAttribute(&v, cudaDevAttrKernelExecTimeout, ordinal) == cudaSuccess) d.drives_display = v != 0;
    (void) cudaGetLastError();
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) { d.vram_free = fr; d.vram_total = tot; }
    else { (void) cudaGetLastError(); warn.push_back("device " + std::to_string(ordinal) + ": memory info unavailable"); }
    const PcieLink pl = read_pcie_link(d.pci_bdf);
    if (pl.ok) { d.pcie_gen = pl.gen; d.pcie_width = pl.width; d.pcie_gen_max = pl.gen_max; d.pcie_width_max = pl.width_max; }
}

void probe_measure(DeviceInfo& d, const ProbeOptions& o, std::vector<std::string>& warn) {
    const std::string tag = "device " + std::to_string(d.ordinal) + ": ";
    rt::Stream s;
    Timer t;
    if (!s.create(d.ordinal) || !t.init(d.ordinal)) { warn.push_back(tag + "cannot create a stream; nothing measured"); return; }
    const size_t n = o.bw_bytes;
    // device memory: a copy reads and writes every byte
    {
        const size_t mn = std::min<size_t>(256u << 20, (size_t) (d.vram_free / 6));
        rt::DevBuf a, b;
        if (mn >= (8u << 20) && a.alloc(d.ordinal, mn) && b.alloc(d.ordinal, mn))
            d.mem_bw_gbps = best_copy_gbps(t, s.get(), b.get(), a.get(), mn, cudaMemcpyDeviceToDevice, o.reps, 2.0);
        else warn.push_back(tag + "not enough free memory to measure device bandwidth");
    }
    // pinned host memory, both directions
    {
        rt::HostBuf h;
        rt::DevBuf db;
        if (!h.alloc(n, false) || !db.alloc(d.ordinal, n)) { warn.push_back(tag + "cannot allocate the host-copy buffers"); }
        else {
            std::memset(h.get(), 1, n);
            d.h2d_gbps = best_copy_gbps(t, s.get(), db.get(), h.get(), n, cudaMemcpyHostToDevice, o.reps);
            d.d2h_gbps = best_copy_gbps(t, s.get(), h.get(), db.get(), n, cudaMemcpyDeviceToHost, o.reps);
            d.h2d_us = copy_latency_us(s.get(), db.get(), h.get(), cudaMemcpyHostToDevice, o.lat_samples);
            d.d2h_us = copy_latency_us(s.get(), h.get(), db.get(), cudaMemcpyDeviceToHost, o.lat_samples);
        }
    }
    // kernels reading and writing mapped host memory
    {
        rt::HostBuf m;
        rt::DevBuf sink;
        if (!m.alloc(n, true) || !sink.alloc(d.ordinal, 64)) { warn.push_back(tag + "cannot map host memory for a kernel"); }
        else if (void* dp = m.device_ptr(d.ordinal); dp == nullptr) { warn.push_back(tag + "mapped host memory has no device address"); }
        else {
            std::memset(m.get(), 0, n);
            const int blocks = std::max(8, d.sms * 4);
            auto run = [&](bool write) {
                double best = 0.0;
                for (int r = -1; r < std::max(1, o.reps); ++r) {   // r = -1 warms the page tables
                    t.start(s.get());
                    const bool ok = write ? detail::launch_write_mapped(dp, n, blocks, s.get())
                                          : detail::launch_read_mapped(dp, n, (float*) sink.get(), blocks, s.get());
                    if (!ok) return 0.0;
                    const double ms = t.stop(s.get());
                    if (r >= 0 && ms > 0.0) best = std::max(best, (double) n / (ms * 1e6));
                }
                return best;
            };
            d.mapped_read_gbps = run(false);
            d.mapped_write_gbps = run(true);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------- one pair

struct PairCtx {
    DeviceSet* set;
    size_t i, j;
    const ProbeOptions* opt;
    std::vector<std::string>* warn;
};

// D2H on i then H2D on j through two pinned chunks, the two copies overlapping: the staged route as the transport runs it
double staged_gbps(int di, int dj, size_t total, int reps) {
    constexpr size_t kChunk = 4u << 20;
    const size_t chunks = std::max<size_t>(2, total / kChunk);
    rt::Stream si, sj;
    rt::DevBuf src, dst;
    rt::HostBuf host;
    rt::Event ed[2], eh[2];
    if (!si.create(di) || !sj.create(dj) || !src.alloc(di, kChunk * chunks) || !dst.alloc(dj, kChunk * chunks) || !host.alloc(2 * kChunk, false)) return 0.0;
    for (int k = 0; k < 2; ++k) if (!ed[k].create(di, false) || !eh[k].create(dj, false)) return 0.0;
    std::memset(host.get(), 1, 2 * kChunk);
    double best = 0.0;
    for (int r = -1; r < std::max(1, reps); ++r) {
        const auto t0 = Clock::now();
        bool ok = true;
        for (size_t c = 0; c < chunks && ok; ++c) {
            const int b = (int) (c & 1);
            char* h = (char*) host.get() + (size_t) b * kChunk;
            {
                DeviceGuard g(di);
                if (c >= 2) ok = ok && cudaStreamWaitEvent(si.get(), eh[b].get(), 0) == cudaSuccess;   // the earlier upload from this buffer has run
                ok = ok && cudaMemcpyAsync(h, (char*) src.get() + c * kChunk, kChunk, cudaMemcpyDeviceToHost, si.get()) == cudaSuccess;
                ok = ok && cudaEventRecord(ed[b].get(), si.get()) == cudaSuccess;
            }
            {
                DeviceGuard g(dj);
                ok = ok && cudaStreamWaitEvent(sj.get(), ed[b].get(), 0) == cudaSuccess;
                ok = ok && cudaMemcpyAsync((char*) dst.get() + c * kChunk, h, kChunk, cudaMemcpyHostToDevice, sj.get()) == cudaSuccess;
                ok = ok && cudaEventRecord(eh[b].get(), sj.get()) == cudaSuccess;
            }
        }
        ok = ok && si.sync() && sj.sync();
        if (!ok) { (void) cudaGetLastError(); return 0.0; }
        const double sec = us_since(t0) / 1e6;
        if (r >= 0 && sec > 0.0) best = std::max(best, (double) (kChunk * chunks) / (sec * 1e9));
    }
    return best;
}

double staged_latency_us(int di, int dj, int samples) {
    rt::Stream si, sj;
    rt::DevBuf a, b;
    rt::HostBuf h;
    if (!si.create(di) || !sj.create(dj) || !a.alloc(di, 64) || !b.alloc(dj, 64) || !h.alloc(64, false)) return 0.0;
    std::vector<double> v;
    for (int k = 0; k < samples + 10; ++k) {
        const auto t0 = Clock::now();
        {
            DeviceGuard g(di);
            if (cudaMemcpyAsync(h.get(), a.get(), 64, cudaMemcpyDeviceToHost, si.get()) != cudaSuccess || !si.sync()) { (void) cudaGetLastError(); return 0.0; }
        }
        {
            DeviceGuard g(dj);
            if (cudaMemcpyAsync(b.get(), h.get(), 64, cudaMemcpyHostToDevice, sj.get()) != cudaSuccess || !sj.sync()) { (void) cudaGetLastError(); return 0.0; }
        }
        if (k >= 10) v.push_back(us_since(t0));
    }
    return median(std::move(v));
}

// A direct copy from `from` to `to`: exact data? and how long did one 64 KiB copy take (the #2666 stall shows as ~98 ms)?
struct DirectTest { bool ran = false, exact = false; double copy_ms = 0.0; };
DirectTest direct_data_test(int from, int to) {
    constexpr size_t kN = 1u << 14;   // floats
    DirectTest r;
    std::vector<float> h(kN), back(kN, 0.0f);
    for (size_t i = 0; i < kN; ++i) h[i] = 1.0f + (float) ((i * 2654435761u) % 4093u);
    rt::DevBuf a, b;
    rt::Stream s;
    if (!a.alloc(from, kN * 4) || !b.alloc(to, kN * 4) || !s.create(from)) return r;
    {
        DeviceGuard g(from);
        if (cudaMemcpy(a.get(), h.data(), kN * 4, cudaMemcpyHostToDevice) != cudaSuccess) { (void) cudaGetLastError(); return r; }
    }
    {
        DeviceGuard g(to);
        if (cudaMemset(b.get(), 0, kN * 4) != cudaSuccess) { (void) cudaGetLastError(); return r; }
        (void) cudaDeviceSynchronize();
    }
    const auto t0 = Clock::now();
    {
        DeviceGuard g(from);
        if (cudaMemcpyPeerAsync(b.get(), to, a.get(), from, kN * 4, s.get()) != cudaSuccess || !s.sync()) { (void) cudaGetLastError(); return r; }
    }
    r.copy_ms = us_since(t0) / 1000.0;
    {
        DeviceGuard g(to);
        if (cudaMemcpy(back.data(), b.get(), kN * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { (void) cudaGetLastError(); return r; }
    }
    r.ran = true;
    r.exact = std::memcmp(back.data(), h.data(), kN * 4) == 0;
    return r;
}

double p2p_gbps(int from, int to, size_t total, int reps) {
    rt::DevBuf a, b;
    rt::Stream s;
    if (!a.alloc(from, total) || !b.alloc(to, total) || !s.create(from)) return 0.0;
    DeviceGuard g(from);
    double best = 0.0;
    for (int r = -1; r < std::max(1, reps); ++r) {
        const auto t0 = Clock::now();
        if (cudaMemcpyPeerAsync(b.get(), to, a.get(), from, total, s.get()) != cudaSuccess || !s.sync()) { (void) cudaGetLastError(); return 0.0; }
        const double sec = us_since(t0) / 1e6;
        if (r >= 0 && sec > 0.0) best = std::max(best, (double) total / (sec * 1e9));
    }
    return best;
}

double p2p_latency_us(int from, int to, int samples) {
    rt::DevBuf a, b;
    rt::Stream s;
    if (!a.alloc(from, 64) || !b.alloc(to, 64) || !s.create(from)) return 0.0;
    DeviceGuard g(from);
    std::vector<double> v;
    for (int k = 0; k < samples + 10; ++k) {
        const auto t0 = Clock::now();
        if (cudaMemcpyPeerAsync(b.get(), to, a.get(), from, 64, s.get()) != cudaSuccess || !s.sync()) { (void) cudaGetLastError(); return 0.0; }
        if (k >= 10) v.push_back(us_since(t0));
    }
    return median(std::move(v));
}

// Half of a flag round trip through mapped host memory between two cards (the doorbell's path).  0 when it timed out or could not run.
double doorbell_latency_us(int di, int dj, std::string& note) {
    constexpr uint32_t kIters = 5000;
    constexpr uint32_t kSpin = 1u << 20;
    rt::HostBuf flags;
    rt::DevBuf sti, stj;
    rt::Stream si, sj;
    if (!flags.alloc(512, true) || !sti.alloc(di, 16) || !stj.alloc(dj, 16) || !si.create(di) || !sj.create(dj)) { note = "cannot set up the flag ping-pong"; return 0.0; }
    std::memset(flags.get(), 0, 512);
    // two flags on different cache lines: A (i writes, j reads) and B (j writes, i reads)
    volatile uint32_t* a_i = (volatile uint32_t*) ((char*) flags.device_ptr(di));
    volatile uint32_t* b_i = (volatile uint32_t*) ((char*) flags.device_ptr(di) + 256);
    volatile uint32_t* a_j = (volatile uint32_t*) ((char*) flags.device_ptr(dj));
    volatile uint32_t* b_j = (volatile uint32_t*) ((char*) flags.device_ptr(dj) + 256);
    if (a_i == nullptr || a_j == nullptr) { note = "mapped flags have no device address"; return 0.0; }
    {
        DeviceGuard g(di);
        (void) cudaMemset(sti.get(), 0, 16);
    }
    {
        DeviceGuard g(dj);
        (void) cudaMemset(stj.get(), 0, 16);
    }
    {
        DeviceGuard g(dj);
        if (!detail::launch_pingpong(b_j, a_j, kIters, 0, kSpin, (uint32_t*) stj.get(), sj.get())) { note = "ping-pong launch failed (responder)"; return 0.0; }
    }
    const auto t0 = Clock::now();
    {
        DeviceGuard g(di);
        if (!detail::launch_pingpong(a_i, b_i, kIters, 1, kSpin, (uint32_t*) sti.get(), si.get())) { note = "ping-pong launch failed (starter)"; return 0.0; }
    }
    const bool oki = si.sync();
    const double us = us_since(t0);
    const bool okj = sj.sync();
    uint32_t sa = 1, sb = 1;
    {
        DeviceGuard g(di);
        (void) cudaMemcpy(&sa, sti.get(), 4, cudaMemcpyDeviceToHost);
    }
    {
        DeviceGuard g(dj);
        (void) cudaMemcpy(&sb, stj.get(), 4, cudaMemcpyDeviceToHost);
    }
    if (!oki || !okj) { note = "ping-pong kernels failed"; (void) cudaGetLastError(); return 0.0; }
    if (sa != 0 || sb != 0) { note = "flag ping-pong timed out (the cards do not see each other's mapped writes in time)"; return 0.0; }
    return us / (2.0 * kIters);
}

void probe_pair(PairCtx& c) {
    DeviceSet& set = *c.set;
    const ProbeOptions& o = *c.opt;
    const size_t i = c.i, j = c.j;
    const DeviceInfo& di = set.dev(i);
    const DeviceInfo& dj = set.dev(j);
    const std::string tag = "pair " + std::to_string(i) + "<->" + std::to_string(j) + ": ";
    Link& fij = set.link_mut(i, j);
    Link& fji = set.link_mut(j, i);
    fij = Link();
    fji = Link();
    fij.path = fji.path = Path::HostStaged;

    int ca = 0, cb = 0;
    if (cudaDeviceCanAccessPeer(&ca, di.ordinal, dj.ordinal) != cudaSuccess) { ca = 0; (void) cudaGetLastError(); }
    if (cudaDeviceCanAccessPeer(&cb, dj.ordinal, di.ordinal) != cudaSuccess) { cb = 0; (void) cudaGetLastError(); }
    fij.can_access = ca != 0;
    fji.can_access = cb != 0;
    int at_ij = 0, at_ji = 0;
    if (cudaDeviceGetP2PAttribute(&at_ij, cudaDevP2PAttrNativeAtomicSupported, di.ordinal, dj.ordinal) != cudaSuccess) { at_ij = 0; (void) cudaGetLastError(); }
    if (cudaDeviceGetP2PAttribute(&at_ji, cudaDevP2PAttrNativeAtomicSupported, dj.ordinal, di.ordinal) != cudaSuccess) { at_ji = 0; (void) cudaGetLastError(); }
    fij.atomics = at_ij != 0;
    fji.atomics = at_ji != 0;

    // the topology rule of #2666 (CUDA; the engine's HIP build compiles it out and so does this): no shared PCIe bridge and no native atomics = unsafe
    bool safe = true;
#if !defined(MAYA_QWEN_USE_HIP)
    if (!(fij.atomics && fji.atomics)) {
        const int shared = common_bridges(di.pci_bdf, dj.pci_bdf);
        if (shared == 0) safe = false;
    }
#endif
    fij.topology_safe = fji.topology_safe = safe;

    std::string off;
    if (!o.allow_p2p || env_on("MAYA_PEER_NO_P2P")) off = "peer access disabled by the caller or MAYA_PEER_NO_P2P";
    else if (!(ca && cb)) off = "the runtime reports no peer access between these cards";
    else if (!safe && !o.force_p2p) off = "no shared PCIe bridge and no native P2P atomics (host-bridge board): peer access is not tried";
    else if (!o.measure) off = "not measured";
    fij.why = fji.why = off;

    if (!o.measure) return;

    fij.gbps_staged = staged_gbps(di.ordinal, dj.ordinal, o.bw_bytes, o.reps);
    fji.gbps_staged = staged_gbps(dj.ordinal, di.ordinal, o.bw_bytes, o.reps);
    fij.lat_staged_us = staged_latency_us(di.ordinal, dj.ordinal, o.lat_samples);
    fji.lat_staged_us = staged_latency_us(dj.ordinal, di.ordinal, o.lat_samples);

    if (o.doorbell && (o.force_doorbell || !(di.drives_display || dj.drives_display))) {
        std::string note;
        const double us = doorbell_latency_us(di.ordinal, dj.ordinal, note);
        fij.lat_doorbell_us = fji.lat_doorbell_us = us;
        if (!note.empty()) c.warn->push_back(tag + note);
    } else if (o.doorbell) {
        c.warn->push_back(tag + "doorbell round trip skipped: a card has a kernel watchdog (display); --force-doorbell measures it anyway");
    }

    if (!off.empty()) return;

    // enable peer access both ways, remembering what was already on
    bool was_on_ij = false, was_on_ji = false, on_ij = false, on_ji = false;
    {
        DeviceGuard g(di.ordinal);
        const cudaError_t e = cudaDeviceEnablePeerAccess(dj.ordinal, 0);
        was_on_ij = e == cudaErrorPeerAccessAlreadyEnabled;
        on_ij = e == cudaSuccess || was_on_ij;
        (void) cudaGetLastError();
    }
    {
        DeviceGuard g(dj.ordinal);
        const cudaError_t e = cudaDeviceEnablePeerAccess(di.ordinal, 0);
        was_on_ji = e == cudaErrorPeerAccessAlreadyEnabled;
        on_ji = e == cudaSuccess || was_on_ji;
        (void) cudaGetLastError();
    }
    if (on_ij && on_ji) {
        const DirectTest t1 = direct_data_test(di.ordinal, dj.ordinal);
        const DirectTest t2 = direct_data_test(dj.ordinal, di.ordinal);
        const bool exact = t1.ran && t2.ran && t1.exact && t2.exact;
        const double worst_ms = std::max(t1.copy_ms, t2.copy_ms);
        fij.data_ok = fji.data_ok = exact;
        if (!(t1.ran && t2.ran)) {
            fij.why = fji.why = "the direct-copy test could not run";
        } else if (!exact) {
            fij.why = fji.why = "a direct copy did not carry the data exactly (#2666 shape)";
        } else if (worst_ms > 2.0) {
            char b[96];
            std::snprintf(b, sizeof(b), "a 64 KiB direct copy took %.1f ms: P2P stalls on this board", worst_ms);
            fij.why = fji.why = b;
        } else {
            fij.gbps_p2p = p2p_gbps(di.ordinal, dj.ordinal, o.bw_bytes, o.reps);
            fji.gbps_p2p = p2p_gbps(dj.ordinal, di.ordinal, o.bw_bytes, o.reps);
            fij.lat_p2p_us = p2p_latency_us(di.ordinal, dj.ordinal, o.lat_samples);
            fji.lat_p2p_us = p2p_latency_us(dj.ordinal, di.ordinal, o.lat_samples);
            const Path p = (fij.atomics && fji.atomics) ? Path::P2PNvlink : Path::P2PDirect;
            fij.path = fji.path = p;
            fij.why = fji.why = safe ? std::string() : std::string("P2P proven by an exact copy although the board has no shared PCIe bridge (forced past the host-bridge rule)");
        }
    } else {
        fij.why = fji.why = "peer access could not be enabled";
    }
    if (!o.keep_peer_access || fij.path == Path::HostStaged) {
        if (on_ij && !was_on_ij) { DeviceGuard g(di.ordinal); (void) cudaDeviceDisablePeerAccess(dj.ordinal); (void) cudaGetLastError(); }
        if (on_ji && !was_on_ji) { DeviceGuard g(dj.ordinal); (void) cudaDeviceDisablePeerAccess(di.ordinal); (void) cudaGetLastError(); }
    }
}

}  // namespace

DeviceSet probe(const ProbeOptions& opt) {
    std::vector<std::string> warn;
    std::vector<DeviceInfo> devs;
    const int count = DeviceGuard::count();
    std::vector<int> ords = opt.devices;
    if (ords.empty()) for (int k = 0; k < count; ++k) ords.push_back(k);
    for (int ord : ords) {
        if (ord < 0 || ord >= count) { warn.push_back("device " + std::to_string(ord) + " is not visible to the runtime"); continue; }
        DeviceGuard g(ord);
        if (!g.ok()) { warn.push_back("device " + std::to_string(ord) + ": cannot select it: " + g.error()); continue; }
        DeviceInfo d;
        probe_static(ord, d, warn);
        if (opt.measure) probe_measure(d, opt, warn);
        devs.push_back(std::move(d));
    }
#if defined(MAYA_QWEN_USE_HIP)
    const Backend be = Backend::Hip;
#else
    const Backend be = Backend::Cuda;
#endif
    DeviceSet set(be, std::move(devs), {});
    int rv = 0, dv = 0;
    cudaRuntimeGetVersion(&rv);
    cudaDriverGetVersion(&dv);
    (void) cudaGetLastError();
#if defined(MAYA_QWEN_USE_HIP)
    set.driver = "HIP runtime " + std::to_string(rv) + ", driver " + std::to_string(dv);
#else
    set.driver = "CUDA runtime " + fmt_ver(rv) + ", driver " + fmt_ver(dv);
#endif
    PairCtx pc{&set, 0, 0, &opt, &warn};
    for (size_t i = 0; i < set.size(); ++i)
        for (size_t j = i + 1; j < set.size(); ++j) {
            pc.i = i;
            pc.j = j;
            probe_pair(pc);
        }
    if (count == 0) warn.push_back("the runtime enumerates no GPU");
    set.warnings = std::move(warn);
    return set;
}

}  // namespace strata::mgpu
