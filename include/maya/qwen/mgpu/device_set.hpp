// include/strata/mgpu/device_set.hpp - the shared multi-GPU layer, part (a): what the machine looks like.
//
// A DeviceSet is the answer of one topology probe: every GPU the runtime enumerates, its numbers (compute capability, SMs,
// clock, VRAM, PCIe link, measured copy and memory bandwidth) and, for every ordered pair, the path data takes between the two
// cards and how fast it MEASURED (not the nominal figure of the slot).  The planner (placement.hpp) and the transport choice
// (transport.hpp) read nothing else, so both are pure functions of this struct and run in unit tests on any CPU.
//
// This header and device_set.cpp contain no GPU header and no GPU call.  The probe that fills the struct from real devices
// is probe.hpp (strata_mgpu with a GPU backend); `strata-topo --json` prints `to_json()`.  PLAN-MULTIGPU.md section 3.2 (a).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace maya::qwen::mgpu {

enum class Backend { None, Cuda, Hip, Sycl, Metal };
const char* backend_name(Backend b);
Backend backend_from_name(const std::string& s);   // unknown -> None

struct DeviceInfo {
    int ordinal = -1;                    // the runtime's number for it (what cudaSetDevice takes)
    std::string name;
    std::string pci_bdf;                 // "0000:65:00.0" when the runtime says it ("" otherwise)
    std::string arch_name;               // "sm_86" (CUDA) or "gfx1201" (HIP)
    int cc_major = 0, cc_minor = 0;      // CUDA compute capability (0 on HIP)
    int arch = 0;                        // CUDA: major * 10 + minor; HIP: 0 (see arch_name)
    int sms = 0;                         // multiprocessors / compute units
    double clock_ghz = 0.0;              // core clock as the runtime reports it
    uint64_t vram_total = 0, vram_free = 0;
    double mem_bw_gbps = 0.0;            // MEASURED device-to-device copy: bytes moved (read + write) per second
    int pcie_gen = 0, pcie_width = 0;    // link state when probed (an idle card may sit below its maximum)
    int pcie_gen_max = 0, pcie_width_max = 0;
    bool uma = false;                    // integrated GPU sharing system memory
    bool drives_display = false;         // false when unknown
    // measured against pinned host memory (large copies, the best of a few repeats)
    double h2d_gbps = 0.0, d2h_gbps = 0.0;
    double h2d_us = 0.0, d2h_us = 0.0;   // a 64-byte copy plus the stream sync, median
    double mapped_read_gbps = 0.0;       // a kernel reading mapped (zero-copy) host memory
    double mapped_write_gbps = 0.0;      // a kernel writing mapped host memory (what a row scatter does)

    double speed() const { return (double) sms * clock_ghz; }   // the gpu_roles.py / layer-split ranking number
};

enum class Path { P2PNvlink, P2PDirect, HostStaged, None };
const char* path_name(Path p);
Path path_from_name(const std::string& s);

// One ordered pair (i -> j).  Only the measured fields drive decisions; the flags say why a path was or was not taken.
struct Link {
    Path path = Path::None;              // the path a transfer should take (P2P only when it is both allowed and proven)
    bool can_access = false;             // the runtime says peer access is possible
    bool topology_safe = true;           // the host-bridge rule of #2666 (no shared PCIe bridge and no atomics = unsafe)
    bool atomics = false;                // native P2P atomics (NVLink or a real P2P switch)
    bool data_ok = false;                // a direct copy carried the data exactly, both ways
    std::string why;                     // why the path is not P2P although can_access ("" when it is, or when nothing to say)
    double gbps_p2p = 0.0;               // peer copy i -> j (0 when not run)
    double gbps_staged = 0.0;            // D2H on i then H2D on j through pinned memory, pipelined
    double lat_p2p_us = 0.0;             // a 64-byte peer copy plus stream sync (0 when not run)
    double lat_staged_us = 0.0;          // a 64-byte D2H then H2D hop plus syncs
    double lat_doorbell_us = 0.0;        // a flag round trip through mapped host memory, half of it (0 when not run)

    // the numbers of the path a transfer takes
    double gbps() const;
    double latency_us() const;
};

class DeviceSet {
public:
    DeviceSet() = default;
    DeviceSet(Backend backend, std::vector<DeviceInfo> devices, std::vector<Link> links /* n*n, row i = from i */);

    Backend backend() const { return backend_; }
    size_t size() const { return devices_.size(); }
    const DeviceInfo& dev(size_t i) const { return devices_.at(i); }
    DeviceInfo& dev_mut(size_t i) { return devices_.at(i); }
    // the link i -> j (i != j); for i == j an empty Link (path None)
    const Link& link(size_t i, size_t j) const;
    Link& link_mut(size_t i, size_t j);

    // The fastest card by SMs x clock, the card with more memory on a tie (the rule gpu_roles.py and the layer split use).
    // -1 for an empty set.  Indices into the set, not runtime ordinals.
    int primary() const;

    std::string driver;                  // free text: "CUDA 12.6, driver 12.9" etc.
    std::string host;                    // hostname when known
    std::vector<std::string> warnings;   // probe problems that did not stop the probe

    // schema_version 1; stable key names, so Python and the setup read the same thing
    std::string to_json(bool pretty = true) const;
    static bool from_json(const std::string& text, DeviceSet& out, std::string& err);
    // a table for people: the devices and the pair matrix
    std::string to_text() const;

private:
    Backend backend_ = Backend::None;
    std::vector<DeviceInfo> devices_;
    std::vector<Link> links_;
};

// Builders for tests and for planning against a machine you do not have (a documented synthetic pair or quad).
struct SyntheticDevice {
    const char* name = "synthetic";
    int sms = 48;
    double clock_ghz = 1.8;
    uint64_t vram_total = 16ull << 30;
    double mem_bw_gbps = 400.0;          // measured copy figure (read + write)
    int pcie_gen = 4, pcie_width = 16;
    double h2d_gbps = 24.0, d2h_gbps = 24.0;
    double h2d_us = 12.0, d2h_us = 12.0;
    double mapped_read_gbps = 20.0, mapped_write_gbps = 20.0;
};
// A full mesh whose every pair is HostStaged with figures derived from each end's host link (staged = min(d2h(i), h2d(j)),
// latency = the two hops), then adjusted by the caller (set a pair to P2P, to a slow link, ...).
DeviceSet make_synthetic(Backend backend, const std::vector<SyntheticDevice>& devices);
// Turn the pair (i, j) into a P2P path both ways (`nvlink` marks atomics and the NVLink path).
void set_p2p(DeviceSet& s, size_t i, size_t j, double gbps, double lat_us, bool nvlink);
// Make card i's link to the host narrower (both directions of every pair through it follow).
void set_host_link(DeviceSet& s, size_t i, int gen, int width, double h2d_gbps, double d2h_gbps, double lat_us);

}  // namespace strata::mgpu
