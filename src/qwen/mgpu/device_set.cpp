// src/mgpu/device_set.cpp - the topology data model: lookups, the ranking rule, JSON in and out, the text table, synthetic builders.
// No GPU header here; see device_set.hpp.
#include "maya/qwen/mgpu/device_set.hpp"

#include "json_lite.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace maya::qwen::mgpu {

const char* backend_name(Backend b) {
    switch (b) {
        case Backend::Cuda: return "cuda";
        case Backend::Hip: return "hip";
        case Backend::Sycl: return "sycl";
        case Backend::Metal: return "metal";
        default: return "none";
    }
}

Backend backend_from_name(const std::string& s) {
    if (s == "cuda") return Backend::Cuda;
    if (s == "hip") return Backend::Hip;
    if (s == "sycl") return Backend::Sycl;
    if (s == "metal") return Backend::Metal;
    return Backend::None;
}

const char* path_name(Path p) {
    switch (p) {
        case Path::P2PNvlink: return "p2p_nvlink";
        case Path::P2PDirect: return "p2p_direct";
        case Path::HostStaged: return "host_staged";
        default: return "none";
    }
}

Path path_from_name(const std::string& s) {
    if (s == "p2p_nvlink") return Path::P2PNvlink;
    if (s == "p2p_direct") return Path::P2PDirect;
    if (s == "host_staged") return Path::HostStaged;
    return Path::None;
}

static bool is_p2p(Path p) { return p == Path::P2PNvlink || p == Path::P2PDirect; }

double Link::gbps() const {
    if (is_p2p(path) && gbps_p2p > 0.0) return gbps_p2p;
    return gbps_staged;
}

double Link::latency_us() const {
    if (is_p2p(path) && lat_p2p_us > 0.0) return lat_p2p_us;
    return lat_staged_us;
}

DeviceSet::DeviceSet(Backend backend, std::vector<DeviceInfo> devices, std::vector<Link> links)
    : backend_(backend), devices_(std::move(devices)), links_(std::move(links)) {
    links_.resize(devices_.size() * devices_.size());
}

const Link& DeviceSet::link(size_t i, size_t j) const {
    static const Link none;
    if (i >= devices_.size() || j >= devices_.size() || i == j) return none;
    return links_[i * devices_.size() + j];
}

Link& DeviceSet::link_mut(size_t i, size_t j) { return links_.at(i * devices_.size() + j); }

int DeviceSet::primary() const {
    int best = -1;
    for (size_t i = 0; i < devices_.size(); ++i) {
        if (best < 0) { best = (int) i; continue; }
        const DeviceInfo& a = devices_[i];
        const DeviceInfo& b = devices_[(size_t) best];
        // a clear speed lead wins; within 2 percent (two identical cards, clock jitter) clearly more memory (over 2 percent: two identical cards
        // report sizes a few MiB apart), then the lower index
        const double sa = a.speed(), sb = b.speed();
        const bool close = sb > 0.0 && std::abs(sa - sb) <= 0.02 * sb;
        if (!close ? sa > sb : ((double) a.vram_total > 1.02 * (double) b.vram_total)) best = (int) i;
    }
    return best;
}

std::string DeviceSet::to_json(bool pretty) const {
    const std::string nl = pretty ? "\n" : "";
    const std::string i1 = pretty ? "  " : "", i2 = pretty ? "    " : "";
    std::ostringstream o;
    o << "{" << nl;
    o << i1 << "\"schema_version\": 1," << nl;
    o << i1 << "\"backend\": " << json::quote(backend_name(backend_)) << "," << nl;
    o << i1 << "\"driver\": " << json::quote(driver) << "," << nl;
    o << i1 << "\"host\": " << json::quote(host) << "," << nl;
    o << i1 << "\"primary\": " << primary() << "," << nl;
    o << i1 << "\"warnings\": [";
    for (size_t k = 0; k < warnings.size(); ++k) o << (k ? ", " : "") << json::quote(warnings[k]);
    o << "]," << nl;
    o << i1 << "\"devices\": [" << nl;
    for (size_t k = 0; k < devices_.size(); ++k) {
        const DeviceInfo& d = devices_[k];
        o << i2 << "{\"index\": " << k << ", \"ordinal\": " << d.ordinal << ", \"name\": " << json::quote(d.name)
          << ", \"pci_bdf\": " << json::quote(d.pci_bdf) << ", \"arch_name\": " << json::quote(d.arch_name)
          << ", \"cc_major\": " << d.cc_major << ", \"cc_minor\": " << d.cc_minor << ", \"arch\": " << d.arch
          << ", \"sms\": " << d.sms << ", \"clock_ghz\": " << json::num(d.clock_ghz)
          << ", \"vram_total\": " << json::u64(d.vram_total) << ", \"vram_free\": " << json::u64(d.vram_free)
          << ", \"mem_bw_gbps\": " << json::num(d.mem_bw_gbps)
          << ", \"pcie_gen\": " << d.pcie_gen << ", \"pcie_width\": " << d.pcie_width
          << ", \"pcie_gen_max\": " << d.pcie_gen_max << ", \"pcie_width_max\": " << d.pcie_width_max
          << ", \"uma\": " << (d.uma ? "true" : "false") << ", \"drives_display\": " << (d.drives_display ? "true" : "false")
          << ", \"h2d_gbps\": " << json::num(d.h2d_gbps) << ", \"d2h_gbps\": " << json::num(d.d2h_gbps)
          << ", \"h2d_us\": " << json::num(d.h2d_us) << ", \"d2h_us\": " << json::num(d.d2h_us)
          << ", \"mapped_read_gbps\": " << json::num(d.mapped_read_gbps)
          << ", \"mapped_write_gbps\": " << json::num(d.mapped_write_gbps) << "}" << (k + 1 < devices_.size() ? "," : "") << nl;
    }
    o << i1 << "]," << nl;
    o << i1 << "\"links\": [" << nl;
    bool first = true;
    for (size_t i = 0; i < devices_.size(); ++i) {
        for (size_t j = 0; j < devices_.size(); ++j) {
            if (i == j) continue;
            const Link& l = link(i, j);
            if (!first) o << "," << nl;
            first = false;
            o << i2 << "{\"from\": " << i << ", \"to\": " << j << ", \"path\": " << json::quote(path_name(l.path))
              << ", \"can_access\": " << (l.can_access ? "true" : "false")
              << ", \"topology_safe\": " << (l.topology_safe ? "true" : "false")
              << ", \"atomics\": " << (l.atomics ? "true" : "false") << ", \"data_ok\": " << (l.data_ok ? "true" : "false")
              << ", \"why\": " << json::quote(l.why) << ", \"gbps_p2p\": " << json::num(l.gbps_p2p)
              << ", \"gbps_staged\": " << json::num(l.gbps_staged) << ", \"lat_p2p_us\": " << json::num(l.lat_p2p_us)
              << ", \"lat_staged_us\": " << json::num(l.lat_staged_us)
              << ", \"lat_doorbell_us\": " << json::num(l.lat_doorbell_us) << "}";
        }
    }
    o << nl << i1 << "]" << nl << "}" << nl;
    return o.str();
}

bool DeviceSet::from_json(const std::string& text, DeviceSet& out, std::string& err) {
    json::Value root;
    if (!json::Parser(text).parse(root, err)) return false;
    if (root.type != json::Value::Object) { err = "topology JSON is not an object"; return false; }
    const int ver = (int) root.num_or("schema_version", 0);
    if (ver != 1) { err = "topology JSON: unknown schema_version " + std::to_string(ver); return false; }
    const json::Value* devs = root.get("devices");
    if (devs == nullptr || devs->type != json::Value::Array) { err = "topology JSON: no devices array"; return false; }
    std::vector<DeviceInfo> d;
    for (const json::Value& v : devs->a) {
        DeviceInfo x;
        x.ordinal = (int) v.num_or("ordinal", -1);
        x.name = v.str_or("name", "");
        x.pci_bdf = v.str_or("pci_bdf", "");
        x.arch_name = v.str_or("arch_name", "");
        x.cc_major = (int) v.num_or("cc_major", 0);
        x.cc_minor = (int) v.num_or("cc_minor", 0);
        x.arch = (int) v.num_or("arch", 0);
        x.sms = (int) v.num_or("sms", 0);
        x.clock_ghz = v.num_or("clock_ghz", 0);
        x.vram_total = (uint64_t) v.num_or("vram_total", 0);
        x.vram_free = (uint64_t) v.num_or("vram_free", 0);
        x.mem_bw_gbps = v.num_or("mem_bw_gbps", 0);
        x.pcie_gen = (int) v.num_or("pcie_gen", 0);
        x.pcie_width = (int) v.num_or("pcie_width", 0);
        x.pcie_gen_max = (int) v.num_or("pcie_gen_max", 0);
        x.pcie_width_max = (int) v.num_or("pcie_width_max", 0);
        x.uma = v.bool_or("uma", false);
        x.drives_display = v.bool_or("drives_display", false);
        x.h2d_gbps = v.num_or("h2d_gbps", 0);
        x.d2h_gbps = v.num_or("d2h_gbps", 0);
        x.h2d_us = v.num_or("h2d_us", 0);
        x.d2h_us = v.num_or("d2h_us", 0);
        x.mapped_read_gbps = v.num_or("mapped_read_gbps", 0);
        x.mapped_write_gbps = v.num_or("mapped_write_gbps", 0);
        d.push_back(std::move(x));
    }
    std::vector<Link> links(d.size() * d.size());
    if (const json::Value* ls = root.get("links"); ls != nullptr && ls->type == json::Value::Array) {
        for (const json::Value& v : ls->a) {
            const long i = (long) v.num_or("from", -1), j = (long) v.num_or("to", -1);
            if (i < 0 || j < 0 || i >= (long) d.size() || j >= (long) d.size() || i == j) { err = "topology JSON: a link names a device that is not listed"; return false; }
            Link& l = links[(size_t) i * d.size() + (size_t) j];
            l.path = path_from_name(v.str_or("path", "none"));
            l.can_access = v.bool_or("can_access", false);
            l.topology_safe = v.bool_or("topology_safe", true);
            l.atomics = v.bool_or("atomics", false);
            l.data_ok = v.bool_or("data_ok", false);
            l.why = v.str_or("why", "");
            l.gbps_p2p = v.num_or("gbps_p2p", 0);
            l.gbps_staged = v.num_or("gbps_staged", 0);
            l.lat_p2p_us = v.num_or("lat_p2p_us", 0);
            l.lat_staged_us = v.num_or("lat_staged_us", 0);
            l.lat_doorbell_us = v.num_or("lat_doorbell_us", 0);
        }
    }
    DeviceSet s(backend_from_name(root.str_or("backend", "none")), std::move(d), std::move(links));
    s.driver = root.str_or("driver", "");
    s.host = root.str_or("host", "");
    if (const json::Value* w = root.get("warnings"); w != nullptr && w->type == json::Value::Array)
        for (const json::Value& x : w->a) if (x.type == json::Value::String) s.warnings.push_back(x.s);
    out = std::move(s);
    return true;
}

std::string DeviceSet::to_text() const {
    std::ostringstream o;
    char b[512];
    o << "backend " << backend_name(backend_) << ", " << devices_.size() << " device(s)" << (driver.empty() ? "" : ", " + driver) << "\n";
    for (size_t i = 0; i < devices_.size(); ++i) {
        const DeviceInfo& d = devices_[i];
        std::snprintf(b, sizeof(b),
                      "  [%zu] ordinal %d  %s  %s  %d SMs @ %.2f GHz  %.1f GiB (%.1f free)  mem %.0f GB/s  PCIe gen%d x%d (max gen%d x%d)  "
                      "H2D %.1f / D2H %.1f GB/s (%.0f / %.0f us)  mapped rd %.1f wr %.1f GB/s%s\n",
                      i, d.ordinal, d.name.c_str(), d.arch_name.c_str(), d.sms, d.clock_ghz, (double) d.vram_total / (1ull << 30),
                      (double) d.vram_free / (1ull << 30), d.mem_bw_gbps, d.pcie_gen, d.pcie_width, d.pcie_gen_max, d.pcie_width_max,
                      d.h2d_gbps, d.d2h_gbps, d.h2d_us, d.d2h_us, d.mapped_read_gbps, d.mapped_write_gbps,
                      (int) i == primary() ? "  <- primary" : "");
        o << b;
    }
    for (size_t i = 0; i < devices_.size(); ++i) {
        for (size_t j = 0; j < devices_.size(); ++j) {
            if (i == j) continue;
            const Link& l = link(i, j);
            std::snprintf(b, sizeof(b), "  %zu -> %zu  %-11s  p2p %.1f GB/s %.0f us | staged %.1f GB/s %.0f us | doorbell %.0f us  access=%d safe=%d atomics=%d data_ok=%d%s%s\n",
                          i, j, path_name(l.path), l.gbps_p2p, l.lat_p2p_us, l.gbps_staged, l.lat_staged_us, l.lat_doorbell_us,
                          (int) l.can_access, (int) l.topology_safe, (int) l.atomics, (int) l.data_ok, l.why.empty() ? "" : "  # ", l.why.c_str());
            o << b;
        }
    }
    for (const std::string& w : warnings) o << "  warning: " << w << "\n";
    return o.str();
}

// ---------------------------------------------------------------------------------------------------------------- builders

static void recompute_staged(DeviceSet& s, size_t i) {
    for (size_t j = 0; j < s.size(); ++j) {
        if (j == i) continue;
        for (auto pr : {std::make_pair(i, j), std::make_pair(j, i)}) {
            Link& l = s.link_mut(pr.first, pr.second);
            const DeviceInfo& from = s.dev(pr.first);
            const DeviceInfo& to = s.dev(pr.second);
            l.gbps_staged = std::min(from.d2h_gbps, to.h2d_gbps);
            l.lat_staged_us = from.d2h_us + to.h2d_us;
        }
    }
}

DeviceSet make_synthetic(Backend backend, const std::vector<SyntheticDevice>& devices) {
    std::vector<DeviceInfo> d;
    for (size_t i = 0; i < devices.size(); ++i) {
        const SyntheticDevice& s = devices[i];
        DeviceInfo x;
        x.ordinal = (int) i;
        x.name = s.name;
        x.arch_name = backend == Backend::Hip ? "gfx1201" : "sm_86";
        x.cc_major = backend == Backend::Hip ? 0 : 8;
        x.cc_minor = backend == Backend::Hip ? 0 : 6;
        x.arch = backend == Backend::Hip ? 0 : 86;
        x.sms = s.sms;
        x.clock_ghz = s.clock_ghz;
        x.vram_total = s.vram_total;
        x.vram_free = s.vram_total;
        x.mem_bw_gbps = s.mem_bw_gbps;
        x.pcie_gen = x.pcie_gen_max = s.pcie_gen;
        x.pcie_width = x.pcie_width_max = s.pcie_width;
        x.h2d_gbps = s.h2d_gbps;
        x.d2h_gbps = s.d2h_gbps;
        x.h2d_us = s.h2d_us;
        x.d2h_us = s.d2h_us;
        x.mapped_read_gbps = s.mapped_read_gbps;
        x.mapped_write_gbps = s.mapped_write_gbps;
        d.push_back(std::move(x));
    }
    DeviceSet set(backend, std::move(d), {});
    for (size_t i = 0; i < set.size(); ++i)
        for (size_t j = 0; j < set.size(); ++j) {
            if (i == j) continue;
            Link& l = set.link_mut(i, j);
            l.path = Path::HostStaged;
            l.can_access = false;
            l.topology_safe = false;
            l.why = "synthetic: no peer access";
            l.lat_doorbell_us = set.dev(i).d2h_us + set.dev(j).h2d_us;   // a stand-in, the same as the staged hop
        }
    for (size_t i = 0; i < set.size(); ++i) recompute_staged(set, i);
    return set;
}

void set_p2p(DeviceSet& s, size_t i, size_t j, double gbps, double lat_us, bool nvlink) {
    for (auto pr : {std::make_pair(i, j), std::make_pair(j, i)}) {
        Link& l = s.link_mut(pr.first, pr.second);
        l.path = nvlink ? Path::P2PNvlink : Path::P2PDirect;
        l.can_access = true;
        l.topology_safe = true;
        l.atomics = nvlink;
        l.data_ok = true;
        l.why.clear();
        l.gbps_p2p = gbps;
        l.lat_p2p_us = lat_us;
    }
}

void set_host_link(DeviceSet& s, size_t i, int gen, int width, double h2d_gbps, double d2h_gbps, double lat_us) {
    DeviceInfo& d = s.dev_mut(i);
    d.pcie_gen = gen;
    d.pcie_width = width;
    d.h2d_gbps = h2d_gbps;
    d.d2h_gbps = d2h_gbps;
    d.h2d_us = lat_us;
    d.d2h_us = lat_us;
    d.mapped_read_gbps = h2d_gbps * 0.85;
    d.mapped_write_gbps = d2h_gbps * 0.85;
    recompute_staged(s, i);
}

}  // namespace strata::mgpu
