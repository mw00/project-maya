// src/mgpu/pcie_link.cpp - PCIe link state and bridge sharing from sysfs / NVML.  No GPU runtime header.
#include "maya/qwen/mgpu/pcie_link.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#if defined(__linux__)
#include <climits>
#include <unistd.h>
#endif
#endif

namespace maya::qwen::mgpu {

int pcie_gen_from_speed_text(const std::string& text) {
    char* end = nullptr;
    const double gts = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || gts <= 0.0) return 0;
    if (gts < 3.0) return 1;
    if (gts < 6.0) return 2;
    if (gts < 12.0) return 3;
    if (gts < 24.0) return 4;
    if (gts < 48.0) return 5;
    if (gts < 96.0) return 6;
    return 7;
}

namespace {

std::string lower(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

#if defined(__linux__)
bool read_text(const std::string& path, std::string& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::getline(f, out);
    return !out.empty();
}
#endif

// NVML, loaded at run time (the driver ships it; nothing links to it)
struct Nvml {
    void* lib = nullptr;
    int (*init)() = nullptr;
    int (*by_pci)(const char*, void**) = nullptr;
    int (*gen)(void*, unsigned*) = nullptr;
    int (*width)(void*, unsigned*) = nullptr;
    int (*gen_max)(void*, unsigned*) = nullptr;
    int (*width_max)(void*, unsigned*) = nullptr;
};

void* sym(void* lib, const char* name) {
#if defined(_WIN32)
    return (void*) GetProcAddress((HMODULE) lib, name);
#else
    return dlsym(lib, name);
#endif
}

const Nvml* nvml() {
    static Nvml n;
    static bool tried = false;
    if (tried) return n.lib != nullptr ? &n : nullptr;
    tried = true;
#if defined(_WIN32)
    n.lib = (void*) LoadLibraryA("nvml.dll");
#else
    n.lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
#endif
    if (n.lib == nullptr) return nullptr;
    n.init = (int (*)()) sym(n.lib, "nvmlInit_v2");
    n.by_pci = (int (*)(const char*, void**)) sym(n.lib, "nvmlDeviceGetHandleByPciBusId_v2");
    n.gen = (int (*)(void*, unsigned*)) sym(n.lib, "nvmlDeviceGetCurrPcieLinkGeneration");
    n.width = (int (*)(void*, unsigned*)) sym(n.lib, "nvmlDeviceGetCurrPcieLinkWidth");
    n.gen_max = (int (*)(void*, unsigned*)) sym(n.lib, "nvmlDeviceGetMaxPcieLinkGeneration");
    n.width_max = (int (*)(void*, unsigned*)) sym(n.lib, "nvmlDeviceGetMaxPcieLinkWidth");
    if (!n.init || !n.by_pci || !n.gen || !n.width || n.init() != 0) { n.lib = nullptr; return nullptr; }
    return &n;
}

}  // namespace

PcieLink read_pcie_link(const std::string& bdf_in) {
    PcieLink r;
    const std::string bdf = lower(bdf_in);
    if (bdf.empty()) return r;
#if defined(__linux__)
    {
        const std::string base = "/sys/bus/pci/devices/" + bdf + "/";
        std::string s;
        if (read_text(base + "current_link_speed", s)) r.gen = pcie_gen_from_speed_text(s);
        if (read_text(base + "current_link_width", s)) r.width = std::atoi(s.c_str());
        if (read_text(base + "max_link_speed", s)) r.gen_max = pcie_gen_from_speed_text(s);
        if (read_text(base + "max_link_width", s)) r.width_max = std::atoi(s.c_str());
        if (r.gen > 0 && r.width > 0) { r.ok = true; return r; }
    }
#endif
    if (const Nvml* n = nvml()) {
        void* h = nullptr;
        if (n->by_pci(bdf.c_str(), &h) == 0 && h != nullptr) {
            unsigned v = 0;
            if (n->gen(h, &v) == 0) r.gen = (int) v;
            if (n->width(h, &v) == 0) r.width = (int) v;
            if (n->gen_max && n->gen_max(h, &v) == 0) r.gen_max = (int) v;
            if (n->width_max && n->width_max(h, &v) == 0) r.width_max = (int) v;
            r.ok = r.gen > 0 && r.width > 0;
        }
    }
    return r;
}

namespace {
std::vector<std::string> split_path(const std::string& s) {
    std::vector<std::string> parts;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t nxt = s.find('/', pos);
        if (nxt == std::string::npos) nxt = s.size();
        if (nxt > pos) parts.push_back(s.substr(pos, nxt - pos));
        pos = nxt + 1;
    }
    if (!parts.empty()) parts.pop_back();   // the device's own address
    return parts;
}
}  // namespace

int common_bridges_of_paths(const std::string& path_a, const std::string& path_b) {
    const auto a = split_path(path_a), b = split_path(path_b);
    int common = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n && a[i] == b[i]; ++i)
        // a PCI bridge reads "0000:00:02.0" (colon and dot); the root complex reads "pci0000:00" (no dot)
        if (a[i].find(':') != std::string::npos && a[i].find('.') != std::string::npos) ++common;
    return common;
}

int common_bridges(const std::string& bdf_a, const std::string& bdf_b) {
#if defined(__linux__)
    auto resolve = [](const std::string& bdf, std::string& out) {
        char resolved[PATH_MAX] = {};
        const std::string sys = "/sys/bus/pci/devices/" + lower(bdf);
        if (bdf.empty() || !realpath(sys.c_str(), resolved)) return false;
        out = resolved;
        return true;
    };
    std::string pa, pb;
    if (!resolve(bdf_a, pa) || !resolve(bdf_b, pb)) return -1;
    return common_bridges_of_paths(pa, pb);
#else
    (void) bdf_a;
    (void) bdf_b;
    return -1;
#endif
}

}  // namespace strata::mgpu
