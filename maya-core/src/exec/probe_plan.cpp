// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/contract-gates.md
// Project Maya - Maya-Core
//
// probe_plan.cpp - Native hardware prober (--probe) and unified 6-model VRAM/RAM
// fit planner (--plan).
#include "probe_plan.h"
#include "v1245_guards.h"

#include "cpu/q4_cpu.h"
#include "q4_os.h"
#include "q4_threads.h"
#include "src/exec/inspect.h"
#include "src/exec/multi_gpu_plan.h"
#include "src/exec/runtime_policy.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#if defined(__APPLE__)
#    include <mach/mach.h>
#    include <sys/sysctl.h>
#endif

namespace maya::exec {
namespace {

namespace fs = std::filesystem;

constexpr int64_t kMiB                 = int64_t(1) << 20;
constexpr int64_t kMaxProbeMiB         = std::numeric_limits<int64_t>::max() / kMiB;
// Align planner max context row bound with the 32-bit GpuStore power-of-two guard (<= 2^31, P1-5).
constexpr int64_t kMaxPlanContext      = int64_t(1) << 31;
constexpr int64_t kStreamingResTokens  = 4096;
constexpr int64_t kHostBaseOverheadMiB = 512;
constexpr int     kMaxParallel         = 8;

std::string to_lower_ascii(std::string s) {
    for (char &c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string trim_ascii(const std::string &s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

void json_escape(std::ostringstream &os, const std::string &s) {
    os << '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': os << "\\\""; break;
            case '\\': os << "\\\\"; break;
            case '\b': os << "\\b"; break;
            case '\f': os << "\\f"; break;
            case '\n': os << "\\n"; break;
            case '\r': os << "\\r"; break;
            case '\t': os << "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(c));
                    os << buf;
                } else {
                    os << static_cast<char>(c);
                }
                break;
        }
    }
    os << '"';
}

double sanitize_finite(double v) {
    return std::isfinite(v) ? v : 0.0;
}

uint64_t sat_add_u64(uint64_t a, uint64_t b) noexcept {
    return (b > UINT64_MAX - a) ? UINT64_MAX : (a + b);
}

uint64_t sat_mul_u64(uint64_t a, uint64_t b) noexcept {
    if (a == 0u || b == 0u) return 0u;
    return (a > UINT64_MAX / b) ? UINT64_MAX : (a * b);
}

int64_t sat_add_i64(int64_t a, int64_t b) noexcept {
    if (b > 0 && a > std::numeric_limits<int64_t>::max() - b) {
        return std::numeric_limits<int64_t>::max();
    }
    if (b < 0 && a < std::numeric_limits<int64_t>::min() - b) {
        return std::numeric_limits<int64_t>::min();
    }
    return a + b;
}

int64_t bytes_to_mib_ceil(uint64_t bytes) {
    if (bytes == 0u) return 0;
    const uint64_t q   = bytes / static_cast<uint64_t>(kMiB);
    const uint64_t rem = bytes % static_cast<uint64_t>(kMiB);
    const uint64_t mib = sat_add_u64(q, rem > 0u ? 1ull : 0ull);
    const uint64_t cap = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    return static_cast<int64_t>(std::min<uint64_t>(mib, cap));
}

int64_t bytes_to_mib_floor(uint64_t bytes) {
    const uint64_t q   = bytes / static_cast<uint64_t>(kMiB);
    const uint64_t cap = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    return static_cast<int64_t>(std::min<uint64_t>(q, cap));
}

std::string detect_host_os() {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__)
    return "macos";
#elif defined(__linux__)
    return "linux";
#else
    return "unknown";
#endif
}

std::string detect_cpu_arch() {
#if defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#elif defined(__i386__) || defined(_M_IX86)
    return "x86";
#else
    return "unknown";
#endif
}

CpuIsaFlags detect_cpu_isa() {
    CpuIsaFlags isa{};
    const q4::cpu::cpu_features &f = q4::cpu::features();
    isa.avx2     = f.avx2;
    isa.avx512   = f.avx512f && f.avx512bw && f.avx512vl && f.avx512dq;
    isa.avx_vnni = f.avxvnni || f.avx512vnni;
#if defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
    isa.neon = true;
#else
    isa.neon = false;
#endif
    return isa;
}

void detect_host_ram_mib(int64_t &total_mib, int64_t &avail_mib) {
    const q4::os::memory_info mi = q4::os::query_memory();
    total_mib = bytes_to_mib_floor(mi.ram_total);
    avail_mib = bytes_to_mib_floor(q4::os::usable_ram(mi));

#if defined(__APPLE__)
    if (total_mib == 0) {
        uint64_t memsize = 0;
        size_t   len     = sizeof(memsize);
        if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0 && memsize > 0) {
            total_mib = bytes_to_mib_floor(memsize);
        }
    }
    if (avail_mib == 0 && total_mib > 0) {
        mach_port_t            host = mach_host_self();
        vm_size_t              ps   = 0;
        vm_statistics64_data_t vm{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (host_page_size(host, &ps) == KERN_SUCCESS &&
            host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS) {
            const uint64_t free_bytes =
                (static_cast<uint64_t>(vm.free_count) + static_cast<uint64_t>(vm.inactive_count)) *
                static_cast<uint64_t>(ps);
            avail_mib = bytes_to_mib_floor(free_bytes);
        } else {
            avail_mib = total_mib;
        }
    }
#endif
}

int detect_wsl_version() {
    int v = q4::os::wsl_version();
#if defined(__linux__)
    if (v == 0) {
        std::ifstream f("/proc/version");
        std::string   line;
        if (f && std::getline(f, line)) {
            v = q4::os::wsl_version_from("", line);
        }
    }
#endif
    return v;
}

std::string vendor_from_backend_or_name(const std::string &backend, const std::string &name) {
    const std::string b = to_lower_ascii(backend);
    if (b == "cuda") return "nvidia";
    if (b == "hip") return "amd";
    if (b == "sycl") return "intel";
    if (b == "metal") return "apple";
    const std::string n = to_lower_ascii(name);
    if (n.find("nvidia") != std::string::npos || n.find("geforce") != std::string::npos ||
        n.find("rtx") != std::string::npos || n.find("tesla") != std::string::npos ||
        n.find("quadro") != std::string::npos) {
        return "nvidia";
    }
    if (n.find("amd") != std::string::npos || n.find("radeon") != std::string::npos ||
        n.find("instinct") != std::string::npos) {
        return "amd";
    }
    if (n.find("intel") != std::string::npos || n.find("arc") != std::string::npos) {
        return "intel";
    }
    if (n.find("apple") != std::string::npos) {
        return "apple";
    }
    return "unknown";
}

std::string backend_from_vendor(const std::string &vendor) {
    const std::string v = to_lower_ascii(vendor);
    if (v == "nvidia") return "cuda";
    if (v == "amd") return "hip";
    if (v == "intel") return "sycl";
    if (v == "apple") return "metal";
    return "";
}

uint64_t sat_add_u64_checked(uint64_t a, uint64_t b, bool &overflowed) noexcept {
    if (b > UINT64_MAX - a) {
        overflowed = true;
        return UINT64_MAX;
    }
    return a + b;
}

int64_t next_pow2_ctx_i64(int64_t need_rows, int64_t min_cap = 256) noexcept {
    if (need_rows <= 0) return 0;
    int64_t cap = std::max<int64_t>(16, min_cap);
    while (cap < need_rows) {
        if (cap > (std::numeric_limits<int64_t>::max() / 2)) {
            return need_rows;
        }
        cap *= 2;
    }
    return cap;
}

int64_t compute_usable_vram_mib(const std::string &host_os,
                                int64_t total_mib,
                                int64_t free_mib,
                                bool integrated,
                                int64_t host_ram_total_mib,
                                int64_t host_ram_avail_mib,
                                int64_t explicit_reserve_mib,
                                bool free_known = false) {
    if (total_mib < 0 || free_mib < 0) return -1;
    // Preserve explicit zero-free VRAM without substituting total memory (P1-1).
    if (free_known && free_mib == 0) return 0;
    int64_t base = (total_mib > 0) ? total_mib : free_mib;
    if (free_known && free_mib > 0 && (base <= 0 || free_mib < base)) {
        base = free_mib;
    }
    if (base <= 0) return 0;

    int64_t reserve = explicit_reserve_mib;
    if (reserve <= 0) {
        if (integrated) {
            reserve = 1024;
        } else if (host_os == "windows") {
            // Match WDDM headroom policy from tools/check_windows_portability.py.
            const int64_t base_res = (total_mib <= 12288) ? 1536 : 2048;
            const int64_t pct_res  = total_mib / 10;
            reserve                = std::min<int64_t>(3584, std::max(base_res, pct_res));
        } else {
            // Align discrete reserve margin with runtime compute_vram_budget 1 GiB driver margin (P1-1).
            reserve = 1024;
        }
    }

    int64_t usable = (base > reserve) ? (base - reserve) : 0;
    if (integrated && host_ram_avail_mib > 0) {
        const int64_t host_headroom = std::max<int64_t>(4096, host_ram_total_mib / 8);
        const int64_t host_cap      = (host_ram_avail_mib > host_headroom) ? (host_ram_avail_mib - host_headroom) : 0;
        usable                      = std::min(usable, host_cap);
    }
    return usable;
}

double estimate_bw_gbps(const std::string &vendor, const std::string &name, const std::string &arch,
                        int64_t vram_total_mib, bool integrated) {
    if (integrated) {
        return (vendor == "apple") ? 400.0 : 220.0;
    }
    const std::string n = to_lower_ascii(name);
    if (n.find("5090") != std::string::npos) return 1792.0;
    if (n.find("4090") != std::string::npos) return 1008.0;
    if (n.find("3090") != std::string::npos) return 936.0;
    if (n.find("7900 xtx") != std::string::npos) return 960.0;
    if (n.find("v100") != std::string::npos) return 900.0;
    if (n.find("a100") != std::string::npos) return 1555.0;
    if (n.find("h100") != std::string::npos) return 3350.0;
    if (n.find("5060 ti") != std::string::npos) return 448.0;
    if (n.find("b580") != std::string::npos || arch == "bmg_g21") return 456.0;
    if (vram_total_mib >= 24576) return 900.0;
    if (vram_total_mib >= 16384) return 450.0;
    if (vram_total_mib >= 12288) return 360.0;
    return 250.0;
}

bool parse_i64_strict(const std::string &s, int64_t &out) {
    const std::string t = trim_ascii(s);
    if (t.empty()) return false;
    char *end = nullptr;
    const long long v = std::strtoll(t.c_str(), &end, 10);
    if (end != t.c_str() + t.size()) return false;
    out = static_cast<int64_t>(v);
    return true;
}

bool parse_double_strict(const std::string &s, double &out) {
    const std::string t = trim_ascii(s);
    if (t.empty()) return false;
    char *end = nullptr;
    const double v = std::strtod(t.c_str(), &end);
    if (end != t.c_str() + t.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

std::vector<std::string> split_char(const std::string &s, char delim) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t next = s.find(delim, pos);
        if (next == std::string::npos) {
            out.push_back(s.substr(pos));
            break;
        }
        out.push_back(s.substr(pos, next - pos));
        pos = next + 1;
    }
    return out;
}

// Parses MAYA_PROBE_GPUS="vendor:name:arch:vram_mib[:bw_gbps[:integrated[:vram_free_mib]]];..."
bool parse_env_gpus(const std::string &spec,
                    const std::string &host_os,
                    int64_t host_ram_total_mib,
                    int64_t host_ram_avail_mib,
                    int64_t reserve_mib,
                    std::vector<GpuProbeEntry> &out) {
    const std::string t = trim_ascii(spec);
    if (t.empty()) return false;
    if (to_lower_ascii(t) == "none") {
        out.clear();
        return true;
    }
    const auto entries = split_char(t, ';');
    int idx = 0;
    for (const auto &raw_entry : entries) {
        const std::string entry = trim_ascii(raw_entry);
        if (entry.empty()) continue;
        const auto fields = split_char(entry, ':');
        if (fields.size() < 4) continue;
        GpuProbeEntry g{};
        g.index      = idx++;
        g.vendor     = to_lower_ascii(trim_ascii(fields[0]));
        g.backend    = backend_from_vendor(g.vendor);
        g.name       = trim_ascii(fields[1]);
        g.arch       = trim_ascii(fields[2]);
        int64_t vram = 0;
        if (!parse_i64_strict(fields[3], vram)) continue;
        g.vram_total_mib = vram;
        g.vram_free_mib  = vram;
        if (fields.size() >= 5 && !trim_ascii(fields[4]).empty()) {
            double bw = 0.0;
            if (parse_double_strict(fields[4], bw)) g.bw_gbps = bw;
        }
        if (fields.size() >= 6 && !trim_ascii(fields[5]).empty()) {
            const std::string iv = to_lower_ascii(trim_ascii(fields[5]));
            g.integrated = (iv == "1" || iv == "true" || iv == "apu" || iv == "igpu");
        }
        if (fields.size() >= 7 && !trim_ascii(fields[6]).empty()) {
            int64_t vf = 0;
            if (parse_i64_strict(fields[6], vf)) {
                g.vram_free_mib   = vf;
                g.vram_free_known = true;
            }
        }
        if (g.bw_gbps == 0.0) {
            g.bw_gbps = estimate_bw_gbps(g.vendor, g.name, g.arch, g.vram_total_mib, g.integrated);
        }
        g.vram_usable_mib = compute_usable_vram_mib(host_os, g.vram_total_mib, g.vram_free_mib, g.integrated,
                                                    host_ram_total_mib, host_ram_avail_mib, reserve_mib,
                                                    g.vram_free_known);
        g.vram_usable_known = true;
        out.push_back(std::move(g));
    }
    return true;
}

bool file_exists_quiet(const char *p) {
    std::error_code ec;
    return fs::exists(fs::path(p), ec) && !ec;
}

bool dir_exists_quiet(const char *p) {
    std::error_code ec;
    return fs::is_directory(fs::path(p), ec) && !ec;
}

void probe_nvidia_smi_fallback(const std::string &host_os,
                               int64_t host_ram_total_mib,
                               int64_t host_ram_avail_mib,
                               int64_t reserve_mib,
                               std::vector<GpuProbeEntry> &out) {
#if defined(__linux__) || defined(_WIN32)
    bool maybe_nvidia = false;
#    if defined(__linux__)
    maybe_nvidia = file_exists_quiet("/dev/nvidiactl") || file_exists_quiet("/usr/bin/nvidia-smi");
#    elif defined(_WIN32)
    std::string cuda_env;
    maybe_nvidia = file_exists_quiet("C:\\Windows\\System32\\nvcuda.dll") || q4::os::env_get("CUDA_PATH", cuda_env);
#    endif
    if (!maybe_nvidia) return;

#    if defined(_WIN32)
    const char *cmd =
        "nvidia-smi --query-gpu=index,name,memory.total,memory.free,compute_cap --format=csv,noheader,nounits 2>NUL";
    std::FILE *fp = _popen(cmd, "r");
#    else
    const char *cmd =
        "nvidia-smi --query-gpu=index,name,memory.total,memory.free,compute_cap --format=csv,noheader,nounits 2>/dev/null";
    std::FILE *fp = popen(cmd, "r");
#    endif
    if (!fp) return;

    char line[512];
    while (std::fgets(line, sizeof line, fp) != nullptr) {
        const std::string row = trim_ascii(line);
        if (row.empty()) continue;
        const auto cols = split_char(row, ',');
        if (cols.size() < 4) continue;
        int64_t idx = 0, total_mib = 0, free_mib = 0;
        if (!parse_i64_strict(cols[0], idx)) continue;
        if (!parse_i64_strict(cols[2], total_mib)) continue;
        const bool free_ok = parse_i64_strict(cols[3], free_mib);
        if (!free_ok) free_mib = total_mib;

        GpuProbeEntry g{};
        g.index          = static_cast<int>(idx);
        g.vendor         = "nvidia";
        g.backend        = "cuda";
        g.name           = trim_ascii(cols[1]);
        g.vram_total_mib = total_mib;
        g.vram_free_mib  = free_mib;
        g.vram_free_known = free_ok;
        if (cols.size() >= 5) {
            const std::string cc = trim_ascii(cols[4]);
            const size_t      dot = cc.find('.');
            if (dot != std::string::npos) {
                g.arch = "sm_" + cc.substr(0, dot) + cc.substr(dot + 1);
            }
        }
        g.bw_gbps = estimate_bw_gbps(g.vendor, g.name, g.arch, g.vram_total_mib, false);
        g.vram_usable_mib = compute_usable_vram_mib(host_os, g.vram_total_mib, g.vram_free_mib, false,
                                                    host_ram_total_mib, host_ram_avail_mib, reserve_mib,
                                                    g.vram_free_known);
        g.vram_usable_known = true;
        out.push_back(std::move(g));
    }

#    if defined(_WIN32)
    _pclose(fp);
#    else
    pclose(fp);
#    endif
#else
    (void) host_os;
    (void) host_ram_total_mib;
    (void) host_ram_avail_mib;
    (void) reserve_mib;
    (void) out;
#endif
}

void probe_linux_drm_sysfs_fallback(const std::string &host_os,
                                    int64_t host_ram_total_mib,
                                    int64_t host_ram_avail_mib,
                                    int64_t reserve_mib,
                                    std::vector<GpuProbeEntry> &out) {
#if defined(__linux__)
    const fs::path drm_dir("/sys/class/drm");
    std::error_code ec;
    if (!fs::is_directory(drm_dir, ec) || ec) return;

    bool have_nvidia = false;
    for (const auto &g : out) {
        if (g.vendor == "nvidia") have_nvidia = true;
    }

    std::vector<fs::path> cards;
    for (const auto &entry : fs::directory_iterator(drm_dir, ec)) {
        if (ec) break;
        const std::string fn = entry.path().filename().string();
        if (fn.rfind("card", 0) != 0 || fn.find('-') != std::string::npos) continue;
        bool digits = fn.size() > 4;
        for (size_t i = 4; i < fn.size(); ++i) {
            if (!std::isdigit(static_cast<unsigned char>(fn[i]))) digits = false;
        }
        if (digits) cards.push_back(entry.path());
    }
    std::sort(cards.begin(), cards.end());

    for (const auto &card : cards) {
        const fs::path dev = card / "device";
        std::ifstream  vf(dev / "vendor");
        std::string    vhex;
        if (!vf || !(vf >> vhex)) continue;
        vhex = to_lower_ascii(trim_ascii(vhex));

        std::string vendor;
        if (vhex == "0x1002") {
            vendor = "amd";
        } else if (vhex == "0x8086") {
            vendor = "intel";
        } else if (vhex == "0x10de") {
            if (have_nvidia) continue;
            vendor = "nvidia";
        } else {
            continue;
        }

        uint64_t total_bytes = 0;
        uint64_t used_bytes  = 0;
        {
            std::ifstream tf(dev / "mem_info_vram_total");
            if (tf) tf >> total_bytes;
        }
        {
            std::ifstream uf(dev / "mem_info_vram_used");
            if (uf) uf >> used_bytes;
        }
        if (total_bytes == 0) continue;  // skip pure display adapters with no VRAM sysfs

        std::string prod_name;
        {
            std::ifstream pf(dev / "product_name");
            if (pf) std::getline(pf, prod_name);
            prod_name = trim_ascii(prod_name);
        }
        if (prod_name.empty()) {
            prod_name = vendor + " GPU (" + card.filename().string() + ")";
        }

        int next_idx = 0;
        for (const auto &existing : out) {
            if (existing.index >= next_idx) next_idx = existing.index + 1;
        }
        GpuProbeEntry g{};
        g.index          = next_idx;
        g.vendor         = vendor;
        g.backend        = backend_from_vendor(vendor);
        g.name           = prod_name;
        g.vram_total_mib = bytes_to_mib_floor(total_bytes);
        const uint64_t free_bytes = (total_bytes > used_bytes) ? (total_bytes - used_bytes) : 0ull;
        g.vram_free_mib  = bytes_to_mib_floor(free_bytes);
        g.vram_free_known = true;
        g.bw_gbps        = estimate_bw_gbps(g.vendor, g.name, g.arch, g.vram_total_mib, g.integrated);
        g.vram_usable_mib = compute_usable_vram_mib(host_os, g.vram_total_mib, g.vram_free_mib, g.integrated,
                                                    host_ram_total_mib, host_ram_avail_mib, reserve_mib, true);
        g.vram_usable_known = true;
        out.push_back(std::move(g));
    }
#else
    (void) host_os;
    (void) host_ram_total_mib;
    (void) host_ram_avail_mib;
    (void) reserve_mib;
    (void) out;
#endif
}

RuntimePresence detect_runtimes(const HardwareProbe &p) {
    RuntimePresence rt{};
    for (const auto &b : p.available_backends) {
        if (b == "cuda") rt.cuda = true;
        if (b == "hip") rt.rocm = true;
        if (b == "sycl") rt.oneapi = true;
        if (b == "metal") rt.metal = true;
    }
    for (const auto &g : p.gpus) {
        if (g.backend == "cuda" || g.vendor == "nvidia") rt.cuda = true;
        if (g.backend == "hip" || g.vendor == "amd") rt.rocm = true;
        if (g.backend == "sycl" || g.vendor == "intel") rt.oneapi = true;
        if (g.backend == "metal" || g.vendor == "apple") rt.metal = true;
    }

    std::string env;
    if (q4::os::env_get("CUDA_PATH", env) && !env.empty()) rt.cuda = true;
    if ((q4::os::env_get("ROCM_PATH", env) && !env.empty()) ||
        (q4::os::env_get("HIP_PATH", env) && !env.empty())) {
        rt.rocm = true;
    }
    if ((q4::os::env_get("ONEAPI_ROOT", env) && !env.empty()) ||
        (q4::os::env_get("CMPLR_ROOT", env) && !env.empty())) {
        rt.oneapi = true;
    }

#if defined(__linux__)
    if (file_exists_quiet("/dev/nvidiactl") ||
        file_exists_quiet("/usr/lib/x86_64-linux-gnu/libcuda.so.1") ||
        file_exists_quiet("/usr/lib64/libcuda.so.1") ||
        dir_exists_quiet("/usr/local/cuda")) {
        rt.cuda = true;
    }
    if (file_exists_quiet("/dev/kfd") || dir_exists_quiet("/opt/rocm")) {
        rt.rocm = true;
    }
    if (dir_exists_quiet("/opt/intel/oneapi") ||
        file_exists_quiet("/usr/lib/x86_64-linux-gnu/libze_loader.so.1")) {
        rt.oneapi = true;
    }
#elif defined(_WIN32)
    if (file_exists_quiet("C:\\Windows\\System32\\nvcuda.dll")) rt.cuda = true;
    if (file_exists_quiet("C:\\Windows\\System32\\amdhip64.dll")) rt.rocm = true;
    if (file_exists_quiet("C:\\Windows\\System32\\ze_loader.dll")) rt.oneapi = true;
#elif defined(__APPLE__)
    rt.metal = true;
#endif
    return rt;
}

// ---- 6 in-scope model architectural profiles ---------------------------------

struct ModelFitProfile {
    const char *id;
    const char *display_name;
    uint32_t    n_layer;
    uint32_t    n_attn_layer;        // full / MLA / DSA context-growing KV layers
    uint32_t    n_swa_layer;         // bounded sliding-window attention layers
    uint32_t    swa_window;
    uint32_t    n_head;
    uint32_t    n_kv_head;
    uint32_t    n_expert;
    uint32_t    n_expert_used;
    uint32_t    n_ff;                // MoE expert intermediate width (e.g. 1536 for glm53 Flash)
    uint32_t    n_vocab;             // vocabulary size (for homogeneous head_tp policy eligibility)
    uint32_t    kv_elems_per_tok;    // per full/MLA layer per token (e.g. 2*n_kv_head*head_dim or MLA latent)
    uint32_t    swa_elems_per_tok;   // per SWA layer per token
    int64_t     default_context;
    int64_t     max_context;
    const char *default_kv_format;
    int64_t     default_model_mib;   // representative Q4 quant footprint when --model-bytes is omitted
    double      dense_fraction;      // fraction of weights that are dense / non-routed (embed + attn + shared + head)
    int64_t     state_per_seq_mib;   // recurrent / conv / SWA state per sequence
};

const ModelFitProfile *find_in_scope_profile(const std::string &id) {
    static const std::array<ModelFitProfile, 6> kProfiles = {{
        // 1. Qwen4 MoE (Qwen4-35B-A3B Q4_K_M representative: 40L, 10 attn + 30 GDN, 256E top-8; native 1M GGUF ctx)
        {"qwen4moe", "Qwen4 MoE", 40, 10, 0, 0, 16, 2, 256, 8, 1024, 151936, 1024, 0, 32768, 1048576, "q8", 21504, 0.14, 60},
        // 2. Inkling 2 Mini (26B: 24L, 6 global/MLA + 18 SWA w=1024, 128E top-8; V1 default fp8 KV; native 1M GGUF ctx)
        {"ik2", "Inkling 2 Mini", 24, 6, 18, 1024, 24, 8, 128, 8, 1024, 131072, 2048, 2048, 32768, 1048576, "fp8", 15360, 0.16, 24},
        // 3. NemoChonk / Mistral 5 Nano (95B-A7B: 72L, 8 DSA sparse trunk layers + 1 optional MTP sparse layer,
        //    512E top-10; per active sparse layer per row = 256 K + 256 V + 128 index = 640 elems -> 1,280 B F16 / 680 B Q8 at >=512K)
        {"nemochonk", "NemoChonk (Mistral 5 Nano)", 72, 8, 0, 0, 16, 1, 512, 10, 2048, 131072, 640, 0, 32768, 1048576, "f16", 53248,
         0.12, 96},
        // 4. GLM-5.3-Flash (45L, 12 MLA/DSA + 33 KDA, 288E top-8, routed n_ff=1536; V1 default 32K ctx, q8 upgraded to f16 until kernel ready)
        {"glm53", "GLM-5.3-Flash", 45, 12, 0, 0, 32, 1, 288, 8, 1536, 151552, 576, 0, 32768, 1048576, "q8", 24576, 0.15, 64},
        // 5. DeepSeek-V4.1-Flash (40L, 4 KV-source MLA + indexer -> 8 equiv MLA layers, 384E top-6; V1 default 64K ctx, fp4 KV)
        {"ds4", "DeepSeek-V4.1-Flash", 40, 8, 0, 0, 64, 1, 384, 6, 2048, 129280, 576, 0, 65536, 1048576, "fp4", 32768, 0.14, 32},
        // 6. Hy4-Flash (48L, 12 MLA/global + 36 SWA w=1024, 128E top-8; V1 default 64K ctx, auto f16<128K / q8>=128K)
        {"hy4", "Hy4-Flash", 48, 12, 36, 1024, 32, 4, 128, 8, 2048, 131072, 1024, 1024, 65536, 1048576, "q8", 18432, 0.18, 48},
    }};
    for (const auto &p : kProfiles) {
        if (id == p.id) return &p;
    }
    return nullptr;
}

bool parse_kv_format_bytes(const std::string &raw,
                           const std::string &model_id,
                           const std::string &model_default,
                           std::string &canonical,
                           double &bytes_per_elem,
                           bool *upgraded_q8_to_f16 = nullptr) {
    if (upgraded_q8_to_f16) *upgraded_q8_to_f16 = false;
    std::string fmt = to_lower_ascii(trim_ascii(raw));
    if (fmt.empty() || fmt == "auto") {
        fmt = model_default;
    }
    if (fmt == "f32" || fmt == "fp32") {
        canonical      = "f32";
        bytes_per_elem = 4.0;
        return true;
    }
    if (fmt == "f16" || fmt == "fp16") {
        canonical      = "f16";
        bytes_per_elem = 2.0;
        return true;
    }
    if (fmt == "fp8" || fmt == "mla_fp8") {
        // Canonical 8-bit FP8 label round-trips cleanly without collapsing into upgraded q8 (P1-3).
        canonical      = "fp8";
        bytes_per_elem = 1.0;
        return true;
    }
    if (fmt == "q8" || fmt == "int8") {
        // Align with runtime gpu_model.cpp: ik2 and glm53 upgrade MAYA_KV_Q8 -> F16 (P1-3).
        const bool upgrades_q8 =
            (model_id == "ik2" || model_id == "glm53");
        if (upgrades_q8) {
            canonical      = "f16";
            bytes_per_elem = 2.0;
            if (upgraded_q8_to_f16) *upgraded_q8_to_f16 = true;
            return true;
        }
        canonical      = "q8";
        bytes_per_elem = 34.0 / 32.0;  // 1 byte + FP16 scale per 32 elems
        return true;
    }
    if (fmt == "fp4" || fmt == "q4" || fmt == "q4_0" || fmt == "mla_fp4") {
        canonical      = "fp4";
        bytes_per_elem = 18.0 / 32.0;  // 4-bit payload + FP16 scale per 32 elems
        return true;
    }
    if (fmt == "seal4") {
        canonical      = "seal4";
        bytes_per_elem = 18.0 / 32.0;  // 4-bit sealed/Hadamard KV + block scales
        return true;
    }
    if (fmt == "k8v4") {
        canonical      = "k8v4";
        bytes_per_elem = 26.0 / 32.0;
        return true;
    }
    if (fmt.size() == 6 && fmt.compare(0, 5, "kvarn") == 0 && fmt[5] >= '2' && fmt[5] <= '8') {
        const int bits = fmt[5] - '0';
        canonical      = fmt;
        bytes_per_elem = static_cast<double>(bits) / 8.0 + 0.0625;
        return true;
    }
    return false;
}

int64_t compute_kv_mib(const ModelFitProfile &prof, int64_t context, int parallel, double kv_bpe,
                       uint32_t extra_draft_layers = 0, int64_t *draft_kv_mib_out = nullptr) {
    const double full_bytes_per_seq =
        static_cast<double>(prof.n_attn_layer) * static_cast<double>(prof.kv_elems_per_tok) *
        static_cast<double>(context) * kv_bpe;
    const double draft_bytes_per_seq =
        static_cast<double>(extra_draft_layers) * static_cast<double>(prof.kv_elems_per_tok) *
        static_cast<double>(context) * kv_bpe;
    const int64_t swa_toks = (prof.n_swa_layer > 0 && prof.swa_window > 0)
                                 ? std::min<int64_t>(context, static_cast<int64_t>(prof.swa_window))
                                 : 0;
    const double swa_bytes_per_seq =
        static_cast<double>(prof.n_swa_layer) * static_cast<double>(prof.swa_elems_per_tok) *
        static_cast<double>(swa_toks) * kv_bpe;
    const double draft_total_bytes = static_cast<double>(parallel) * draft_bytes_per_seq;
    if (draft_kv_mib_out != nullptr) {
        *draft_kv_mib_out = (draft_total_bytes > 0.0)
                                ? static_cast<int64_t>(std::ceil(draft_total_bytes / static_cast<double>(kMiB)))
                                : 0;
    }
    const double total_bytes = static_cast<double>(parallel) * (full_bytes_per_seq + draft_bytes_per_seq + swa_bytes_per_seq);
    if (total_bytes <= 0.0) return 0;
    return static_cast<int64_t>(std::ceil(total_bytes / static_cast<double>(kMiB)));
}

struct PlacementEval {
    bool        fits                 = false;
    std::string topology             = "cpu";
    std::string topology_summary;
    int64_t     vram_need_mib        = 0;
    int64_t     vram_usable_mib      = 0;
    int64_t     ram_need_mib         = 0;
    bool                                 kv_streaming         = false;
    int64_t                              kv_streaming_ram_mib = 0;
    int64_t                              kv_mib               = 0;
    int64_t                              draft_kv_mib         = 0;
    int64_t                              overflow_experts_mib = 0;
    std::vector<DeviceMemoryLedgerEntry> device_ledger;
    std::string                          note;
};

DeviceMemoryLedgerEntry make_ledger_entry_mib(int device_index, const std::string &role, int64_t usable_mib,
                                              int64_t weights_mib, int64_t kv_mib, int64_t state_mib,
                                              int64_t scratch_mib, int64_t vision_mib = 0) {
    DeviceMemoryLedgerEntry e{};
    e.device_index          = device_index;
    e.role                  = role;
    e.usable_mib            = std::max<int64_t>(0, usable_mib);
    e.planned_weights_mib   = std::max<int64_t>(0, weights_mib);
    e.planned_kv_mib        = std::max<int64_t>(0, kv_mib);
    e.planned_state_mib     = std::max<int64_t>(0, state_mib);
    e.planned_scratch_mib   = std::max<int64_t>(0, scratch_mib);
    e.planned_vision_mib    = std::max<int64_t>(0, vision_mib);
    e.planned_total_mib     = sat_add_i64(
        sat_add_i64(sat_add_i64(e.planned_weights_mib, e.planned_kv_mib),
                    sat_add_i64(e.planned_state_mib, e.planned_scratch_mib)),
        e.planned_vision_mib);
    e.usable_bytes          = sat_mul_u64(static_cast<uint64_t>(e.usable_mib), static_cast<uint64_t>(kMiB));
    e.planned_weights_bytes = sat_mul_u64(static_cast<uint64_t>(e.planned_weights_mib), static_cast<uint64_t>(kMiB));
    e.planned_kv_bytes      = sat_mul_u64(static_cast<uint64_t>(e.planned_kv_mib), static_cast<uint64_t>(kMiB));
    e.planned_state_bytes   = sat_mul_u64(static_cast<uint64_t>(e.planned_state_mib), static_cast<uint64_t>(kMiB));
    e.planned_scratch_bytes = sat_mul_u64(static_cast<uint64_t>(e.planned_scratch_mib), static_cast<uint64_t>(kMiB));
    e.planned_vision_bytes  = sat_mul_u64(static_cast<uint64_t>(e.planned_vision_mib), static_cast<uint64_t>(kMiB));
    e.planned_total_bytes   = sat_mul_u64(static_cast<uint64_t>(e.planned_total_mib), static_cast<uint64_t>(kMiB));
    e.budget_known          = true;
    e.oversubscribed        = (e.planned_total_mib > e.usable_mib);
    return e;
}

bool any_ledger_oversubscribed(const std::vector<DeviceMemoryLedgerEntry> &entries) {
    for (const auto &e : entries) {
        if (e.oversubscribed) return true;
    }
    return false;
}

PlacementEval evaluate_placement(const ModelFitProfile &prof,
                                 const HardwareProbe &hw,
                                 int64_t weights_mib,
                                 int64_t context,
                                 int parallel,
                                 double kv_bpe,
                                 const std::string &preferred_mode,
                                 uint32_t extra_draft_layers = 0) {
    PlacementEval ev{};
    // Align BOTH resident and spilled KV sizing with runtime GpuStore power-of-two growth (P1-3).
    const int64_t spill_min_cap = (std::string(prof.id) == "ds4") ? 64 : 256;
    const int64_t alloc_ctx     = next_pow2_ctx_i64(context, spill_min_cap);
    int64_t       draft_kv_mib  = 0;
    const int64_t kv_mib        = compute_kv_mib(prof, alloc_ctx, parallel, kv_bpe, extra_draft_layers, &draft_kv_mib);
    const int64_t state_mib     = prof.state_per_seq_mib * static_cast<int64_t>(parallel);
    const int64_t scratch_mib   = 512 + 64 * static_cast<int64_t>(parallel);
    const int64_t dense_mib     = std::max<int64_t>(
        64, static_cast<int64_t>(std::ceil(static_cast<double>(weights_mib) * prof.dense_fraction)));
    const int64_t expert_mib    = (weights_mib > dense_mib) ? (weights_mib - dense_mib) : 0;
    const int64_t res_ctx       = std::min<int64_t>(context, kStreamingResTokens);
    const int64_t res_alloc_ctx = next_pow2_ctx_i64(res_ctx, spill_min_cap);
    const int64_t res_kv_mib    = compute_kv_mib(prof, res_alloc_ctx, parallel, kv_bpe, extra_draft_layers);
    const int64_t spilled_ctx   = alloc_ctx;
    const int64_t stream_kv_mib = (context > kStreamingResTokens)
                                      ? compute_kv_mib(prof, spilled_ctx, parallel, kv_bpe, extra_draft_layers)
                                      : 0;
    // Never substitute ram_total_mib when host ram_available_mib is 0 (P1-1).
    const int64_t host_avail    = hw.ram_available_mib;

    ev.kv_mib       = kv_mib;
    ev.draft_kv_mib = draft_kv_mib;

    // Collect usable GPUs.
    struct ActiveGpu {
        int     index;
        int64_t usable_mib;
        double  bw_gbps;
        bool    integrated;
    };
    std::vector<ActiveGpu> gpus;
    int64_t total_usable_mib = 0;
    for (const auto &g : hw.gpus) {
        int64_t u = g.vram_usable_mib;
        // Preserve explicit zero-usable and explicit zero-free distinctions: never substitute
        // total VRAM or re-add default reserve when usable or free is explicitly 0 (P1-1).
        if (u == 0 && !g.vram_usable_known && g.vram_total_mib > 0 &&
            !(g.vram_free_known && g.vram_free_mib == 0) && g.vram_free_mib > 0) {
            u = compute_usable_vram_mib(hw.os, g.vram_total_mib, g.vram_free_mib, g.integrated, hw.ram_total_mib,
                                        hw.ram_available_mib, 0, g.vram_free_known);
        }
        if (u > 0) {
            const double bw = (g.bw_gbps > 0.0)
                                  ? g.bw_gbps
                                  : estimate_bw_gbps(g.vendor, g.name, g.arch, g.vram_total_mib, g.integrated);
            gpus.push_back(ActiveGpu{g.index, u, bw, g.integrated});
            total_usable_mib = sat_add_i64(total_usable_mib, u);
        }
    }
    ev.vram_usable_mib = total_usable_mib;

    // Case 0: CPU-only (no usable GPUs).
    if (gpus.empty()) {
        ev.topology         = "cpu";
        ev.topology_summary = "cpu(" + std::to_string(hw.cpu_logical_cores) + " logical cores)";
        ev.vram_need_mib    = 0;
        ev.ram_need_mib     = sat_add_i64(sat_add_i64(weights_mib, kv_mib), sat_add_i64(state_mib, scratch_mib));
        ev.kv_streaming     = false;
        ev.fits             = (host_avail > 0 && ev.ram_need_mib <= host_avail);
        if (!ev.fits) {
            ev.note = "host RAM insufficient for CPU execution";
        }
        return ev;
    }

    // Case 1: Single GPU.
    if (gpus.size() == 1u) {
        ev.topology         = "single";
        ev.topology_summary = "single(gpu" + std::to_string(gpus[0].index) + ":" +
                              std::to_string(gpus[0].usable_mib) + "MiB)";
        const int64_t full_vram = sat_add_i64(sat_add_i64(weights_mib, kv_mib), sat_add_i64(state_mib, scratch_mib));
        if (full_vram <= total_usable_mib) {
            ev.device_ledger.push_back(make_ledger_entry_mib(
                gpus[0].index, "single", gpus[0].usable_mib, weights_mib, kv_mib, state_mib, scratch_mib));
            ev.vram_need_mib = full_vram;
            ev.ram_need_mib  = kHostBaseOverheadMiB;
            ev.fits          = !any_ledger_oversubscribed(ev.device_ledger) &&
                               (host_avail >= ev.ram_need_mib);
            if (!ev.fits && host_avail < ev.ram_need_mib) {
                ev.note = "host RAM insufficient for base runtime overhead (512 MiB)";
            }
            return ev;
        }

        // Try KV streaming (keep 4096-token resident window per slot in VRAM, stream rest to host RAM).
        const int64_t vram_with_stream =
            sat_add_i64(sat_add_i64(weights_mib, res_kv_mib), sat_add_i64(state_mib, scratch_mib));
        if (context > kStreamingResTokens && stream_kv_mib > 0 && vram_with_stream <= total_usable_mib) {
            ev.device_ledger.push_back(make_ledger_entry_mib(
                gpus[0].index, "single", gpus[0].usable_mib, weights_mib, res_kv_mib, state_mib, scratch_mib));
            ev.kv_streaming         = true;
            ev.kv_streaming_ram_mib = stream_kv_mib;
            ev.vram_need_mib        = vram_with_stream;
            ev.ram_need_mib         = sat_add_i64(kHostBaseOverheadMiB, stream_kv_mib);
            ev.fits                 = !any_ledger_oversubscribed(ev.device_ledger) &&
                                      (host_avail > 0 && ev.ram_need_mib <= host_avail);
            if (!ev.fits) {
                ev.note = "KV streaming exceeds available host RAM";
            }
            return ev;
        }

        // Try MoE RAM expert tier: only engage KV streaming when full KV does NOT fit in VRAM headroom (#1908).
        const int64_t dense_full_kv_floor =
            sat_add_i64(sat_add_i64(dense_mib, kv_mib), sat_add_i64(state_mib, scratch_mib));
        const bool    full_kv_fits_vram = (dense_full_kv_floor <= total_usable_mib);
        const bool    use_stream        = (!full_kv_fits_vram && context > kStreamingResTokens && stream_kv_mib > 0);
        const int64_t kv_in_vram        = use_stream ? res_kv_mib : kv_mib;
        const int64_t dense_vram_floor =
            sat_add_i64(sat_add_i64(dense_mib, kv_in_vram), sat_add_i64(state_mib, scratch_mib));
        if (expert_mib > 0 && dense_vram_floor <= total_usable_mib) {
            const int64_t exp_vram_room = total_usable_mib - dense_vram_floor;
            const int64_t exp_in_vram   = std::min(expert_mib, exp_vram_room);
            const int64_t exp_in_ram    = expert_mib - exp_in_vram;
            ev.device_ledger.push_back(make_ledger_entry_mib(
                gpus[0].index, "single", gpus[0].usable_mib, dense_mib + exp_in_vram, kv_in_vram, state_mib,
                scratch_mib));
            ev.kv_streaming             = use_stream;
            ev.kv_streaming_ram_mib     = use_stream ? stream_kv_mib : 0;
            ev.overflow_experts_mib     = exp_in_ram;
            ev.vram_need_mib            = sat_add_i64(dense_vram_floor, exp_in_vram);
            ev.ram_need_mib             = sat_add_i64(sat_add_i64(kHostBaseOverheadMiB, exp_in_ram),
                                                      ev.kv_streaming_ram_mib);
            ev.fits                     = !any_ledger_oversubscribed(ev.device_ledger) &&
                                          (host_avail > 0 && ev.ram_need_mib <= host_avail);
            if (!ev.fits) {
                ev.note = "host RAM insufficient for MoE expert tier + KV streaming";
            }
            return ev;
        }

        // Cannot fit even dense floor in VRAM.
        ev.device_ledger.push_back(make_ledger_entry_mib(
            gpus[0].index, "single", gpus[0].usable_mib, weights_mib, use_stream ? res_kv_mib : kv_mib, state_mib,
            scratch_mib));
        ev.fits                 = false;
        ev.kv_streaming         = use_stream;
        ev.kv_streaming_ram_mib = use_stream ? stream_kv_mib : 0;
        ev.vram_need_mib        = use_stream ? vram_with_stream : full_vram;
        ev.ram_need_mib         = sat_add_i64(kHostBaseOverheadMiB, ev.kv_streaming_ram_mib);
        ev.note                 = "dense weights + KV state exceed usable GPU VRAM";
        return ev;
    }

    // Case 2: Multi-GPU (delegate topology selection to plan_multi_gpu_topology).
    std::vector<DeviceBudget> budgets;
    budgets.reserve(gpus.size());
    for (const auto &g : gpus) {
        DeviceBudget b{};
        b.device_index = g.index;
        b.usable_vram  = sat_mul_u64(static_cast<uint64_t>(g.usable_mib), static_cast<uint64_t>(kMiB));
        b.bw_gbps      = g.bw_gbps;
        b.speed_score  = g.bw_gbps;
        b.integrated   = g.integrated;
        budgets.push_back(b);
    }

    TopologyInput tin{};
    tin.module_id        = prof.id;
    tin.layer_in.n_layer = prof.n_layer;
    const uint64_t total_w_bytes = sat_mul_u64(static_cast<uint64_t>(weights_mib), static_cast<uint64_t>(kMiB));
    const uint64_t dense_bytes   = sat_mul_u64(static_cast<uint64_t>(dense_mib), static_cast<uint64_t>(kMiB));
    // Model embed + LM head (~30% of dense trunk split evenly) alongside per-layer weights
    // so plan_layer_split / plan_lead_helper_split / plan_ds4_tp_stage_groups match runtime placement.
    // In TopologyInput, dense_bytes_total carries replicated non-sharded trunk bytes (plus embed+head
    // for non-hy4 models, matching multi_gpu_plan::estimate_tp_worker_bytes), while sharded attention
    // and dense projection weights shard across TP ranks alongside routed experts.
    const uint64_t embed_bytes     = dense_bytes / 6u;
    const uint64_t head_bytes      = dense_bytes / 6u;
    const uint64_t eh_bytes        = sat_add_u64(embed_bytes, head_bytes);
    const uint64_t rem_dense_bytes = (dense_bytes > eh_bytes) ? (dense_bytes - eh_bytes) : 0ull;
    const uint64_t repl_trunk_b    = std::min<uint64_t>(
        rem_dense_bytes, std::max<uint64_t>(64ull * static_cast<uint64_t>(kMiB), dense_bytes / 8u));
    const uint64_t sharded_dense_b = (rem_dense_bytes > repl_trunk_b) ? (rem_dense_bytes - repl_trunk_b) : 0ull;
    const uint64_t layer_total_b   = (total_w_bytes > eh_bytes) ? (total_w_bytes - eh_bytes) : total_w_bytes;
    const uint64_t per_layer_bytes = layer_total_b / std::max<uint32_t>(1u, prof.n_layer);
    tin.layer_in.embed_bytes       = embed_bytes;
    tin.layer_in.head_bytes        = head_bytes;
    tin.layer_in.layer_bytes.assign(prof.n_layer, per_layer_bytes);
    tin.n_head                 = prof.n_head;
    tin.n_kv_head              = prof.n_kv_head;
    tin.n_expert               = prof.n_expert;
    tin.n_vocab                = prof.n_vocab;
    tin.n_ff                   = prof.n_ff;
    tin.dense_bytes_total      = (std::string(prof.id) == "hy4") ? repl_trunk_b : sat_add_u64(eh_bytes, repl_trunk_b);
    tin.expert_bytes_per_layer = sat_add_u64(sat_mul_u64(static_cast<uint64_t>(expert_mib), static_cast<uint64_t>(kMiB)),
                                             sharded_dense_b) /
                                 std::max<uint32_t>(1u, prof.n_layer);
    tin.preferred_mode         = preferred_mode;

    const MultiGpuPlan mgp = plan_multi_gpu_topology(budgets, tin);
    ev.topology            = topology_name(mgp.topology);
    ev.topology_summary    = mgp.summary;

    const int64_t n_dev             = static_cast<int64_t>(gpus.size());
    const int64_t multi_scratch_mib = n_dev * scratch_mib;

    auto split_even_n = [](int64_t total, int64_t n_ranks, int64_t rank) -> int64_t {
        if (total <= 0 || n_ranks <= 0) return 0;
        return (total / n_ranks) + ((rank < (total % n_ranks)) ? 1 : 0);
    };

    // Runtime-accurate TP per-rank KV share:
    // - MQA / MLA models (n_kv_head <= 1, plus hy4 MLA) replicate full KV on every TP rank.
    // - GQA models (n_kv_head > 1) shard KV across at most min(tp_deg, n_kv_head) distinct shards.
    const bool mla_replicated_kv =
        (prof.n_kv_head <= 1u) || (std::string(prof.id) == "hy4") || (std::string(prof.id) == "glm53") ||
        (std::string(prof.id) == "ds4") || (std::string(prof.id) == "nemochonk");
    auto tp_rank_kv_mib = [&](int64_t kv_total, int64_t tp_deg, int64_t rank_idx) -> int64_t {
        if (kv_total <= 0 || tp_deg <= 1) return kv_total;
        if (mla_replicated_kv) return kv_total;
        const int64_t kv_shards = std::min<int64_t>(tp_deg, static_cast<int64_t>(prof.n_kv_head));
        if (kv_shards <= 1) return kv_total;
        return split_even_n(kv_total, kv_shards, rank_idx % kv_shards);
    };

    // Total host KV copy across all TP worker ranks (replicated MLA/MQA ranks or tp_deg > n_kv_head
    // each hold their own spilled host_mapped store unless explicitly shared, P1-3).
    auto tp_total_host_kv_mib = [&](int64_t kv_total, int64_t tp_deg) -> int64_t {
        if (kv_total <= 0 || tp_deg <= 0) return 0;
        int64_t total = 0;
        for (int64_t r = 0; r < tp_deg; ++r) {
            total = sat_add_i64(total, tp_rank_kv_mib(kv_total, tp_deg, r));
        }
        return total;
    };

    if (mgp.topology == MultiGpuTopology::TensorParallel) {
        // Homogeneous TP (or TP worker subgroup + dedicated head-helper GPU).
        std::vector<int> worker_ranks = mgp.tp_worker_ranks;
        if (worker_ranks.empty()) {
            worker_ranks.reserve(gpus.size());
            for (size_t i = 0; i < gpus.size(); ++i) worker_ranks.push_back(static_cast<int>(i));
        }
        const int64_t tp_w            = static_cast<int64_t>(worker_ranks.size());
        const int     head_helper     = mgp.tp_head_helper_rank;
        const int64_t embed_mib       = bytes_to_mib_ceil(embed_bytes);
        const int64_t head_mib        = bytes_to_mib_ceil(head_bytes);
        const bool    head_sharded    = (head_helper < 0 && mgp.head_tp_enabled && tp_w > 1);
        const int     lead_worker_dev = (mgp.lead_rank >= 0 &&
                                         std::find(worker_ranks.begin(), worker_ranks.end(), mgp.lead_rank) !=
                                             worker_ranks.end())
                                            ? mgp.lead_rank
                                            : (worker_ranks.empty() ? 0 : worker_ranks[0]);
        // Shared experts, norms, and routers stay replicated across TP worker ranks.
        const int64_t repl_per_rank_mib = std::max<int64_t>(64, dense_mib / 8);
        const int64_t tp_stream_host_mib =
            (context > kStreamingResTokens && stream_kv_mib > 0) ? tp_total_host_kv_mib(stream_kv_mib, tp_w) : 0;

        auto build_tp_ledger = [&](int64_t w_total, int64_t kv_total, int64_t &sum_need) {
            std::vector<DeviceMemoryLedgerEntry> entries;
            entries.reserve(gpus.size());
            // Refine rank-role weight placement (P1-3): every is_first=true TP worker rank holds
            // tok_embeddings; head goes to head_helper, sharded (head_tp), or lead worker.
            const int64_t dedicated_embed = std::min(embed_mib, w_total);
            const int64_t rem_after_emb   = w_total - dedicated_embed;
            const int64_t dedicated_head  = head_sharded ? 0 : std::min(head_mib, rem_after_emb);
            const int64_t rem_after_eh    = rem_after_emb - dedicated_head;
            const int64_t eff_repl        = (tp_w > 1) ? std::min(repl_per_rank_mib, rem_after_eh) : 0;
            const int64_t sharded_w_total = rem_after_eh - eff_repl;
            sum_need = 0;
            for (size_t d = 0; d < gpus.size(); ++d) {
                if (static_cast<int>(d) == head_helper) {
                    const auto e = make_ledger_entry_mib(
                        gpus[d].index, "helper", gpus[d].usable_mib, dedicated_head, 0, 0, scratch_mib);
                    sum_need = sat_add_i64(sum_need, e.planned_total_mib);
                    entries.push_back(e);
                    continue;
                }
                const auto wit = std::find(worker_ranks.begin(), worker_ranks.end(), static_cast<int>(d));
                const int64_t r = (wit != worker_ranks.end())
                                      ? static_cast<int64_t>(std::distance(worker_ranks.begin(), wit))
                                      : static_cast<int64_t>(d);
                const bool is_worker = (wit != worker_ranks.end());
                if (!is_worker) {
                    const auto e = make_ledger_entry_mib(
                        gpus[d].index, "idle", gpus[d].usable_mib, 0, 0, 0, 0);
                    entries.push_back(e);
                    continue;
                }
                int64_t w_r = sat_add_i64(split_even_n(sharded_w_total, tp_w, r), eff_repl);
                w_r = sat_add_i64(w_r, dedicated_embed);
                if (head_helper < 0 && !head_sharded && static_cast<int>(d) == lead_worker_dev) {
                    w_r = sat_add_i64(w_r, dedicated_head);
                }
                const int64_t kv_r = tp_rank_kv_mib(kv_total, tp_w, r);
                const int64_t st_r = split_even_n(state_mib, tp_w, r);
                const auto e = make_ledger_entry_mib(
                    gpus[d].index, "tp_rank", gpus[d].usable_mib, w_r, kv_r, st_r, scratch_mib);
                sum_need = sat_add_i64(sum_need, e.planned_total_mib);
                entries.push_back(e);
            }
            return entries;
        };

        int64_t full_need = 0;
        auto full_ledger = build_tp_ledger(weights_mib, kv_mib, full_need);
        if (!any_ledger_oversubscribed(full_ledger)) {
            ev.device_ledger = std::move(full_ledger);
            ev.vram_need_mib = full_need;
            ev.ram_need_mib  = kHostBaseOverheadMiB;
            ev.fits          = (host_avail >= ev.ram_need_mib);
            if (!ev.fits) ev.note = "host RAM insufficient for base runtime overhead (512 MiB)";
            return ev;
        }

        // Try KV streaming under TP (charging per-rank host copies for replicated ranks, P1-3).
        if (context > kStreamingResTokens && tp_stream_host_mib > 0) {
            int64_t stream_need = 0;
            auto stream_ledger = build_tp_ledger(weights_mib, res_kv_mib, stream_need);
            if (!any_ledger_oversubscribed(stream_ledger)) {
                ev.device_ledger        = std::move(stream_ledger);
                ev.kv_streaming         = true;
                ev.kv_streaming_ram_mib = tp_stream_host_mib;
                ev.vram_need_mib        = stream_need;
                ev.ram_need_mib         = sat_add_i64(kHostBaseOverheadMiB, tp_stream_host_mib);
                ev.fits                 = (host_avail > 0 && ev.ram_need_mib <= host_avail);
                if (!ev.fits) ev.note = "TP KV streaming exceeds available host RAM";
                return ev;
            }
        }

        // Try MoE RAM expert tier under TP (strictly checking per-rank usable VRAM).
        const bool    use_stream = (context > kStreamingResTokens && tp_stream_host_mib > 0);
        const int64_t kv_in_vram = use_stream ? res_kv_mib : kv_mib;
        int64_t dense_need = 0;
        auto dense_ledger = build_tp_ledger(dense_mib, kv_in_vram, dense_need);
        if (expert_mib > 0 && !any_ledger_oversubscribed(dense_ledger)) {
            int64_t min_room = std::numeric_limits<int64_t>::max();
            for (const auto &e : dense_ledger) {
                if (e.role == "tp_rank") {
                    min_room = std::min(min_room, e.usable_mib - e.planned_total_mib);
                }
            }
            if (min_room == std::numeric_limits<int64_t>::max()) min_room = 0;
            const int64_t exp_cap_total = std::max<int64_t>(0, min_room) * tp_w;
            const int64_t exp_in_vram   = std::min(expert_mib, exp_cap_total);
            const int64_t exp_in_ram    = expert_mib - exp_in_vram;
            int64_t tier_need = 0;
            ev.device_ledger        = build_tp_ledger(dense_mib + exp_in_vram, kv_in_vram, tier_need);
            ev.kv_streaming         = use_stream;
            ev.kv_streaming_ram_mib = use_stream ? tp_stream_host_mib : 0;
            ev.overflow_experts_mib = exp_in_ram;
            ev.vram_need_mib        = tier_need;
            ev.ram_need_mib         = sat_add_i64(sat_add_i64(kHostBaseOverheadMiB, exp_in_ram),
                                                  ev.kv_streaming_ram_mib);
            ev.fits                 = !any_ledger_oversubscribed(ev.device_ledger) &&
                                      (host_avail > 0 && ev.ram_need_mib <= host_avail);
            if (!ev.fits) ev.note = "host RAM insufficient for TP MoE expert tier";
            return ev;
        }

        int64_t fail_need = 0;
        ev.device_ledger        = build_tp_ledger(weights_mib, kv_in_vram, fail_need);
        ev.fits                 = false;
        ev.kv_streaming         = use_stream;
        ev.kv_streaming_ram_mib = use_stream ? tp_stream_host_mib : 0;
        ev.vram_need_mib        = fail_need;
        ev.ram_need_mib         = sat_add_i64(kHostBaseOverheadMiB, ev.kv_streaming_ram_mib);
        ev.note                 = "per-GPU VRAM insufficient for TP shard";
        return ev;
    }

    if (mgp.topology == MultiGpuTopology::LeadHelper) {
        // Runtime-accurate asymmetric Lead+Helper placement:
        // - If ds4 multi-stage TP groups are active, each stage group owns its assigned layers
        //   with intra-stage TP sharding and replicated MLA KV per rank.
        // - Otherwise, Lead + Helpers partition transformer layers according to mgp.lead_helper
        //   (using mgp.lead_helper.lead_rank when active, and handling collapsed DS4 helper TP
        //   subgroups across all helper_tp_ranks so stage/owner split matches runtime).
        const int eff_lead_rank = mgp.lead_helper.active ? mgp.lead_helper.lead_rank : mgp.lead_rank;
        const size_t lead_idx = (eff_lead_rank >= 0 && static_cast<size_t>(eff_lead_rank) < gpus.size())
                                    ? static_cast<size_t>(eff_lead_rank)
                                    : 0u;
        const int64_t embed_mib = bytes_to_mib_ceil(embed_bytes);
        const int64_t head_mib  = bytes_to_mib_ceil(head_bytes);
        const int64_t layer_dense_mib =
            (dense_mib > embed_mib + head_mib) ? (dense_mib - embed_mib - head_mib) : dense_mib;

        auto build_lh_ledger = [&](int64_t kv_vram, bool dense_only_base, int64_t &sum_need,
                                   int64_t *out_exp_in_vram = nullptr) {
            std::vector<DeviceMemoryLedgerEntry> entries(gpus.size());
            std::vector<uint8_t> filled(gpus.size(), 0u);
            sum_need = 0;
            int64_t exp_placed = 0;

            auto place_tp_stage = [&](const std::vector<int> &ranks, bool is_lead_stage, uint32_t stage_layers,
                                      bool has_embed, bool has_head) {
                const double frac = (prof.n_layer > 0u) ? (static_cast<double>(stage_layers) / prof.n_layer) : 0.0;
                const int64_t sg_tp = std::max<int64_t>(1, static_cast<int64_t>(ranks.size()));
                const int64_t sg_kv = static_cast<int64_t>(std::ceil(static_cast<double>(kv_vram) * frac));
                const int64_t sg_st = static_cast<int64_t>(std::ceil(static_cast<double>(state_mib) * frac));
                const int64_t sg_fixed = (has_embed ? embed_mib : 0) + (has_head ? head_mib : 0);
                const int64_t sg_dense =
                    sg_fixed + static_cast<int64_t>(std::ceil(static_cast<double>(layer_dense_mib) * frac));
                const int64_t sg_exp_full =
                    static_cast<int64_t>(std::ceil(static_cast<double>(expert_mib) * frac));
                const bool stage_active = (stage_layers > 0u || has_embed || has_head);
                const int64_t st_scratch = stage_active ? scratch_mib : 0;

                int64_t sg_exp_use = sg_exp_full;
                if (dense_only_base) {
                    int64_t min_rank_room = std::numeric_limits<int64_t>::max();
                    for (size_t ri = 0; ri < ranks.size(); ++ri) {
                        const int rk = ranks[ri];
                        if (rk < 0 || static_cast<size_t>(rk) >= gpus.size()) continue;
                        const int64_t w_d = split_even_n(sg_dense, sg_tp, static_cast<int64_t>(ri));
                        const int64_t kv_r = tp_rank_kv_mib(sg_kv, sg_tp, static_cast<int64_t>(ri));
                        const int64_t st_r = split_even_n(sg_st, sg_tp, static_cast<int64_t>(ri));
                        const int64_t base_r = sat_add_i64(sat_add_i64(w_d, kv_r), sat_add_i64(st_r, st_scratch));
                        min_rank_room = std::min(min_rank_room, gpus[static_cast<size_t>(rk)].usable_mib - base_r);
                    }
                    if (min_rank_room == std::numeric_limits<int64_t>::max()) min_rank_room = 0;
                    sg_exp_use = std::min(sg_exp_full, std::max<int64_t>(0, min_rank_room) * sg_tp);
                }
                exp_placed += sg_exp_use;

                for (size_t ri = 0; ri < ranks.size(); ++ri) {
                    const int rk = ranks[ri];
                    if (rk < 0 || static_cast<size_t>(rk) >= gpus.size()) continue;
                    const size_t d = static_cast<size_t>(rk);
                    const int64_t w_r = split_even_n(sg_dense + sg_exp_use, sg_tp, static_cast<int64_t>(ri));
                    const int64_t kv_r = tp_rank_kv_mib(sg_kv, sg_tp, static_cast<int64_t>(ri));
                    const int64_t st_r = split_even_n(sg_st, sg_tp, static_cast<int64_t>(ri));
                    entries[d] = make_ledger_entry_mib(
                        gpus[d].index, is_lead_stage ? "lead" : "helper", gpus[d].usable_mib,
                        w_r, kv_r, st_r, st_scratch);
                    filled[d] = 1u;
                }
            };

            if (!mgp.tp_stage_groups.empty()) {
                for (const auto &sg : mgp.tp_stage_groups) {
                    const uint32_t s_layers = (sg.layer_end > sg.layer_begin) ? (sg.layer_end - sg.layer_begin) : 0u;
                    place_tp_stage(sg.ranks, sg.is_lead, s_layers, sg.stage_idx == 0u, sg.holds_head);
                }
            } else {
                const auto &lh = mgp.lead_helper;
                const bool rhelper_tp_on =
                    (lh.ds4_rhelper_tp.tp_degree >= 2u && !lh.ds4_rhelper_tp.helper_tp_ranks.empty());
                const size_t n_stages = lh.stage_order.size();
                for (size_t s = 0; s < n_stages; ++s) {
                    const int rk = lh.stage_order[s];
                    if (rk < 0 || static_cast<size_t>(rk) >= gpus.size()) continue;
                    const uint32_t stage_layers =
                        (s < lh.layer_plan.tp.shards.size()) ? static_cast<uint32_t>(lh.layer_plan.tp.shards[s].count()) : 0u;
                    const bool has_embed = (s == 0u);
                    const bool has_head  = lh.lm_head_on_lead ? (s == 0u) : (s + 1u == n_stages);
                    if (rhelper_tp_on && s == 1u) {
                        place_tp_stage(lh.ds4_rhelper_tp.helper_tp_ranks, false, stage_layers, has_embed, has_head);
                    } else {
                        const bool is_lead = (static_cast<size_t>(rk) == lead_idx);
                        place_tp_stage({rk}, is_lead, stage_layers, has_embed, has_head);
                    }
                }
            }

            for (size_t d = 0; d < gpus.size(); ++d) {
                if (!filled[d]) {
                    entries[d] = make_ledger_entry_mib(
                        gpus[d].index, (d == lead_idx) ? "lead" : "helper", gpus[d].usable_mib, 0, 0, 0, 0);
                }
                sum_need = sat_add_i64(sum_need, entries[d].planned_total_mib);
            }
            if (out_exp_in_vram) *out_exp_in_vram = std::min(expert_mib, exp_placed);
            return entries;
        };

        int64_t lh_full_need = 0;
        auto lh_full_ledger = build_lh_ledger(kv_mib, false, lh_full_need);
        if (!any_ledger_oversubscribed(lh_full_ledger)) {
            ev.device_ledger = std::move(lh_full_ledger);
            ev.vram_need_mib = lh_full_need;
            ev.ram_need_mib  = kHostBaseOverheadMiB;
            ev.fits          = (host_avail >= ev.ram_need_mib);
            if (!ev.fits) ev.note = "host RAM insufficient for base runtime overhead (512 MiB)";
            return ev;
        }

        // Compute Lead+Helper host KV copy across all TP stage ranks (P1-3).
        int64_t lh_stream_host_mib = 0;
        if (context > kStreamingResTokens && stream_kv_mib > 0) {
            if (!mgp.tp_stage_groups.empty()) {
                for (const auto &sg : mgp.tp_stage_groups) {
                    const uint32_t s_layers = (sg.layer_end > sg.layer_begin) ? (sg.layer_end - sg.layer_begin) : 0u;
                    const double frac = (prof.n_layer > 0u) ? (static_cast<double>(s_layers) / prof.n_layer) : 0.0;
                    const int64_t sg_stream = static_cast<int64_t>(std::ceil(static_cast<double>(stream_kv_mib) * frac));
                    lh_stream_host_mib = sat_add_i64(
                        lh_stream_host_mib,
                        tp_total_host_kv_mib(sg_stream, std::max<int64_t>(1, static_cast<int64_t>(sg.ranks.size()))));
                }
            } else {
                const auto &lh = mgp.lead_helper;
                const bool rhelper_tp_on =
                    (lh.ds4_rhelper_tp.tp_degree >= 2u && !lh.ds4_rhelper_tp.helper_tp_ranks.empty());
                for (size_t s = 0; s < lh.stage_order.size(); ++s) {
                    const uint32_t s_layers =
                        (s < lh.layer_plan.tp.shards.size()) ? static_cast<uint32_t>(lh.layer_plan.tp.shards[s].count()) : 0u;
                    const double frac = (prof.n_layer > 0u) ? (static_cast<double>(s_layers) / prof.n_layer) : 0.0;
                    const int64_t sg_stream = static_cast<int64_t>(std::ceil(static_cast<double>(stream_kv_mib) * frac));
                    const int64_t sg_tp = (rhelper_tp_on && s == 1u)
                                              ? static_cast<int64_t>(lh.ds4_rhelper_tp.helper_tp_ranks.size())
                                              : 1;
                    lh_stream_host_mib = sat_add_i64(lh_stream_host_mib, tp_total_host_kv_mib(sg_stream, sg_tp));
                }
            }
            if (lh_stream_host_mib == 0) lh_stream_host_mib = stream_kv_mib;
        }

        // Try KV streaming on Lead+Helper stages.
        if (context > kStreamingResTokens && lh_stream_host_mib > 0) {
            int64_t lh_stream_need = 0;
            auto lh_stream_ledger = build_lh_ledger(res_kv_mib, false, lh_stream_need);
            if (!any_ledger_oversubscribed(lh_stream_ledger)) {
                ev.device_ledger        = std::move(lh_stream_ledger);
                ev.kv_streaming         = true;
                ev.kv_streaming_ram_mib = lh_stream_host_mib;
                ev.vram_need_mib        = lh_stream_need;
                ev.ram_need_mib         = sat_add_i64(kHostBaseOverheadMiB, lh_stream_host_mib);
                ev.fits                 = (host_avail > 0 && ev.ram_need_mib <= host_avail);
                if (!ev.fits) ev.note = "Lead+Helper KV streaming exceeds available host RAM";
                return ev;
            }
        }

        // Try MoE RAM tier for cold overflow experts beyond Lead + Helper per-device VRAM.
        const bool    use_stream = (context > kStreamingResTokens && lh_stream_host_mib > 0);
        const int64_t kv_in_vram = use_stream ? res_kv_mib : kv_mib;
        if (expert_mib > 0) {
            int64_t tier_need   = 0;
            int64_t exp_in_vram = 0;
            auto lh_tier_ledger = build_lh_ledger(kv_in_vram, true, tier_need, &exp_in_vram);
            if (!any_ledger_oversubscribed(lh_tier_ledger)) {
                const int64_t exp_in_ram = std::max<int64_t>(0, expert_mib - exp_in_vram);
                ev.device_ledger         = std::move(lh_tier_ledger);
                ev.kv_streaming          = use_stream;
                ev.kv_streaming_ram_mib  = use_stream ? lh_stream_host_mib : 0;
                ev.overflow_experts_mib  = exp_in_ram;
                ev.vram_need_mib         = tier_need;
                ev.ram_need_mib          = sat_add_i64(sat_add_i64(kHostBaseOverheadMiB, exp_in_ram),
                                                       ev.kv_streaming_ram_mib);
                ev.fits                  = (host_avail > 0 && ev.ram_need_mib <= host_avail);
                if (!ev.fits) ev.note = "host RAM insufficient for Lead+Helper overflow experts";
                return ev;
            }
        }

        int64_t fail_need = 0;
        ev.device_ledger        = build_lh_ledger(kv_in_vram, expert_mib > 0, fail_need);
        ev.fits                 = false;
        ev.kv_streaming         = use_stream;
        ev.kv_streaming_ram_mib = use_stream ? lh_stream_host_mib : 0;
        ev.vram_need_mib        = fail_need;
        ev.ram_need_mib         = sat_add_i64(kHostBaseOverheadMiB, ev.kv_streaming_ram_mib);
        ev.note                 = "Lead+Helper stages exceed per-GPU usable VRAM";
        return ev;
    }

    // Pipeline layer split (matches multi_gpu_plan::range_bytes: fixed embed on stage 0,
    // fixed head on last stage, and 0 scratch on empty stages, P1-3).
    const int64_t pipe_embed_mib = bytes_to_mib_ceil(embed_bytes);
    const int64_t pipe_head_mib  = bytes_to_mib_ceil(head_bytes);
    const int64_t pipe_layer_dense_mib =
        (dense_mib > pipe_embed_mib + pipe_head_mib) ? (dense_mib - pipe_embed_mib - pipe_head_mib) : dense_mib;
    auto build_pipeline_ledger = [&](int64_t kv_total_vram, bool dense_only_base, int64_t &out_need_mib,
                                     int64_t *out_exp_in_vram = nullptr) {
        std::vector<DeviceMemoryLedgerEntry> entries;
        entries.reserve(gpus.size());
        out_need_mib = 0;
        int64_t exp_placed = 0;
        int64_t exp_rem    = dense_only_base ? expert_mib : 0;
        for (size_t d = 0; d < gpus.size(); ++d) {
            const uint32_t stage_layers =
                (d < mgp.layer_plan.tp.shards.size()) ? static_cast<uint32_t>(mgp.layer_plan.tp.shards[d].count()) : 0u;
            const bool has_embed = (d == 0u);
            const bool has_head  = (d + 1u == gpus.size());
            const bool stage_active = (stage_layers > 0u || has_embed || has_head);
            const double frac = (prof.n_layer > 0u) ? (static_cast<double>(stage_layers) / prof.n_layer) : 0.0;
            const int64_t stage_kv = static_cast<int64_t>(std::ceil(static_cast<double>(kv_total_vram) * frac));
            const int64_t stage_st = static_cast<int64_t>(std::ceil(static_cast<double>(state_mib) * frac));
            const int64_t stage_scratch = stage_active ? scratch_mib : 0;
            int64_t stage_w_mib    = 0;
            if (!dense_only_base) {
                stage_w_mib =
                    (d < mgp.layer_plan.stage_bytes.size()) ? bytes_to_mib_ceil(mgp.layer_plan.stage_bytes[d]) : 0;
            } else {
                const int64_t stage_fixed = (has_embed ? pipe_embed_mib : 0) + (has_head ? pipe_head_mib : 0);
                const int64_t stage_dense =
                    stage_fixed + static_cast<int64_t>(std::ceil(static_cast<double>(pipe_layer_dense_mib) * frac));
                const int64_t base_need =
                    sat_add_i64(sat_add_i64(stage_dense, stage_kv), sat_add_i64(stage_st, stage_scratch));
                const int64_t room = std::max<int64_t>(0, gpus[d].usable_mib - base_need);
                const int64_t stage_exp_cap =
                    std::min(exp_rem, static_cast<int64_t>(std::ceil(static_cast<double>(expert_mib) * frac)));
                const int64_t take = std::min(room, stage_exp_cap);
                exp_rem -= take;
                exp_placed += take;
                stage_w_mib = stage_dense + take;
            }
            const auto e = make_ledger_entry_mib(
                gpus[d].index, "pipeline_stage", gpus[d].usable_mib, stage_w_mib, stage_kv, stage_st, stage_scratch);
            out_need_mib = sat_add_i64(out_need_mib, e.planned_total_mib);
            entries.push_back(e);
        }
        if (out_exp_in_vram) *out_exp_in_vram = exp_placed;
        return entries;
    };

    int64_t pipe_full_need = 0;
    auto pipe_full_ledger = build_pipeline_ledger(kv_mib, false, pipe_full_need);
    if (!any_ledger_oversubscribed(pipe_full_ledger)) {
        ev.device_ledger = std::move(pipe_full_ledger);
        ev.vram_need_mib = pipe_full_need;
        ev.ram_need_mib  = kHostBaseOverheadMiB;
        ev.fits          = (host_avail >= ev.ram_need_mib);
        if (!ev.fits) ev.note = "host RAM insufficient for base runtime overhead (512 MiB)";
        return ev;
    }

    if (context > kStreamingResTokens && stream_kv_mib > 0) {
        int64_t pipe_stream_need = 0;
        auto pipe_stream_ledger = build_pipeline_ledger(res_kv_mib, false, pipe_stream_need);
        if (!any_ledger_oversubscribed(pipe_stream_ledger)) {
            ev.device_ledger        = std::move(pipe_stream_ledger);
            ev.kv_streaming         = true;
            ev.kv_streaming_ram_mib = stream_kv_mib;
            ev.vram_need_mib        = pipe_stream_need;
            ev.ram_need_mib         = kHostBaseOverheadMiB + stream_kv_mib;
            ev.fits                 = (host_avail > 0 && ev.ram_need_mib <= host_avail);
            if (!ev.fits) ev.note = "Pipeline KV streaming exceeds available host RAM";
            return ev;
        }
    }

    // Pipeline with MoE RAM expert tier fallback (verified per GPU so zero silent over-subscription).
    const bool    use_stream = (context > kStreamingResTokens && stream_kv_mib > 0);
    const int64_t kv_in_vram = use_stream ? res_kv_mib : kv_mib;
    if (expert_mib > 0) {
        int64_t pipe_tier_need = 0;
        int64_t exp_in_vram    = 0;
        auto pipe_tier_ledger  = build_pipeline_ledger(kv_in_vram, true, pipe_tier_need, &exp_in_vram);
        if (!any_ledger_oversubscribed(pipe_tier_ledger)) {
            const int64_t exp_in_ram = std::max<int64_t>(0, expert_mib - exp_in_vram);
            ev.device_ledger         = std::move(pipe_tier_ledger);
            ev.kv_streaming          = use_stream;
            ev.kv_streaming_ram_mib  = use_stream ? stream_kv_mib : 0;
            ev.overflow_experts_mib  = exp_in_ram;
            ev.vram_need_mib         = pipe_tier_need;
            ev.ram_need_mib          = kHostBaseOverheadMiB + exp_in_ram + ev.kv_streaming_ram_mib;
            ev.fits                  = (host_avail > 0 && ev.ram_need_mib <= host_avail);
            if (!ev.fits) ev.note = "host RAM insufficient for Pipeline MoE expert tier";
            return ev;
        }
    }

    (void) multi_scratch_mib;
    int64_t pipe_fail_need = 0;
    ev.device_ledger        = build_pipeline_ledger(kv_in_vram, expert_mib > 0, pipe_fail_need);
    ev.fits                 = false;
    ev.kv_streaming         = use_stream;
    ev.kv_streaming_ram_mib = use_stream ? stream_kv_mib : 0;
    ev.vram_need_mib        = pipe_fail_need;
    ev.ram_need_mib         = kHostBaseOverheadMiB + ev.kv_streaming_ram_mib;
    ev.note                 = "Pipeline stages exceed per-GPU usable VRAM";
    return ev;
}

}  // namespace

bool should_engage_auto_kv_streaming(const std::string &model_id,
                                     const HardwareProbe &hw,
                                     int64_t context,
                                     int parallel,
                                     const std::string &kv_format,
                                     int64_t model_bytes) {
    if (context <= kStreamingResTokens) return false;
    FitPlanRequest req{};
    req.model_id    = model_id;
    req.context     = context;
    req.parallel    = std::max(1, parallel);
    req.kv_format   = kv_format.empty() ? "auto" : kv_format;
    req.model_bytes = model_bytes;
    const FitPlanResult res = plan_model_fit(req, hw);
    return res.kv_streaming;
}

DeviceMemoryLedgerEntry *DeviceMemoryLedger::find(int device_index) noexcept {
    if (device_index < 0) return nullptr;
    for (auto &e : devices) {
        if (e.device_index == device_index) return &e;
    }
    return nullptr;
}

const DeviceMemoryLedgerEntry *DeviceMemoryLedger::find(int device_index) const noexcept {
    if (device_index < 0) return nullptr;
    for (const auto &e : devices) {
        if (e.device_index == device_index) return &e;
    }
    return nullptr;
}

bool DeviceMemoryLedger::has_constrained_budget() const noexcept {
    for (const auto &e : devices) {
        if (e.budget_known) return true;
    }
    return false;
}

void DeviceMemoryLedger::set_device_budget(int device_index, uint64_t usable_bytes, const std::string &role,
                                           bool budget_known) {
    if (device_index < 0) {
        throw std::invalid_argument("DeviceMemoryLedger: negative device_index (" + std::to_string(device_index) + ")");
    }
    DeviceMemoryLedgerEntry *e = find(device_index);
    if (!e) {
        DeviceMemoryLedgerEntry ne{};
        ne.device_index = device_index;
        devices.push_back(ne);
        e = &devices.back();
    }
    if (!role.empty()) e->role = role;
    e->budget_known   = budget_known;
    e->usable_bytes   = budget_known ? usable_bytes : 0u;
    e->usable_mib     = bytes_to_mib_floor(e->usable_bytes);
    e->oversubscribed = e->plan_overflow ||
                        (e->budget_known &&
                         (e->planned_total_bytes > e->usable_bytes || e->allocated_bytes > e->usable_bytes));
}

void DeviceMemoryLedger::set_device_plan(int device_index, uint64_t weights_bytes, uint64_t kv_bytes,
                                         uint64_t state_bytes, uint64_t scratch_bytes, uint64_t vision_bytes) {
    if (device_index < 0) {
        throw std::invalid_argument("DeviceMemoryLedger: negative device_index (" + std::to_string(device_index) + ")");
    }
    DeviceMemoryLedgerEntry *e = find(device_index);
    if (!e) {
        DeviceMemoryLedgerEntry ne{};
        ne.device_index = device_index;
        ne.role         = "single";
        devices.push_back(ne);
        e = &devices.back();
    }
    e->planned_weights_bytes = weights_bytes;
    e->planned_kv_bytes      = kv_bytes;
    e->planned_state_bytes   = state_bytes;
    e->planned_scratch_bytes = scratch_bytes;
    e->planned_vision_bytes  = vision_bytes;
    bool overflow = false;
    uint64_t tot  = sat_add_u64_checked(weights_bytes, kv_bytes, overflow);
    tot           = sat_add_u64_checked(tot, state_bytes, overflow);
    tot           = sat_add_u64_checked(tot, scratch_bytes, overflow);
    tot           = sat_add_u64_checked(tot, vision_bytes, overflow);
    e->planned_total_bytes = tot;
    e->plan_overflow       = overflow;
    e->planned_weights_mib = bytes_to_mib_ceil(weights_bytes);
    e->planned_kv_mib      = bytes_to_mib_ceil(kv_bytes);
    e->planned_state_mib   = bytes_to_mib_ceil(state_bytes);
    e->planned_scratch_mib = bytes_to_mib_ceil(scratch_bytes);
    e->planned_vision_mib  = bytes_to_mib_ceil(vision_bytes);
    e->planned_total_mib   = bytes_to_mib_ceil(tot);
    e->oversubscribed      = overflow ||
                             (e->budget_known &&
                              (e->planned_total_bytes > e->usable_bytes || e->allocated_bytes > e->usable_bytes));
}

void DeviceMemoryLedger::set_device_live(int device_index, uint64_t weights_bytes, uint64_t kv_bytes,
                                         uint64_t state_bytes, uint64_t scratch_bytes, uint64_t vision_bytes) {
    if (device_index < 0) {
        throw std::invalid_argument("DeviceMemoryLedger: negative device_index (" + std::to_string(device_index) + ")");
    }
    DeviceMemoryLedgerEntry *e = find(device_index);
    if (!e) {
        DeviceMemoryLedgerEntry ne{};
        ne.device_index = device_index;
        ne.role         = "single";
        devices.push_back(ne);
        e = &devices.back();
    }
    e->live_weights_bytes = weights_bytes;
    e->live_kv_bytes      = kv_bytes;
    e->live_state_bytes   = state_bytes;
    e->live_scratch_bytes = scratch_bytes;
    e->live_vision_bytes  = vision_bytes;
    uint64_t tot = sat_add_u64(weights_bytes, kv_bytes);
    tot          = sat_add_u64(tot, state_bytes);
    tot          = sat_add_u64(tot, scratch_bytes);
    tot          = sat_add_u64(tot, vision_bytes);
    e->live_total_bytes = tot;
}

bool DeviceMemoryLedger::can_allocate(int device_index, uint64_t bytes) const noexcept {
    if (device_index < 0) return false;
    const DeviceMemoryLedgerEntry *e = find(device_index);
    if (!e) {
        // Reject unregistered positive keys in a constrained ledger while preserving
        // explicitly registered unknown budgets (where find(dev) != nullptr && !e->budget_known) (P1-4).
        return !has_constrained_budget();
    }
    if (bytes > UINT64_MAX - e->allocated_bytes) return false;
    if (!e->budget_known) return true;
    if (e->allocated_bytes > e->usable_bytes) return false;
    return bytes <= (e->usable_bytes - e->allocated_bytes);
}

uint64_t DeviceMemoryLedger::remaining_bytes(int device_index) const noexcept {
    if (device_index < 0) return 0u;
    const DeviceMemoryLedgerEntry *e = find(device_index);
    if (!e) return has_constrained_budget() ? 0u : UINT64_MAX;
    if (!e->budget_known) return UINT64_MAX;
    return (e->usable_bytes > e->allocated_bytes) ? (e->usable_bytes - e->allocated_bytes) : 0u;
}

bool DeviceMemoryLedger::record_alloc(int device_index, uint64_t bytes, bool allow_oversubscribe) {
    if (device_index < 0) {
        throw std::invalid_argument("DeviceMemoryLedger: negative device_index (" + std::to_string(device_index) + ")");
    }
    DeviceMemoryLedgerEntry *e = find(device_index);
    if (!e) {
        if (has_constrained_budget()) {
            if (!allow_oversubscribe) return false;
            DeviceMemoryLedgerEntry ne{};
            ne.device_index   = device_index;
            ne.role           = "unregistered";
            ne.budget_known   = true;
            ne.usable_bytes   = 0u;
            ne.oversubscribed = (bytes > 0u);
            devices.push_back(ne);
            e = &devices.back();
        } else {
            DeviceMemoryLedgerEntry ne{};
            ne.device_index = device_index;
            ne.role         = "single";
            devices.push_back(ne);
            e = &devices.back();
        }
    }
    const bool overflow = (bytes > UINT64_MAX - e->allocated_bytes);
    const uint64_t next = overflow ? UINT64_MAX : (e->allocated_bytes + bytes);
    const bool over_cap = overflow || (e->budget_known && next > e->usable_bytes);
    if (over_cap && !allow_oversubscribe) {
        return false;
    }
    e->allocated_bytes = next;
    if (e->allocated_bytes > e->peak_allocated_bytes) {
        e->peak_allocated_bytes = e->allocated_bytes;
    }
    e->oversubscribed = overflow || e->plan_overflow ||
                        (e->budget_known &&
                         (e->planned_total_bytes > e->usable_bytes || e->allocated_bytes > e->usable_bytes));
    return !over_cap;
}

void DeviceMemoryLedger::record_free(int device_index, uint64_t bytes) noexcept {
    // Surface missing/unregistered frees explicitly rather than silently dropping them (P1-4).
    if (device_index < 0) {
        ++missing_free_count;
        missing_free_bytes = sat_add_u64(missing_free_bytes, bytes);
        return;
    }
    DeviceMemoryLedgerEntry *e = find(device_index);
    if (!e) {
        ++missing_free_count;
        missing_free_bytes = sat_add_u64(missing_free_bytes, bytes);
        return;
    }
    if (bytes > e->allocated_bytes) {
        e->excess_free_bytes = sat_add_u64(e->excess_free_bytes, bytes - e->allocated_bytes);
        e->allocated_bytes   = 0u;
    } else {
        e->allocated_bytes -= bytes;
    }
    e->oversubscribed = e->plan_overflow ||
                        (e->budget_known &&
                         (e->planned_total_bytes > e->usable_bytes || e->allocated_bytes > e->usable_bytes));
}

bool DeviceMemoryLedger::any_oversubscribed() const noexcept {
    for (const auto &e : devices) {
        if (e.oversubscribed) return true;
    }
    return false;
}

uint64_t DeviceMemoryLedger::total_usable_bytes() const noexcept {
    uint64_t s = 0u;
    for (const auto &e : devices) s = sat_add_u64(s, e.usable_bytes);
    return s;
}

uint64_t DeviceMemoryLedger::total_planned_bytes() const noexcept {
    uint64_t s = 0u;
    for (const auto &e : devices) s = sat_add_u64(s, e.planned_total_bytes);
    return s;
}

uint64_t DeviceMemoryLedger::total_allocated_bytes() const noexcept {
    uint64_t s = 0u;
    for (const auto &e : devices) s = sat_add_u64(s, e.allocated_bytes);
    return s;
}

uint64_t DeviceMemoryLedger::total_peak_allocated_bytes() const noexcept {
    uint64_t s = 0u;
    for (const auto &e : devices) s = sat_add_u64(s, e.peak_allocated_bytes);
    return s;
}

int64_t default_context_for_model(const std::string &model_id) {
    const ModelFitProfile *prof = find_in_scope_profile(to_lower_ascii(trim_ascii(model_id)));
    return prof ? prof->default_context : 0;
}

HardwareProbe run_hardware_probe(const HardwareProbeOptions &opt) {
    HardwareProbe p{};
    p.schema             = 1;
    p.os                 = detect_host_os();
    p.cpu_arch           = detect_cpu_arch();
    p.cpu_logical_cores  = std::max(1, q4::os::cpu_count_online());
    p.cpu_physical_cores = std::max(1, q4::physical_core_count());
    p.isa                = detect_cpu_isa();
    detect_host_ram_mib(p.ram_total_mib, p.ram_available_mib);
    p.ram_available_known = (p.ram_total_mib > 0 || p.ram_available_mib > 0);
    p.wsl_version = detect_wsl_version();
    p.wsl2        = (p.wsl_version == 2);

    // Optional deterministic env overrides for testing.
    std::string env_val;
    if (opt.allow_env_override) {
        if (q4::os::env_get("MAYA_PROBE_OS", env_val) && !trim_ascii(env_val).empty()) {
            p.os = to_lower_ascii(trim_ascii(env_val));
        }
        if (q4::os::env_get("MAYA_PROBE_WSL2", env_val) && !trim_ascii(env_val).empty()) {
            const std::string v = to_lower_ascii(trim_ascii(env_val));
            p.wsl2              = (v == "1" || v == "true");
            p.wsl_version       = p.wsl2 ? 2 : 0;
        }
        if (q4::os::env_get("MAYA_PROBE_RAM_MIB", env_val)) {
            int64_t ram_mib = 0;
            if (parse_i64_strict(env_val, ram_mib) && ram_mib > 0) {
                p.ram_total_mib       = ram_mib;
                p.ram_available_mib   = ram_mib;
                p.ram_available_known = true;
            }
        }
    }

    // Storage rotational check via maya::kv::probe_storage_device.
    const std::string spath = opt.storage_path.empty() ? "." : opt.storage_path;
    const maya::kv::StorageProbeResult sr =
        opt.storage_probe ? opt.storage_probe(spath) : maya::kv::probe_storage_device(spath);
    p.storage.path        = spath;
    p.storage.device_name = sr.device_name;
    p.storage.detail      = sr.detail;
    switch (sr.kind) {
        case maya::kv::StorageKind::non_rotational:
            p.storage.kind       = "non_rotational";
            p.storage.rotational = false;
            break;
        case maya::kv::StorageKind::rotational:
            p.storage.kind       = "rotational";
            p.storage.rotational = true;
            break;
        case maya::kv::StorageKind::unknown:
        default:
            p.storage.kind       = "unknown";
            p.storage.rotational = false;
            break;
    }

    // Available backends.
    if (!opt.available_backends.empty()) {
        p.available_backends = opt.available_backends;
    } else {
        p.available_backends.push_back("cpu");
    }

    // GPU devices: env override -> caller runtime devices -> host fallback probes.
    bool env_gpus_applied = false;
    if (opt.allow_env_override && q4::os::env_get("MAYA_PROBE_GPUS", env_val) && !trim_ascii(env_val).empty()) {
        env_gpus_applied = parse_env_gpus(env_val, p.os, p.ram_total_mib, p.ram_available_mib, opt.vram_reserve_mib,
                                          p.gpus);
    }

    if (!env_gpus_applied) {
        if (!opt.runtime_devices.empty()) {
            for (const auto &di : opt.runtime_devices) {
                GpuProbeEntry g{};
                g.index          = di.index;
                g.backend        = di.backend;
                g.vendor         = vendor_from_backend_or_name(di.backend, di.name);
                g.name           = di.name;
                g.arch           = di.arch;
                g.vram_total_mib = bytes_to_mib_floor(di.mem_total);
                g.vram_free_mib  = bytes_to_mib_floor(di.mem_free);
                g.vram_free_known = (di.mem_total > 0u || di.mem_free > 0u);
                g.integrated     = di.integrated;
                g.bw_gbps        = (di.measured_bw_gbps > 0.0)
                                       ? di.measured_bw_gbps
                                       : (di.caps.mem_bw_gbps > 0 ? static_cast<double>(di.caps.mem_bw_gbps)
                                                                  : estimate_bw_gbps(g.vendor, g.name, g.arch,
                                                                                     g.vram_total_mib, g.integrated));
                g.vram_usable_mib = compute_usable_vram_mib(p.os, g.vram_total_mib, g.vram_free_mib, g.integrated,
                                                            p.ram_total_mib, p.ram_available_mib, opt.vram_reserve_mib,
                                                            g.vram_free_known);
                g.vram_usable_known = true;
                p.gpus.push_back(std::move(g));
            }
        } else {
            probe_nvidia_smi_fallback(p.os, p.ram_total_mib, p.ram_available_mib, opt.vram_reserve_mib, p.gpus);
            probe_linux_drm_sysfs_fallback(p.os, p.ram_total_mib, p.ram_available_mib, opt.vram_reserve_mib, p.gpus);
#if defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
            if (p.gpus.empty() && p.ram_total_mib > 0) {
                GpuProbeEntry g{};
                g.index           = 0;
                g.vendor          = "apple";
                g.backend         = "metal";
                g.name            = "Apple Silicon GPU";
                g.arch            = "apple";
                g.integrated      = true;
                g.vram_total_mib  = (p.ram_total_mib * 3) / 4;
                g.vram_free_mib   = g.vram_total_mib;
                g.vram_free_known = true;
                g.bw_gbps         = 400.0;
                g.vram_usable_mib = compute_usable_vram_mib(p.os, g.vram_total_mib, g.vram_free_mib, true,
                                                            p.ram_total_mib, p.ram_available_mib, opt.vram_reserve_mib,
                                                            true);
                g.vram_usable_known = true;
                p.gpus.push_back(std::move(g));
            }
#endif
        }
    }

    // Ensure GPU backends appear in available_backends if detected.
    for (const auto &g : p.gpus) {
        if (!g.backend.empty() &&
            std::find(p.available_backends.begin(), p.available_backends.end(), g.backend) ==
                p.available_backends.end()) {
            p.available_backends.push_back(g.backend);
        }
    }
    p.runtimes = detect_runtimes(p);
    return p;
}

std::string hardware_probe_to_json(const HardwareProbe &p) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(1);
    os << "{\n";
    os << "  \"schema\": " << p.schema << ",\n";
    os << "  \"os\": ";
    json_escape(os, p.os);
    os << ",\n";
    os << "  \"cpu\": {\n";
    os << "    \"arch\": ";
    json_escape(os, p.cpu_arch);
    os << ",\n";
    os << "    \"logical_cores\": " << p.cpu_logical_cores << ",\n";
    os << "    \"physical_cores\": " << p.cpu_physical_cores << ",\n";
    os << "    \"isa\": {\n";
    os << "      \"avx2\": " << (p.isa.avx2 ? "true" : "false") << ",\n";
    os << "      \"avx512\": " << (p.isa.avx512 ? "true" : "false") << ",\n";
    os << "      \"avx_vnni\": " << (p.isa.avx_vnni ? "true" : "false") << ",\n";
    os << "      \"neon\": " << (p.isa.neon ? "true" : "false") << "\n";
    os << "    }\n";
    os << "  },\n";
    os << "  \"ram\": {\n";
    os << "    \"total_mib\": " << p.ram_total_mib << ",\n";
    os << "    \"available_mib\": " << p.ram_available_mib << "\n";
    os << "  },\n";
    os << "  \"wsl2\": " << (p.wsl2 ? "true" : "false") << ",\n";
    os << "  \"wsl_version\": " << p.wsl_version << ",\n";
    os << "  \"storage\": {\n";
    os << "    \"path\": ";
    json_escape(os, p.storage.path);
    os << ",\n";
    os << "    \"kind\": ";
    json_escape(os, p.storage.kind);
    os << ",\n";
    os << "    \"rotational\": " << (p.storage.rotational ? "true" : "false") << ",\n";
    os << "    \"device\": ";
    json_escape(os, p.storage.device_name);
    os << ",\n";
    os << "    \"detail\": ";
    json_escape(os, p.storage.detail);
    os << "\n  },\n";
    os << "  \"runtimes\": {\n";
    os << "    \"cuda\": " << (p.runtimes.cuda ? "true" : "false") << ",\n";
    os << "    \"rocm\": " << (p.runtimes.rocm ? "true" : "false") << ",\n";
    os << "    \"oneapi\": " << (p.runtimes.oneapi ? "true" : "false") << ",\n";
    os << "    \"metal\": " << (p.runtimes.metal ? "true" : "false") << "\n";
    os << "  },\n";
    os << "  \"backends\": [";
    for (size_t i = 0; i < p.available_backends.size(); ++i) {
        if (i > 0) os << ", ";
        json_escape(os, p.available_backends[i]);
    }
    os << "],\n";
    os << "  \"gpus\": [";
    for (size_t i = 0; i < p.gpus.size(); ++i) {
        const auto &g = p.gpus[i];
        if (i > 0) os << ",";
        os << "\n    {\n";
        os << "      \"index\": " << g.index << ",\n";
        os << "      \"vendor\": ";
        json_escape(os, g.vendor);
        os << ",\n";
        os << "      \"backend\": ";
        json_escape(os, g.backend);
        os << ",\n";
        os << "      \"name\": ";
        json_escape(os, g.name);
        os << ",\n";
        os << "      \"arch\": ";
        json_escape(os, g.arch);
        os << ",\n";
        os << "      \"vram_mib\": " << g.vram_total_mib << ",\n";
        os << "      \"vram_free_mib\": " << g.vram_free_mib << ",\n";
        os << "      \"vram_usable_mib\": " << g.vram_usable_mib << ",\n";
        os << "      \"bw_gbps\": " << sanitize_finite(g.bw_gbps) << ",\n";
        os << "      \"integrated\": " << (g.integrated ? "true" : "false") << "\n";
        os << "    }";
    }
    if (!p.gpus.empty()) os << "\n  ";
    os << "]\n}\n";
    return os.str();
}

std::string hardware_probe_to_text(const HardwareProbe &p) {
    std::ostringstream os;
    os << "maya-core hardware probe\n";
    os << "  os: " << p.os << (p.wsl2 ? " (WSL2)" : "") << "\n";
    os << "  cpu: " << p.cpu_arch << ", " << p.cpu_logical_cores << " logical / " << p.cpu_physical_cores
       << " physical cores, isa=[";
    bool first = true;
    auto flag = [&](const char *name, bool on) {
        if (!on) return;
        if (!first) os << ",";
        first = false;
        os << name;
    };
    flag("avx2", p.isa.avx2);
    flag("avx512", p.isa.avx512);
    flag("avx_vnni", p.isa.avx_vnni);
    flag("neon", p.isa.neon);
    os << "]\n";
    os << "  ram: " << p.ram_available_mib << " MiB available / " << p.ram_total_mib << " MiB total\n";
    os << "  storage (" << p.storage.path << "): " << p.storage.kind
       << (p.storage.device_name.empty() ? "" : (" [" + p.storage.device_name + "]")) << "\n";
    os << "  runtimes: cuda=" << (p.runtimes.cuda ? 1 : 0) << " rocm=" << (p.runtimes.rocm ? 1 : 0)
       << " oneapi=" << (p.runtimes.oneapi ? 1 : 0) << " metal=" << (p.runtimes.metal ? 1 : 0) << "\n";
    os << "  gpus: " << p.gpus.size() << "\n";
    for (const auto &g : p.gpus) {
        os << "    gpu" << g.index << ": " << g.vendor << " " << g.name
           << (g.arch.empty() ? "" : (" (" + g.arch + ")")) << ", " << g.vram_usable_mib << "/" << g.vram_total_mib
           << " MiB usable, " << static_cast<int>(std::round(sanitize_finite(g.bw_gbps))) << " GB/s"
           << (g.integrated ? " [integrated]" : "") << "\n";
    }
    return os.str();
}

FitPlanResult plan_model_fit(const FitPlanRequest &req, const HardwareProbe &hw) {
    FitPlanResult res{};
    res.schema            = 1;
    res.model_id          = to_lower_ascii(trim_ascii(req.model_id));
    res.context           = req.context;
    res.parallel          = req.parallel;
    res.gpu_count         = static_cast<int>(hw.gpus.size());
    res.ram_available_mib = hw.ram_available_mib;

    auto fail_closed = [&](const std::string &err) -> FitPlanResult {
        res.fits                 = false;
        res.topology             = "none";
        res.recommended_context  = 0;
        res.recommended_parallel = 0;
        res.error                = err;
        return res;
    };

    // 1. Validate model_id and enforce the strict 6 in-scope models policy.
    if (res.model_id.empty()) {
        return fail_closed("invalid model_id: empty (expected one of: qwen4moe, ik2, nemochonk, glm53, ds4, hy4)");
    }
    const ModelFitProfile *prof = find_in_scope_profile(res.model_id);
    if (!is_in_scope_module(res.model_id) || prof == nullptr) {
        res.in_scope = false;
        return fail_closed("model_id '" + res.model_id +
                           "' is out of scope (supported in-scope models: qwen4moe, ik2, nemochonk, glm53, ds4, hy4)");
    }
    res.in_scope     = true;
    res.display_name = prof->display_name;

    // 2. Fail closed on corrupt / invalid request or hardware inputs.
    if (req.context <= 0 || req.context > kMaxPlanContext) {
        return fail_closed("invalid context: must be in 1.." + std::to_string(kMaxPlanContext) + " (got " +
                           std::to_string(req.context) + ")");
    }
    if (req.parallel <= 0 || req.parallel > kMaxParallel) {
        return fail_closed("invalid parallel: must be in 1.." + std::to_string(kMaxParallel) + " (got " +
                           std::to_string(req.parallel) + ")");
    }
    if (req.model_bytes < 0) {
        return fail_closed("invalid model_bytes: must be >= 0 (got " + std::to_string(req.model_bytes) + ")");
    }
    if (hw.cpu_logical_cores <= 0) {
        return fail_closed("invalid hardware probe: cpu_logical_cores must be > 0");
    }
    if (hw.ram_total_mib < 0 || hw.ram_available_mib < 0 ||
        hw.ram_total_mib > kMaxProbeMiB || hw.ram_available_mib > kMaxProbeMiB) {
        return fail_closed("invalid hardware probe: host RAM out of valid range");
    }
    std::unordered_set<int> seen_gpu_ids;
    for (const auto &g : hw.gpus) {
        if (g.index < 0) {
            return fail_closed("invalid hardware probe: negative GPU index (" + std::to_string(g.index) + ")");
        }
        if (!seen_gpu_ids.insert(g.index).second) {
            return fail_closed("invalid hardware probe: duplicate GPU index (" + std::to_string(g.index) + ")");
        }
        if (g.vram_total_mib < 0 || g.vram_free_mib < 0 || g.vram_usable_mib < 0 ||
            g.vram_total_mib > kMaxProbeMiB || g.vram_free_mib > kMaxProbeMiB || g.vram_usable_mib > kMaxProbeMiB) {
            return fail_closed("invalid hardware probe: GPU " + std::to_string(g.index) +
                               " has out-of-range VRAM (" + std::to_string(g.vram_total_mib) + " MiB)");
        }
        if (g.bw_gbps < 0.0 || !std::isfinite(g.bw_gbps)) {
            return fail_closed("invalid hardware probe: GPU " + std::to_string(g.index) + " has invalid bandwidth");
        }
    }

    double   kv_bpe             = 0.0;
    uint32_t extra_draft_layers = 0u;
    bool     q8_upgraded        = false;
    if (res.model_id == "nemochonk") {
        const auto nc_kv = maya::policy::resolve_nemochonk_kv_format(
            req.kv_format, req.kv_k_format, req.kv_v_format, req.repeatable, 256ull, 256ull, 128ull, req.context);
        if (!nc_kv.ok) {
            return fail_closed(nc_kv.error);
        }
        res.kv_format          = nc_kv.format;
        res.trunk_kv_format    = nc_kv.format;
        res.kv_row_bytes       = static_cast<int64_t>(nc_kv.total_row_bytes);
        res.draft_kv_active    = req.mtp_active;
        res.draft_kv_format    = req.mtp_active ? nc_kv.format : std::string("none");
        res.draft_kv_row_bytes = req.mtp_active ? static_cast<int64_t>(nc_kv.total_row_bytes) : 0;
        kv_bpe                 = (nc_kv.format == "f32") ? 4.0 : ((nc_kv.format == "q8") ? (34.0 / 32.0) : 2.0);
        extra_draft_layers     = req.mtp_active ? 1u : 0u;
    } else {
        const std::string hy4_auto_def =
            (res.model_id == "hy4")
                ? ((req.context >= maya::policy::kHy4KvAutoQ8CtxThreshold) ? std::string("q8") : std::string("f16"))
                : std::string(prof->default_kv_format);
        const std::string eff_default = req.repeatable ? std::string("f32") : hy4_auto_def;
        std::string       c_k, c_v;
        double            k_bpe = 0.0, v_bpe = 0.0;
        bool              k_up = false, v_up = false;
        if (!req.kv_k_format.empty() &&
            !parse_kv_format_bytes(req.kv_k_format, prof->id, eff_default, c_k, k_bpe, &k_up)) {
            return fail_closed("unsupported --k kv format '" + req.kv_k_format + "'");
        }
        if (!req.kv_v_format.empty() &&
            !parse_kv_format_bytes(req.kv_v_format, prof->id, eff_default, c_v, v_bpe, &v_up)) {
            return fail_closed("unsupported --v kv format '" + req.kv_v_format + "'");
        }
        if (!parse_kv_format_bytes(req.kv_format, prof->id, eff_default, res.kv_format, kv_bpe, &q8_upgraded)) {
            return fail_closed("unsupported kv format '" + req.kv_format +
                               "' (expected f16, q8, fp4, seal4, f32, k8v4, kvarn2..kvarn8, or auto)");
        }
        q8_upgraded = q8_upgraded || k_up || v_up;
        if (!c_k.empty() || !c_v.empty()) {
            const std::string rk = !c_k.empty() ? c_k : res.kv_format;
            const std::string rv = !c_v.empty() ? c_v : res.kv_format;
            const double      kb = !c_k.empty() ? k_bpe : kv_bpe;
            const double      vb = !c_v.empty() ? v_bpe : kv_bpe;
            res.kv_format = (rk == rv) ? rk : (rk + "/" + rv);
            kv_bpe        = 0.5 * (kb + vb);
        }
        res.trunk_kv_format    = res.kv_format;
        res.kv_row_bytes       = static_cast<int64_t>(std::ceil(static_cast<double>(prof->kv_elems_per_tok) * kv_bpe));
        res.draft_kv_active    = false;
        res.draft_kv_format    = "none";
        res.draft_kv_row_bytes = 0;
    }

    const int64_t weights_mib =
        (req.model_bytes > 0) ? bytes_to_mib_ceil(static_cast<uint64_t>(req.model_bytes)) : prof->default_model_mib;
    res.weights_mib = weights_mib;

    // 3. Evaluate placement across CPU / single-GPU / multi-GPU (TP, Lead+Helper, Pipeline).
    const PlacementEval ev = evaluate_placement(*prof, hw, weights_mib, req.context, req.parallel, kv_bpe,
                                                req.preferred_mode, extra_draft_layers);
    res.fits                 = ev.fits;
    res.topology             = ev.topology;
    res.topology_summary     = ev.topology_summary;
    res.kv_mib               = ev.kv_mib;
    res.draft_kv_mib         = ev.draft_kv_mib;
    res.vram_need_mib        = ev.vram_need_mib;
    res.vram_usable_mib      = ev.vram_usable_mib;
    res.ram_need_mib         = ev.ram_need_mib;
    res.kv_streaming         = ev.kv_streaming;
    res.kv_streaming_ram_mib = ev.kv_streaming_ram_mib;
    res.device_ledger        = ev.device_ledger;

    // 4. Populate actionable warnings.
    if (q8_upgraded) {
        res.warnings.push_back("runtime upgrades q8 KV cache to f16 on " + std::string(prof->id));
    }
    if (!ev.note.empty()) {
        res.warnings.push_back(ev.note);
    }
    // Honor dynamic GGUF n_ctx_train whenever supplied so the planner never clamps below real native context.
    const int64_t effective_max_context = (req.trained_context > 0) ? req.trained_context : prof->max_context;
    if (req.context > effective_max_context) {
        res.warnings.push_back("requested context " + std::to_string(req.context) +
                               " exceeds trained context " + std::to_string(effective_max_context));
    }
    if (ev.kv_streaming) {
        res.warnings.push_back("KV streaming active: " + std::to_string(ev.kv_streaming_ram_mib) +
                               " MiB of KV cache streamed to host RAM");
    }
    if (ev.overflow_experts_mib > 0) {
        res.warnings.push_back("MoE expert RAM tier active: " + std::to_string(ev.overflow_experts_mib) +
                               " MiB of cold experts placed in host RAM");
    }
    if (hw.storage.rotational) {
        res.warnings.push_back("storage device '" + hw.storage.device_name +
                               "' is rotational (HDD); L4 cold KV spill and SSD expert tier require non-rotational SSD/NVMe");
    }
    if (hw.wsl2 && (ev.kv_streaming || ev.overflow_experts_mib > 0 || ev.ram_need_mib > 896)) {
        res.warnings.push_back("WSL2 pinned host memory is capped at 896 MiB; excess host tiers use unpinned RAM");
    }
    if (!hw.gpus.empty() && ev.vram_need_mib > 0) {
        int64_t total_free_mib = 0;
        bool    any_free_known = false;
        for (const auto &g : hw.gpus) {
            if (g.vram_free_known || g.vram_free_mib > 0) {
                any_free_known = true;
                total_free_mib = sat_add_i64(total_free_mib, g.vram_free_mib);
            }
        }
        if (any_free_known && total_free_mib < ev.vram_need_mib) {
            res.warnings.push_back("currently free GPU VRAM (" + std::to_string(total_free_mib) +
                                   " MiB) is below planned VRAM (" + std::to_string(ev.vram_need_mib) +
                                   " MiB); stop other GPU workloads before launching");
        }
    }

    // 5. Compute recommended_context & recommended_parallel.
    if (res.fits) {
        res.recommended_context  = std::min(req.context, effective_max_context);
        res.recommended_parallel = req.parallel;
    } else {
        static const std::array<int64_t, 12> kCtxTiers = {
            1048576, 786432, 524288, 262144, 131072, 65536, 32768, 16384, 8192, 4096, 2048, 1024
        };
        bool found = false;
        for (int p = req.parallel; p >= 1 && !found; --p) {
            // Try requested context (clamped to effective_max_context) first, then descending tiers.
            const int64_t cap_ctx = std::min(req.context, effective_max_context);
            std::vector<int64_t> candidates;
            candidates.push_back(cap_ctx);
            for (int64_t tier : kCtxTiers) {
                if (tier < cap_ctx) candidates.push_back(tier);
            }
            for (int64_t c : candidates) {
                const PlacementEval trial =
                    evaluate_placement(*prof, hw, weights_mib, c, p, kv_bpe, req.preferred_mode, extra_draft_layers);
                if (trial.fits) {
                    res.recommended_context  = c;
                    res.recommended_parallel = p;
                    found                    = true;
                    break;
                }
            }
        }
        if (!found) {
            res.recommended_context  = std::min<int64_t>(req.context, 4096);
            res.recommended_parallel = 1;
            res.warnings.push_back("hardware cannot fit model even at minimum context/parallel; reduce quant size or add memory");
        }
    }

    if (req.prefill_chunk > 512 && res.vram_usable_mib > 0) {
        // Explicit --prefill-chunk activation scratch scales linearly with chunk size (#2279).
        const int64_t extra_chunk_mib =
            static_cast<int64_t>(std::ceil(static_cast<double>(req.prefill_chunk - 512) * 0.75 *
                                           static_cast<double>(std::max(1, req.parallel))));
        if (res.fits && (res.vram_need_mib + extra_chunk_mib > res.vram_usable_mib)) {
            res.fits  = false;
            res.error = maya::exec::v1245::format_hy4_chunk_vram_error(
                req.prefill_chunk, true, req.context, std::max(512, req.prefill_chunk / 2));
        } else if (!res.fits && res.error.empty()) {
            res.error = maya::exec::v1245::format_hy4_chunk_vram_error(req.prefill_chunk, false, req.context);
        }
    }

    return res;
}

std::string fit_plan_to_json(const FitPlanResult &r) {
    std::ostringstream os;
    os << "{\n";
    os << "  \"schema\": " << r.schema << ",\n";
    os << "  \"model_id\": ";
    json_escape(os, r.model_id);
    os << ",\n";
    if (!r.display_name.empty()) {
        os << "  \"display_name\": ";
        json_escape(os, r.display_name);
        os << ",\n";
    }
    os << "  \"in_scope\": " << (r.in_scope ? "true" : "false") << ",\n";
    os << "  \"fits\": " << (r.fits ? "true" : "false") << ",\n";
    os << "  \"topology\": ";
    json_escape(os, r.topology);
    os << ",\n";
    if (!r.topology_summary.empty()) {
        os << "  \"topology_summary\": ";
        json_escape(os, r.topology_summary);
        os << ",\n";
    }
    os << "  \"context\": " << r.context << ",\n";
    os << "  \"parallel\": " << r.parallel << ",\n";
    os << "  \"kv_format\": ";
    json_escape(os, r.kv_format);
    os << ",\n";
    os << "  \"trunk_kv_format\": ";
    json_escape(os, r.trunk_kv_format.empty() ? r.kv_format : r.trunk_kv_format);
    os << ",\n";
    os << "  \"draft_kv_active\": " << (r.draft_kv_active ? "true" : "false") << ",\n";
    os << "  \"draft_kv_format\": ";
    json_escape(os, r.draft_kv_format.empty() ? std::string("none") : r.draft_kv_format);
    os << ",\n";
    os << "  \"kv_row_bytes\": " << r.kv_row_bytes << ",\n";
    os << "  \"draft_kv_row_bytes\": " << r.draft_kv_row_bytes << ",\n";
    os << "  \"weights_mib\": " << r.weights_mib << ",\n";
    os << "  \"kv_mib\": " << r.kv_mib << ",\n";
    os << "  \"draft_kv_mib\": " << r.draft_kv_mib << ",\n";
    os << "  \"vram_need_mib\": " << r.vram_need_mib << ",\n";
    os << "  \"vram_usable_mib\": " << r.vram_usable_mib << ",\n";
    os << "  \"ram_need_mib\": " << r.ram_need_mib << ",\n";
    os << "  \"ram_available_mib\": " << r.ram_available_mib << ",\n";
    os << "  \"kv_streaming\": " << (r.kv_streaming ? "true" : "false") << ",\n";
    os << "  \"kv_streaming_ram_mib\": " << r.kv_streaming_ram_mib << ",\n";
    os << "  \"recommended_context\": " << r.recommended_context << ",\n";
    os << "  \"recommended_parallel\": " << r.recommended_parallel << ",\n";
    os << "  \"gpu_count\": " << r.gpu_count << ",\n";
    os << "  \"device_ledger\": [";
    for (size_t i = 0; i < r.device_ledger.size(); ++i) {
        const auto &d = r.device_ledger[i];
        if (i > 0) os << ",";
        os << "\n    {\n";
        os << "      \"device_index\": " << d.device_index << ",\n";
        os << "      \"role\": ";
        json_escape(os, d.role);
        os << ",\n";
        os << "      \"usable_mib\": " << d.usable_mib << ",\n";
        os << "      \"planned_weights_mib\": " << d.planned_weights_mib << ",\n";
        os << "      \"planned_kv_mib\": " << d.planned_kv_mib << ",\n";
        os << "      \"planned_state_mib\": " << d.planned_state_mib << ",\n";
        os << "      \"planned_scratch_mib\": " << d.planned_scratch_mib << ",\n";
        os << "      \"planned_vision_mib\": " << d.planned_vision_mib << ",\n";
        os << "      \"planned_total_mib\": " << d.planned_total_mib << ",\n";
        os << "      \"allocated_mib\": " << bytes_to_mib_ceil(d.allocated_bytes) << ",\n";
        os << "      \"peak_allocated_mib\": " << bytes_to_mib_ceil(d.peak_allocated_bytes) << ",\n";
        os << "      \"excess_free_bytes\": " << d.excess_free_bytes << ",\n";
        os << "      \"budget_known\": " << (d.budget_known ? "true" : "false") << ",\n";
        os << "      \"plan_overflow\": " << (d.plan_overflow ? "true" : "false") << ",\n";
        os << "      \"oversubscribed\": " << (d.oversubscribed ? "true" : "false") << "\n";
        os << "    }";
    }
    if (!r.device_ledger.empty()) os << "\n  ";
    os << "],\n";
    os << "  \"warnings\": [";
    for (size_t i = 0; i < r.warnings.size(); ++i) {
        if (i > 0) os << ", ";
        json_escape(os, r.warnings[i]);
    }
    os << "],\n";
    os << "  \"error\": ";
    if (r.error.empty()) {
        os << "null\n";
    } else {
        json_escape(os, r.error);
        os << "\n";
    }
    os << "}\n";
    return os.str();
}

std::string fit_plan_to_text(const FitPlanResult &r) {
    std::ostringstream os;
    if (!r.error.empty()) {
        os << "maya-core plan error (" << r.model_id << "): " << r.error << "\n";
        return os.str();
    }
    os << "maya-core fit plan: " << r.model_id;
    if (!r.display_name.empty()) os << " (" << r.display_name << ")";
    os << "\n";
    os << "  in_scope: " << (r.in_scope ? "true" : "false") << ", fits: " << (r.fits ? "true" : "false") << "\n";
    os << "  topology: " << r.topology
       << (r.topology_summary.empty() ? "" : (" [" + r.topology_summary + "]")) << "\n";
    os << "  request: context=" << r.context << ", parallel=" << r.parallel << ", kv=" << r.kv_format
       << " (trunk=" << (r.trunk_kv_format.empty() ? r.kv_format : r.trunk_kv_format)
       << " " << r.kv_row_bytes << " B/layer/row, draft="
       << (r.draft_kv_active ? r.draft_kv_format : std::string("none"))
       << " " << r.draft_kv_row_bytes << " B/layer/row)\n";
    os << "  vram: need=" << r.vram_need_mib << " MiB, usable=" << r.vram_usable_mib << " MiB\n";
    os << "  ram: need=" << r.ram_need_mib << " MiB, available=" << r.ram_available_mib << " MiB\n";
    os << "  kv_streaming: " << (r.kv_streaming ? "true" : "false")
       << (r.kv_streaming ? (" (" + std::to_string(r.kv_streaming_ram_mib) + " MiB in host RAM)") : "") << "\n";
    os << "  recommended: context=" << r.recommended_context << ", parallel=" << r.recommended_parallel << "\n";
    for (const auto &d : r.device_ledger) {
        os << "  device[" << d.device_index << "] (" << d.role << "): planned=" << d.planned_total_mib
           << " MiB (w=" << d.planned_weights_mib << ", kv=" << d.planned_kv_mib
           << ", st=" << d.planned_state_mib << ", scr=" << d.planned_scratch_mib
           << ", vis=" << d.planned_vision_mib << ") / usable=" << d.usable_mib << " MiB"
           << (d.oversubscribed ? " [OVERSUBSCRIBED]" : "") << "\n";
    }
    for (const auto &w : r.warnings) {
        os << "  warning: " << w << "\n";
    }
    return os.str();
}

bool validate_fit_plan_cli_domains(bool context_given,
                                   int64_t context,
                                   bool parallel_given,
                                   int64_t parallel,
                                   bool model_bytes_given,
                                   int64_t model_bytes,
                                   const std::string &kv_format,
                                   std::string &err_out) {
    err_out.clear();
    if (context_given && context <= 0) {
        err_out = "invalid context: must be > 0 (got " + std::to_string(context) + ")";
        return false;
    }
    if (parallel_given && (parallel <= 0 || parallel > kMaxParallel)) {
        err_out = "invalid parallel: must be in 1.." + std::to_string(kMaxParallel) + " (got " +
                  std::to_string(parallel) + ")";
        return false;
    }
    if (model_bytes_given && model_bytes < 0) {
        err_out = "invalid model_bytes: must be >= 0 (got " + std::to_string(model_bytes) + ")";
        return false;
    }
    if (!kv_format.empty()) {
        std::string canonical;
        double kv_bpe = 0.0;
        if (!parse_kv_format_bytes(kv_format, "", "f16", canonical, kv_bpe)) {
            err_out = "unsupported kv format '" + kv_format +
                      "' (expected f16, q8, fp4, seal4, f32, k8v4, kvarn2..kvarn8, or auto)";
            return false;
        }
    }
    return true;
}

std::string device_memory_ledger_to_json(const DeviceMemoryLedger &ledger) {
    std::ostringstream os;
    os << "{\n";
    os << "  \"schema\": 1,\n";
    os << "  \"any_oversubscribed\": " << (ledger.any_oversubscribed() ? "true" : "false") << ",\n";
    os << "  \"total_usable_bytes\": " << ledger.total_usable_bytes() << ",\n";
    os << "  \"total_planned_bytes\": " << ledger.total_planned_bytes() << ",\n";
    os << "  \"total_allocated_bytes\": " << ledger.total_allocated_bytes() << ",\n";
    os << "  \"total_peak_allocated_bytes\": " << ledger.total_peak_allocated_bytes() << ",\n";
    os << "  \"missing_free_count\": " << ledger.missing_free_count << ",\n";
    os << "  \"missing_free_bytes\": " << ledger.missing_free_bytes << ",\n";
    os << "  \"devices\": [";
    for (size_t i = 0; i < ledger.devices.size(); ++i) {
        const auto &d = ledger.devices[i];
        if (i > 0) os << ",";
        os << "\n    {\n";
        os << "      \"device_index\": " << d.device_index << ",\n";
        os << "      \"role\": ";
        json_escape(os, d.role);
        os << ",\n";
        os << "      \"usable_bytes\": " << d.usable_bytes << ",\n";
        os << "      \"budget_known\": " << (d.budget_known ? "true" : "false") << ",\n";
        os << "      \"plan_overflow\": " << (d.plan_overflow ? "true" : "false") << ",\n";
        os << "      \"planned_total_bytes\": " << d.planned_total_bytes << ",\n";
        os << "      \"live_weights_bytes\": " << d.live_weights_bytes << ",\n";
        os << "      \"live_kv_bytes\": " << d.live_kv_bytes << ",\n";
        os << "      \"live_state_bytes\": " << d.live_state_bytes << ",\n";
        os << "      \"live_scratch_bytes\": " << d.live_scratch_bytes << ",\n";
        os << "      \"live_vision_bytes\": " << d.live_vision_bytes << ",\n";
        os << "      \"live_total_bytes\": " << d.live_total_bytes << ",\n";
        os << "      \"allocated_bytes\": " << d.allocated_bytes << ",\n";
        os << "      \"peak_allocated_bytes\": " << d.peak_allocated_bytes << ",\n";
        os << "      \"excess_free_bytes\": " << d.excess_free_bytes << ",\n";
        os << "      \"oversubscribed\": " << (d.oversubscribed ? "true" : "false") << "\n";
        os << "    }";
    }
    if (!ledger.devices.empty()) os << "\n  ";
    os << "]\n}\n";
    return os.str();
}

}  // namespace maya::exec
