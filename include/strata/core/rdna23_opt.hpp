// include/strata/core/rdna23_opt.hpp - Phase 1 opt-in optimization guard & helpers for RDNA3 (RX 7900 XT gfx1100)
// and RDNA2 (RX 6700 XT gfx1031) + Zen 5 AVX-512 host.
//
// Master switch: STRATA_RDNA23=1 (OFF by default: when unset or "0", every engine path runs identically to upstream).
// Exact switch : STRATA_RDNA23_EXACT=1 (the RDNA23 paths whose kernels compute the switch-off bits; the lossy FAST-only paths stay off).  Not bit for bit
//                the switch-off path end to end: the strata CPU prefill share takes the C expf where the GPU expert takes __expf, and its other
//                defaults (FUSE_HITS, ONE_TOKEN_COMMIT, QFUSE_HC, I8_DEFER, GU_NT512, PF_SHARE_OWN, KQ_SPLIT, tile 8) are claimed exact, not gated, so
//                EXACT means the same greedy answers and golden top-1 / KL inside the band (docs/AMD_HIP.md lists what differs).
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if (defined(STRATA_USE_HIP) || defined(__HIPCC__)) && !defined(STRATA_HIP_GFX906)
#include <cuda_runtime.h>
#endif

namespace strata::core {

enum class Rdna23Card : uint8_t {
    None = 0,
    Rx7900Xt = 1,
    Rx6700Xt = 2,
};

struct Rdna23Props {
    int integrated = 0;
    int warpSize = 0;
    const char* gcnArchName = "";
    int multiProcessorCount = 0;
    uint64_t totalGlobalMem = 0;
    const char* name = "";
    uint16_t pci_device_id = 0;
};

inline bool rdna23_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RDNA23");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

inline bool rdna23_exact() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RDNA23_EXACT");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// Host-side CPU optimization gate: enabled by default when STRATA_RDNA23=1 so standalone CPU kernels & parity
// tests exercise the Zen 5 AVX-512 path; cleared by the engine if the selected primary GPU is refused.
inline std::atomic<bool>& rdna23_cpu_gate() noexcept {
    static std::atomic<bool> gate{true};
    return gate;
}

inline bool rdna23_cpu_active() noexcept {
    return rdna23_enabled() && rdna23_cpu_gate().load(std::memory_order_acquire);
}

// The runtime reports no model name (an empty or the generic "AMD Radeon" / "AMD Radeon Graphics" name): only then does the PCI device ID stand
// in for it, as q4lite's guard does (q4_rdna23.cu).  0x73DF is also the RX 6750 XT and the RX 6800M / 6850M XT, 0x744C also the 7900 XTX / GRE:
// a card that names itself is taken by its name alone.
inline bool rdna23_generic_name(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') return true;
    return std::strcmp(name, "AMD Radeon") == 0 || std::strcmp(name, "AMD Radeon Graphics") == 0;
}

inline Rdna23Card rdna23_match_props(const Rdna23Props& p) noexcept {
    if (p.integrated != 0 || p.warpSize != 32 || p.gcnArchName == nullptr) return Rdna23Card::None;

    auto arch_eq = [](const char* arch, const char* want) noexcept {
        const size_t n = std::strlen(want);
        return std::strncmp(arch, want, n) == 0 && (arch[n] == '\0' || arch[n] == ':');
    };

    if (arch_eq(p.gcnArchName, "gfx1100") &&
        (p.multiProcessorCount == 42 || p.multiProcessorCount == 84) &&
        p.totalGlobalMem >= (18ull << 30) && p.totalGlobalMem <= (22ull << 30)) {
        const bool name_ok = p.name != nullptr &&
                             std::strstr(p.name, "7900 XT") != nullptr &&
                             std::strstr(p.name, "7900 XTX") == nullptr;
        if (name_ok || (rdna23_generic_name(p.name) && p.pci_device_id == 0x744cu)) return Rdna23Card::Rx7900Xt;
    }

    if (arch_eq(p.gcnArchName, "gfx1031") &&
        (p.multiProcessorCount == 20 || p.multiProcessorCount == 40) &&
        p.totalGlobalMem >= (10ull << 30) && p.totalGlobalMem <= (14ull << 30)) {
        const bool name_ok = p.name != nullptr && std::strstr(p.name, "6700 XT") != nullptr;
        if (name_ok || (rdna23_generic_name(p.name) && p.pci_device_id == 0x73dfu)) return Rdna23Card::Rx6700Xt;
    }

    return Rdna23Card::None;
}

inline const char* rdna23_card_name(Rdna23Card c) noexcept {
    switch (c) {
        case Rdna23Card::Rx7900Xt: return "AMD Radeon RX 7900 XT (gfx1100)";
        case Rdna23Card::Rx6700Xt: return "AMD Radeon RX 6700 XT (gfx1031)";
        default: return "unsupported";
    }
}

#if (defined(STRATA_USE_HIP) || defined(__HIPCC__)) && !defined(STRATA_HIP_GFX906)

inline uint16_t rdna23_read_pci_id(int dev) noexcept {
#if defined(__linux__)
    char bdf[64] = {};
    if (cudaDeviceGetPCIBusId(bdf, (int) sizeof(bdf), dev) != cudaSuccess || bdf[0] == '\0') {
        (void) cudaGetLastError();
        return 0;
    }
    for (int i = 0; i < (int) sizeof(bdf) && bdf[i] != '\0'; ++i) {
        if (bdf[i] >= 'A' && bdf[i] <= 'Z') bdf[i] = (char) (bdf[i] - 'A' + 'a');
    }
    char path[128] = {};
    std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/device", bdf);
    if (FILE* f = std::fopen(path, "r")) {
        char buf[32] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        if (n > 0) {
            unsigned long v = std::strtoul(buf, nullptr, 0);
            if (v <= 0xfffful) return (uint16_t) v;
        }
    }
#else
    (void) dev;
#endif
    return 0;
}

inline Rdna23Card rdna23_device_card(int dev) noexcept {
    if (!rdna23_enabled()) return Rdna23Card::None;
    constexpr int kMaxDevs = 64;
    static std::atomic<int> cached[kMaxDevs] = {};
    static std::atomic<bool> initialized[kMaxDevs] = {};
    static std::atomic<bool> refused_once[kMaxDevs] = {};
    if (dev < 0 || dev >= kMaxDevs) return Rdna23Card::None;
    if (initialized[dev].load(std::memory_order_acquire)) {
        return static_cast<Rdna23Card>(cached[dev].load(std::memory_order_relaxed));
    }

    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        if (!refused_once[dev].exchange(true, std::memory_order_acq_rel)) {
            std::fprintf(stderr,
                         "strata rdna23: STRATA_RDNA23=1 refused on device %d (could not read HIP device properties)\n",
                         dev);
        }
        return Rdna23Card::None;
    }

    Rdna23Props rp{};
    rp.integrated = p.integrated;
    rp.warpSize = p.warpSize;
    rp.gcnArchName = p.gcnArchName;
    rp.multiProcessorCount = p.multiProcessorCount;
    rp.totalGlobalMem = (uint64_t) p.totalGlobalMem;
    rp.name = p.name;
    rp.pci_device_id = rdna23_read_pci_id(dev);

    const Rdna23Card card = rdna23_match_props(rp);
    cached[dev].store((int) card, std::memory_order_relaxed);
    initialized[dev].store(true, std::memory_order_release);

    if (card == Rdna23Card::None && !refused_once[dev].exchange(true, std::memory_order_acq_rel)) {
        std::fprintf(stderr,
                     "strata rdna23: STRATA_RDNA23=1 refused on device %d "
                     "(name='%s' arch='%s' warp=%d mp=%d vram=%.2f GiB int=%d pci=0x%04x); "
                     "only RX 7900 XT (gfx1100) and RX 6700 XT (gfx1031) are supported\n",
                     dev, p.name, p.gcnArchName, p.warpSize, p.multiProcessorCount,
                     (double) p.totalGlobalMem / (double) (1ull << 30), p.integrated, (unsigned) rp.pci_device_id);
    }
    return card;
}

inline int rdna23_current_device() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return dev;
}

inline Rdna23Card rdna23_active_card() noexcept {
    if (!rdna23_enabled()) return Rdna23Card::None;
    return rdna23_device_card(rdna23_current_device());
}

inline bool rdna23_active_for(int dev) noexcept {
    return rdna23_enabled() && rdna23_device_card(dev) != Rdna23Card::None;
}

inline bool rdna23_active() noexcept { return rdna23_active_card() != Rdna23Card::None; }
inline bool rdna23_rx7900xt() noexcept { return rdna23_active_card() == Rdna23Card::Rx7900Xt; }
inline bool rdna23_rx6700xt() noexcept { return rdna23_active_card() == Rdna23Card::Rx6700Xt; }

inline void rdna23_warn_non_amd(int) noexcept {}

#else

inline Rdna23Card rdna23_device_card(int dev) noexcept {
    if (!rdna23_enabled()) return Rdna23Card::None;
    static std::atomic<bool> refused_once{false};
    if (!refused_once.exchange(true, std::memory_order_acq_rel)) {
        std::fprintf(stderr,
                     "strata rdna23: STRATA_RDNA23=1 refused on device %d (requires non-gfx906 AMD HIP build with RX 7900 XT or RX 6700 XT)\n",
                     dev);
    }
    return Rdna23Card::None;
}

inline Rdna23Card rdna23_active_card() noexcept { return Rdna23Card::None; }
inline bool rdna23_active_for(int) noexcept { return false; }
inline bool rdna23_active() noexcept { return false; }
inline bool rdna23_rx7900xt() noexcept { return false; }
inline bool rdna23_rx6700xt() noexcept { return false; }

inline void rdna23_warn_non_amd(int dev) noexcept { (void) rdna23_device_card(dev); }

#endif

} // namespace strata::core
