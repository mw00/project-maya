// Project Maya - nemochonk
//
// Unified-memory (APU / UMA) memory budgeting and anti-double-counting helpers.
// Pure C++ (no CUDA/HIP dependency) so every PC layout can be unit-tested directly.

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace nc {

// OS headroom kept free in system RAM on a unified-memory APU:
// max(8 GiB, 10% of RAM), or override_gib when >= 0.
inline uint64_t uma_headroom_bytes(uint64_t ram_total, double override_gib = -1.0) {
    if (override_gib >= 0.0) {
        return static_cast<uint64_t>(override_gib * 1073741824.0);
    }
    if (ram_total == 0 || ram_total == ~uint64_t{0}) {
        return uint64_t{8} << 30;
    }
    return std::max<uint64_t>(uint64_t{8} << 30, ram_total / 10);
}

// Cap an integrated GPU's driver-reported free memory using dedicated carve-out + (MemAvailable - headroom).
// - Small carve-out + large GTT (e.g. 0.5 GiB carve-out + 189 GiB GTT): caps GTT to MemAvailable - headroom.
// - Large BIOS carve-out (e.g. 96 GiB carve-out + 32 GiB RAM): keeps the full free carve-out intact.
// - Unknown sysfs (vram_known == false): returns driver_free unchanged.
inline uint64_t uma_cap_free_dedicated(uint64_t driver_free, uint64_t mem_available, uint64_t headroom,
                                       bool vram_known, uint64_t vram_total, uint64_t vram_used) {
    if (!vram_known || mem_available == ~uint64_t{0}) {
        return driver_free;
    }
    const uint64_t dedicated_free = vram_total > vram_used ? vram_total - vram_used : 0;
    const uint64_t room           = mem_available > headroom ? mem_available - headroom : 0;
    return std::min(driver_free, dedicated_free + room);
}

// True when an APU's graphics memory is mostly shared system RAM (small carve-out, rest GTT)
// rather than a large dedicated BIOS carve-out.
inline bool uma_mostly_shared(bool vram_known, uint64_t vram_total, uint64_t driver_total) {
    return vram_known && driver_total > 0 && vram_total * 2 < driver_total;
}

struct uma_dev_mem {
    bool     integrated              = false;
    bool     vram_known              = false;  // true when dedicated carve-out sysfs was read
    bool     assume_shared_if_unknown = false; // Linux integrated GPU without sysfs still shares host RAM
    uint64_t driver_free             = 0;
    uint64_t driver_total            = 0;
    uint64_t vram_total              = 0;
    uint64_t vram_used               = 0;
};

struct uma_dev_plan {
    uint64_t effective_free = 0;
    uint64_t dedicated_free = 0;
    bool     integrated     = false;
    bool     shares_ram     = false;
};

inline uma_dev_plan uma_plan_device(const uma_dev_mem & dev, uint64_t ram_total, uint64_t ram_avail,
                                    double headroom_override_gib = -1.0, bool cap_enabled = true) {
    uma_dev_plan p;
    p.integrated = dev.integrated;
    if (!dev.integrated) {
        p.effective_free = dev.driver_free;
        p.dedicated_free = dev.driver_free;
        p.shares_ram     = false;
        return p;
    }
    const uint64_t headroom = uma_headroom_bytes(ram_total, headroom_override_gib);
    p.dedicated_free        = (dev.vram_known && dev.vram_total > dev.vram_used) ? (dev.vram_total - dev.vram_used) : 0;
    p.shares_ram            = dev.vram_known ? uma_mostly_shared(true, dev.vram_total, dev.driver_total)
                                             : dev.assume_shared_if_unknown;
    if (cap_enabled && dev.vram_known) {
        p.effective_free =
            uma_cap_free_dedicated(dev.driver_free, ram_avail, headroom, true, dev.vram_total, dev.vram_used);
    } else if (cap_enabled && !dev.vram_known && dev.assume_shared_if_unknown && ram_avail != ~uint64_t{0}) {
        const uint64_t room = ram_avail > headroom ? ram_avail - headroom : 0;
        p.effective_free    = std::min(dev.driver_free, room);
    } else {
        p.effective_free = dev.driver_free;
    }
    return p;
}

// Compute the host RAM budget for offloaded experts without double-counting shared APU memory.
// - Explicit user_ram_gb >= 0 always wins.
// - Pure discrete boxes keep the classic formula: ram_avail - max(4 GiB, ram_avail / 5).
// - Boxes with any shared integrated GPU subtract every integrated GPU's planned shared-RAM footprint
//   (planned_bytes[d] - dedicated_free[d], clamped >= 0) from (ram_avail - headroom).
inline uint64_t uma_host_ram_budget(uint64_t ram_total, uint64_t ram_avail,
                                    const std::vector<uma_dev_plan> & plans,
                                    const std::vector<uint64_t> &     planned_bytes,
                                    int64_t user_ram_gb = -1, double headroom_override_gib = -1.0) {
    if (user_ram_gb >= 0) {
        return static_cast<uint64_t>(user_ram_gb) << 30;
    }
    if (ram_avail == ~uint64_t{0}) {
        return 0;
    }
    bool any_shared = false;
    uint64_t shared_planned = 0;
    const size_t n = std::min(plans.size(), planned_bytes.size());
    for (size_t i = 0; i < n; ++i) {
        if (!plans[i].integrated || !plans[i].shares_ram) {
            continue;
        }
        any_shared = true;
        const uint64_t dev_shared =
            planned_bytes[i] > plans[i].dedicated_free ? (planned_bytes[i] - plans[i].dedicated_free) : 0;
        shared_planned += dev_shared;
    }
    if (!any_shared) {
        const uint64_t os_reserve = std::max<uint64_t>(uint64_t{4} << 30, ram_avail / 5);
        return ram_avail > os_reserve ? (ram_avail - os_reserve) : 0;
    }
    const uint64_t headroom = uma_headroom_bytes(ram_total, headroom_override_gib);
    const uint64_t ram_pool = ram_avail > headroom ? (ram_avail - headroom) : 0;
    return ram_pool > shared_planned ? (ram_pool - shared_planned) : 0;
}

// True when the CPU-MoE kernels support a MoE layer's dimensions (L, Fx) for the given quant class.
// Mirrors the runtime CPU-MoE branch in nc_gpu_backend.cu so RAM budgeting and allocation stay in sync.
inline bool cpu_moe_dims_supported(int64_t L, int64_t Fx, bool layer_iq) {
    if (L <= 0 || Fx <= 0) {
        return false;
    }
    return layer_iq ? ((L % 256 == 0) && (Fx % 256 == 0))
                    : ((L % 32 == 0) && (Fx % 32 == 0));
}

// Apply OS/driver host-memory caps to an automatic RAM expert budget.
// - Explicit user_ram_gb >= 0 bypasses automatic caps (user override wins).
// - When any MoE layer's RAM experts use pinned host memory (cudaHostAlloc / hipHostMalloc),
//   cap by pin_limit_bytes (e.g. half of physical RAM on Windows HIP, TTM pages_limit on Linux HIP).
// - When every MoE layer's RAM experts use plain unpinned memory (CPU-MoE _aligned_malloc / posix_memalign),
//   skip pin_limit_bytes so experts that fit in free RAM do not spill to SSD; still respect
//   commit_limit_bytes (e.g. Windows available commit headroom) so we do not exhaust OS commit space.
inline uint64_t apply_host_ram_caps(uint64_t ram_budget, int64_t user_ram_gb,
                                    bool ram_experts_unpinned, uint64_t pin_limit_bytes,
                                    uint64_t commit_limit_bytes = ~uint64_t{0}) {
    if (user_ram_gb >= 0) {
        return ram_budget;
    }
    if (!ram_experts_unpinned) {
        ram_budget = std::min(ram_budget, pin_limit_bytes);
    }
    return std::min(ram_budget, commit_limit_bytes);
}

}  // namespace nc
