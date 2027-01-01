// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
// Spec: docs/maya-core/spec/backend-table.md
//
// q4_gpu_caps.h - device-neutral hardware capability and scaling switch summary shared by host scheduling
// (q4_dev.h, q4_dev_backend.cpp, q4_dev_forward.cpp), CUDA/HIP launchers (gpu/q4_gpu.h, gpu/q4g_*.cu), and SYCL
// launchers (sycl/q4s_*.cpp). Host-only C++17 with no vendor headers.
//
// Shared environment switches:
//   MAYA_Q4_GPU_N_SM_OVERRIDE=<N>     test-only override of effective unit count (SMs / CUs / Xe-cores)
//   MAYA_Q4_GPU_SCALE=auto|off|on     adaptive launch sizing from the device's unit count (default: auto = active
//                                     above 80 units only, so GPUs <= 80 units keep the fixed sizes; off = fixed
//                                     sizes on every GPU; on = adaptive sizing on any GPU)
//   MAYA_Q4_GPU_KERNELS2=auto|off|on  enable rebuilt shared kernels (default: auto = on for FITQ, off for GGUF)
//   MAYA_Q4_GPU_DENSE8=auto|off|on    enable 8-bit group-128 dense weights (default: auto = on for FITQ, off for GGUF,
//                                     never active under --repeatable)

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

enum class q4_gpu_scale_mode : int {
    off       = 0,
    auto_mode = 1,
    on        = 2,
};

inline const char * q4_gpu_scale_mode_name(q4_gpu_scale_mode m) {
    switch (m) {
        case q4_gpu_scale_mode::off:       return "off";
        case q4_gpu_scale_mode::auto_mode: return "auto";
        case q4_gpu_scale_mode::on:        return "on";
    }
    return "off";
}

// Reads MAYA_Q4_GPU_SCALE (auto | off | on). Default (unset or empty) is auto: adaptive sizing above 80 units,
// fixed sizes at 80 units or below. Any other value that is not auto / on / 1 selects off, the fixed sizes.
inline q4_gpu_scale_mode q4_gpu_scale_env() {
    const char * e = std::getenv("MAYA_Q4_GPU_SCALE");
    if (e == nullptr || *e == '\0' || std::strcmp(e, "auto") == 0) {
        return q4_gpu_scale_mode::auto_mode;
    }
    if (std::strcmp(e, "on") == 0 || std::strcmp(e, "1") == 0) {
        return q4_gpu_scale_mode::on;
    }
    return q4_gpu_scale_mode::off;
}

// Reads MAYA_Q4_GPU_N_SM_OVERRIDE=<N> (test-only unit-count override). Returns 0 when unset or invalid.
inline int q4_gpu_n_sm_override_env() {
    const char * e = std::getenv("MAYA_Q4_GPU_N_SM_OVERRIDE");
    if (e == nullptr || *e == '\0') {
        return 0;
    }
    const int v = std::atoi(e);
    if (v <= 0) {
        return 0;
    }
    return v > 4096 ? 4096 : v;
}

// Reads MAYA_Q4_FITQ_TC_MIN_T=<N> (optional override for FITQ dense matrix-unit cross-over T). Returns 0 when unset.
inline int q4_fitq_tc_min_t_env() {
    const char * e = std::getenv("MAYA_Q4_FITQ_TC_MIN_T");
    if (e == nullptr || *e == '\0') {
        return 0;
    }
    const int v = std::atoi(e);
    return v > 0 ? v : 0;
}

// Reads MAYA_Q4_GPU_KERNELS2 (auto | off | on). Default is auto (= on for FITQ models, off for GGUF models so
// GGUF stays bit-identical to v1.2.8). Reuses q4_gpu_scale_mode for off/auto/on.
inline q4_gpu_scale_mode q4_gpu_kernels2_env() {
    const char * e = std::getenv("MAYA_Q4_GPU_KERNELS2");
    if (e == nullptr || *e == '\0' || std::strcmp(e, "auto") == 0) {
        return q4_gpu_scale_mode::auto_mode;
    }
    if (std::strcmp(e, "off") == 0 || std::strcmp(e, "0") == 0) {
        return q4_gpu_scale_mode::off;
    }
    if (std::strcmp(e, "on") == 0 || std::strcmp(e, "1") == 0) {
        return q4_gpu_scale_mode::on;
    }
    return q4_gpu_scale_mode::auto_mode;
}

inline bool q4_gpu_kernels2_active(q4_gpu_scale_mode mode, bool is_fitq, bool repeatable) {
    (void) is_fitq;
    if (repeatable || mode == q4_gpu_scale_mode::off) {
        return false;
    }
    return true;
}

// Reads MAYA_Q4_GPU_DENSE8 (auto | off | on). Default is auto (= on for FITQ models, off for GGUF models,
// never active under --repeatable). Reuses q4_gpu_scale_mode for off/auto/on.
inline q4_gpu_scale_mode q4_gpu_dense8_env() {
    const char * e = std::getenv("MAYA_Q4_GPU_DENSE8");
    if (e == nullptr || *e == '\0' || std::strcmp(e, "auto") == 0) {
        return q4_gpu_scale_mode::auto_mode;
    }
    if (std::strcmp(e, "off") == 0 || std::strcmp(e, "0") == 0) {
        return q4_gpu_scale_mode::off;
    }
    if (std::strcmp(e, "on") == 0 || std::strcmp(e, "1") == 0) {
        return q4_gpu_scale_mode::on;
    }
    return q4_gpu_scale_mode::auto_mode;
}

inline bool q4_gpu_dense8_active(q4_gpu_scale_mode mode, bool is_fitq, bool repeatable) {
    if (repeatable || mode == q4_gpu_scale_mode::off) {
        return false;
    }
    if (mode == q4_gpu_scale_mode::on) {
        return true;
    }
    return is_fitq;
}

// Reads MAYA_Q4_GPU_DRAFT_VOCAB: unset / "auto" -> -1 (adaptive prefix when kernels2 active),
// "0" / "off" -> 0 (disabled, always full n_vocab), positive N -> explicit prefix length.
inline int32_t q4_gpu_draft_vocab_env() {
    const char * e = std::getenv("MAYA_Q4_GPU_DRAFT_VOCAB");
    if (e == nullptr || *e == '\0' || std::strcmp(e, "auto") == 0) {
        return -1;
    }
    if (std::strcmp(e, "off") == 0 || std::strcmp(e, "0") == 0) {
        return 0;
    }
    const int v = std::atoi(e);
    return v > 0 ? (int32_t) v : 0;
}

struct q4_gpu_caps {
    int               n_cu              = 0;      // effective compute units (SMs / CUs / Xe-cores; after MAYA_Q4_GPU_N_SM_OVERRIDE)
    int               hw_n_cu           = 0;      // real hardware compute units (SMs / CUs / Xe-cores)
    int               hw_n_wgp          = 0;      // HIP RDNA dual-CU WGP count in WGP mode (0 on CUDA, CDNA, SYCL, or CU-mode RDNA)
    int               hw_n_sub_units    = 0;      // raw sub-units before grouping (SYCL EUs/XVEs; 0 when 1:1 with hw_n_cu)
    int               lanes_per_cu      = 0;      // FP32 SIMD lanes per unit (64 on Volta/Turing/A100/AMD-CU; 128 on Ampere86+/Ada/Hopper/Blackwell/Xe)
    int               warp              = 32;     // sub-group / warp width (16, 32, or 64)
    int               cc                = 0;      // CUDA compute capability major * 10 + minor (e.g. 70, 86, 120); 0 off CUDA
    int               cc_major          = 0;      // CUDA compute capability major; 0 off CUDA
    int               cc_minor          = 0;      // CUDA compute capability minor; 0 off CUDA
    size_t            smem_per_block    = 0;      // default per-block shared memory / LDS, bytes
    size_t            smem_per_sm       = 0;      // max shared memory per SM / CU / Xe-core, bytes
    size_t            smem_optin        = 0;      // max opt-in shared memory per work-group, bytes
    size_t            l2_bytes          = 0;      // L2 cache size, bytes (0 when unknown)
    size_t            llc_bytes         = 0;      // last-level on-chip cache (max of L2 and L3/MALL/Infinity Cache), bytes
    uint32_t          mem_bw_gbps       = 0;      // theoretical peak memory bandwidth in GB/s from bus width & clock (0 when unknown)
    bool              integrated        = false;  // true for unified/integrated APU (shares host RAM)
    bool              is_rdna_wmma      = false;  // true on AMD HIP RDNA 3/3.5/4 wave32 (gfx11xx/gfx12xx)
    bool              has_sm80_mma      = false;  // true on CUDA cc >= 80 with sm_80+ MMA support
    bool              has_hmma884       = false;  // probed per device: mma.sync.aligned.m8n8k4 available & built
    bool              has_hmma1688      = false;  // probed per device: mma.sync.aligned.m16n8k8 + ldmatrix available & built
    bool              fitq_cu_dec       = false;  // probed per device: CUDA FITQ slab128 decode entry valid
    bool              fitq_tc_f16       = false;  // probed per device: CUDA FITQ FP16 TC entry valid & SMEM fits
    bool              fitq_tc_f16_str72 = false;  // probed per device: CUDA FITQ FP16 TC STR=72 opt-in SMEM set ok
    int8_t            fitq_imma_state   = 0;      // FITQ IMMA per-device state: 0=n/a, 1=fallback, 2=on, 3=off, 4=force_unchecked
    int8_t            i8g128_imma_state = 0;      // T_I8G128 IMMA per-device state: 0=n/a, 1=fallback, 2=on, 3=off, 4=force_unchecked
    int8_t            sm75_tc_state     = 0;      // HMMA1688 TC per-device state: 0=n/a, 1=fallback, 2=on, 3=off, 4=force_unchecked
    int               fitq_tc_min_t     = 0;      // dense FITQ matrix-unit cross-over T (derived from caps or env)
    q4_gpu_scale_mode scale_mode        = q4_gpu_scale_mode::off;
    bool              scale_enabled     = false;  // true when adaptive scaling is active on this device

    bool n_cu_overridden() const { return hw_n_cu > 0 && n_cu != hw_n_cu; }

    // Effective unit count for adaptive scaling planners: returns n_cu when scaling is enabled, 0 when off
    // (0 keeps v1.2.6 fixed launch heuristics unchanged).
    int scale_n_cu() const { return scale_enabled ? n_cu : 0; }

    // True when high-unit (>80 CU/SM/Xe) scaling branches should activate on this device.
    bool high_cu() const { return scale_enabled && n_cu > 80; }

    // Workgroup-scheduling units for large-WG (NT=512, 16-wave) grid-fill decisions:
    //   CUDA: SMs (4 schedulers); HIP RDNA WGP mode: WGPs (4 SIMD32 schedulers = 2 CUs);
    //   HIP CDNA: CUs (4 SIMD16 schedulers); SYCL: Xe-cores (8 XVEs / 16 EUs).
    int sched_units() const {
        if (hw_n_wgp > 0 && hw_n_cu > 0) {
            return n_cu_overridden() ? (n_cu + 1) / 2 : hw_n_wgp;
        }
        return n_cu;
    }

    // Effective on-chip cache capacity for GEMM CTA swizzle and GDN MALL budgeting.
    size_t cache_bytes() const { return llc_bytes > 0u ? llc_bytes : l2_bytes; }

    // True when the device has a large on-chip L2/LLC (>= 16 MiB) that benefits from wider L2 CTA swizzling
    // regardless of SM/CU count (e.g. 36-SM sm_120 with 32 MiB L2, Ada/Hopper/Blackwell desktop GPUs).
    bool large_cache() const { return cache_bytes() >= (16ULL << 20); }

    // True when high-throughput sm_89+ (Ada/Hopper/Blackwell) or large-L2 sm_80+ Tensor Cores should unlock
    // adaptive TC thresholds and CTA tiling even when n_cu <= 80. Respects MAYA_Q4_GPU_SCALE=off.
    bool fast_tc_caps() const {
        if (scale_mode == q4_gpu_scale_mode::off) {
            return false;
        }
        return scale_enabled || cc >= 89 || (cc >= 80 && large_cache());
    }

    // Effective unit count for TC GEMM tile selection: returns n_cu when scaling is enabled or fast_tc_caps()
    // is active, 0 otherwise (keeping legacy <=80-SM Volta/Turing/low-L2 Ampere launch heuristics unchanged).
    int tc_tile_n_cu() const { return (scale_enabled || fast_tc_caps()) ? n_cu : 0; }

    // Recommended CUDA dense TC GEMM minimum token threshold (overridden by MAYA_Q4_GPU_TC_MIN_T).
    int32_t cuda_tc_min_t() const {
        if (cc == 70) {
            return 16;
        }
        return fast_tc_caps() ? 32 : 128;
    }

    // Recommended CUDA grouped MoE prefill TC minimum slot threshold (overridden by MAYA_Q4_GPU_PFTC_MIN_T).
    int32_t cuda_pftc_min_t() const {
        if (cc == 70) {
            return 64;
        }
        return (fast_tc_caps() || n_cu >= 80) ? 512 : 2048;
    }

    // Recommended CUDA threshold for the grouped MoE prefill GEMM path (moe_pf_grouped_mm, overridden by
    // MAYA_Q4_GPU_PFTC_MIN_T): from 64 slots (e.g. 7 tokens x top-10) the pf_tc kernel's narrow 16/32-column tiles
    // beat the scalar grouped fallback on Volta and Ampere+ Tensor Cores; Turing keeps cuda_pftc_min_t().
    int32_t cuda_moe_pftc_min_t() const {
        if (cc == 70 || cc >= 80) {
            return 64;
        }
        return cuda_pftc_min_t();
    }

    // Fast decode attention partial-slot count for a model with `nkv` KV heads per full-attention layer.
    // Each slot launches `nkv` work-groups per token, so one block of `base_slots` (64) launches `64 * nkv` WGs.
    // Below or at 80 units (or with scaling off): keeps `base_slots` (64). Above 80 units: scales in whole blocks
    // of `base_slots` (up to 4 blocks = 256 slots) only when `n_cu` exceeds the current grid by > 25%, avoiding
    // over-splitting on 82..132-unit GPUs where 128 WGs already saturate the card.
    int32_t attn_slots(int32_t nkv, int32_t base_slots = 64) const {
        if (!high_cu()) {
            return base_slots;
        }
        const int32_t eff_nkv   = nkv > 0 ? nkv : 1;
        const int32_t per_block = base_slots * eff_nkv;
        int32_t       blocks    = (n_cu + per_block - per_block / 4) / per_block;
        if (blocks < 1) {
            blocks = 1;
        } else if (blocks > 4) {
            blocks = 4;
        }
        return base_slots * blocks;
    }
};

// Resolves AMD HIP compute-unit and WGP counts from the ISA family and runtime/topology counts.
// RDNA (gfx10/gfx11/gfx12) runs in dual-CU WGP mode by default, where hipDeviceProp::multiProcessorCount reports
// WGPs (half of physical CUs). CDNA/GCN (gfx9) always reports active CUs (and must keep `rt_mp` so partitioned
// MI300X XCPs do not over-report full-package physical CUs). `phys_cu` is the physical CU count from KFD topology
// or hipDeviceAttributePhysicalMultiProcessorCount (0 when unavailable).
inline void q4_gpu_hip_resolve_units(const char * arch, int rt_mp, int phys_cu, int & out_cu, int & out_wgp) {
    out_cu  = rt_mp > 0 ? rt_mp : 0;
    out_wgp = 0;
    if (rt_mp <= 0 || arch == nullptr) {
        return;
    }
    const bool is_rdna = (std::strncmp(arch, "gfx10", 5) == 0) || (std::strncmp(arch, "gfx11", 5) == 0) ||
                         (std::strncmp(arch, "gfx12", 5) == 0);
    if (!is_rdna) {
        return;
    }
    if (phys_cu > 0 && phys_cu == rt_mp) {
        // Explicitly running in CU mode (1 CU per multiprocessor).
        out_cu  = rt_mp;
        out_wgp = 0;
        return;
    }
    if (phys_cu > 0 && phys_cu == 2 * rt_mp) {
        out_wgp = rt_mp;
        out_cu  = phys_cu;
        return;
    }
    // Fallback when physical CU count is unavailable (e.g. Windows HIP SDK): RDNA defaults to WGP mode (2 CUs/WGP).
    out_wgp = rt_mp;
    out_cu  = 2 * rt_mp;
}

// Normalizes hardware-probed fields and applies MAYA_Q4_GPU_N_SM_OVERRIDE and MAYA_Q4_GPU_SCALE.
inline q4_gpu_caps q4_gpu_caps_finalize(q4_gpu_caps c) {
    if (c.hw_n_cu <= 0) {
        c.hw_n_cu = c.n_cu;
    }
    const int ov = q4_gpu_n_sm_override_env();
    c.n_cu       = ov > 0 ? ov : c.hw_n_cu;
    if (c.cc > 0 && c.cc_major == 0) {
        c.cc_major = c.cc / 10;
        c.cc_minor = c.cc % 10;
    } else if (c.cc == 0 && c.cc_major > 0) {
        c.cc = c.cc_major * 10 + c.cc_minor;
    }
    if (c.smem_optin < c.smem_per_block) {
        c.smem_optin = c.smem_per_block;
    }
    if (c.llc_bytes < c.l2_bytes) {
        c.llc_bytes = c.l2_bytes;
    }
    if (c.lanes_per_cu <= 0) {
        if (c.cc > 0) {
            c.lanes_per_cu = (c.cc == 61 || c.cc >= 86) ? 128 : 64;
        } else if (c.hw_n_wgp > 0) {
            c.lanes_per_cu = 64;  // 64 FP32 lanes per RDNA CU (128 per WGP)
        } else if (c.hw_n_sub_units > 0 && c.hw_n_cu > 0) {
            const int per  = c.hw_n_sub_units / c.hw_n_cu;
            c.lanes_per_cu = per > 0 ? per * (per >= 16 ? 8 : 16) : 128;
        }
    }
    if (c.cc >= 80) {
        c.has_sm80_mma = true;
    }
    const int tc_env = q4_fitq_tc_min_t_env();
    if (tc_env > 0) {
        c.fitq_tc_min_t = tc_env;
    } else if (c.fitq_tc_min_t <= 0) {
        // Derived from matrix-unit tile width: CUDA WMMA uses a 16-token fragment (T > 16), HIP/SYCL use 32-token tiles.
        c.fitq_tc_min_t = (c.cc >= 70) ? 16 : 32;
    }
    c.scale_mode    = q4_gpu_scale_env();
    c.scale_enabled = (c.scale_mode == q4_gpu_scale_mode::on) ||
                      (c.scale_mode == q4_gpu_scale_mode::auto_mode && c.n_cu > 80);
    return c;
}
