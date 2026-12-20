// include/strata/core/bw_q4.hpp - per-device NVIDIA Blackwell (sm_120) guard, SKU profile, and switches for Qwen4-35B-A3B.
//
// Everything gated on STRATA_BW_Q4 is OFF by default so all other cards and default builds run the unchanged stock path.
//   STRATA_BW_Q4=1                       enables Blackwell sm_120 Qwen4 optimizations (FAST mode unless _EXACT=1)
//   STRATA_BW_Q4_EXACT=1                 enables bit-exact lossless mode (100% identical greedy output vs switch off)
//   STRATA_BW_Q4_ALLOW_UNPROVEN_SM120=1  internal dev-only override for sm_120 cards outside the proven SKU list (default 0)
//   STRATA_BW_Q4_<SUB>=0/1               per-feature kill switches (e.g. _FP8_TRUNK, _GDN_BF16, _BITPLANE, _PDL, _L2, _QSA, _MOE_I8, _TILE)
//
// Multi-GPU safety: every device is checked independently by (major == 12 && minor == 0, name, multiProcessorCount, totalGlobalMem).
// sm_121 (DGX Spark / GB10), RTX 50 Laptop GPUs, and unproven sm_120 SKUs are cleanly refused with a single stderr line per device.
//
// In .cpp translation units that call bw_q4_active() / bw_q4_active_for_device(), include <cuda_runtime.h> before this header.
// All .cu translation units and CPU-only unit tests work out of the box.
#pragma once

#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(HIP_VERSION) && \
    !defined(STRATA_ENABLE_HIP) && !defined(GGML_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_ENABLE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && \
    (defined(__CUDACC__) || defined(CUDART_VERSION) || defined(CUDA_VERSION))
#define STRATA_BW_Q4_CUDA_RUNTIME 1
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#else
#define STRATA_BW_Q4_CUDA_RUNTIME 0
#endif

namespace strata::core {

enum class BlackwellSku : uint8_t {
    NONE = 0,
    RTX_5070_TI_16GB = 1,
    RTX_5080_16GB = 2,
    RTX_5090_32GB = 3,
    RTX_PRO_6000_96GB = 4,
    UNPROVEN_SM120 = 5,
};

struct Q4Sm120Profile {
    BlackwellSku sku;
    const char* name;
    int sm_count;
    uint64_t vram_bytes;
    uint32_t l2_bytes;
    uint32_t l2_persist_pin_bytes;   // Safe L2 persistence pin (~75% of L2, clamped to hardware limit at runtime)
    double gddr7_peak_gb_s;
    double pcie5_usable_gb_s;
    int gdn_wy_tiles_per_head;       // Multiplied by HV=32 -> 96 (5070Ti/5080), 160 (5090), 192 (PRO 6000) CTAs
    int persistent_gemm_ctas;        // Exact integer wave multiple of sm_count (2 * SMs -> 0% tail-wave waste)
    int prefill_chunk_tokens;
    int verify_tree_width;           // 16 = 1 single m16n8k32 2-warp N=16 tile
    int batch_max_slots;             // Decoupled from verify_tree_width (64)
};

struct FusedMoeTileChoice {
    int ww;                  // 2 -> 128 routed rows (cp.async shared-memory weight staging ON); 4 -> 64 routed rows
    int wn;                  // column warps (1 or 2)
    bool cp_async_weights;   // true iff ww == 2
};

inline constexpr uint64_t kBwMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kBwGiB = 1024ULL * kBwMiB;

namespace detail {

inline bool bw_ascii_contains_ci(const char* haystack, const char* needle) {
    if (haystack == nullptr || needle == nullptr || needle[0] == '\0') return false;
    const size_t nlen = std::strlen(needle);
    for (const char* p = haystack; *p != '\0'; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] != '\0' &&
               std::tolower(static_cast<unsigned char>(p[i])) ==
                   std::tolower(static_cast<unsigned char>(needle[i]))) {
            ++i;
        }
        if (i == nlen) return true;
    }
    return false;
}

inline bool bw_env_nonzero(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline bool bw_env_explicit_zero(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '0';
}

}  // namespace detail

/// Uncached read of STRATA_BW_Q4 / STRATA_BW_Q4_EXACT (for unit tests).
inline bool bw_q4_env_requested_uncached() {
    if (detail::bw_env_explicit_zero("STRATA_BW_Q4")) return false;
    return detail::bw_env_nonzero("STRATA_BW_Q4") || detail::bw_env_nonzero("STRATA_BW_Q4_EXACT");
}

/// Master env switch (read once): OFF by default. True when STRATA_BW_Q4=1 (or STRATA_BW_Q4_EXACT=1 with STRATA_BW_Q4 unset).
inline bool bw_q4_env_requested() {
    static const bool on = bw_q4_env_requested_uncached();
    return on;
}

/// Alias for bw_q4_env_requested().
inline bool bw_q4_enabled() { return bw_q4_env_requested(); }

/// Lossless exact-mode env switch (read once): true when STRATA_BW_Q4_EXACT=1.
inline bool bw_q4_exact_env() {
    static const bool on = detail::bw_env_nonzero("STRATA_BW_Q4_EXACT");
    return on;
}

/// Internal dev-only override allowing unproven sm_120 (not sm_121) cards (default 0).
inline bool bw_q4_allow_unproven_sm120() {
    static const bool on = detail::bw_env_nonzero("STRATA_BW_Q4_ALLOW_UNPROVEN_SM120");
    return on;
}

/// Granular per-feature kill switch (e.g. STRATA_BW_Q4_FP8_TRUNK=0/1). Unset/empty returns default_on.
inline bool bw_q4_sub_enabled(const char* env_name, bool default_on = true) {
    if (env_name == nullptr) return default_on;
    const char* v = std::getenv(env_name);
    if (v == nullptr || v[0] == '\0') return default_on;
    return v[0] != '0';
}

/// Pure real-card matcher for proven Blackwell sm_120 SKUs (never matches sm_121 or Laptop GPUs).
inline BlackwellSku bw_q4_match_card(
    const char* name, int major, int minor, int sm_count, uint64_t vram_bytes, bool allow_unproven = false) {
    if (major != 12 || minor != 0) return BlackwellSku::NONE;
    if (name != nullptr && !detail::bw_ascii_contains_ci(name, "laptop")) {
        if (detail::bw_ascii_contains_ci(name, "RTX PRO 6000") &&
            sm_count >= 176 && sm_count <= 192 && vram_bytes >= 80ULL * kBwGiB) {
            return BlackwellSku::RTX_PRO_6000_96GB;
        }
        if (detail::bw_ascii_contains_ci(name, "RTX 5090") &&
            sm_count == 170 && vram_bytes >= 28ULL * kBwGiB && vram_bytes <= 36ULL * kBwGiB) {
            return BlackwellSku::RTX_5090_32GB;
        }
        if (detail::bw_ascii_contains_ci(name, "RTX 5080") &&
            sm_count == 84 && vram_bytes >= 14ULL * kBwGiB && vram_bytes <= 18ULL * kBwGiB) {
            return BlackwellSku::RTX_5080_16GB;
        }
        if (detail::bw_ascii_contains_ci(name, "RTX 5070 Ti") &&
            sm_count == 70 && vram_bytes >= 14ULL * kBwGiB && vram_bytes <= 18ULL * kBwGiB) {
            return BlackwellSku::RTX_5070_TI_16GB;
        }
    }
    if (allow_unproven) return BlackwellSku::UNPROVEN_SM120;
    return BlackwellSku::NONE;
}

/// Hardware profile for a matched Blackwell sm_120 SKU (also usable as a pure constexpr helper by SM count + VRAM).
constexpr Q4Sm120Profile bw_q4_profile_for_sku(BlackwellSku sku, int sm_count, uint64_t vram_bytes) {
    switch (sku) {
        case BlackwellSku::RTX_PRO_6000_96GB: {
            const int sms = sm_count > 0 ? sm_count : 188;
            return Q4Sm120Profile{
                BlackwellSku::RTX_PRO_6000_96GB, "NVIDIA RTX PRO 6000 Blackwell",
                sms, vram_bytes > 0 ? vram_bytes : 96ULL * kBwGiB,
                128u * 1048576u, 96u * 1048576u,
                1792.0, 58.0,
                /*gdn_wy_tiles_per_head=*/6,     // 6 * 32 = 192 CTAs (~1.02 waves on 188 SMs; 2 CTAs/SM @ <=48 KiB)
                /*persistent_gemm_ctas=*/2 * sms, // 376 CTAs on 188 SMs = 0% tail-wave waste
                /*prefill_chunk_tokens=*/8192,
                /*verify_tree_width=*/16,
                /*batch_max_slots=*/64};
        }
        case BlackwellSku::RTX_5090_32GB:
            return Q4Sm120Profile{
                BlackwellSku::RTX_5090_32GB, "NVIDIA GeForce RTX 5090",
                170, vram_bytes > 0 ? vram_bytes : 32ULL * kBwGiB,
                96u * 1048576u, 72u * 1048576u,
                1792.0, 58.0,
                /*gdn_wy_tiles_per_head=*/5,   // 5 * 32 = 160 CTAs (94.1% SM fill)
                /*persistent_gemm_ctas=*/340,  // 2 * 170 SMs = 0% tail-wave waste
                /*prefill_chunk_tokens=*/8192,
                /*verify_tree_width=*/16,
                /*batch_max_slots=*/64};
        case BlackwellSku::RTX_5080_16GB:
            return Q4Sm120Profile{
                BlackwellSku::RTX_5080_16GB, "NVIDIA GeForce RTX 5080",
                84, vram_bytes > 0 ? vram_bytes : 16ULL * kBwGiB,
                64u * 1048576u, 48u * 1048576u,
                960.0, 58.0,
                /*gdn_wy_tiles_per_head=*/3,   // 3 * 32 = 96 CTAs (2 CTAs/SM @ <=48 KiB)
                /*persistent_gemm_ctas=*/168,  // 2 * 84 SMs = 0% tail-wave waste
                /*prefill_chunk_tokens=*/8192,
                /*verify_tree_width=*/16,
                /*batch_max_slots=*/64};
        case BlackwellSku::RTX_5070_TI_16GB:
            return Q4Sm120Profile{
                BlackwellSku::RTX_5070_TI_16GB, "NVIDIA GeForce RTX 5070 Ti",
                70, vram_bytes > 0 ? vram_bytes : 16ULL * kBwGiB,
                48u * 1048576u, 36u * 1048576u,
                896.0, 58.0,
                /*gdn_wy_tiles_per_head=*/3,   // 3 * 32 = 96 CTAs (2 CTAs/SM @ <=48 KiB)
                /*persistent_gemm_ctas=*/140,  // 2 * 70 SMs = 0% tail-wave waste
                /*prefill_chunk_tokens=*/8192,
                /*verify_tree_width=*/16,
                /*batch_max_slots=*/64};
        case BlackwellSku::UNPROVEN_SM120: {
            const int sms = sm_count > 0 ? sm_count : 84;
            const int gdn_t = sms >= 176 ? 6 : (sms >= 150 ? 5 : 3);
            return Q4Sm120Profile{
                BlackwellSku::UNPROVEN_SM120, "NVIDIA Blackwell sm_120 (unproven override)",
                sms, vram_bytes,
                64u * 1048576u, 44u * 1048576u,
                896.0, 56.0,
                gdn_t, 2 * sms, 4096, 16, 64};
        }
        case BlackwellSku::NONE:
        default:
            return Q4Sm120Profile{
                BlackwellSku::NONE, "unsupported",
                sm_count, vram_bytes, 0u, 0u, 0.0, 0.0, 2, 0, 4096, 8, 8};
    }
}

/// Pure tile selector fixing 70 / 84 / 170 / 188 SM ww=2 (cp.async weight staging) dropouts on Qwen4 UD-Q4/Q6/Q8_K_XL.
constexpr FusedMoeTileChoice choose_qwen4_sm120_tile(int sm_count, double avg_tokens_per_expert) {
    if (avg_tokens_per_expert >= 24.0) {
        const int wn = (avg_tokens_per_expert >= 96.0 && sm_count <= 192) ? 2 : 1;
        return FusedMoeTileChoice{/*ww=*/2, wn, /*cp_async_weights=*/true};
    }
    if (avg_tokens_per_expert >= 8.0 && sm_count >= 64) {
        // Covers T = 256..768 chunks and batched speculative verify across 70 / 84 / 170 / 188 SMs.
        return FusedMoeTileChoice{/*ww=*/2, /*wn=*/1, /*cp_async_weights=*/true};
    }
    return FusedMoeTileChoice{/*ww=*/4, /*wn=*/1, /*cp_async_weights=*/false};
}

#if STRATA_BW_Q4_CUDA_RUNTIME

namespace detail {

struct BwQ4DeviceCache {
    static constexpr int kMaxDevs = 64;
    std::atomic<int8_t> state[kMaxDevs];   // -1 uninit, 0 refused/off, 1 active
    Q4Sm120Profile profiles[kMaxDevs];

    BwQ4DeviceCache() {
        for (int i = 0; i < kMaxDevs; ++i) {
            state[i].store(-1, std::memory_order_relaxed);
            profiles[i] = bw_q4_profile_for_sku(BlackwellSku::NONE, 0, 0);
        }
    }
};

inline BwQ4DeviceCache& bw_q4_device_cache() {
    static BwQ4DeviceCache cache;
    return cache;
}

inline bool bw_q4_probe_device(int dev) {
    if (!bw_q4_env_requested()) return false;
    if (dev < 0 || dev >= BwQ4DeviceCache::kMaxDevs) return false;
    auto& cache = bw_q4_device_cache();
    int8_t st = cache.state[dev].load(std::memory_order_acquire);
    if (st >= 0) return st == 1;

    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, dev) != cudaSuccess) {
        int8_t expected = -1;
        if (cache.state[dev].compare_exchange_strong(expected, 0, std::memory_order_acq_rel)) {
            std::fprintf(stderr, "strata: STRATA_BW_Q4 refused on device %d: cudaGetDeviceProperties failed; running unchanged stock path\n", dev);
        }
        return false;
    }

    const bool allow_unproven = bw_q4_allow_unproven_sm120();
    const BlackwellSku sku = bw_q4_match_card(
        props.name, props.major, props.minor, props.multiProcessorCount,
        static_cast<uint64_t>(props.totalGlobalMem), allow_unproven);

    if (sku == BlackwellSku::NONE) {
        int8_t expected = -1;
        if (cache.state[dev].compare_exchange_strong(expected, 0, std::memory_order_acq_rel)) {
            std::fprintf(stderr,
                "strata: STRATA_BW_Q4 refused on device %d (%s, sm_%d%d, %d SMs, %.1f GiB): "
                "requires proven Blackwell sm_120 SKU (RTX PRO 6000 / RTX 5090 / RTX 5080 / RTX 5070 Ti); running unchanged stock path\n",
                dev, props.name, props.major, props.minor, props.multiProcessorCount,
                static_cast<double>(props.totalGlobalMem) / static_cast<double>(kBwGiB));
        }
        return false;
    }

    Q4Sm120Profile prof = bw_q4_profile_for_sku(sku, props.multiProcessorCount, static_cast<uint64_t>(props.totalGlobalMem));
    if (props.l2CacheSize > 0) {
        prof.l2_bytes = static_cast<uint32_t>(props.l2CacheSize);
        const uint32_t safe_pin = static_cast<uint32_t>((static_cast<uint64_t>(props.l2CacheSize) * 3ULL) / 4ULL);
        if (prof.l2_persist_pin_bytes > safe_pin) prof.l2_persist_pin_bytes = safe_pin;
    }
    cache.profiles[dev] = prof;
    int8_t expected = -1;
    if (cache.state[dev].compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
        std::fprintf(stderr,
            "strata: STRATA_BW_Q4 active on device %d (%s, sm_%d%d, %d SMs, %.1f GiB, mode=%s%s)\n",
            dev, props.name, props.major, props.minor, props.multiProcessorCount,
            static_cast<double>(props.totalGlobalMem) / static_cast<double>(kBwGiB),
            bw_q4_exact_env() ? "exact" : "fast",
            sku == BlackwellSku::UNPROVEN_SM120 ? ", unproven-sm120-override" : "");
    }
    return true;
}

}  // namespace detail

/// True iff STRATA_BW_Q4 is enabled AND CUDA device `dev` matches a proven Blackwell sm_120 SKU.
inline bool bw_q4_active_for_device(int dev) {
    return detail::bw_q4_probe_device(dev);
}

/// Alias for bw_q4_active_for_device(dev).
inline bool bw_q4_device_ok(int dev) { return bw_q4_active_for_device(dev); }

/// True iff STRATA_BW_Q4 is enabled AND the current CUDA device matches a proven Blackwell sm_120 SKU.
inline bool bw_q4_active() {
    if (!bw_q4_env_requested()) return false;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
    return detail::bw_q4_probe_device(dev);
}

/// True iff STRATA_BW_Q4 is active on the current CUDA device in bit-exact lossless mode (STRATA_BW_Q4_EXACT=1).
inline bool bw_q4_exact() { return bw_q4_active() && bw_q4_exact_env(); }

/// True iff STRATA_BW_Q4 is active on the current CUDA device in fast mode (STRATA_BW_Q4_EXACT unset/0).
inline bool bw_q4_fast() { return bw_q4_active() && !bw_q4_exact_env(); }

/// Per-device Blackwell profile (valid when bw_q4_active_for_device(dev) is true).
inline Q4Sm120Profile bw_q4_device_profile(int dev) {
    if (!detail::bw_q4_probe_device(dev)) return bw_q4_profile_for_sku(BlackwellSku::NONE, 0, 0);
    return detail::bw_q4_device_cache().profiles[dev];
}

/// Alias for bw_q4_device_profile(dev).
inline Q4Sm120Profile bw_q4_profile(int dev) { return bw_q4_device_profile(dev); }

/// Current CUDA device Blackwell profile.
inline Q4Sm120Profile bw_q4_current_profile() {
    int dev = -1;
    if (!bw_q4_env_requested() || cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return bw_q4_profile_for_sku(BlackwellSku::NONE, 0, 0);
    }
    return bw_q4_device_profile(dev);
}

#else

inline bool bw_q4_active_for_device(int) { return false; }
inline bool bw_q4_device_ok(int) { return false; }
inline bool bw_q4_active() { return false; }
inline bool bw_q4_exact() { return false; }
inline bool bw_q4_fast() { return false; }
inline Q4Sm120Profile bw_q4_device_profile(int) { return bw_q4_profile_for_sku(BlackwellSku::NONE, 0, 0); }
inline Q4Sm120Profile bw_q4_profile(int) { return bw_q4_profile_for_sku(BlackwellSku::NONE, 0, 0); }
inline Q4Sm120Profile bw_q4_current_profile() { return bw_q4_profile_for_sku(BlackwellSku::NONE, 0, 0); }

#endif  // STRATA_BW_Q4_CUDA_RUNTIME

}  // namespace strata::core
