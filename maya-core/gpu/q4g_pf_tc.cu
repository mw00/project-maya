// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// gpu/q4g_pf_tc.cu - CUDA/HIP entry points and launchers for grouped MoE Tensor Core GEMM (gpu/q4k_pf_tc.h).

#include "q4k_pf_tc.h"
#include "q4k_pfil.h"
#include "q4g_ctx.h"

#include <atomic>
#include <mutex>
#include <string>
#include <vector>

namespace {

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_x_entry(const q4a_tc_x a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_x_to_f16<NT, false>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_x_512_entry(const q4a_tc_x a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pftc_x_512<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_x_2048_entry(const q4a_tc_x a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pftc_x_2048<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_x_8192_entry(const q4a_tc_x a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pftc_x_8192<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_x_q8_p1_entry(const q4a_pftc_x_q8 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pftc_x_q8_p1<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_q4_0_imma_gu_entry(const q4a_pftc_q4_imma a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 800
    q4k_pftc_q4_0_imma_gu<NT>(q4_item(), lds, a);
#else
    (void) lds;
    (void) a;
#endif
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_q4_0_imma_down_entry(const q4a_pftc_q4_imma a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 800
    q4k_pftc_q4_0_imma_down<NT>(q4_item(), lds, a);
#else
    (void) lds;
    (void) a;
#endif
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_q4_0_imma_down_nb6_entry(const q4a_pftc_q4_imma a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__) && __CUDA_ARCH__ >= 800
    q4k_pftc_q4_0_imma_down_nb6<NT>(q4_item(), lds, a);
#else
    (void) lds;
    (void) a;
#endif
}

#if !defined(Q4_GPU_CUDA) || defined(Q4_GPU_EMU)
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_x_to_q8p1_entry(
    const float * x, int32_t ldx, int32_t n_in, int32_t n_xr, int * xq, float * xd) {
    q4k_pftc_x_to_q8p1<NT>(q4_item(), x, ldx, n_in, n_xr, xq, xd);
}
template <int NT, uint32_t TYPE> __global__ void __launch_bounds__(NT, 4) q4k_pftc_dp4a_entry(const q4a_pf_tc a) {
    q4k_pf_tc_dp4a_rdna<NT, TYPE>(q4_item(), a);
}
template <int NT, uint32_t TYPE> __global__ void __launch_bounds__(NT, 4) q4k_pftc_wmma_bn16_entry(const q4a_pf_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pf_tc_wmma_rdna<NT, 64, 16, TYPE>(q4_item(), lds, a);
}
template <int NT, uint32_t TYPE> __global__ void __launch_bounds__(NT, 3) q4k_pftc_wmma_bn32_entry(const q4a_pf_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pf_tc_wmma_rdna<NT, 64, 32, TYPE>(q4_item(), lds, a);
}
template <uint32_t TYPE> __global__ void __launch_bounds__(256, 2) q4k_pftc_wmma_bm128_bn16_entry(const q4a_pf_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pf_tc_wmma_rdna<256, 128, 16, TYPE>(q4_item(), lds, a);
}
template <uint32_t TYPE> __global__ void __launch_bounds__(256, 2) q4k_pftc_wmma_bm128_bn32_entry(const q4a_pf_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pf_tc_wmma_rdna<256, 128, 32, TYPE>(q4_item(), lds, a);
}
template <uint32_t TYPE> __global__ void __launch_bounds__(256, 2) q4k_pftc_wmma_bm128_bn64_entry(const q4a_pf_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pf_tc_wmma_rdna<256, 128, 64, TYPE>(q4_item(), lds, a);
}
template <int NT, uint32_t TYPE> __global__ void __launch_bounds__(NT, 2) q4k_pftc_wmma_entry(const q4a_pf_tc a) {
#else
template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_wmma_entry(const q4a_pf_tc a) {
#endif
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pf_tc_wmma<NT, TYPE>(q4_item(), lds, a);
}
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_wmma_gu_entry(const q4a_pf_tc_gu a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pf_tc_wmma_gu<NT, TYPE>(q4_item(), lds, a);
}
#endif
#endif

template <int NT, int BM, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_ampere_entry(const q4a_pf_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    q4k_pf_tc_ampere<NT, BM, TYPE>(q4_item(), lds, a);
#else
    (void) lds;
    (void) a;
#endif
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <int NT, int BM, int BN, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_volta_bn_entry(const q4a_pf_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    q4k_pf_tc_volta_bn<NT, BM, BN, TYPE>(q4_item(), lds, a);
#else
    (void) lds;
    (void) a;
#endif
}

template <int NT, int BM, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_volta_entry(const q4a_pf_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    q4k_pf_tc_volta<NT, BM, TYPE>(q4_item(), lds, a);
#else
    (void) lds;
    (void) a;
#endif
}

bool q4g_pf_tc_ampere_ready() {
    static q4g_cuda_cap_cache c;
    return c.query(&q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_IQ4_XS>, 80,
                   q4k_pf_tc_ampere_lds<Q4_PFTC_A_BM, q4::T_IQ4_XS>(), q4g_peer_context_generation(), Q4_PFTC_NT);
}

static std::atomic<uint64_t> g_pf_tc_carveout_failures{0ull};

static void q4g_pf_tc_set_carveout_pref(const void *fn) {
    const q4g_error_t ce = Q4G(FuncSetAttribute)(fn, Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    if (ce != Q4G(Success)) {
        if (q4g_cuda_is_cap_miss_error(ce)) {
            g_pf_tc_carveout_failures.fetch_add(1ull, std::memory_order_relaxed);
            (void) Q4G(GetLastError)();
        } else {
            Q4G_CHECK(ce);
        }
    }
}

static int q4g_pf_tc_dev_cc_cached(int dev) {
    struct CcSlot {
        uint64_t ctx_gen = 0u;
        int      cc      = 0;
    };
    static std::mutex cc_mu;
    static CcSlot     cc_cache[64];
    const uint64_t    live_gen = q4g_peer_context_generation();
    if (live_gen != 0u && dev >= 0 && dev < 64) {
        std::lock_guard<std::mutex> lk(cc_mu);
        if (cc_cache[dev].ctx_gen == live_gen && cc_cache[dev].cc > 0) {
            return cc_cache[dev].cc;
        }
    }
    int major = 0;
    int minor = 0;
    Q4G_CHECK(Q4G(DeviceGetAttribute)(&major, Q4G(DevAttrComputeCapabilityMajor), dev));
    Q4G_CHECK(Q4G(DeviceGetAttribute)(&minor, Q4G(DevAttrComputeCapabilityMinor), dev));
    const int cc = major * 10 + minor;
    if (live_gen != 0u && dev >= 0 && dev < 64) {
        std::lock_guard<std::mutex> lk(cc_mu);
        cc_cache[dev].ctx_gen = live_gen;
        cc_cache[dev].cc      = cc;
    }
    return cc;
}

static int q4g_pf_tc_dev_scale_n_cu_cached(int dev) {
    struct CuSlot {
        uint64_t ctx_gen = 0u;
        int      hw_cu   = 0;
    };
    static std::mutex cu_mu;
    static CuSlot     cu_cache[64];
    const uint64_t    live_gen = q4g_peer_context_generation();
    int hw_cu = 0;
    if (live_gen != 0u && dev >= 0 && dev < 64) {
        std::lock_guard<std::mutex> lk(cu_mu);
        if (cu_cache[dev].ctx_gen == live_gen && cu_cache[dev].hw_cu > 0) {
            hw_cu = cu_cache[dev].hw_cu;
        }
    }
    if (hw_cu <= 0) {
        Q4G_CHECK(Q4G(DeviceGetAttribute)(&hw_cu, Q4G(DevAttrMultiProcessorCount), dev));
        if (live_gen != 0u && dev >= 0 && dev < 64) {
            std::lock_guard<std::mutex> lk(cu_mu);
            cu_cache[dev].ctx_gen = live_gen;
            cu_cache[dev].hw_cu   = hw_cu;
        }
    }
    const int ov = q4_gpu_n_sm_override_env();
    const int n_cu = (ov > 0) ? ov : hw_cu;
    const q4_gpu_scale_mode mode = q4_gpu_scale_env();
    const bool enabled = (mode == q4_gpu_scale_mode::on) ||
                         (mode == q4_gpu_scale_mode::auto_mode && n_cu > 80);
    return enabled ? n_cu : 0;
}

// B06: Validate CC/binary/PTX range, maxThreadsPerBlock >= req_nt, AND dynamic+static SMEM
// (including opt-in FuncSetAttribute when lds > 48 KiB) before launching any selected tile.
// Cached per (dev, ctx_gen, fn, min_cc, max_cc_excl, lds, req_nt) so hot prefill launches avoid
// repeating serialized CUDA driver queries/attribute calls; ctx_gen == 0 bypasses the cache.
static bool q4g_pf_tc_kernel_ready_cached(int dev, const void *fn, int min_cc, int max_cc_excl, size_t lds,
                                          int req_nt) {
    struct Entry {
        uint64_t     ctx_gen     = 0u;
        const void * fn          = nullptr;
        size_t       lds         = 0u;
        int          min_cc      = 0;
        int          max_cc_excl = 0;
        int          req_nt      = 0;
        int8_t       state       = 0;  // 0 = empty, 1 = no, 2 = yes
    };
    struct DevCache {
        std::mutex mu;
        Entry      slots[128] = {};
    };
    static DevCache caches[64];

    const uint64_t live_gen = q4g_peer_context_generation();
    const size_t   slot     = (static_cast<size_t>(reinterpret_cast<uintptr_t>(fn) >> 4) ^ (lds >> 6) ^
                               static_cast<size_t>(req_nt) ^ static_cast<size_t>(min_cc * 7 + max_cc_excl)) &
                              127u;
    if (live_gen != 0u && dev >= 0 && dev < 64) {
        std::lock_guard<std::mutex> lk(caches[dev].mu);
        const Entry & e = caches[dev].slots[slot];
        if (e.state != 0 && e.ctx_gen == live_gen && e.fn == fn && e.lds == lds && e.min_cc == min_cc &&
            e.max_cc_excl == max_cc_excl && e.req_nt == req_nt) {
            return e.state == 2;
        }
    }

    bool ok = q4g_cuda_kernel_capable_range_dev(dev, fn, min_cc, max_cc_excl, lds, req_nt);
    if (ok && lds > 49152u) {
        const q4g_error_t se = Q4G(FuncSetAttribute)(fn, Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) lds);
        if (se != Q4G(Success)) {
            if (q4g_cuda_is_cap_miss_error(se)) {
                (void) Q4G(GetLastError)();
                ok = false;
            } else {
                Q4G_CHECK(se);
            }
        }
    }

    if (live_gen != 0u && dev >= 0 && dev < 64) {
        std::lock_guard<std::mutex> lk(caches[dev].mu);
        Entry & e     = caches[dev].slots[slot];
        e.ctx_gen     = live_gen;
        e.fn          = fn;
        e.lds         = lds;
        e.min_cc      = min_cc;
        e.max_cc_excl = max_cc_excl;
        e.req_nt      = req_nt;
        e.state       = ok ? 2 : 1;
    }
    return ok;
}

static bool q4g_pf_tc_volta_kernel_ready(int dev, const void *fn, int min_cc, int max_cc_excl, size_t lds, int req_nt) {
    return q4g_pf_tc_kernel_ready_cached(dev, fn, min_cc, max_cc_excl, lds, req_nt);
}

static bool q4g_pf_tc_ampere_kernel_ready(int dev, const void *fn, size_t lds, int req_nt) {
    return q4g_pf_tc_kernel_ready_cached(dev, fn, 80, 0, lds, req_nt);
}

// B06: Non-throwing probe for optional narrow-tile entries at startup; returns true iff the function
// image is valid and supports at least `nt` threads per block, propagating fatal CUDA runtime errors.
static bool q4g_pf_tc_probe_optional_kernel(const void * fn, int nt) {
    Q4G(FuncAttributes) attr{};
    const q4g_error_t ae = Q4G(FuncGetAttributes)(&attr, fn);
    if (ae == Q4G(Success)) {
        if (attr.maxThreadsPerBlock >= nt) {
            q4g_pf_tc_set_carveout_pref(fn);
            return true;
        }
        return false;
    } else if (q4g_cuda_is_cap_miss_error(ae)) {
        (void) Q4G(GetLastError)();
        return false;
    } else {
        Q4G_CHECK(ae);
    }
    return false;
}
#endif

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
// B06: Per-function HIP image and launch-attribute eligibility check (maxThreadsPerBlock + LDS)
// keyed by (dev, live_ctx_gen, fn_ptr, req_nt, lds) under mutex.
static bool q4g_pf_tc_hip_is_cap_miss(q4g_error_t e) noexcept {
    return e == hipErrorInvalidDeviceFunction || e == hipErrorNoBinaryForGpu || e == hipErrorInvalidValue ||
           e == hipErrorNotSupported;
}

static bool q4g_pf_tc_hip_kernel_ready(int dev, const void * fn, int req_nt, size_t lds) {
    if (dev < 0 || fn == nullptr) return false;
    const uint64_t live_gen = q4g_peer_context_generation();
    struct hip_fn_slot {
        const void * fn     = nullptr;
        int          req_nt = 0;
        size_t       lds    = 0;
        int8_t       state  = 0;
    };
    struct hip_dev_cache {
        uint64_t    ctx_gen  = 0;
        bool        has_prop = false;
        bool        is_wmma  = false;
        size_t      max_lds  = 0;
        uint32_t    count    = 0;
        uint32_t    next_ev  = 0;
        hip_fn_slot entries[64];
    };
    static std::mutex    hip_fn_mu;
    static hip_dev_cache caches[64];
    bool   have_prop = false;
    bool   is_wmma   = false;
    size_t max_lds   = 0;
    if (live_gen != 0u && dev < 64) {
        std::lock_guard<std::mutex> lk(hip_fn_mu);
        hip_dev_cache & dc = caches[dev];
        if (dc.ctx_gen == live_gen) {
            have_prop = dc.has_prop;
            is_wmma   = dc.is_wmma;
            max_lds   = dc.max_lds;
            for (uint32_t i = 0; i < dc.count; ++i) {
                const hip_fn_slot & s = dc.entries[i];
                if (s.state != 0 && s.fn == fn && s.req_nt == req_nt && s.lds == lds) {
                    return s.state == 2;
                }
            }
        }
    }
    if (!have_prop) {
        q4g_device_prop_t p{};
        Q4G_CHECK(Q4G(GetDeviceProperties)(&p, dev));
        is_wmma   = q4k_wmma_amd_arch(p.gcnArchName);
        max_lds   = p.sharedMemPerBlock;
        have_prop = true;
    }
    bool ok = is_wmma;
    if (ok) {
        Q4G(FuncAttributes) attr{};
        const q4g_error_t ae = Q4G(FuncGetAttributes)(&attr, fn);
        if (ae != Q4G(Success)) {
            if (q4g_pf_tc_hip_is_cap_miss(ae)) {
                (void) Q4G(GetLastError)();
                ok = false;
            } else {
                Q4G_CHECK(ae);
            }
        } else {
            if ((req_nt > 0 && attr.maxThreadsPerBlock < req_nt) ||
                (lds > SIZE_MAX - attr.sharedSizeBytes) || (lds + attr.sharedSizeBytes > max_lds)) {
                ok = false;
            }
        }
    }
    if (live_gen != 0u && dev < 64) {
        std::lock_guard<std::mutex> lk(hip_fn_mu);
        hip_dev_cache & dc = caches[dev];
        if (dc.ctx_gen != live_gen) {
            dc.ctx_gen  = live_gen;
            dc.has_prop = false;
            dc.count    = 0;
            dc.next_ev  = 0;
        }
        dc.has_prop = true;
        dc.is_wmma  = is_wmma;
        dc.max_lds  = max_lds;
        uint32_t slot = dc.count;
        for (uint32_t i = 0; i < dc.count; ++i) {
            if (dc.entries[i].fn == fn && dc.entries[i].req_nt == req_nt && dc.entries[i].lds == lds) {
                slot = i;
                break;
            }
        }
        if (slot == dc.count) {
            if (dc.count < 64u) {
                dc.count++;
            } else {
                slot = dc.next_ev;
                dc.next_ev = (dc.next_ev + 1u) & 63u;
            }
        }
        dc.entries[slot] = {fn, req_nt, lds, ok ? int8_t(2) : int8_t(1)};
    }
    return ok;
}
#endif

}  // namespace

// J13: Shared 6-type measured rollout filter for SM 70 narrow-tile (BN=16/32) and fused SwiGLU.
bool q4g_pf_tc_volta_type_ok(uint32_t wtype) {
    switch (wtype) {
        case q4::T_IQ2_XXS:
        case q4::T_IQ2_XS:
        case q4::T_IQ2_S:
        case q4::T_IQ3_XXS:
        case q4::T_IQ3_S:
        case q4::T_MXFP4:
        case q4::T_Q3_K:
        case q4::T_Q4_K:
        case q4::T_Q6_K:
        case q4::T_Q8_0:
        case q4::T_Q4_0:
            return true;
        default:
            return false;
    }
}

// J13 / B06: Pure multi-tile preflight helper: verifies every tile required for token count `T`
// (BN=16 always, BN=32 when T>16, BN=64 when T>32) is eligible before launching the first tile.
bool q4g_pf_tc_tile_preflight_ok(int32_t T, bool k16_ok, bool k32_ok, bool k64_ok) {
    if (!k16_ok) return false;
    if (T > 16 && !k32_ok) return false;
    if (T > 32 && !k64_ok) return false;
    return true;
}

// J13: Pure tile-policy decision helper shared by launcher and CPU unit tests.
// Returns true iff the narrow BN=16/32 Volta rollout is selected.
bool q4g_pf_tc_volta_narrow_policy(int cc, bool ampere_ready, bool has_tiles, uint32_t wtype,
                                   bool k16_capable, bool k32_capable) {
    return !ampere_ready && has_tiles && cc == 70 && q4g_pf_tc_volta_type_ok(wtype) && k16_capable && k32_capable;
}

// J13: Pure fused-SwiGLU policy helper shared by q4g_backend.cu and CPU unit tests.
// SM 80+ unlocks fused T_MXFP4 SwiGLU fallback (N1); Volta SM 70 retains its 11-type allowlist.
bool q4g_pf_tc_fused_swiglu_policy(int cc, bool ampere_ready, uint32_t wtype_g, uint32_t wtype_u) {
    if (wtype_g != wtype_u) return false;
    return ampere_ready || (cc == 70 && q4g_pf_tc_volta_type_ok(wtype_g));
}

// Capability-based >80-SM tile width selector for sm_80+ grouped MoE TC prefill (zero GPU-name hardcoding):
// Uses BM=64 (128 threads) for n_out <= 512 always, and on >80-SM GPUs (scale_n_cu > 80) when BM=128 would
// launch fewer CTAs than available SMs (e.g., short grouped-MoE prompts on 82/108/170-SM GPUs).
bool q4g_pf_tc_ampere_use_bm64(int32_t n_out, int32_t n_tiles, int scale_n_cu) {
    if (n_out <= 512) return true;
    if (scale_n_cu > 80 && n_tiles > 0) {
        const int64_t gx128 = (static_cast<int64_t>(n_out) + 127ll) / 128ll;
        if (gx128 * static_cast<int64_t>(n_tiles) < static_cast<int64_t>(scale_n_cu)) {
            return true;
        }
    }
    return false;
}

uint64_t q4g_pf_tc_carveout_failures() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return g_pf_tc_carveout_failures.load(std::memory_order_relaxed);
#else
    return 0ull;
#endif
}

bool q4g_pf_tc_supported() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (q4g_pf_tc_ampere_ready()) return true;
    int dev = 0;
    Q4G_CHECK(Q4G(GetDevice)(&dev));
    if (dev < 0) return false;
    const uint64_t     live_gen = q4g_peer_context_generation();
    const void * const fn_ptr   = reinterpret_cast<const void *>(&q4k_pftc_volta_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_IQ1_S>);
    struct volta_sup_slot {
        uint64_t     ctx_gen = 0;
        const void * fn      = nullptr;
        int8_t       state   = 0;
    };
    static std::mutex     sup_mu;
    static volta_sup_slot cache[64];
    if (live_gen != 0u && dev < 64) {
        std::lock_guard<std::mutex> lk(sup_mu);
        if (cache[dev].ctx_gen == live_gen && cache[dev].fn == fn_ptr && cache[dev].state != 0) {
            return cache[dev].state == 2;
        }
    }
    const bool ok = q4g_cuda_kernel_capable_range_dev(
        dev, fn_ptr, 70, 80, q4k_pf_tc_volta_lds<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_IQ1_S>(), Q4_PFTC_NT);
    if (live_gen != 0u && dev < 64) {
        std::lock_guard<std::mutex> lk(sup_mu);
        cache[dev].ctx_gen = live_gen;
        cache[dev].fn      = fn_ptr;
        cache[dev].state   = ok ? 2 : 1;
    }
    return ok;
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    int dev = 0;
    Q4G_CHECK(Q4G(GetDevice)(&dev));
    if (dev < 0) return false;
    // B06 / B12: Per-function HIP image/attribute eligibility check keyed by (dev, live_gen, fn_ptr, nt, lds).
    return q4g_pf_tc_hip_kernel_ready(
        dev, reinterpret_cast<const void *>(&q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_IQ1_S>), Q4_PFTC_NT,
        q4k_pf_tc_amd_lds_t<q4::T_IQ1_S>());
#else
    return false;
#endif
}

bool q4g_pf_tc_ampere_enabled() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return q4g_pf_tc_ampere_ready();
#else
    return false;
#endif
}

void q4g_pf_tc(q4g_stream_t s, const q4a_mm & a, const q4g_tc_bufs & b, bool reuse_x, int32_t x_div, bool fuse_swiglu,
               int32_t x_rows, float clamp_limit, bool fuse_sqrelu, const float * down_wts, int32_t down_k0,
               int32_t max_experts, const int32_t * x_sel) {
    const int32_t eff_max_experts = (max_experts > 0) ? max_experts : a.max_experts;
    q4a_mm a_chk = a;
    a_chk.max_experts = eff_max_experts;
    q4a_check_pf_gemm(a_chk, "gemm_pf_tc");
    if (eff_max_experts <= 0) {
        throw q4::error("q4g_pf_tc: grouped launch requires positive max_experts");
    }
    if (a.w.n_out <= 0) {
        return;
    }
    if (a.tiles == nullptr || a.cols == nullptr || a.x == nullptr || a.y == nullptr ||
        (a.w.data == nullptr && a.w.experts == nullptr) ||
        a.T <= 0 || a.n_tiles <= 0 || a.n_tiles > 65535 || a.w.n_in <= 0 || a.w.n_out <= 0 ||
        a.ldx < a.w.n_in || a.ldy < a.w.n_out) {
        throw q4::error("q4g_pf_tc: invalid tiled GEMM arguments");
    }
    const uint64_t min_rb = q4::row_bytes(a.w.type, a.w.n_in);
    if (min_rb == 0ull || a.w.row_bytes < min_rb) {
        throw q4::error("q4g_pf_tc: weight row_bytes smaller than row extent");
    }
    if (a.w.row_bytes > UINT64_MAX / static_cast<uint64_t>(a.w.n_out)) {
        throw q4::error("q4g_pf_tc: weight matrix extent overflow");
    }
    const uint64_t min_es = static_cast<uint64_t>(a.w.n_out) * a.w.row_bytes;
    if (a.w.experts == nullptr && (eff_max_experts > 1 || a.w.expert_stride != 0ull) && a.w.expert_stride < min_es) {
        throw q4::error("q4g_pf_tc: weight expert_stride smaller than slice extent");
    }
    const int32_t ldk  = q4k_tc_ldk(a.w.n_in);
    const int32_t n_xr = (x_rows > 0) ? x_rows : ((x_div > 1) ? ((a.T + x_div - 1) / x_div) : a.T);
    if (n_xr <= 0 || b.x16 == nullptr || b.inv_cs == nullptr) {
        throw q4::error("q4g_pf_tc: invalid activation row count or TC scratch buffer");
    }
    // Validate grid bounds BEFORE launching Stage 1 X conversion.
    const uint64_t gx_chk64 = (static_cast<uint64_t>(a.w.n_out) + 63ull) / 64ull;
    if (gx_chk64 == 0ull || gx_chk64 > 2147483647ull) {
        throw q4::error("q4g_pf_tc: grid dimensions out of range");
    }
    // Stage 1: pre-convert X[n_xr, n_in] -> X_f16[n_xr, ldk] + inv_cs[n_xr] ONCE (skipped when reuse_x is true)
    if (!reuse_x) {
        q4a_tc_x xa{};
        xa.x      = a.x;
        xa.ldx    = a.ldx;
        xa.n_in   = a.w.n_in;
        xa.ldk    = ldk;
        xa.T      = n_xr;
        xa.x16    = b.x16;
        xa.x16_lo = nullptr;
        xa.inv_cs = b.inv_cs;
        xa.sel    = x_sel;
        xa.sel_k  = (x_div > 1) ? x_div : 1;
        auto *   kx  = &q4k_pftc_x_entry<Q4_TC_NT>;
        unsigned gx  = (unsigned) n_xr;
        size_t   lds = 16 * sizeof(float);
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
        if ((a.w.n_in & 7) == 0 && (ldk & 7) == 0) {
            if (a.w.n_in <= 512) {
                kx  = &q4k_pftc_x_512_entry<Q4_TC_NT>;
                gx  = (unsigned) ((n_xr + 7) / 8);
                lds = 0;
            } else if (a.w.n_in <= 2048) {
                kx = &q4k_pftc_x_2048_entry<Q4_TC_NT>;
                gx = (unsigned) ((n_xr + 1) / 2);
            } else if (a.w.n_in <= 8192) {
                kx = &q4k_pftc_x_8192_entry<Q4_TC_NT>;
                gx = (unsigned) n_xr;
            }
        }
#endif
        Q4_LAUNCH(kx, dim3(gx, 1u, 1u), dim3((unsigned) Q4_TC_NT), lds, s, xa);
        Q4G_CHECK(Q4G(GetLastError)());
    }
    // Stage 2: grouped MoE Tensor Core GEMM
    q4a_pf_tc pa{};
    pa.mm          = a_chk;
    if (pa.mm.max_slots <= 0) {
        const int64_t implied = (x_div > 1) ? ((int64_t) n_xr * (int64_t) x_div) : (int64_t) n_xr;
        if (implied > pa.mm.T && implied <= INT32_MAX) {
            pa.mm.max_slots = (int32_t) implied;
        }
    }
    pa.x16         = b.x16;
    pa.inv_cs      = b.inv_cs;
    pa.ldk         = ldk;
    pa.is_f8       = (a.w.type == q4::T_F8_E4M3) ? 1 : 0;
    pa.x_div       = x_div > 1 ? x_div : 1;
    pa.fuse_swiglu = fuse_sqrelu ? 2 : (fuse_swiglu ? 1 : 0);
    pa.clamp_limit = clamp_limit;
    pa.down_wts    = down_wts;
    pa.down_k0     = down_k0;
    pa.max_experts = eff_max_experts;
    pa.max_x_rows  = n_xr;

    void (*k)(const q4a_pf_tc) = nullptr;
    int    nt  = Q4_PFTC_NT;
    int    bm  = Q4_PFTC_BM;
#if defined(Q4_GPU_HIP)
    size_t lds = q4k_pf_tc_amd_lds();
#else
    size_t lds = q4k_pf_tc_lds();
#endif

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    const bool use_ampere = q4g_pf_tc_ampere_ready();
    if (use_ampere) {
        int cur_dev_a = 0;
        Q4G_CHECK(Q4G(GetDevice)(&cur_dev_a));
        const int amp_scale_cu = q4g_pf_tc_dev_scale_n_cu_cached(cur_dev_a);
        if (q4g_pf_tc_ampere_use_bm64(a.w.n_out, a.n_tiles, amp_scale_cu)) {
            nt = 128;
            bm = 64;
            switch (a.w.type) {
#    define Q4_CASE(T)                                                         \
        case q4::T_##T:                                                        \
            k   = &q4k_pftc_ampere_entry<128, 64, q4::T_##T>;                  \
            lds = q4k_pf_tc_ampere_lds<64, q4::T_##T>();                       \
            break;
                Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
                default:
                    throw q4::error("q4g_pf_tc: no decoder for type " + std::to_string(a.w.type));
            }
        } else {
            nt = Q4_PFTC_NT;
            bm = Q4_PFTC_A_BM;
            switch (a.w.type) {
#    define Q4_CASE(T)                                                         \
        case q4::T_##T:                                                        \
            k   = &q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_##T>; \
            lds = q4k_pf_tc_ampere_lds<Q4_PFTC_A_BM, q4::T_##T>();             \
            break;
                Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
                default:
                    throw q4::error("q4g_pf_tc: no decoder for type " + std::to_string(a.w.type));
            }
        }
    } else {
        if (a.w.n_out <= 512) {
            nt = 128;
            bm = 64;
            switch (a.w.type) {
#    define Q4_CASE(T)                                                         \
        case q4::T_##T:                                                        \
            k   = &q4k_pftc_volta_entry<128, 64, q4::T_##T>;                   \
            lds = q4k_pf_tc_volta_lds<128, 64, q4::T_##T>();                   \
            break;
                Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
                default:
                    throw q4::error("q4g_pf_tc: no decoder for type " + std::to_string(a.w.type));
            }
        } else {
            nt = Q4_PFTC_NT;
            bm = Q4_PFTC_A_BM;
            switch (a.w.type) {
#    define Q4_CASE(T)                                                         \
        case q4::T_##T:                                                        \
            k   = &q4k_pftc_volta_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_##T>;  \
            lds = q4k_pf_tc_volta_lds<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_##T>();  \
            break;
                Q4_WTYPES(Q4_CASE)
#    undef Q4_CASE
                default:
                    throw q4::error("q4g_pf_tc: no decoder for type " + std::to_string(a.w.type));
            }
        }
    }
#else
    {
        switch (a.w.type) {
#if defined(Q4_GPU_HIP)
#define Q4_CASE(T)                                            \
    case q4::T_##T:                                           \
        k   = &q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_##T>;    \
        lds = q4k_pf_tc_amd_lds_t<q4::T_##T>();               \
        break;
#else
#define Q4_CASE(T)                                            \
    case q4::T_##T:                                           \
        k = &q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_##T>;      \
        break;
#endif
            Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
            default:
                throw q4::error("q4g_pf_tc: no decoder for type " + std::to_string(a.w.type));
        }
    }
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    auto make_grid_u64 = [&](uint64_t n_out_u, uint64_t tile_m) -> dim3 {
        const uint64_t gx64 = (n_out_u + tile_m - 1ull) / tile_m;
        if (gx64 == 0ull || gx64 > 2147483647ull || a.n_tiles <= 0 || a.n_tiles > 65535) {
            throw q4::error("q4g_pf_tc: grid dimensions out of range");
        }
        return dim3(static_cast<unsigned>(gx64), static_cast<unsigned>(a.n_tiles), 1u);
    };
    if (a.n_tiles > 0 && a.w.type == q4::T_NVFP4) {
        const dim3     grid128 = make_grid_u64(static_cast<uint64_t>(a.w.n_out), 128ull);
        void (*knv)(const q4a_pf_tc) = nullptr;
        size_t ldsnv = 0u;
        if (a.T <= 16) {
            knv   = &q4k_pftc_wmma_bm128_bn16_entry<q4::T_NVFP4>;
            ldsnv = q4k_pf_tc_amd_lds_bn<128, 16, q4::T_NVFP4>();
        } else if (a.T <= 32) {
            knv   = &q4k_pftc_wmma_bm128_bn32_entry<q4::T_NVFP4>;
            ldsnv = q4k_pf_tc_amd_lds_bn<128, 32, q4::T_NVFP4>();
        } else {
            knv   = &q4k_pftc_wmma_bm128_bn64_entry<q4::T_NVFP4>;
            ldsnv = q4k_pf_tc_amd_lds_bn<128, 64, q4::T_NVFP4>();
        }
        Q4_LAUNCH(knv, grid128, dim3(256u), ldsnv, s, pa);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    if (a.n_tiles > 0) {
        void (*k16)(const q4a_pf_tc) = nullptr;
        void (*k32)(const q4a_pf_tc) = nullptr;
        size_t lds16 = 0u, lds32 = 0u;
        switch (a.w.type) {
#define Q4_CASE(T)                                                         case q4::T_##T:                                                            k16   = &q4k_pftc_wmma_bn16_entry<128, q4::T_##T>;                     lds16 = q4k_pf_tc_amd_lds_bn<64, 16, q4::T_##T>();                     k32   = &q4k_pftc_wmma_bn32_entry<128, q4::T_##T>;                     lds32 = q4k_pf_tc_amd_lds_bn<64, 32, q4::T_##T>();                     break;
            Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
            default: break;
        }
        if (k16 != nullptr) {
            int cur_dev = 0;
            Q4G_CHECK(Q4G(GetDevice)(&cur_dev));
            const bool is_iq_bm128 = (a.w.type == q4::T_IQ2_XXS || a.w.type == q4::T_IQ1_S ||
                                      a.w.type == q4::T_IQ2_XS || a.w.type == q4::T_IQ2_S ||
                                      a.w.type == q4::T_IQ3_XXS || a.w.type == q4::T_IQ3_S ||
                                      a.w.type == q4::T_MXFP4);
            if (is_iq_bm128) {
                void (*k16_128)(const q4a_pf_tc) = nullptr;
                void (*k32_128)(const q4a_pf_tc) = nullptr;
                void (*k64_128)(const q4a_pf_tc) = nullptr;
                size_t lds16_128 = 0u, lds32_128 = 0u, lds64_128 = 0u;
                switch (a.w.type) {
#define Q4_IQ128(T)                                                                    \
    case q4::T_##T:                                                                    \
        k16_128   = &q4k_pftc_wmma_bm128_bn16_entry<q4::T_##T>;                        \
        lds16_128 = q4k_pf_tc_amd_lds_bn<128, 16, q4::T_##T>();                        \
        k32_128   = &q4k_pftc_wmma_bm128_bn32_entry<q4::T_##T>;                        \
        lds32_128 = q4k_pf_tc_amd_lds_bn<128, 32, q4::T_##T>();                        \
        k64_128   = &q4k_pftc_wmma_bm128_bn64_entry<q4::T_##T>;                        \
        lds64_128 = q4k_pf_tc_amd_lds_bn<128, 64, q4::T_##T>();                        \
        break;
                    Q4_IQ128(IQ2_XXS)
                    Q4_IQ128(IQ1_S)
                    Q4_IQ128(IQ2_XS)
                    Q4_IQ128(IQ2_S)
                    Q4_IQ128(IQ3_XXS)
                    Q4_IQ128(IQ3_S)
                    Q4_IQ128(MXFP4)
#undef Q4_IQ128
                    default: break;
                }
                const bool ok16 = q4g_pf_tc_hip_kernel_ready(cur_dev, (const void *) k16_128, 256, lds16_128);
                const bool ok32 = (a.T <= 16) || q4g_pf_tc_hip_kernel_ready(cur_dev, (const void *) k32_128, 256, lds32_128);
                const bool ok64 = (a.T <= 32) || q4g_pf_tc_hip_kernel_ready(cur_dev, (const void *) k64_128, 256, lds64_128);
                if (ok16 && ok32 && ok64) {
                    const dim3 grid128 = make_grid_u64(static_cast<uint64_t>(a.w.n_out), 128ull);
                    // 3-pass: low-VGPR BM=128 BN=16 for ncol 1..16 + BN=32 for 17..32 + BN=64 for 33..64.
                    q4a_pf_tc pa16 = pa;
                    pa16.min_ncol  = 1;
                    pa16.max_ncol  = 16;
                    Q4_LAUNCH(k16_128, grid128, dim3(256u), lds16_128, s, pa16);
                    Q4G_CHECK(Q4G(GetLastError)());
                    if (a.T > 16) {
                        q4a_pf_tc pa32 = pa;
                        pa32.min_ncol  = 17;
                        pa32.max_ncol  = 32;
                        Q4_LAUNCH(k32_128, grid128, dim3(256u), lds32_128, s, pa32);
                        Q4G_CHECK(Q4G(GetLastError)());
                    }
                    if (a.T > 32) {
                        q4a_pf_tc pa64 = pa;
                        pa64.min_ncol  = 33;
                        pa64.max_ncol  = 64;
                        Q4_LAUNCH(k64_128, grid128, dim3(256u), lds64_128, s, pa64);
                        Q4G_CHECK(Q4G(GetLastError)());
                    }
                    return;
                }
            }
            const bool use_bm128 = (a.w.type == q4::T_IQ2_XXS);
            const dim3 grid_s    = make_grid_u64(static_cast<uint64_t>(a.w.n_out), use_bm128 ? 128ull : 64ull);
            const unsigned nt_s = use_bm128 ? 256u : 128u;
            if (use_bm128) {
                k16   = &q4k_pftc_wmma_bm128_bn16_entry<q4::T_IQ2_XXS>;
                lds16 = q4k_pf_tc_amd_lds_bn<128, 16, q4::T_IQ2_XXS>();
                k32   = &q4k_pftc_wmma_bm128_bn32_entry<q4::T_IQ2_XXS>;
                lds32 = q4k_pf_tc_amd_lds_bn<128, 32, q4::T_IQ2_XXS>();
            }
            // B06: Preflight ALL required HIP tile functions (BN16, BN32 if T>16, BN64 if T>32)
            // against actual block size and LDS before launching the first tile.
            const bool h16_ok = q4g_pf_tc_hip_kernel_ready(cur_dev, (const void *) k16, (int) nt_s, lds16);
            const bool h32_ok = (a.T <= 16) || q4g_pf_tc_hip_kernel_ready(cur_dev, (const void *) k32, (int) nt_s, lds32);
            const bool h64_ok = (a.T <= 32) || q4g_pf_tc_hip_kernel_ready(cur_dev, (const void *) k, nt, lds);
            if (q4g_pf_tc_tile_preflight_ok(a.T, h16_ok, h32_ok, h64_ok)) {
                q4a_pf_tc pa16 = pa;
                pa16.min_ncol  = 1;
                pa16.max_ncol  = 16;
                Q4_LAUNCH(k16, grid_s, dim3(nt_s), lds16, s, pa16);
                Q4G_CHECK(Q4G(GetLastError)());
                if (a.T > 16) {
                    q4a_pf_tc pa32 = pa;
                    pa32.min_ncol  = 17;
                    pa32.max_ncol  = 32;
                    Q4_LAUNCH(k32, grid_s, dim3(nt_s), lds32, s, pa32);
                    Q4G_CHECK(Q4G(GetLastError)());
                }
                if (a.T > 32) {
                    pa.min_ncol = 33;
                    pa.max_ncol = 64;
                    const dim3 grid = make_grid_u64(static_cast<uint64_t>(a.w.n_out), static_cast<uint64_t>(bm));
                    Q4_LAUNCH(k, grid, dim3((unsigned) nt), lds, s, pa);
                    Q4G_CHECK(Q4G(GetLastError)());
                }
                return;
            }
        }
    }
    {
        int cur_dev = 0;
        Q4G_CHECK(Q4G(GetDevice)(&cur_dev));
        if (!q4g_pf_tc_hip_kernel_ready(cur_dev, (const void *) k, nt, lds)) {
            throw q4::error("q4g_pf_tc: selected HIP WMMA kernel image unavailable for block/LDS limits");
        }
    }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (!use_ampere) {
        int cur_dev = 0;
        Q4G_CHECK(Q4G(GetDevice)(&cur_dev));
        const int cur_cc = q4g_pf_tc_dev_cc_cached(cur_dev);
        static const int32_t volta_narrow_max_t = []() -> int32_t {
            const char *ev = std::getenv("MAYA_Q4_VOLTA_NARROW_MAX_T");
            if (ev && ev[0]) return std::atoi(ev);
            return 32;
        }();
        if (a.n_tiles > 0 && a.T <= volta_narrow_max_t && cur_cc == 70 && q4g_pf_tc_volta_type_ok(a.w.type)) {
            void (*k16)(const q4a_pf_tc) = nullptr;
            void (*k32)(const q4a_pf_tc) = nullptr;
            size_t lds16 = 0u, lds32 = 0u;
            if (bm == 64) {
                switch (a.w.type) {
#    define Q4_VBN_CASE(T)                                                                    \
        case q4::T_##T:                                                                       \
            k16   = &q4k_pftc_volta_bn_entry<128, 64, 16, q4::T_##T>;                         \
            lds16 = q4k_pf_tc_volta_bn_lds<128, 64, 16, q4::T_##T>();                         \
            k32   = &q4k_pftc_volta_bn_entry<128, 64, 32, q4::T_##T>;                         \
            lds32 = q4k_pf_tc_volta_bn_lds<128, 64, 32, q4::T_##T>();                         \
            break;
                    Q4_VBN_CASE(IQ2_XXS)
                    Q4_VBN_CASE(IQ2_XS)
                    Q4_VBN_CASE(IQ2_S)
                    Q4_VBN_CASE(IQ3_XXS)
                    Q4_VBN_CASE(IQ3_S)
                    Q4_VBN_CASE(MXFP4)
                    Q4_VBN_CASE(Q3_K)
                    Q4_VBN_CASE(Q4_K)
                    Q4_VBN_CASE(Q6_K)
                    Q4_VBN_CASE(Q8_0)
                    Q4_VBN_CASE(Q4_0)
#    undef Q4_VBN_CASE
                    default: break;
                }
            } else {
                switch (a.w.type) {
#    define Q4_VBN_CASE(T)                                                                    \
        case q4::T_##T:                                                                       \
            k16   = &q4k_pftc_volta_bn_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, 16, q4::T_##T>;        \
            lds16 = q4k_pf_tc_volta_bn_lds<Q4_PFTC_NT, Q4_PFTC_A_BM, 16, q4::T_##T>();        \
            k32   = &q4k_pftc_volta_bn_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, 32, q4::T_##T>;        \
            lds32 = q4k_pf_tc_volta_bn_lds<Q4_PFTC_NT, Q4_PFTC_A_BM, 32, q4::T_##T>();        \
            break;
                    Q4_VBN_CASE(IQ2_XXS)
                    Q4_VBN_CASE(IQ2_XS)
                    Q4_VBN_CASE(IQ2_S)
                    Q4_VBN_CASE(IQ3_XXS)
                    Q4_VBN_CASE(IQ3_S)
                    Q4_VBN_CASE(MXFP4)
                    Q4_VBN_CASE(Q3_K)
                    Q4_VBN_CASE(Q4_K)
                    Q4_VBN_CASE(Q6_K)
                    Q4_VBN_CASE(Q8_0)
                    Q4_VBN_CASE(Q4_0)
#    undef Q4_VBN_CASE
                    default: break;
                }
            }
            // J13 / B06: Preflight ALL required tile images (BN=16, BN=32 if T>16, AND BN=64 if T>32)
            // against exact block size `nt` and shared-memory attributes BEFORE launching the first tile.
            const bool k16_ok = (k16 != nullptr) &&
                                q4g_pf_tc_volta_kernel_ready(cur_dev, (const void *) k16, 70, 75, lds16, nt);
            const bool k32_ok = (a.T <= 16) || ((k32 != nullptr) &&
                                q4g_pf_tc_volta_kernel_ready(cur_dev, (const void *) k32, 70, 75, lds32, nt));
            const bool k64_ok = (a.T <= 32) ||
                                q4g_pf_tc_volta_kernel_ready(cur_dev, (const void *) k, 70, 80, lds, nt);
            if (q4g_pf_tc_volta_narrow_policy(cur_cc, use_ampere, a.n_tiles > 0, a.w.type, k16_ok, k32_ok) &&
                q4g_pf_tc_tile_preflight_ok(a.T, k16_ok, k32_ok, k64_ok)) {
                const dim3 grid((unsigned) ((a.w.n_out + bm - 1) / bm), (unsigned) a.n_tiles, 1u);
                q4a_pf_tc pa16 = pa;
                pa16.min_ncol  = 1;
                pa16.max_ncol  = 16;
                Q4_LAUNCH(k16, grid, dim3((unsigned) nt), lds16, s, pa16);
                Q4G_CHECK(Q4G(GetLastError)());
                if (a.T > 16) {
                    q4a_pf_tc pa32 = pa;
                    pa32.min_ncol  = 17;
                    pa32.max_ncol  = 32;
                    Q4_LAUNCH(k32, grid, dim3((unsigned) nt), lds32, s, pa32);
                    Q4G_CHECK(Q4G(GetLastError)());
                }
                if (a.T > 32) {
                    pa.min_ncol = 33;
                    pa.max_ncol = 64;
                    Q4_LAUNCH(k, grid, dim3((unsigned) nt), lds, s, pa);
                    Q4G_CHECK(Q4G(GetLastError)());
                }
                return;
            }
        }
        if (!q4g_pf_tc_volta_kernel_ready(cur_dev, (const void *) k, 70, 80, lds, nt)) {
            throw q4::error("q4g_pf_tc: selected Volta kernel image unavailable on device for block/LDS limits");
        }
    } else {
        int cur_dev = 0;
        Q4G_CHECK(Q4G(GetDevice)(&cur_dev));
        if (!q4g_pf_tc_ampere_kernel_ready(cur_dev, (const void *) k, lds, nt)) {
            throw q4::error("q4g_pf_tc: selected Ampere kernel image unavailable on device for block/LDS limits");
        }
    }
#endif
    const uint64_t gx_def = (static_cast<uint64_t>(a.w.n_out) + static_cast<uint64_t>(bm) - 1ull) /
                            static_cast<uint64_t>(bm);
    if (gx_def == 0ull || gx_def > 2147483647ull || a.n_tiles <= 0 || a.n_tiles > 65535) {
        throw q4::error("q4g_pf_tc: grid dimensions out of range");
    }
    const dim3 grid(static_cast<unsigned>(gx_def), static_cast<unsigned>(a.n_tiles), 1u);
    Q4_LAUNCH(k, grid, dim3((unsigned) nt), lds, s, pa);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_pf_tc_q4_0_imma_gu(q4g_stream_t s, const q4_wdesc & w_g, const q4_wdesc & w_u, const float * x, int32_t ldx,
                            int32_t x_rows, int32_t x_div, float * out, int32_t ldy, int32_t T_slots,
                            const int32_t * cols, const int32_t * tiles, int32_t n_tiles, float clamp_limit,
                            const q4g_tc_bufs & b, int32_t max_experts) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (w_g.n_out <= 0 || n_tiles <= 0 || x_rows <= 0 || T_slots <= 0) return;
    if (max_experts <= 0 || tiles == nullptr || cols == nullptr || x == nullptr || out == nullptr ||
        ldx < w_g.n_in || ldy < w_g.n_out) {
        throw q4::error("q4g_pf_tc_q4_0_imma_gu: invalid arguments or missing max_experts");
    }
    const size_t xq_b = ((size_t) x_rows * (size_t) w_g.n_in + 15u) & ~size_t(15u);
    int8_t *     xq   = reinterpret_cast<int8_t *>(b.x16);
    float *      xd   = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(b.x16) + xq_b);
    {
        q4a_pftc_x_q8 qa{};
        qa.x      = x;
        qa.xq     = xq;
        qa.xd     = xd;
        qa.ldx    = ldx;
        qa.n_in   = w_g.n_in;
        qa.n_rows = x_rows;
        const int tot_b = x_rows * (w_g.n_in >> 5);
        const unsigned gx = (unsigned) ((tot_b + 7) / 8);
        Q4_LAUNCH((&q4k_pftc_x_q8_p1_entry<256>), dim3(gx > 0u ? gx : 1u, 1u, 1u), dim3(256u), 0u, s, qa);
        Q4G_CHECK(Q4G(GetLastError)());
    }
    q4a_pftc_q4_imma pa{};
    pa.w_g         = w_g;
    pa.w_u         = w_u;
    pa.xq          = xq;
    pa.xd          = xd;
    pa.cols        = cols;
    pa.tiles       = tiles;
    pa.y           = out;
    pa.ldy         = ldy;
    pa.T_slots     = T_slots;
    pa.n_tiles     = n_tiles;
    pa.x_div       = x_div > 1 ? x_div : 1;
    pa.clamp_limit = clamp_limit;
    pa.scale_g     = w_g.scale;
    pa.scale_u     = w_u.scale;
    pa.max_experts = max_experts;
    pa.max_x_rows  = x_rows;
    // Per-device PreferredSharedMemoryCarveout is configured up front in q4g_pf_tc_check()
    // before any CUDA Graph capture (W3).
    constexpr size_t lds_gu = 2u * 2u * ((size_t) (64 * 32 * 2 + 32 * 32) + (size_t) (64 * 2 + 32) * sizeof(float)) +
                              2u * 32u * sizeof(int32_t);
    const dim3 grid((unsigned) ((w_g.n_out + 63) / 64), (unsigned) n_tiles, 1u);
    Q4_LAUNCH((&q4k_pftc_q4_0_imma_gu_entry<128>), grid, dim3(128u), lds_gu, s, pa);
    Q4G_CHECK(Q4G(GetLastError)());
#else
    (void) s; (void) w_g; (void) w_u; (void) x; (void) ldx; (void) x_rows; (void) x_div;
    (void) out; (void) ldy; (void) T_slots; (void) cols; (void) tiles; (void) n_tiles;
    (void) clamp_limit; (void) b; (void) max_experts;
#endif
}

void q4g_pf_tc_q4_0_imma_down(q4g_stream_t s, const q4_wdesc & w_d, const float * act, int32_t lda, int32_t T_slots,
                              const int32_t * cols, const int32_t * tiles, int32_t n_tiles, const float * down_wts,
                              int32_t down_k0, float * out, int32_t ldo, bool apply_w_scale, const q4g_tc_bufs & b,
                              uint16_t * out_bf16, int32_t max_experts) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (w_d.n_out <= 0 || n_tiles <= 0 || T_slots <= 0 || down_k0 <= 0) return;
    if (max_experts <= 0 || tiles == nullptr || cols == nullptr || act == nullptr || (out == nullptr && out_bf16 == nullptr) ||
        lda < w_d.n_in || ldo < w_d.n_out) {
        throw q4::error("q4g_pf_tc_q4_0_imma_down: invalid arguments or missing max_experts");
    }
    const size_t xq_b = ((size_t) T_slots * (size_t) w_d.n_in + 15u) & ~size_t(15u);
    int8_t *     xq   = reinterpret_cast<int8_t *>(b.x16);
    float *      xd   = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(b.x16) + xq_b);
    {
        q4a_pftc_x_q8 qa{};
        qa.x      = act;
        qa.xq     = xq;
        qa.xd     = xd;
        qa.ldx    = lda;
        qa.n_in   = w_d.n_in;
        qa.n_rows = T_slots;
        const int tot_b = T_slots * (w_d.n_in >> 5);
        const unsigned gx = (unsigned) ((tot_b + 7) / 8);
        Q4_LAUNCH((&q4k_pftc_x_q8_p1_entry<256>), dim3(gx > 0u ? gx : 1u, 1u, 1u), dim3(256u), 0u, s, qa);
        Q4G_CHECK(Q4G(GetLastError)());
    }
    q4a_pftc_q4_imma pa{};
    pa.w_g         = w_d;
    pa.xq          = xq;
    pa.xd          = xd;
    pa.cols        = cols;
    pa.tiles       = tiles;
    pa.down_wts    = down_wts;
    pa.y           = out;
    pa.y_bf16      = out_bf16;
    pa.ldy         = ldo;
    pa.T_slots     = T_slots;
    pa.n_tiles     = n_tiles;
    pa.x_div       = 1;
    pa.down_k0     = down_k0;
    pa.scale_g     = apply_w_scale ? w_d.scale : 1.0f;
    pa.max_experts = max_experts;
    pa.max_x_rows  = T_slots;
    // Per-device PreferredSharedMemoryCarveout is configured up front in q4g_pf_tc_check()
    // before any CUDA Graph capture (W3).
    if (w_d.n_in == 192 && w_d.row_bytes == 108u && w_d.n_out >= 256 && (((uintptr_t) w_d.data & 3u) == 0u) &&
        ((w_d.expert_stride & 3u) == 0u)) {
        constexpr size_t lds_nb6_128 = (size_t) (6 * 128 * 32) + (size_t) (6 * 128) * sizeof(float) + 13824u +
                                       (size_t) (6 * 32) * sizeof(float) + 32u * sizeof(int32_t);
        const dim3 grid((unsigned) ((w_d.n_out + 127) / 128), (unsigned) n_tiles, 1u);
        Q4_LAUNCH((&q4k_pftc_q4_0_imma_down_nb6_entry<256>), grid, dim3(256u), lds_nb6_128, s, pa);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    constexpr size_t lds_dn_gen = 2u * 2u * ((size_t) (64 * 32 + 32 * 32) + (size_t) (64 + 32) * sizeof(float)) +
                                  32u * sizeof(int32_t);
    constexpr size_t lds_dn_nb6 = (size_t) (6 * 64 * 32) + (size_t) (6 * 64) * sizeof(float) + 6912u +
                                  (size_t) (6 * 32) * sizeof(float) + 32u * sizeof(int32_t);
    const size_t lds_dn = (w_d.n_in == 192 && w_d.row_bytes == 108u) ? lds_dn_nb6 : lds_dn_gen;
    const dim3 grid((unsigned) ((w_d.n_out + 63) / 64), (unsigned) n_tiles, 1u);
    Q4_LAUNCH((&q4k_pftc_q4_0_imma_down_entry<128>), grid, dim3(128u), lds_dn, s, pa);
    Q4G_CHECK(Q4G(GetLastError)());
#else
    (void) s; (void) w_d; (void) act; (void) lda; (void) T_slots; (void) cols; (void) tiles; (void) n_tiles;
    (void) down_wts; (void) down_k0; (void) out; (void) ldo; (void) apply_w_scale; (void) b; (void) out_bf16;
    (void) max_experts;
#endif
}

// N08: Fixed-size bounded per-device atomic counter array (zero production allocation or unbounded history).
static constexpr int         kPftcMaxTrackedDevices = 64;
static std::atomic<uint64_t> g_pftc_check_invocations{0};
static std::atomic<uint64_t> g_pftc_checked_dev_counts[kPftcMaxTrackedDevices];
static std::atomic<int>      g_pftc_test_fail_dev{-1};

void q4g_pf_tc_test_set_fail_dev(int dev) {
    g_pftc_test_fail_dev.store(dev, std::memory_order_release);
}

uint64_t q4g_pf_tc_check_invocations() {
    return g_pftc_check_invocations.load(std::memory_order_relaxed);
}

uint64_t q4g_pf_tc_checked_device_count(int dev) {
    if (dev < 0 || dev >= kPftcMaxTrackedDevices) return 0ull;
    return g_pftc_checked_dev_counts[dev].load(std::memory_order_relaxed);
}

std::vector<int> q4g_pf_tc_checked_devices() {
    std::vector<int> out;
    for (int d = 0; d < kPftcMaxTrackedDevices; ++d) {
        if (g_pftc_checked_dev_counts[d].load(std::memory_order_relaxed) > 0ull) {
            out.push_back(d);
        }
    }
    return out;
}

void q4g_pf_tc_reset_check_invocations() {
    g_pftc_check_invocations.store(0, std::memory_order_relaxed);
    for (int d = 0; d < kPftcMaxTrackedDevices; ++d) {
        g_pftc_checked_dev_counts[d].store(0, std::memory_order_relaxed);
    }
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
void q4g_pf_tc_gu(q4g_stream_t s, const q4a_mm & a, const q4_wdesc & w_up, const q4g_tc_bufs & b, bool reuse_x,
                  int32_t x_div, int32_t x_rows, int32_t max_experts) {
    const int32_t eff_max_experts = (max_experts > 0) ? max_experts : a.max_experts;
    q4a_mm a_chk = a;
    a_chk.max_experts = eff_max_experts;
    q4a_check_pf_gemm(a_chk, "gemm_pf_tc_gu");
    if (a.w.n_out <= 0) {
        return;
    }
    const int32_t ldk  = q4k_tc_ldk(a.w.n_in);
    const int32_t n_xr = (x_rows > 0) ? x_rows : ((x_div > 1) ? ((a.T + x_div - 1) / x_div) : a.T);
    if (!reuse_x) {
        q4a_tc_x xa{};
        xa.x      = a.x;
        xa.ldx    = a.ldx;
        xa.n_in   = a.w.n_in;
        xa.ldk    = ldk;
        xa.T      = n_xr;
        xa.x16    = b.x16;
        xa.x16_lo = nullptr;
        xa.inv_cs = b.inv_cs;
        auto *   kx  = &q4k_pftc_x_entry<Q4_TC_NT>;
        unsigned gx  = (unsigned) n_xr;
        size_t   lds = 16 * sizeof(float);
        if ((a.w.n_in & 7) == 0 && (ldk & 7) == 0) {
            if (a.w.n_in <= 512) {
                kx  = &q4k_pftc_x_512_entry<Q4_TC_NT>;
                gx  = (unsigned) ((n_xr + 7) / 8);
                lds = 0;
            } else if (a.w.n_in <= 2048) {
                kx = &q4k_pftc_x_2048_entry<Q4_TC_NT>;
                gx = (unsigned) ((n_xr + 1) / 2);
            } else if (a.w.n_in <= 8192) {
                kx = &q4k_pftc_x_8192_entry<Q4_TC_NT>;
                gx = (unsigned) n_xr;
            }
        }
        Q4_LAUNCH(kx, dim3(gx, 1u, 1u), dim3((unsigned) Q4_TC_NT), lds, s, xa);
        Q4G_CHECK(Q4G(GetLastError)());
    }
    q4a_pf_tc_gu pa{};
    pa.mm          = a_chk;
    pa.w_up        = w_up;
    pa.x16         = b.x16;
    pa.inv_cs      = b.inv_cs;
    pa.ldk         = ldk;
    pa.is_f8_g     = (a.w.type == q4::T_F8_E4M3) ? 1 : 0;
    pa.is_f8_u     = (w_up.type == q4::T_F8_E4M3) ? 1 : 0;
    pa.x_div       = x_div > 1 ? x_div : 1;
    pa.max_experts = eff_max_experts;

    void (*k)(const q4a_pf_tc_gu) = nullptr;
    switch (a.w.type) {
#define Q4_CASE(T)                                               \
    case q4::T_##T:                                              \
        k = &q4k_pftc_wmma_gu_entry<Q4_PFTC_NT, q4::T_##T>;      \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_pf_tc_gu: no decoder for type " + std::to_string(a.w.type));
    }
    const size_t lds = q4k_pf_tc_amd_gu_lds();
    const dim3   grid((unsigned) ((a.w.n_out + 63) / 64), (unsigned) a.n_tiles, 1u);
    Q4_LAUNCH(k, grid, dim3((unsigned) Q4_PFTC_NT), lds, s, pa);
    Q4G_CHECK(Q4G(GetLastError)());
}
#endif

void q4g_pf_tc_check() {
    // B06: Propagate failed device query instead of swallowing it.
    int dev = -1;
    Q4G_CHECK(Q4G(GetDevice)(&dev));
    g_pftc_check_invocations.fetch_add(1, std::memory_order_relaxed);
    if (dev >= 0 && dev < kPftcMaxTrackedDevices) {
        g_pftc_checked_dev_counts[dev].fetch_add(1, std::memory_order_relaxed);
    }
    if (g_pftc_test_fail_dev.load(std::memory_order_acquire) == dev) {
        throw q4::error("q4g_pf_tc_check: injected startup check failure on device " + std::to_string(dev));
    }
    q4g_check_kernel(&q4k_pftc_x_entry<Q4_TC_NT>, Q4_TC_NT, "q4k_pftc_x_to_f16<256>");
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_pftc_x_512_entry<Q4_TC_NT>, Q4_TC_NT, "q4k_pftc_x_512<256>");
    q4g_check_kernel(&q4k_pftc_x_2048_entry<Q4_TC_NT>, Q4_TC_NT, "q4k_pftc_x_2048<256>");
    q4g_check_kernel(&q4k_pftc_x_8192_entry<Q4_TC_NT>, Q4_TC_NT, "q4k_pftc_x_8192<256>");
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    define Q4_CHECK_SET(T)                                                                                            \
        q4g_pf_tc_set_carveout_pref((const void *) &q4k_pftc_volta_entry<128, 64, q4::T_##T>);                         \
        q4g_pf_tc_set_carveout_pref((const void *) &q4k_pftc_volta_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_##T>);        \
        q4g_pf_tc_set_carveout_pref((const void *) &q4k_pftc_ampere_entry<128, 64, q4::T_##T>);                        \
        q4g_pf_tc_set_carveout_pref((const void *) &q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_##T>);
    Q4_WTYPES(Q4_CHECK_SET)
#    undef Q4_CHECK_SET
    if (q4g_pf_tc_ampere_ready()) {
        q4g_pf_tc_set_carveout_pref((const void *) &q4k_pftc_q4_0_imma_gu_entry<128>);
        q4g_pf_tc_set_carveout_pref((const void *) &q4k_pftc_q4_0_imma_down_entry<128>);
        q4g_pf_tc_set_carveout_pref((const void *) &q4k_pftc_q4_0_imma_down_nb6_entry<256>);
        q4g_check_kernel(&q4k_pftc_x_q8_p1_entry<256>, 256, "q4k_pftc_x_q8_p1<256>");
        q4g_check_kernel(&q4k_pftc_q4_0_imma_gu_entry<128>, 128, "q4k_pftc_q4_0_imma_gu<128>");
        q4g_check_kernel(&q4k_pftc_q4_0_imma_down_entry<128>, 128, "q4k_pftc_q4_0_imma_down<128>");
        q4g_check_kernel(&q4k_pftc_q4_0_imma_down_nb6_entry<256>, 256, "q4k_pftc_q4_0_imma_down_nb6<256>");
        q4g_check_kernel(&q4k_pftc_ampere_entry<128, 64, q4::T_IQ4_XS>, 128, "q4k_pf_tc_ampere<128, 64, IQ4_XS>");
        q4g_check_kernel(&q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_IQ4_XS>, Q4_PFTC_NT,
                         "q4k_pf_tc_ampere<256, 128, IQ4_XS>");
        q4g_check_kernel(&q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_Q4_K>, Q4_PFTC_NT,
                         "q4k_pf_tc_ampere<256, 128, Q4_K>");
        q4g_check_kernel(&q4k_pftc_ampere_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_IQ3_S>, Q4_PFTC_NT,
                         "q4k_pf_tc_ampere<256, 128, IQ3_S>");
    } else if (q4g_pf_tc_supported()) {
        q4g_check_kernel(&q4k_pftc_volta_entry<128, 64, q4::T_IQ1_S>, 128, "q4k_pf_tc_volta<128, 64, IQ1_S>");
        q4g_check_kernel(&q4k_pftc_volta_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_IQ2_XXS>, Q4_PFTC_NT,
                         "q4k_pf_tc_volta<256, 128, IQ2_XXS>");
        q4g_check_kernel(&q4k_pftc_volta_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, q4::T_Q4_K>, Q4_PFTC_NT,
                         "q4k_pf_tc_volta<256, 128, Q4_K>");
        int cur_dev = 0;
        Q4G_CHECK(Q4G(GetDevice)(&cur_dev));
        if (q4g_query_device(cur_dev).cc == 70) {
            // B06: Probe optional narrow-tile entries non-throwingly (degrade on cap miss; propagate fatal errors).
#    define Q4_VBN_CHECK(T)                                                                                              \
        (void) q4g_pf_tc_probe_optional_kernel((const void *) &q4k_pftc_volta_bn_entry<128, 64, 16, q4::T_##T>, 128);    \
        (void) q4g_pf_tc_probe_optional_kernel((const void *) &q4k_pftc_volta_bn_entry<128, 64, 32, q4::T_##T>, 128);    \
        (void) q4g_pf_tc_probe_optional_kernel((const void *) &q4k_pftc_volta_bn_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, 16, q4::T_##T>,\
                                               Q4_PFTC_NT);                                                              \
        (void) q4g_pf_tc_probe_optional_kernel((const void *) &q4k_pftc_volta_bn_entry<Q4_PFTC_NT, Q4_PFTC_A_BM, 32, q4::T_##T>,\
                                               Q4_PFTC_NT);
            Q4_VBN_CHECK(IQ2_XXS)
            Q4_VBN_CHECK(IQ2_XS)
            Q4_VBN_CHECK(IQ2_S)
            Q4_VBN_CHECK(IQ3_XXS)
            Q4_VBN_CHECK(IQ3_S)
            Q4_VBN_CHECK(MXFP4)
            Q4_VBN_CHECK(Q3_K)
            Q4_VBN_CHECK(Q4_K)
            Q4_VBN_CHECK(Q6_K)
            Q4_VBN_CHECK(Q8_0)
            Q4_VBN_CHECK(Q4_0)
#    undef Q4_VBN_CHECK
        }
    }
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (q4g_pf_tc_supported()) {
        q4g_check_kernel(&q4k_pftc_wmma_bn16_entry<128, q4::T_IQ2_XXS>, 128, "q4k_pf_tc_wmma_bn16<128, IQ2_XXS>");
        q4g_check_kernel(&q4k_pftc_wmma_bn32_entry<128, q4::T_IQ2_XXS>, 128, "q4k_pf_tc_wmma_bn32<128, IQ2_XXS>");
        q4g_check_kernel(&q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_IQ1_S>, Q4_PFTC_NT, "q4k_pf_tc_wmma<256, IQ1_S>");
        q4g_check_kernel(&q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_IQ2_XXS>, Q4_PFTC_NT, "q4k_pf_tc_wmma<256, IQ2_XXS>");
        q4g_check_kernel(&q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_Q4_K>, Q4_PFTC_NT, "q4k_pf_tc_wmma<256, Q4_K>");
        q4g_check_kernel(&q4k_pftc_wmma_gu_entry<Q4_PFTC_NT, q4::T_Q4_K>, Q4_PFTC_NT, "q4k_pf_tc_wmma_gu<256, Q4_K>");
        q4g_check_kernel(&q4k_pftc_wmma_gu_entry<Q4_PFTC_NT, q4::T_Q5_K>, Q4_PFTC_NT, "q4k_pf_tc_wmma_gu<256, Q5_K>");
        q4g_check_kernel(&q4k_pftc_wmma_gu_entry<Q4_PFTC_NT, q4::T_IQ4_NL>, Q4_PFTC_NT, "q4k_pf_tc_wmma_gu<256, IQ4_NL>");
        q4g_check_kernel(&q4k_pftc_wmma_bm128_bn16_entry<q4::T_NVFP4>, 256, "q4k_pf_tc_wmma_bm128_bn16<256, NVFP4>");
        q4g_check_kernel(&q4k_pftc_wmma_bm128_bn32_entry<q4::T_NVFP4>, 256, "q4k_pf_tc_wmma_bm128_bn32<256, NVFP4>");
        q4g_check_kernel(&q4k_pftc_wmma_bm128_bn64_entry<q4::T_NVFP4>, 256, "q4k_pf_tc_wmma_bm128_bn64<256, NVFP4>");
#define Q4_CHK_BM128(T)                                                                                              \
        q4g_check_kernel(&q4k_pftc_wmma_bm128_bn16_entry<q4::T_##T>, 256, "q4k_pf_tc_wmma_bm128_bn16<256, " #T ">"); \
        q4g_check_kernel(&q4k_pftc_wmma_bm128_bn32_entry<q4::T_##T>, 256, "q4k_pf_tc_wmma_bm128_bn32<256, " #T ">"); \
        q4g_check_kernel(&q4k_pftc_wmma_bm128_bn64_entry<q4::T_##T>, 256, "q4k_pf_tc_wmma_bm128_bn64<256, " #T ">");
        Q4_CHK_BM128(IQ2_XXS)
        Q4_CHK_BM128(IQ1_S)
        Q4_CHK_BM128(IQ2_XS)
        Q4_CHK_BM128(IQ2_S)
        Q4_CHK_BM128(IQ3_XXS)
        Q4_CHK_BM128(IQ3_S)
        Q4_CHK_BM128(MXFP4)
#undef Q4_CHK_BM128
    }
#endif
}
