// include/strata/core/green_ctx.hpp - opt-in two-way disjoint CUDA Green Context partition (#8962).
//
// On Blackwell (sm_120), pairing the primary context (all SMs) with a green context serializes
// because the primary context still overlaps the green context SM mask. Splitting the device into
// TWO disjoint 8-SM-aligned green contexts (prefill + decode) and capturing decode CUDA graphs
// directly on decode green streams lets concurrent prompt prefill and batch decode overlap on
// dedicated SM partitions with bounded inter-token latency.
//
// Disjoint 8-SM-aligned two-way Green Context partition inspiration:
//   MIT PcificLtd/perence (https://github.com/PcificLtd/perence)
//
// Self-contained header-only implementation dynamically resolving CUDA driver symbols
// (libcuda.so.1 / nvcuda.dll), so non-CUDA backends (HIP, Metal, SYCL, CPU-only) and older
// CUDA toolkits (< 12.4) build with zero extra link dependencies and keep unset defaults invariant.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <type_traits>

#if !defined(STRATA_GREEN_CTX_FORCE_STUB) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(STRATA_GPU_METAL)
#if defined(__has_include)
#if __has_include(<cuda_runtime.h>) && __has_include(<cuda.h>)
#include <cuda_runtime.h>
#include <cuda.h>
#endif
#endif
#endif

#if !defined(STRATA_GREEN_CTX_FORCE_STUB) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(STRATA_GPU_METAL) && \
    defined(CUDART_VERSION) && (CUDART_VERSION >= 12040) && defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
#define STRATA_HAVE_CUDA_GREEN_CTX 1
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
#endif
#else
#define STRATA_HAVE_CUDA_GREEN_CTX 0
#endif

namespace strata::core {

/// Minimum SM partition alignment for Blackwell (sm_120) and Hopper/Ada Green Contexts.
inline constexpr int kGreenMinPartitionSms = 8;

// CUDA 12 headers expose only smCount. Even with newer headers, an older
// driver cannot supply the extra fields. The driver validates the split.
template <typename Sm, typename = void>
inline constexpr bool kGreenHasAlignment = false;

template <typename Sm>
inline constexpr bool kGreenHasAlignment<Sm, std::void_t<decltype(Sm::minSmPartitionSize),
                                                        decltype(Sm::smCoscheduledAlignment)>> = true;

template <typename Sm>
inline int green_sm_alignment(const Sm& sm, int driver_version) {
    if constexpr (kGreenHasAlignment<Sm>) {
        if (driver_version >= 13000)
            return (std::max)({kGreenMinPartitionSms, (int) sm.minSmPartitionSize, (int) sm.smCoscheduledAlignment});
    }
    return kGreenMinPartitionSms;
}

/// Default G3 compute-bound chunk threshold (tokens) for routing concurrent prefill to the green partition.
inline constexpr int64_t kGreenDefaultMinTokens = 512;

/// Pure planning result for a two-way disjoint SM partition.
struct GreenSplitPlan {
    int prefill_sms = 0;
    int decode_sms = 0;
    bool valid = false;
};

/// Compute an aligned two-way disjoint SM split leaving at least `align_sms` SMs for both partitions.
inline GreenSplitPlan plan_disjoint_split(int total_sms, int requested_prefill_sms,
                                          int align_sms = kGreenMinPartitionSms) {
    const int a = (std::max)(1, align_sms);
    if (requested_prefill_sms <= 0 || total_sms < 2 * a) return {};
    int pf = ((requested_prefill_sms + a - 1) / a) * a;
    const int max_pf = ((total_sms - a) / a) * a;
    if (max_pf < a) return {};
    pf = std::clamp(pf, a, max_pf);
    const int dec = total_sms - pf;
    if (dec < a) return {};
    return {pf, dec, true};
}

/// Parse STRATA_GREEN_PREFILL_SMS (<= 0 or unset/empty means disabled).
inline int green_prefill_sms_env(const char* value) {
    if (value == nullptr || value[0] == 0) return 0;
    const int n = std::atoi(value);
    return n > 0 ? n : 0;
}

/// Parse STRATA_GREEN_PREFILL_MIN_TOKENS (unset/empty defaults to kGreenDefaultMinTokens; <=0 means 0).
inline int64_t green_min_tokens_env(const char* value) {
    if (value == nullptr || value[0] == 0) return kGreenDefaultMinTokens;
    const long long n = std::atoll(value);
    return n > 0 ? (int64_t) n : (int64_t) 0;
}

/// G3 compute-bound chunk gate: route concurrent prefill onto the green partition only when active and >= min_tokens.
inline bool green_chunk_eligible(bool green_active, int64_t chunk_tokens, int64_t min_tokens) {
    return green_active && chunk_tokens >= (std::max)(int64_t{0}, min_tokens);
}

/// Manages a disjoint pair of CUDA Green Contexts (prefill + decode) on one GPU.
/// All streams created from this partition must be destroyed before GreenPartition::destroy().
class GreenPartition {
public:
    GreenPartition() = default;
    ~GreenPartition() { destroy(); }

    GreenPartition(const GreenPartition&) = delete;
    GreenPartition& operator=(const GreenPartition&) = delete;

    bool active() const noexcept { return active_; }
    int device() const noexcept { return device_; }
    int total_sms() const noexcept { return total_sms_; }
    int prefill_sms() const noexcept { return prefill_sms_; }
    int decode_sms() const noexcept { return decode_sms_; }

#if STRATA_HAVE_CUDA_GREEN_CTX
    bool init(int device, int requested_prefill_sms, std::string& err) {
        destroy();
        if (requested_prefill_sms <= 0) return false;
        if (!load_driver_api()) {
            err = "CUDA driver lacks required Green Context APIs including cuGreenCtxStreamCreate";
            return false;
        }
        int prev_dev = 0;
        const bool had_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        if (cudaSetDevice(device) != cudaSuccess || cudaFree(0) != cudaSuccess) {
            err = "failed to initialize CUDA device context for Green Context partition";
            if (had_prev) (void) cudaSetDevice(prev_dev);
            return false;
        }

        CUdevice cu_dev = 0;
        if (api_.dev_get(&cu_dev, device) != CUDA_SUCCESS) {
            err = "cuDeviceGet failed";
            if (had_prev) (void) cudaSetDevice(prev_dev);
            return false;
        }
        CUdevResource full_sm{};
        if (api_.dev_res(cu_dev, &full_sm, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS) {
            err = "cuDeviceGetDevResource(SM) failed (unsupported GPU or WDDM/driver configuration)";
            if (had_prev) (void) cudaSetDevice(prev_dev);
            return false;
        }
        int driver_version = 0;
        if (cudaDriverGetVersion(&driver_version) != cudaSuccess) driver_version = 0;
        const int align = green_sm_alignment(full_sm.sm, driver_version);
        const GreenSplitPlan plan = plan_disjoint_split((int) full_sm.sm.smCount, requested_prefill_sms, align);
        if (!plan.valid) {
            err = "device SM count (" + std::to_string(full_sm.sm.smCount) + ") cannot satisfy two disjoint " +
                  std::to_string(align) + "-SM partitions";
            if (had_prev) (void) cudaSetDevice(prev_dev);
            return false;
        }

        CUdevResource res_pf{}, rem{};
        unsigned int nb = 1;
        if (api_.split(&res_pf, &nb, &full_sm, &rem, 0, (unsigned int) plan.prefill_sms) != CUDA_SUCCESS || nb < 1) {
            err = "cuDevSmResourceSplitByCount(prefill) failed";
            if (had_prev) (void) cudaSetDevice(prev_dev);
            return false;
        }

        CUdevResourceDesc desc_pf = nullptr, desc_dec = nullptr;
        CUgreenCtx g_pf = nullptr, g_dec = nullptr;
        if (api_.gen_desc(&desc_pf, &res_pf, 1) != CUDA_SUCCESS ||
            api_.create(&g_pf, desc_pf, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
            err = "cuGreenCtxCreate(prefill) failed";
            if (g_pf) (void) api_.destroy(g_pf);
            if (had_prev) (void) cudaSetDevice(prev_dev);
            return false;
        }

        CUdevResource res_dec = rem;
        bool dec_ok = (api_.gen_desc(&desc_dec, &res_dec, 1) == CUDA_SUCCESS &&
                       api_.create(&g_dec, desc_dec, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS);
        if (!dec_ok) {
            const unsigned int aligned_dec = (rem.sm.smCount / (unsigned int) align) * (unsigned int) align;
            CUdevResource res_dec2{}, rem2{};
            unsigned int nb2 = 1;
            if (aligned_dec >= (unsigned int) align &&
                api_.split(&res_dec2, &nb2, &rem, &rem2, 0, aligned_dec) == CUDA_SUCCESS && nb2 >= 1 &&
                api_.gen_desc(&desc_dec, &res_dec2, 1) == CUDA_SUCCESS &&
                api_.create(&g_dec, desc_dec, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS) {
                dec_ok = true;
            }
        }
        if (!dec_ok) {
            err = "cuGreenCtxCreate(decode) failed";
            (void) api_.destroy(g_pf);
            if (g_dec) (void) api_.destroy(g_dec);
            if (had_prev) (void) cudaSetDevice(prev_dev);
            return false;
        }

        CUdevResource q_pf{}, q_dec{};
        int actual_pf = plan.prefill_sms;
        int actual_dec = plan.decode_sms;
        if (api_.get_res(g_pf, &q_pf, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) actual_pf = (int) q_pf.sm.smCount;
        if (api_.get_res(g_dec, &q_dec, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) actual_dec = (int) q_dec.sm.smCount;

        prefill_ctx_ = g_pf;
        decode_ctx_ = g_dec;
        device_ = device;
        total_sms_ = (int) full_sm.sm.smCount;
        prefill_sms_ = actual_pf;
        decode_sms_ = actual_dec;
        active_ = true;
        if (had_prev && prev_dev != device) (void) cudaSetDevice(prev_dev);
        return true;
    }

    bool create_prefill_stream(cudaStream_t* out, int priority = 0) const {
        if (!active_ || out == nullptr || prefill_ctx_ == nullptr) return false;
        CUstream s = nullptr;
        if (api_.stream_create(&s, prefill_ctx_, CU_STREAM_NON_BLOCKING, priority) != CUDA_SUCCESS) return false;
        *out = (cudaStream_t) s;
        return true;
    }

    bool create_decode_stream(cudaStream_t* out, int priority = 0) const {
        if (!active_ || out == nullptr || decode_ctx_ == nullptr) return false;
        CUstream s = nullptr;
        if (api_.stream_create(&s, decode_ctx_, CU_STREAM_NON_BLOCKING, priority) != CUDA_SUCCESS) return false;
        *out = (cudaStream_t) s;
        return true;
    }

    void destroy() noexcept {
        if (prefill_ctx_ != nullptr && api_.destroy != nullptr) (void) api_.destroy(prefill_ctx_);
        if (decode_ctx_ != nullptr && api_.destroy != nullptr) (void) api_.destroy(decode_ctx_);
        prefill_ctx_ = nullptr;
        decode_ctx_ = nullptr;
        total_sms_ = prefill_sms_ = decode_sms_ = 0;
        active_ = false;
    }

private:
    int device_ = 0;
    int total_sms_ = 0;
    int prefill_sms_ = 0;
    int decode_sms_ = 0;
    bool active_ = false;
    bool api_loaded_ = false;

    struct DriverApi {
        using fn_cuDeviceGet = CUresult (CUDAAPI *)(CUdevice*, int);
        using fn_cuDeviceGetDevResource = CUresult (CUDAAPI *)(CUdevice, CUdevResource*, CUdevResourceType);
        using fn_cuDevSmResourceSplitByCount =
            CUresult (CUDAAPI *)(CUdevResource*, unsigned int*, const CUdevResource*, CUdevResource*, unsigned int, unsigned int);
        using fn_cuDevResourceGenerateDesc = CUresult (CUDAAPI *)(CUdevResourceDesc*, CUdevResource*, unsigned int);
        using fn_cuGreenCtxCreate = CUresult (CUDAAPI *)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned int);
        using fn_cuGreenCtxDestroy = CUresult (CUDAAPI *)(CUgreenCtx);
        using fn_cuGreenCtxStreamCreate = CUresult (CUDAAPI *)(CUstream*, CUgreenCtx, unsigned int, int);
        using fn_cuGreenCtxGetDevResource = CUresult (CUDAAPI *)(CUgreenCtx, CUdevResource*, CUdevResourceType);

        fn_cuDeviceGet dev_get = nullptr;
        fn_cuDeviceGetDevResource dev_res = nullptr;
        fn_cuDevSmResourceSplitByCount split = nullptr;
        fn_cuDevResourceGenerateDesc gen_desc = nullptr;
        fn_cuGreenCtxCreate create = nullptr;
        fn_cuGreenCtxDestroy destroy = nullptr;
        fn_cuGreenCtxStreamCreate stream_create = nullptr;
        fn_cuGreenCtxGetDevResource get_res = nullptr;
    };

    bool load_driver_api() {
        if (api_loaded_) return true;
#if defined(_WIN32)
        HMODULE h = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!h) h = LoadLibraryA("nvcuda.dll");
        if (!h) return false;
        auto load_sym = [&](auto& dst, const char* name) {
            using Fn = std::decay_t<decltype(dst)>;
            dst = reinterpret_cast<Fn>(GetProcAddress(h, name));
        };
#else
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return false;
        auto load_sym = [&](auto& dst, const char* name) {
            using Fn = std::decay_t<decltype(dst)>;
            dst = reinterpret_cast<Fn>(dlsym(h, name));
        };
#endif
        DriverApi loaded{};
        load_sym(loaded.dev_get, "cuDeviceGet");
        load_sym(loaded.dev_res, "cuDeviceGetDevResource");
        load_sym(loaded.split, "cuDevSmResourceSplitByCount");
        load_sym(loaded.gen_desc, "cuDevResourceGenerateDesc");
        load_sym(loaded.create, "cuGreenCtxCreate");
        load_sym(loaded.destroy, "cuGreenCtxDestroy");
        load_sym(loaded.stream_create, "cuGreenCtxStreamCreate");
        load_sym(loaded.get_res, "cuGreenCtxGetDevResource");
        if (!loaded.dev_get || !loaded.dev_res || !loaded.split || !loaded.gen_desc ||
            !loaded.create || !loaded.destroy || !loaded.stream_create || !loaded.get_res) {
#if defined(_WIN32)
            FreeLibrary(h);
#else
            dlclose(h);
#endif
            return false;
        }
        api_ = loaded;
        api_loaded_ = true;
        return true;
    }

    DriverApi api_{};
    CUgreenCtx prefill_ctx_ = nullptr;
    CUgreenCtx decode_ctx_ = nullptr;
#else
    bool init(int /*device*/, int /*requested_prefill_sms*/, std::string& err) {
        err = "CUDA Green Contexts are unavailable in this build";
        return false;
    }
    template <typename StreamT>
    bool create_prefill_stream(StreamT* /*out*/, int /*priority*/ = 0) const { return false; }
    template <typename StreamT>
    bool create_decode_stream(StreamT* /*out*/, int /*priority*/ = 0) const { return false; }
    void destroy() noexcept { active_ = false; }

private:
    int device_ = 0;
    int total_sms_ = 0;
    int prefill_sms_ = 0;
    int decode_sms_ = 0;
    bool active_ = false;
#endif
};

}  // namespace strata::core
