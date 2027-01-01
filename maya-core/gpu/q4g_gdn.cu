// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
// Spec: docs/maya-core/spec/backend-table.md
//
// q4g_gdn.cu - the CUDA / HIP / emulation entry points and launchers of the gated DeltaNet kernels (gpu/q4k_gdn.h,
// docs/maya-core/GPU_DESIGN.md 4.9). The SYCL twin is sycl/q4s_gdn.cpp. Each launcher is one q4_dev_ops method of
// q4_dev.h (gdn_conv, gdn_prep, gdn_scan, gdn_wy, gdn_out) on a native stream:
//
//   void q4g_gdn_conv(q4g_stream_t s, const q4a_gdn & a);  grid (ceil(cd / 256), ceil(T_cap / 16))
//   void q4g_gdn_prep(q4g_stream_t s, const q4a_gdn & a);  grid (max(ceil(2 Hk / 16), ceil(Hv / 256)), T_cap)
//   void q4g_gdn_scan(q4g_stream_t s, const q4a_gdn & a);  grid (Hv S / 16)
//   void q4g_gdn_wy(q4g_stream_t s, const q4a_gdn & a);    grid (ceil(T_cap / 64), Hv), then (Hv S / 16)
//   void q4g_gdn_out(q4g_stream_t s, const q4a_gdn & a);   grid (ceil(Hv / 16), T_cap)
//   void q4g_gdn_check();                                  at context creation (rule R4): every instance the
//                                                          launchers use runs 256 threads on this device
//
// Work-groups of 256 threads (Q4K_GDN_NT). A bad shape throws q4::error before anything is queued; the launch is
// checked (Q4G_CHECK on the last error).

#include "q4k_gdn.h"
#include "q4k_sm75_tc_check.h"

#include <algorithm>
#include <atomic>
#include <string>

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_conv_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_conv<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_prep_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_prep<NT>(q4_item(), lds, a);
}

template <int NT, int R> __global__ void Q4_CUDA_LB(NT, 2) q4k_gdn_scan_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_scan<NT, R>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_out_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_out<NT>(q4_item(), lds, a);
}

template <int NT, int C> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_wy_mat_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_wy_mat<NT, C>(q4_item(), lds, a);
}

template <int NT, int R, int C> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gdn_wy_state_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_wy_state<NT, R, C>(q4_item(), lds, a);
}

template <int NT, int C, int PAIR = 1, bool X_F16 = false>
__global__ void Q4_LAUNCH_BOUNDS(NT, 2) q4k_gdn_wy_mat_tc_entry(const q4a_gdn a, int chunk0) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_wy_mat_tc<NT, C, PAIR, X_F16>(q4_item(), lds, a, chunk0);
}

template <int NT, int C, int TILE_S = 32>
__global__ void Q4_LAUNCH_BOUNDS(NT, NT == 128 ? 4 : (NT == 512 ? 1 : 2)) q4k_gdn_wy_state_tc_entry(const q4a_gdn a,
                                                                                                    int           chunk0,
                                                                                                    int           nch) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_wy_state_tc<NT, C, TILE_S>(q4_item(), lds, a, chunk0, nch);
}

namespace {

constexpr int q4g_gdn_nt = Q4K_GDN_NT;
constexpr int q4g_gdn_c  = Q4A_GDN_WY_C;

unsigned q4g_gdn_cdiv(int64_t n, int64_t d) {
    return (unsigned) ((n + d - 1) / d);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
struct q4g_gdn_wy_tc_cuda_plan {
    bool sm80_ok        = false;
    bool hmma884_ok     = false;
    bool hmma884_f16_ok = false;
    bool hmma1688_ok    = false;
    bool s16_sm80_ok    = false;
    bool s64_sm80_ok    = false;
};

q4g_gdn_wy_tc_cuda_plan q4g_gdn_wy_tc_cuda_plan_dev(int dev) {
    constexpr uint8_t kPopulated  = 1u << 0;
    constexpr uint8_t kSm80       = 1u << 1;
    constexpr uint8_t kHmma884    = 1u << 2;
    constexpr uint8_t kHmma1688   = 1u << 3;
    constexpr uint8_t kS16Sm80    = 1u << 4;
    constexpr uint8_t kS64Sm80    = 1u << 5;
    constexpr uint8_t kHmma884F16 = 1u << 6;
    static std::atomic<uint8_t> cache[64] = {};

    auto decode = [](uint8_t bits) -> q4g_gdn_wy_tc_cuda_plan {
        q4g_gdn_wy_tc_cuda_plan p{};
        p.sm80_ok        = (bits & kSm80) != 0u;
        p.hmma884_ok     = (bits & kHmma884) != 0u;
        p.hmma884_f16_ok = (bits & kHmma884F16) != 0u;
        p.hmma1688_ok    = (bits & kHmma1688) != 0u;
        p.s16_sm80_ok    = (bits & kS16Sm80) != 0u;
        p.s64_sm80_ok    = (bits & kS64Sm80) != 0u;
        return p;
    };

    if (dev < 0) {
        return q4g_gdn_wy_tc_cuda_plan{};
    }
    if (dev < 64) {
        const uint8_t bits = cache[dev].load(std::memory_order_acquire);
        if ((bits & kPopulated) != 0u) {
            return decode(bits);
        }
    }

    int prev_dev = -1;
    if (Q4G(GetDevice)(&prev_dev) != Q4G(Success)) {
        (void) Q4G(GetLastError)();
        return q4g_gdn_wy_tc_cuda_plan{};
    }
    struct ScopedDevRestore {
        int  prev   = -1;
        bool active = false;
        bool restore() noexcept {
            if (!active) return true;
            active = false;
            if (Q4G(SetDevice)(prev) != Q4G(Success)) {
                (void) Q4G(GetLastError)();
                return false;
            }
            return true;
        }
        ~ScopedDevRestore() noexcept { (void) restore(); }
    } dev_guard{prev_dev, false};

    if (prev_dev != dev) {
        if (Q4G(SetDevice)(dev) != Q4G(Success)) {
            (void) Q4G(GetLastError)();
            return q4g_gdn_wy_tc_cuda_plan{};
        }
        dev_guard.active = true;
    }

    q4g_device_info di{};
    try {
        di = q4g_query_device(dev);
    } catch (...) {
        (void) Q4G(GetLastError)();
        (void) dev_guard.restore();
        return q4g_gdn_wy_tc_cuda_plan{};
    }

    const bool sm80_ok =
        di.caps.has_sm80_mma &&
        q4g_cuda_kernel_capable_dev(dev, &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 1, false>, 80,
                                    q4k_gdn_wy_mat_tc_swz_lds()) &&
        q4g_cuda_kernel_capable_dev(dev, &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 2, false>, 80,
                                    q4k_gdn_wy_mat_tc_swz_lds()) &&
        q4g_cuda_kernel_capable_dev(dev, &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 1, true>, 80,
                                    q4k_gdn_wy_mat_tc_swz_lds()) &&
        q4g_cuda_kernel_capable_dev(dev, &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 2, true>, 80,
                                    q4k_gdn_wy_mat_tc_swz_lds()) &&
        q4g_cuda_kernel_capable_dev(dev, &q4k_gdn_wy_state_tc_entry<q4g_gdn_nt, q4g_gdn_c, 32>, 80,
                                    q4k_gdn_wy_state_tc_swz_lds<32>());
    const bool hmma884_ok =
        di.caps.has_hmma884 &&
        q4g_cuda_kernel_capable_range_dev(dev, &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 1, false>, 70, 75,
                                          q4k_gdn_wy_mat_tc_lds()) &&
        q4g_cuda_kernel_capable_range_dev(dev, &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 2, false>, 70, 75,
                                          q4k_gdn_wy_mat_tc_lds()) &&
        q4g_cuda_kernel_capable_range_dev(dev, &q4k_gdn_wy_state_tc_entry<q4g_gdn_nt, q4g_gdn_c, 32>, 70, 75,
                                          q4k_gdn_wy_state_tc_1p_lds<32>()) &&
        q4g_cuda_kernel_capable_range_dev(dev, &q4k_gdn_wy_state_tc_entry<128, q4g_gdn_c, 16>, 70, 75,
                                          q4k_gdn_wy_state_tc_1p_lds<16>());
    const bool hmma884_f16_ok =
        hmma884_ok &&
        q4g_cuda_kernel_capable_range_dev(dev, &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 1, true>, 70, 75,
                                          q4k_gdn_wy_mat_tc_lds()) &&
        q4g_cuda_kernel_capable_range_dev(dev, &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 2, true>, 70, 75,
                                          q4k_gdn_wy_mat_tc_lds());
    const bool hmma1688_ok =
        di.caps.has_hmma1688 &&
        q4g_cuda_kernel_capable_range_dev(dev, &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 1, false>, 75, 80,
                                          q4k_gdn_wy_mat_tc_swz_lds()) &&
        q4g_cuda_kernel_capable_range_dev(dev, &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 2, false>, 75, 80,
                                          q4k_gdn_wy_mat_tc_swz_lds()) &&
        q4g_cuda_kernel_capable_range_dev(dev, &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 1, true>, 75, 80,
                                          q4k_gdn_wy_mat_tc_swz_lds()) &&
        q4g_cuda_kernel_capable_range_dev(dev, &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 2, true>, 75, 80,
                                          q4k_gdn_wy_mat_tc_swz_lds()) &&
        q4g_cuda_kernel_capable_range_dev(dev, &q4k_gdn_wy_state_tc_entry<q4g_gdn_nt, q4g_gdn_c, 32>, 75, 80,
                                          q4k_gdn_wy_state_tc_swz_lds<32>()) &&
        q4g_cuda_kernel_capable_range_dev(dev, &q4k_gdn_wy_state_tc_entry<128, q4g_gdn_c, 16>, 75, 80,
                                          q4k_gdn_wy_state_tc_swz_lds<16>());
    const bool s16_sm80_ok =
        sm80_ok &&
        q4g_cuda_kernel_capable_dev(dev, &q4k_gdn_wy_state_tc_entry<128, q4g_gdn_c, 16>, 80,
                                    q4k_gdn_wy_state_tc_swz_lds<16>());
    bool s64_sm80_ok =
        sm80_ok &&
        q4g_cuda_kernel_capable_dev(dev, &q4k_gdn_wy_state_tc_entry<512, q4g_gdn_c, 64>, 80,
                                    q4k_gdn_wy_state_tc_swz_lds<64>());
    // S=64 requires 60,032 B dynamic shared memory (> 48 KiB default): opt-in MUST succeed on `dev`
    // before approving S=64, otherwise fall back cleanly to smaller tile sizes.
    if (s64_sm80_ok) {
        const int need_s64_lds = static_cast<int>(q4k_gdn_wy_state_tc_swz_lds<64>());
        if (Q4G(FuncSetAttribute)((const void *) &q4k_gdn_wy_state_tc_entry<512, q4g_gdn_c, 64>,
                                  Q4G(FuncAttributeMaxDynamicSharedMemorySize), need_s64_lds) != Q4G(Success)) {
            (void) Q4G(GetLastError)();
            s64_sm80_ok = false;
        }
    }

    if (!dev_guard.restore()) {
        return q4g_gdn_wy_tc_cuda_plan{};
    }

    uint8_t bits = kPopulated;
    if (sm80_ok)        bits |= kSm80;
    if (hmma884_ok)     bits |= kHmma884;
    if (hmma884_f16_ok) bits |= kHmma884F16;
    if (hmma1688_ok)    bits |= kHmma1688;
    if (s16_sm80_ok)    bits |= kS16Sm80;
    if (s64_sm80_ok)    bits |= kS64Sm80;
    if (dev < 64) {
        cache[dev].store(bits, std::memory_order_release);
    }
    return decode(bits);
}

int q4g_gdn_resolve_cuda_dev(int rt_dev) {
    if (rt_dev >= 0) {
        return rt_dev;
    }
    int cur = -1;
    if (Q4G(GetDevice)(&cur) != Q4G(Success)) {
        return -1;
    }
    return cur;
}

bool q4g_gdn_wy_tc_hmma884_capable_cur() {
    return q4g_gdn_wy_tc_cuda_plan_dev(q4g_gdn_resolve_cuda_dev(-1)).hmma884_ok;
}

bool q4g_gdn_wy_tc_hmma1688_capable_cur() {
    return q4g_gdn_wy_tc_cuda_plan_dev(q4g_gdn_resolve_cuda_dev(-1)).hmma1688_ok;
}
#endif

}  // namespace

void q4g_gdn_conv(q4g_stream_t s, const q4a_gdn & a) {
    q4a_check_gdn(a, "conv");
    auto * k = &q4k_gdn_conv_entry<q4g_gdn_nt>;
    Q4_LAUNCH(k, dim3(q4g_gdn_cdiv(q4a_gdn_cd(a), q4g_gdn_nt), q4g_gdn_cdiv(a.seq.T_cap, Q4K_GDN_CONV_TT)),
              dim3((unsigned) q4g_gdn_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gdn_prep(q4g_stream_t s, const q4a_gdn & a) {
    q4a_check_gdn(a, "prep");
    const unsigned gx = std::max(q4g_gdn_cdiv(2 * a.Hk, q4g_gdn_nt / 16), q4g_gdn_cdiv(a.Hv, q4g_gdn_nt));
    auto *         k  = &q4k_gdn_prep_entry<q4g_gdn_nt>;
    Q4_LAUNCH(k, dim3(gx, (unsigned) a.seq.T_cap), dim3((unsigned) q4g_gdn_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gdn_scan(q4g_stream_t s, const q4a_gdn & a) {
    q4a_check_gdn(a, "scan");
    void (*k)(const q4a_gdn) = nullptr;
    switch (a.S) {
        case 16: k = &q4k_gdn_scan_entry<q4g_gdn_nt, 1>; break;
        case 32: k = &q4k_gdn_scan_entry<q4g_gdn_nt, 2>; break;
        case 64: k = &q4k_gdn_scan_entry<q4g_gdn_nt, 4>; break;
        case 128: k = &q4k_gdn_scan_entry<q4g_gdn_nt, 8>; break;
        default: k = &q4k_gdn_scan_entry<q4g_gdn_nt, 16>; break;  // 256 (q4a_check_gdn)
    }
    const unsigned gx = q4g_gdn_cdiv((int64_t) a.Hv * a.S, q4g_gdn_nt / 16);
    Q4_LAUNCH(k, dim3(gx), dim3((unsigned) q4g_gdn_nt), q4k_gdn_scan_lds_bytes(a.S), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gdn_wy(q4g_stream_t s, const q4a_gdn & a) {
    q4a_check_gdn(a, "wy");
    auto * km = &q4k_gdn_wy_mat_entry<q4g_gdn_nt, q4g_gdn_c>;
    Q4_LAUNCH(km, dim3(q4g_gdn_cdiv(a.seq.T_cap, q4g_gdn_c), (unsigned) a.Hv), dim3((unsigned) q4g_gdn_nt),
              q4k_gdn_wy_mat_lds_bytes(), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
    void (*k)(const q4a_gdn) = nullptr;
    switch (a.S) {
        case 16: k = &q4k_gdn_wy_state_entry<q4g_gdn_nt, 1, q4g_gdn_c>; break;
        case 32: k = &q4k_gdn_wy_state_entry<q4g_gdn_nt, 2, q4g_gdn_c>; break;
        case 64: k = &q4k_gdn_wy_state_entry<q4g_gdn_nt, 4, q4g_gdn_c>; break;
        default: k = &q4k_gdn_wy_state_entry<q4g_gdn_nt, 8, q4g_gdn_c>; break;  // 128 (q4a_check_gdn)
    }
    const unsigned gx = q4g_gdn_cdiv((int64_t) a.Hv * a.S, q4g_gdn_nt / 16);
    Q4_LAUNCH(k, dim3(gx), dim3((unsigned) q4g_gdn_nt), q4k_gdn_wy_state_lds_bytes(a.S), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gdn_out(q4g_stream_t s, const q4a_gdn & a) {
    q4a_check_gdn(a, "out");
    auto * k = &q4k_gdn_out_entry<q4g_gdn_nt>;
    Q4_LAUNCH(k, dim3(q4g_gdn_cdiv(a.Hv, q4g_gdn_nt / 16), (unsigned) a.seq.T_cap), dim3((unsigned) q4g_gdn_nt), 0,
              s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

bool q4g_gdn_wy_tc_supported(const q4a_gdn & a, bool kernels2, const q4_gpu_caps * caps, int rt_dev) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (!q4k_gdn_wy_s_ok(a.S) || a.seq.T_cap <= 8 || a.st.win != nullptr || a.Hv > 65535) {
        return false;
    }
    const int dev = q4g_gdn_resolve_cuda_dev(rt_dev);
    const q4g_gdn_wy_tc_cuda_plan plan = q4g_gdn_wy_tc_cuda_plan_dev(dev);
    if (plan.sm80_ok && (caps == nullptr || (caps->has_sm80_mma && caps->cc >= 80))) {
        return true;
    }
    if (!kernels2) {
        return false;
    }
    if ((a.x_f16 != 0 ? plan.hmma884_f16_ok : plan.hmma884_ok) &&
        (caps == nullptr || (caps->has_hmma884 && caps->cc >= 70 && caps->cc < 75))) {
        return a.st.snap_prev == nullptr;
    }
    if (plan.hmma1688_ok && (caps == nullptr || (caps->has_hmma1688 && caps->cc >= 75 && caps->cc < 80))) {
        return (caps != nullptr) ? (caps->sm75_tc_state == 2 || caps->sm75_tc_state == 4) : q4k_sm75_chk::ready_cur();
    }
    return false;
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    (void) kernels2;
    (void) rt_dev;
    if (!q4k_gdn_wy_s_ok(a.S) || a.seq.T_cap <= 8 || a.st.win != nullptr || a.Hv > 65535) {
        return false;
    }
    // #1657: Read requested device cache (caps) instead of current device width.
    // Never dispatch wave32 WMMA WY kernels on wave64 CDNA/Vega (gfx906 etc.).
    if (caps != nullptr) {
        return caps->warp == 32 && caps->is_rdna_wmma;
    }
    int               dev = 0;
    q4g_device_prop_t p{};
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || Q4G(GetDeviceProperties)(&p, dev) != Q4G(Success)) {
        (void) Q4G(GetLastError)();
        return false;
    }
    if (p.warpSize != 32) {
        return false;
    }
    return q4k_wmma_amd_arch(p.gcnArchName);
#else
    (void) a;
    (void) kernels2;
    (void) caps;
    (void) rt_dev;
    return false;
#endif
}

void q4g_gdn_wy_tc(q4g_stream_t s, const q4a_gdn & a, float * wy_buf, uint64_t wy_floats,
                   const q4_gpu_caps * caps, int rt_dev) {
    q4a_check_gdn(a, "scan");
    const uint64_t ch_bytes  = q4k_gdn_wy_tc_chunk_bytes(a.Hk, a.Hv, a.S);
    const uint64_t cap_bytes = wy_floats * sizeof(float);
    if (wy_buf == nullptr || cap_bytes < ch_bytes || !q4k_gdn_wy_s_ok(a.S) || a.Hv > 65535) {
        throw q4::error("gdn_wy_tc: invalid scratch or shape");
    }
    const int T_wy    = (a.st.snap_prev != nullptr && a.seq.T_cap >= 2) ? (a.seq.T_cap - 1) : a.seq.T_cap;
    const int nch_tot = (T_wy + q4g_gdn_c - 1) / q4g_gdn_c;
    int       max_ch  = (int) std::min<uint64_t>((uint64_t) nch_tot, cap_bytes / ch_bytes);
#if defined(Q4_GPU_HIP)
    // Keep the chunk scratch (max_ch * ch_bytes) inside on-chip MALL / LLC so wy_state_tc reads hot cache.
    // caps->cache_bytes() carries the L3/MALL size from KFD topology (e.g. 32 MiB on gfx1151, 96 MiB on gfx1100,
    // 256 MiB on gfx942); take 3/4 of it when >= 16 MiB, falling back to 24 MiB when L3 is unavailable.
    const size_t   cache_bytes = caps != nullptr ? caps->cache_bytes() : 0u;
    const int      eff_cu_hip  = caps != nullptr ? caps->n_cu : 0;
    const uint64_t mall_budget =
        (cache_bytes == (32ULL << 20) && eff_cu_hip > 0 && eff_cu_hip <= 48)
            ? (30ULL << 20)  // gfx1151 (32 MiB MALL): 16 chunks = 29.1 MiB -> 2 balanced passes (16+16) instead of 3 (13+13+6)
            : (cache_bytes >= (16ULL << 20) ? ((uint64_t) cache_bytes * 3ULL) / 4ULL : (24ULL << 20));
    const int      mall_ch     = (int) std::max<uint64_t>(1u, mall_budget / ch_bytes);
    if (max_ch > mall_ch) {
        max_ch = mall_ch;
    }
#endif
    q4a_gdn        aw         = a;
    aw.wy                     = wy_buf;
    aw.wy_floats              = wy_floats;
    const int      scale_n_cu = caps != nullptr ? caps->scale_n_cu() : 0;
    const unsigned sgx64      = q4g_gdn_cdiv(a.S, 64);
    const unsigned sgx32      = q4g_gdn_cdiv(a.S, 32);
    const unsigned sgx16      = q4g_gdn_cdiv(a.S, 16);
    const bool     use_pair2  = (a.Hv == 2 * a.Hk) && (a.Hk > 0);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    const int dev = q4g_gdn_resolve_cuda_dev(rt_dev);
    const q4g_gdn_wy_tc_cuda_plan plan = q4g_gdn_wy_tc_cuda_plan_dev(dev);
    const bool   hmma884_var_ok = (aw.x_f16 != 0) ? plan.hmma884_f16_ok : plan.hmma884_ok;
    const bool   use_1p_lds = !plan.sm80_ok && hmma884_var_ok;
    const bool   use_1688   = !plan.sm80_ok && !use_1p_lds && plan.hmma1688_ok;
    if (!plan.sm80_ok && !use_1p_lds && !use_1688) {
        throw q4::error("gdn_wy_tc: requested CUDA device lacks compiled tensor-core WY kernels for this input variant");
    }
    const int    eff_cu     = caps != nullptr && caps->n_cu > 0 ? caps->n_cu : scale_n_cu;
    const size_t lds_mat    = use_1p_lds ? q4k_gdn_wy_mat_tc_lds() : q4k_gdn_wy_mat_tc_swz_lds();
    const size_t lds_s16    = use_1p_lds ? q4k_gdn_wy_state_tc_1p_lds<16>() : q4k_gdn_wy_state_tc_swz_lds<16>();
    const size_t lds_s32    = use_1p_lds ? q4k_gdn_wy_state_tc_1p_lds<32>() : q4k_gdn_wy_state_tc_swz_lds<32>();
    const size_t lds_s64    = q4k_gdn_wy_state_tc_swz_lds<64>();
    const bool   s16_ok     = use_1p_lds || use_1688 || plan.s16_sm80_ok;
    const bool   s64_ok     = !use_1p_lds && !use_1688 && (a.S % 64) == 0 && plan.s64_sm80_ok;
    const bool   use_s64    = s64_ok && (eff_cu <= 0 || (int) sgx64 * a.Hv >= (eff_cu * 3) / 4);
    const bool   use_s16    = !use_s64 && s16_ok &&
                              (use_1p_lds ? (eff_cu > 0 && (int) sgx32 * a.Hv < 2 * eff_cu)
                                          : (scale_n_cu > 0 && ((int) sgx32 * a.Hv < scale_n_cu)));
#else
    (void) rt_dev;
    const bool   use_s64 = false;
    const bool   use_s16 = scale_n_cu > 0 && ((int) sgx32 * a.Hv < scale_n_cu);
    const size_t lds_mat =
        use_pair2 ? (q4k_gdn_wy_mat_tc_persist_off + (2u * (size_t) q4g_gdn_c + (size_t) q4g_gdn_c * (q4g_gdn_c + 1u)) * sizeof(float) + 256u)
                  : q4k_gdn_wy_mat_tc_lds();
    const size_t lds_s16 = q4k_gdn_wy_state_tc_lds<16>();
    const size_t lds_s32 = q4k_gdn_wy_state_tc_lds<32>();
    const size_t lds_s64 = 0u;
    (void) use_s64;
    (void) sgx64;
    (void) lds_s64;
#endif
    const bool use_xf16 = (aw.x_f16 != 0);
    for (int c0 = 0; c0 < nch_tot; c0 += max_ch) {
        const int nch_run = std::min(max_ch, nch_tot - c0);
        if (use_pair2) {
            auto * km = use_xf16 ? &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 2, true>
                                 : &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 2, false>;
            Q4_LAUNCH(km, dim3((unsigned) nch_run, (unsigned) a.Hk, 1u), dim3((unsigned) q4g_gdn_nt), lds_mat, s, aw,
                      c0);
        } else {
            auto * km = use_xf16 ? &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 1, true>
                                 : &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 1, false>;
            Q4_LAUNCH(km, dim3((unsigned) nch_run, (unsigned) a.Hv, 1u), dim3((unsigned) q4g_gdn_nt), lds_mat, s, aw,
                      c0);
        }
        Q4G_CHECK(Q4G(GetLastError)());
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (use_s64) {
            auto * ks = &q4k_gdn_wy_state_tc_entry<512, q4g_gdn_c, 64>;
            Q4_LAUNCH(ks, dim3(sgx64, (unsigned) a.Hv, 1u), dim3(512u), lds_s64, s, aw, c0, nch_run);
        } else
#endif
        if (use_s16) {
            auto * ks = &q4k_gdn_wy_state_tc_entry<128, q4g_gdn_c, 16>;
            Q4_LAUNCH(ks, dim3(sgx16, (unsigned) a.Hv, 1u), dim3(128u), lds_s16, s, aw, c0, nch_run);
        } else {
            auto * ks = &q4k_gdn_wy_state_tc_entry<q4g_gdn_nt, q4g_gdn_c, 32>;
            Q4_LAUNCH(ks, dim3(sgx32, (unsigned) a.Hv, 1u), dim3((unsigned) q4g_gdn_nt), lds_s32, s, aw, c0, nch_run);
        }
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

void q4g_gdn_check() {
    const int nt = q4g_gdn_nt;
    q4g_check_kernel(&q4k_gdn_conv_entry<q4g_gdn_nt>, nt, "q4k_gdn_conv<256>");
    q4g_check_kernel(&q4k_gdn_prep_entry<q4g_gdn_nt>, nt, "q4k_gdn_prep<256>");
    q4g_check_kernel(&q4k_gdn_out_entry<q4g_gdn_nt>, nt, "q4k_gdn_out<256>");
    q4g_check_kernel(&q4k_gdn_scan_entry<q4g_gdn_nt, 1>, nt, "q4k_gdn_scan<256, 1>");
    q4g_check_kernel(&q4k_gdn_scan_entry<q4g_gdn_nt, 2>, nt, "q4k_gdn_scan<256, 2>");
    q4g_check_kernel(&q4k_gdn_scan_entry<q4g_gdn_nt, 4>, nt, "q4k_gdn_scan<256, 4>");
    q4g_check_kernel(&q4k_gdn_scan_entry<q4g_gdn_nt, 8>, nt, "q4k_gdn_scan<256, 8>");
    q4g_check_kernel(&q4k_gdn_scan_entry<q4g_gdn_nt, 16>, nt, "q4k_gdn_scan<256, 16>");
    q4g_check_kernel(&q4k_gdn_wy_mat_entry<q4g_gdn_nt, q4g_gdn_c>, nt, "q4k_gdn_wy_mat<256, 64>");
    q4g_check_kernel(&q4k_gdn_wy_state_entry<q4g_gdn_nt, 1, q4g_gdn_c>, nt, "q4k_gdn_wy_state<256, 1, 64>");
    q4g_check_kernel(&q4k_gdn_wy_state_entry<q4g_gdn_nt, 2, q4g_gdn_c>, nt, "q4k_gdn_wy_state<256, 2, 64>");
    q4g_check_kernel(&q4k_gdn_wy_state_entry<q4g_gdn_nt, 4, q4g_gdn_c>, nt, "q4k_gdn_wy_state<256, 4, 64>");
    q4g_check_kernel(&q4k_gdn_wy_state_entry<q4g_gdn_nt, 8, q4g_gdn_c>, nt, "q4k_gdn_wy_state<256, 8, 64>");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 1, false>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 2, false>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 1, true>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 2, true>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_gdn_wy_state_tc_entry<512, q4g_gdn_c, 64>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_gdn_wy_state_tc_entry<512, q4g_gdn_c, 64>,
                                 Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) q4k_gdn_wy_state_tc_swz_lds<64>());
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_gdn_wy_state_tc_entry<q4g_gdn_nt, q4g_gdn_c, 32>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_gdn_wy_state_tc_entry<128, q4g_gdn_c, 16>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    q4g_check_kernel(&q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 1, false>, nt, "q4k_gdn_wy_mat_tc<256, 64, 1, 0>");
    q4g_check_kernel(&q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 2, false>, nt, "q4k_gdn_wy_mat_tc<256, 64, 2, 0>");
    q4g_check_kernel(&q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 1, true>, nt, "q4k_gdn_wy_mat_tc<256, 64, 1, 1>");
    q4g_check_kernel(&q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 2, true>, nt, "q4k_gdn_wy_mat_tc<256, 64, 2, 1>");
    q4g_check_kernel(&q4k_gdn_wy_state_tc_entry<512, q4g_gdn_c, 64>, 512, "q4k_gdn_wy_state_tc<512, 64, 64>");
    q4g_check_kernel(&q4k_gdn_wy_state_tc_entry<q4g_gdn_nt, q4g_gdn_c, 32>, nt, "q4k_gdn_wy_state_tc<256, 64, 32>");
    q4g_check_kernel(&q4k_gdn_wy_state_tc_entry<128, q4g_gdn_c, 16>, 128, "q4k_gdn_wy_state_tc<128, 64, 16>");
    (void) q4g_gdn_wy_tc_hmma884_capable_cur();
    (void) q4g_gdn_wy_tc_hmma1688_capable_cur();
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 1>, nt, "q4k_gdn_wy_mat_tc<256, 64, 1>");
    q4g_check_kernel(&q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 2>, nt, "q4k_gdn_wy_mat_tc<256, 64, 2>");
    q4g_check_kernel(&q4k_gdn_wy_state_tc_entry<q4g_gdn_nt, q4g_gdn_c, 32>, nt, "q4k_gdn_wy_state_tc<256, 64, 32>");
    q4g_check_kernel(&q4k_gdn_wy_state_tc_entry<128, q4g_gdn_c, 16>, 128, "q4k_gdn_wy_state_tc<128, 64, 16>");
#endif
}

bool q4g_gdn_wy_tc_hmma1688_hw_ok() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return q4g_gdn_wy_tc_hmma1688_capable_cur();
#else
    return true;
#endif
}

bool q4g_gdn_wy_tc_selfcheck_launch(q4g_stream_t s, const q4a_gdn & a, float * wy_buf, uint64_t wy_floats,
                                    bool use_s16) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    q4a_gdn aw    = a;
    aw.wy         = wy_buf;
    aw.wy_floats  = wy_floats;
    const int    nch        = (a.seq.T_cap + q4g_gdn_c - 1) / q4g_gdn_c;
    const bool   use_pair2  = (a.Hv == 2 * a.Hk) && (a.Hk > 0);
    const bool   use_1p_lds = q4g_gdn_wy_tc_hmma884_capable_cur();
    const size_t lds_mat    = use_1p_lds ? q4k_gdn_wy_mat_tc_lds() : q4k_gdn_wy_mat_tc_swz_lds();
    const size_t lds_s16    = use_1p_lds ? q4k_gdn_wy_state_tc_1p_lds<16>() : q4k_gdn_wy_state_tc_swz_lds<16>();
    const size_t lds_s32    = use_1p_lds ? q4k_gdn_wy_state_tc_1p_lds<32>() : q4k_gdn_wy_state_tc_swz_lds<32>();
    if (use_pair2) {
        auto * km = &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 2, false>;
        Q4_LAUNCH(km, dim3((unsigned) nch, (unsigned) a.Hk, 1u), dim3((unsigned) q4g_gdn_nt), lds_mat, s, aw, 0);
    } else {
        auto * km = &q4k_gdn_wy_mat_tc_entry<q4g_gdn_nt, q4g_gdn_c, 1, false>;
        Q4_LAUNCH(km, dim3((unsigned) nch, (unsigned) a.Hv, 1u), dim3((unsigned) q4g_gdn_nt), lds_mat, s, aw, 0);
    }
    if (Q4G(GetLastError)() != Q4G(Success)) {
        return false;
    }
    if (use_s16) {
        auto * ks = &q4k_gdn_wy_state_tc_entry<128, q4g_gdn_c, 16>;
        Q4_LAUNCH(ks, dim3(q4g_gdn_cdiv(a.S, 16), (unsigned) a.Hv, 1u), dim3(128u), lds_s16, s, aw, 0, nch);
    } else {
        auto * ks = &q4k_gdn_wy_state_tc_entry<q4g_gdn_nt, q4g_gdn_c, 32>;
        Q4_LAUNCH(ks, dim3(q4g_gdn_cdiv(a.S, 32), (unsigned) a.Hv, 1u), dim3((unsigned) q4g_gdn_nt), lds_s32, s, aw, 0,
                  nch);
    }
    return Q4G(GetLastError)() == Q4G(Success);
#else
    (void) wy_buf;
    (void) wy_floats;
    (void) use_s16;
    q4g_gdn_scan(s, a);
    return Q4G(GetLastError)() == Q4G(Success);
#endif
}
