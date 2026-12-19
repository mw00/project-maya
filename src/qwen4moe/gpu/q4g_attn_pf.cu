// Project Maya - qwen4moe
//
// gpu/q4g_attn_pf.cu - CUDA entry points and launchers for tiled causal WMMA prompt Flash Attention (gpu/q4k_attn_pf.h).

#include "q4g_p4.h"
#include "q4k_attn_pf.h"
#include "q4k_attn_packed.h"

namespace {

template <int NT, bool Q_SPLIT, bool FAST_P = false>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_pf_entry(const q4a_attn a, bool skip_dense) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    if (skip_dense && q4k_attnpf_fa2_dense(a, q4_item().bx() * Q4_ATTNPF_BQ)) {
        return;
    }
    q4k_attn_pf<NT, Q_SPLIT, FAST_P>(q4_item(), lds, a);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
__global__ void Q4_LAUNCH_BOUNDS(Q4_ATTNPF_NT)
    q4k_attn_pf_deq_kv_entry(const q4a_attn a, uint16_t * kv_f16, int32_t cap_cells, int32_t gx) {
    q4k_attn_pf_deq_kv(q4_item(), a, kv_f16, cap_cells, gx);
}

__global__ void Q4_LAUNCH_BOUNDS(Q4_ATTNPF_FA2_NT, 1)
    q4k_attn_pf_fa2_entry(const q4a_attn a, const uint16_t * kv_f16, int32_t cap_cells) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    if (a.pf_fallback && *a.pf_fallback) return;
    q4k_attn_pf_fa2(q4_item(), lds, a, kv_f16, cap_cells);
}

__global__ void Q4_LAUNCH_BOUNDS(Q4_ATTNPF_FA2_SP_NT, 2)
    q4k_attn_pf_fa2_sp_entry(const q4a_attn a, const uint16_t * kv_f16, int32_t cap_cells) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    if (a.pf_fallback && *a.pf_fallback) return;
    q4k_attn_pf_fa2_sp(q4_item(), lds, a, kv_f16, cap_cells);
}

// Set at context creation, before any graph capture. An opt-in failure leaves
// the standard tiled kernel available even if the device advertises enough LDS.
std::atomic<bool> fa2_ready[64]    = {};
std::atomic<bool> fa2_sp_ready[64] = {};

bool q4g_attn_pf_fa2_ok(const q4a_attn & a) {
    if (a.kv.kv_type == q4a_kv_f32 || a.seq.T_cap < 64) {
        return false;
    }
    int dev = 0;
    return Q4G(GetDevice)(&dev) == Q4G(Success) && dev >= 0 && dev < 64 &&
           fa2_ready[dev].load(std::memory_order_acquire);
}

bool q4g_attn_pf_fa2_sp_ok(const q4a_attn & a) {
    if (a.kp < 2 || a.kp > Q4_ATTNPF_FA2_SP_BK || (Q4_ATTNPF_FA2_SP_BK % a.kp) != 0) {
        return false;
    }
    int dev = 0;
    return Q4G(GetDevice)(&dev) == Q4G(Success) && dev >= 0 && dev < 64 &&
           fa2_sp_ready[dev].load(std::memory_order_acquire);
}
#endif

}  // namespace

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
namespace {

// Keep all decisions on the stream, including for captured prompt graphs.
// FA2 compacts pool IDs into a bitmap. Fall back for any non-set input.
__global__ void Q4_LAUNCH_BOUNDS(128) q4k_pf_validate(q4a_attn a, int cells, int * fallback) {
    const q4_item it;
    const auto & st = *a.seq.step;
    const int t = it.bx();
    if (t >= st.T) return;
    bool bad = (st.n0 % 16 != 0 || st.n0 + st.T > cells);
    const int n = a.n_sel[t], visible = (st.n0 + t + 1) / a.kp;
    const auto * ids = a.pools + int64_t(t) * a.ld_pools;
    if (n != q4_min(visible, a.ld_pools)) bad = true;
    for (int j = it.tid(); j < n; j += 128)
        if (ids[j] < 0 || ids[j] >= visible || (j && ids[j] <= ids[j-1])) bad = true;
    if (bad) q4_atomic_add(fallback, 1);
}

template<int Bits, bool Value>
__global__ void Q4_LAUNCH_BOUNDS(128) q4k_pf_unpack(q4a_attn a, uint16_t * dst, int cells) {
    if (*a.pf_fallback) return;
    const q4_item it;
    const auto & st = *a.seq.step;
    const int lane = it.tid() % 32, g = it.by();
    const int end = st.n0 + st.T;
    const int limit = Bits ? ((end - 1) / 128) * 128 - a.kv.tail : end;
    for (int c = it.bx() * 4 + it.tid() / 32; c < limit; c += 1024) {
        float x[8];
        q4::kvarn::load<Bits, Value>(a.kv, st.slot, c, g, lane, false, x, -1);
        if constexpr (Bits) {
            q4::kvarn::transform(it, x);
            q4::kvarn::transform(it, x + 4);
        }
        auto * row = dst + (int64_t(g) * cells + c) * 256;
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) row[32 * i + lane] = q4_f32_to_f16(x[i]);
    }
}

template<bool Value, int B = 8>
void unpack(q4g_stream_t s, q4a_attn a, uint16_t * dst, int cells, int bits) {
    if constexpr (B > 1) {
        if (bits != B) return unpack<Value, (B == 2 ? 0 : B-1)>(s, a, dst, cells, bits);
    }
    auto * k = &q4k_pf_unpack<B, Value>;
    Q4_LAUNCH(k, dim3(256u, (unsigned) a.kv.nkv), dim3(128u), 0, s, a, dst, cells);
    Q4G_CHECK(Q4G(GetLastError)());
}

} // namespace

bool q4g_attn_pf_packed(q4g_stream_t s, const q4a_attn & in, uint16_t * scratch, int cells) {
    if (!q4g_attn_pf_fa2_ok(in) || !q4g_attn_pf_fa2_sp_ok(in)) return false;
    auto a = in;
    int * fallback = reinterpret_cast<int *>(scratch);
    a.pf_fallback = fallback;
    auto * kv = scratch + 64;
    Q4G_CHECK(Q4G(MemsetAsync)(fallback, 0, sizeof(int), s));
    Q4_LAUNCH(q4k_pf_validate, dim3((unsigned) a.seq.T_cap), dim3(128u), 0, s, a, cells, fallback);
    Q4G_CHECK(Q4G(GetLastError)());
    unpack<false>(s, a, kv, cells, a.kv.k_bits);
    unpack<true>(s, a, kv + int64_t(cells) * a.kv.nkv * 256, cells, a.kv.v_bits);
    q4g_attn_pf(s, a, true, kv, cells);
    q4g_attn(s, a);
    return true;
}
#endif

bool q4g_attn_pf_supported(const q4a_attn & a, bool kernels2) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (a.kv.hd != Q4_ATTNPF_HD || a.kv.nkv <= 0 || a.nh != a.kv.nkv * Q4_ATTNPF_GRP || a.seq.T_cap < 16) {
        return false;
    }
    if (a.kv.kv_type != q4a_kv_q8_0 && a.kv.kv_type != q4a_kv_f16 && a.kv.kv_type != q4a_kv_f32) {
        return false;
    }
    static q4g_cuda_cap_cache c_f32;
    static q4g_cuda_cap_cache c_other;
    static q4g_cuda_cap_cache c_fast;
    if (q4g_p4_compiled() && q4g_p4_cur_dev()) {
        return true;
    }
    if (a.kv.kv_type == q4a_kv_f32) {
        return c_f32.query(&q4k_attn_pf_entry<Q4_ATTNPF_NT, true, false>, 70, q4k_attn_pf_lds<true, false>());
    }
    if (kernels2) {
        return c_fast.query(&q4k_attn_pf_entry<Q4_ATTNPF_NT, false, true>, 70, q4k_attn_pf_lds<false, true>());
    }
    return c_other.query(&q4k_attn_pf_entry<Q4_ATTNPF_NT, false, false>, 70, q4k_attn_pf_lds<false, false>());
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    (void) kernels2;
    if (a.kv.hd != Q4_ATTNPF_HD || a.kv.nkv <= 0 || a.nh != a.kv.nkv * Q4_ATTNPF_GRP || a.seq.T_cap < 16) {
        return false;
    }
    if (a.kv.kv_type != q4a_kv_q8_0 && a.kv.kv_type != q4a_kv_f16 && a.kv.kv_type != q4a_kv_f32) {
        return false;
    }
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success)) {
        return false;
    }
    static int8_t cache[64] = {};
    if (dev >= 0 && dev < 64 && cache[dev] != 0) {
        return cache[dev] == 2;
    }
    q4g_device_prop_t p{};
    const bool        ok = Q4G(GetDeviceProperties)(&p, dev) == Q4G(Success) && q4k_wmma_amd_arch(p.gcnArchName);
    if (dev >= 0 && dev < 64) {
        cache[dev] = ok ? 2 : 1;
    }
    return ok;
#else
    (void) a;
    (void) kernels2;
    return false;
#endif
}

void q4g_attn_pf(q4g_stream_t s, const q4a_attn & a, bool kernels2, uint16_t * kv_f16, int32_t kv_f16_cap_cells,
                 int32_t n_cu) {
    (void) q4k_attn_args_check(a, 1);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (q4g_p4_compiled() && q4g_p4_cur_dev() && q4g_p4_attn_pf(s, a)) {
        return;
    }
#endif
    const unsigned n_qblk = (unsigned) ((a.seq.T_cap + Q4_ATTNPF_BQ - 1) / Q4_ATTNPF_BQ);
    if (a.kv.kv_type == q4a_kv_f32) {
        auto *       k   = &q4k_attn_pf_entry<Q4_ATTNPF_NT, true, false>;
        const size_t lds = q4k_attn_pf_lds<true, false>();
        Q4_LAUNCH(k, dim3(n_qblk, (unsigned) a.kv.nkv, 1u), dim3((unsigned) Q4_ATTNPF_NT), lds, s, a, false);
    } else if (kernels2) {
        bool skip_dense = false;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (q4g_attn_pf_fa2_ok(a)) {
            const uint16_t * pre_kv   = nullptr;
            int32_t          pre_caps = 0;
            if (kv_f16 != nullptr && kv_f16_cap_cells > 0 && a.kv.kv_type == q4a_kv_q8_0) {
                const int32_t  max_blks = (kv_f16_cap_cells + 15) / 16;
                const int32_t  target_b = n_cu > 0 ? n_cu * 4 : 256;
                const unsigned gx       = (unsigned) (max_blks < target_b ? max_blks : target_b);
                if (!a.pf_fallback) Q4_LAUNCH(q4k_attn_pf_deq_kv_entry, dim3(gx, (unsigned) a.kv.nkv, 1u), dim3((unsigned) Q4_ATTNPF_NT), 0u,
                          s, a, kv_f16, kv_f16_cap_cells, (int32_t) gx);
                pre_kv   = kv_f16;
                pre_caps = kv_f16_cap_cells;
            }
            const unsigned n_qblk_fa2 = (unsigned) ((a.seq.T_cap + Q4_ATTNPF_FA2_BQ - 1) / Q4_ATTNPF_FA2_BQ);
            const size_t   lds        = q4k_attn_pf_fa2_lds();
            Q4_LAUNCH(q4k_attn_pf_fa2_entry, dim3(n_qblk_fa2, (unsigned) a.kv.nkv, 1u),
                      dim3((unsigned) Q4_ATTNPF_FA2_NT), lds, s, a, pre_kv, pre_caps);
            if (a.kp == 0) {
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
            if (q4g_attn_pf_fa2_sp_ok(a)) {
                const unsigned n_qblk_sp = (unsigned) ((a.seq.T_cap + Q4_ATTNPF_FA2_SP_BQ - 1) / Q4_ATTNPF_FA2_SP_BQ);
                const size_t   sp_lds    = q4k_attn_pf_fa2_sp_lds();
                Q4_LAUNCH(q4k_attn_pf_fa2_sp_entry, dim3(n_qblk_sp, (unsigned) a.kv.nkv, 1u),
                          dim3((unsigned) Q4_ATTNPF_FA2_SP_NT), sp_lds, s, a, pre_kv, pre_caps);
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
            skip_dense = true;
        }
#else
        (void) kv_f16;
        (void) kv_f16_cap_cells;
        (void) n_cu;
#endif
        auto *       k   = &q4k_attn_pf_entry<Q4_ATTNPF_NT, false, true>;
        const size_t lds = q4k_attn_pf_lds<false, true>();
        Q4_LAUNCH(k, dim3(n_qblk, (unsigned) a.kv.nkv, 1u), dim3((unsigned) Q4_ATTNPF_NT), lds, s, a, skip_dense);
    } else {
        auto *       k   = &q4k_attn_pf_entry<Q4_ATTNPF_NT, false, false>;
        const size_t lds = q4k_attn_pf_lds<false, false>();
        Q4_LAUNCH(k, dim3(n_qblk, (unsigned) a.kv.nkv, 1u), dim3((unsigned) Q4_ATTNPF_NT), lds, s, a, false);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_attn_pf_check() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, true, false>,
                                 Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) q4k_attn_pf_lds<true, false>());
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, true, false>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, false, false>,
                                 Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) q4k_attn_pf_lds<false, false>());
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, false, false>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, false, true>,
                                 Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) q4k_attn_pf_lds<false, true>());
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, false, true>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    int dev = 0;
    if (Q4G(GetDevice)(&dev) == Q4G(Success) && dev >= 0 && dev < 64) {
        if (q4g_cuda_kernel_capable_dev(dev, &q4k_attn_pf_fa2_entry, 80, q4k_attn_pf_fa2_lds())) {
            const auto rc = Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_fa2_entry,
                                                  Q4G(FuncAttributeMaxDynamicSharedMemorySize),
                                                  (int) q4k_attn_pf_fa2_lds());
            if (rc == Q4G(Success)) {
                q4g_check_kernel(&q4k_attn_pf_fa2_entry, Q4_ATTNPF_FA2_NT, "q4k_attn_pf_fa2");
                q4g_check_kernel(&q4k_attn_pf_deq_kv_entry, Q4_ATTNPF_NT, "q4k_attn_pf_deq_kv");
                (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_fa2_entry,
                                             Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
                fa2_ready[dev].store(true, std::memory_order_release);
            } else {
                (void) Q4G(GetLastError)();
            }
        }
        if (q4g_cuda_kernel_capable_dev(dev, &q4k_attn_pf_fa2_sp_entry, 80, q4k_attn_pf_fa2_sp_lds())) {
            const auto rc = Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_fa2_sp_entry,
                                                  Q4G(FuncAttributeMaxDynamicSharedMemorySize),
                                                  (int) q4k_attn_pf_fa2_sp_lds());
            if (rc == Q4G(Success)) {
                q4g_check_kernel(&q4k_attn_pf_fa2_sp_entry, Q4_ATTNPF_FA2_SP_NT, "q4k_attn_pf_fa2_sp");
                (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_fa2_sp_entry,
                                             Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
                fa2_sp_ready[dev].store(true, std::memory_order_release);
            } else {
                (void) Q4G(GetLastError)();
            }
        }
    }
    q4g_check_kernel(&q4k_attn_pf_entry<Q4_ATTNPF_NT, true, false>, Q4_ATTNPF_NT, "q4k_attn_pf<256, true, false>");
    q4g_check_kernel(&q4k_attn_pf_entry<Q4_ATTNPF_NT, false, false>, Q4_ATTNPF_NT, "q4k_attn_pf<256, false, false>");
    q4g_check_kernel(&q4k_attn_pf_entry<Q4_ATTNPF_NT, false, true>, Q4_ATTNPF_NT, "q4k_attn_pf<256, false, true>");
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    int dev = 0;
    q4g_device_prop_t p{};
    if (Q4G(GetDevice)(&dev) == Q4G(Success) && Q4G(GetDeviceProperties)(&p, dev) == Q4G(Success) &&
        q4k_wmma_amd_arch(p.gcnArchName)) {
        q4g_check_kernel(&q4k_attn_pf_entry<Q4_ATTNPF_NT, true, false>, Q4_ATTNPF_NT, "q4k_attn_pf<256, true, false>");
        q4g_check_kernel(&q4k_attn_pf_entry<Q4_ATTNPF_NT, false, false>, Q4_ATTNPF_NT, "q4k_attn_pf<256, false, false>");
        q4g_check_kernel(&q4k_attn_pf_entry<Q4_ATTNPF_NT, false, true>, Q4_ATTNPF_NT, "q4k_attn_pf<256, false, true>");
    }
#endif
}
