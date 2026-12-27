// Project Maya - qwen4moe
//
// q4g_attn.cu - the CUDA / HIP / emulation entry points and launchers of the attention kernels (gpu/q4k_attn.h,
// docs/qwen4moe/GPU_DESIGN.md 4.8.2, 4.8.7). The SYCL twin is sycl/q4s_attn.cpp.
//
//   q4g_attn_prep(s, a)     q4k_attn_prep<256> on (ceil((nh + 2*nkv + ih)/16), T_cap)
//   q4g_attn(s, a, ta)      per sub-batch of ta <= 32 tokens: q4k_attn<256> on (ns_max, nkv, n), then
//                           q4k_attn_merge<256> on (nh, n)
//   q4g_attn_check()        at context creation (rule R4)
//
// Shapes are checked (q4::error) before anything is queued; the launches are checked with Q4G_CHECK.

#include "q4k_attn.h"
#include "q4k_attn_packed.h"
#include "../q4_kv_config.h"

#if !defined(Q4_GPU_EMU)
static __global__ void Q4_LAUNCH_BOUNDS(1) q4k_invalidate_entry(q4a_attn_prep a) {
    q4::kvarn::invalidate(a);
}
static __global__ void Q4_LAUNCH_BOUNDS(1) q4k_plan_entry(q4a_attn a, int n) {
    q4::kvarn::plan(a, n);
}
static __global__ void Q4_LAUNCH_BOUNDS(128) q4k_gather_entry(q4a_attn a) {
    q4::kvarn::gather(q4_item(), a, 128);
}

static void q4g_clock_check(const q4a_kv & kv) {
    if (!kv.clock_base) return;
    const auto & l = kv.clock_layout;
    const auto want = q4::kv_clock::layout::make(kv.n_ctx, l.capacity * 4, kv.nkv, kv.hd,
                                                  kv.k_bits, kv.v_bits, kv.k_q4, kv.v_q4);
    if (kv.kv_type != q4a_kv_q8_0 || !want.bytes || kv.clock_slot_bytes < l.bytes ||
        want.bytes != l.bytes || want.capacity != l.capacity || want.pools != l.pools ||
        want.k_bytes != l.k_bytes || want.frame_bytes != l.frame_bytes || want.payload != l.payload ||
        want.channel_bytes != l.channel_bytes || want.channels_count != l.channels_count || want.groups != l.groups)
        throw q4::error("attn: incompatible CLOCK layout");
}

static __global__ void Q4_LAUNCH_BOUNDS(512) q4k_seal_entry(q4a_attn_prep a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4::kvarn::seal_group(q4_item(), lds, a);
}

template<int NT, int K, int V>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_packed_entry(q4a_attn a) {
    Q4_DYNAMIC_SMEM(float, scratch);
    if (a.pf_fallback && !*a.pf_fallback) return;
    q4::kvarn::partial<NT, K, V>(q4_item(), a, scratch);
}

using q4g_partial_fn = void (*)(q4a_attn);

template<int NT, int I = 0> static q4g_partial_fn q4g_packed_fn(int k, int v) {
    if (k == 0 && v == 0) return &q4k_packed_entry<NT, 0, 0>;
    constexpr int K = 2 + I / 7, V = 2 + I % 7;
    if constexpr (q4::kvarn_pair(K, V)) {
        if (k == K && v == V) return &q4k_packed_entry<NT, K, V>;
    }
    if constexpr (I < 48) return q4g_packed_fn<NT, I + 1>(k, v);
    else throw q4::error("attn: KVarN pair not compiled");
}
#endif

constexpr int q4g_attn_nt = 256;

template <int NT, bool Packed = false> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_prep_entry(const q4a_attn_prep a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_prep<NT, Packed>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_entry(const q4a_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_merge_entry(const q4a_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    if (a.pf_fallback && !*a.pf_fallback) return;
    q4k_attn_merge<NT>(q4_item(), lds, a);
}

void q4g_attn_prep(q4g_stream_t s, const q4a_attn_prep & a) {
    const uint64_t lds  = q4k_attn_prep_check(a);
    const int      rows = a.nh + 2 * a.kv.nkv + a.ih;
    {
        if (q4k_packed(a.kv) && a.kv.hd != 256) throw q4::error("packed KV requires head dimension 256");
#if defined(Q4_GPU_EMU)
        if (q4k_packed(a.kv)) throw q4::error("packed KV requires CUDA or HIP");
#else
        q4g_clock_check(a.kv);
#endif
        auto * k = q4k_packed(a.kv) ? &q4k_attn_prep_entry<q4g_attn_nt, true> : &q4k_attn_prep_entry<q4g_attn_nt>;
        Q4_LAUNCH(k, dim3((unsigned) ((rows + 15) / 16), (unsigned) a.seq.T_cap, 1u),
                  dim3((unsigned) q4g_attn_nt), (size_t) lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
#if !defined(Q4_GPU_EMU)
    if (a.kv.clock_base) {
        auto * k = &q4k_invalidate_entry;
        Q4_LAUNCH(k, dim3(1u), dim3(1u), 0, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
    if (a.kv.k_bits) {
        const int groups = (a.seq.T_cap + 127) / 128;
        auto * k = &q4k_seal_entry;
        Q4_LAUNCH(k, dim3((unsigned) (2 * a.kv.nkv), (unsigned) groups, 2u),
                  dim3(q4::kvarn::seal_threads), q4::kvarn::seal_lds_bytes, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
#endif
}

void q4g_attn(q4g_stream_t s, const q4a_attn & a0, int ta) {
    const uint64_t lds = q4k_attn_args_check(a0, ta);
#if !defined(Q4_GPU_EMU)
    if (q4k_packed(a0.kv) && a0.kv.hd != 256) throw q4::error("packed KV requires head dimension 256");
    auto * packed = q4k_packed(a0.kv) ? q4g_packed_fn<64>(a0.kv.k_bits, a0.kv.v_bits) : nullptr;
#if defined(Q4_GPU_HIP)
    // Keep the logical warps in a wave64 on the same selected row.
    constexpr q4g_partial_fn decode = nullptr;
#else
    auto * decode = packed && (a0.nh / a0.kv.nkv) % 2 == 0
                       ? q4g_packed_fn<256>(a0.kv.k_bits, a0.kv.v_bits) : nullptr;
#endif
    q4g_clock_check(a0.kv);
#else
    if (q4k_packed(a0.kv)) throw q4::error("packed KV requires CUDA or HIP");
#endif
    for (int t0 = 0; t0 < a0.seq.T_cap; t0 += ta) {
        q4a_attn  a = a0;
        const int n = a0.seq.T_cap - t0 < ta ? a0.seq.T_cap - t0 : ta;
        a.t0        = t0;
#if !defined(Q4_GPU_EMU)
        if (packed) {
            if (a.kv.clock_base && a.kp == 4) {
                auto * plan = &q4k_plan_entry;
                auto * gather = &q4k_gather_entry;
                Q4_LAUNCH(plan, dim3(1u), dim3(1u), 0, s, a, n);
                Q4G_CHECK(Q4G(GetLastError)());
                Q4_LAUNCH(gather, dim3(128u), dim3(128u), 0, s, a);
                Q4G_CHECK(Q4G(GetLastError)());
            }
            const bool split = decode && n <= 8;
            auto * kernel = split ? decode : packed;
            const int blocks = (a.nh + 1) / 2;
            Q4_LAUNCH(kernel, dim3((unsigned) a.ns_max, (unsigned) blocks, (unsigned) n),
                      dim3(split ? 256u : 64u), split ? 8 * 258 * sizeof(float) : 0, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        } else
#endif
        {
            auto * k = &q4k_attn_entry<q4g_attn_nt>;
            Q4_LAUNCH(k, dim3((unsigned) a.ns_max, (unsigned) a.kv.nkv, (unsigned) n),
                      dim3((unsigned) q4g_attn_nt), (size_t) lds, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
        {
            auto * k = &q4k_attn_merge_entry<q4g_attn_nt>;
            Q4_LAUNCH(k, dim3((unsigned) a.nh, (unsigned) n, 1u),
                      dim3((unsigned) q4g_attn_nt), (size_t) (q4a_attn_slots * 4), s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
    }
}

void q4g_attn_check() {
#if !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_attn_prep_entry<q4g_attn_nt, true>, q4g_attn_nt, "packed KV prep");
    q4g_check_kernel(&q4k_seal_entry, q4::kvarn::seal_threads, "KVarN seal");
    q4g_check_kernel(&q4k_invalidate_entry, 1, "CLOCK invalidate");
    q4g_check_kernel(&q4k_plan_entry, 1, "CLOCK plan");
    q4g_check_kernel(&q4k_gather_entry, 128, "CLOCK gather");
    q4g_check_kernel(&q4k_packed_entry<64, 0, 0>, 64, "standard packed attention");
#if !defined(Q4_GPU_HIP)
    q4g_check_kernel(&q4k_packed_entry<256, 0, 0>, 256, "standard packed decode");
#endif
    q4::for_each_kvarn_pair([](int k, int v) {
        q4g_check_kernel(q4g_packed_fn<64>(k, v), 64, "KVarN attention");
#if !defined(Q4_GPU_HIP)
        q4g_check_kernel(q4g_packed_fn<256>(k, v), 256, "KVarN decode");
#endif
    });
#endif
    q4g_check_kernel(&q4k_attn_prep_entry<q4g_attn_nt>, q4g_attn_nt, "q4k_attn_prep<256>");
    q4g_check_kernel(&q4k_attn_entry<q4g_attn_nt>, q4g_attn_nt, "q4k_attn<256>");
    q4g_check_kernel(&q4k_attn_merge_entry<q4g_attn_nt>, q4g_attn_nt, "q4k_attn_merge<256>");
}
