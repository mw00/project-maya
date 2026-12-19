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
static __global__ void Q4_LAUNCH_BOUNDS(512) q4k_seal_entry(q4a_attn_prep a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4::kvarn::seal_group(q4_item(), lds, a);
}

template<int K, int V>
__global__ void Q4_LAUNCH_BOUNDS(64) q4k_packed_entry(q4a_attn a) {
    q4::kvarn::partial<K, V>(q4_item(), a);
}

using q4g_partial_fn = void (*)(q4a_attn);

template<int I = 0> static q4g_partial_fn q4g_packed_fn(int k, int v) {
    if (k == 0 && v == 0) return &q4k_packed_entry<0, 0>;
    constexpr int K = 2 + I / 7, V = 2 + I % 7;
    if constexpr (q4::kvarn_pair(K, V)) {
        if (k == K && v == V) return &q4k_packed_entry<K, V>;
    }
    if constexpr (I < 48) return q4g_packed_fn<I + 1>(k, v);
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
    q4k_attn_merge<NT>(q4_item(), lds, a);
}

void q4g_attn_prep(q4g_stream_t s, const q4a_attn_prep & a) {
    const uint64_t lds  = q4k_attn_prep_check(a);
    const int      rows = a.nh + 2 * a.kv.nkv + a.ih;
    {
        if (q4k_packed(a.kv) && a.kv.hd != 256) throw q4::error("packed KV requires head dimension 256");
#if defined(Q4_GPU_EMU)
        if (q4k_packed(a.kv)) throw q4::error("packed KV requires CUDA or HIP");
#endif
        auto * k = q4k_packed(a.kv) ? &q4k_attn_prep_entry<q4g_attn_nt, true> : &q4k_attn_prep_entry<q4g_attn_nt>;
        Q4_LAUNCH(k, dim3((unsigned) ((rows + 15) / 16), (unsigned) a.seq.T_cap, 1u),
                  dim3((unsigned) q4g_attn_nt), (size_t) lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
#if !defined(Q4_GPU_EMU)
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
    auto * packed = q4k_packed(a0.kv) ? q4g_packed_fn(a0.kv.k_bits, a0.kv.v_bits) : nullptr;
#else
    if (q4k_packed(a0.kv)) throw q4::error("packed KV requires CUDA or HIP");
#endif
    for (int t0 = 0; t0 < a0.seq.T_cap; t0 += ta) {
        q4a_attn  a = a0;
        const int n = a0.seq.T_cap - t0 < ta ? a0.seq.T_cap - t0 : ta;
        a.t0        = t0;
#if !defined(Q4_GPU_EMU)
        if (packed) {
            Q4_LAUNCH(packed, dim3((unsigned) a.ns_max, (unsigned) ((a.nh + 1) / 2), (unsigned) n),
                      dim3(64u), 0, s, a);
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
    q4g_check_kernel(&q4k_packed_entry<0, 0>, 64, "standard packed attention");
    q4::for_each_kvarn_pair([](int k, int v) {
        q4g_check_kernel(q4g_packed_fn(k, v), 64, "KVarN attention");
    });
#endif
    q4g_check_kernel(&q4k_attn_prep_entry<q4g_attn_nt>, q4g_attn_nt, "q4k_attn_prep<256>");
    q4g_check_kernel(&q4k_attn_entry<q4g_attn_nt>, q4g_attn_nt, "q4k_attn<256>");
    q4g_check_kernel(&q4k_attn_merge_entry<q4g_attn_nt>, q4g_attn_nt, "q4k_attn_merge<256>");
}
