// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
// Standalone CUDA check, link q4g_attn.cu and q4_core with --fmad=false.
// Define Q4_TEST_PACKED_PF and also link q4g_attn_pf.cu and the P4 stubs for SM80+ FA2.
#include "gpu/q4k_attn.h"
#if defined(Q4_TEST_PACKED_PF)
#include "gpu/q4k_attn_pf.h"
#endif
#include "q4_kv_config.h"
#include "q4t_kvarn.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using namespace q4::kvarn;
using namespace q4::kvarn::reference;
constexpr int hd = 256;

struct allocations {
    std::vector<void *> ptrs;
    template<class T> T * make(size_t count) {
        void * p = nullptr;
#if defined(Q4_GPU_HIP)
        if (q4g_malloc_host_mapped(&p, count * sizeof(T)) != Q4G(Success)) throw q4::error("allocation");
#else
        if (cudaMallocManaged(&p, count * sizeof(T)) != cudaSuccess) throw q4::error("allocation");
#endif
        ptrs.push_back(p);
        return static_cast<T *>(p);
    }
    ~allocations() {
#if defined(Q4_GPU_HIP)
        for (auto p : ptrs) (void) q4g_free_host(p);
#else
        for (auto p : ptrs) (void) cudaFree(p);
#endif
    }
};

int g_mma_step = 8;

template<bool Fast = false, int Batch = q4a_attn_ta>
bool check(int k, int v, int tail, bool q4, bool stream = false, bool prefetch = true, bool q8 = false) {
    constexpr int tcap = 136, nh = Fast ? 8 : 2;
    // The first 128 selected cells leave the FP16 tail at rank tail + 128.
    // Cross two 1024-cell windows with an unaligned append and disjoint
    // selections from the prefix and the latest complete pools.
    const bool multiwindow = Fast && stream;
    const int start = multiwindow ? 2045 : std::max(128, tail) - (Fast ? 0 : 1);
    const int test_cells = start + tcap;
    allocations mem;
    auto * st = mem.make<q4_step>(1);
    *st = {};
    st->slot = 1;
    st->T = start;
    q4a_attn_prep p{};
    p.seq = {st, nullptr, start};
    auto & kv = p.kv;
    kv.hd = hd;
    kv.n_ctx = 512;
    while (kv.n_ctx < test_cells) kv.n_ctx *= 2;
    kv.nkv = 1;
    kv.kv_type = q4a_kv_q8_0;
    kv.k_bits = k;
    kv.v_bits = v;
    kv.k_q4 = q4;
    kv.v_q4 = !v && !q8;
    kv.tail = tail;
    kv.page_cells = 256;
    kv.max_pages = kv.n_ctx / kv.page_cells;
    auto * pages = mem.make<int32_t>(2 * kv.max_pages);
    for (int i = 0; i < kv.max_pages; ++i) {
        pages[i] = -1;
        pages[kv.max_pages + i] = kv.max_pages - 1 - i;
    }
    kv.page_tab = pages;
    kv.v_off = k ? 4 * tile_bytes(k) : 256 * q4a_kv_row_bytes(q4 ? q4a_kv_q4_0 : q4a_kv_q8_0, hd);
    kv.page_bytes = kv.v_off + (v ? 4 * tile_bytes(v) : 256 * q4a_kv_row_bytes(q8 ? q4a_kv_q8_0 : q4a_kv_q4_0, hd));
    kv.pages = mem.make<uint8_t>(kv.max_pages * kv.page_bytes);
    const auto enable_stream = [&](auto & kv) {
        kv.clock_layout = q4::kv_clock::layout::make(kv.n_ctx, 4096, 1, hd, k, v, q4, kv.v_q4);
        kv.clock_slot_bytes = kv.clock_layout.bytes;
        kv.clock_base = mem.make<uint8_t>(2 * kv.clock_slot_bytes);
        std::fill_n(kv.clock_base, 2 * kv.clock_slot_bytes, uint8_t(0));
        kv.clock_prefetch = prefetch;
    };
    if (stream) enable_stream(kv);
    kv.ring_cells = kv.n_ctx;
    kv.ring_v_off = kv.ring_cells * hd * 2;
    kv.ring_slot_bytes = 2 * kv.ring_v_off;
    kv.ring = mem.make<uint8_t>(2 * kv.ring_slot_bytes);
    auto * keys = mem.make<float>(test_cells * hd);
    auto * vals = mem.make<float>(test_cells * hd);
    auto * norm = mem.make<float>(hd);
    auto * qg = mem.make<float>(tcap * nh * hd * 2);
    auto * pools = mem.make<int>(tcap * 32);
    auto * ns = mem.make<int>(tcap);
    unsigned int seed = 732;
    auto randf = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return (seed >> 8) / 8388608.f - 1.f;
    };
    for (int i = 0; i < hd; ++i) norm[i] = 1;
    for (int i = 0; i < test_cells * hd; ++i) {
        keys[i] = randf();
        vals[i] = randf();
    }
    for (int i = 0; i < tcap * nh * hd * 2; ++i) qg[i] = randf();
    for (int t = 0; t < tcap; ++t) {
        ns[t] = 32;
        for (int j = 0; j < 32; ++j) {
            pools[t * 32 + j] = !Fast && j == 1 ? 0 : j;
            if constexpr (Fast) {
                if (stream && j >= 16) pools[t * 32 + j] = (start + t + 1) / 4 - 32 + j;
                // Exercise each side of a moving standard-format cutoff, including
                // selections that omit one of the two crossing pools.
                if (stream && !k && tail == 128 && t < 100 && (j == 14 || j == 15)) {
                    const int cut = ((start + t) / 8 * 8 - tail) / 4;
                    pools[t * 32 + j] = cut + j - 14 + (t % 3 - 1);
                }
            }
        }
    }
    p.k = keys;
    p.v = vals;
    p.k_norm = p.q_norm = norm;
    p.eps = 1.e-6f;
    p.ldk = p.ldv = hd;
    q4g_attn_prep(nullptr, p); // KV-only prefix
    if (Q4G(DeviceSynchronize)() != Q4G(Success)) return false;
    st->n0 = start;
    st->T = p.seq.T_cap = tcap;
    p.k += start * hd;
    p.v += start * hd;
    p.qg = qg;
    p.ldqg = 2 * nh * hd;
    p.nh = nh;
    p.q = mem.make<float>(tcap * nh * hd);
    p.gate = mem.make<float>(tcap * nh * hd);
    q4a_attn a{};
    a.seq = p.seq;
    a.kv = kv;
    a.nh = nh;
    a.scale = 1.f / 16;
    a.kp = 4;
    a.pools = pools;
    a.ld_pools = 32;
    a.n_sel = ns;
    a.q = p.q;
    a.gate = p.gate;
    a.ns_max = 3;
    a.out = mem.make<float>(tcap * nh * hd);
    a.pregate = mem.make<float>(tcap * nh * hd);
    a.part = mem.make<float>(q4a_attn_ta * nh * 64 * (hd + 2));
    q4g_attn_prep(nullptr, p);
#if defined(Q4_TEST_PACKED_PF)
    if constexpr (Fast) {
        const int capacity = multiwindow ? 1050 : kv.n_ctx;
        auto * scratch = mem.make<uint16_t>(64 + capacity * hd * 2);
        const auto run = [&](int cap, bool fallback) {
            return q4g_attn_pf_packed(nullptr, a, scratch, cap) && cudaDeviceSynchronize() == cudaSuccess &&
                   (*reinterpret_cast<int *>(scratch) != 0) == fallback;
        };
        if (!run(128, true)) return false;
        pools[1] = 0;
        if (!run(capacity, true)) return false;
        pools[1] = 1;
        // Discard any CLOCK fills by the two fallback invocations.
        if (stream) std::fill_n(kv.clock_base, 2 * kv.clock_slot_bytes, uint8_t(0));
        if (!run(capacity, false)) return false;
        if (stream) {
            const q4::kv_clock::cache idle(kv.clock_layout, kv.clock_base);
            const q4::kv_clock::cache live(kv.clock_layout, kv.clock_base + kv.clock_slot_bytes);
            // Pool 512 is sealed but still in the 128-cell tail for every query selecting it.
            if (idle.lookup(0) >= 0 || live.lookup(0) < 0 || (live.lookup(512) >= 0) != prefetch) return false;
        }
    } else
#endif
    q4g_attn(nullptr, a, Batch);
    if (Q4G(DeviceSynchronize)() != Q4G(Success)) return false;
    if (k && !stream) {
        // Replay the resident selection unchanged, with a cold CLOCK for each policy.
        auto streamed = a;
        enable_stream(streamed.kv);
        constexpr int count = tcap * nh * hd;
        streamed.out = mem.make<float>(count);
        streamed.pregate = mem.make<float>(count);
#if defined(Q4_TEST_PACKED_PF)
        auto * scratch = Fast ? mem.make<uint16_t>(64 + kv.n_ctx * hd * 2) : nullptr;
        if constexpr (!Fast) {
            if (scratch != nullptr) return false;
        }
#endif
        for (bool fill_tail : {false, true}) {
            auto & cache_kv = streamed.kv;
            cache_kv.clock_prefetch = fill_tail;
            std::fill_n(cache_kv.clock_base, 2 * cache_kv.clock_slot_bytes, uint8_t(0));
            std::memset(streamed.out, 0xff, count * sizeof(float));
            std::memset(streamed.pregate, 0xff, count * sizeof(float));
#if defined(Q4_TEST_PACKED_PF)
            if constexpr (Fast) {
                if (!q4g_attn_pf_packed(nullptr, streamed, scratch, kv.n_ctx) ||
                    cudaDeviceSynchronize() != cudaSuccess || *reinterpret_cast<int *>(scratch)) return false;
            } else
#endif
            {
                q4g_attn(nullptr, streamed, Batch);
                if (Q4G(DeviceSynchronize)() != Q4G(Success)) return false;
            }
            const q4::kv_clock::cache live(cache_kv.clock_layout, cache_kv.clock_base + cache_kv.clock_slot_bytes);
            if (live.lookup(0) < 0 || std::memcmp(a.out, streamed.out, count * sizeof(float)) ||
                std::memcmp(a.pregate, streamed.pregate, count * sizeof(float))) {
                std::fprintf(stderr, "CLOCK parity failed K=%d V=%d tail=%d fa2=%d prefetch=%d\n",
                             k, v, tail, int(Fast), int(fill_tail));
                return false;
            }
        }
        std::printf("CLOCK parity K=%d V=%d tail=%d fa2=%d prefetch=0,1 bytes=%zu per policy\n",
                    k, v, tail, int(Fast), 2 * count * sizeof(float));
    }
    if (stream && !Fast) {
        const q4::kv_clock::cache idle(kv.clock_layout, kv.clock_base);
        const q4::kv_clock::cache live(kv.clock_layout, kv.clock_base + kv.clock_slot_bytes);
        if (idle.lookup(0) >= 0 || live.lookup(0) < 0 || live.lookup(1) >= 0 || live.lookup(31) < 0) return false;
        vals[0] += 1.f;
        auto rewrite = p;
        rewrite.nh = 0;
        rewrite.k = keys;
        rewrite.v = vals;
        st->n0 = 0;
        st->T = 128;
        q4g_attn_prep(nullptr, rewrite);
        if (Q4G(DeviceSynchronize)() != Q4G(Success) || live.lookup(0) >= 0 || live.lookup(31) >= 0) return false;
        st->n0 = start;
        st->T = tcap;
        q4g_attn(nullptr, a, Batch);
        if (Q4G(DeviceSynchronize)() != Q4G(Success) || live.lookup(0) < 0) return false;
    }
    for (int r = 0; r < test_cells; ++r) {
        double ss = 0;
        for (int i = 0; i < hd; ++i) ss += keys[r * hd + i] * keys[r * hd + i];
        const double inv = 1 / std::sqrt(ss / hd + p.eps);
        for (int i = 0; i < hd; ++i) {
            if (q4a_ring_row(kv, 1, r, 0, true)[i] != q4::fp32_to_fp16(vals[r * hd + i])) return false;
            const float key = q4::fp16_to_fp32(q4a_ring_row(kv, 1, r, 0, false)[i]);
            if (!(std::abs(key - keys[r * hd + i] * inv) < 0.001)) return false;
        }
    }
    std::vector<float> history[2];
    for (int isv = 0; isv < 2; ++isv) {
        auto & dst = history[isv];
        dst.resize(test_cells * hd);
        const int bits = isv ? v : k;
        if (bits) {
            matrix m;
            for (int r = 0; r + 128 <= test_cells; r += 128) {
                for (int i = 0; i < 2; ++i) {
                    if (!decode(q4a_kv_tile(kv, 1, r, 0, i, isv != 0), tile_bytes(bits), bits, m)) return false;
                    for (int j = 0; j < 128; ++j)
                        std::copy_n(m.data() + j * 128, 128, dst.data() + (r + j) * hd + i * 128);
                }
            }
        } else {
            for (int r = 0; r < test_cells; ++r) {
                auto * row = isv ? q4a_v_row(kv, 1, r, 0) : q4a_k_row(kv, 1, r, 0);
                q4::dequantize_row((isv && !q8) || q4 ? q4a_kv_q4_0 : q4a_kv_q8_0, row, dst.data() + r * hd, hd);
            }
        }
    }
    double err = 0, fp16_err = 0;
    const auto rounded = [](float x) { return q4::fp16_to_fp32(q4::fp32_to_fp16(x)); };
    (void) rounded;
    for (int t : {0, 1, 2, 66, 127, 128, 129, 135}) {
        const int rank = t + start;
        for (int h = 0; h < nh; ++h) {
            const int offset = (t * nh + h) * hd;
            double sum = 0, out[hd] = {};
            double fp16_sum = 0, fp16_out[hd] = {};
            if constexpr (!Fast) {
                fp16_err += fp16_sum + fp16_out[0];
            }
            for (int e = 0; e < 128 + (rank + 1) % 4; ++e) {
                const int r = e < 128 ? pools[t * 32 + e / 4] * 4 + e % 4 : (rank + 1) / 4 * 4 + e - 128;
                const bool raw = k ? r >= rank / 128 * 128 - tail : rank - r < tail;
                auto read = [&](int plane, int i) {
                    return raw ? q4::fp16_to_fp32(q4a_ring_row(kv, 1, r, 0, plane != 0)[i]) : history[plane][r * hd + i];
                };
                double dot = 0;
                for (int i = 0; i < hd; ++i) dot += a.q[offset + i] * read(0, i);
                const double weight = std::exp(dot * a.scale);
                sum += weight;
                for (int i = 0; i < hd; ++i) out[i] += weight * read(1, i);
                if constexpr (Fast) {
                    // FA2 packs scaled Q and reconstructed KV into half. Model the
                    // FP16 MMA score rounding per hardware MMA dot-product chunk
                    // (8 channels on Ampere/Ada/Hopper, 16 channels on Blackwell SM100+).
                    // Keep softmax and the weighted sum independent in double.
                    double score = 0;
                    for (int i = 0; i < hd; ++i) {
                        const float q = rounded(a.q[offset + i] * (a.scale * 1.44269504f));
                        score += double(q) * rounded(read(0, i));
                        if ((i + 1) % g_mma_step == 0) score = rounded(float(score));
                    }
                    const double w = std::exp2(score);
                    fp16_sum += w;
                    for (int i = 0; i < hd; ++i) fp16_out[i] += w * rounded(read(1, i));
                }
            }
            for (int i = 0; i < hd; ++i) {
                const double diff = std::abs(out[i] / sum - a.pregate[offset + i]);
                if (!std::isfinite(diff)) return false;
                err = std::max(err, diff);
                if constexpr (Fast) {
                    const double delta = std::abs(fp16_out[i] / fp16_sum - a.pregate[offset + i]);
                    if (!std::isfinite(delta)) return false;
                    fp16_err = std::max(fp16_err, delta);
                }
            }
        }
    }
    std::printf("K=%d V=%d q4=%d tail=%d stream=%d prefetch=%d q8=%d fa2=%d max_error=%.8g fp16_error=%.8g\n",
                k, v, int(q4), tail, int(stream), int(prefetch), int(q8), int(Fast), err, fp16_err);
    if (!Fast) return err < 1.e-5;
    // Preserve the original full-precision FA2 comparisons alongside the expanded FP16 matrix.
    const bool original = q4 || (k == 6 && v == 4 && tail == 128) || (k == 4 && v == 4 && tail == 0);
    return fp16_err < 1.e-3 && (!original || err < 1.e-3);
}
} // namespace

int main() {
    int count = 0;
    const auto status = Q4G(GetDeviceCount)(&count);
    if (status == Q4G(ErrorNoDevice) || status == Q4G(ErrorInsufficientDriver) || (status == Q4G(Success) && !count)) {
        std::fprintf(stderr, "GPU device unavailable\n");
        return 77;
    }
    if (status != Q4G(Success)) return 1;
    q4g_attn_check();
    if (!check<false, 1>(6, 4, 128, false) || !check<false, 4>(3, 2, 0, false, true) ||
        !check<false, 8>(0, 0, 0, true)) return 1;
#if defined(Q4_TEST_PACKED_PF)
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 1;
    g_mma_step = (prop.major >= 10) ? 16 : 8;
    if (prop.major >= 8) {
        q4g_attn_pf_check();
        if (!check<true>(0, 0, 0, true)) return 1;
        for (bool q4 : {false, true}) {
            if (!check<true>(0, 0, 128, q4) || !check<true>(0, 0, 512, q4)) return 1;
            for (bool prefetch : {false, true})
                if (!check<true>(0, 0, 128, q4, true, prefetch)) return 1;
        }
        for (bool prefetch : {false, true})
            if (!check<true>(6, 4, 128, false, true, prefetch)) return 1;
    }
#endif
    bool passed = true;
    for (int k = 2; k <= 8; ++k) {
        for (int v = 2; v <= 8; ++v) {
            if (!q4::kvarn_pair(k, v)) continue;
            for (int tail : {0, 128, 512, 2048}) {
                if (!check(k, v, tail, false)) passed = false;
#if defined(Q4_TEST_PACKED_PF)
                if (prop.major >= 8 && !check<true>(k, v, tail, false)) passed = false;
#endif
            }
        }
    }
    return check(0, 0, 128, false) && check(0, 0, 0, true) &&
           check(6, 4, 128, false, true) && check(3, 2, 0, false, true, false) &&
           check(0, 0, 128, false, true) && check(0, 0, 0, true, true) &&
           check(0, 0, 0, false, true, false, true) && passed ? 0 : 1;
}
