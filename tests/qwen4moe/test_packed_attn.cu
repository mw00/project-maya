// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Standalone CUDA check, link q4g_attn.cu and q4_core with --fmad=false.
// Define Q4_TEST_PACKED_PF and also link q4g_attn_pf.cu and the P4 stubs for SM80+ FA2.
#include "gpu/q4k_attn.h"
#if defined(Q4_TEST_PACKED_PF)
#include "gpu/q4k_attn_pf.h"
#endif
#include "q4t_kvarn.h"

#include <cstdio>
#include <vector>

namespace {
using namespace q4::kvarn;
using namespace q4::kvarn::reference;
constexpr int hd = 256;

struct allocations {
    std::vector<void *> ptrs;
    template<class T> T * make(size_t count) {
        T * p;
        if (cudaMallocManaged(&p, count * sizeof(T)) != cudaSuccess) throw q4::error("allocation");
        ptrs.push_back(p);
        return p;
    }
    ~allocations() {
        for (auto p : ptrs) cudaFree(p);
    }
};

template<bool Fast = false, int Batch = q4a_attn_ta>
bool check(int k, int v, int tail, bool q4, bool stream = false, bool prefetch = true, bool q8 = false) {
    constexpr int start = Fast ? 128 : 127, tcap = 136, test_cells = start + tcap, nh = Fast ? 8 : 2;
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
    kv.nkv = 1;
    kv.kv_type = q4a_kv_q8_0;
    kv.k_bits = k;
    kv.v_bits = v;
    kv.k_q4 = q4;
    kv.v_q4 = !v && !q8;
    kv.tail = tail;
    kv.page_cells = 256;
    kv.max_pages = 2;
    auto * pages = mem.make<int32_t>(4);
    pages[0] = pages[1] = -1;
    pages[2] = 1;
    pages[3] = 0;
    kv.page_tab = pages;
    kv.v_off = k ? 4 * tile_bytes(k) : 256 * q4a_kv_row_bytes(q4 ? q4a_kv_q4_0 : q4a_kv_q8_0, hd);
    kv.page_bytes = kv.v_off + (v ? 4 * tile_bytes(v) : 256 * q4a_kv_row_bytes(q8 ? q4a_kv_q8_0 : q4a_kv_q4_0, hd));
    kv.pages = mem.make<uint8_t>(2 * kv.page_bytes);
    if (stream) {
        kv.clock_layout = q4::kv_clock::layout::make(kv.n_ctx, 4096, 1, hd, k, v, q4, kv.v_q4);
        kv.clock_slot_bytes = kv.clock_layout.bytes;
        kv.clock_base = mem.make<uint8_t>(2 * kv.clock_slot_bytes);
        std::fill_n(kv.clock_base, 2 * kv.clock_slot_bytes, uint8_t(0));
        kv.clock_prefetch = prefetch;
    }
    kv.ring_cells = 512;
    kv.ring_v_off = 512 * hd * 2;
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
        for (int j = 0; j < 32; ++j) pools[t * 32 + j] = !Fast && j == 1 ? 0 : j;
    }
    p.k = keys;
    p.v = vals;
    p.k_norm = p.q_norm = norm;
    p.eps = 1.e-6f;
    p.ldk = p.ldv = hd;
    q4g_attn_prep(nullptr, p); // KV-only prefix
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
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
        auto * scratch = mem.make<uint16_t>(64 + 512 * hd * 2);
        const auto run = [&](int cap, bool fallback) {
            return q4g_attn_pf_packed(nullptr, a, scratch, cap) && cudaDeviceSynchronize() == cudaSuccess &&
                   (*reinterpret_cast<int *>(scratch) != 0) == fallback;
        };
        if (!run(128, true)) return false;
        pools[1] = 0;
        if (!run(512, true)) return false;
        pools[1] = 1;
        if (!run(512, false)) return false;
    } else
#endif
    q4g_attn(nullptr, a, Batch);
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    if (stream) {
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
        if (cudaDeviceSynchronize() != cudaSuccess || live.lookup(0) >= 0 || live.lookup(31) >= 0) return false;
        st->n0 = start;
        st->T = tcap;
        q4g_attn(nullptr, a, Batch);
        if (cudaDeviceSynchronize() != cudaSuccess || live.lookup(0) < 0) return false;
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
            for (int r = 0; r < 256; r += 128) {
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
    double err = 0;
    for (int t : {0, 1, 2, 66, 128, 129, 135}) {
        const int rank = t + start;
        for (int h = 0; h < nh; ++h) {
            const int offset = (t * nh + h) * hd;
            double sum = 0, out[hd] = {};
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
            }
            for (int i = 0; i < hd; ++i) {
                const double diff = std::abs(out[i] / sum - a.pregate[offset + i]);
                if (!std::isfinite(diff)) return false;
                err = std::max(err, diff);
            }
        }
    }
    std::printf("K=%d V=%d q4=%d tail=%d stream=%d prefetch=%d q8=%d max_error=%.8g\n",
                k, v, int(q4), tail, int(stream), int(prefetch), int(q8), err);
    // FA2 rounds Q, reconstructed K/V and softmax weights to FP16.
    return err < (Fast ? 1.e-3 : 1.e-5);
}
} // namespace

int main() {
    q4g_attn_check();
    if (!check<false, 1>(6, 4, 128, false) || !check<false, 4>(3, 2, 0, false, true) ||
        !check<false, 8>(0, 0, 0, true)) return 1;
#if defined(Q4_TEST_PACKED_PF)
    q4g_attn_pf_check();
    if (!check<true>(6, 4, 128, false) || !check<true>(4, 4, 0, false) ||
        !check<true>(0, 0, 0, true)) return 1;
#endif
    return check(6, 4, 128, false) && check(3, 2, 0, false) && check(8, 8, 128, false) &&
           check(0, 0, 128, false) && check(0, 0, 0, true) &&
           check(6, 4, 128, false, true) && check(3, 2, 0, false, true, false) &&
           check(0, 0, 128, false, true) && check(0, 0, 0, true, true) &&
           check(0, 0, 0, false, true, false, true) ? 0 : 1;
}
