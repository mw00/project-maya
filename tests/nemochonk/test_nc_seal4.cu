// Standalone GPU parity & streaming correctness test for nc_kv_seal4.
#include "nc_kv_seal4.hpp"
#include <string>
#include <algorithm>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CK(e) do { cudaError_t _e = (e); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA ERR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)

static void cpu_ref_attn(const float * q, const float * k, const float * v,
                         const int32_t * sel, int n_kv, int topk, bool do_sel,
                         int nh, int hd, float scale, float * out) {
    int width = do_sel ? topk : n_kv;
    for (int h = 0; h < nh; ++h) {
        std::vector<float> scores(width, -1e30f);
        float m = -1e30f;
        for (int i = 0; i < width; ++i) {
            int c = do_sel ? sel[i] : i;
            if (c < 0 || c >= n_kv) continue;
            float dot = 0.0f;
            for (int d = 0; d < hd; ++d) dot += q[h * hd + d] * k[c * hd + d];
            scores[i] = dot * scale;
            if (scores[i] > m) m = scores[i];
        }
        float l = 0.0f;
        std::vector<float> acc(hd, 0.0f);
        for (int i = 0; i < width; ++i) {
            int c = do_sel ? sel[i] : i;
            if (c < 0 || c >= n_kv) continue;
            float p = std::exp(scores[i] - m);
            l += p;
            for (int d = 0; d < hd; ++d) acc[d] += p * v[c * hd + d];
        }
        for (int d = 0; d < hd; ++d) out[h * hd + d] = acc[d] / l;
    }
}

static void rel_err(const char * name, const std::vector<float> & got, const std::vector<float> & ref, double max_rel) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = (double) got[i] - (double) ref[i];
        num += d * d;
        den += (double) ref[i] * (double) ref[i];
    }
    double r = std::sqrt(num / std::max(1e-30, den));
    printf("  %-32s rel_rms=%.6f (limit %.6f) %s\n", name, r, max_rel, r <= max_rel ? "PASS" : "FAIL");
    if (!(r <= max_rel)) exit(2);  // (a NaN fails too)
}

int main() {
    CK(cudaSetDevice(0));
    constexpr int nh = 16, nkv = 1, hd = 256, N = 640, topk = 256;
    const float scale = 1.0f / std::sqrt((float) hd);
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> h_k(N * hd), h_v(N * hd), h_q(nh * hd);
    for (auto & x : h_k) x = dist(rng);
    for (auto & x : h_v) x = dist(rng);
    for (auto & x : h_q) x = dist(rng) * 0.5f;

    float *d_k, *d_v, *d_q, *d_out, *d_scr, *d_dk, *d_dv;
    CK(cudaMalloc(&d_k, h_k.size() * 4));
    CK(cudaMalloc(&d_v, h_v.size() * 4));
    CK(cudaMalloc(&d_q, h_q.size() * 4));
    CK(cudaMalloc(&d_out, h_q.size() * 4));
    CK(cudaMalloc(&d_scr, nh * 16 * 258 * 4));
    CK(cudaMalloc(&d_dk, h_k.size() * 4));
    CK(cudaMalloc(&d_dv, h_v.size() * 4));
    CK(cudaMemcpy(d_k, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_v, h_v.data(), h_v.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));

    // Test 1: Resident seal4 prefill + decode + attention (dense + sparse)
    const int64_t max_blks = nc::seal4_blocks_for(N);
    uint8_t *kp, *vp, *aux;
    CK(cudaMalloc(&kp, nc::seal4_pool_bytes(max_blks, nkv, hd)));
    CK(cudaMalloc(&vp, nc::seal4_pool_bytes(max_blks, nkv, hd)));
    CK(cudaMalloc(&aux, nc::seal4_aux_bytes(nkv, hd)));
    nc::Seal4State st;
    nc::seal4_assign_aux(st, kp, vp, nullptr, nullptr, aux, nkv, hd, 0);
    nc::seal4_reset(st, nullptr);
    nc::seal4_append_host(st, d_k, d_v, N - 40, 0, nkv, hd, nullptr);
    for (int t = N - 40; t < N; ++t) {
        nc::seal4_append_dev(st, d_k + t * hd, d_v + t * hd, 1, t, nullptr, nkv, hd, nullptr);
    }
    CK(cudaDeviceSynchronize());
    int32_t su = nc::seal4_sealed_until_sync(st);
    printf("Resident sealed_until=%d (expect %d)\n", su, ((N - 32) & ~15));
    if (su != ((N - 32) & ~15)) return 3;

    nc::seal4_dequant_rows(st, 0, N, nkv, hd, d_dk, d_dv, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> h_dk(h_k.size()), h_dv(h_v.size());
    CK(cudaMemcpy(h_dk.data(), d_dk, h_k.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_dv.data(), d_dv, h_v.size() * 4, cudaMemcpyDeviceToHost));
    rel_err("dequant_K_vs_orig", h_dk, h_k, 0.14f);
    rel_err("dequant_V_vs_orig", h_dv, h_v, 0.14f);

    // A prompt read in several calls must be stored like one read in a single call: the blocks a call leaves unsealed
    // (the newest kSealLagToks) are the next call's to seal. The pools start as 0xFF so a block nobody wrote shows.
    for (int chunk : {64, 100, 256}) {
        CK(cudaMemset(kp, 0xFF, nc::seal4_pool_bytes(max_blks, nkv, hd)));
        CK(cudaMemset(vp, 0xFF, nc::seal4_pool_bytes(max_blks, nkv, hd)));
        nc::seal4_reset(st, nullptr);
        for (int t = 0; t < N; t += chunk) {
            nc::seal4_append_host(st, d_k + t * hd, d_v + t * hd, std::min(chunk, N - t), t, nkv, hd, nullptr);
        }
        nc::seal4_dequant_rows(st, 0, N, nkv, hd, d_dk, d_dv, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> c_dk(h_k.size()), c_dv(h_v.size());
        CK(cudaMemcpy(c_dk.data(), d_dk, h_k.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(c_dv.data(), d_dv, h_v.size() * 4, cudaMemcpyDeviceToHost));
        rel_err(("chunked_" + std::to_string(chunk) + "_K_vs_orig").c_str(), c_dk, h_k, 0.14f);
        rel_err(("chunked_" + std::to_string(chunk) + "_V_vs_orig").c_str(), c_dv, h_v, 0.14f);
    }
    nc::seal4_reset(st, nullptr);
    nc::seal4_append_host(st, d_k, d_v, N - 40, 0, nkv, hd, nullptr);
    for (int t = N - 40; t < N; ++t) {
        nc::seal4_append_dev(st, d_k + t * hd, d_v + t * hd, 1, t, nullptr, nkv, hd, nullptr);
    }
    CK(cudaDeviceSynchronize());

    // Compare attention vs exact dequantized K/V (tests attention math precisely!)
    std::vector<float> ref_dense(nh * hd), got_dense(nh * hd);
    cpu_ref_attn(h_q.data(), h_dk.data(), h_dv.data(), nullptr, N, topk, false, nh, hd, scale, ref_dense.data());
    nc::seal4_attn_256(st, d_q, nullptr, 1, nh, nkv, topk, scale, N - 1, nullptr, 0, false, 1, nullptr, d_out, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got_dense.data(), d_out, got_dense.size() * 4, cudaMemcpyDeviceToHost));
    rel_err("attn_dense_ns1_vs_deq", got_dense, ref_dense, 1e-3f);

    nc::seal4_attn_256(st, d_q, nullptr, 1, nh, nkv, topk, scale, N - 1, nullptr, 0, false, 8, d_scr, d_out, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got_dense.data(), d_out, got_dense.size() * 4, cudaMemcpyDeviceToHost));
    rel_err("attn_dense_ns8_vs_deq", got_dense, ref_dense, 1e-3f);

    // Sparse top-k selection covering sink, sealed, and ring tokens
    std::vector<int32_t> h_sel(topk);
    for (int i = 0; i < topk; ++i) h_sel[i] = (i * 2 + (i % 3)) % N;
    int32_t * d_sel;
    CK(cudaMalloc(&d_sel, topk * 4));
    CK(cudaMemcpy(d_sel, h_sel.data(), topk * 4, cudaMemcpyHostToDevice));
    std::vector<float> ref_sp(nh * hd), got_sp(nh * hd);
    cpu_ref_attn(h_q.data(), h_dk.data(), h_dv.data(), h_sel.data(), N, topk, true, nh, hd, scale, ref_sp.data());
    nc::seal4_attn_256(st, d_q, d_sel, 1, nh, nkv, topk, scale, N - 1, nullptr, 0, true, 4, d_scr, d_out, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got_sp.data(), d_out, got_sp.size() * 4, cudaMemcpyDeviceToHost));
    rel_err("attn_sparse_ns4_vs_deq", got_sp, ref_sp, 1e-3f);

    // Test 2: Streamed seal4 (ring_blocks = 12, host-mapped mirror) must match resident BIT-IDENTICALLY!
    constexpr int64_t ring_blks = 12;
    uint8_t *kp2, *vp2, *hkp, *hvp, *aux2;
    CK(cudaMalloc(&kp2, nc::seal4_pool_bytes(ring_blks, nkv, hd)));
    CK(cudaMalloc(&vp2, nc::seal4_pool_bytes(ring_blks, nkv, hd)));
    CK(cudaHostAlloc(&hkp, nc::seal4_pool_bytes(max_blks, nkv, hd), cudaHostAllocMapped));
    CK(cudaHostAlloc(&hvp, nc::seal4_pool_bytes(max_blks, nkv, hd), cudaHostAllocMapped));
    uint8_t *dhkp, *dhvp;
    CK(cudaHostGetDevicePointer(&dhkp, hkp, 0));
    CK(cudaHostGetDevicePointer(&dhvp, hvp, 0));
    CK(cudaMalloc(&aux2, nc::seal4_aux_bytes(nkv, hd)));
    nc::Seal4State st2;
    nc::seal4_assign_aux(st2, kp2, vp2, dhkp, dhvp, aux2, nkv, hd, ring_blks);
    nc::seal4_reset(st2, nullptr);
    nc::seal4_append_host(st2, d_k, d_v, N - 40, 0, nkv, hd, nullptr);
    for (int t = N - 40; t < N; ++t) {
        nc::seal4_append_dev(st2, d_k + t * hd, d_v + t * hd, 1, t, nullptr, nkv, hd, nullptr);
    }
    std::vector<float> got_str(nh * hd);
    nc::seal4_attn_256(st2, d_q, d_sel, 1, nh, nkv, topk, scale, N - 1, nullptr, 0, true, 4, d_scr, d_out, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got_str.data(), d_out, got_str.size() * 4, cudaMemcpyDeviceToHost));
    rel_err("streamed_vs_resident", got_str, got_sp, 1e-6f);

    // Test 3: Multi-slot batched append + attention (2 slots: resident + streamed)
    nc::Seal4SlotTab tab{};
    tab.n_slots = 2;
    tab.k_seal[0] = st.k_seal; tab.v_seal[0] = st.v_seal;
    tab.host_k_seal[0] = st.host_k_seal; tab.host_v_seal[0] = st.host_v_seal;
    tab.k_sink[0] = st.k_sink; tab.v_sink[0] = st.v_sink;
    tab.k_ring[0] = st.k_ring; tab.v_ring[0] = st.v_ring;
    tab.sealed_until[0] = st.sealed_until; tab.ring_blocks[0] = st.ring_blocks; tab.pos[0] = N - 1;
    tab.k_seal[1] = st2.k_seal; tab.v_seal[1] = st2.v_seal;
    tab.host_k_seal[1] = st2.host_k_seal; tab.host_v_seal[1] = st2.host_v_seal;
    tab.k_sink[1] = st2.k_sink; tab.v_sink[1] = st2.v_sink;
    tab.k_ring[1] = st2.k_ring; tab.v_ring[1] = st2.v_ring;
    tab.sealed_until[1] = st2.sealed_until; tab.ring_blocks[1] = st2.ring_blocks; tab.pos[1] = N - 1;
    float *d_q2, *d_o2; int32_t *d_s2;
    CK(cudaMalloc(&d_q2, 2 * h_q.size() * 4));
    CK(cudaMalloc(&d_o2, 2 * h_q.size() * 4));
    CK(cudaMalloc(&d_s2, 2 * topk * 4));
    CK(cudaMemcpy(d_q2, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_q2 + nh * hd, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s2, h_sel.data(), topk * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s2 + topk, h_sel.data(), topk * 4, cudaMemcpyHostToDevice));
    nc::seal4_attn_256_slots(tab, d_q2, d_s2, nh, nkv, topk, scale, 4, d_scr, d_o2, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> got_m(2 * nh * hd);
    CK(cudaMemcpy(got_m.data(), d_o2, got_m.size() * 4, cudaMemcpyDeviceToHost));
    rel_err("multislot_slot0_vs_res", std::vector<float>(got_m.begin(), got_m.begin() + nh * hd), got_sp, 1e-6f);
    rel_err("multislot_slot1_vs_res", std::vector<float>(got_m.begin() + nh * hd, got_m.end()), got_sp, 1e-6f);

    printf("ALL NC SEAL4 TESTS PASSED!\n");
    return 0;
}
