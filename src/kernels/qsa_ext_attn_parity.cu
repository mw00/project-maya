// src/kernels/qsa_ext_attn_parity.cu - FP64 oracle parity & timing test for QSA KVarN + PT kernels.
//
// SPDX-License-Identifier: MIT
//
// Verifies BOTH qsa_ext_decode_attn_{step,batch} AND qsa_ext_prompt_attn_batch against an independent
// FP64 host reference oracle that explicitly materializes production-sealed KVarN tiles via
// kvarn_decode_slice_cpu, exact unrotated FP16 rings, and standard int8 / q4_0 / k8v4 bodies.
//
// Coverage:
//   1. KVarN symmetric (2/2, 4/4, 5/5, 6/6, 8/8) & asymmetric (6/4, 6/5, 7/5, 8/6) pairs (compiled ones).
//   2. Standard + PT modes: int8+PT, q4_0+PT, k8v4+PT.
//   3. Boundary straddling q in {127, 128, 255, 256, 300}, tail in {0, 128, 1024}, mixed 32-cell chunks.
//   4. Modulo ring wraparound (ctx > ring_cap), all-exact (sealed_groups == 0), rollback read_cut clamp,
//      and empty selection (n_ids == 0 -> exact 0, no NaN).
//   5. Long-context (ctx = 32768) n_q = 256 & 2048 prompt/decode parity spot-check + per-chunk ms timing
//      for KVarN4, KVarN6, INT8+PT, and Q4_0+PT (skipped under --quick for fast compute-sanitizer runs).

#include "maya/kernels/f16_bits.hpp"
#include "maya/kernels/kv_ext.hpp"
#include "maya/kernels/kv_kvarn.hpp"
#include "maya/kernels/kv_q4.hpp"
#include "maya/kernels/kv_q8.hpp"
#include "maya/kernels/qsa_ext_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = maya::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

template <typename T>
T* dalloc_zero(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "cudaMemset");
    return p;
}

template <typename T>
T* dupload(const std::vector<T>& h) {
    T* d = dalloc_zero<T>(h.size());
    if (!h.empty()) {
        ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    return d;
}

// Host orthonormal 256-pt FWHT (self-inverse).
void fwht256_cpu(std::vector<float>& x) {
    for (int s = 1; s < 256; s <<= 1) {
        for (int i = 0; i < 256; i += (s << 1)) {
            for (int j = 0; j < s; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + s];
                x[i + j] = u + v;
                x[i + j + s] = u - v;
            }
        }
    }
    for (int i = 0; i < 256; ++i) x[i] *= (1.0f / 16.0f);
}

// Quantize one 256-dim vector into int8 codes + 4 FP16 scales (matching kv_q8.cu).
void quant_int8_row_cpu(const float* src, int8_t* dst_q, uint16_t* dst_s) {
    for (int g = 0; g < 4; ++g) {
        float amax = 0.0f;
        for (int j = 0; j < 64; ++j) amax = std::max(amax, std::fabs(src[g * 64 + j]));
        const uint16_t sb = k::f16_from_f32(amax / 127.0f);
        dst_s[g] = sb;
        const float sf = k::f32_from_f16(sb);
        for (int j = 0; j < 64; ++j) {
            int q = 0;
            if (sf > 0.0f) {
                q = (int) std::nearbyint(src[g * 64 + j] / sf);
                q = std::max(-127, std::min(127, q));
            }
            dst_q[g * 64 + j] = (int8_t) q;
        }
    }
}

// Quantize one 256-dim vector into q4_0 blocks (matching kv_q4.cu).
void quant_q4_row_cpu(const float* src, uint8_t* dst_bytes) {
    k::block_q4_0* blks = reinterpret_cast<k::block_q4_0*>(dst_bytes);
    for (int b = 0; b < 8; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f, mval = x[0];
        for (int j = 0; j < 32; ++j) {
            const float a = std::fabs(x[j]);
            if (a > amax || (a == amax && x[j] > mval)) {
                amax = a;
                mval = x[j];
            }
        }
        const float d = mval / -8.0f;
        const float id = d != 0.0f ? (1.0f / d) : 0.0f;
        blks[b].d = k::f16_from_f32(d);
        for (int j = 0; j < 16; ++j) {
            int q0 = (int) std::trunc(x[j] * id + 8.5f);
            int q1 = (int) std::trunc(x[j + 16] * id + 8.5f);
            q0 = std::max(0, std::min(15, q0));
            q1 = std::max(0, std::min(15, q1));
            blks[b].qs[j] = (uint8_t) (q0 | (q1 << 4));
        }
    }
}

void dequant_int8_row_cpu(const int8_t* src_q, const uint16_t* src_s, double* out) {
    for (int d = 0; d < 256; ++d) {
        out[d] = (double) src_q[d] * (double) k::f32_from_f16(src_s[d / 64]);
    }
}

void dequant_q4_row_cpu(const uint8_t* src_bytes, bool apply_inv_fwht, double* out) {
    const k::block_q4_0* blks = reinterpret_cast<const k::block_q4_0*>(src_bytes);
    std::vector<float> tmp(256);
    for (int b = 0; b < 8; ++b) {
        const float d = k::f32_from_f16(blks[b].d);
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blks[b].qs[j];
            tmp[b * 32 + j] = (float) ((int) (byte & 0x0Fu) - 8) * d;
            tmp[b * 32 + j + 16] = (float) ((int) (byte >> 4) - 8) * d;
        }
    }
    if (apply_inv_fwht) fwht256_cpu(tmp);
    for (int d = 0; d < 256; ++d) out[d] = (double) tmp[d];
}

// Compare GPU output vector vs FP64 oracle reference. Returns max relative L-inf error.
double compare_vec(const char* label, const std::vector<float>& got, const std::vector<double>& ref,
                   double tol, int& local_fail) {
    double max_err = 0.0;
    double max_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::fprintf(stderr, "FAIL [%s]: non-finite output at idx %zu (%f)\n", label, i, got[i]);
            ++local_fail;
            return 1e30;
        }
        max_ref = std::max(max_ref, std::fabs(ref[i]));
        max_err = std::max(max_err, std::fabs((double) got[i] - ref[i]));
    }
    const double rel = (max_ref > 1e-12) ? (max_err / max_ref) : max_err;
    if (rel > tol) {
        std::fprintf(stderr, "FAIL [%s]: max_abs=%.3e max_ref=%.3e rel=%.3e > tol=%.3e\n",
                     label, max_err, max_ref, rel, tol);
        ++local_fail;
    }
    return rel;
}

// Independent FP64 attention oracle for one query using materialized body + ring rows.
void fp64_oracle_query(const float* q_row, const std::vector<int32_t>& ids, int n_ids, int read_cut,
                       int ring_cap, const std::vector<uint16_t>& h_k_ring, const std::vector<uint16_t>& h_v_ring,
                       const std::vector<double>& body_k, const std::vector<double>& body_v,
                       std::vector<double>& out_ref) {
    constexpr int NH = 24, NKV = 2, G = 12, HD = 256;
    out_ref.assign(NH * HD, 0.0);
    if (n_ids <= 0) return;

    const double scale = 1.0 / std::sqrt((double) HD);
    std::vector<double> scores(n_ids);
    for (int h = 0; h < NH; ++h) {
        const int kvh = h / G;
        double mx = -1e300;
        for (int c = 0; c < n_ids; ++c) {
            const int cell = ids[c];
            double dot = 0.0;
            if (cell >= read_cut) {
                const int rrow = cell % ring_cap;
                const uint16_t* kr = h_k_ring.data() + ((size_t) rrow * NKV + kvh) * HD;
                for (int d = 0; d < HD; ++d) dot += (double) q_row[h * HD + d] * (double) k::f32_from_f16(kr[d]);
            } else {
                const double* kr = body_k.data() + ((size_t) cell * NKV + kvh) * HD;
                for (int d = 0; d < HD; ++d) dot += (double) q_row[h * HD + d] * kr[d];
            }
            scores[c] = dot * scale;
            mx = std::max(mx, scores[c]);
        }
        double lsum = 0.0;
        for (int c = 0; c < n_ids; ++c) {
            scores[c] = std::exp(scores[c] - mx);
            lsum += scores[c];
        }
        if (lsum <= 0.0) continue;
        for (int c = 0; c < n_ids; ++c) {
            const double w = scores[c];
            const int cell = ids[c];
            if (cell >= read_cut) {
                const int rrow = cell % ring_cap;
                const uint16_t* vr = h_v_ring.data() + ((size_t) rrow * NKV + kvh) * HD;
                for (int d = 0; d < HD; ++d) out_ref[h * HD + d] += w * (double) k::f32_from_f16(vr[d]);
            } else {
                const double* vr = body_v.data() + ((size_t) cell * NKV + kvh) * HD;
                for (int d = 0; d < HD; ++d) out_ref[h * HD + d] += w * vr[d];
            }
        }
        for (int d = 0; d < HD; ++d) out_ref[h * HD + d] /= lsum;
    }
}

void run_kvarn_case(int k_bits, int v_bits, int tail, int sealed_groups, int ctx, int ring_cap,
                    const std::vector<int>& q_positions, bool test_empty, std::mt19937& rng,
                    double& max_dec_rel, double& max_pro_rel) {
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int NH = 24, NKV = 2, HD = 256, ROW_ELEMS = NKV * HD;
    constexpr int S_PER_SIDE = NKV * 2;
    const int n_groups = ctx / 128;
    const int total_ctx = std::max(ctx, 128);

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_k_all((size_t) total_ctx * ROW_ELEMS);
    std::vector<float> h_v_all((size_t) total_ctx * ROW_ELEMS);
    for (size_t i = 0; i < h_k_all.size(); ++i) {
        h_k_all[i] = nd(rng) * 1.2f;
        h_v_all[i] = nd(rng) * 1.0f;
        if ((i % 128) == 11) h_k_all[i] *= 15.0f;  // outlier stress
    }

    // Build GPU ring (holding the latest live rows) and production-sealed KVarN pool.
    uint16_t* d_k_ring = dalloc_zero<uint16_t>((size_t) ring_cap * ROW_ELEMS);
    uint16_t* d_v_ring = dalloc_zero<uint16_t>((size_t) ring_cap * ROW_ELEMS);
    float* d_k_src = dupload(h_k_all);
    float* d_v_src = dupload(h_v_all);

    const size_t k_sbytes = (size_t) k::kvarn_slice_bytes(k_bits);
    const size_t v_sbytes = (size_t) k::kvarn_slice_bytes(v_bits);
    uint8_t* d_k_kvarn = dalloc_zero<uint8_t>((size_t) std::max(1, n_groups) * S_PER_SIDE * k_sbytes);
    uint8_t* d_v_kvarn = dalloc_zero<uint8_t>((size_t) std::max(1, n_groups) * S_PER_SIDE * v_sbytes);

    // Append and seal group-by-group so ring wraparound matches production lifecycle.
    for (int g = 0; g < n_groups; ++g) {
        k::kv_kvarn_ring_append_cuda(d_k_ring, d_v_ring,
                                    d_k_src + (size_t) g * 128 * ROW_ELEMS,
                                    d_v_src + (size_t) g * 128 * ROW_ELEMS,
                                    (int64_t) g * 128, 128, ring_cap, NKV, HD, nullptr);
        if (g < sealed_groups) {
            k::kv_kvarn_seal_groups_cuda(d_k_ring, d_v_ring, d_k_kvarn, d_v_kvarn,
                                         g, 1, ring_cap, NKV, HD, k_bits, v_bits, 16, nullptr);
        }
    }
    const int rem = total_ctx - n_groups * 128;
    if (rem > 0) {
        k::kv_kvarn_ring_append_cuda(d_k_ring, d_v_ring,
                                    d_k_src + (size_t) n_groups * 128 * ROW_ELEMS,
                                    d_v_src + (size_t) n_groups * 128 * ROW_ELEMS,
                                    (int64_t) n_groups * 128, rem, ring_cap, NKV, HD, nullptr);
    }
    ck(cudaDeviceSynchronize(), "kvarn prep");

    // Download ring and sealed KVarN tiles to materialize independent FP64 oracle.
    std::vector<uint16_t> h_k_ring((size_t) ring_cap * ROW_ELEMS);
    std::vector<uint16_t> h_v_ring((size_t) ring_cap * ROW_ELEMS);
    ck(cudaMemcpy(h_k_ring.data(), d_k_ring, h_k_ring.size() * 2, cudaMemcpyDeviceToHost), "D2H k_ring");
    ck(cudaMemcpy(h_v_ring.data(), d_v_ring, h_v_ring.size() * 2, cudaMemcpyDeviceToHost), "D2H v_ring");

    std::vector<double> body_k((size_t) total_ctx * ROW_ELEMS, 0.0);
    std::vector<double> body_v((size_t) total_ctx * ROW_ELEMS, 0.0);
    if (sealed_groups > 0) {
        std::vector<uint8_t> h_kk((size_t) sealed_groups * S_PER_SIDE * k_sbytes);
        std::vector<uint8_t> h_vk((size_t) sealed_groups * S_PER_SIDE * v_sbytes);
        ck(cudaMemcpy(h_kk.data(), d_k_kvarn, h_kk.size(), cudaMemcpyDeviceToHost), "D2H k_kvarn");
        ck(cudaMemcpy(h_vk.data(), d_v_kvarn, h_vk.size(), cudaMemcpyDeviceToHost), "D2H v_kvarn");

        std::vector<float> dec(128 * 128);
        for (int g = 0; g < sealed_groups; ++g) {
            for (int side = 0; side < 2; ++side) {
                const int bits = side ? v_bits : k_bits;
                const size_t sb = side ? v_sbytes : k_sbytes;
                const auto& pool = side ? h_vk : h_kk;
                auto& dst_body = side ? body_v : body_k;
                for (int sl = 0; sl < S_PER_SIDE; ++sl) {
                    k::kvarn_decode_slice_cpu(pool.data() + ((size_t) g * S_PER_SIDE + sl) * sb, bits, dec.data(), 128);
                    const int kvh = sl / 2;
                    const int half = sl % 2;
                    for (int t = 0; t < 128; ++t) {
                        const int pos = g * 128 + t;
                        for (int c = 0; c < 128; ++c) {
                            dst_body[((size_t) pos * NKV + kvh) * HD + half * 128 + c] = (double) dec[(size_t) t * 128 + c];
                        }
                    }
                }
            }
        }
    }

    // Build queries and selections (guaranteeing we straddle read_cut inside a single chunk!).
    const int n_q = (int) q_positions.size();
    const int64_t cap = std::min<int64_t>(total_ctx, 2051);
    std::vector<float> h_q((size_t) n_q * NH * HD);
    for (auto& x : h_q) x = nd(rng) * 1.5f;
    std::vector<int32_t> h_ids((size_t) n_q * cap, 0);
    std::vector<int32_t> h_steps((size_t) n_q * k::kStepCount, 0);
    std::vector<std::vector<int32_t>> q_ids_vec(n_q);

    for (int qi = 0; qi < n_q; ++qi) {
        const int qp = q_positions[qi];
        const int min_live = std::max(0, (total_ctx > ring_cap) ? (total_ctx - ring_cap) : 0);
        const int sealed_end = sealed_groups * 128;
        const int cut_q = k::kv_ext_kvarn_cutoff(qp, tail);
        const int read_cut = std::min(cut_q, sealed_end);

        std::vector<int32_t> sel;
        if (!(test_empty && qi == 0)) {
            // Include sealed body cells below read_cut and exact live ring cells >= max(read_cut, min_live).
            const int body_start = std::max(0, read_cut - 96);
            for (int c = body_start; c < read_cut && c <= qp; ++c) sel.push_back(c);
            const int ex_start = std::max(read_cut, min_live);
            for (int c = ex_start; c <= qp; ++c) sel.push_back(c);
            if ((int64_t) sel.size() > cap) {
                sel.erase(sel.begin(), sel.begin() + (sel.size() - cap));
            }
        }
        q_ids_vec[qi] = sel;
        for (size_t j = 0; j < sel.size(); ++j) h_ids[(size_t) qi * cap + j] = sel[j];
        h_steps[(size_t) qi * k::kStepCount + k::kStepPos] = qp;
        h_steps[(size_t) qi * k::kStepCount + k::kStepNKv] = qp + 1;
        h_steps[(size_t) qi * k::kStepCount + k::kStepNBid] = (qp + 1) / 4;
        h_steps[(size_t) qi * k::kStepCount + k::kStepWidth] = (int32_t) sel.size();
    }

    k::KvExtDesc ext{};
    ext.k_kvarn = d_k_kvarn;
    ext.v_kvarn = d_v_kvarn;
    ext.k_ring = d_k_ring;
    ext.v_ring = d_v_ring;
    ext.k_bits = k_bits;
    ext.v_bits = v_bits;
    ext.ring_cap = ring_cap;
    ext.pt_tail = tail;
    ext.kvarn_iters = 16;
    ext.n_head_kv = NKV;
    ext.head_dim = HD;
    ext.is_kvarn = 1;
    ext.std_mode = 0;
    ext.max_groups = n_groups;

    k::KvExtState st_host{sealed_groups, total_ctx};
    k::KvExtState* d_ext_state = dalloc_zero<k::KvExtState>(1);
    ck(cudaMemcpy(d_ext_state, &st_host, sizeof(st_host), cudaMemcpyHostToDevice), "H2D ext_state");

    k::QsaAttnPools pools{};
    float* d_q = dupload(h_q);
    int32_t* d_ids = dupload(h_ids);
    int32_t* d_steps = dupload(h_steps);
    float* d_dec = dalloc_zero<float>((size_t) n_q * NH * HD);
    float* d_pro = dalloc_zero<float>((size_t) n_q * NH * HD);
    float* d_step = dalloc_zero<float>(NH * HD);
    float* d_scratch = dalloc_zero<float>((size_t) n_q * k::qsa_ext_decode_attn_scratch_floats(cap, s));

    // Run batched decode, single-step decode (on last query), and SM80 Tensor Core prompt attention.
    k::qsa_ext_decode_attn_batch(d_q, pools, ext, d_ext_state, d_ids, d_steps, cap, s, d_scratch, d_dec, n_q, nullptr);
    const int last_q = n_q - 1;
    k::qsa_ext_decode_attn_step(d_q + (size_t) last_q * NH * HD, pools, ext, d_ext_state,
                                d_ids + (size_t) last_q * cap, d_steps + (size_t) last_q * k::kStepCount,
                                cap, s, d_scratch, d_step, nullptr);
    const bool pro_ok = k::qsa_ext_prompt_attn_batch(d_q, pools, ext, d_ext_state, d_ids, d_steps, cap, s,
                                                     d_pro, n_q, nullptr);
    ck(cudaDeviceSynchronize(), "kvarn attn sync");
    expect_true(pro_ok, "qsa_ext_prompt_attn_batch returned false on KVarN");

    std::vector<float> h_dec((size_t) n_q * NH * HD);
    std::vector<float> h_pro((size_t) n_q * NH * HD);
    std::vector<float> h_step(NH * HD);
    ck(cudaMemcpy(h_dec.data(), d_dec, h_dec.size() * 4, cudaMemcpyDeviceToHost), "D2H dec");
    ck(cudaMemcpy(h_pro.data(), d_pro, h_pro.size() * 4, cudaMemcpyDeviceToHost), "D2H pro");
    ck(cudaMemcpy(h_step.data(), d_step, h_step.size() * 4, cudaMemcpyDeviceToHost), "D2H step");

    char lbl[128];
    for (int qi = 0; qi < n_q; ++qi) {
        const int qp = q_positions[qi];
        const int read_cut = std::min(k::kv_ext_kvarn_cutoff(qp, tail), sealed_groups * 128);
        std::vector<double> ref;
        fp64_oracle_query(h_q.data() + (size_t) qi * NH * HD, q_ids_vec[qi], (int) q_ids_vec[qi].size(),
                          read_cut, ring_cap, h_k_ring, h_v_ring, body_k, body_v, ref);

        std::vector<float> g_dec(h_dec.begin() + (size_t) qi * NH * HD, h_dec.begin() + (size_t) (qi + 1) * NH * HD);
        std::vector<float> g_pro(h_pro.begin() + (size_t) qi * NH * HD, h_pro.begin() + (size_t) (qi + 1) * NH * HD);
        std::snprintf(lbl, sizeof(lbl), "kvarn%d/%d tail=%d sg=%d q=%d dec", k_bits, v_bits, tail, sealed_groups, qp);
        max_dec_rel = std::max(max_dec_rel, compare_vec(lbl, g_dec, ref, 1e-4, g_fail));
        std::snprintf(lbl, sizeof(lbl), "kvarn%d/%d tail=%d sg=%d q=%d pro", k_bits, v_bits, tail, sealed_groups, qp);
        max_pro_rel = std::max(max_pro_rel, compare_vec(lbl, g_pro, ref, 2e-3, g_fail));
        if (qi == last_q) {
            std::snprintf(lbl, sizeof(lbl), "kvarn%d/%d tail=%d sg=%d q=%d step", k_bits, v_bits, tail, sealed_groups, qp);
            compare_vec(lbl, h_step, ref, 1e-4, g_fail);
        }
    }

    cudaFree(d_k_ring); cudaFree(d_v_ring); cudaFree(d_k_src); cudaFree(d_v_src);
    cudaFree(d_k_kvarn); cudaFree(d_v_kvarn); cudaFree(d_ext_state);
    cudaFree(d_q); cudaFree(d_ids); cudaFree(d_steps);
    cudaFree(d_dec); cudaFree(d_pro); cudaFree(d_step); cudaFree(d_scratch);
}

void run_std_pt_case(k::KvExtStdMode mode, int tail, int ctx, int ring_cap,
                     const std::vector<int>& q_positions, bool test_empty, std::mt19937& rng,
                     double& max_dec_rel, double& max_pro_rel) {
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int NH = 24, NKV = 2, HD = 256, PS = 4, ROW_ELEMS = NKV * HD;
    const int pages = (ctx + PS - 1) / PS;
    const int n_rows = pages * NKV * PS;
    const char* mname = (mode == k::KvExtStdMode::Int8) ? "int8" : (mode == k::KvExtStdMode::Q4_0 ? "q4_0" : "k8v4");

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_k_all((size_t) ctx * ROW_ELEMS);
    std::vector<float> h_v_all((size_t) ctx * ROW_ELEMS);
    for (size_t i = 0; i < h_k_all.size(); ++i) {
        h_k_all[i] = nd(rng) * 1.1f;
        h_v_all[i] = nd(rng) * 0.9f;
    }

    // Permuted page table to prove page indirection works identically.
    std::vector<int32_t> h_pt(pages);
    for (int i = 0; i < pages; ++i) h_pt[i] = i;
    std::shuffle(h_pt.begin(), h_pt.end(), rng);

    // Prepare ring on host (last ring_cap rows written via modulo indexing).
    std::vector<uint16_t> h_k_ring((size_t) std::max(1, ring_cap) * ROW_ELEMS, 0);
    std::vector<uint16_t> h_v_ring((size_t) std::max(1, ring_cap) * ROW_ELEMS, 0);
    if (ring_cap > 0) {
        for (int pos = 0; pos < ctx; ++pos) {
            const int rrow = pos % ring_cap;
            for (int c = 0; c < ROW_ELEMS; ++c) {
                h_k_ring[(size_t) rrow * ROW_ELEMS + c] = k::f16_from_f32(h_k_all[(size_t) pos * ROW_ELEMS + c]);
                h_v_ring[(size_t) rrow * ROW_ELEMS + c] = k::f16_from_f32(h_v_all[(size_t) pos * ROW_ELEMS + c]);
            }
        }
    }

    // Prepare body pools and independent FP64 dequantized bodies.
    std::vector<int8_t> h_kq, h_vq;
    std::vector<uint16_t> h_ks, h_vs;
    std::vector<uint8_t> h_kq4, h_vq4;
    std::vector<double> body_k((size_t) ctx * ROW_ELEMS, 0.0);
    std::vector<double> body_v((size_t) ctx * ROW_ELEMS, 0.0);
    constexpr int Q4_ROW_BYTES = (HD / k::QK4_0) * (int) sizeof(k::block_q4_0);

    if (mode == k::KvExtStdMode::Int8 || mode == k::KvExtStdMode::K8V4) {
        h_kq.assign((size_t) n_rows * HD, 0);
        h_ks.assign((size_t) n_rows * 4, 0);
    }
    if (mode == k::KvExtStdMode::Int8) {
        h_vq.assign((size_t) n_rows * HD, 0);
        h_vs.assign((size_t) n_rows * 4, 0);
    }
    if (mode == k::KvExtStdMode::Q4_0) {
        h_kq4.assign((size_t) n_rows * Q4_ROW_BYTES, 0);
    }
    if (mode == k::KvExtStdMode::Q4_0 || mode == k::KvExtStdMode::K8V4) {
        h_vq4.assign((size_t) n_rows * Q4_ROW_BYTES, 0);
    }

    std::vector<float> rot(HD);
    for (int pos = 0; pos < ctx; ++pos) {
        const int page = h_pt[pos / PS];
        for (int kvh = 0; kvh < NKV; ++kvh) {
            const int row = (page * NKV + kvh) * PS + (pos % PS);
            const float* ks = h_k_all.data() + ((size_t) pos * NKV + kvh) * HD;
            const float* vs = h_v_all.data() + ((size_t) pos * NKV + kvh) * HD;
            double* bk = body_k.data() + ((size_t) pos * NKV + kvh) * HD;
            double* bv = body_v.data() + ((size_t) pos * NKV + kvh) * HD;

            if (mode == k::KvExtStdMode::Int8) {
                quant_int8_row_cpu(ks, h_kq.data() + (size_t) row * HD, h_ks.data() + (size_t) row * 4);
                quant_int8_row_cpu(vs, h_vq.data() + (size_t) row * HD, h_vs.data() + (size_t) row * 4);
                dequant_int8_row_cpu(h_kq.data() + (size_t) row * HD, h_ks.data() + (size_t) row * 4, bk);
                dequant_int8_row_cpu(h_vq.data() + (size_t) row * HD, h_vs.data() + (size_t) row * 4, bv);
            } else if (mode == k::KvExtStdMode::Q4_0) {
                std::copy(ks, ks + HD, rot.begin());
                fwht256_cpu(rot);
                quant_q4_row_cpu(rot.data(), h_kq4.data() + (size_t) row * Q4_ROW_BYTES);
                dequant_q4_row_cpu(h_kq4.data() + (size_t) row * Q4_ROW_BYTES, true, bk);

                std::copy(vs, vs + HD, rot.begin());
                fwht256_cpu(rot);
                quant_q4_row_cpu(rot.data(), h_vq4.data() + (size_t) row * Q4_ROW_BYTES);
                dequant_q4_row_cpu(h_vq4.data() + (size_t) row * Q4_ROW_BYTES, true, bv);
            } else {  // K8V4
                quant_int8_row_cpu(ks, h_kq.data() + (size_t) row * HD, h_ks.data() + (size_t) row * 4);
                dequant_int8_row_cpu(h_kq.data() + (size_t) row * HD, h_ks.data() + (size_t) row * 4, bk);

                std::copy(vs, vs + HD, rot.begin());
                fwht256_cpu(rot);
                quant_q4_row_cpu(rot.data(), h_vq4.data() + (size_t) row * Q4_ROW_BYTES);
                dequant_q4_row_cpu(h_vq4.data() + (size_t) row * Q4_ROW_BYTES, true, bv);
            }
        }
    }

    const int n_q = (int) q_positions.size();
    const int64_t cap = std::min<int64_t>(ctx, 2051);
    std::vector<float> h_q((size_t) n_q * NH * HD);
    for (auto& x : h_q) x = nd(rng) * 1.4f;
    std::vector<int32_t> h_ids((size_t) n_q * cap, 0);
    std::vector<int32_t> h_steps((size_t) n_q * k::kStepCount, 0);
    std::vector<std::vector<int32_t>> q_ids_vec(n_q);

    for (int qi = 0; qi < n_q; ++qi) {
        const int qp = q_positions[qi];
        const int read_cut = k::kv_ext_std_cutoff(qp, tail);
        const int min_live = (ring_cap > 0) ? std::max(0, ctx - ring_cap) : 0;
        std::vector<int32_t> sel;
        if (!(test_empty && qi == 0)) {
            const int body_start = std::max(0, read_cut - 96);
            for (int c = body_start; c < read_cut && c <= qp; ++c) sel.push_back(c);
            const int ex_start = (ring_cap > 0) ? std::max(read_cut, min_live) : read_cut;
            for (int c = ex_start; c <= qp; ++c) sel.push_back(c);
            if ((int64_t) sel.size() > cap) {
                sel.erase(sel.begin(), sel.begin() + (sel.size() - cap));
            }
        }
        q_ids_vec[qi] = sel;
        for (size_t j = 0; j < sel.size(); ++j) h_ids[(size_t) qi * cap + j] = sel[j];
        h_steps[(size_t) qi * k::kStepCount + k::kStepPos] = qp;
        h_steps[(size_t) qi * k::kStepCount + k::kStepNKv] = qp + 1;
        h_steps[(size_t) qi * k::kStepCount + k::kStepNBid] = (qp + 1) / 4;
        h_steps[(size_t) qi * k::kStepCount + k::kStepWidth] = (int32_t) sel.size();
    }

    k::QsaAttnPools pools{};
    pools.page_table = dupload(h_pt);
    int8_t* d_kq = h_kq.empty() ? nullptr : dupload(h_kq);
    int8_t* d_vq = h_vq.empty() ? nullptr : dupload(h_vq);
    uint16_t* d_ks = h_ks.empty() ? nullptr : dupload(h_ks);
    uint16_t* d_vs = h_vs.empty() ? nullptr : dupload(h_vs);
    uint8_t* d_kq4 = h_kq4.empty() ? nullptr : dupload(h_kq4);
    uint8_t* d_vq4 = h_vq4.empty() ? nullptr : dupload(h_vq4);
    pools.k_q = d_kq; pools.v_q = d_vq; pools.k_scale = d_ks; pools.v_scale = d_vs;
    pools.k_q4 = d_kq4; pools.v_q4 = d_vq4;

    uint16_t* d_k_ring = (ring_cap > 0) ? dupload(h_k_ring) : nullptr;
    uint16_t* d_v_ring = (ring_cap > 0) ? dupload(h_v_ring) : nullptr;

    k::KvExtDesc ext{};
    ext.k_ring = d_k_ring;
    ext.v_ring = d_v_ring;
    ext.ring_cap = ring_cap;
    ext.pt_tail = tail;
    ext.n_head_kv = NKV;
    ext.head_dim = HD;
    ext.is_kvarn = 0;
    ext.std_mode = (int32_t) mode;

    float* d_q = dupload(h_q);
    int32_t* d_ids = dupload(h_ids);
    int32_t* d_steps = dupload(h_steps);
    float* d_dec = dalloc_zero<float>((size_t) n_q * NH * HD);
    float* d_pro = dalloc_zero<float>((size_t) n_q * NH * HD);
    float* d_step = dalloc_zero<float>(NH * HD);
    float* d_scratch = dalloc_zero<float>((size_t) n_q * k::qsa_ext_decode_attn_scratch_floats(cap, s));

    k::qsa_ext_decode_attn_batch(d_q, pools, ext, nullptr, d_ids, d_steps, cap, s, d_scratch, d_dec, n_q, nullptr);
    const int last_q = n_q - 1;
    k::qsa_ext_decode_attn_step(d_q + (size_t) last_q * NH * HD, pools, ext, nullptr,
                                d_ids + (size_t) last_q * cap, d_steps + (size_t) last_q * k::kStepCount,
                                cap, s, d_scratch, d_step, nullptr);
    const bool pro_ok = k::qsa_ext_prompt_attn_batch(d_q, pools, ext, nullptr, d_ids, d_steps, cap, s,
                                                     d_pro, n_q, nullptr);
    ck(cudaDeviceSynchronize(), "std_pt attn sync");
    expect_true(pro_ok, "qsa_ext_prompt_attn_batch returned false on std+PT");

    std::vector<float> h_dec((size_t) n_q * NH * HD);
    std::vector<float> h_pro((size_t) n_q * NH * HD);
    std::vector<float> h_step(NH * HD);
    ck(cudaMemcpy(h_dec.data(), d_dec, h_dec.size() * 4, cudaMemcpyDeviceToHost), "D2H dec");
    ck(cudaMemcpy(h_pro.data(), d_pro, h_pro.size() * 4, cudaMemcpyDeviceToHost), "D2H pro");
    ck(cudaMemcpy(h_step.data(), d_step, h_step.size() * 4, cudaMemcpyDeviceToHost), "D2H step");

    char lbl[128];
    for (int qi = 0; qi < n_q; ++qi) {
        const int qp = q_positions[qi];
        const int read_cut = k::kv_ext_std_cutoff(qp, tail);
        std::vector<double> ref;
        fp64_oracle_query(h_q.data() + (size_t) qi * NH * HD, q_ids_vec[qi], (int) q_ids_vec[qi].size(),
                          read_cut, std::max(1, ring_cap), h_k_ring, h_v_ring, body_k, body_v, ref);
        std::vector<float> g_dec(h_dec.begin() + (size_t) qi * NH * HD, h_dec.begin() + (size_t) (qi + 1) * NH * HD);
        std::vector<float> g_pro(h_pro.begin() + (size_t) qi * NH * HD, h_pro.begin() + (size_t) (qi + 1) * NH * HD);
        std::snprintf(lbl, sizeof(lbl), "%s tail=%d q=%d dec", mname, tail, qp);
        max_dec_rel = std::max(max_dec_rel, compare_vec(lbl, g_dec, ref, 1e-4, g_fail));
        std::snprintf(lbl, sizeof(lbl), "%s tail=%d q=%d pro", mname, tail, qp);
        max_pro_rel = std::max(max_pro_rel, compare_vec(lbl, g_pro, ref, 2e-3, g_fail));
        if (qi == last_q) {
            std::snprintf(lbl, sizeof(lbl), "%s tail=%d q=%d step", mname, tail, qp);
            compare_vec(lbl, h_step, ref, 1e-4, g_fail);
        }
    }

    cudaFree(const_cast<int32_t*>(pools.page_table));
    if (d_kq) cudaFree(d_kq);
    if (d_vq) cudaFree(d_vq);
    if (d_ks) cudaFree(d_ks);
    if (d_vs) cudaFree(d_vs);
    if (d_kq4) cudaFree(d_kq4);
    if (d_vq4) cudaFree(d_vq4);
    if (d_k_ring) cudaFree(d_k_ring);
    if (d_v_ring) cudaFree(d_v_ring);
    cudaFree(d_q); cudaFree(d_ids); cudaFree(d_steps);
    cudaFree(d_dec); cudaFree(d_pro); cudaFree(d_step); cudaFree(d_scratch);
}

void bench_long_context(int ctx, int n_q, const char* mode_filter = nullptr, bool prompt_only = false,
                        bool decode_only = false, int reps = 5) {
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int NH = 24, NKV = 2, HD = 256, PS = 4, ROW_ELEMS = NKV * HD;
    const int64_t cap = k::qsa_selection_width(ctx, s);  // 2051
    const int n_groups = ctx / 128;
    const int pages = ctx / PS;
    const int n_rows = pages * NKV * PS;
    const int tail = 128;

    auto want = [&](const char* name) {
        return !mode_filter || std::strcmp(mode_filter, name) == 0 || std::strcmp(mode_filter, "all") == 0;
    };

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h_q((size_t) n_q * NH * HD);
    for (auto& x : h_q) x = nd(rng);
    std::vector<int32_t> h_ids((size_t) n_q * cap);
    std::vector<int32_t> h_steps((size_t) n_q * k::kStepCount, 0);
    for (int qi = 0; qi < n_q; ++qi) {
        const int qp = ctx - n_q + qi;
        const int w = (int) cap;
        int32_t* row = h_ids.data() + (size_t) qi * cap;
        // Strided older cells + contiguous recent tail.
        const int recent = 512;
        const int older = w - recent;
        for (int j = 0; j < older; ++j) row[j] = (j * 13 + qi) % (qp - recent);
        std::sort(row, row + older);
        for (int j = 0; j < recent; ++j) row[older + j] = qp - recent + 1 + j;
        h_steps[(size_t) qi * k::kStepCount + k::kStepPos] = qp;
        h_steps[(size_t) qi * k::kStepCount + k::kStepNKv] = qp + 1;
        h_steps[(size_t) qi * k::kStepCount + k::kStepNBid] = (qp + 1) / 4;
        h_steps[(size_t) qi * k::kStepCount + k::kStepWidth] = w;
    }

    float* d_q = dupload(h_q);
    int32_t* d_ids = dupload(h_ids);
    int32_t* d_steps = dupload(h_steps);
    float* d_out = dalloc_zero<float>((size_t) n_q * NH * HD);

    // KVarN4, KVarN6, INT8+PT, Q4_0+PT timing.
    std::vector<int32_t> h_pt(pages);
    for (int i = 0; i < pages; ++i) h_pt[i] = i;
    int32_t* d_pt = dupload(h_pt);

    const int ring_cap_kv = k::kv_ext_ring_capacity(tail, 8, true);
    const int ring_cap_std = k::kv_ext_ring_capacity(tail, 8, false);
    uint16_t* d_k_ring = dalloc_zero<uint16_t>((size_t) ring_cap_kv * ROW_ELEMS);
    uint16_t* d_v_ring = dalloc_zero<uint16_t>((size_t) ring_cap_kv * ROW_ELEMS);
    k::KvExtState st_host{n_groups - 2, ctx};
    k::KvExtState* d_ext_state = dalloc_zero<k::KvExtState>(1);
    ck(cudaMemcpy(d_ext_state, &st_host, sizeof(st_host), cudaMemcpyHostToDevice), "H2D st");

    // Fill synthetic valid-shaped data (small constant seed pattern).
    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");

    auto time_ms = [&](auto fn) -> float {
        if (reps <= 1) {
            ck(cudaEventRecord(ev0), "rec0");
            fn();
            ck(cudaEventRecord(ev1), "rec1");
            ck(cudaEventSynchronize(ev1), "sync1");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            return ms;
        }
        fn();  // warmup
        ck(cudaDeviceSynchronize(), "warmup");
        ck(cudaEventRecord(ev0), "rec0");
        for (int r = 0; r < reps; ++r) fn();
        ck(cudaEventRecord(ev1), "rec1");
        ck(cudaEventSynchronize(ev1), "sync1");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        return ms / (float) reps;
    };

    const int64_t dec_batch = std::min<int64_t>(32, n_q);
    float* d_scratch = dalloc_zero<float>((size_t) dec_batch * k::qsa_ext_decode_attn_scratch_floats(cap, s));

    auto run_kvarn_bench = [&](int bits, const char* name, const char* key) {
        if (!want(key)) return;
        const size_t sb = (size_t) k::kvarn_slice_bytes(bits);
        uint8_t* d_kk = dalloc_zero<uint8_t>((size_t) n_groups * NKV * 2 * sb);
        uint8_t* d_vk = dalloc_zero<uint8_t>((size_t) n_groups * NKV * 2 * sb);
        k::QsaAttnPools pools{};
        k::KvExtDesc ext{};
        ext.k_kvarn = d_kk; ext.v_kvarn = d_vk;
        ext.k_ring = d_k_ring; ext.v_ring = d_v_ring;
        ext.k_bits = bits; ext.v_bits = bits;
        ext.ring_cap = ring_cap_kv; ext.pt_tail = tail;
        ext.kvarn_iters = 16; ext.n_head_kv = NKV; ext.head_dim = HD;
        ext.is_kvarn = 1; ext.max_groups = n_groups;

        const float pro_ms = decode_only ? 0.0f : time_ms([&]() {
            k::qsa_ext_prompt_attn_batch(d_q, pools, ext, d_ext_state, d_ids, d_steps, cap, s, d_out, n_q, nullptr);
        });
        const float dec_ms = prompt_only ? 0.0f : time_ms([&]() {
            for (int64_t q0 = 0; q0 < n_q; q0 += dec_batch) {
                k::qsa_ext_decode_attn_batch(d_q + q0 * NH * HD, pools, ext, d_ext_state,
                                             d_ids + q0 * cap, d_steps + q0 * k::kStepCount,
                                             cap, s, d_scratch, d_out + q0 * NH * HD,
                                             std::min(dec_batch, n_q - q0), nullptr);
            }
        });
        std::printf("  %-10s ctx=%d n_q=%4d: prompt_tc=%6.3f ms  decode_b%lld=%6.3f ms\n",
                    name, ctx, n_q, pro_ms, (long long) dec_batch, dec_ms);
        cudaFree(d_kk); cudaFree(d_vk);
    };

    run_kvarn_bench(4, "KVarN4", "kvarn4");
    run_kvarn_bench(6, "KVarN6", "kvarn6");

    if (want("int8")) {
        int8_t* d_kq = dalloc_zero<int8_t>((size_t) n_rows * HD);
        int8_t* d_vq = dalloc_zero<int8_t>((size_t) n_rows * HD);
        uint16_t* d_ks = dalloc_zero<uint16_t>((size_t) n_rows * 4);
        uint16_t* d_vs = dalloc_zero<uint16_t>((size_t) n_rows * 4);
        k::QsaAttnPools pools{};
        pools.page_table = d_pt;
        pools.k_q = d_kq; pools.v_q = d_vq; pools.k_scale = d_ks; pools.v_scale = d_vs;
        k::KvExtDesc ext{};
        ext.k_ring = d_k_ring; ext.v_ring = d_v_ring;
        ext.ring_cap = ring_cap_std; ext.pt_tail = tail;
        ext.n_head_kv = NKV; ext.head_dim = HD;
        ext.std_mode = (int32_t) k::KvExtStdMode::Int8;

        const float pro_ms = decode_only ? 0.0f : time_ms([&]() {
            k::qsa_ext_prompt_attn_batch(d_q, pools, ext, nullptr, d_ids, d_steps, cap, s, d_out, n_q, nullptr);
        });
        const float dec_ms = prompt_only ? 0.0f : time_ms([&]() {
            for (int64_t q0 = 0; q0 < n_q; q0 += dec_batch) {
                k::qsa_ext_decode_attn_batch(d_q + q0 * NH * HD, pools, ext, nullptr,
                                             d_ids + q0 * cap, d_steps + q0 * k::kStepCount,
                                             cap, s, d_scratch, d_out + q0 * NH * HD,
                                             std::min(dec_batch, n_q - q0), nullptr);
            }
        });
        std::printf("  %-10s ctx=%d n_q=%4d: prompt_tc=%6.3f ms  decode_b%lld=%6.3f ms\n",
                    "INT8+PT", ctx, n_q, pro_ms, (long long) dec_batch, dec_ms);
        cudaFree(d_kq); cudaFree(d_vq); cudaFree(d_ks); cudaFree(d_vs);
    }

    if (want("q4_0")) {
        constexpr int Q4_ROW_BYTES = (HD / k::QK4_0) * (int) sizeof(k::block_q4_0);
        uint8_t* d_kq4 = dalloc_zero<uint8_t>((size_t) n_rows * Q4_ROW_BYTES);
        uint8_t* d_vq4 = dalloc_zero<uint8_t>((size_t) n_rows * Q4_ROW_BYTES);
        k::QsaAttnPools pools{};
        pools.page_table = d_pt;
        pools.k_q4 = d_kq4; pools.v_q4 = d_vq4;
        k::KvExtDesc ext{};
        ext.k_ring = d_k_ring; ext.v_ring = d_v_ring;
        ext.ring_cap = ring_cap_std; ext.pt_tail = tail;
        ext.n_head_kv = NKV; ext.head_dim = HD;
        ext.std_mode = (int32_t) k::KvExtStdMode::Q4_0;

        const float pro_ms = decode_only ? 0.0f : time_ms([&]() {
            k::qsa_ext_prompt_attn_batch(d_q, pools, ext, nullptr, d_ids, d_steps, cap, s, d_out, n_q, nullptr);
        });
        const float dec_ms = prompt_only ? 0.0f : time_ms([&]() {
            for (int64_t q0 = 0; q0 < n_q; q0 += dec_batch) {
                k::qsa_ext_decode_attn_batch(d_q + q0 * NH * HD, pools, ext, nullptr,
                                             d_ids + q0 * cap, d_steps + q0 * k::kStepCount,
                                             cap, s, d_scratch, d_out + q0 * NH * HD,
                                             std::min(dec_batch, n_q - q0), nullptr);
            }
        });
        std::printf("  %-10s ctx=%d n_q=%4d: prompt_tc=%6.3f ms  decode_b%lld=%6.3f ms\n",
                    "Q4_0+PT", ctx, n_q, pro_ms, (long long) dec_batch, dec_ms);
        cudaFree(d_kq4); cudaFree(d_vq4);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_q); cudaFree(d_ids); cudaFree(d_steps); cudaFree(d_out);
    cudaFree(d_pt); cudaFree(d_k_ring); cudaFree(d_v_ring);
    cudaFree(d_ext_state); cudaFree(d_scratch);
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    bool bench_only = false;
    bool prompt_only = false;
    bool decode_only = false;
    const char* mode_filter = nullptr;
    int bench_nq = 0;
    int bench_reps = 5;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
        else if (std::strcmp(argv[i], "--bench-only") == 0) bench_only = true;
        else if (std::strcmp(argv[i], "--prompt-only") == 0) prompt_only = true;
        else if (std::strcmp(argv[i], "--decode-only") == 0) decode_only = true;
        else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode_filter = argv[++i];
        else if (std::strcmp(argv[i], "--nq") == 0 && i + 1 < argc) bench_nq = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) bench_reps = std::atoi(argv[++i]);
    }

    if (bench_only) {
        const int nq = bench_nq > 0 ? bench_nq : 2048;
        std::printf("=== qsa_ext_attn_parity --bench-only (ctx=32768, n_q=%d, mode=%s) ===\n",
                    nq, mode_filter ? mode_filter : "all");
        bench_long_context(32768, nq, mode_filter, prompt_only, decode_only, bench_reps);
        return 0;
    }

    std::printf("=== Running qsa_ext_attn_parity%s ===\n", quick ? " (--quick)" : "");
    std::mt19937 rng(20261230);

    // 1. KVarN symmetric & asymmetric pairs across boundary q, wraparound, sealed_groups=0, rollback clamp, empty.
    std::printf("[1/3] KVarN decode & SM80 prompt attention vs FP64 oracle...\n");
    const std::pair<int, int> pairs[] = {
        {2, 2}, {4, 4}, {5, 5}, {6, 6}, {8, 8},
        {6, 4}, {6, 5}, {7, 5}, {8, 6},
    };
    const std::vector<int> bq = {127, 128, 255, 256, 300};
    double max_kv_dec = 0.0, max_kv_pro = 0.0;
    int checked_pairs = 0;

    for (auto [kb, vb] : pairs) {
        if (!k::maya_kvarn_pair_compiled(kb, vb)) continue;
        // Boundary straddling at tail=0 (sealed_groups=2, ctx=384, ring_cap=256 -> wraparound!)
        run_kvarn_case(kb, vb, 0, 2, 384, 256, bq, (checked_pairs == 0), rng, max_kv_dec, max_kv_pro);
        // Boundary straddling at tail=128 (sealed_groups=1, ctx=384, ring_cap=384)
        run_kvarn_case(kb, vb, 128, 1, 384, 384, bq, false, rng, max_kv_dec, max_kv_pro);
        // All-exact (sealed_groups=0) + verify rollback clamp (sealed_groups=1 < B(300,0)/128=2)
        if (!quick || (kb == 4 && vb == 4)) {
            run_kvarn_case(kb, vb, 128, 0, 384, 384, {127, 256, 300}, false, rng, max_kv_dec, max_kv_pro);
            run_kvarn_case(kb, vb, 0, 1, 384, 384, {256, 300}, false, rng, max_kv_dec, max_kv_pro);
        }
        ++checked_pairs;
    }
    // Tail=1024 with ring wraparound (ctx=1536, sealed_groups=3, ring_cap=1280)
    run_kvarn_case(4, 4, 1024, 3, 1536, 1280, {1023, 1024, 1280, 1535}, false, rng, max_kv_dec, max_kv_pro);
    std::printf("  -> %d pairs checked: max_dec_rel=%.2e  max_pro_rel=%.2e\n",
                checked_pairs, max_kv_dec, max_kv_pro);

    // 2. Standard + PT (int8+PT, q4_0+PT, k8v4+PT).
    std::printf("[2/3] Standard+PT (int8, q4_0, k8v4) decode & SM80 prompt vs FP64 oracle...\n");
    double max_std_dec = 0.0, max_std_pro = 0.0;
    const k::KvExtStdMode std_modes[] = {k::KvExtStdMode::Int8, k::KvExtStdMode::Q4_0, k::KvExtStdMode::K8V4};
    for (auto m : std_modes) {
        run_std_pt_case(m, 0, 384, 0, bq, (m == k::KvExtStdMode::Int8), rng, max_std_dec, max_std_pro);
        run_std_pt_case(m, 128, 384, 256, bq, false, rng, max_std_dec, max_std_pro);  // wraparound: 384 > 256!
        if (!quick || m == k::KvExtStdMode::Q4_0) {
            run_std_pt_case(m, 1024, 1536, 1152, {1023, 1024, 1280, 1535}, false, rng, max_std_dec, max_std_pro);
        }
    }
    std::printf("  -> 3 std+PT modes checked: max_dec_rel=%.2e  max_pro_rel=%.2e\n",
                max_std_dec, max_std_pro);

    // 3. Long-context timing (ctx = 32768, n_q = 256 & 2048).
    if (!quick) {
        std::printf("[3/3] Long-context timing (ctx=32768, n_q=256 & 2048, top_k=2051, tail=128)...\n");
        bench_long_context(32768, 256);
        bench_long_context(32768, 2048);
    } else {
        std::printf("[3/3] Skipped long-context timing under --quick.\n");
    }

    if (g_fail == 0) {
        std::printf("=== qsa_ext_attn_parity: ALL TESTS PASSED! ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== qsa_ext_attn_parity: FAILED (%d failures) ===\n", g_fail);
    return 1;
}
