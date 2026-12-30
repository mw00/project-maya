// src/kernels/kv_kvarn_parity.cu - Bit-exact parity & validation test for KVarN codec and Precision Tail equations.
//
// SPDX-License-Identifier: MIT
//
// Validates:
//   1. Precision Tail equations (B(q), L(q), ring_cap, body/ring bytes), KvExtDesc/State layout, and positive
//      default-deny Qwen 3.8 capability checks (including compiled pair predicate count: 17 / 28 / 49).
//   2. Deterministic math helpers (kvarn_logf/expf accuracy & WHT128 self-inverse property).
//   3. Zero-group & zero-token safe no-op handling for ring append and seal launchers.
//   4. Bit-exact byte-for-byte CPU scalar oracle vs CUDA fused group-seal kernel across ALL compiled (k, v)
//      pairs (covering every bit width 2..8), iters in {8, 16}, ring wraparound (group0 > 0), and single-group
//      + bulk multi-group sealing.
//   5. Degenerate inputs (all zeros, constant rows/cols, extreme FP16 outliers, heavy single-channel outliers)
//      and inverse-WHT reconstruction accuracy monotonic with bit width.

#include "maya/kernels/f16_bits.hpp"
#include "maya/kernels/kv_ext.hpp"
#include "maya/kernels/kv_kvarn.hpp"

#include <cuda_runtime.h>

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
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "cudaMemset");
    return p;
}

int test_equations_and_capabilities() {
    std::printf("[1/5] Verifying PT equations, memory table, compiled pairs, and capability gate...\n");
    const int before = g_fail;

    // Compiled pair tier count.
    int compiled = 0;
    for (int kb = 2; kb <= 8; ++kb) {
        for (int vb = 2; vb <= 8; ++vb) {
            if (k::maya_kvarn_pair_compiled(kb, vb)) ++compiled;
        }
    }
#if defined(MAYA_KVARN_ALL_PAIRS)
    expect_true(compiled == 49, "MAYA_KVARN_ALL_PAIRS should compile 49 pairs");
#elif defined(MAYA_KVARN_K_GE_V)
    expect_true(compiled == 28, "MAYA_KVARN_K_GE_V should compile 28 pairs");
#else
    expect_true(compiled == 17, "default tier should compile 17 pairs");
#endif

    // Slice byte formula: 768 + 2048 * bits.
    for (int b = 2; b <= 8; ++b) {
        expect_true(k::kvarn_slice_bytes(b) == 768 + 2048 * b, "kvarn_slice_bytes mismatch");
    }

    // Boundary truth table from Plan Section 6.2.
    expect_true(k::kv_ext_kvarn_cutoff(127, 0) == 0, "B(127, 0) == 0");
    expect_true(k::kv_ext_kvarn_cutoff(128, 0) == 128, "B(128, 0) == 128");
    expect_true(k::kv_ext_kvarn_cutoff(255, 0) == 128, "B(255, 0) == 128");
    expect_true(k::kv_ext_kvarn_cutoff(256, 0) == 256, "B(256, 0) == 256");
    expect_true(k::kv_ext_kvarn_cutoff(300, 0) == 256, "B(300, 0) == 256");
    expect_true(k::kv_ext_kvarn_cutoff(127, 128) == 0, "B(127, 128) == 0");
    expect_true(k::kv_ext_kvarn_cutoff(128, 128) == 0, "B(128, 128) == 0");
    expect_true(k::kv_ext_kvarn_cutoff(255, 128) == 0, "B(255, 128) == 0");
    expect_true(k::kv_ext_kvarn_cutoff(256, 128) == 128, "B(256, 128) == 128");
    expect_true(k::kv_ext_kvarn_cutoff(300, 128) == 128, "B(300, 128) == 128");

    expect_true(k::kv_ext_std_cutoff(127, 128) == 0, "L(127, 128) == 0");
    expect_true(k::kv_ext_std_cutoff(128, 128) == 1, "L(128, 128) == 1");
    expect_true(k::kv_ext_std_cutoff(255, 128) == 128, "L(255, 128) == 128");
    expect_true(k::kv_ext_std_cutoff(256, 128) == 129, "L(256, 128) == 129");
    expect_true(k::kv_ext_std_cutoff(300, 128) == 173, "L(300, 128) == 173");

    // Compact 128-aligned ring capacity.
    expect_true(k::kv_ext_ring_capacity(0, 8, false) == 0, "std PT0 ring == 0");
    expect_true(k::kv_ext_ring_capacity(128, 8, false) == 256, "std PT128 ring == 256");
    expect_true(k::kv_ext_ring_capacity(1024, 8, false) == 1152, "std PT1024 ring == 1152");
    expect_true(k::kv_ext_ring_capacity(0, 8, true) == 256, "kvarn PT0* ring == 256");
    expect_true(k::kv_ext_ring_capacity(128, 8, true) == 384, "kvarn PT128 ring == 384");
    expect_true(k::kv_ext_ring_capacity(1024, 8, true) == 1280, "kvarn PT1024 ring == 1280");

    // Exact 64K memory table checks (12 QSA layers, 2 KV heads, head_dim 256).
    constexpr uint64_t MiB = 1024ull * 1024ull;
    expect_true(k::kv_ext_kvarn_body_bytes(2, 2, 65536, 12, 2) == 228ull * MiB, "kvarn 2/2 body == 228 MiB");
    expect_true(k::kv_ext_kvarn_body_bytes(4, 4, 65536, 12, 2) == 420ull * MiB, "kvarn 4/4 body == 420 MiB");
    expect_true(k::kv_ext_kvarn_body_bytes(6, 4, 65536, 12, 2) == 516ull * MiB, "kvarn 6/4 body == 516 MiB");
    expect_true(k::kv_ext_kvarn_body_bytes(8, 8, 65536, 12, 2) == 804ull * MiB, "kvarn 8/8 body == 804 MiB");
    expect_true(k::kv_ext_ring_bytes(256, 12, 2, 256) == 6ull * MiB, "ring 256 == 6 MiB");
    expect_true(k::kv_ext_ring_bytes(384, 12, 2, 256) == 9ull * MiB, "ring 384 == 9 MiB");
    expect_true(k::kv_ext_ring_bytes(1280, 12, 2, 256) == 30ull * MiB, "ring 1280 == 30 MiB");

    // Format parser checks (reject combined kvarn_k6v4 token).
    k::KvSideFormat kf, vf;
    expect_true(k::kv_parse_combined_format("k8v4", kf, vf) && kf == k::KvSideFormat::Int8 && vf == k::KvSideFormat::Q4_0,
                "parse k8v4");
    expect_true(k::kv_parse_combined_format("kvarn4", kf, vf) && kf == k::KvSideFormat::KVarN4 && vf == k::KvSideFormat::KVarN4,
                "parse kvarn4");
    expect_true(!k::kv_parse_combined_format("kvarn_k6v4", kf, vf), "reject combined kvarn_k6v4");

    // Positive default-deny capability checks.
    std::string err;
    k::KvExtConfig cfg;
    cfg.k_fmt = k::KvSideFormat::KVarN4;
    cfg.v_fmt = k::KvSideFormat::KVarN4;
    cfg.tail_tokens = 128;
    cfg.kvarn_iters = 16;
    expect_true(cfg.validate_qwen_capability(8, 6, 48, 4, 24, 2, 256, 4, 128, 2048, 65536, 0, err),
                "valid kvarn4 PT128 config");
    expect_true(!cfg.validate_qwen_capability(7, 0, 48, 4, 24, 2, 256, 4, 128, 2048, 65536, 0, err),
                "reject SM < 75");
    expect_true(!cfg.validate_qwen_capability(8, 6, 48, 4, 24, 2, 256, 4, 128, 2048, 65536, 1, err),
                "reject kv_mode == 1 streaming");
    expect_true(!cfg.validate_qwen_capability(8, 6, 32, 4, 24, 2, 256, 4, 128, 2048, 65536, 0, err),
                "reject non-Qwen38 geometry");
    cfg.tail_tokens = 64;
    expect_true(!cfg.validate_qwen_capability(8, 6, 48, 4, 24, 2, 256, 4, 128, 2048, 65536, 0, err),
                "reject unaligned tail");
    cfg.tail_tokens = 128;
    cfg.k_fmt = k::KvSideFormat::Fp16;
    cfg.v_fmt = k::KvSideFormat::Fp16;
    expect_true(!cfg.validate_qwen_capability(8, 6, 48, 4, 24, 2, 256, 4, 128, 2048, 65536, 0, err),
                "reject fp16 + tail > 0");
    cfg.k_fmt = k::KvSideFormat::KVarN4;
    cfg.v_fmt = k::KvSideFormat::Int8;
    expect_true(!cfg.validate_qwen_capability(8, 6, 48, 4, 24, 2, 256, 4, 128, 2048, 65536, 0, err),
                "reject mixed KVarN + non-KVarN");
    cfg.tail_tokens = 0;
    cfg.k_fmt = k::KvSideFormat::Q4_0;
    cfg.v_fmt = k::KvSideFormat::Int8;
    expect_true(!cfg.validate_qwen_capability(8, 6, 48, 4, 24, 2, 256, 4, 128, 2048, 65536, 0, err),
                "reject unsupported non-KVarN pair (Q4_0, Int8) at tail=0");
    cfg.k_fmt = k::KvSideFormat::Fp16;
    cfg.v_fmt = k::KvSideFormat::Int8;
    expect_true(!cfg.validate_qwen_capability(8, 6, 48, 4, 24, 2, 256, 4, 128, 2048, 65536, 0, err),
                "reject unsupported non-KVarN pair (Fp16, Int8) at tail=0");
    cfg.tail_tokens = 128;
    cfg.k_fmt = k::KvSideFormat::KVarN4;
    cfg.v_fmt = k::KvSideFormat::KVarN4;
    cfg.kvarn_iters = 12;
    expect_true(!cfg.validate_qwen_capability(8, 6, 48, 4, 24, 2, 256, 4, 128, 2048, 65536, 0, err),
                "reject invalid kvarn_iters");
#if !defined(MAYA_KVARN_ALL_PAIRS) && !defined(MAYA_KVARN_K_GE_V)
    cfg.k_fmt = k::KvSideFormat::KVarN2;
    cfg.v_fmt = k::KvSideFormat::KVarN8;
    cfg.kvarn_iters = 16;
    expect_true(!cfg.validate_qwen_capability(8, 6, 48, 4, 24, 2, 256, 4, 128, 2048, 65536, 0, err),
                "reject uncompiled pair 2/8 in default tier");
#endif

    if (g_fail == before) {
        std::printf("  -> OK (compiled_pairs=%d)\n", compiled);
    }
    return compiled;
}

void test_math_helpers() {
    std::printf("[2/5] Verifying deterministic logf/expf and WHT128 self-inverse...\n");
    const int before = g_fail;

    double max_log_rel = 0.0;
    double max_exp_rel = 0.0;
    for (int i = -10; i <= 10; ++i) {
        const float x = std::pow(10.0f, (float) i * 0.5f);
        const float l = k::kvarn_logf(x);
        const double ref = std::log((double) x);
        const double err = std::fabs((double) l - ref) / (std::fabs(ref) + 1e-6);
        if (err > max_log_rel) max_log_rel = err;
    }
    for (int i = -30; i <= 100; ++i) {
        const float x = (float) i * 0.1f;
        const float e = k::kvarn_expf(x);
        const double ref = std::exp((double) x);
        const double err = std::fabs((double) e - ref) / ref;
        if (err > max_exp_rel) max_exp_rel = err;
    }
    expect_true(max_log_rel < 1e-5, "kvarn_logf accuracy");
    expect_true(max_exp_rel < 1e-5, "kvarn_expf accuracy");

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float x[128], y[128];
    for (int i = 0; i < 128; ++i) x[i] = y[i] = nd(rng);
    k::kvarn_wht128_cpu(y);
    k::kvarn_wht128_cpu(y);
    double max_inv = 0.0;
    for (int i = 0; i < 128; ++i) {
        const double d = std::fabs((double) x[i] - (double) y[i]);
        if (d > max_inv) max_inv = d;
    }
    expect_true(max_inv < 1e-5, "WHT128 self-inverse");

    if (g_fail == before) {
        std::printf("  -> OK (max_log_rel=%.2e, max_exp_rel=%.2e, max_wht_inv=%.2e)\n",
                    max_log_rel, max_exp_rel, max_inv);
    }
}

void test_zero_noops() {
    std::printf("[3/5] Verifying 0-token append and 0-group seal no-ops...\n");
    const int before = g_fail;
    k::kv_kvarn_ring_append_cuda(nullptr, nullptr, nullptr, nullptr, 0, 0, 256, 2, 256, nullptr);
    k::kv_kvarn_seal_groups_cuda(nullptr, nullptr, nullptr, nullptr, 0, 0, 256, 2, 256, 4, 4, 16, nullptr);
    ck(cudaDeviceSynchronize(), "zero no-op sync");
    if (g_fail == before) {
        std::printf("  -> OK\n");
    }
}

void run_pair_parity(int k_bits, int v_bits, int iters, int n_groups, int64_t group0, int ring_cap,
                     std::mt19937& rng, bool degenerate_case, double& max_k_err_out, double& max_v_err_out) {
    constexpr int H = 2;
    constexpr int D = 256;
    constexpr int S_PER_SIDE = H * (D / 128);  // 4
    constexpr int ROW_ELEMS = H * D;           // 512

    const int64_t pos0 = group0 * 128;
    const int64_t n_tokens = (int64_t) n_groups * 128;
    std::vector<float> h_k_src((size_t) n_tokens * ROW_ELEMS, 0.0f);
    std::vector<float> h_v_src((size_t) n_tokens * ROW_ELEMS, 0.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    if (!degenerate_case) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int c = 0; c < ROW_ELEMS; ++c) {
                float kv = nd(rng) * 1.5f;
                float vv = nd(rng) * 1.5f;
                // Inject realistic outlier channels to stress Sinkhorn.
                if ((c % 128) == 7) kv *= 25.0f;
                if ((c % 128) == 63) vv *= 0.01f;
                h_k_src[(size_t) t * ROW_ELEMS + c] = kv;
                h_v_src[(size_t) t * ROW_ELEMS + c] = vv;
            }
        }
    } else {
        // Group 0: all zeros on slice 0, constant 3.5 on slice 1, extreme values on slice 2,
        // single outlier + tiny channel on slice 3.
        for (int t = 0; t < 128; ++t) {
            // slice 0: zeros (already 0)
            // slice 1: constant
            for (int c = 0; c < 128; ++c) {
                h_k_src[(size_t) t * ROW_ELEMS + 128 + c] = 3.5f;
                h_v_src[(size_t) t * ROW_ELEMS + 128 + c] = -2.25f;
            }
            // slice 2: extreme alternating FP16 values
            for (int c = 0; c < 128; ++c) {
                const float sgn = ((t + c) & 1) ? 1.0f : -1.0f;
                h_k_src[(size_t) t * ROW_ELEMS + 256 + c] = sgn * 1000.0f;
                h_v_src[(size_t) t * ROW_ELEMS + 256 + c] = sgn * 0.001f;
            }
            // slice 3: single outlier channel + tiny normal channels
            for (int c = 0; c < 128; ++c) {
                const float base = nd(rng) * 0.02f;
                h_k_src[(size_t) t * ROW_ELEMS + 384 + c] = (c == 0) ? (nd(rng) * 200.0f) : base;
                h_v_src[(size_t) t * ROW_ELEMS + 384 + c] = (c == 127) ? 0.0f : nd(rng) * 5.0f;
            }
        }
    }

    // Upload inputs and append through modulo FP16 ring on GPU.
    float* d_k_src = dalloc<float>(h_k_src.size());
    float* d_v_src = dalloc<float>(h_v_src.size());
    uint16_t* d_k_ring = dalloc<uint16_t>((size_t) ring_cap * ROW_ELEMS);
    uint16_t* d_v_ring = dalloc<uint16_t>((size_t) ring_cap * ROW_ELEMS);
    ck(cudaMemcpy(d_k_src, h_k_src.data(), h_k_src.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D k_src");
    ck(cudaMemcpy(d_v_src, h_v_src.data(), h_v_src.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D v_src");

    k::kv_kvarn_ring_append_cuda(d_k_ring, d_v_ring, d_k_src, d_v_src, pos0, n_tokens, ring_cap, H, D, nullptr);

    const size_t k_sbytes = (size_t) k::kvarn_slice_bytes(k_bits);
    const size_t v_sbytes = (size_t) k::kvarn_slice_bytes(v_bits);
    const size_t total_groups = (size_t) (group0 + n_groups);
    const size_t k_pool_bytes = total_groups * S_PER_SIDE * k_sbytes;
    const size_t v_pool_bytes = total_groups * S_PER_SIDE * v_sbytes;

    uint8_t* d_k_pool = dalloc<uint8_t>(k_pool_bytes);
    uint8_t* d_v_pool = dalloc<uint8_t>(v_pool_bytes);
    k::kv_kvarn_seal_groups_cuda(d_k_ring, d_v_ring, d_k_pool, d_v_pool, group0, n_groups, ring_cap, H, D,
                                 k_bits, v_bits, iters, nullptr);
    ck(cudaDeviceSynchronize(), "seal sync");

    // Read back ring (exact FP16 inputs the encoder saw) and sealed pools.
    std::vector<uint16_t> h_k_ring((size_t) ring_cap * ROW_ELEMS);
    std::vector<uint16_t> h_v_ring((size_t) ring_cap * ROW_ELEMS);
    std::vector<uint8_t> h_k_gpu(k_pool_bytes);
    std::vector<uint8_t> h_v_gpu(v_pool_bytes);
    ck(cudaMemcpy(h_k_ring.data(), d_k_ring, h_k_ring.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "D2H k_ring");
    ck(cudaMemcpy(h_v_ring.data(), d_v_ring, h_v_ring.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "D2H v_ring");
    ck(cudaMemcpy(h_k_gpu.data(), d_k_pool, k_pool_bytes, cudaMemcpyDeviceToHost), "D2H k_pool");
    ck(cudaMemcpy(h_v_gpu.data(), d_v_pool, v_pool_bytes, cudaMemcpyDeviceToHost), "D2H v_pool");

    // Compare byte-for-byte against CPU scalar oracle for every group and slice.
    std::vector<uint16_t> slice_in(128 * 128);
    std::vector<uint8_t> ref_slice(std::max(k_sbytes, v_sbytes));
    std::vector<float> dec_slice(128 * 128);
    double max_k_err = 0.0;
    double max_v_err = 0.0;

    for (int g = 0; g < n_groups; ++g) {
        const int64_t g_abs = group0 + g;
        for (int side = 0; side < 2; ++side) {
            const int bits = side ? v_bits : k_bits;
            const size_t sbytes = side ? v_sbytes : k_sbytes;
            const auto& ring = side ? h_v_ring : h_k_ring;
            const auto& gpu_pool = side ? h_v_gpu : h_k_gpu;
            for (int sl = 0; sl < S_PER_SIDE; ++sl) {
                const int kv_h = sl / 2;
                const int half = sl % 2;
                const int col_base = kv_h * D + half * 128;
                for (int t = 0; t < 128; ++t) {
                    const int64_t rrow = (g_abs * 128 + t) % ring_cap;
                    for (int c = 0; c < 128; ++c) {
                        slice_in[(size_t) t * 128 + c] = ring[(size_t) rrow * ROW_ELEMS + col_base + c];
                    }
                }
                k::kvarn_encode_slice_cpu(slice_in.data(), 128, ref_slice.data(), bits, iters);
                const uint8_t* gpu_slice = gpu_pool.data() + ((size_t) g_abs * S_PER_SIDE + sl) * sbytes;
                if (std::memcmp(ref_slice.data(), gpu_slice, sbytes) != 0) {
                    size_t bad_off = 0;
                    for (size_t i = 0; i < sbytes; ++i) {
                        if (ref_slice[i] != gpu_slice[i]) { bad_off = i; break; }
                    }
                    std::fprintf(stderr,
                                 "FAIL: byte mismatch k=%d v=%d iters=%d g=%lld side=%d sl=%d deg=%d "
                                 "at offset %zu/%zu (cpu=0x%02x gpu=0x%02x)\n",
                                 k_bits, v_bits, iters, (long long) g_abs, side, sl, (int) degenerate_case,
                                 bad_off, sbytes, ref_slice[bad_off], gpu_slice[bad_off]);
                    ++g_fail;
                }

                // Also verify decode/reconstruct finite & compute max relative RMS error.
                k::kvarn_decode_slice_cpu(gpu_slice, bits, dec_slice.data(), 128);
                double sq_err = 0.0;
                double sq_ref = 0.0;
                for (size_t i = 0; i < 128 * 128; ++i) {
                    const double orig = (double) k::f32_from_f16(slice_in[i]);
                    const double rec = (double) dec_slice[i];
                    if (!std::isfinite(rec)) {
                        std::fprintf(stderr, "FAIL: non-finite decoded value k=%d v=%d deg=%d\n",
                                     k_bits, v_bits, (int) degenerate_case);
                        ++g_fail;
                        break;
                    }
                    const double d = rec - orig;
                    sq_err += d * d;
                    sq_ref += orig * orig;
                }
                const double rel_rmse = (sq_ref > 0.0) ? std::sqrt(sq_err / sq_ref) : std::sqrt(sq_err);
                if (side == 0 && rel_rmse > max_k_err) max_k_err = rel_rmse;
                if (side == 1 && rel_rmse > max_v_err) max_v_err = rel_rmse;
            }
        }
    }
    max_k_err_out = max_k_err;
    max_v_err_out = max_v_err;

    cudaFree(d_k_src);
    cudaFree(d_v_src);
    cudaFree(d_k_ring);
    cudaFree(d_v_ring);
    cudaFree(d_k_pool);
    cudaFree(d_v_pool);
}

void test_all_compiled_pairs(int compiled_count) {
    std::printf("[4/5] Verifying bit-exact CPU vs CUDA seal across all %d compiled pairs (iters 8 & 16)...\n",
                compiled_count);
    const int before = g_fail;
    std::mt19937 rng(2026);
    int checked = 0;
    double sym_rmse[9] = {};

    for (int kb = 2; kb <= 8; ++kb) {
        for (int vb = 2; vb <= 8; ++vb) {
            if (!k::maya_kvarn_pair_compiled(kb, vb)) continue;
            double ke = 0.0, ve = 0.0;
            // Bulk multi-group test with wraparound ring (ring_cap=384, group0=2 -> wraps across boundary).
            run_pair_parity(kb, vb, 16, 2, 2, 384, rng, false, ke, ve);
            // Single-group decode seal test with iters=8.
            double ke8 = 0.0, ve8 = 0.0;
            run_pair_parity(kb, vb, 8, 1, 5, 256, rng, false, ke8, ve8);
            if (kb == vb) sym_rmse[kb] = std::max(ke, ve);
            ++checked;
        }
    }
    expect_true(checked == compiled_count, "checked pair count mismatch");

    // Verify symmetric reconstruction RMSE strictly decreases with higher bit width.
    for (int b = 2; b < 8; ++b) {
        expect_true(sym_rmse[b + 1] < sym_rmse[b], "symmetric KVarN RMSE should decrease monotonically with bits");
    }

    if (g_fail == before) {
        std::printf("  -> OK (%d pairs x {iters=16 bulk wrap, iters=8 single-group} BIT-EXACT)\n", checked);
        std::printf("     sym rel-RMSE: 2b=%.4f 3b=%.4f 4b=%.4f 5b=%.4f 6b=%.4f 7b=%.4f 8b=%.4f\n",
                    sym_rmse[2], sym_rmse[3], sym_rmse[4], sym_rmse[5], sym_rmse[6], sym_rmse[7], sym_rmse[8]);
    }
}

void test_degenerate_inputs() {
    std::printf("[5/5] Verifying bit-exact seal & finite decode on degenerate inputs...\n");
    const int before = g_fail;
    std::mt19937 rng(999);
    for (int b = 2; b <= 8; ++b) {
        double ke = 0.0, ve = 0.0;
        run_pair_parity(b, b, 16, 1, 0, 128, rng, true, ke, ve);
        run_pair_parity(b, b, 8, 1, 0, 128, rng, true, ke, ve);
    }
    if (g_fail == before) {
        std::printf("  -> OK (zeros, constants, extreme FP16, single outliers BIT-EXACT across 2..8 bits)\n");
    }
}

}  // namespace

int main() {
    std::printf("=== Running kv_kvarn_parity test ===\n");
    const int compiled = test_equations_and_capabilities();
    test_math_helpers();
    test_zero_noops();
    test_all_compiled_pairs(compiled);
    test_degenerate_inputs();

    if (g_fail == 0) {
        std::printf("=== kv_kvarn_parity: ALL TESTS PASSED! ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== kv_kvarn_parity: FAILED (%d failures) ===\n", g_fail);
    return 1;
}
