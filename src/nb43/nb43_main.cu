// src/nb43/nb43_main.cu - maya-nb43: Nanbeige4.3-3B Looped Transformer CUDA engine CLI & --serve entrypoint.
#include "nb43_engine.hpp"
#include "nb43_blackwell.cuh"
#include "maya/kernels/glm_fast.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace gf = maya::kernels::glmf;
using namespace maya::nb43;

namespace {

std::vector<int32_t> parse_csv_ints(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::atoi(item.c_str()));
    }
    return out;
}

std::string gpu_banner(int dev) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return "unknown GPU";
    char buf[512];
    std::snprintf(buf, sizeof buf, "%s (sm_%d%d, %d SMs, %.1f MiB L2, %.2f GiB VRAM)",
                  p.name, p.major, p.minor, p.multiProcessorCount,
                  (double) p.l2CacheSize / (1024.0 * 1024.0),
                  (double) p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    return buf;
}

// Deterministic xorshift64 for --mma-test synthetic quant blocks.
uint64_t next_u64(uint64_t& st) {
    st ^= st >> 12;
    st ^= st << 25;
    st ^= st >> 27;
    return st * 0x2545F4914F6CDD1DULL;
}

float next_f32(uint64_t& st) {
    return (float) ((next_u64(st) >> 40) * (1.0 / (double) (1ULL << 24))) * 2.0f - 1.0f;
}

uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void fill_random_blocks(int type, std::vector<uint8_t>& buf, int n_in, int n_out, uint64_t& rng) {
    const size_t rb = gf::row_bytes(type, n_in);
    buf.resize((size_t) n_out * rb);
    const int nb = (type == 8) ? (n_in / 32) : (n_in / 256);

    for (int r = 0; r < n_out; ++r) {
        uint8_t* row = buf.data() + (size_t) r * rb;
        if (type == 30) {  // BF16: uint16_t[n_in]
            uint16_t* dst = reinterpret_cast<uint16_t*>(row);
            for (int c = 0; c < n_in; ++c) dst[c] = f32_to_bf16_bits(0.05f * next_f32(rng));
        } else if (type == 8) {  // Q8_0: half d (2B) + int8_t qs[32] (32B) = 34B
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = row + (size_t) b * 34u;
                __half d = __float2half(0.02f * (0.25f + std::fabs(next_f32(rng))));
                std::memcpy(blk, &d, 2);
                for (int i = 0; i < 32; ++i)
                    blk[2 + i] = (uint8_t) (int8_t) ((int) (next_u64(rng) % 255ULL) - 127);
            }
        } else if (type == 12) {  // Q4_K: half2 dm (4B) + uint8_t scales[12] + uint8_t qs[128] = 144B
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = row + (size_t) b * 144u;
                __half dm[2] = {
                    __float2half(0.015f * (0.25f + std::fabs(next_f32(rng)))),
                    __float2half(0.010f * (0.25f + std::fabs(next_f32(rng))))
                };
                std::memcpy(blk, dm, 4);
                for (int i = 0; i < 12; ++i) blk[4 + i] = (uint8_t) (next_u64(rng) & 0x3fu);
                for (int i = 0; i < 128; ++i) blk[16 + i] = (uint8_t) (next_u64(rng) & 0xffu);
            }
        } else if (type == 13) {  // Q5_K: half2 dm (4B) + scales[12] + qh[32] + qs[128] = 176B
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = row + (size_t) b * 176u;
                __half dm[2] = {
                    __float2half(0.012f * (0.25f + std::fabs(next_f32(rng)))),
                    __float2half(0.008f * (0.25f + std::fabs(next_f32(rng))))
                };
                std::memcpy(blk, dm, 4);
                for (int i = 0; i < 12; ++i) blk[4 + i] = (uint8_t) (next_u64(rng) & 0x3fu);
                for (int i = 0; i < 160; ++i) blk[16 + i] = (uint8_t) (next_u64(rng) & 0xffu);
            }
        } else if (type == 14) {  // Q6_K: ql[128] + qh[64] + int8_t scales[16] + half d (2B) = 210B
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = row + (size_t) b * 210u;
                for (int i = 0; i < 192; ++i) blk[i] = (uint8_t) (next_u64(rng) & 0xffu);
                for (int i = 0; i < 16; ++i) blk[192 + i] = (uint8_t) (int8_t) ((int) (next_u64(rng) % 63ULL) - 31);
                __half d = __float2half(0.01f * (0.25f + std::fabs(next_f32(rng))));
                std::memcpy(blk + 208, &d, 2);
            }
        }
    }
}

int run_mma_test(int dev) {
    cudaSetDevice(dev);
    std::printf("maya-nb43 --mma-test on %s\n", gpu_banner(dev).c_str());

    cudaStream_t s = nullptr;
    if (cudaStreamCreate(&s) != cudaSuccess) {
        std::fprintf(stderr, "mma-test: cudaStreamCreate failed\n");
        return 1;
    }

    struct Case {
        const char* name;
        int type;
        int n_in;
        int n_out;
        int ncol;
    };
    const Case cases[] = {
        {"Q4_K 3072x3072 N=5",  12, 3072,  3072, 5},
        {"Q4_K 3072x10752 N=8", 12, 3072, 10752, 8},
        {"Q5_K 3072x3072 N=5",  13, 3072,  3072, 5},
        {"Q5_K 3072x6144 N=7",  13, 3072,  6144, 7},
        {"Q5_K 10752x3072 N=8", 13, 10752, 3072, 8},
        {"Q6_K 3072x3072 N=5",  14, 3072,  3072, 5},
        {"Q6_K 3072x6144 N=7",  14, 3072,  6144, 7},
        {"Q6_K 10752x3072 N=8", 14, 10752, 3072, 8},
        {"Q6_K 3072x8192 N=8",  14, 3072,  8192, 8},
        {"Q8_0 3072x3072 N=8",   8, 3072,  3072, 8},
    };

    uint64_t rng = 0x123456789ABCDEF0ULL;
    bool all_ok = true;

    for (const Case& tc : cases) {
        std::vector<uint8_t> w_h;
        fill_random_blocks(tc.type, w_h, tc.n_in, tc.n_out, rng);
        std::vector<float> x_h((size_t) tc.ncol * tc.n_in);
        for (float& v : x_h) v = next_f32(rng);

        void* w_d = nullptr;
        float* x_d = nullptr;
        void* xq_d = nullptr;
        float* y_ref_d = nullptr;
        float* y_mma_d = nullptr;
        const size_t xq_stride = (size_t) (tc.n_in / 32) * 36u;
        const size_t y_bytes = (size_t) tc.ncol * tc.n_out * sizeof(float);

        cudaMalloc(&w_d, w_h.size());
        cudaMalloc(&x_d, x_h.size() * sizeof(float));
        cudaMalloc(&xq_d, (size_t) tc.ncol * xq_stride);
        cudaMalloc(&y_ref_d, y_bytes);
        cudaMalloc(&y_mma_d, y_bytes);

        cudaMemcpy(w_d, w_h.data(), w_h.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(x_d, x_h.data(), x_h.size() * sizeof(float), cudaMemcpyHostToDevice);
        for (int c = 0; c < tc.ncol; ++c) {
            gf::quantize_q8_1(x_d + (size_t) c * tc.n_in,
                              (uint8_t*) xq_d + (size_t) c * xq_stride, tc.n_in, s);
        }

        // Exact multi-col kernel (approx = false)
        gf::MvJob j_ref{w_d, xq_d, nullptr, y_ref_d, nullptr, 1.0f, tc.type, tc.n_in, tc.n_out,
                        tc.ncol, (int64_t) xq_stride, 0, (int64_t) tc.n_out, false};
        // Tensor Core MMA kernel (approx = true)
        gf::MvJob j_mma = j_ref;
        j_mma.y = y_mma_d;
        j_mma.approx = true;

        bool ok1 = gf::mv(&j_ref, 1, s);
        bool ok2 = gf::mv(&j_mma, 1, s);
        cudaStreamSynchronize(s);

        // Quick throughput timing (20 iters each)
        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventCreate(&e2);
        constexpr int kIters = 20;
        cudaEventRecord(e0, s);
        for (int i = 0; i < kIters; ++i) gf::mv(&j_ref, 1, s);
        cudaEventRecord(e1, s);
        for (int i = 0; i < kIters; ++i) gf::mv(&j_mma, 1, s);
        cudaEventRecord(e2, s);
        cudaEventSynchronize(e2);
        float ms_ref = 0.0f, ms_mma = 0.0f;
        cudaEventElapsedTime(&ms_ref, e0, e1);
        cudaEventElapsedTime(&ms_mma, e1, e2);
        ms_ref /= kIters;
        ms_mma /= kIters;
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaEventDestroy(e2);

        std::vector<float> y_ref((size_t) tc.ncol * tc.n_out);
        std::vector<float> y_mma((size_t) tc.ncol * tc.n_out);
        cudaMemcpy(y_ref.data(), y_ref_d, y_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(y_mma.data(), y_mma_d, y_bytes, cudaMemcpyDeviceToHost);

        double max_abs = 0.0, sum_sq = 0.0, dot = 0.0, n_ref = 0.0, n_mma = 0.0;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            const double a = y_ref[i], b = y_mma[i];
            const double d = std::fabs(a - b);
            if (d > max_abs) max_abs = d;
            sum_sq += d * d;
            dot += a * b;
            n_ref += a * a;
            n_mma += b * b;
        }
        const double rmse = std::sqrt(sum_sq / (double) y_ref.size());
        const double cos_sim = (n_ref > 0 && n_mma > 0) ? dot / (std::sqrt(n_ref) * std::sqrt(n_mma)) : 0.0;
        const double bw_ref = (double) w_h.size() / (ms_ref * 1e6);
        const double bw_mma = (double) w_h.size() / (ms_mma * 1e6);
        const bool pass = ok1 && ok2 && cos_sim > 0.999999 && max_abs < 1e-3;
        if (!pass) all_ok = false;

        std::printf("  %-22s | max_err=%.2e rmse=%.2e cos=%.8f | exact=%.3fms (%.0f GB/s) mma=%.3fms (%.0f GB/s, %.2fx) | %s\n",
                    tc.name, max_abs, rmse, cos_sim, ms_ref, bw_ref, ms_mma, bw_mma,
                    ms_mma > 0 ? ms_ref / ms_mma : 0.0, pass ? "PASS" : "FAIL");

        cudaFree(w_d);
        cudaFree(x_d);
        cudaFree(xq_d);
        cudaFree(y_ref_d);
        cudaFree(y_mma_d);
    }

    cudaStreamDestroy(s);
    std::printf("mma-test overall: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}

int run_bw_test(int dev) {
    cudaSetDevice(dev);
    std::printf("maya-nb43 --bw-test on %s\n", gpu_banner(dev).c_str());
    {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.major < 8) {
            std::printf("bw-test skipped: sm_%d%d < sm_80 (Blackwell/Ampere Tensor Core kernels auto-disabled)\n",
                        p.major, p.minor);
            return 0;
        }
    }
    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    uint64_t rng = 0x55AA33CC77EE1199ULL;
    bool all_ok = true;

    // 1. Test B=1 streaming GEMV & B=8 balanced MMA against glmf::mv (Q4_K, Q5_K, Q6_K_Fast, raw BF16)
    struct Case { const char* name; int type; int n_in; int n_out; int ncol; };
    const Case cases[] = {
        {"Q4_K 3072x21504 B=1 (Gate+Up)", 12,  3072,  21504, 1},
        {"Q4_K 10752x3072 B=1 (Down)",    12, 10752,   3072, 1},
        {"Q5_K 6144x3072  B=1 (Wo)",      13,  6144,   3072, 1},
        {"Q6_K 3072x166144 B=1 (Head)",   14,  3072, 166144, 1},
        {"Q4_K 3072x21504 B=8 (Gate+Up)", 12,  3072,  21504, 8},
        {"Q4_K 10752x3072 B=8 (Down)",    12, 10752,   3072, 8},
        {"Q5_K 6144x3072  B=8 (Wo)",      13,  6144,   3072, 8},
        {"Q6_K 3072x166144 B=8 (Head)",   14,  3072, 166144, 8},
        {"BF16 3072x21504 B=8 (Gate+Up)", 30,  3072,  21504, 8},
    };
    for (const Case& tc : cases) {
        std::vector<uint8_t> w_h;
        fill_random_blocks(tc.type, w_h, tc.n_in, tc.n_out, rng);
        std::vector<float> x_h((size_t) tc.ncol * tc.n_in);
        for (float& v : x_h) v = next_f32(rng);

        void* w_d = nullptr; void* wf_d = nullptr;
        float* x_d = nullptr; void* xq_d = nullptr;
        float* y_ref_d = nullptr; float* y_bw_d = nullptr;
        const size_t xq_stride = (size_t) (tc.n_in / 32) * 36u;
        const size_t y_bytes = (size_t) tc.ncol * tc.n_out * sizeof(float);
        cudaMalloc(&w_d, w_h.size());
        cudaMemcpy(w_d, w_h.data(), w_h.size(), cudaMemcpyHostToDevice);
        int bw_type = tc.type;
        const void* bw_w = w_d;
        size_t bw_bytes = w_h.size();
        if (tc.type == 14) {
            const int64_t nb = ((int64_t) tc.n_in * tc.n_out) / 256;
            bw_bytes = (size_t) nb * sizeof(bw::BlkQ6K_Fast);
            cudaMalloc(&wf_d, bw_bytes);
            bw::launch_repack_q6k(w_d, (bw::BlkQ6K_Fast*) wf_d, nb, s);
            bw_type = bw::kTypeQ6K_Fast;
            bw_w = wf_d;
        }
        cudaMalloc(&x_d, x_h.size() * sizeof(float));
        cudaMalloc(&xq_d, (size_t) tc.ncol * xq_stride);
        cudaMalloc(&y_ref_d, y_bytes);
        cudaMalloc(&y_bw_d, y_bytes);
        cudaMemcpy(x_d, x_h.data(), x_h.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (tc.type != 30) {
            for (int c = 0; c < tc.ncol; ++c)
                gf::quantize_q8_1(x_d + (size_t) c * tc.n_in, (uint8_t*) xq_d + (size_t) c * xq_stride, tc.n_in, s);
        }

        const bool is_bf16 = (tc.type == 30);
        gf::MvJob j_ref{w_d, is_bf16 ? nullptr : xq_d, is_bf16 ? x_d : nullptr, y_ref_d, nullptr, 1.0f,
                        tc.type, tc.n_in, tc.n_out, tc.ncol, (int64_t) xq_stride, is_bf16 ? tc.n_in : 0,
                        (int64_t) tc.n_out, !is_bf16 && tc.ncol >= 5};
        bw::BwJob j_bw{bw_w, y_bw_d, bw_type, tc.n_in, tc.n_out};

        const bool ok_ref = gf::mv(&j_ref, 1, s);
        const bool ok_bw = (tc.ncol == 1)
                               ? bw::launch_gemv_b1(&j_bw, 1, xq_d, s)
                               : bw::launch_mma_bn(&j_bw, 1, is_bf16 ? nullptr : xq_d, (int64_t) xq_stride,
                                                   is_bf16 ? x_d : nullptr, tc.ncol, s);
        const cudaError_t sync_err = cudaStreamSynchronize(s);

        std::vector<float> y_ref((size_t) tc.ncol * tc.n_out), y_bw((size_t) tc.ncol * tc.n_out);
        cudaMemcpy(y_ref.data(), y_ref_d, y_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(y_bw.data(), y_bw_d, y_bytes, cudaMemcpyDeviceToHost);

        double max_abs = 0.0, dot = 0.0, nr = 0.0, nb2 = 0.0;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            const double a = y_ref[i], b = y_bw[i];
            max_abs = std::max(max_abs, std::fabs(a - b));
            dot += a * b; nr += a * a; nb2 += b * b;
        }
        const double cos_sim = (nr > 0 && nb2 > 0) ? dot / (std::sqrt(nr) * std::sqrt(nb2)) : 0.0;

        // Time 10 iters
        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventRecord(e0, s);
        for (int i = 0; i < 10; ++i) gf::mv(&j_ref, 1, s);
        cudaEventRecord(e1, s);
        for (int i = 0; i < 10; ++i) {
            if (tc.ncol == 1) bw::launch_gemv_b1(&j_bw, 1, xq_d, s);
            else bw::launch_mma_bn(&j_bw, 1, is_bf16 ? nullptr : xq_d, (int64_t) xq_stride,
                                   is_bf16 ? x_d : nullptr, tc.ncol, s);
        }
        cudaEventRecord(e2, s);
        cudaEventSynchronize(e2);
        float ms_ref = 0, ms_bw = 0;
        cudaEventElapsedTime(&ms_ref, e0, e1); cudaEventElapsedTime(&ms_bw, e1, e2);
        ms_ref /= 10.0f; ms_bw /= 10.0f;
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);

        const bool pass = ok_ref && ok_bw && (sync_err == cudaSuccess) &&
                          (is_bf16 ? (cos_sim > 0.99995 && max_abs < 5e-2) : (cos_sim > 0.999999 && max_abs < 1e-3));
        if (!pass) all_ok = false;
        std::printf("  %-30s | err=%.2e cos=%.8f | glmf=%.3fms (%.0f GB/s) bw=%.3fms (%.0f GB/s, %.2fx) | %s\n",
                    tc.name, max_abs, cos_sim,
                    ms_ref, (double) w_h.size() / (ms_ref * 1e6),
                    ms_bw, (double) bw_bytes / (ms_bw * 1e6),
                    ms_bw > 0 ? ms_ref / ms_bw : 0.0, pass ? "PASS" : "FAIL");
        cudaFree(w_d); if (wf_d) cudaFree(wf_d);
        cudaFree(x_d); cudaFree(xq_d); cudaFree(y_ref_d); cudaFree(y_bw_d);
    }

    // 2. Test native sm_80+/sm_120a FP16->FP32 and BF16->FP32 Tensor Core GEMM (512 x 10752 x 3072)
    {
        const int T = 512, N = 10752, K = 3072;
        std::vector<__half> W_h((size_t) N * K), X_h((size_t) T * K);
        for (auto& v : W_h) v = __float2half(0.05f * next_f32(rng));
        for (auto& v : X_h) v = __float2half(0.5f * next_f32(rng));
        __half* W_d = nullptr; __half* X_d = nullptr; float* Y_d = nullptr;
        cudaMalloc(&W_d, W_h.size() * sizeof(__half));
        cudaMalloc(&X_d, X_h.size() * sizeof(__half));
        cudaMalloc(&Y_d, (size_t) T * N * sizeof(float));
        cudaMemcpy(W_d, W_h.data(), W_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
        cudaMemcpy(X_d, X_h.data(), X_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
        bw::launch_gemm_f16_f32(W_d, X_d, Y_d, T, N, K, s);
        cudaStreamSynchronize(s);

        // Spot-check 64 random outputs against exact CPU FP32 reference
        std::vector<float> Y_h((size_t) T * N);
        cudaMemcpy(Y_h.data(), Y_d, Y_h.size() * sizeof(float), cudaMemcpyDeviceToHost);
        double max_abs = 0.0;
        for (int sp = 0; sp < 64; ++sp) {
            const int t = (sp * 73) % T, n = (sp * 997) % N;
            double ref = 0.0;
            for (int k = 0; k < K; ++k)
                ref += (double) __half2float(X_h[(size_t) t * K + k]) * (double) __half2float(W_h[(size_t) n * K + k]);
            max_abs = std::max(max_abs, std::fabs(ref - (double) Y_h[(size_t) t * N + n]));
        }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0, s);
        for (int i = 0; i < 10; ++i) bw::launch_gemm_f16_f32(W_d, X_d, Y_d, T, N, K, s);
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1); ms /= 10.0f;
        const double tflops = 2.0 * (double) T * N * K / (ms * 1e9);
        const bool pass = (max_abs < 1e-3);
        if (!pass) all_ok = false;
        std::printf("  %-30s | err=%.2e | %.3f ms (%.1f TFLOP/s) | %s\n",
                    "FP16->FP32 MMA GEMM 512x10752", max_abs, ms, tflops, pass ? "PASS" : "FAIL");
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(W_d); cudaFree(X_d); cudaFree(Y_d);
    }
    {
        const int T = 512, N = 10752, K = 3072;
        std::vector<uint16_t> W_h((size_t) N * K), X_h((size_t) T * K);
        for (auto& v : W_h) v = f32_to_bf16_bits(0.05f * next_f32(rng));
        for (auto& v : X_h) v = f32_to_bf16_bits(0.5f * next_f32(rng));
        uint16_t* W_d = nullptr; uint16_t* X_d = nullptr; float* Y_d = nullptr;
        cudaMalloc(&W_d, W_h.size() * sizeof(uint16_t));
        cudaMalloc(&X_d, X_h.size() * sizeof(uint16_t));
        cudaMalloc(&Y_d, (size_t) T * N * sizeof(float));
        cudaMemcpy(W_d, W_h.data(), W_h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(X_d, X_h.data(), X_h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        bw::launch_gemm_bf16_f32(W_d, X_d, Y_d, T, N, K, s);
        cudaStreamSynchronize(s);

        std::vector<float> Y_h((size_t) T * N);
        cudaMemcpy(Y_h.data(), Y_d, Y_h.size() * sizeof(float), cudaMemcpyDeviceToHost);
        double max_abs = 0.0;
        for (int sp = 0; sp < 64; ++sp) {
            const int t = (sp * 73) % T, n = (sp * 997) % N;
            double ref = 0.0;
            for (int k = 0; k < K; ++k)
                ref += (double) bf16_bits_to_f32(X_h[(size_t) t * K + k]) * (double) bf16_bits_to_f32(W_h[(size_t) n * K + k]);
            max_abs = std::max(max_abs, std::fabs(ref - (double) Y_h[(size_t) t * N + n]));
        }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0, s);
        for (int i = 0; i < 10; ++i) bw::launch_gemm_bf16_f32(W_d, X_d, Y_d, T, N, K, s);
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1); ms /= 10.0f;
        const double tflops = 2.0 * (double) T * N * K / (ms * 1e9);
        const bool pass = (max_abs < 1e-3);
        if (!pass) all_ok = false;
        std::printf("  %-30s | err=%.2e | %.3f ms (%.1f TFLOP/s) | %s\n",
                    "BF16->FP32 MMA GEMM 512x10752", max_abs, ms, tflops, pass ? "PASS" : "FAIL");
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(W_d); cudaFree(X_d); cudaFree(Y_d);
    }

    // 3. Test native sm_120a FlashAttention-2 Causal GQA Prefill (T=512, pos0=128, H=48, KV=8, D=128) vs scalar reference
    for (int kv_mode : {0, 1}) {
        const int T = 512, pos0 = 128, kv_len = pos0 + T, n_head = 48, n_kv = 8, D = 128;
        const float scale = 1.0f / std::sqrt((float) D);
        std::vector<float> Q_h((size_t) T * n_head * D);
        for (float& v : Q_h) v = 0.5f * next_f32(rng);

        float* Q_d = nullptr; float* O_ref_d = nullptr; float* O_bw_d = nullptr;
        void* K_d = nullptr; void* V_d = nullptr;
        const size_t q_bytes = Q_h.size() * sizeof(float);
        cudaMalloc(&Q_d, q_bytes);
        cudaMalloc(&O_ref_d, q_bytes);
        cudaMalloc(&O_bw_d, q_bytes);
        cudaMemcpy(Q_d, Q_h.data(), q_bytes, cudaMemcpyHostToDevice);

        if (kv_mode == 0) {
            std::vector<__half> K_h((size_t) kv_len * n_kv * D), V_h((size_t) kv_len * n_kv * D);
            for (auto& v : K_h) v = __float2half(0.5f * next_f32(rng));
            for (auto& v : V_h) v = __float2half(0.5f * next_f32(rng));
            cudaMalloc(&K_d, K_h.size() * sizeof(__half));
            cudaMalloc(&V_d, V_h.size() * sizeof(__half));
            cudaMemcpy(K_d, K_h.data(), K_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
            cudaMemcpy(V_d, V_h.data(), V_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
        } else {
            const size_t n_blk = (size_t) kv_len * n_kv * (D / 32);
            std::vector<uint8_t> K_h(n_blk * 34), V_h(n_blk * 34);
            for (size_t b = 0; b < n_blk; ++b) {
                __half dk = __float2half(0.01f), dv = __float2half(0.01f);
                std::memcpy(K_h.data() + b * 34, &dk, 2);
                std::memcpy(V_h.data() + b * 34, &dv, 2);
                for (int i = 0; i < 32; ++i) {
                    K_h[b * 34 + 2 + i] = (uint8_t) (int8_t) (int) (next_f32(rng) * 80.0f);
                    V_h[b * 34 + 2 + i] = (uint8_t) (int8_t) (int) (next_f32(rng) * 80.0f);
                }
            }
            cudaMalloc(&K_d, K_h.size());
            cudaMalloc(&V_d, V_h.size());
            cudaMemcpy(K_d, K_h.data(), K_h.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(V_d, V_h.data(), V_h.size(), cudaMemcpyHostToDevice);
        }

        launch_gqa_prefill_attn(Q_d, K_d, V_d, kv_mode == 0 ? KvMode::F16 : KvMode::Q8_0,
                                T, pos0, n_head, n_kv, scale, O_ref_d, s);
        bw::launch_flash_attn_prefill(Q_d, K_d, V_d, kv_mode, T, pos0, n_head, n_kv, scale, O_bw_d, s);
        cudaStreamSynchronize(s);

        std::vector<float> O_ref(Q_h.size()), O_bw(Q_h.size());
        cudaMemcpy(O_ref.data(), O_ref_d, q_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(O_bw.data(), O_bw_d, q_bytes, cudaMemcpyDeviceToHost);

        double max_abs = 0.0, dot = 0.0, nr = 0.0, nb2 = 0.0;
        for (size_t i = 0; i < O_ref.size(); ++i) {
            const double a = O_ref[i], b = O_bw[i];
            max_abs = std::max(max_abs, std::fabs(a - b));
            dot += a * b; nr += a * a; nb2 += b * b;
        }
        const double cos_sim = (nr > 0 && nb2 > 0) ? dot / (std::sqrt(nr) * std::sqrt(nb2)) : 0.0;

        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventRecord(e0, s);
        for (int i = 0; i < 10; ++i)
            launch_gqa_prefill_attn(Q_d, K_d, V_d, kv_mode == 0 ? KvMode::F16 : KvMode::Q8_0,
                                    T, pos0, n_head, n_kv, scale, O_ref_d, s);
        cudaEventRecord(e1, s);
        for (int i = 0; i < 10; ++i)
            bw::launch_flash_attn_prefill(Q_d, K_d, V_d, kv_mode, T, pos0, n_head, n_kv, scale, O_bw_d, s);
        cudaEventRecord(e2, s);
        cudaEventSynchronize(e2);
        float ms_ref = 0, ms_bw = 0;
        cudaEventElapsedTime(&ms_ref, e0, e1); cudaEventElapsedTime(&ms_bw, e1, e2);
        ms_ref /= 10.0f; ms_bw /= 10.0f;
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);

        // Causal FLOPs: 4 * H * D * (T * pos0 + T * (T + 1) / 2)
        const double flops = 4.0 * n_head * D * ((double) T * pos0 + 0.5 * T * (T + 1));
        const bool pass = (cos_sim > 0.99999 && max_abs < 3e-3);
        if (!pass) all_ok = false;
        std::printf("  %-30s | err=%.2e cos=%.8f | scalar=%.3fms bw_fa2=%.3fms (%.1f TFLOP/s, %.2fx) | %s\n",
                    kv_mode == 0 ? "FlashAttn2 Causal F16 (T=512)" : "FlashAttn2 Causal Q8_0 (T=512)",
                    max_abs, cos_sim, ms_ref, ms_bw, flops / (ms_bw * 1e9),
                    ms_bw > 0 ? ms_ref / ms_bw : 0.0, pass ? "PASS" : "FAIL");
        cudaFree(Q_d); cudaFree(O_ref_d); cudaFree(O_bw_d); cudaFree(K_d); cudaFree(V_d);
    }

    cudaStreamDestroy(s);
    std::printf("bw-test overall: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}

int run_serve_loop(Nb43Engine& eng) {
    const auto& cfg = eng.cfg();
    const auto& opt = eng.opt();
    std::printf("INFO engine=maya-nb43 arch=nanbeige context=%d kv=%s layers=%d phys_layers=%d loops=%d dflash=%d\n",
                opt.max_ctx, opt.kv_mode == KvMode::Q8_0 ? "q8_0" : "fp16",
                cfg.n_layer, cfg.n_layer_phys, cfg.num_loops, eng.has_dflash() ? 1 : 0);
    std::printf("READY %d stop\n", opt.max_ctx);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT") break;
        if (line == "STOP") continue;

        if (line.rfind("GEN ", 0) == 0) {
            std::istringstream iss(line.substr(4));
            int max_new = 128;
            if (!(iss >> max_new)) {
                std::printf("ERR bad GEN max_new\n");
                std::fflush(stdout);
                continue;
            }
            float temp = 0.0f, top_p = 0.95f;
            int top_k = 40;
            bool use_spec = eng.has_dflash();
            std::string tok;
            std::string csv_tokens;
            while (iss >> tok) {
                const size_t eq = tok.find('=');
                if (eq != std::string::npos) {
                    const std::string k = tok.substr(0, eq);
                    const std::string v = tok.substr(eq + 1);
                    if (k == "temp") temp = (float) std::atof(v.c_str());
                    else if (k == "top_p") top_p = (float) std::atof(v.c_str());
                    else if (k == "top_k") top_k = std::atoi(v.c_str());
                    else if (k == "spec") use_spec = (std::atoi(v.c_str()) != 0);
                } else {
                    csv_tokens = tok;
                }
            }
            std::vector<int32_t> prompt = parse_csv_ints(csv_tokens);
            if (prompt.empty()) {
                std::printf("ERR empty prompt tokens\n");
                std::fflush(stdout);
                continue;
            }

            std::vector<int32_t> out_toks;
            Nb43GenStats st{};
            std::string err;
            bool first_emitted = false;
            const bool ok = eng.generate(prompt, max_new, temp, top_p, top_k, use_spec, out_toks, st, err,
                                         [&](int32_t id) {
                                             if (!first_emitted) {
                                                 first_emitted = true;
                                                 std::printf("PP %d %d\n", (int) prompt.size(), (int) prompt.size());
                                             }
                                             std::printf("T %d\n", id);
                                             std::fflush(stdout);
                                         });
            if (!ok) {
                std::printf("ERR %s\n", err.c_str());
            } else {
                std::printf("DONE gen=%d prompt=%d pp_ms=%.2f pp_tps=%.2f dec_ms=%.2f dec_tps=%.2f accept=%.3f steps=%d draft_ms=%.2f verify_ms=%.2f inject_ms=%.2f\n",
                            st.gen_tokens, st.prompt_tokens, st.prefill_ms, st.prefill_tps(),
                            st.decode_ms, st.decode_tps(), st.accept_len(),
                            st.verify_steps, st.draft_ms, st.verify_ms, st.inject_ms);
            }
            std::fflush(stdout);
        } else {
            std::printf("ERR unknown command\n");
            std::fflush(stdout);
        }
    }
    return 0;
}

void print_usage() {
    std::printf(
        "maya-nb43 - Nanbeige4.3-3B Looped Transformer CUDA engine for Project Maya\n"
        "Usage:\n"
        "  maya-nb43 --mma-test [--dev 0]\n"
        "  maya-nb43 --bw-test [--dev 0]\n"
        "  maya-nb43 --model <model.gguf> [options]\n"
        "Options:\n"
        "  --draft <dflash2.gguf>   Enable native CUDA DFlash2 speculative decoding\n"
        "  --ctx <N>                Max context length (default 4096)\n"
        "  --kv <f16|q8_0>          KV cache precision (default f16)\n"
        "  --dev <id>               CUDA device index (default 0)\n"
        "  --no-graph               Disable CUDA Graph capture\n"
        "  --no-mma                 Disable sm_80+/sm_120a Tensor Core MMA on multi-col GEMV\n"
        "  --no-bw                  Disable sm_80+/sm_120a Blackwell kernels (use glmf::mv + cuBLAS)\n"
        "  --no-cublas              Disable Tensor Core prefill GEMM\n"
        "  --prefill-chunk <N>      Prefill chunk size (default 128)\n"
        "  --dflash-pmin <F>        DFlash2 selector min confidence (default 0.0)\n"
        "  --dflash-nmax <N>        DFlash2 max draft tokens per step (default 7)\n"
        "  --vram-reserve <MiB>     NVML free VRAM safety reserve (default 384)\n"
        "Modes:\n"
        "  --bench                  Run PP/TG throughput benchmark (--pp 512,2048 --tg 128 --reps 3)\n"
        "  --parity                 Dump top-10 logits and greedy tokens for llama.cpp parity check\n"
        "  --generate               Generate text from --prompt or --tokens (--gen 256 --temp 0)\n"
        "  --serve                  Run Maya stdin/stdout serve protocol\n"
        "  --tokens <csv>           Exact token IDs (e.g. 166100,123,456)\n"
        "  --prompt <text>          Raw prompt text (encoded via GGUF tokenizer)\n"
        "  --gen <N>                Tokens to generate (default 128)\n"
        "  --temp <F>               Sampling temperature (default 0.0 = greedy)\n"
        "  --no-spec                Force plain decode even when --draft is loaded\n");
}

}  // namespace

int main(int argc, char** argv) {
    Nb43Options opt;
    opt.max_ctx = 4096;

    std::string model_path;
    std::string prompt_text;
    std::string tokens_csv;
    std::string pp_csv = "512,2048";
    std::string tg_csv = "128";
    bool mma_test = false;
    bool bw_test = false;
    bool mode_bench = false;
    bool mode_parity = false;
    bool mode_profile = false;
    bool mode_serve = false;
    bool force_no_spec = false;
    int n_gen = 128;
    int reps = 3;
    float temp = 0.0f;
    float top_p = 0.95f;
    int top_k = 40;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "maya-nb43: missing argument after %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else if (a == "--mma-test") mma_test = true;
        else if (a == "--bw-test") bw_test = true;
        else if (a == "--no-bw") opt.use_bw_kernels = false;
        else if (a == "--model" || a == "-m") model_path = need(a.c_str());
        else if (a == "--draft" || a == "-md") opt.dflash_path = need(a.c_str());
        else if (a == "--ctx" || a == "-c") opt.max_ctx = std::atoi(need(a.c_str()).c_str());
        else if (a == "--dev") opt.dev = std::atoi(need(a.c_str()).c_str());
        else if (a == "--kv") {
            const std::string kv = need("--kv");
            if (kv == "f16" || kv == "fp16") opt.kv_mode = KvMode::F16;
            else if (kv == "q8_0" || kv == "q8" || kv == "int8") opt.kv_mode = KvMode::Q8_0;
            else { std::fprintf(stderr, "maya-nb43: unknown --kv %s\n", kv.c_str()); return 2; }
        }
        else if (a == "--no-graph") opt.use_graph = false;
        else if (a == "--no-mma") opt.use_mma = false;
        else if (a == "--no-cublas") opt.use_cublas_prefill = false;
        else if (a == "--prefill-chunk") opt.prefill_chunk = std::atoi(need(a.c_str()).c_str());
        else if (a == "--dflash-pmin") opt.dflash_pmin = (float) std::atof(need(a.c_str()).c_str());
        else if (a == "--dflash-nmax") opt.dflash_nmax = std::atoi(need(a.c_str()).c_str());
        else if (a == "--vram-reserve") opt.vram_reserve_mib = std::atoi(need(a.c_str()).c_str());
        else if (a == "--bench") mode_bench = true;
        else if (a == "--parity") mode_parity = true;
        else if (a == "--profile") mode_profile = true;
        else if (a == "--generate") {}
        else if (a == "--serve") mode_serve = true;
        else if (a == "--no-spec") force_no_spec = true;
        else if (a == "--tokens") tokens_csv = need(a.c_str());
        else if (a == "--prompt" || a == "-p") prompt_text = need(a.c_str());
        else if (a == "--gen" || a == "-n") n_gen = std::atoi(need(a.c_str()).c_str());
        else if (a == "--pp") pp_csv = need(a.c_str());
        else if (a == "--tg") tg_csv = need(a.c_str());
        else if (a == "--reps" || a == "-r") reps = std::atoi(need(a.c_str()).c_str());
        else if (a == "--temp") temp = (float) std::atof(need(a.c_str()).c_str());
        else if (a == "--top-p") top_p = (float) std::atof(need(a.c_str()).c_str());
        else if (a == "--top-k") top_k = std::atoi(need(a.c_str()).c_str());
        else {
            std::fprintf(stderr, "maya-nb43: unknown option %s\n", a.c_str());
            return 2;
        }
    }

    if (mma_test) return run_mma_test(opt.dev);
    if (bw_test) return run_bw_test(opt.dev);

    if (model_path.empty()) {
        print_usage();
        return 2;
    }

    Nb43Engine eng;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (!eng.load(model_path, opt, err)) {
        std::fprintf(stderr, "maya-nb43 load failed: %s\n", err.c_str());
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (!mode_serve) {
        std::fprintf(stderr,
                     "maya-nb43: %s | loaded in %.0f ms | weights=%.1f MiB kv=%.1f MiB (%s) scratch=%.1f MiB dflash=%.1f MiB | graph=%d mma=%d cublas=%d\n",
                     gpu_banner(opt.dev).c_str(), load_ms,
                     (double) eng.weight_bytes() / (1024.0 * 1024.0),
                     (double) eng.kv_bytes() / (1024.0 * 1024.0),
                     opt.kv_mode == KvMode::Q8_0 ? "q8_0" : "f16",
                     (double) eng.scratch_bytes() / (1024.0 * 1024.0),
                     (double) eng.dflash_bytes() / (1024.0 * 1024.0),
                     opt.use_graph ? 1 : 0, opt.use_mma ? 1 : 0, eng.has_cublas() ? 1 : 0);
    }

    if (mode_serve) return run_serve_loop(eng);
    if (mode_profile) {
        if (!eng.profile_breakdown(err)) {
            std::fprintf(stderr, "profile_breakdown failed: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }

    auto get_prompt_tokens = [&]() -> std::vector<int32_t> {
        if (!tokens_csv.empty()) return parse_csv_ints(tokens_csv);
        if (!prompt_text.empty()) return eng.tok().encode(prompt_text, true);
        return eng.tok().encode("Write a Python function to compute the nth Fibonacci number using dynamic programming.", true);
    };

    if (mode_parity) {
        const std::vector<int32_t> prompt = get_prompt_tokens();
        std::printf("PARITY prompt_len=%d tokens=", (int) prompt.size());
        for (size_t i = 0; i < prompt.size(); ++i) std::printf("%s%d", i ? "," : "", prompt[i]);
        std::printf("\n");

        std::vector<int32_t> gen_plain;
        std::vector<std::pair<int32_t, float>> top10;
        if (!eng.parity_probe(prompt, n_gen, gen_plain, top10, err)) {
            std::fprintf(stderr, "parity_probe failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("TOP10_FIRST:\n");
        for (size_t i = 0; i < top10.size(); ++i) {
            std::printf("  %2zu: id=%-6d logit=%+.6f piece=%s\n",
                        i, top10[i].first, top10[i].second, eng.tok().decode_token(top10[i].first).c_str());
        }
        std::printf("PLAIN_IDS: ");
        for (size_t i = 0; i < gen_plain.size(); ++i) std::printf("%s%d", i ? "," : "", gen_plain[i]);
        std::printf("\nPLAIN_TEXT: %s\n", eng.tok().decode(gen_plain).c_str());

        if (eng.has_dflash() && !force_no_spec) {
            std::vector<int32_t> gen_spec;
            Nb43GenStats st{};
            if (!eng.generate(prompt, n_gen, 0.0f, 1.0f, 0, true, gen_spec, st, err)) {
                std::fprintf(stderr, "spec generate failed: %s\n", err.c_str());
                return 1;
            }
            std::printf("SPEC_IDS:  ");
            for (size_t i = 0; i < gen_spec.size(); ++i) std::printf("%s%d", i ? "," : "", gen_spec[i]);
            std::printf("\n");
            const bool match = (gen_plain == gen_spec);
            int first_diff = -1;
            const size_t lim = std::min(gen_plain.size(), gen_spec.size());
            for (size_t i = 0; i < lim; ++i) {
                if (gen_plain[i] != gen_spec[i]) { first_diff = (int) i; break; }
            }
            std::printf("SPEC_VS_PLAIN: %s (first_diff=%d, plain_len=%zu, spec_len=%zu, accept=%.3f, dec_tps=%.2f)\n",
                        match ? "EXACT_MATCH" : "MISMATCH", first_diff, gen_plain.size(), gen_spec.size(),
                        st.accept_len(), st.decode_tps());
            if (!match) return 1;
        }
        return 0;
    }

    if (mode_bench) {
        const std::vector<int32_t> pps = parse_csv_ints(pp_csv);
        const std::vector<int32_t> tgs = parse_csv_ints(tg_csv);

        // Warmup (captures CUDA graphs and populates cuBLAS plans)
        {
            std::vector<int32_t> warm_p(64, 1000);
            warm_p[0] = eng.cfg().bos_id;
            std::vector<int32_t> warm_out;
            Nb43GenStats wst{};
            if (!eng.generate(warm_p, 16, 0.0f, 1.0f, 0, eng.has_dflash() && !force_no_spec, warm_out, wst, err)) {
                std::fprintf(stderr, "bench warmup failed: %s\n", err.c_str());
                return 1;
            }
        }

        // Prefill benchmarks
        for (int pp : pps) {
            if (pp <= 0 || pp + 4 > opt.max_ctx) continue;
            std::vector<int32_t> prompt((size_t) pp);
            prompt[0] = eng.cfg().bos_id;
            for (int i = 1; i < pp; ++i) prompt[(size_t) i] = 500 + (i * 131) % 30000;
            double sum_tps = 0.0, sum_ms = 0.0;
            for (int r = 0; r < reps; ++r) {
                eng.reset_kv();
                int32_t nxt = 0;
                double ms = 0.0;
                if (!eng.prefill(prompt, nxt, nullptr, &ms, err)) {
                    std::fprintf(stderr, "bench pp%d failed: %s\n", pp, err.c_str());
                    return 1;
                }
                sum_ms += ms;
                sum_tps += (double) pp * 1000.0 / ms;
            }
            std::printf("BENCH pp%-4d | kv=%-4s | avg=%.2f ms | %.2f tok/s (reps=%d)\n",
                        pp, opt.kv_mode == KvMode::Q8_0 ? "q8_0" : "f16",
                        sum_ms / reps, sum_tps / reps, reps);
        }

        // Decode benchmarks (plain and optionally DFlash2)
        const std::vector<int32_t> dec_prompt = get_prompt_tokens();
        for (int tg : tgs) {
            if (tg <= 0) continue;
            // Plain decode
            {
                double sum_tps = 0.0, sum_ms = 0.0;
                int last_n = 0;
                for (int r = 0; r < reps; ++r) {
                    std::vector<int32_t> out;
                    Nb43GenStats st{};
                    if (!eng.generate(dec_prompt, tg, 0.0f, 1.0f, 0, false, out, st, err)) {
                        std::fprintf(stderr, "bench plain tg%d failed: %s\n", tg, err.c_str());
                        return 1;
                    }
                    sum_ms += st.decode_ms;
                    sum_tps += st.decode_tps();
                    last_n = st.gen_tokens;
                }
                std::printf("BENCH tg%-4d plain  | kv=%-4s | gen=%-3d | avg=%.2f ms | %.2f tok/s (reps=%d)\n",
                            tg, opt.kv_mode == KvMode::Q8_0 ? "q8_0" : "f16", last_n,
                            sum_ms / reps, sum_tps / reps, reps);
            }
            // DFlash2 speculative decode
            if (eng.has_dflash() && !force_no_spec) {
                double sum_tps = 0.0, sum_ms = 0.0, sum_acc = 0.0;
                double sum_d = 0.0, sum_v = 0.0, sum_i = 0.0;
                int last_n = 0, last_steps = 0;
                for (int r = 0; r < reps; ++r) {
                    std::vector<int32_t> out;
                    Nb43GenStats st{};
                    if (!eng.generate(dec_prompt, tg, 0.0f, 1.0f, 0, true, out, st, err)) {
                        std::fprintf(stderr, "bench dflash2 tg%d failed: %s\n", tg, err.c_str());
                        return 1;
                    }
                    sum_ms += st.decode_ms;
                    sum_tps += st.decode_tps();
                    sum_acc += st.accept_len();
                    sum_d += st.draft_ms;
                    sum_v += st.verify_ms;
                    sum_i += st.inject_ms;
                    last_n = st.gen_tokens;
                    last_steps = st.verify_steps;
                }
                std::printf("BENCH tg%-4d dflash | kv=%-4s | gen=%-3d | avg=%.2f ms | %.2f tok/s | accept=%.3f (steps=%d, draft=%.1fms verify=%.1fms inject=%.1fms)\n",
                            tg, opt.kv_mode == KvMode::Q8_0 ? "q8_0" : "f16", last_n,
                            sum_ms / reps, sum_tps / reps, sum_acc / reps, last_steps,
                            sum_d / reps, sum_v / reps, sum_i / reps);
            }
        }
        return 0;
    }

    // Default or --generate
    {
        const std::vector<int32_t> prompt = get_prompt_tokens();
        std::vector<int32_t> out;
        Nb43GenStats st{};
        const bool use_spec = eng.has_dflash() && !force_no_spec && (temp <= 0.0f);
        if (!eng.generate(prompt, n_gen, temp, top_p, top_k, use_spec, out, st, err)) {
            std::fprintf(stderr, "generate failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("%s\n", eng.tok().decode(out).c_str());
        std::fprintf(stderr,
                     "maya-nb43 stats: prompt=%d (%.1f ms, %.1f tok/s) | gen=%d (%.1f ms, %.2f tok/s) | spec=%d accept=%.3f (steps=%d, draft=%.1fms verify=%.1fms inject=%.1fms)\n",
                     st.prompt_tokens, st.prefill_ms, st.prefill_tps(),
                     st.gen_tokens, st.decode_ms, st.decode_tps(),
                     use_spec ? 1 : 0, st.accept_len(), st.verify_steps,
                     st.draft_ms, st.verify_ms, st.inject_ms);
    }
    return 0;
}
