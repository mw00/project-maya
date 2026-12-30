// tests/hy4_attn_fp8_kernels_test.cu - memcheck & bounds regression test for Hy4 FP8 attention
// kernels (kv_deq_fp8_k_vt, f16_to_fp8_e4m3_tensor, attn_softmax_f16_to_fp8) across multi-chunk
// ring-wrapped SWA prompt shapes matching #2269 (4778, 6668, 11314 tokens).
#include "hy4_attn_fp8_guard.hpp"
#include "hy4_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace k = hy4::k;

#define CK_TEST(call)                                                                           \
    do {                                                                                        \
        const cudaError_t _e = (call);                                                          \
        if (_e != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(_e));                                               \
            return 1;                                                                           \
        }                                                                                       \
    } while (0)

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("hy4_attn_fp8_kernels_test: SKIP (no CUDA device)\n");
        return 77;
    }

    constexpr int H = 32;
    constexpr int KL = 512;
    constexpr int R = 64;
    constexpr int KR = KL + R;
    constexpr int n_swa = 512;
    constexpr int Tc = 4096;
    constexpr int ring = n_swa + Tc;  // 4608, matching Hy4.1-Flash SWA ring
    constexpr int deq_rows = 8192 + 64;
    constexpr int kSub = 64;
    const size_t rb = k::kv_q8_row_bytes(KL, R);

    uint16_t* d_kv = nullptr;
    uint16_t* d_kbuf = nullptr;
    uint16_t* d_qcat = nullptr;
    uint8_t* d_q8 = nullptr;
    uint16_t* d_sS = nullptr;
    uint8_t* d_sP = nullptr;
    float* d_amax = nullptr;
    float* d_sq = nullptr;
    int* d_pos = nullptr;

    CK_TEST(cudaMalloc(&d_kv, (size_t) ring * rb));
    CK_TEST(cudaMemset(d_kv, 0, (size_t) ring * rb));
    CK_TEST(cudaMalloc(&d_kbuf, (size_t) deq_rows * KR * sizeof(uint16_t)));
    CK_TEST(cudaMemset(d_kbuf, 0, (size_t) deq_rows * KR * sizeof(uint16_t)));
    CK_TEST(cudaMalloc(&d_qcat, (size_t) kSub * H * KR * sizeof(uint16_t)));
    CK_TEST(cudaMemset(d_qcat, 0, (size_t) kSub * H * KR * sizeof(uint16_t)));
    CK_TEST(cudaMalloc(&d_q8, (size_t) kSub * H * KR));
    const size_t max_nk16 = 1040;
    CK_TEST(cudaMalloc(&d_sS, (size_t) kSub * H * max_nk16 * sizeof(uint16_t)));
    CK_TEST(cudaMemset(d_sS, 0, (size_t) kSub * H * max_nk16 * sizeof(uint16_t)));
    CK_TEST(cudaMalloc(&d_sP, (size_t) kSub * H * max_nk16));
    CK_TEST(cudaMalloc(&d_amax, sizeof(float)));
    CK_TEST(cudaMalloc(&d_sq, sizeof(float)));
    CK_TEST(cudaMalloc(&d_pos, (size_t) Tc * sizeof(int)));

    uint8_t* K8 = reinterpret_cast<uint8_t*>(d_kbuf);
    uint8_t* VT8 = K8 + (((size_t) deq_rows * (size_t) KR + 255ull) & ~255ull);

    // Exercise the exact multi-chunk SWA prompt lengths from #2269: 4778, 6668, 11314
    const int prompt_lens[] = {4778, 6668, 11314};
    std::vector<int> h_pos(Tc);
    for (int plen : prompt_lens) {
        for (int p0 = 0; p0 < plen; p0 += Tc) {
            const int T = std::min(Tc, plen - p0);
            for (int t = 0; t < T; ++t) h_pos[(size_t) t] = p0 + t;
            CK_TEST(cudaMemcpy(d_pos, h_pos.data(), (size_t) T * sizeof(int), cudaMemcpyHostToDevice));

            hy4::AttnDeqState dq;
            const int max_rows_hint = std::min(deq_rows, T + n_swa + 32);
            for (int t0 = 0; t0 < T; t0 += kSub) {
                const int ts = std::min(kSub, T - t0);
                const int64_t P0 = (int64_t) p0 + t0;
                const int64_t k1 = P0 + ts;
                const int64_t k0_raw = std::max<int64_t>(0, P0 - n_swa + 1);
                const int64_t k0 = k0_raw & ~15LL;
                const int nkr = (int) (k1 - k0);
                const int nk16 = (nkr + 15) & ~15;

                if (dq.needs_reset(k0, k1, /*want_fp8=*/true, deq_rows)) {
                    const int stride = std::min((int) ((size_t) deq_rows & ~15ull),
                                                (std::max(max_rows_hint, nk16) + 15) & ~15);
                    dq.reset_fp8(k0, stride);
                }
                if (k1 > dq.hi) {
                    const int dst_off = (int) (dq.hi - dq.base);
                    const int n_new = (int) (k1 - dq.hi);
                    const int end_pad = std::min(dq.vt_stride, ((int) (k1 - dq.base) + 15) & ~15);
                    const int n_pad = std::max(n_new, end_pad - dst_off);
                    k::kv_deq_fp8_k_vt(d_kv, ring, KL, R, (int) dq.hi, n_new, n_pad, dst_off, dq.vt_stride, K8, VT8,
                                       2.0f, 0);
                    dq.hi = k1;
                }
                k::f16_to_fp8_e4m3_tensor(d_qcat, ts * H, KR, d_q8, d_amax, d_sq, 0);
                k::attn_softmax_f16_to_fp8(d_sS, nk16, ts, H, nk16, (int) k0, d_pos + t0, n_swa, nullptr, 0, nullptr,
                                           d_sP, nk16, 256.0f, 0, nkr);
            }
        }
    }

    CK_TEST(cudaDeviceSynchronize());
    cudaFree(d_kv);
    cudaFree(d_kbuf);
    cudaFree(d_qcat);
    cudaFree(d_q8);
    cudaFree(d_sS);
    cudaFree(d_sP);
    cudaFree(d_amax);
    cudaFree(d_sq);
    cudaFree(d_pos);

    std::printf("hy4_attn_fp8_kernels_test: PASS\n");
    return 0;
}
