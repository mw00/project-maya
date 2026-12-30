// CUDA runtime regression test for NemoChonk multi-pass prefill staging ring
// wrapping, cross-layer bank reuse, stage_th + copy_h2d_stream <-> stream 0
// synchronization, and T=4096 pair/bank bounds under compute-sanitizer (#2277).
#include "nc_prefill_stage_guard.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <thread>
#include <vector>

#define CUDA_CHECK(call)                                                                            \
    do {                                                                                            \
        cudaError_t err__ = (call);                                                                 \
        if (err__ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA FAIL (%s:%d): %s -> %s\n",                                   \
                         __FILE__, __LINE__, #call, cudaGetErrorString(err__));                     \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

__global__ void verify_staged_bank_kernel(const uint8_t * __restrict__ stage_up,
                                          const uint8_t * __restrict__ stage_dn,
                                          const int32_t * __restrict__ stage_meta,
                                          const int32_t * __restrict__ sorted_pairs,
                                          int bc, uint64_t up_stride, uint64_t dn_stride,
                                          int k_off_pos, int k_nuniq_pos,
                                          uint64_t * __restrict__ out_sum) {
    const int e = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (e >= stage_meta[k_nuniq_pos] || e >= bc) { return; }
    const int eid = stage_meta[e];
    const int p0  = stage_meta[k_off_pos + e];
    const int p1  = stage_meta[k_off_pos + e + 1];
    const uint8_t * up = stage_up + (uint64_t) eid * up_stride;
    const uint8_t * dn = stage_dn + (uint64_t) eid * dn_stride;

    uint64_t acc = 0;
    // Sample head, middle, and exact last bytes of both up and dn bank slices.
    if (tid == 0) {
        acc += (uint64_t) up[0] + (uint64_t) up[up_stride / 2] + (uint64_t) up[up_stride - 1];
        acc += (uint64_t) dn[0] + (uint64_t) dn[dn_stride / 2] + (uint64_t) dn[dn_stride - 1];
    }
    for (int p = p0 + tid; p < p1; p += blockDim.x) {
        acc += (uint64_t) (uint32_t) sorted_pairs[p];
    }
    if (acc != 0) {
        atomicAdd(reinterpret_cast<unsigned long long *>(out_sum), (unsigned long long) acc);
    }
}

__global__ void accumulate_routed_kernel(float * __restrict__ dst, const float * __restrict__ src, int n) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i < n) { dst[i] += src[i]; }
}

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("nc_test_prefill_stage_cuda: SKIP (no CUDA device)\n");
        return 0;
    }
    CUDA_CHECK(cudaSetDevice(0));

    // Exercise Nano 95B MXFP4 expert strides (L=1024, Fx=2688) with T=4096, k=6,
    // n_banks=2, kStageBatch=8, n_stage_u=48 (3 full ring wraps per layer) across
    // 4 consecutive layers without intervening full device syncs.
    constexpr int T = 4096;
    constexpr int K = 6;
    constexpr int L = 1024;
    constexpr int n_pairs = T * K;
    constexpr int n_banks = 2;
    constexpr int kStageBatch = nc::kPrefillStageBatch;
    constexpr int n_stage_u = 48;
    constexpr int n_layers = 4;
    constexpr int kOffPos = kStageBatch;
    constexpr int kNuniqPos = 2 * kStageBatch + 1;
    constexpr size_t kMetaInts = (size_t) (2 * kStageBatch + 2);
    constexpr uint64_t up_stride = (1024ull / 32ull) * 17ull * 2688ull;
    constexpr uint64_t dn_stride = (2688ull / 32ull) * 17ull * 1024ull;
    constexpr uint64_t bank_up_b = (uint64_t) kStageBatch * up_stride;
    constexpr uint64_t bank_dn_b = (uint64_t) kStageBatch * dn_stride;

    cudaStream_t copy_h2d_stream = nullptr;
    cudaEvent_t ev_moe_start = nullptr;
    cudaEvent_t ev_vram_meta = nullptr;
    cudaEvent_t ev_h2d_done = nullptr;
    cudaEvent_t ev_layer_done = nullptr;
    cudaEvent_t ev_stage_h2d[n_banks] = {};
    cudaEvent_t ev_stage_done[n_banks] = {};
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_h2d_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_start, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_vram_meta, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_h2d_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_layer_done, cudaEventDisableTiming));

    uint8_t * stage_up_d[n_banks] = {};
    uint8_t * stage_dn_d[n_banks] = {};
    int32_t * stage_meta_d[n_banks] = {};
    uint8_t * h_stage_up[n_banks] = {};
    uint8_t * h_stage_dn[n_banks] = {};
    int32_t * h_stage_meta[n_banks] = {};

    for (int b = 0; b < n_banks; ++b) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_h2d[b], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_stage_done[b], cudaEventDisableTiming));
        CUDA_CHECK(cudaMalloc(&stage_up_d[b], (size_t) bank_up_b));
        CUDA_CHECK(cudaMalloc(&stage_dn_d[b], (size_t) bank_dn_b));
        CUDA_CHECK(cudaMalloc(&stage_meta_d[b], 32u * sizeof(int32_t)));
        CUDA_CHECK(cudaHostAlloc(&h_stage_up[b], (size_t) bank_up_b, cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_stage_dn[b], (size_t) bank_dn_b, cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&h_stage_meta[b], 32u * sizeof(int32_t), cudaHostAllocPortable));
    }

    int32_t * d_sorted_pairs = nullptr;
    int32_t * h_stage_pairs = nullptr;
    float * d_routed = nullptr;
    float * d_routed_norm = nullptr;
    float * h_moe_routed = nullptr;
    uint64_t * d_sum = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sorted_pairs, (size_t) n_pairs * sizeof(int32_t)));
    CUDA_CHECK(cudaHostAlloc(&h_stage_pairs, (size_t) n_pairs * sizeof(int32_t), cudaHostAllocPortable));
    CUDA_CHECK(cudaMalloc(&d_routed, (size_t) T * (size_t) L * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_routed_norm, (size_t) T * (size_t) L * sizeof(float)));
    CUDA_CHECK(cudaHostAlloc(&h_moe_routed, (size_t) T * (size_t) L * sizeof(float), cudaHostAllocPortable));
    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(d_routed, 0, (size_t) T * (size_t) L * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(uint64_t)));

    for (int i = 0; i < T * L; ++i) { h_moe_routed[i] = 1.0f; }

    nc::PrefillStageRingState ring{};
    cudaStream_t st = 0;
    uint64_t expected_sum = 0;

    for (int il = 0; il < n_layers; ++il) {
        // Partition all 24,576 pairs across 48 staged experts (512 pairs each).
        const int pairs_per_exp = n_pairs / n_stage_u;
        std::vector<int32_t> stage_off(n_stage_u + 1, 0);
        for (int e = 0; e < n_stage_u; ++e) {
            stage_off[e + 1] = (e + 1) * pairs_per_exp;
        }
        for (int p = 0; p < n_pairs; ++p) {
            h_stage_pairs[p] = (p + il * 17) & 0x7fff;
            expected_sum += (uint64_t) (uint32_t) h_stage_pairs[p];
        }

        // Wait for prior layer's async H2D on copy_h2d_stream before overwriting h_stage_pairs / h_moe_routed,
        // and fence copy_h2d_stream on ev_layer_done so d_sorted_pairs is not overwritten while prior
        // layer's kernels on st are still reading it (mirroring ev_d2h[0] -> ev_ids in nc_gpu_backend.cu).
        if (il > 0) {
            CUDA_CHECK(cudaEventSynchronize(ev_h2d_done));
            CUDA_CHECK(cudaStreamWaitEvent(copy_h2d_stream, ev_layer_done, 0));
        }
        CUDA_CHECK(cudaEventRecord(ev_moe_start, st));
        CUDA_CHECK(cudaMemcpyAsync(d_sorted_pairs, h_stage_pairs, (size_t) n_pairs * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, copy_h2d_stream));
        CUDA_CHECK(cudaEventRecord(ev_vram_meta, copy_h2d_stream));
        CUDA_CHECK(cudaStreamWaitEvent(st, ev_vram_meta, 0));

        auto enqueue_batch = [&](int b) {
            const int bc = (n_stage_u - b < kStageBatch) ? (n_stage_u - b) : kStageBatch;
            const int bank = (b / kStageBatch) % n_banks;
            if (!nc::stage_batch_bounds_ok(bank, n_banks, bc, kStageBatch,
                                           up_stride, dn_stride, bank_up_b, bank_dn_b,
                                           kMetaInts, 32u, 0, n_pairs, (size_t) n_pairs)) {
                std::fprintf(stderr, "FAIL: stage_batch_bounds_ok returned false\n");
                std::exit(1);
            }
            const bool wrapped = (b >= n_banks * kStageBatch);
            const bool need_bank_wait = wrapped || ring.needs_wait(bank);
            if (need_bank_wait) {
                (void) cudaStreamQuery(st);
                CUDA_CHECK(cudaEventSynchronize(ev_stage_h2d[bank]));
            }
            for (int i = 0; i < bc; ++i) {
                const uint8_t tag_u = (uint8_t) ((il * 53 + b + i + 1) & 0xff);
                const uint8_t tag_d = (uint8_t) ((il * 97 + b + i + 3) & 0xff);
                uint8_t * dst_u = h_stage_up[bank] + (uint64_t) i * up_stride;
                uint8_t * dst_d = h_stage_dn[bank] + (uint64_t) i * dn_stride;
                dst_u[0] = dst_u[up_stride / 2] = dst_u[up_stride - 1] = tag_u;
                dst_d[0] = dst_d[dn_stride / 2] = dst_d[dn_stride - 1] = tag_d;
                expected_sum += 3ull * (uint64_t) tag_u + 3ull * (uint64_t) tag_d;
            }
            const int base_p = stage_off[(size_t) b];
            for (int i = 0; i < bc; ++i) { h_stage_meta[bank][i] = i; }
            for (int i = 0; i <= bc; ++i) { h_stage_meta[bank][kOffPos + i] = stage_off[(size_t) (b + i)] - base_p; }
            h_stage_meta[bank][kNuniqPos] = bc;

            if (need_bank_wait) {
                CUDA_CHECK(cudaStreamWaitEvent(copy_h2d_stream, ev_stage_done[bank], 0));
            }
            CUDA_CHECK(cudaMemcpyAsync(stage_up_d[bank], h_stage_up[bank], (size_t) bc * (size_t) up_stride,
                                       cudaMemcpyHostToDevice, copy_h2d_stream));
            CUDA_CHECK(cudaMemcpyAsync(stage_dn_d[bank], h_stage_dn[bank], (size_t) bc * (size_t) dn_stride,
                                       cudaMemcpyHostToDevice, copy_h2d_stream));
            CUDA_CHECK(cudaMemcpyAsync(stage_meta_d[bank], h_stage_meta[bank], kMetaInts * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, copy_h2d_stream));
            CUDA_CHECK(cudaEventRecord(ev_stage_h2d[bank], copy_h2d_stream));
            (void) cudaStreamQuery(copy_h2d_stream);

            CUDA_CHECK(cudaStreamWaitEvent(st, ev_stage_h2d[bank], 0));
            verify_staged_bank_kernel<<<(unsigned) bc, 128, 0, st>>>(
                stage_up_d[bank], stage_dn_d[bank], stage_meta_d[bank],
                d_sorted_pairs + base_p, bc, up_stride, dn_stride, kOffPos, kNuniqPos, d_sum);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(ev_stage_done[bank], st));
            (void) cudaStreamQuery(st);
            ring.mark_enqueued(bank);
        };

        // Enqueue bank 0 on main thread, feed remaining wrapped batches on stage_th concurrently
        // with host CPU work (matching run_moe).
        enqueue_batch(0);
        std::exception_ptr th_err;
        std::thread stage_th([&]() {
            try {
                CUDA_CHECK(cudaSetDevice(0));
                for (int b = kStageBatch; b < n_stage_u; b += kStageBatch) {
                    enqueue_batch(b);
                }
            } catch (...) {
                th_err = std::current_exception();
            }
        });
        // Simulated CPU MoE lane work while stage_th feeds wrapped banks.
        volatile float cpu_sink = 0.0f;
        for (int i = 0; i < 4096; ++i) { cpu_sink += h_moe_routed[i]; }
        (void) cpu_sink;

        stage_th.join();
        if (th_err) { std::rethrow_exception(th_err); }

        CUDA_CHECK(cudaStreamWaitEvent(copy_h2d_stream, ev_moe_start, 0));
        CUDA_CHECK(cudaMemcpyAsync(d_routed_norm, h_moe_routed, (size_t) T * (size_t) L * sizeof(float),
                                   cudaMemcpyHostToDevice, copy_h2d_stream));
        CUDA_CHECK(cudaEventRecord(ev_h2d_done, copy_h2d_stream));
        CUDA_CHECK(cudaStreamWaitEvent(st, ev_h2d_done, 0));
        accumulate_routed_kernel<<<(unsigned) ((T * L + 255) / 256), 256, 0, st>>>(d_routed, d_routed_norm, T * L);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_layer_done, st));
    }

    CUDA_CHECK(cudaStreamSynchronize(copy_h2d_stream));
    CUDA_CHECK(cudaStreamSynchronize(st));
    ring.reset_all();

    uint64_t got_sum = 0;
    float got_routed0 = 0.0f;
    float got_routed_last = 0.0f;
    CUDA_CHECK(cudaMemcpy(&got_sum, d_sum, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_routed0, d_routed, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_routed_last, d_routed + (size_t) T * (size_t) L - 1u, sizeof(float), cudaMemcpyDeviceToHost));

    for (int b = 0; b < n_banks; ++b) {
        cudaFree(stage_up_d[b]);
        cudaFree(stage_dn_d[b]);
        cudaFree(stage_meta_d[b]);
        cudaFreeHost(h_stage_up[b]);
        cudaFreeHost(h_stage_dn[b]);
        cudaFreeHost(h_stage_meta[b]);
        cudaEventDestroy(ev_stage_h2d[b]);
        cudaEventDestroy(ev_stage_done[b]);
    }
    cudaFree(d_sorted_pairs);
    cudaFreeHost(h_stage_pairs);
    cudaFree(d_routed);
    cudaFree(d_routed_norm);
    cudaFreeHost(h_moe_routed);
    cudaFree(d_sum);
    cudaEventDestroy(ev_moe_start);
    cudaEventDestroy(ev_vram_meta);
    cudaEventDestroy(ev_h2d_done);
    cudaEventDestroy(ev_layer_done);
    cudaStreamDestroy(copy_h2d_stream);

    if (got_sum != expected_sum) {
        std::fprintf(stderr, "FAIL: checksum mismatch got=%llu expected=%llu\n",
                     (unsigned long long) got_sum, (unsigned long long) expected_sum);
        return 1;
    }
    if (got_routed0 != (float) n_layers || got_routed_last != (float) n_layers) {
        std::fprintf(stderr, "FAIL: routed accumulation mismatch got=(%.1f, %.1f) expected=%.1f\n",
                     got_routed0, got_routed_last, (float) n_layers);
        return 1;
    }

    std::printf("nc_test_prefill_stage_cuda: PASS (layers=%d, T=%d, n_stage_u=%d, n_banks=%d, sum=%llu)\n",
                n_layers, T, n_stage_u, n_banks, (unsigned long long) got_sum);
    return 0;
}
