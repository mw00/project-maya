// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
//
// Live CUDA test for H31 (#2166 per-device swap event fence & #2167 first-fault CUDA error latch).

#include "gpu/q4g_ctx.h"
#include "q4_dev.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/v1244_guards.h"

#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_h31_v1244 FAIL: " + msg);
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::cout << "SKIP q4_test_h31_v1244: no GPU backend\n";
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::cout << "SKIP q4_test_h31_v1244: 0 GPUs\n";
            return 77;
        }

        // #2167: First-fault latch preserves initial error and ignores subsequent clobbering faults.
        q4g_clear_first_fault();
        require(q4g_first_fault_message().empty(), "cleared first-fault must be empty");
        q4g_record_first_fault("cudaMalloc(root)", 2, "out of memory");
        q4g_record_first_fault("cudaFree(secondary)", 1, "invalid argument");
        const std::string ff = q4g_first_fault_message();
        require(ff.find("cudaMalloc(root)") != std::string::npos &&
                    ff.find("cudaFree(secondary)") == std::string::npos,
                "first-fault latch must keep the first error only: " + ff);
        q4g_clear_first_fault();

        // #2166: Live PerDeviceSwapFence across compute <-> copy queues on real CUDA device.
        q4::gpu_backend_options opt{};
        opt.devices = {0};
        auto ops = q4::open_backend(gpu_ops, opt);

        maya::exec::v1244::PerDeviceSwapFence fence(1);
        constexpr size_t bytes = 16384u;
        uint8_t *h_src = static_cast<uint8_t *>(ops->alloc(0, bytes, q4_mem::host_pinned));
        uint8_t *h_dst = static_cast<uint8_t *>(ops->alloc(0, bytes, q4_mem::host_pinned));
        uint8_t *d_slot = static_cast<uint8_t *>(ops->alloc(0, bytes, q4_mem::device));
        try {
            const q4_launch q_copy{0, q4_queue_copy};
            const q4_launch q_comp{0, q4_queue_compute};
            for (int r = 0; r < 16; ++r) {
                std::memset(h_src, 0x10 + r, bytes);
                std::memset(h_dst, 0, bytes);
                fence.begin_swap(*ops, 0);
                ops->copy(q_copy, d_slot, h_src, bytes);
                fence.end_swap(*ops, 0);
                ops->copy(q_comp, h_dst, d_slot, bytes);
                ops->sync(q_comp);
                require(std::memcmp(h_src, h_dst, bytes) == 0, "per-device swap fence data mismatch");
            }
            require(fence.fence_count() == 16u, "expected 16 recorded swap fences");
        } catch (...) {
            ops->release(0, d_slot, q4_mem::device);
            ops->release(0, h_dst, q4_mem::host_pinned);
            ops->release(0, h_src, q4_mem::host_pinned);
            throw;
        }
        ops->release(0, d_slot, q4_mem::device);
        ops->release(0, h_dst, q4_mem::host_pinned);
        ops->release(0, h_src, q4_mem::host_pinned);
        std::cout << "  PASS  #2167 first-fault CUDA latch & #2166 live PerDeviceSwapFence (16 rounds)\n";
        std::cout << "=== H31 CUDA Result: ALL PASS ===\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
