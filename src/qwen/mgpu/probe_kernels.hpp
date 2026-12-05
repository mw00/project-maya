// src/mgpu/probe_kernels.hpp - host launchers of the probe's three kernels (probe_kernels.cu), so probe.cpp stays a plain C++ file.
#pragma once

#include "rt.hpp"

#include <cstddef>
#include <cstdint>

namespace maya::qwen::mgpu::detail {

// a kernel reading `bytes` of (mapped host) memory and keeping a sum, so the loads are not removed
bool launch_read_mapped(const void* ptr, size_t bytes, float* sink, int blocks, cudaStream_t s);
// a kernel writing `bytes` of (mapped host) memory
bool launch_write_mapped(void* ptr, size_t bytes, int blocks, cudaStream_t s);
// One side of a flag ping-pong through mapped host memory.  The starter writes `k` to out_flag and waits for in_flag == k; the responder waits
// for in_flag == k and answers by writing k to out_flag; k = 1..iters.  Each wait gives up after spin_limit reads: status[0] = 1 then.
bool launch_pingpong(volatile uint32_t* out_flag, volatile uint32_t* in_flag, uint32_t iters, int starter, uint32_t spin_limit, uint32_t* status, cudaStream_t s);

}  // namespace strata::mgpu::detail
