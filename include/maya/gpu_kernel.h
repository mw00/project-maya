#pragma once
// The two places where a CUDA-shaped kernel source cannot be mapped by a forced-in compat header alone: a block's
// shared array and the launch.  CUDA and HIP spell them natively (the macros expand to exactly what the sources had);
// the Intel build (MAYA_ENABLE_SYCL, include/maya/sycl_compat) turns them into work-group local memory and a
// parallel_for on the stream's queue.  Everything else in a kernel (threadIdx, blockIdx, __syncthreads, __shfl_*,
// __device__ helpers) stays as written.
//
//     MAYA_SHARED(float, sh, kBlk);                                   // was: __shared__ float sh[kBlk];
//     MAYA_SHARED2(float, sc, 3, kMax);                               // was: __shared__ float sc[3][kMax];  (3, 4 alike)
//     MAYA_SHARED_VAR(int, n);                                        // was: __shared__ int n;
//     MAYA_SHARED_DYN(float, v);                                      // was: extern __shared__ float v[];
//     MAYA_LAUNCH(rows, kBlk, s, rms_impl_kernel<true, true>)(x, w);  // was: rms_impl_kernel<true, true><<<rows, kBlk, 0, s>>>(x, w);
//     MAYA_LAUNCH_DYN(rows, kBlk, bytes, s, k)(x, w);                 // was: k<<<rows, kBlk, bytes, s>>>(x, w);
//     MAYA_LAUNCH0(rows, kBlk, k)(x, w);                              // was: k<<<rows, kBlk>>>(x, w);
//     MAYA_LAUNCH_DYN_SEL(g, kBlk, bytes, s, sub32, k<W, R)(x, w);    // was: (sub32 ? k<W, R, true> : k<W, R, false>)<<<g, kBlk, bytes, s>>>(x, w);
//
// MAYA_GPU_PORTABLE: the builds whose kernels take the plain C++ forms (AMD and Intel: no PTX, no NVIDIA tensor-core
// instructions).  What is AMD's alone (its matrix cores, its memory scopes) stays under MAYA_USE_HIP.
//
// (the kernel goes last in the launches so that its template commas need no brackets)
#if defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
#define MAYA_GPU_PORTABLE 1
#endif
#if defined(MAYA_USE_SYCL)
#include "maya/sycl_compat/cuda_runtime.h"
#else
#define MAYA_SHARED(type, name, count) __shared__ type name[count]
#define MAYA_SHARED2(type, name, a, b) __shared__ type name[a][b]
#define MAYA_SHARED3(type, name, a, b, c) __shared__ type name[a][b][c]
#define MAYA_SHARED4(type, name, a, b, c, d) __shared__ type name[a][b][c][d]
#define MAYA_SHARED_VAR(type, name) __shared__ type name
#define MAYA_SHARED_DYN(type, name) extern __shared__ type name[]
#define MAYA_LAUNCH(grid, block, stream, ...) __VA_ARGS__<<<grid, block, 0, stream>>>
#define MAYA_LAUNCH_DYN(grid, block, shared_bytes, stream, ...) __VA_ARGS__<<<grid, block, shared_bytes, stream>>>
#define MAYA_LAUNCH0(grid, block, ...) __VA_ARGS__<<<grid, block>>>
#define MAYA_LAUNCH_DYN_SEL(grid, block, shared_bytes, stream, last, ...)                                                 (last ? __VA_ARGS__, true> : __VA_ARGS__, false>)<<<grid, block, shared_bytes, stream>>>
#endif
