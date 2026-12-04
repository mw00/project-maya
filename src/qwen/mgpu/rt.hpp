// src/mgpu/rt.hpp - the one place the mgpu GPU sources get the runtime from: CUDA's headers, or on HIP builds the force-included shim
// (include/strata/hip_compat) plus the few names the shim does not carry yet, defined here and not in the shared shim (P0 touches no engine header).
#pragma once

#include <cuda_runtime.h>

#if defined(MAYA_QWEN_USE_HIP)
#ifndef cudaDeviceGetPCIBusId
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#endif
#ifndef cudaDeviceGetP2PAttribute
#define cudaDeviceGetP2PAttribute hipDeviceGetP2PAttribute
#endif
#ifndef cudaDevP2PAttrNativeAtomicSupported
#define cudaDevP2PAttrNativeAtomicSupported hipDevP2PAttrNativeAtomicSupported
#endif
#ifndef cudaMemcpyKind
#define cudaMemcpyKind hipMemcpyKind
#endif
#ifndef cudaRuntimeGetVersion
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#endif
#ifndef cudaStreamWaitEvent
#define cudaStreamWaitEvent hipStreamWaitEvent
#endif
#ifndef cudaHostAllocWriteCombined
#define cudaHostAllocWriteCombined hipHostMallocWriteCombined
#endif
#ifndef cudaDevAttrKernelExecTimeout
#define cudaDevAttrKernelExecTimeout hipDeviceAttributeKernelExecTimeout
#endif
#endif

namespace maya::qwen::mgpu::rt {

inline const char* err(cudaError_t e) { return cudaGetErrorString(e); }

}  // namespace strata::mgpu::rt
