// include/maya/core/cuda_types.hpp - the CUDA runtime types a declaration needs, when there is no
// CUDA runtime to include.
//
// Headers that declare API taking streams and events (glm_dflash.hpp, glm_model.hpp, exl3.hpp) are
// reached by translation units the CUDA build does not compile - the CPU-only build's tests pull
// them in through glm_model.hpp - and there `#include <cuda_runtime.h>` is a hard error.  Where the
// runtime is present - every translation unit that compiles today, nvcc or host with the CUDA
// include path - the real header is taken and nothing changes; only where the include cannot be
// found are the opaque stand-ins below used, and their definitions' translation units are never
// linked in that build.
#pragma once

#if defined(__CUDACC__) || (defined(__has_include) && __has_include(<cuda_runtime.h>))
#include <cuda_runtime.h>
#else
using cudaStream_t = struct CUstream_st*;
using cudaEvent_t = struct CUevent_st*;
using cudaError_t = int;
#define __host__   // plain C++ where the CUDA runtime is absent: the qualifiers the CUDA build's
#define __device__   // cuda_runtime.h defines for host translation units as no-ops
#endif
