#pragma once
// Included only by HIP builds. Maps the CUDA bfloat16 type names onto HIP's.
// hip_bf16.h declares its own __shfl_*_sync overloads, which the shims in intrinsics.hpp would rename: hide them while
// it is parsed.
#pragma push_macro("__shfl_xor_sync")
#pragma push_macro("__shfl_down_sync")
#pragma push_macro("__shfl_up_sync")
#pragma push_macro("__shfl_sync")
#undef __shfl_xor_sync
#undef __shfl_down_sync
#undef __shfl_up_sync
#undef __shfl_sync
#include <hip/hip_bf16.h>
#pragma pop_macro("__shfl_sync")
#pragma pop_macro("__shfl_up_sync")
#pragma pop_macro("__shfl_down_sync")
#pragma pop_macro("__shfl_xor_sync")
typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat162 __nv_bfloat162;

// CUDA names that hip_bf16.h lacks (__float2bfloat16 already rounds to nearest even)
__host__ __device__ inline __hip_bfloat16 __float2bfloat16_rn(float f) { return __float2bfloat16(f); }
