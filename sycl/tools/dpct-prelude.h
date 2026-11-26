// sycl/tools/dpct-prelude.h - included by the migration tool before every CUDA source it parses (tools/migrate.sh).
//
// dpct expands CUDA's explicitly rounded intrinsics into plain operators wherever it can: __fadd_rn(a, b) comes out
// as `a + b`. That loses what the kernels asked for twice over. The rounding: a product and the sum behind it are
// then fused into one FMA on an Intel GPU (measured on an Arc Pro B60 under -fp-model=precise), where CUDA rounded
// twice. And the expression itself, whenever the second argument holds a conditional: maya's
// `__fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tail[j * D + d])` came out as
// `sum + pos == 0 || j == R - 1 ? incoming : tail[j * D + d]`, which is another sum (native_qsa_indexer.cu; six more
// sites like it, five of which compile).
// Spelled as the port's helpers (sycl/include/maya/sycl_math.hpp) the tool leaves the calls alone, and tools/fixups.py
// brings that header in. The CUDA headers come first: they declare the intrinsics, and the half / bfloat / fp8 ones
// use them throughout their own code.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

// Declared, so that the tool parses the calls without errors (an erroneous translation unit is migrated less).
namespace maya::gpuport {
__device__ float fadd_rn(float a, float b);
__device__ float fsub_rn(float a, float b);
__device__ float fmul_rn(float a, float b);
__device__ float fdiv_rn(float a, float b);
__device__ float fmaf_rn(float a, float b, float c);
}

#define __fadd_rn(a, b) maya::gpuport::fadd_rn(a, b)
#define __fsub_rn(a, b) maya::gpuport::fsub_rn(a, b)
#define __fmul_rn(a, b) maya::gpuport::fmul_rn(a, b)
#define __fdiv_rn(a, b) maya::gpuport::fdiv_rn(a, b)
#define __fmaf_rn(a, b, c) maya::gpuport::fmaf_rn(a, b, c)
