// SYCL build of Ling: no CUDA half types in the shared host code; the SYCL kernels use sycl::half.  (Present only so that `#include <cuda_fp16.h>` resolves.)
#pragma once
#include "cuda_runtime.h"
