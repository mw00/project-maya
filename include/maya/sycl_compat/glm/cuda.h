#pragma once
// CUDA's <cuda.h> (the driver API) for the Intel build of the GLM engine: nothing - its virtual memory calls have no
// Intel form, and the code that uses them is not compiled there.
#include <cuda_runtime.h>
