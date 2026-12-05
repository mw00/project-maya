#pragma once
// CUDA's <cuda_profiler_api.h> for the Intel build of the GLM engine: no profiler to start or stop.
inline int cudaProfilerStart() { return 0; }
inline int cudaProfilerStop() { return 0; }
