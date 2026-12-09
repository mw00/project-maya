#pragma once
// NVIDIA's <nvtx3/nvToolsExt.h> for the Intel build of the GLM engine: no trace ranges.
inline int nvtxRangePushA(const char*) { return 0; }
inline int nvtxRangePop() { return 0; }
