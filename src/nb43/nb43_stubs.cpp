// src/nb43/nb43_stubs.cpp - Minimal stubs for standalone MAYA_NB43_ONLY builds.
// Full Maya builds link the real exl3 and glm_batch libraries instead.
#include "maya/kernels/exl3.hpp"
#include "maya/kernels/glm_batch.hpp"

#include <cstdio>

namespace maya::kernels::exl3 {

bool mv(const MvJob*, int, cudaStream_t) {
    std::fprintf(stderr, "nb43: EXL3 weights are not supported in standalone maya-nb43 build\n");
    return false;
}

void set_skip(const int*) {}

int launch_errors() { return 0; }

}  // namespace maya::kernels::exl3

namespace maya::kernels::glmb {

bool mla_decode_v70(const float*, const uint16_t*, const int*, int, int, int,
                    float, float*, float*, int, cudaStream_t, bool) {
    return false;
}

}  // namespace maya::kernels::glmb
