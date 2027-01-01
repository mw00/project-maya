// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/packs.md
// Project Maya - Maya-Core
//
// Linux x86_64 glibc compatibility shim: pins libm symbols whose default
// version was raised in newer glibc releases (e.g. sqrtf@@GLIBC_2.43 on
// Ubuntu 26.04) back to their baseline GLIBC_2.2.5 entry points so Linux
// ELFs run cleanly on Ubuntu 24.04 (glibc 2.39) and Debian 13 with identical
// IEEE-754 floating-point semantics.

#if defined(__linux__) && defined(__x86_64__)
#include <cstddef>
#if defined(__GLIBC__)

extern "C" {

float __maya_glibc_sqrtf(float x);
__asm__(".symver __maya_glibc_sqrtf,sqrtf@GLIBC_2.2.5");

__attribute__((visibility("hidden")))
float __wrap_sqrtf(float x) {
    return __maya_glibc_sqrtf(x);
}

}  // extern "C"

#endif
#endif
