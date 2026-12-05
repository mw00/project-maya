// STRATA_DP4A(a, b, c): the signed four-lane byte dot product with an int32 accumulator, for device code, plus strata_spin_pause().
//
//   STRATA_DP4A(a, b, c) == c + sum over k = 0..3 of (signed byte k of a) * (signed byte k of b), modulo 2^32.
//
// Where the hardware has the instruction (CUDA compute capability >= 6.1, and HIP through hip_compat) it is __dp4a.  Below 6.1 the
// same value is formed in registers: each operand byte is sign-extended, multiplied, and the four products are added to c.  The
// operands are plain values, so a and b may be the same register and c may share a register with either of them.
//
#pragma once

#include <cstdint>

#if defined(MAYA_QWEN_HIP_GFX906)
#include <cuda_runtime.h>   // the HIP compat layer: __dp4a, __nanosleep
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 610)

// Software form for sm_60 and older: four chained PTX `vmad` instructions, one per byte lane.  vmad with the .s32 types and a byte
// selector (.b0 .. .b3) sign-extends the selected bytes of both sources, multiplies, and adds the third operand modulo 2^32 (no .sat).
// Each lane is its own single-instruction asm statement, so an output register may share a register with any input without harm.
__device__ __forceinline__ int strata_dp4a(const int a, const int b, const int c) {
    int r;
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    asm("vmad.s32.s32.s32 %0, %1.b1, %2.b1, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    asm("vmad.s32.s32.s32 %0, %1.b2, %2.b2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    asm("vmad.s32.s32.s32 %0, %1.b3, %2.b3, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(r));
    return r;
}
#define MAYA_QWEN_DP4A(a, b, c) strata_dp4a((a), (b), (c))

#else

#define MAYA_QWEN_DP4A(a, b, c) __dp4a((a), (b), (c))

#endif

// Yield the thread while a flag is polled.  Below compute capability 7.0 there is no sleep instruction and a plain spin is correct.
__device__ __forceinline__ void strata_spin_pause() {
#if !(defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700))
    __nanosleep(100);   // every target but CUDA below 7.0 (HIP's compat layer has __nanosleep too)
#endif
}
