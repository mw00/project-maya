#pragma once
// Opt-in sm_80+ int8 tensor-core (mma.sync.m16n8k32) dense GEMV/GEMM kernels for IQ4_XS
// (MAYA_DS4_IQ4XS_IMMA / DS4_IQ4XS_IMMA, default off).
//
// At model load time, standard GGUF IQ4_XS (136 B / 256 vals) dense rows are repacked in host memory
// (zero extra VRAM, zero on-disk GGUF/cache format change) into 16-row x 256-col tiles matching
// sm_80+ mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 operand layout:
//   - IQ4_XS tile (2176 B = 16 * 136 B):
//       hdr[8][16 B]    (128 B): interleaved (row g, row g+8) raw 8-byte IQ4_XS headers packed into uint4
//       qs[4][32][16 B] (2048 B): 4 sub-block pairs (ib = 2p, 2p+1) x 32 lanes x uint4 {ra_0, rb_0, ra_1, rb_1}
//     (IQ4_XS nibble order puts vals [0..15] in low nibbles and [16..31] in high nibbles, so register LUT decode
//      yields (a0, a2) and (a1, a3) directly in m16n8k32 operand order with zero min term and zero shuffles.)

#include "ds4_imma4_policy.hpp"
#include "ds4_iq.cuh"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace maya::ds4::gguf::imma4 {

static_assert(kIq4XsType == iq::kIQ4_XS, "IQ4_XS ggml type id mismatch");

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)

// Device capability check (CUDA compute capability >= 8.0; dev < 0 queries current device).
bool device_ok(int dev = -1);

// Opt-in runtime controls (default off):
//   MAYA_DS4_IQ4XS_IMMA / DS4_IQ4XS_IMMA (0=off, 1=auto shape-gated k>=1024, 2=all tile-aligned IQ4_XS shapes)
int env_mode();
void set_mode_override(int mode);   // for tests (-1: restore env)
bool shape_enabled(int gg_type, int n, int k, int dev = -1);

// Decode GEMV / small-batch GEMM (ncol in 1..16) on pre-repacked IQ4_XS tiles.
// Uses the same pre-quantized Q8_0 activation layout as iq::MvJob (xq: [ncol][k], xd: [ncol][k/32]).
bool mv(const iq::MvJob* jobs, int nj, cudaStream_t s);

// Prefill FP16 row reconstruction directly from repacked IQ4_XS tiles -> dst[n][ld_dst] (FP16).
bool f16_rows(int gg_type, const uint8_t* raw, int k, int n, uint16_t* dst, int ld_dst, cudaStream_t s);

#else

inline bool device_ok(int = -1) { return false; }
inline int env_mode() { return 0; }
inline void set_mode_override(int) {}
inline bool shape_enabled(int, int, int, int = -1) { return false; }
inline bool mv(const iq::MvJob*, int, cudaStream_t) { return false; }
inline bool f16_rows(int, const uint8_t*, int, int, uint16_t*, int, cudaStream_t) { return false; }

#endif

}  // namespace maya::ds4::gguf::imma4
