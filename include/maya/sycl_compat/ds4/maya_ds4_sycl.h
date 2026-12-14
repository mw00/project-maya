// What maya-ds4 (src/ds4) needs on Intel beyond the compat layer and maya-hy4's Intel header
// (include/maya/sycl_compat/hy4/maya_hy4_sycl.h, taken whole: maya-hy4 already compiles ds4_iq.cu and ds4_lt.cu
// through it, and it brings the GLM engine's).  Put in front of every maya-ds4 GPU source by the Intel build alone
// (CMakeLists.txt, MAYA_ENABLE_SYCL); the NVIDIA and AMD builds never read it.
#pragma once
#include "../hy4/maya_hy4_sycl.h"
// (the chunk path's FP16 products on the XMX engines: cublasGemmEx in src/ds4 is ds4_xmx_gemm.h's gemm_ex)
#include "ds4_xmx_gemm.h"
// (the prompt sets' light experts' int8 dots on the hardware's dp4a: ds4_iq.cu's dp4 and light_hw, by the Intel pass)
#include "ds4_xmx_light.h"
// (a window's dense GEMVs: mv_kernel, not the rows kernel - the 4-row cliff of a verify window)
#include "ds4_verify.h"
#include "ds4_xe_mv.h"   // (the plain step's dense GEMVs)
#include "ds4_xe_iq.h"   // (the token experts' IQ1_S kernels)
#include "ds4_xe_win.h"   // (the drafted step: the drafter's head in one pass)

// ---- conversions with a named rounding (round to nearest even: the build keeps IEEE rules, so the plain cast for
// double -> float, rint for double -> integer)
inline long long __double2ll_rn(double x) { return (long long) ::sycl::rint(x); }
inline float __double2float_rn(double x) { return (float) x; }

// ---- AMD's spelling of the xor shuffle (the HIP side of a "not NVIDIA" condition, which Intel compiles): an xor
// below the width keeps a lane in its group, so the warp's own shuffle is the answer for any width
#define __shfl_xor(v, m, ...) ::maya::sycl_compat::shfl_xor((v), (unsigned) (m))

// ---- a warp sum's xor shuffle in the order written (ds4_lane_xor_bits): in ../hy4/maya_hy4_sycl.h, which maya-hy4
// builds ds4_iq.cu through as well
