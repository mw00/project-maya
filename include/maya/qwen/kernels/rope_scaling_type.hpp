// The rope scaling kind and the host/device qualifier of the rope-scaling maths (shared by rope_scaling.hpp and rope_yarn_math.hpp).
#pragma once

#ifndef MAYA_QWEN_ROPE_SCALING_HD
#if defined(__CUDACC__) || defined(__HIPCC__)
#define MAYA_QWEN_ROPE_SCALING_HD __host__ __device__
#else
#define MAYA_QWEN_ROPE_SCALING_HD
#endif
#endif

namespace maya::qwen::kernels {

enum class RopeScalingType { None, Linear, YaRN };

}  // namespace strata::kernels
