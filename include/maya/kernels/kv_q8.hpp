// include/maya/kernels/kv_q8.hpp - the INT8 KV cache's scale group: one FP16 scale per 64 values.
#pragma once

namespace maya::kernels {

inline constexpr int KV_Q8_GROUP = 64;

}  // namespace maya::kernels
