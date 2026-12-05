#pragma once

#include "maya/qwen/core/geometry.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define MAYA_QWEN_QSA_ROWS_HD __host__ __device__
#else
#define MAYA_QWEN_QSA_ROWS_HD
#endif

namespace maya::qwen::prefill {

// i indexes packed [token, query head, lane]. Each projected head stores Q followed by its gate.
template<int64_t Heads, int64_t HeadDim>
struct QsaQueryRows {
    static constexpr int64_t width = Heads * HeadDim;
    static constexpr int64_t head_dim = HeadDim;
    static constexpr int64_t elements(int64_t tokens) { return tokens * width; }

    MAYA_QWEN_QSA_ROWS_HD static constexpr int64_t query_offset(int64_t i) {
        return (i / HeadDim) * (2 * HeadDim) + i % HeadDim;
    }

    MAYA_QWEN_QSA_ROWS_HD static constexpr int64_t output_offset(int64_t i, int64_t stride) {
        return (i / width) * stride + i % width;
    }

    static constexpr int64_t output_stride(int64_t ld16) { return ld16 > 0 ? ld16 : width; }
};

using CompiledQsaQueryRows = QsaQueryRows<core::kCompiledGeometry.n_head, core::kCompiledGeometry.head_dim>;

}  // namespace strata::prefill

#undef MAYA_QWEN_QSA_ROWS_HD
