#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::prefill::gcn {

// One expert of a product: its weights (a whole matrix, row-major in whole blocks of the product's type) and the rows
// of the quantized activations it takes, [lo, hi).
struct Expert {
    const uint8_t* w = nullptr;
    int32_t lo = 0, hi = 0;
};

/// This build, the current device (gfx906) and MAYA_GLM_PF_DOT have the product.
bool available();
/// The product covers this ggml type: IQ2_S, IQ3_XXS, IQ3_S.
bool supported(int ggml_type);

/// Launches over `n` experts (MAYA_GLM_PF_DOT), as many as 128 a launch: for expert e the rows [lo, hi) of `xq` times
/// its [w_rows, w_cols] matrix into `dst` rows of the same indices, `ld_dst` floats apart.  `xq` is what
/// maya::prefill::mmq::quantize wrote for this type (column blocks of 128 values, four float scales then 128 int8),
/// `rows` rows in all.  `w_cols` a multiple of 256; false, and nothing launched, when the product does not cover the
/// call (the caller keeps MMQ).
bool product(int ggml_type, const Expert* experts, int n, const void* xq, int64_t rows, int64_t w_rows, int64_t w_cols,
             float* dst, int64_t ld_dst, void* stream);

}  // namespace maya::prefill::gcn
