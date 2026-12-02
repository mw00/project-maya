// The Intel build's products for the GLM engine's batched prompt path.  The engine multiplies a chunk's experts by
// quantized tile products where a build has them (include/maya/prefill/moe_mmq.hpp) and, for a matrix those do not
// cover, by its FP16 route: the expert's matrix dequantized to FP16 on the card, then one FP16 product over the rows
// the chunk routed to that expert (src/core/glm_prefill.cu, expert_f16).  An Intel build has no tile products, so
// every expert matrix takes the FP16 route: the dequantizer is the engine's own i-quant kernel (iq_kernels.cu), the
// product is the compat layer's cublasGemmEx - oneMKL's FP16 product where the build found oneMKL and
// MAYA_SYCL_GEMM=mkl asks for it, Maya's own product kernels otherwise.  These are the entry points of moe_mmq.hpp
// that src/prefill/prefill.cpp's own "not built" set leaves out.  Compiled only by the Intel targets (CMakeLists.txt,
// MAYA_ENABLE_SYCL).
#include "maya/prefill/moe_mmq.hpp"

#include "maya/kernels/iq_kernels.hpp"

namespace maya::prefill::mmq {

void pool_slab(int, void*, size_t) {}
size_t q8_block_bytes() { return 0; }
bool glu_supported(int, int64_t) { return false; }
void Context::run_glu(const Product&, float, void*) {}
int launch_errors() { return 0; }

// the i-quants the engine's own dequantizer writes as FP16 (whole blocks of 256 values)
bool to_f16_supported(int ggml_type) { return maya::kernels::iq_supported(ggml_type); }
bool to_f16(int ggml_type, const void* w, uint16_t* dst, int64_t n, void* stream) {
    if (!maya::kernels::iq_supported(ggml_type) || n <= 0 || n % 256 != 0) return false;
    maya::kernels::iq_dequant_f16(ggml_type, w, n, dst, stream);
    return true;
}

}  // namespace maya::prefill::mmq
