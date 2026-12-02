// The Intel build of the GLM engine has no quantized tile products (MMQ) for the batched prompt path yet: the entry
// points of include/maya/prefill/moe_mmq.hpp that src/prefill/prefill.cpp's own "not built" set leaves out.  With
// built() false the prompt path is never set up (the prompt runs token by token), so none of these is reached with
// work to do.  Compiled only by the Intel targets (CMakeLists.txt, MAYA_ENABLE_SYCL).
#include "maya/prefill/moe_mmq.hpp"

namespace maya::prefill::mmq {

void pool_slab(int, void*, size_t) {}
size_t q8_block_bytes() { return 0; }
bool glu_supported(int, int64_t) { return false; }
void Context::run_glu(const Product&, float, void*) {}
int launch_errors() { return 0; }
bool to_f16_supported(int) { return false; }
bool to_f16(int, const void*, uint16_t*, int64_t, void*) { return false; }

}  // namespace maya::prefill::mmq
