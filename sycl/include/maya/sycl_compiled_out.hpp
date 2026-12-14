// sycl/include/maya/sycl_compiled_out.hpp - what the port answers where a CUDA source dispatches to kernels that
// cannot be compiled for an Intel GPU as the migration wrote them.
//
// Two reasons, met so far:
// - Tensor cores. The prompt kernels of maya::kernels::exl3 written for them (RunWmmaGateUp<K2, cb> and
//   RunWmmaDown<K2, cb>) are inline PTX that the capability this backend reports never selects (6.1). Their port to
//   Intel's matrix units is work still to do.
// - The argument limit. A kernel's arguments may take 2048 bytes on an Intel GPU; CUDA allows 4 KB, and a source
//   passes a struct of that size by value. The offline compiler refuses such a kernel, and the runtime's compiler
//   refuses it again at its first launch ("Total size of kernel arguments exceeds limit"), so in a JIT build too it
//   is a failure waiting on the path that launches it. exl3's multi-token expert kernels beside the tensor-core ones
//   (RunHipGateUp<K2, cb> and RunHipDown<K2, cb>: 4040 and 4048 bytes) are those.
//
// A dispatch answers false here and instantiates nothing: maya's own alternative takes the work.
#pragma once

namespace maya::gpuport {

template <template <int, int> class Kernel>
constexpr bool compiled_out() {
    return false;
}

}  // namespace maya::gpuport
