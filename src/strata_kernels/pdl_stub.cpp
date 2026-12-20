// Volta (sm_70) stubs for the PDL (programmatic dependent launch) helpers declared in
// strata/kernels/pdl.hpp. PDL requires sm_90+; returning "unsupported" forces ordinary
// launches, which is correct on this architecture.
#include "strata/kernels/pdl.hpp"

namespace strata::kernels {

bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}

bool pdl_supported() { return false; }

bool pdl_launch_ok(const void*, cudaStream_t) { return false; }

}  // namespace strata::kernels
