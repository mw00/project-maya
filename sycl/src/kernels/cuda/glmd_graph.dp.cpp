// src/kernels/cuda/glmd_graph.cu - glm-dsa B10.1: the device position block of a captured glm-dsa decode part.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"
#include "maya/core/glm_env.hpp"
#include "maya/kernels/glmd_graph.hpp"

#include <cstdlib>

namespace glmd {
namespace {
__dpct_inline__ void set_dev_pos_kernel(DevPos *dev, int p, int top_k) {
    DevPos v;
    v.p = p;
    v.n_kv = p + 1;
    v.n_sel = p + 1 < top_k ? p + 1 : top_k;
    v.pad = 0;
    *dev = v;
}
}  // namespace

bool set_dev_pos(DevPos* dev, int p, int top_k, void* stream) {
    if (!dev || p < 0 || top_k <= 0) return false;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->parallel_for<dpct_kernel_name<class set_dev_pos_kernel_6c1578>>(
                sycl::nd_range<3>(sycl::range(1, 1, 1), sycl::range(1, 1, 1)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    set_dev_pos_kernel(dev, p, top_k);
                });
    }
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    return 0 == 0;
}

bool dsa_graphs_enabled() {
    static const bool on = [] {
        return maya::glmenv::env_flag("MAYA_GLM_DSA_GRAPHS", false);
    }();
    return on;
}

}  // namespace glmd
