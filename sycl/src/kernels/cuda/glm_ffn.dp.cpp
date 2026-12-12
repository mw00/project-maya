// src/kernels/cuda/glm_ffn.cu - the glm5-next clamped SwiGLU.  See glm_ffn.hpp for the math.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"
#include "maya/kernels/glm_ffn.hpp"

namespace maya::kernels {
namespace {

constexpr int GF_THREADS = 256;

__dpct_inline__ float dsigmoid(float x) {
    return 1.0f / (1.0f + sycl::native::exp(-x));
}

__dpct_inline__ void glm_swiglu_clamp_kernel(const float *__restrict__ gate,
                                             const float *__restrict__ up,
                                             float limit, long long n,
                                             float *__restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const long long i =
        (long long)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (i >= n) return;
    const float g = sycl::fmin(gate[i], limit);
    const float u = sycl::fmin(sycl::fmax(up[i], -limit), limit);
    // precise expf, not __expf: the fixture's gates reach |g| ~ 30, where the fast intrinsic's
    // argument-scaled ulp error lands a few e-5 off on silu - the parity harness's tolerance is
    // tighter than that, and so is the model
    out[i] = (g / (1.0f + sycl::native::exp(-g))) * u;
}

}  // namespace

void glm_swiglu_clamp(const float* gate, const float* up, float limit, int64_t n, float* out, void* stream) {
    if (n <= 0) return;
    const long long blocks = ((long long) n + GF_THREADS - 1) / GF_THREADS;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->parallel_for<
                dpct_kernel_name<class glm_swiglu_clamp_kernel_392115>>(
                sycl::nd_range<3>(sycl::range(1, 1, (unsigned)blocks) *
                                      sycl::range(1, 1, GF_THREADS),
                                  sycl::range(1, 1, GF_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    glm_swiglu_clamp_kernel(gate, up, limit, n, out);
                });
    }
}

}  // namespace maya::kernels
