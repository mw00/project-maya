// Project Maya - qwen4moe
//
// q4s_selftest.cpp - the SYCL entry points and launcher of the self-test body src/qwen4moe/gpu/q4k_selftest.h
// (package G0 of docs/qwen4moe/GPU_DESIGN.md), the twin of src/qwen4moe/gpu/q4g_selftest.cu. tools/qwen4/
// gpu_compile_check.sh compiles it at sub-groups 16 and 32 for SPIR-V and ahead of time for the Arc B580 and A770, so
// every helper of q4_gpu.h is compiled as Intel device code for NT = 64, 128, 256 and 512. Each kernel carries
// Q4S_KERNEL(NT): with device_has() any double in the body is a compile error here, not a run-time failure on an A770.

#include "../gpu/q4a_selftest.h"
#include "../gpu/q4k_selftest.h"

#include <stdexcept>

template <int NT>
class q4s_k_selftest;

template <int NT>
static sycl::event q4s_selftest_nt(sycl::queue & q, int n_groups, const float * x, float * tf, int * ti, float * gf,
                                   int * gi, int * info) {
    return q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4k_selftest_lds_bytes(NT)), h);
        h.parallel_for<q4s_k_selftest<NT>>(q4s_range((size_t) n_groups, 1, 1, NT),
                                           [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                               q4k_selftest<NT>(q4_item(ndi), x, tf, ti, gf, gi, info,
                                                                q4s_lds_ptr(lds));
                                           });
    });
}

// Runs the self-test on n_groups work-groups of nt items (64, 128, 256 or 512). USM device or shared pointers: x
// holds n_groups * nt floats, tf, ti, gf and gi the Q4K_ST_* values of q4k_selftest.h (gi zeroed), info one int.
sycl::event q4s_selftest(sycl::queue & q, int nt, int n_groups, const float * x, float * tf, int * ti, float * gf,
                         int * gi, int * info) {
    if (n_groups < 1) {
        throw std::invalid_argument("q4s_selftest: n_groups must be at least 1");
    }
    switch (nt) {
        case 64:
            return q4s_selftest_nt<64>(q, n_groups, x, tf, ti, gf, gi, info);
        case 128:
            return q4s_selftest_nt<128>(q, n_groups, x, tf, ti, gf, gi, info);
        case 256:
            return q4s_selftest_nt<256>(q, n_groups, x, tf, ti, gf, gi, info);
        case 512:
            return q4s_selftest_nt<512>(q, n_groups, x, tf, ti, gf, gi, info);
        default:
            throw std::invalid_argument("q4s_selftest: nt must be 64, 128, 256 or 512");
    }
}

// The same through the argument struct of q4_dev_ops::selftest (gpu/q4a_selftest.h)
sycl::event q4s_selftest(sycl::queue & q, const q4a_selftest & a) {
    return q4s_selftest(q, a.nt, a.n_groups, a.x, a.tf, a.ti, a.gf, a.gi, a.info);
}

// The check every backend runs at context creation (rule R4), here for the self-test kernels: the device accepts
// each one and runs it with the work-group size it was compiled for. Throws std::runtime_error otherwise.
void q4s_selftest_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_selftest<64>>(q, 64, "q4s_selftest<64>");
    q4s_check_kernel<q4s_k_selftest<128>>(q, 128, "q4s_selftest<128>");
    q4s_check_kernel<q4s_k_selftest<256>>(q, 256, "q4s_selftest<256>");
    q4s_check_kernel<q4s_k_selftest<512>>(q, 512, "q4s_selftest<512>");
}
