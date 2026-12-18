// Project Maya - qwen4moe
//
// q4g_selftest.cu - the CUDA / HIP entry points and launcher of the self-test body q4k_selftest.h (package G0 of
// docs/qwen4moe/GPU_DESIGN.md). tools/qwen4/gpu_compile_check.sh compiles this file for every CUDA and AMD target,
// so every helper of q4_gpu.h is compiled as device code for NT = 64, 128, 256 and 512; the G0 tests launch it on a
// GPU and on the CPU emulation (-DQ4_GPU_EMU). The SYCL twin is src/qwen4moe/sycl/q4s_selftest.cpp.

#include "q4a_selftest.h"
#include "q4k_selftest.h"

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4g_selftest_kernel(const float * x, float * tf, int * ti, float * gf, int * gi, int * info) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_selftest<NT>(q4_item(), x, tf, ti, gf, gi, info, lds);
}

// Runs the self-test on n_groups work-groups of nt threads (64, 128, 256 or 512). Device pointers: x holds
// n_groups * nt floats, tf, ti, gf and gi the Q4K_ST_* values of q4k_selftest.h (gi zeroed), info one int.
q4g_error_t q4g_selftest(int nt, int n_groups, const float * x, float * tf, int * ti, float * gf, int * gi, int * info,
                         q4g_stream_t stream) {
    if (n_groups < 1) {
        return Q4G(ErrorInvalidValue);
    }
    const dim3   grid((unsigned) n_groups);
    const size_t lds = q4k_selftest_lds_bytes(nt);
    switch (nt) {
        case 64:
            Q4_LAUNCH(q4g_selftest_kernel<64>, grid, dim3(64), lds, stream, x, tf, ti, gf, gi, info);
            break;
        case 128:
            Q4_LAUNCH(q4g_selftest_kernel<128>, grid, dim3(128), lds, stream, x, tf, ti, gf, gi, info);
            break;
        case 256:
            Q4_LAUNCH(q4g_selftest_kernel<256>, grid, dim3(256), lds, stream, x, tf, ti, gf, gi, info);
            break;
        case 512:
            Q4_LAUNCH(q4g_selftest_kernel<512>, grid, dim3(512), lds, stream, x, tf, ti, gf, gi, info);
            break;
        default:
            return Q4G(ErrorInvalidValue);
    }
    return Q4G(GetLastError)();
}

// The same through the argument struct of q4_dev_ops::selftest (gpu/q4a_selftest.h)
q4g_error_t q4g_selftest(q4g_stream_t stream, const q4a_selftest & a) {
    return q4g_selftest(a.nt, a.n_groups, a.x, a.tf, a.ti, a.gf, a.gi, a.info, stream);
}

// The check every backend runs at context creation (rule R4), here for the self-test kernels: the device runs each
// one with the work-group size it was compiled for. Throws std::runtime_error otherwise.
void q4g_selftest_check() {
    q4g_check_kernel(&q4g_selftest_kernel<64>, 64, "q4g_selftest_kernel<64>");
    q4g_check_kernel(&q4g_selftest_kernel<128>, 128, "q4g_selftest_kernel<128>");
    q4g_check_kernel(&q4g_selftest_kernel<256>, 256, "q4g_selftest_kernel<256>");
    q4g_check_kernel(&q4g_selftest_kernel<512>, 512, "q4g_selftest_kernel<512>");
}

// Q4_HD helpers compile in the host pass too (q4k_selftest_segments has a Q4_UNROLL loop)
int q4g_selftest_segments(int k) {
    return q4k_selftest_segments(k);
}
