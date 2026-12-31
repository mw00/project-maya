// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
//
// What may make the GPU backend faster without changing an answer (placement of the routed experts by use, the
// drafter block's K/V-only step, the draft head's vocabulary prefix, RAM-held experts computed by the host): the
// cases of q4t_same_bits.h under the CPU emulation at warp widths 16, 32 and 64, with two emulated devices for the
// case that needs two. Built by the generic rule of cmake/maya-core.cmake (q4_gpu_test_same_bits_w<W>; through
// tests/maya-core/sycl/test_same_bits_sycl.cpp the same cases on a SYCL device). Width 32 runs every case; widths 16
// and 64 run the cases whose result depends on the kernels (the others are host code, the same at any width). Usage:
// run from the repository root; arguments: [--only CASE] [--gguf-dir DIR] [--gguf NAME] [--lean | --full].

#if defined(SYCL_LANGUAGE_VERSION) && defined(Q4T_LINKED_LAUNCHERS)
#    include "q4_dev_forward.h"
#elif defined(SYCL_LANGUAGE_VERSION)  // tests/maya-core/sycl/test_same_bits_sycl.cpp: the SYCL twins
#    if !defined(Q4_GPU_SYCL)
#        define Q4_GPU_SYCL 1
#    endif
#    include "sycl/q4s_ctx.cpp"
#    include "sycl/q4s_attn.cpp"
#    include "sycl/q4s_dec_mm.cpp"
#    include "sycl/q4s_decode.cpp"
#    include "sycl/q4s_decode_fast.cpp"
#    include "sycl/q4s_elem.cpp"
#    include "sycl/q4s_gdn.cpp"
#    include "sycl/q4s_gemm.cpp"
#    include "sycl/q4s_gemv.cpp"
#    include "sycl/q4s_gemvf.cpp"
#    include "sycl/q4s_hc.cpp"
#    include "sycl/q4s_head.cpp"
#    include "sycl/q4s_moe.cpp"
#    include "sycl/q4s_norm.cpp"
#    include "sycl/q4s_pfil.cpp"
#    include "sycl/q4s_ple.cpp"
#    include "sycl/q4s_qsa.cpp"
#    include "sycl/q4s_selftest.cpp"
#    include "sycl/q4s_fitq.cpp"
#    include "sycl/q4s_k2_dec.cpp"
#    include "sycl/q4s_backend.cpp"
#elif !defined(Q4T_LINKED_LAUNCHERS)
#    include "gpu/q4g_ctx.cu"  // first: it defines the probe kernel of q4_gpu.h
#    include "gpu/q4g_attn.cu"
#    include "gpu/q4g_attn_fast.cu"
#    include "gpu/q4g_decode.cu"
#    include "gpu/q4g_elem.cu"
#    include "gpu/q4g_gdn.cu"
#    include "gpu/q4g_gdn_fast.cu"
#    include "gpu/q4g_gemm_tc.cu"
#    include "gpu/q4g_pf_tc.cu"
#    include "gpu/q4g_attn_pf.cu"
#    include "gpu/q4g_gemm.cu"
#    include "gpu/q4g_gemvf.cu"
#    include "gpu/q4g_gemvp.cu"
#    include "gpu/q4g_gemv.cu"
#    include "gpu/q4g_gemvx.cu"
#    include "gpu/q4g_dec_mm.cu"
#    include "gpu/q4g_hc.cu"
#    include "gpu/q4g_head.cu"
#    include "gpu/q4g_hcfast.cu"
#    include "gpu/q4g_moe.cu"
#    include "gpu/q4g_moefast.cu"
#    include "gpu/q4g_norm.cu"
#    include "gpu/q4g_ple.cu"
#    include "gpu/q4g_qsa.cu"
#    include "gpu/q4g_selftest.cu"
#    include "gpu/q4g_pfil.cu"
#    include "gpu/q4g_fitq.cu"
#    include "gpu/q4g_w12.cu"
#    include "gpu/q4g_w34.cu"
#    include "gpu/q4g_w567.cu"
#    include "gpu/q4g_backend.cu"
#else
#    include "q4_dev_forward.h"
#    include "gpu/q4g_ctx.h"
#    include "gpu/q4k_fb.h"
#endif

#include "gpu/q4t_same_bits.h"

int main(int argc, char ** argv) {
    int n_dev = 1;
#if defined(Q4_GPU_EMU)
    if (std::getenv("Q4_EMU_DEVICES") == nullptr) {
        setenv("Q4_EMU_DEVICES", "2", 1);  // (read once, at the emulation's first use)
    }
    if (hipGetDeviceCount(&n_dev) != hipSuccess) {
        n_dev = 1;
    }
    q4sb::g_more = [] { return q4emu::last_message(); };  // why the emulation refused a launch
#endif
    int level = 1;
#if defined(Q4_GPU_EMU) && defined(Q4_EMU_WARP)
    level = Q4_EMU_WARP == 32 ? 1 : 0;
#elif defined(SYCL_LANGUAGE_VERSION)
    level = 2;  // real SYCL device: include twice_small beside the other cases
#endif
    return q4sb::run_all(argc, argv, n_dev, level);
}
