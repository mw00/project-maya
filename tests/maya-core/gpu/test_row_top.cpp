// Project Maya - qwen4moe
//
// test_row_top.cpp - the verify step's top-k lists (q4_dev_ops::top_rows, gpu/q4k_head.h q4k_row_top_p1 / _p2): the
// cases of tests/maya-core/q4t_row_top.h (vocabularies across stage 1's register path and generic loop, k 1 to 32,
// ties, signed zeros, extremes, the non-finite flag, canaries, a captured graph replayed over changed logits), every
// list bit for bit with a CPU sort. Built by the generic rule of cmake/maya-core.cmake under the CPU emulation at
// widths 16, 32 and 64 (q4_gpu_test_row_top_w<W>; it includes the CUDA sources of the backend, so it links q4_core
// only). A real card runs the same cases from tests/maya-core/gpu_real/q4_real_row_top.cpp (CTest
// q4_gpu_test_row_top_device on a CUDA or HIP build). Needs no model file.
//
// usage: test_row_top [--full]   (default: the lean set, about a minute and a half at width 32; --full: every case a
// device runs, about half an hour at one width)

#if !defined(Q4T_LINKED_LAUNCHERS)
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

#include "q4_backend.h"
#include "q4t_row_top.h"

#include <cstdio>
#include <memory>
#include <string>

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    q4t::row_top_report rep;
    q4t::row_top_opts   o;
    o.full = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--full") {
            o.full = true;
        }
    }
    bool tested = false;
    try {
        q4::gpu_backend_options go;
        std::unique_ptr<q4_dev_ops> ops = q4::make_gpu_dev_ops(go);
        tested = q4t::row_top_cases(*ops, rep, o);
    } catch (const std::exception & e) {
        rep.check(false, std::string("threw: ") + e.what());
    }
    std::printf("test_row_top: %s (%d checks, %d failures, %d not run)\n",
                rep.fails ? "FAILED" : (tested ? "ok" : "skipped"), rep.checks, rep.fails, rep.skipped);
    return rep.fails ? 1 : (tested ? 0 : 77);
}
