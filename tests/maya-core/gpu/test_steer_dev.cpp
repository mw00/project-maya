// Project Maya - qwen4moe
//
// test_steer_dev.cpp - the refusal direction on the GPU backend (q4_dev_ops::steer: gpu/q4k_elem.h q4k_steer;
// q4_dev_backend.cpp set_steer / clear_steer / append_options::ablate; q4_dev_forward.cpp; MAYA_ABLATE_CAPTURE),
// the cases of tests/maya-core/q4t_steer.h:
//   kernel   q4_dev_ops::steer bit for bit with its CPU twin (q4c_dot16 order), row-count invariance, scale 0
//   e2e      on bench/qwen4moe/q4tiny-full.gguf (F32 KV, repeatable) against make_cpu_backend: ablation off = plain
//            bit for bit, on = the CPU backend's rows, chunk invariance, graph toggles (off -> on -> off, a new table,
//            clear_steer), step_batch with one ablating and one plain entry, MAYA_ABLATE_CAPTURE (writes and res)
// Built by the generic rule of cmake/maya-core.cmake under the CPU emulation at widths 16, 32 and 64
// (q4_gpu_test_steer_dev_w<W>; it includes the CUDA sources of the backend, so it links q4_core only), and through
// tests/maya-core/sycl/test_steer_dev_sycl.cpp on SYCL. A real card runs the same cases from
// tests/maya-core/gpu_real/q4_real_steer.cpp. Run from the repository root; without the tiny model the e2e part is
// skipped (Q4_TINY_OPTIONAL=1) or fails.

#if defined(SYCL_LANGUAGE_VERSION) && defined(Q4T_LINKED_LAUNCHERS)
#    include "q4_dev_forward.h"
#elif defined(SYCL_LANGUAGE_VERSION)  // tests/maya-core/sycl/test_steer_dev_sycl.cpp: the SYCL twins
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

#include "q4_model.h"
#include "q4t_steer.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <random>
#include <string>

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    q4t::steer_report rep;
    q4::gpu_backend_options go;
    go.n_ctx      = 256;
    go.n_seq_max  = 8;
    go.n_ubatch   = 64;
    go.kv_type    = "f32";
    go.repeatable = true;
    try {
        std::unique_ptr<q4_dev_ops> ops = q4::make_gpu_dev_ops(go);
        q4t::steer_kernel(*ops, rep);
    } catch (const std::exception & e) {
        rep.check(false, "kernel", e.what());
    }
    const std::string name = argc > 1 ? argv[1] : "q4tiny-full";
    const std::string path = "bench/qwen4moe/" + name + ".gguf";
    std::error_code   ec;
    if (!std::filesystem::exists(path, ec)) {
        const char * opt = std::getenv("Q4_TINY_OPTIONAL");
        rep.check(opt != nullptr && std::string(opt) == "1", "the tiny model", path + " is absent");
    } else {
        try {
            std::unique_ptr<q4::model> m = q4::model::load(path);
            q4::cpu_backend_options    co;
            co.n_ctx     = go.n_ctx;
            co.n_seq_max = go.n_seq_max;
            co.n_threads = 2;
            auto cpu     = q4::make_cpu_backend(*m, co);
            auto gpu     = q4::make_gpu_backend(*m, go);
            const auto now = (long long) std::chrono::steady_clock::now().time_since_epoch().count();
            std::random_device rd;
            const std::filesystem::path tmp = std::filesystem::temp_directory_path(ec) /
                                              ("q4_test_steer_dev_" + std::to_string(rd()) + "_" + std::to_string(now));
            std::filesystem::create_directories(tmp, ec);
            struct dir_guard {
                std::filesystem::path p;
                ~dir_guard() {
                    std::error_code e;
                    std::filesystem::remove_all(p, e);
                }
            } guard{tmp};
            q4t::steer_e2e_opts eo;
            eo.n_prompt = 12;
            eo.n_dec    = 3;
            q4t::steer_e2e(*gpu, *cpu, *m, tmp.string(), rep, eo);
        } catch (const std::exception & e) {
            rep.check(false, "e2e", e.what());
        }
    }
    std::printf("test_steer_dev: %s (%d checks, %d failures)\n", rep.fails ? "FAILED" : "ok", rep.checks, rep.fails);
    return rep.fails ? 1 : 0;
}
