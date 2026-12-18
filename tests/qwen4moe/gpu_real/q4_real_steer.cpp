// Project Maya - qwen4moe
//
// q4_real_steer.cpp: the refusal direction on a real card (the cases of tests/qwen4moe/q4t_steer.h): the projection
// kernel through the linked library's q4_dev_ops (make_gpu_dev_ops) bit for bit with its CPU twin, then, on a tiny
// model (default bench/qwen4moe/q4tiny-full.gguf), the GPU backend (make_gpu_backend: real decode graphs where the
// card has them) against make_cpu_backend: ablation off = plain bit for bit, on = the CPU backend's rows, chunk
// invariance as the plain rows have it, graph toggles (off -> on -> off, a new table, clear_steer), step_batch with one ablating and one plain
// entry, MAYA_ABLATE_CAPTURE (writes and res). Not a CTest; built by hand against a GPU build, as q4_real_gpu.cpp:
//   g++ -O2 -std=c++17 -ffp-contract=off -Isrc/qwen4moe -Itests/qwen4moe tests/qwen4moe/gpu_real/q4_real_steer.cpp
//       build-cu/libq4_gpu.a build-cu/libq4_core.a -lcudart -lpthread -ldl -o build-cu/q4_real_steer
// usage (from the repository root): q4_real_steer [MODEL.gguf]. exit 1 on a failed check.

#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_model.h"
#include "q4t_steer.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (std::getenv("MAYA_Q4_CPU_LANE") == nullptr) {
        q4t::steer_set_env("MAYA_Q4_CPU_LANE", "off");  // the CPU backend's canonical FP32 arithmetic (q4_real_gpu)
    }
    q4t::steer_report       rep;
    q4::gpu_backend_options go;
    go.n_ctx      = 256;
    go.n_seq_max  = 8;
    go.n_ubatch   = 64;
    go.kv_type    = "f32";
    go.repeatable = true;
    try {
        std::unique_ptr<q4_dev_ops> ops = q4::make_gpu_dev_ops(go);
        const q4_dev_info           di  = ops->info(0);
        std::printf("device: %s %s (%s), graphs %d\n", di.backend.c_str(), di.name.c_str(), di.arch.c_str(),
                    di.graphs ? 1 : 0);
        q4t::steer_kernel(*ops, rep);
    } catch (const std::exception & e) {
        rep.check(false, "kernel", e.what());
    }
    const std::string path = argc > 1 ? argv[1] : "bench/qwen4moe/q4tiny-full.gguf";
    try {
        std::unique_ptr<q4::model> m = q4::model::load(path);
        q4::cpu_backend_options    co;
        co.n_ctx     = go.n_ctx;
        co.n_seq_max = go.n_seq_max;
        co.n_threads = 4;
        auto cpu     = q4::make_cpu_backend(*m, co);
        auto gpu     = q4::make_gpu_backend(*m, go);
        std::error_code             ec;
        const std::filesystem::path tmp = std::filesystem::temp_directory_path(ec) / "q4_real_steer";
        std::filesystem::create_directories(tmp, ec);
        q4t::steer_e2e_opts eo;
        eo.n_prompt = 24;
        eo.n_dec    = 6;
        // a real card's prompt in steps of 5 is not one step bit for bit even without a direction (measured on a V100
        // with --repeatable, 6 Dec 2026; the cause is outside the projection): the ablated rows are held to the plain
        // rows' own invariance there, and the kernel's row-count invariance is checked above
        eo.chunk_exact = false;
        q4t::steer_e2e(*gpu, *cpu, *m, tmp.string(), rep, eo);
        std::filesystem::remove_all(tmp, ec);
    } catch (const std::exception & e) {
        rep.check(false, "e2e", e.what());
    }
    std::printf("q4_real_steer: %s (%d checks, %d failures)\n", rep.fails ? "RESULT: FAIL" : "RESULT: ok", rep.checks,
                rep.fails);
    return rep.fails ? 1 : 0;
}
