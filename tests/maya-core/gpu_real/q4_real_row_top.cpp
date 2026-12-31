// Project Maya - qwen4moe
//
// q4_real_row_top.cpp: the verify step's top-k lists on a real card, the full set of tests/maya-core/q4t_row_top.h
// through the linked library's q4_dev_ops (make_gpu_dev_ops): vocabularies across stage 1's register path and its
// generic loop (n_vocab above 262144), k 1 to 32, ties, signed zeros, extremes, the non-finite flag of each row,
// canaries, and one launch captured into a graph and replayed over changed logits; every list bit for bit with a
// CPU sort. Needs no model file. A CTest on a CUDA or HIP build (q4_gpu_test_row_top_device, cmake/maya-core.cmake),
// or built by hand against a CUDA build as q4_real_gpu.cpp:
//   g++ -O2 -std=c++17 -Imaya-core -Itests/maya-core tests/maya-core/gpu_real/q4_real_row_top.cpp
//       build-cu/libq4_gpu.a build-cu/libq4_core.a -lcudart -lpthread -ldl -o build-cu/q4_real_row_top
// usage: q4_real_row_top [--skip-if-no-device] [--lean]. exit 1 on a failed check, 77 when nothing was tested.

#include "q4_backend.h"
#include "q4_dev.h"
#include "q4t_row_top.h"

#include <cstdio>
#include <memory>
#include <string>

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool skip_no_dev = false;
    q4t::row_top_opts o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--skip-if-no-device") {
            skip_no_dev = true;
        } else if (a == "--lean") {
            o.full = false;
        } else {
            std::fprintf(stderr, "usage: q4_real_row_top [--skip-if-no-device] [--lean]\n");
            return 2;
        }
    }
    q4t::row_top_report         rep;
    bool                        tested = false;
    std::unique_ptr<q4_dev_ops> ops;
    try {
        ops = q4::make_gpu_dev_ops(q4::gpu_backend_options{});
    } catch (const std::exception & e) {
        if (skip_no_dev) {
            std::printf("q4_real_row_top: skipped (%s)\n", e.what());
            return 77;
        }
        rep.check(false, std::string("no device: ") + e.what());
    }
    if (ops && ops->n_devices() <= 0) {
        std::printf("q4_real_row_top: skipped (no GPU device available)\n");
        return skip_no_dev ? 77 : 1;
    }
    if (ops) {
        try {
            const q4_dev_info di = ops->info(0);
            std::printf("device: %s %s (%s), warp %d, graphs %d\n", di.backend.c_str(), di.name.c_str(),
                        di.arch.c_str(), di.warp, di.graphs ? 1 : 0);
            tested = q4t::row_top_cases(*ops, rep, o);
        } catch (const std::exception & e) {
            rep.check(false, std::string("threw: ") + e.what());
        }
    }
    std::printf("q4_real_row_top: %s (%d checks, %d failures, %d not run)\n",
                rep.fails ? "RESULT: FAIL" : (tested ? "RESULT: ok" : "skipped"), rep.checks, rep.fails, rep.skipped);
    return rep.fails ? 1 : (tested ? 0 : 77);
}
