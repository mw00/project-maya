// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Whole lead + actual helper, independent exec process, CPU emulation only.
#include "q4_dev.h"
#include "q4_model.h"
#include "q4t_verity.h"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#ifdef Q4T_HAS_VERITY
#include <csignal>
#include <sys/wait.h>
namespace {
void require(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
q4::gpu_backend_options options(int pct) {
    q4::gpu_backend_options o;
    o.n_ctx = 32; o.n_seq_max = 1; o.n_ubatch = 16;
    o.repeatable = true; o.graphs = false;
    o.experts_ram_pct = 0; o.experts_vram_pct = pct; o.rhelper_verity = true;
    return o;
}
std::vector<float> step(q4::backend & b, int32_t seq, const std::vector<int32_t> & ids) {
    q4::seq_input in; in.n = ids.size(); in.tokens = ids.data();
    std::vector<float> result;
    q4::append_options a; a.logits = q4::logits_mode::last; a.logits_out = &result;
    b.append(seq, in, a);
    return result;
}
struct Child {
    pid_t pid;
    ~Child() { if (pid > 0) { ::kill(pid, SIGKILL); ::waitpid(pid, nullptr, 0); } }
};
}
int main(int argc, char ** argv) {
    try {
        ::setenv("MAYA_Q4_GPU_CALIBRATE", "0", 1);
        if (argc == 4 && std::string(argv[1]) == "serve") {
            ::alarm(120);
            auto m = q4::model::load_verity(argv[2]);
            q4::run_gpu_rhelper_serve(*m, options(0), argv[3]);
            return 0;
        }
        if (!q4t::verity_enabled() || !std::filesystem::exists("bench/qwen4moe/q4tiny-full.gguf")) return 77;
        q4t::verity_fixture fixture("bench/qwen4moe/q4tiny-full.gguf");
        auto m = q4::model::load_verity(fixture.path);
        for (int pct : {0, 50}) {
            auto opt = options(pct);
            auto reference = q4::make_gpu_backend(*m, opt);
            const auto rs = reference->seq_new();
            const std::string name = "q4-full-identity-" + std::to_string(::getpid()) + "-" + std::to_string(pct);
            const pid_t pid = ::fork(); require(pid >= 0, "fork failed");
            if (!pid) {
                ::execl(argv[0], argv[0], "serve", fixture.path.c_str(), name.c_str(), static_cast<char *>(nullptr));
                ::_exit(127);
            }
            Child peer{pid};
            opt.rhelper = name;
            auto lead = q4::make_gpu_backend(*m, opt);
            require(lead->info().rh && !lead->info().rh_dead && lead->info().rh_experts > 0,
                    "actual helper attachment was not live");
            const auto ls = lead->seq_new();
            for (const auto & ids : std::vector<std::vector<int32_t>>{{10,11,12,13,14,15,16,17,18}, {19}, {20}}) {
                const auto expected = step(*reference, rs, ids), actual = step(*lead, ls, ids);
                require(expected.size() == actual.size() && !actual.empty(), "logits shape changed");
                for (size_t i = 0; i < actual.size(); ++i)
                    require(std::isfinite(actual[i]) && std::fabs(actual[i] - expected[i]) <= 1e-5f * std::max(1.f, std::fabs(expected[i])),
                            "whole helper forward logits differ from ordinary local execution");
            }
            require(!lead->info().rh_dead && lead->counters().rh_lookups > 0,
                    "parity was vacuous or silently used local failover");
            lead.reset();
            int status = 0;
            require(::waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
                    "actual helper process failed");
            peer.pid = -1;
        }
        std::puts("whole GGUF helper forward: PASS (exec peer; all-remote/mixed; prefill/decode; no failover)");
        return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
#else
int main() { return 77; }
#endif