// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Real backend/forward on CPU-emulated devices; a test IPC peer only publishes
// the complement, so a routed job times out and must fail over permanently.
#include "q4_dev.h"
#include "q4_model.h"
#include "q4_rhelper.h"
#include "q4t_verity.h"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#if defined(Q4T_HAS_VERITY)
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
namespace {
void require(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
template<class F> void await(F ready) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!ready()) {
        require(std::chrono::steady_clock::now() < end, "test peer deadline expired");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}
struct Child {
    pid_t pid;
    ~Child() { if (pid > 0) { ::kill(pid, SIGKILL); ::waitpid(pid, nullptr, 0); } }
};
struct Observer {
    int fd = -1;
    q4::Q4RhHdr * h = nullptr;
    explicit Observer(const std::string & name) {
        fd = ::shm_open(("/" + name).c_str(), O_RDWR, 0600);
        require(fd >= 0, "observer open failed");
        h = static_cast<q4::Q4RhHdr *>(::mmap(nullptr, sizeof(*h), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
        require(h != MAP_FAILED, "observer map failed");
    }
    ~Observer() { ::munmap(h, sizeof(*h)); ::close(fd); }
};
std::vector<float> step(q4::backend & b, int32_t s) {
    const int32_t tok = 10;
    q4::seq_input in; in.n = 1; in.tokens = &tok;
    std::vector<float> out;
    q4::append_options a; a.logits = q4::logits_mode::last; a.logits_out = &out;
    b.append(s, in, a);
    return out;
}
}
int main() {
    const char * path = "bench/qwen4moe/q4tiny-full.gguf";
    if (!std::filesystem::exists(path) || !q4t::verity_enabled()) return 77;
    try {
        ::setenv("MAYA_Q4_RHELPER_JOB_TIMEOUT_MS", "100", 1);
        ::setenv("MAYA_Q4_GPU_CALIBRATE", "0", 1);
        q4t::verity_fixture fixture(path);
        auto m = q4::model::load_verity(fixture.path);
        // Force static linking of the emulator; never construct a real GPU.
        { auto ops = q4::make_gpu_dev_ops({}); require(bool(ops), "emulator missing"); }
        q4::gpu_backend_options opt;
        opt.n_ctx = 32; opt.n_seq_max = 1; opt.n_ubatch = 2;
        opt.repeatable = true; opt.graphs = false;
        opt.experts_vram_pct = 0; opt.experts_ram_pct = 0;
        opt.rhelper_verity = true;
        auto reference = q4::make_gpu_backend(*m, opt);
        require(!reference->info().rh && !reference->info().rh_dead, "feature-off state changed");
        const auto expected = step(*reference, reference->seq_new());
        for (int mode = 0; mode < 3; ++mode) {
            const auto name = "maya-q4-status-" + std::to_string(::getpid()) + "-" + std::to_string(mode);
            const pid_t pid = ::fork(); require(pid >= 0, "fork failed");
            if (pid == 0) {
                ::alarm(60);
                q4::Q4RhRegion r;
                std::string error;
                const auto & hp = m->hp();
                auto peer_model = q4::model::load_verity(fixture.path);
                const auto proof = q4::q4_rh_identity(*peer_model, opt);
                if (!r.open_helper(name, hp.n_layer, hp.n_expert, hp.n_embd, hp.n_expert_used[0], 30, error, &proof)) ::_exit(2);
                await([&] { return r.hdr->identity_accepted.load(std::memory_order_acquire) != 0; });
                await([&] { return r.hdr->bits_ready.load(std::memory_order_acquire) != 0; });
                const size_t count = size_t(r.cfg.total_layers()) * r.cfg.n_exp;
                for (size_t n=0; n<count; ++n) r.helper_mask[n] = !r.lead_vram_mask[n];
                r.hdr->helper_ready.store(1, std::memory_order_release);
                await([&] { return r.hdr->quit.load(std::memory_order_acquire) != 0; });
                r.close(); ::_exit(0);
            }
            Child peer{pid};
            opt.rhelper = name;
            auto b = q4::make_gpu_backend(*m, opt);
            require(b->info().rh && !b->info().rh_dead, "healthy attachment missing");
            Observer observe(name);
            const auto held = b->info().rh_experts;
            require(held > 0, "test needs a remote complement");
            if (mode == 0) observe.h->dead.store(1, std::memory_order_release);
            if (mode == 1) observe.h->quit.store(1, std::memory_order_release);
            const int32_t s = b->seq_new();
            if (mode != 2) require(b->info().rh_dead, "idle terminal flag missing from backend info");
            const auto actual = step(*b, s); // mode 2: real timeout and drive-tier recomputation
            require(b->info().rh_dead, "timeout/failure missing from backend info");
            require(actual.size() == expected.size(), "fallback logits shape changed");
            for (size_t n=0; n<actual.size(); ++n)
                require(std::isfinite(actual[n]) && actual[n] == expected[n], "fallback differs from feature-off logits");
            // Deliberately clear peer flags: observed terminal backend state must
            // not revive, including across counters and sequence resets.
            observe.h->dead.store(0, std::memory_order_release);
            observe.h->quit.store(0, std::memory_order_release);
            (void)b->counters(); b->seq_clear(s);
            require(b->info().rh_dead && b->info().rh_experts == held, "terminal state/history reset");
            const auto jobs = observe.h->job_seq.load();
            (void)step(*b, s);
            require(observe.h->job_seq.load() == jobs, "terminal helper received a new job");
            observe.h->quit.store(1, std::memory_order_release);
            int status = 0;
            require(::waitpid(pid, &status, 0) == pid, "waitpid failed"); peer.pid = -1;
            require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "test peer failed");
        }
        std::puts("helper terminal backend status: PASS (idle dead/quit, timeout, sticky resets, feature-off bit parity)");
        return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
#else
int main() { return 77; }
#endif