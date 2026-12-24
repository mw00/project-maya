// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// The real helper startup, stopped at the GPU factory: no runtime or GPU.
#include "q4_dev.h"
#include "q4_model.h"
#include "q4_rhelper.h"
#include "q4_dev_tiers.h"
#include "q4t_verity.h"
#include <future>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <vector>
#if defined(Q4T_HAS_VERITY)
#include <csignal>
#include <sys/wait.h>
#endif

namespace {
int factory_calls = 0;
std::vector<int> selected;
uint64_t planned_reserve = 0;
std::vector<uint64_t> planned_reserve_each;
void require(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
q4::gpu_backend_options canonical() {
    q4::gpu_backend_options o;
    o.n_seq_max = 1; o.repeatable = true; o.rhelper_verity = true; o.experts_ram_pct = 0;
    return o;
}
#if defined(Q4T_HAS_VERITY)
struct Child {
    pid_t pid;
    ~Child() { if (pid > 0) { ::kill(pid, SIGKILL); ::waitpid(pid, nullptr, 0); } }
};
template<class F> void await(F ready, const char * why) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!ready()) {
        require(std::chrono::steady_clock::now() < end, why);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}
void abandoned_wait(const q4::model & m, bool mask_ready) {
    const auto & hp = m.hp();
    const auto identity = q4::q4_rh_identity(m, canonical());
    const std::string name = "maya-q4-wait-" + std::to_string(::getpid()) + (mask_ready ? "-empty" : "-mask");
    int pipefd[2];
    require(::pipe(pipefd) == 0, "pipe failed");
    const pid_t owner = ::fork();
    require(owner >= 0, "fork failed");
    if (owner == 0) {
        q4::Q4RhRegion lead;
        std::string err;
        if (!lead.open_lead(name, hp.n_layer, hp.n_expert, hp.n_embd, hp.n_expert_used[0], 16, 0, 0, err, &identity)) ::_exit(1);
        std::fill_n(lead.lead_vram_mask, size_t(hp.n_layer) * hp.n_expert, 1);
        lead.hdr->bits_ready.store(mask_ready, std::memory_order_release);
        const char ready = 'R';
        if (::write(pipefd[1], &ready, 1) != 1) ::_exit(1);
        await([&] { return lead.hdr->identity_ready.load(std::memory_order_acquire) != 0; }, "no helper proof");
        if (!q4::q4_rh_accept_identity(lead, err)) ::_exit(1);
        for (;;) ::pause();
    }
    Child lead_child{owner};
    char ready = 0;
    require(::read(pipefd[0], &ready, 1) == 1 && ready == 'R', "lead failed to initialize");
    ::close(pipefd[0]); ::close(pipefd[1]);
    // Observe the handshake without claiming a second helper attachment.
    const int fd = ::shm_open(("/" + name).c_str(), O_RDWR, 0600);
    require(fd >= 0, "observer open failed");
    auto * hdr = static_cast<q4::Q4RhHdr *>(::mmap(nullptr, sizeof(q4::Q4RhHdr), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    require(hdr != MAP_FAILED, "observer map failed");
    const pid_t worker = ::fork();
    require(worker >= 0, "fork failed");
    if (worker == 0) {
        ::alarm(10);
        try { q4::run_gpu_rhelper_serve(m, canonical(), name); ::_exit(0); }
        catch (...) { ::_exit(1); }
    }
    Child helper{worker};
    await([&] { return hdr->identity_accepted.load(std::memory_order_acquire) != 0; }, "helper proof was not accepted");
    ::kill(owner, SIGKILL); ::waitpid(owner, nullptr, 0); lead_child.pid = -1;
    q4::Q4RhRegion replacement;
    std::string err;
    require(replacement.open_lead(name, hp.n_layer, hp.n_expert, hp.n_embd, hp.n_expert_used[0], 16, 0, 0, err), err.c_str());
    int status = 0;
    await([&] { return ::waitpid(worker, &status, WNOHANG) == worker; },
          "abandoned helper did not leave its startup/empty-complement wait");
    helper.pid = -1;
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "abandoned helper did not return cleanly");
    require(replacement.hdr->dead.load() == 0 && replacement.hdr->quit.load() == 0,
            "old helper damaged the replacement generation");
    ::munmap(hdr, sizeof(q4::Q4RhHdr)); ::close(fd);
}
#endif
}
namespace q4 {
std::unique_ptr<q4_dev_ops> make_gpu_dev_ops(const gpu_backend_options & opt) {
    ++factory_calls;
    selected = opt.devices;
    planned_reserve = opt.vram_reserve;
    planned_reserve_each = opt.vram_reserve_each;
    return nullptr; // terminate before any device/backend construction
}
}

int main(int argc, char ** argv) {
#if defined(Q4T_HAS_VERITY)
    const char * path = "bench/qwen4moe/q4tiny-full.gguf";
    if (!std::filesystem::exists(path) || !q4t::verity_enabled()) return 77;
    try {
        q4t::verity_fixture fixture(path);
        auto m = q4::model::load_verity(fixture.path);
        const auto identity = q4::q4_rh_identity(*m, canonical());
        const auto & hp = m->hp();
        if (argc > 1) {
            abandoned_wait(*m, std::string(argv[1]) == "empty");
            std::puts("helper abandoned-generation wait: PASS");
            return 0;
        }
        // The helper's scratch is a minimum, not permission to spend an
        // explicitly larger --reserve-gb floor. Observe actual factory options.
        constexpr uint64_t scratch = (512ull << 20) + 16 * (256ull << 10);
        for (const uint64_t reserve : {uint64_t(0), uint64_t(64ull << 20), scratch, uint64_t(3ull << 30)}) {
         for (const auto & reserve_each : std::vector<std::vector<uint64_t>>{
                 {}, {0}, {64ull << 20}, {scratch}, {3ull << 30}, {0, 3ull << 30}, {3ull << 30, 0}}) {
          for (const auto & devices : std::vector<std::vector<int>>{{1}, {}, {0, 1}}) {
            q4::Q4RhRegion lead;
            std::string err;
            const auto name = "maya-q4-startup-" + std::to_string(::getpid()) + "-" + std::to_string(devices.size());
            require(lead.open_lead(name, hp.n_layer, hp.n_expert, hp.n_embd, hp.n_expert_used[0], 16, 0, 0, err, &identity), err.c_str());
            lead.hdr->bits_ready.store(1, std::memory_order_release); // entire complement
            auto opt = canonical();
            opt.devices = devices;
            opt.vram_reserve = reserve;
            opt.vram_reserve_each = reserve_each;
            factory_calls = 0;
            selected.clear();
            if (devices.size() > 1 || reserve_each.size() > 1) {
                try { q4::run_gpu_rhelper_serve(*m, opt, name); }
                catch (const q4::error & e) { err = e.what(); }
            } else {
                auto result = std::async(std::launch::async, [&] {
                    try { q4::run_gpu_rhelper_serve(*m, opt, name); return std::string(); }
                    catch (const q4::error & e) { return std::string(e.what()); }
                });
                struct Stop { q4::Q4RhRegion & r; ~Stop() { r.hdr->quit.store(1, std::memory_order_release); } } stop{lead};
                await([&] { return lead.hdr->identity_ready.load(std::memory_order_acquire) != 0; }, "missing helper proof");
                require(q4::q4_rh_accept_identity(lead, err), err.c_str());
                err = result.get();
            }
            if (devices.size() > 1) {
                require(factory_calls == 0, "multi-device helper reached GPU construction");
                require(err.find("one GPU") != std::string::npos, "multi-device helper needs a clear rejection");
            } else if (reserve_each.size() > 1) {
                require(factory_calls == 0, "multi-entry reserves reached singleton GPU construction");
                require(err.find("reserve") != std::string::npos, "singleton reserve-list mismatch needs a clear rejection");
            } else {
                require(factory_calls == 1, "singleton helper did not reach factory exactly once");
                require(selected == (devices.empty() ? std::vector<int>{0} : devices),
                        "helper lost explicit singleton or did not default to runtime-local device 0");
                const uint64_t expected = std::max(q4_reserve_for_device(reserve, reserve_each, 0), scratch);
                require(planned_reserve == expected,
                        "helper reserve did not preserve max(requested reserve, scratch requirement)");
                require(planned_reserve_each == std::vector<uint64_t>{expected},
                        "helper scalar/vector reserve normalization disagrees at engine index zero");
            }
          }
         }
        }
        std::puts("helper startup device selection and reserve floor: PASS");
        return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
#else
    return 77;
#endif
}