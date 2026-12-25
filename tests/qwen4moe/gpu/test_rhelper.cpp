// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Run the actual helper loop on CPU-emulated devices. F32 experts cannot use
// the FITQ prompt-up fast path: compare its grouped fallback with per-slot decode.
#include "q4_dev.h"
#include "q4_model.h"
#include "q4_rhelper.h"
#include "q4t_verity.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <vector>
#include <csignal>
#if defined(Q4T_HAS_VERITY)
#include <sys/wait.h>
#include <unistd.h>

namespace {
void require(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
template<class F> void await(F ready) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (!ready()) {
        require(std::chrono::steady_clock::now() < end, "helper deadline expired");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}
struct Child {
    pid_t pid;
    ~Child() { if (pid > 0) { ::kill(pid, SIGKILL); ::waitpid(pid, nullptr, 0); } }
};
}
int main() {
    const char * path = "bench/qwen4moe/q4tiny-full.gguf";
    if (!std::filesystem::exists(path) || !q4t::verity_enabled()) return 77;
    try {
        q4t::verity_fixture fixture(path);
        auto m = q4::model::load_verity(fixture.path);
        q4::gpu_backend_options opt;
        opt.n_seq_max = 1; opt.n_ctx = 32; opt.n_ubatch = 16; opt.repeatable = true;
        opt.experts_ram_pct = 0; opt.rhelper_verity = true;
        const auto identity = q4::q4_rh_identity(*m, opt);
        const auto & hp = m->hp();
        const uint32_t E = hp.n_embd, k = hp.n_expert_used[0];
        require(k > 1, "fixture must exercise multiple expert slots per token");
        // Pull the emulated backend into this standalone test's static link.
        { auto ops = q4::make_gpu_dev_ops(q4::gpu_backend_options{});
          require(ops && ops->n_devices() > 0, "emulated backend missing"); }
        q4::Q4RhRegion r;
        const std::string name = "maya-q4-fallback-" + std::to_string(::getpid());
        std::string error;
        require(r.open_lead(name, hp.n_layer, hp.n_expert, E, k, 16, 0, 0, error, &identity), error.c_str());
        // Half the experts are local, half remote; null table entries must be skipped.
        for (size_t p = 0; p < size_t(hp.n_layer) * hp.n_expert; ++p) r.lead_vram_mask[p] = p % 2 == 0;
        r.hdr->bits_ready.store(1, std::memory_order_release);
        const pid_t pid = ::fork();
        require(pid >= 0, "fork failed");
        if (pid == 0) {
            ::alarm(120);
            try {
                auto helper_model = q4::model::load_verity(fixture.path); // independent exact-FD measurement
                q4::run_gpu_rhelper_serve(*helper_model, opt, name);
                ::_exit(0);
            } catch (const std::exception & e) {
                std::fprintf(stderr, "helper child: %s\n", e.what());
                ::_exit(1);
            }
        }
        Child child{pid};
        await([&] { return r.hdr->identity_ready.load(std::memory_order_acquire) || r.hdr->dead.load(); });
        require(q4::q4_rh_accept_identity(r, error), error.c_str());
        await([&] { return r.hdr->helper_ready.load(std::memory_order_acquire) || r.hdr->dead.load(); });
        require(!r.hdr->dead.load(), "helper rejected fixture");
        uint64_t seq = 0;
        auto job = [&](int T, int first_token) {
            ++seq;
            const size_t slot = (seq - 1) % q4::kQ4RhSlots;
            for (int t = 0; t < T; ++t) {
                for (uint32_t d = 0; d < E; ++d)
                    r.slot_lat[slot][t * E + d] = float(((first_token + t + 1) * 13 + int(d) * 3) % 29 - 14) * 0.01f;
                for (uint32_t j = 0; j < k; ++j) {
                    r.slot_ids[slot][t * k + j] = int32_t((first_token + t + j) % hp.n_expert);
                    r.slot_wts[slot][t * k + j] = 1.f / float(j + 2);
                }
            }
            r.jobs[(seq - 1) % q4::kQ4RhJobSlots] = {0, T, T > 8 ? q4::kQ4RhFlagPrefill : 0u, uint32_t(slot)};
            r.hdr->job_seq.store(seq, std::memory_order_release);
            await([&] { return r.hdr->done_seq.load(std::memory_order_acquire) == seq || r.hdr->dead.load(); });
            require(!r.hdr->dead.load(), "helper failed while computing");
            return std::vector<float>(r.slot_out[slot], r.slot_out[slot] + T * E);
        };
        const auto grouped = job(9, 0);
        // Independent scalar evaluation of the selected immutable F32 tensors.
        // This checks the helper's actual semantics, not just two kernel paths
        // that could agree on the same indexing error. Only remote experts sum.
        const auto scalar = [&](int token) {
            const auto & w = m->w().layers[0];
            const uint32_t F = hp.n_ff_exp[0];
            std::vector<float> result(E, 0.f), act(F);
            for (uint32_t j = 0; j < k; ++j) {
                const uint32_t e = (token + j) % hp.n_expert;
                if (r.lead_vram_mask[e]) continue;
                const float * merged = w.ffn_gate_up_exps ? reinterpret_cast<const float *>(w.ffn_gate_up_exps->data) : nullptr;
                const float * gate = merged ? merged + size_t(e) * 2 * F * E :
                    reinterpret_cast<const float *>(w.ffn_gate_exps->data) + size_t(e) * F * E;
                const float * up = merged ? gate + size_t(F) * E :
                    reinterpret_cast<const float *>(w.ffn_up_exps->data) + size_t(e) * F * E;
                const float * down = reinterpret_cast<const float *>(w.ffn_down_exps->data) + size_t(e) * E * F;
                for (uint32_t f = 0; f < F; ++f) {
                    float g = 0, u = 0;
                    for (uint32_t d = 0; d < E; ++d) {
                        const float x = float(((token + 1) * 13 + int(d) * 3) % 29 - 14) * .01f;
                        g += gate[size_t(f) * E + d] * x; u += up[size_t(f) * E + d] * x;
                    }
                    act[f] = (g / (1.f + std::exp(-g))) * u;
                }
                for (uint32_t d = 0; d < E; ++d) {
                    float y = 0;
                    for (uint32_t f = 0; f < F; ++f) y += down[size_t(d) * F + f] * act[f];
                    result[d] += y / float(j + 2);
                }
            }
            return result;
        };
        bool nonzero = false;
        double max_delta = 0;
        for (int t = 0; t < 9; ++t) {
            const auto one = job(1, t);
            const auto reference = scalar(t);
            for (uint32_t d = 0; d < E; ++d) {
                const float a = grouped[t * E + d], b = one[d];
                nonzero |= std::fabs(b) > 1e-8;
                max_delta = std::max(max_delta, double(std::fabs(a - b)));
                require(std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= 1e-5f * std::max(1.f, std::fabs(b)),
                        "prefill fallback gathered a token row instead of an expert-slot row");
                require(std::fabs(a - reference[d]) <= 1e-5f * std::max(1.f, std::fabs(reference[d])),
                        "helper output disagrees with immutable selected-tensor scalar semantics");
            }
        }
        require(nonzero, "vacuous all-zero comparison");
        r.hdr->quit.store(1, std::memory_order_release);
        int status = 0;
        require(::waitpid(pid, &status, 0) == pid, "waitpid failed");
        child.pid = -1;
        require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "helper child failed");
        std::printf("rhelper expert-slot fallback: PASS (9-token prefill vs 9 decode jobs, k=%u, max delta %.9g)\n", k, max_delta);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
#else
int main() { return 77; }
#endif
