// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Real helper startup and mutual identity handshake, recording factory only;
// NEVER link/run a device implementation to exercise a wrong-weight rejection.
#include "q4_dev.h"
#include "q4_model.h"
#include "q4_rhelper.h"
#include "q4t_verity.h"
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <future>
#if defined(__linux__) && __has_include(<linux/fsverity.h>)
#define Q4_TEST_FSVERITY 1
#include <fcntl.h>
#include <linux/fsverity.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace {
std::atomic<int> factory_calls{0};
void require(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
#if defined(Q4_TEST_FSVERITY)
void enable_test_owned(const std::string & path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    require(fd >= 0, "test-owned file open failed");
    fsverity_enable_arg arg{};
    arg.version = 1; arg.hash_algorithm = 1; arg.block_size = 4096;
    const int result = ::ioctl(fd, FS_IOC_ENABLE_VERITY, &arg);
    const int e = errno;
    ::close(fd);
    if (result) throw std::runtime_error(std::string("test scratch verity failed: ") + std::strerror(e));
}
#endif
}
namespace q4 {
std::unique_ptr<q4_dev_ops> make_gpu_dev_ops(const gpu_backend_options &) {
    ++factory_calls;
    return nullptr; // no GPU runtime, context, allocation or inference
}
}

int main() {
#if defined(Q4_TEST_FSVERITY)
    const char * enable = std::getenv("MAYA_Q4_TEST_ENABLE_VERITY");
    if (!enable || std::string(enable) != "1") return 77;
    try {
        std::string dir = (std::filesystem::temp_directory_path() / "q4-helper-identity-XXXXXX").string();
        require(::mkdtemp(dir.data()), "mkdtemp failed");
        struct Cleanup { std::string p; ~Cleanup() { std::filesystem::remove_all(p); } } cleanup{dir};
        const std::string a = dir + "/lead.gguf", b = dir + "/helper.gguf";
        const std::string fixture = "bench/qwen4moe/q4tiny-full.gguf";
        require(std::filesystem::exists(fixture), "generate the tiny full GGUF first");
        std::filesystem::copy_file(fixture, a);
        std::filesystem::copy_file(fixture, b);
        // The generator's final tensor ends at EOF. Assert the edit reaches an
        // actual selected tensor below, rather than merely changing padding.
        const float changed = 12345.f;
        { std::fstream f(b, std::ios::in | std::ios::out | std::ios::binary);
          f.seekp(-std::streamoff(sizeof(changed)), std::ios::end);
          f.write(reinterpret_cast<const char *>(&changed), sizeof(changed));
          require(bool(f), "wrong-weight fixture edit failed"); }
        enable_test_owned(a); enable_test_owned(b);
        auto lead = q4::model::load_verity(a), helper = q4::model::load_verity(b);
        require(!(lead->file().verity_identity() == helper->file().verity_identity()),
                "negative control did not change immutable identity");
        const auto & ta = lead->file().tensors();
        const auto & tb = helper->file().tensors();
        require(ta.size() == tb.size(), "negative control changed tensor count");
        bool actual_weight_changed = false;
        for (size_t i = 0; i < ta.size(); ++i) {
            require(ta[i].name == tb[i].name && ta[i].shape_str() == tb[i].shape_str() && ta[i].type == tb[i].type,
                    "negative control changed model shape/type");
            actual_weight_changed |= ta[i].nbytes && std::memcmp(ta[i].data, tb[i].data, ta[i].nbytes) != 0;
        }
        require(actual_weight_changed, "negative control changed only padding, not model weights");
        const auto & hp = lead->hp();
        q4::Q4RhRegion region;
        std::string error;
        const std::string name = "q4-identity-red-" + std::to_string(::getpid());
        q4::gpu_backend_options opt;
        opt.n_seq_max = 1; opt.n_ubatch = 16; opt.repeatable = true; opt.experts_ram_pct = 0; opt.rhelper_verity = true;
        const auto identity = q4::q4_rh_identity(*lead, opt);
        require(region.open_lead(name, hp.n_layer, hp.n_expert, hp.n_embd, hp.n_expert_used[0],
                                 16, 0, q4::Q4_RH_MODE_COLD, error, &identity), error.c_str());
        region.hdr->bits_ready.store(1, std::memory_order_release); // complete complement
        try { q4::run_gpu_rhelper_serve(*helper, opt, name); }
        catch (const std::exception & e) { error = e.what(); }
        require(factory_calls == 0,
                "same-shape WRONG IMMUTABLE WEIGHTS reached GPU factory");
        require(error.find("identity") != std::string::npos, "missing explicit identity refusal diagnostic");
        std::cout << "wrong immutable model rejected before GPU factory: PASS\n";
        unsigned generation = 0;
        const auto reject = [&](q4::Q4RhIdentity proof, bool absent, bool old_wire) {
            q4::Q4RhRegion r;
            std::string why;
            const auto key = name + "-negative-" + std::to_string(++generation);
            require(r.open_lead(key, hp.n_layer, hp.n_expert, hp.n_embd, hp.n_expert_used[0],
                                16, 0, 0, why, absent ? nullptr : &proof), why.c_str());
            if (old_wire) r.hdr->version = 4;
            r.hdr->bits_ready.store(1, std::memory_order_release);
            factory_calls = 0;
            try { q4::run_gpu_rhelper_serve(*lead, opt, key); require(false, "negative proof was accepted"); }
            catch (const q4::error & e) { why = e.what(); }
            require(factory_calls == 0 && !r.hdr->helper_ready.load() && !r.hdr->identity_accepted.load(),
                    "negative proof reached GPU factory/readiness/acceptance");
            require(why.find(old_wire ? "wire schema" : "identity") != std::string::npos,
                    "negative proof produced the wrong diagnostic");
        };
        reject(identity, true, false);
        reject(identity, false, true);
        auto changed_id = identity; changed_id.schema = 2;
        // A malformed local lead manifest cannot even be published.
        q4::Q4RhRegion invalid;
        require(!invalid.open_lead(name + "-invalid", hp.n_layer, hp.n_expert, hp.n_embd, hp.n_expert_used[0],
                                   16, 0, 0, error, &changed_id), "unsupported schema was published");
        changed_id = identity; changed_id.execution = 2;
        require(!invalid.open_lead(name + "-invalid", hp.n_layer, hp.n_expert, hp.n_embd, hp.n_expert_used[0],
                                   16, 0, 0, error, &changed_id), "unsupported execution contract was published");
        changed_id = identity; ++changed_id.n_ff; reject(changed_id, false, false);
        changed_id = identity; ++changed_id.selected[0][0]; reject(changed_id, false, false);
        changed_id = identity; changed_id.asset.digest[0] ^= 1; reject(changed_id, false, false);

        auto unmeasured = q4::model::load(a); // even a protected path needs retained-FD proof, not a path assertion
        const auto reject_options = [&](const q4::model & model, q4::gpu_backend_options unsupported) {
            factory_calls = 0;
            bool refused = false;
            try { q4::run_gpu_rhelper_serve(model, unsupported, name + "-no-object"); }
            catch (const q4::error & e) { refused = std::string(e.what()).find("identity") != std::string::npos; }
            require(refused && factory_calls == 0, "unsupported options/model reached factory or lacked identity refusal");
        };
        reject_options(*unmeasured, opt);
        // These real F32 fixtures use separate gate/up tensors. Matching
        // immutable bytes do not make that layout executable by this helper.
        for (const char * layout : {"wide", "sparse"}) {
            q4t::verity_fixture separate(std::string("bench/qwen4moe/q4tiny-") + layout + ".gguf");
            auto unfused = q4::model::load_verity(separate.path);
            for (const auto & w : unfused->w().layers) {
                require(!w.ffn_gate_up_exps && w.ffn_gate_exps && w.ffn_up_exps && w.ffn_down_exps,
                        "separate-layout regression fixture is not actually unfused");
                require(w.ffn_gate_exps->type == q4::T_F32 && w.ffn_up_exps->type == q4::T_F32 &&
                        w.ffn_down_exps->type == q4::T_F32, "separate-layout fixture must be F32");
            }
            bool refused = false;
            try { (void)q4::q4_rh_identity(*unfused, opt); }
            catch (const q4::error & e) { refused = std::string(e.what()).find("fused gate/up") != std::string::npos; }
            require(refused, "separate F32 gate/up was admitted to the helper execution contract");
            factory_calls = 0;
            refused = false;
            try { q4::run_gpu_rhelper_serve(*unfused, opt, name + "-no-object"); }
            catch (const q4::error & e) { refused = std::string(e.what()).find("fused gate/up") != std::string::npos; }
            require(refused && factory_calls == 0, "separate F32 gate/up was not refused before IPC/GPU factory");
        }
        if (std::filesystem::exists("bench/qwen4moe/q4tiny-wide-F16.gguf")) {
            q4t::verity_fixture f16("bench/qwen4moe/q4tiny-wide-F16.gguf");
            auto noncanonical = q4::model::load_verity(f16.path);
            reject_options(*noncanonical, opt); // a real protected non-F32 routed model is still unsupported
        }
        auto bad = opt; bad.rhelper_verity = false; reject_options(*lead, bad);
        bad = opt; bad.repeatable = false; reject_options(*lead, bad);
        bad = opt; bad.mtp = true; reject_options(*lead, bad);
        bad = opt; bad.experts_ram_pct = 1; reject_options(*lead, bad);
        bad = opt; bad.n_seq_max = 2; reject_options(*lead, bad);
        bad = opt; bad.devices = {0, 1}; reject_options(*lead, bad);
        bad = opt; bad.devices = {-1}; reject_options(*lead, bad);
        bad = opt; bad.layer_counts = {int(hp.n_layer)}; reject_options(*lead, bad);
        bad = opt; bad.expert_hot = {0}; reject_options(*lead, bad);

        // The helper must wait for the lead's independent comparison, even
        // though its own comparison already succeeded. Test refusal AND grant.
        for (bool grant : {false, true}) {
            q4::Q4RhRegion r;
            std::string why;
            const auto key = name + (grant ? "-accepted" : "-withheld");
            require(r.open_lead(key, hp.n_layer, hp.n_expert, hp.n_embd, hp.n_expert_used[0],
                                16, 0, 0, why, &identity), why.c_str());
            r.hdr->bits_ready.store(1, std::memory_order_release);
            factory_calls = 0;
            auto future = std::async(std::launch::async, [&] {
                try { q4::run_gpu_rhelper_serve(*lead, opt, key); return std::string("unexpected success"); }
                catch (const std::exception & e) { return std::string(e.what()); }
            });
            struct Stop { q4::Q4RhRegion & r; ~Stop() { r.hdr->quit.store(1, std::memory_order_release); } } stop{r};
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            while (!r.hdr->identity_ready.load(std::memory_order_acquire)) {
                require(std::chrono::steady_clock::now() < until, "identity publication deadline");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            require(future.wait_for(std::chrono::milliseconds(50)) == std::future_status::timeout && factory_calls == 0 &&
                    !r.hdr->helper_ready.load(), "GPU factory/readiness preceded mutual identity acceptance");
            if (!grant) r.hdr->helper_identity.selected[0][0] ^= 1; // peer supplied a different resolved selection
            require(q4::q4_rh_accept_identity(r, why) == grant, "lead did not independently compare the peer manifest");
            require(future.wait_for(std::chrono::seconds(3)) == std::future_status::ready, "helper did not honor lead decision");
            const auto result = future.get();
            require(factory_calls == (grant ? 1 : 0), "factory count disagrees with mutual acceptance");
            require(!r.hdr->helper_ready.load(), "recording-only factory somehow published GPU readiness");
        }

        const char * original_strict = std::getenv("MAYA_Q4_RHELPER_STRICT");
        const std::string saved_strict = original_strict ? original_strict : "";
        const bool had_strict = original_strict != nullptr;
        struct Restore { bool had; std::string value; ~Restore() {
            if (had) ::setenv("MAYA_Q4_RHELPER_STRICT", value.c_str(), 1); else ::unsetenv("MAYA_Q4_RHELPER_STRICT");
        } } restore{had_strict, saved_strict};
        ::unsetenv("MAYA_Q4_RHELPER_STRICT");
        bad = opt; bad.rhelper = "unproven"; bad.repeatable = false; bad.experts_ram_pct = 25;
        const auto local = q4::q4_rh_lead_options(*unmeasured, bad);
        require(local.rhelper.empty() && !local.repeatable && local.experts_ram_pct == 25,
                "soft fallback did not preserve ordinary local placement/numerics");
        auto actual_multi = opt; actual_multi.rhelper = "actual-multi";
        require(q4::q4_rh_lead_options(*lead, actual_multi, 2).rhelper.empty(),
                "actual multi-device resolution did not use ordinary soft fallback");
        ::setenv("MAYA_Q4_RHELPER_STRICT", "1", 1);
        bool strict_rejected = false;
        try { (void)q4::q4_rh_lead_options(*unmeasured, bad); } catch (const q4::error &) { strict_rejected = true; }
        require(strict_rejected, "strict mode did not reject absent proof");
        strict_rejected = false;
        try { (void)q4::q4_rh_lead_options(*lead, actual_multi, 2); } catch (const q4::error &) { strict_rejected = true; }
        require(strict_rejected, "strict mode accepted actual multi-device resolution");
        bad.rhelper.clear();
        const auto off = q4::q4_rh_lead_options(*unmeasured, bad);
        require(off.experts_ram_pct == 25 && !off.repeatable, "feature-off settings were changed");
        std::cout << "identity negative proofs/options, mutual pre-factory barrier, strict/soft and feature-off: PASS\n";
        return 0;
    } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
#else
    return 77;
#endif
}