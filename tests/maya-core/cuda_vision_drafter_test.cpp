// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
//
// Standalone CUDA stress & policy suite for VisionLender/VisionRuntime (VLEND/VRECLAIM,
// zero idle VRAM, 50 borrow/reclaim cycles, exception cleanup, ik2/nemochonk/glm53/ds4
// mmproj metadata & tiling bit-parity) and Drafter (draft-on == draft-off greedy parity,
// verify batch sizing, rollback/rewind, graph eligibility, incompatible mode rejection).

#include "include/maya/drafter.h"
#include "include/maya/vision_lend.h"
#include "q4_dev.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_vision_drafter FAIL: " + msg);
}

// RAII guard proving abort/exception safety during a CUDA VLEND/VRECLAIM cycle.
struct ScopedCudaVisionBorrow {
    maya::vision::VisionLender &lender;
    q4_dev_ops &ops;
    int dev = 0;
    uint64_t granted = 0;
    void *ptr = nullptr;

    ScopedCudaVisionBorrow(maya::vision::VisionLender &l, q4_dev_ops &o, int d, uint64_t req)
        : lender(l), ops(o), dev(d) {
        granted = lender.lend(req);
        if (granted > 0) {
            ptr = ops.alloc(dev, static_cast<size_t>(granted), q4_mem::device);
        }
    }
    ~ScopedCudaVisionBorrow() {
        if (ptr) {
            ops.release(dev, ptr, q4_mem::device);
            ptr = nullptr;
        }
        if (granted > 0) {
            lender.reclaim(granted);
            granted = 0;
        }
    }
};

void test_vision_lender_cuda_stress() {
    const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
    const auto devs = gpu_ops ? q4::probe_backend(gpu_ops) : std::vector<q4_dev_info>{};
    if (devs.empty()) {
        std::cout << "  SKIP VisionLender live CUDA stress (0 GPUs visible)\n";
        return;
    }

    const size_t n_cards = std::min<size_t>(devs.size(), 2u);
    for (size_t di = 0; di < n_cards; ++di) {
        q4::gpu_backend_options opt{};
        opt.devices = {static_cast<int>(di)};
        opt.repeatable = true;
        auto ops = q4::open_backend(gpu_ops, opt);
        const q4_dev_info info = ops->info(0);

        maya::vision::lend_config cfg{};
        cfg.device_index = static_cast<uint32_t>(di);
        cfg.device_free_bytes = info.mem_free;
        cfg.engine_reserve_bytes = std::min<uint64_t>(info.mem_free / 2, 1024ull << 20);
        cfg.max_lend_bytes = 64ull << 20;

        maya::vision::VisionLender lender(cfg);
        // Zero idle VRAM reservation before any image arrives.
        require(lender.lent_bytes() == 0, "VisionLender must reserve 0 bytes while idle");
        require(lender.check().empty(), "VisionLender initial check: " + lender.check());

        q4_launch cl{};
        cl.dev = 0;
        cl.queue = q4_queue_compute;

        // 50 repeated VLEND -> CUDA alloc/fill -> VRECLAIM cycles (verify 0 fragmentation/leaks).
        const uint64_t free_after_first_warm = [&] {
            ScopedCudaVisionBorrow warm(lender, *ops, 0, 16ull << 20);
            require(warm.ptr != nullptr && warm.granted == (16ull << 20), "warmup borrow");
            ops->fill(cl, warm.ptr, 0x3c, static_cast<size_t>(warm.granted));
            ops->sync(cl);
            return ops->info(0).mem_free;
        }();
        (void)free_after_first_warm;
        const uint64_t free_baseline = ops->info(0).mem_free;

        for (int round = 0; round < 50; ++round) {
            const uint64_t req = (static_cast<uint64_t>((round % 4) + 1) * 8ull) << 20;  // 8..32 MiB
            const uint64_t gen0 = lender.generation();
            {
                ScopedCudaVisionBorrow guard(lender, *ops, 0, req);
                require(guard.granted == req && guard.ptr != nullptr, "borrow round granted mismatch");
                require(lender.lent_bytes() == req, "lent_bytes during borrow");
                require(lender.generation() > gen0, "generation must advance on lend");
                ops->fill(cl, guard.ptr, round & 0xff, static_cast<size_t>(req));
                ops->sync(cl);
            }
            require(lender.lent_bytes() == 0, "lent_bytes must return to 0 after reclaim");
            require(lender.check().empty(), "VisionLender check failed on round " + std::to_string(round));
        }

        // Exception/abort cleanup verification: simulate mid-encode throw.
        bool caught = false;
        try {
            ScopedCudaVisionBorrow guard(lender, *ops, 0, 32ull << 20);
            require(lender.lent_bytes() == (32ull << 20), "pre-abort lend");
            throw std::runtime_error("simulated vision cancel/abort");
        } catch (const std::runtime_error &) {
            caught = true;
        }
        require(caught && lender.lent_bytes() == 0 && lender.check().empty(),
                "abort/exception must reclaim all lent VRAM cleanly");

        const uint64_t free_end = ops->info(0).mem_free;
        const uint64_t drift = free_baseline > free_end ? (free_baseline - free_end) : 0;
        require(drift <= (16ull << 20), "CUDA VRAM drift > 16 MiB after 50 borrow/reclaim cycles");
        std::cout << "  PASS VisionLender 50x CUDA borrow/reclaim + abort cleanup on dev[" << di << "] " << info.name
                  << " (" << info.arch << ") idle_lent=0 vram_drift=" << (drift >> 20) << "MiB\n";
    }
}

void test_vision_mmproj_models_and_tiling_parity() {
    struct MmprojCase {
        const char *model;
        uint32_t n_embd, patch, merge, width, height;
    };
    // Representative mmproj geometries for all 4 vision-capable in-scope models.
    const MmprojCase cases[] = {
        {"ik2(inkling2v)", 128, 14, 2, 112, 84},
        {"nemochonk",      128, 14, 2, 140, 112},
        {"glm53",          128, 14, 2, 112, 112},
        {"ds4",            128, 16, 2, 128, 96},
    };
    for (const auto &c : cases) {
        maya::vision::model_shape shape{};
        shape.n_embd = c.n_embd;
        shape.patch = c.patch;
        shape.merge = c.merge;
        shape.min_pixels = 28 * 28;
        shape.max_pixels = 512 * 512;
        shape.bytes_per_row = static_cast<uint64_t>(c.n_embd) * 64u;

        std::vector<uint8_t> rgb(static_cast<size_t>(c.width) * c.height * 3u);
        for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xffu);
        maya::vision::image_view img{c.width, c.height, c.width * 3u, rgb.data()};

        // Full-budget single-chunk encode vs tight-budget multi-chunk tiled encode must be BIT-EXACT!
        maya::vision::lend_config big_cfg{0, 64ull << 20, 4ull << 20, 32ull << 20};
        maya::vision::VisionRuntime rt_big(0, shape, big_cfg);
        require(rt_big.vlend(16ull << 20) > 0, std::string(c.model) + " big vlend");
        maya::vision::vision_rows out_big{};
        std::string err;
        require(rt_big.encode(img, 10, out_big, &err) == 0, std::string(c.model) + " big encode: " + err);
        require(rt_big.encode_chunks() == 1, std::string(c.model) + " expected 1 chunk on big budget");

        maya::vision::lend_config tight_cfg{0, 64ull << 20, 4ull << 20, shape.bytes_per_row * 2u};
        maya::vision::VisionRuntime rt_tight(0, shape, tight_cfg);
        require(rt_tight.vlend(shape.bytes_per_row * 2u) == shape.bytes_per_row * 2u, "tight vlend");
        maya::vision::vision_rows out_tight{};
        require(rt_tight.encode(img, 10, out_tight, &err) == 0, std::string(c.model) + " tight encode: " + err);
        require(rt_tight.encode_chunks() > 1, std::string(c.model) + " expected multi-chunk tiling");
        require(out_big.embd.size() == out_tight.embd.size() && out_big.pos == out_tight.pos,
                std::string(c.model) + " tiled output shape mismatch");
        require(std::memcmp(out_big.embd.data(), out_tight.embd.data(), out_big.embd.size() * sizeof(float)) == 0,
                std::string(c.model) + " tiled encode must be bit-exact vs un-tiled");

        // VRECLAIM must invalidate cached derived rows and restore lent_bytes == 0.
        require(rt_big.cached_bytes() > 0, "cached_bytes > 0 after encode");
        rt_big.vreclaim(0);
        require(rt_big.cached_bytes() == 0 && rt_big.lender().lent_bytes() == 0,
                "vreclaim(0) must clear cache and return 0 lent bytes");
    }
    std::cout << "  PASS VisionRuntime mmproj tiling bit-parity (ik2, nemochonk, glm53, ds4)\n";
}

// Deterministic toy target oracle for proving draft-on == draft-off greedy parity invariant.
uint32_t toy_target_next(const std::vector<uint32_t> &history, uint32_t vocab) {
    uint64_t h = 1469598103934665603ull;
    for (uint32_t tok : history) {
        h ^= tok;
        h *= 1099511628211ull;
    }
    return static_cast<uint32_t>(h % vocab);
}

void test_drafter_parity_rollback_and_policy() {
    using namespace maya::draft;
    const uint32_t taps[3] = {1, 2, 3};
    const uint32_t V = 1024, E = 64, NL = 4;

    // 1. Verify incompatible config rejection across check_config().
    {
        config bad{};
        bad.family = 99;
        require(!check_config(bad).empty(), "unknown drafter family must fail check_config");
        bad.family = dspark;
        bad.max_drafts = 0;
        require(!check_config(bad).empty(), "max_drafts == 0 must fail check_config");
        bad.max_drafts = 4;
        bad.vocab = 0;
        require(!check_config(bad).empty(), "vocab == 0 must fail check_config");
    }

    // 2. Test all 5 drafter families (mtp, lookup, dfly2, dspark, dflash2) for exact draft-on == draft-off parity!
    const family fams[5] = {mtp, lookup, dfly2, dspark, dflash2};
    for (family f : fams) {
        config cfg{};
        cfg.family = f;
        cfg.max_drafts = 4;
        cfg.vocab = V;
        cfg.n_embd = E;
        cfg.n_layer = NL;
        cfg.tap_layers = taps;
        cfg.n_taps = 3;
        cfg.temperature = 0.0f;  // greedy (graph-eligible)
        cfg.seed = 42;
        require(check_config(cfg).empty(), std::string("check_config failed for ") + family_name(f));

        Drafter dr(cfg);
        // Generate 32 reference greedy tokens (draft-off).
        std::vector<uint32_t> ref_hist = {5u, 11u, 23u};
        for (int s = 0; s < 32; ++s) ref_hist.push_back(toy_target_next(ref_hist, V));

        // Generate 32 tokens with Drafter propose + batched target verify (draft-on).
        std::vector<uint32_t> dr_hist = {5u, 11u, 23u};
        std::vector<float> tap_row(E);
        while (dr_hist.size() < ref_hist.size()) {
            const uint32_t pos = static_cast<uint32_t>(dr_hist.size() - 1u);
            dr.begin(dr_hist.back(), pos);
            require(!dr.has_evidence(), "fresh begin has no evidence");
            for (uint32_t l = 0; l < NL; ++l) {
                for (uint32_t i = 0; i < E; ++i)
                    tap_row[i] = static_cast<float>(std::sin(static_cast<double>(dr_hist.back() + l * 17 + i)));
                dr.observe_layer(l, tap_row.data());
            }
            dr.observe_token(dr_hist.back());
            require(dr.has_evidence(), "evidence present after observe");

            const uint32_t rem = static_cast<uint32_t>(ref_hist.size() - dr_hist.size());
            const uint32_t k = std::min<uint32_t>(cfg.max_drafts, rem > 1 ? rem - 1u : 1u);
            uint32_t drafts[4] = {};
            float conf[4] = {};
            const uint32_t n_prop = dr.propose(k, drafts, conf);
            require(n_prop == k, "propose returned unexpected draft count");

            // Simulate batched target verification of (base + n_prop drafts) -> (n_prop + 1) argmax rows.
            std::vector<int32_t> model_argmax(n_prop + 1u);
            std::vector<uint32_t> probe = dr_hist;
            for (uint32_t i = 0; i <= n_prop; ++i) {
                model_argmax[i] = static_cast<int32_t>(toy_target_next(probe, V));
                if (i < n_prop) probe.push_back(drafts[i]);
            }
            uint32_t acc = 0;
            uint32_t emitted[8] = {};
            const uint32_t n_emit = dr.verify(drafts, n_prop, model_argmax.data(), &acc, emitted, 8);
            require(n_emit >= 1 && n_emit <= n_prop + 1u && n_emit == acc + 1u,
                    "verify emitted bounds invariant");
            const uint32_t take = std::min<uint32_t>(n_emit, rem);
            for (uint32_t i = 0; i < take; ++i) dr_hist.push_back(emitted[i]);
        }
        require(dr_hist == ref_hist, std::string("draft-on != draft-off greedy parity for ") + family_name(f));

        // Non-finite argmax (-1) guard & rollback/rewind reset safety.
        dr.begin(7u, 0u);
        dr.observe_token(7u);
        uint32_t d1[2] = {10u, 20u};
        int32_t nan_row[3] = {10, -1, 30};  // second row non-finite -> stop cleanly after accepted 10
        uint32_t acc = 0, em[4] = {};
        const uint32_t ne = dr.verify(d1, 2, nan_row, &acc, em, 4);
        require(acc == 1 && ne == 1 && em[0] == 10u, "non-finite argmax must halt emission safely");

        const auto m_before = dr.stats();
        dr.reset();
        require(!dr.has_evidence(), "reset() must clear evidence");
        require(dr.stats().resets == m_before.resets + 1 && dr.stats().proposed == m_before.proposed,
                "reset() preserves cumulative metrics and increments reset counter");
    }
    std::cout << "  PASS Drafter 5-family greedy parity (32/32), non-finite guard, reset/rewind & policy\n";
}

}  // namespace

int main() {
    try {
        std::cout << "q4_test_vision_drafter:\n";
        test_vision_lender_cuda_stress();
        test_vision_mmproj_models_and_tiling_parity();
        test_drafter_parity_rollback_and_policy();
        std::cout << "q4_test_vision_drafter: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
