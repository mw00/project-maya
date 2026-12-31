// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/STATE.md
//
// Standalone multi-slot Q4RS / Q4RF state-cache stress & adversarial corruption
// suite (Task #8). Verifies multi-sequence slot isolation, repeated save/restore
// round-trip byte & logit identity, and fail-closed rejection of truncated,
// bad-magic, bad-version, and corrupted Q4RS/Q4RF blobs without mutating live
// slot state or leaking restore points.

#include "q4_backend.h"
#include "q4_model.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_q4rs_stress FAIL: " + msg);
}

bool same_bits(const float *a, const float *b, size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

std::vector<float> append_all(q4::backend &be, int32_t seq, const int32_t *toks, int64_t n,
                              int64_t chunk = 4, const std::vector<int64_t> &snap_at = {},
                              std::vector<q4::restore_point> *snaps = nullptr) {
    std::vector<float> rows;
    q4::seq_input in{};
    in.n = n;
    in.tokens = toks;
    q4::append_options ao{};
    ao.logits = q4::logits_mode::all;
    ao.logits_out = &rows;
    ao.chunk = chunk;
    ao.snap_at = snap_at;
    const q4::append_result r = be.append(seq, in, ao);
    if (snaps) *snaps = r.snaps;
    return rows;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        std::string model_path = "bench/qwen4moe/q4tiny-full.gguf";
        if (argc > 1 && argv[1] && argv[1][0] != '\0') {
            model_path = argv[1];
        }
        if (!std::filesystem::exists(model_path)) {
            std::cout << "SKIP q4_test_q4rs_stress: fixture absent: " << model_path << "\n";
            return 77;
        }

        std::cout << "q4_test_q4rs_stress:\n";
        auto model = q4::model::load(model_path);
        const uint32_t V = model->hp().n_vocab;

        q4::cpu_backend_options co{};
        co.n_threads = 2;
        co.n_ctx     = 256;
        co.n_seq_max = 4;
        co.n_ubatch  = 7;
        co.mtp       = false;
        auto be = q4::make_cpu_backend(*model, co);
        require(be->state_io(), "CPU backend must support state_io (Q4RS/Q4RF)");

        // 1. Interleaved 4-slot isolation: 4 distinct sequences stepped in round-robin
        // must match isolated single-slot reference logits bit-for-bit.
        std::vector<std::vector<int32_t>> streams(4, std::vector<int32_t>(18));
        for (int s = 0; s < 4; ++s) {
            for (size_t i = 0; i < streams[s].size(); ++i) {
                streams[s][i] = static_cast<int32_t>((s * 37u + i * 13u + 5u) % V);
            }
        }
        std::vector<std::vector<float>> ref_logits(4);
        for (int s = 0; s < 4; ++s) {
            auto ref_be = q4::make_cpu_backend(*model, co);
            const int32_t rseq = ref_be->seq_new();
            ref_logits[s] = append_all(*ref_be, rseq, streams[s].data(), static_cast<int64_t>(streams[s].size()), 3);
        }

        int32_t seqs[4];
        for (int s = 0; s < 4; ++s) seqs[s] = be->seq_new();

        std::vector<std::vector<float>> live_logits(4);
        for (size_t step = 0; step < 18; step += 3) {
            for (int s = 0; s < 4; ++s) {
                auto part = append_all(*be, seqs[s], streams[s].data() + step, 3, 2);
                live_logits[s].insert(live_logits[s].end(), part.begin(), part.end());
            }
        }
        for (int s = 0; s < 4; ++s) {
            require(be->seq_len(seqs[s]) == 18, "slot length mismatch");
            require(same_bits(live_logits[s].data(), ref_logits[s].data(), ref_logits[s].size()),
                    "4-slot interleaved isolation mismatch on slot " + std::to_string(s));
        }
        std::cout << "  PASS 4-slot interleaved isolation bit-exact parity\n";

        // 2. Repeated Q4RS save/restore round-trip identity (20 cycles) across slots.
        std::vector<uint8_t> base_q4rs;
        be->seq_write(seqs[0], base_q4rs);
        require(base_q4rs.size() >= 16, "Q4RS blob unexpectedly small");
        require(std::memcmp(base_q4rs.data(), "Q4RS", 4) == 0, "Q4RS magic header missing");

        std::vector<int32_t> tail_toks = {
            static_cast<int32_t>(11u % V),
            static_cast<int32_t>(29u % V),
            static_cast<int32_t>(43u % V),
        };
        be->seq_clear(seqs[3]);
        be->seq_read(seqs[3], base_q4rs.data(), base_q4rs.size());
        const auto ref_tail = append_all(*be, seqs[3], tail_toks.data(), 3, 1);

        for (int round = 0; round < 20; ++round) {
            const int32_t dst = (round % 2 == 0) ? seqs[2] : seqs[3];
            be->seq_clear(dst);
            be->seq_read(dst, base_q4rs.data(), base_q4rs.size());
            std::vector<uint8_t> again;
            be->seq_write(dst, again);
            require(again == base_q4rs, "Q4RS round-trip bytes drifted on cycle " + std::to_string(round));
            const auto got_tail = append_all(*be, dst, tail_toks.data(), 3, 1);
            require(same_bits(got_tail.data(), ref_tail.data(), ref_tail.size()),
                    "Q4RS round-trip continuation logits drifted");
        }
        std::cout << "  PASS Q4RS 20x save/restore byte & continuation bit-exact identity\n";

        // 3. Q4RF restore-point round-trip + adversarial corruption/truncation refusal.
        be->seq_clear(seqs[1]);
        std::vector<q4::restore_point> snaps;
        append_all(*be, seqs[1], streams[1].data(), 14, 4, {10}, &snaps);
        require(snaps.size() == 1 && snaps[0].pos == 10, "expected restore point at pos 10");
        std::vector<uint8_t> base_q4rf;
        be->rp_write(snaps[0].id, base_q4rf);
        require(base_q4rf.size() >= 16 && std::memcmp(base_q4rf.data(), "Q4RF", 4) == 0,
                "Q4RF magic header missing");
        be->rp_free(snaps[0].id);

        const uint64_t rp_mem_before = be->memory().restore_points;

        // Valid Q4RF reload + restore onto slot 1 reproduces reference tail from pos 10..18.
        {
            const q4::restore_point reloaded = be->rp_read(base_q4rf.data(), base_q4rf.size());
            require(reloaded.pos == 10, "reloaded Q4RF pos mismatch");
            be->seq_restore(seqs[1], reloaded.id);
            const auto got = append_all(*be, seqs[1], streams[1].data() + 10, 8, 3);
            require(same_bits(got.data(), ref_logits[1].data() + 10 * static_cast<size_t>(V), got.size()),
                    "Q4RF restored continuation mismatch");
            be->rp_free(reloaded.id);
        }
        require(be->memory().restore_points == rp_mem_before, "Q4RF leak after valid round-trip");

        // Corrupt / truncated Q4RS blobs must fail closed and leave slot 0 untouched.
        const int64_t slot0_len_before = be->seq_len(seqs[0]);
        auto expect_q4rs_reject = [&](const std::vector<uint8_t> &bad, const std::string &why) {
            bool rejected = false;
            try {
                be->seq_read(seqs[0], bad.data(), bad.size());
            } catch (const std::exception &) {
                rejected = true;
            }
            require(rejected, "Q4RS accepted corrupt input: " + why);
            require(be->seq_len(seqs[0]) == slot0_len_before, "rejected Q4RS mutated live slot: " + why);
        };

        expect_q4rs_reject({}, "empty");
        for (size_t cut : {size_t(1), size_t(3), size_t(4), size_t(8), size_t(32), base_q4rs.size() / 2, base_q4rs.size() - 1}) {
            expect_q4rs_reject(std::vector<uint8_t>(base_q4rs.begin(), base_q4rs.begin() + static_cast<ptrdiff_t>(cut)),
                               "truncated@" + std::to_string(cut));
        }
        {
            auto bad_magic = base_q4rs;
            bad_magic[0] = 'X';
            expect_q4rs_reject(bad_magic, "bad magic");
        }
        {
            auto bad_ver = base_q4rs;
            bad_ver[4] ^= 0x7F;
            expect_q4rs_reject(bad_ver, "bad version");
        }
        {
            auto trailing = base_q4rs;
            trailing.push_back(0xEE);
            expect_q4rs_reject(trailing, "trailing garbage byte");
        }

        // Verify slot 0 still produces bit-exact continuation after all rejected reads.
        const auto post_reject_tail = append_all(*be, seqs[0], tail_toks.data(), 3, 1);
        require(same_bits(post_reject_tail.data(), ref_tail.data(), ref_tail.size()),
                "slot 0 state corrupted after rejected Q4RS reads");

        // Corrupt / truncated Q4RF blobs must fail closed and leak 0 restore-point bytes.
        auto expect_q4rf_reject = [&](const std::vector<uint8_t> &bad, const std::string &why) {
            bool rejected = false;
            try {
                const auto rp = be->rp_read(bad.data(), bad.size());
                be->rp_free(rp.id);
            } catch (const std::exception &) {
                rejected = true;
            }
            require(rejected, "Q4RF accepted corrupt input: " + why);
        };
        expect_q4rf_reject({}, "empty");
        for (size_t cut : {size_t(1), size_t(4), size_t(8), size_t(64), base_q4rf.size() / 2, base_q4rf.size() - 1}) {
            expect_q4rf_reject(std::vector<uint8_t>(base_q4rf.begin(), base_q4rf.begin() + static_cast<ptrdiff_t>(cut)),
                               "truncated@" + std::to_string(cut));
        }
        {
            auto bad_magic = base_q4rf;
            bad_magic[3] = 'Z';
            expect_q4rf_reject(bad_magic, "bad magic");
        }
        {
            auto bad_ver = base_q4rf;
            bad_ver[4] ^= 0x55;
            expect_q4rf_reject(bad_ver, "bad version");
        }
        {
            auto trailing = base_q4rf;
            trailing.push_back(0xAB);
            expect_q4rf_reject(trailing, "trailing byte");
        }
        require(be->memory().restore_points == rp_mem_before, "Q4RF memory leaked after corrupt rejections");
        std::cout << "  PASS Q4RS/Q4RF corrupt/truncated refusal & zero state mutation / leaks\n";
        std::cout << "q4_test_q4rs_stress: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
