// Unit tests for v2.0.3 performance optimizations ported from v1.2.48:
//   1. Custom MTP draft vocabulary file loading + dynamic ring extension (MAYA_NC_MTP_DRAFT_VOCAB_FILE / _DYN)
//   2. Asymmetric 4-GPU 0-PCIe NVLink Gateway AllReduce topology detection (MAYA_TP_AR_NVGW)
//   3. Zero-Draft-Tax Tree Speculative Decoding builder & exact greedy verifier (MAYA_TREE_SPEC)

#include "q4_backend.h"
#include "q4_draft.h"
#include "src/draft/external_drafter.h"
#include "gpu/q4g_tp_allreduce.h"

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#define CHECK(cond)                                                                                     \
    do {                                                                                                \
        if (!(cond)) {                                                                                  \
            std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " << #cond << "\n";            \
            return 1;                                                                                   \
        }                                                                                               \
    } while (0)

static int test_draft_vocab_file_and_dyn() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "maya_test_vocab_ja_code.bin";
    {
        // Include out-of-range, negative, and duplicate IDs to verify sanitization.
        const std::vector<int32_t> raw_ids = {
            42000, 128, -5, 42000, 999999, 55000, 7, 128, 60000, 61000
        };
        std::ofstream ofs(tmp, std::ios::binary);
        CHECK(ofs.good());
        ofs.write(reinterpret_cast<const char *>(raw_ids.data()),
                  static_cast<std::streamsize>(raw_ids.size() * sizeof(int32_t)));
    }

    std::vector<int32_t> loaded;
    CHECK(maya::draft::DraftVocabRemap::load_vocab_file(tmp.string().c_str(), 65536u, 0u, loaded));
    CHECK(loaded.size() == 6u);
    CHECK(loaded[0] == 42000);
    CHECK(loaded[1] == 128);
    CHECK(loaded[2] == 55000);
    CHECK(loaded[3] == 7);
    CHECK(loaded[4] == 60000);
    CHECK(loaded[5] == 61000);

    maya::draft::DraftVocabRemap remap;
    remap.configure_from_env(65536u, "4", tmp.string().c_str(), "2");
    CHECK(remap.active());
    CHECK(remap.has_custom_remap());
    CHECK(remap.base_vocab() == 4u);
    CHECK(remap.dynamic_slots() == 2u);
    CHECK(remap.draft_vocab() == 6u);
    CHECK(remap.to_target_token(0) == 42000);
    CHECK(remap.to_target_token(1) == 128);
    CHECK(remap.to_target_token(2) == 55000);
    CHECK(remap.to_target_token(3) == 7);
    // Pre-seeded dynamic slots from remaining file entries.
    CHECK(remap.to_target_token(4) == 60000);
    CHECK(remap.to_target_token(5) == 61000);
    CHECK(remap.to_target_token(6) == -1);

    // Already present token must not be re-added.
    CHECK(remap.note_token(42000) == -1);
    CHECK(remap.note_token(60000) == -1);

    // New live tokens populate dynamic ring slots [4, 5] and wrap around.
    CHECK(remap.note_token(12345) == 4);
    CHECK(remap.to_target_token(4) == 12345);
    CHECK(remap.note_token(23456) == 5);
    CHECK(remap.to_target_token(5) == 23456);
    CHECK(remap.note_token(34567) == 4);
    CHECK(remap.to_target_token(4) == 34567);

    std::error_code ec;
    fs::remove(tmp, ec);
    return 0;
}

static int test_nvgw_4gpu_topology() {
    // 1. Asymmetric 4-GPU: ranks (0, 1) connected by NVLink, ranks (2, 3) PCIe-only.
    uint8_t asym[16] = {};
    asym[0 * 4 + 1] = 1u;
    asym[1 * 4 + 0] = 1u;
    const int widths[4] = {8, 16, 16, 16};  // rank 1 has wider PCIe -> should be selected as nv_gw
    const auto topo = maya::tp::tp_detect_nvgw_4gpu(4, asym, widths);
    CHECK(topo.valid);
    CHECK(topo.nv_gw == 1);
    CHECK(topo.nv_cl == 0);
    CHECK((topo.nv_p0 == 2 && topo.nv_p1 == 3) || (topo.nv_p0 == 3 && topo.nv_p1 == 2));

    // 2. Full P2P 4-GPU mesh should NOT trigger NVLink Gateway (direct P2P A2A wins).
    uint8_t full[16];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            full[i * 4 + j] = (i == j) ? 0u : 1u;
        }
    }
    CHECK(!maya::tp::tp_detect_nvgw_4gpu(4, full, widths).valid);

    // 3. Zero-P2P 4-GPU mesh should NOT trigger NVLink Gateway.
    uint8_t none[16] = {};
    CHECK(!maya::tp::tp_detect_nvgw_4gpu(4, none, widths).valid);

    // 4. Non-4-GPU counts should NOT trigger NVLink Gateway.
    CHECK(!maya::tp::tp_detect_nvgw_4gpu(2, asym, widths).valid);
    return 0;
}

static int test_zero_tax_tree_spec() {
    // 1. make_tree_topo8 bitmasks and depths.
    // Tree: 0(root) -> 1 -> 2, and 0 -> 3, 1 -> 4
    const int8_t par[5] = {-1, 0, 1, 0, 1};
    const q4::tree_topo8 t = q4::make_tree_topo8(par, 5);
    CHECK(t.active());
    CHECK(t.n == 5);
    CHECK(t.depth[0] == 0 && t.depth[1] == 1 && t.depth[2] == 2 && t.depth[3] == 1 && t.depth[4] == 2);
    CHECK(t.anc_mask[0] == 0b00001u);
    CHECK(t.anc_mask[1] == 0b00011u);
    CHECK(t.anc_mask[2] == 0b00111u);
    CHECK(t.anc_mask[3] == 0b01001u);
    CHECK(t.anc_mask[4] == 0b10011u);

    // 2. build_zero_tax_tree attaches branch when primary confidence < uncert_max.
    q4::zero_tax_tree_cfg cfg{};
    cfg.min_p       = 0.115f;
    cfg.uncert_max  = 0.72f;
    cfg.sunk_rescue = true;
    cfg.max_rows    = 7;
    cfg.max_extra   = 2;

    std::vector<int32_t> prim = {101, 202};
    std::vector<float>   sp   = {0.55f, 0.60f};
    std::vector<q4::mtp_step_top3> top3(2);
    top3[0] = {{101, 102, 103}, {0.55f, 0.30f, 0.08f}};
    top3[1] = {{202, 203, 204}, {0.60f, 0.25f, 0.05f}};

    const auto plan = q4::build_zero_tax_tree(/*pending=*/100, /*n_vocab=*/1000, prim, sp, top3, cfg);
    CHECK(plan.valid());
    CHECK(plan.chain_k == 2);
    // Expected nodes: 0:100, 1:101(p=0), 2:202(p=1), 3:102(p=0, ev=0.30), 4:203(p=1, ev=0.55*0.25=0.1375)
    CHECK(plan.input.size() == 5u);
    CHECK(plan.input[0] == 100);
    CHECK(plan.input[1] == 101);
    CHECK(plan.input[2] == 202);
    CHECK(plan.input[3] == 102);
    CHECK(plan.input[4] == 203);
    CHECK(plan.tree.parent[3] == 0);
    CHECK(plan.tree.parent[4] == 1);

    // 3. Exact greedy verification along a branch (primary rejected at root, branch node 3 accepted!).
    // argmax at node 0 = 102 (matches branch node 3), argmax at node 3 = 999 (no children -> stop).
    const std::vector<int32_t> argmax_branch = {102, 888, 777, 999, 666};
    const auto res_branch = q4::verify_tree_greedy(plan.input, plan.tree, argmax_branch);
    CHECK(res_branch.kept_drafts == 1u);
    CHECK(!res_branch.on_primary);
    CHECK(res_branch.kept_nodes.size() == 2u);
    CHECK(res_branch.kept_nodes[0] == 0 && res_branch.kept_nodes[1] == 3);
    CHECK(res_branch.emitted_tokens.size() == 2u);
    CHECK(res_branch.emitted_tokens[0] == 102 && res_branch.emitted_tokens[1] == 999);

    // 4. Exact greedy verification along primary + depth-2 branch (node 0 -> 1 -> 4).
    const std::vector<int32_t> argmax_d2 = {101, 203, 777, 888, 555};
    const auto res_d2 = q4::verify_tree_greedy(plan.input, plan.tree, argmax_d2);
    CHECK(res_d2.kept_drafts == 2u);
    CHECK(!res_d2.on_primary);
    CHECK(res_d2.kept_nodes.size() == 3u);
    CHECK(res_d2.kept_nodes[0] == 0 && res_d2.kept_nodes[1] == 1 && res_d2.kept_nodes[2] == 4);
    CHECK(res_d2.emitted_tokens.size() == 3u);
    CHECK(res_d2.emitted_tokens[0] == 101 && res_d2.emitted_tokens[1] == 203 && res_d2.emitted_tokens[2] == 555);

    // 5. High-confidence primary chain should NOT attach wasteful branches.
    std::vector<float> high_sp = {0.95f, 0.92f};
    std::vector<q4::mtp_step_top3> high_top3(2);
    high_top3[0] = {{101, 102, 103}, {0.95f, 0.03f, 0.01f}};
    high_top3[1] = {{202, 203, 204}, {0.92f, 0.05f, 0.02f}};
    const auto high_plan = q4::build_zero_tax_tree(100, 1000, prim, high_sp, high_top3, cfg);
    CHECK(!high_plan.valid());

    // 6. Sunk-cost rescue when primary is empty.
    const auto rescue_plan = q4::build_zero_tax_tree(100, 1000, {}, {}, top3, cfg);
    CHECK(rescue_plan.valid());
    CHECK(rescue_plan.chain_k >= 1);
    return 0;
}

int main() {
    if (test_draft_vocab_file_and_dyn() != 0) return 1;
    if (test_nvgw_4gpu_topology() != 0) return 1;
    if (test_zero_tax_tree_spec() != 0) return 1;
    std::cout << "test_v203_nvgw_tree_vocab: ALL PASSED\n";
    return 0;
}
