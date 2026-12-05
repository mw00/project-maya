// src/kernels/loop_adapter_test.cpp - Host unit tests for LoopCD-Hidden <think> gating,
// loop cache key derivation, and T=1 vs T=N conversation-cache / spill / file isolation.
#include "maya/qwen/core/conversation_cache.hpp"
#include "maya/qwen/core/conversation_file.hpp"
#include "maya/qwen/core/conversation_spill.hpp"
#include "maya/qwen/kernels/loop_adapter.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        ++g_checks;                                                                                  \
        if (!(cond)) {                                                                               \
            ++g_failed;                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                     \
        }                                                                                            \
    } while (0)

maya::qwen::core::SavedConversation make_saved(std::vector<int32_t> ids, uint64_t loop_key, bool cvec = true,
                                           size_t kv_bytes = 64) {
    maya::qwen::core::SavedConversation s;
    s.cvec = cvec;
    s.loop_key = loop_key;
    s.live.ids = ids;
    s.live.gdn.resize(16, uint8_t(loop_key & 0xffu));
    maya::qwen::core::ConversationKv kv;
    kv.cells = (int64_t) ids.size();
    kv.k.resize(kv_bytes, uint8_t(loop_key & 0xffu));
    kv.v.resize(kv_bytes, uint8_t((loop_key >> 8) & 0xffu));
    s.kv.push_back(std::move(kv));
    return s;
}

void test_think_mask_semantics() {
    using namespace maya::qwen::kernels;
    constexpr int32_t TS = 248068;
    constexpr int32_t TE = 248069;
    constexpr float W = 0.75f;

    // Outside -> <think> (on) -> inside (on) -> </think> (off) -> answer (off)
    // Matches vllm_looped_qwen38 compute_thinking_token_mask(default_thinking=False, include_end_token=False).
    const std::vector<int64_t> seq = {10, 20, TS, 30, 40, TE, 50, 60, TE, TS, 70, TS, 80, TE, 90};
    const std::vector<float> want = {0.0f, 0.0f, W, W, W, 0.0f, 0.0f, 0.0f, 0.0f, W, W, W, W, 0.0f, 0.0f};
    std::vector<float> got(seq.size(), -1.0f);

    const bool end_state = loop_cd_fill_omega(seq.data(), (int64_t) seq.size(), W, true, TS, TE, false, got.data());
    CHECK(!end_state);
    for (size_t i = 0; i < seq.size(); ++i) CHECK(got[i] == want[i]);
    CHECK(loop_think_state_after(seq.data(), (int64_t) seq.size(), TS, TE, false) == false);
    CHECK(loop_think_state_after(seq.data(), 4, TS, TE, false) == true);   // after [10, 20, TS, 30]
    CHECK(loop_think_state_after(seq.data(), 6, TS, TE, false) == false);  // after [..., TE]

    // Chunked prefill boundary equivalence across every chunk size 1..seq.size().
    for (size_t chunk = 1; chunk <= seq.size(); ++chunk) {
        std::vector<float> chunked(seq.size(), -1.0f);
        bool st = false;
        for (size_t pos = 0; pos < seq.size(); pos += chunk) {
            const int64_t len = (int64_t) std::min(chunk, seq.size() - pos);
            st = loop_cd_fill_omega(seq.data() + pos, len, W, true, TS, TE, st, chunked.data() + pos);
        }
        CHECK(st == end_state);
        for (size_t i = 0; i < seq.size(); ++i) CHECK(chunked[i] == want[i]);
    }

    // Speculative decode verify window accept/reject rollback semantics.
    // Suppose committed state is in_thinking=true and the drafted window is [101, </think>, 102, 103].
    const int32_t win[4] = {101, TE, 102, 103};
    float w_om[4] = {-1, -1, -1, -1};
    const bool after_all = loop_cd_fill_omega(win, 4, W, true, TS, TE, true, w_om);
    CHECK(!after_all);
    CHECK(w_om[0] == W);
    CHECK(w_om[1] == 0.0f);
    CHECK(w_om[2] == 0.0f);
    CHECK(w_om[3] == 0.0f);
    // If verifier rejects draft </think> (commit n_keep=1), thinking state stays ON.
    CHECK(loop_think_state_after(win, 1, TS, TE, true) == true);
    // If verifier accepts </think> (commit n_keep=2), thinking state turns OFF.
    CHECK(loop_think_state_after(win, 2, TS, TE, true) == false);

    // Direct (enable_thinking=false) Qwen3.8 prompt ending with <think>\n\n</think>\n\n:
    // Answer tokens after </think> all get 0.0f.
    const std::vector<int64_t> direct_prompt = {1, 2, TS, 271, TE, 271};
    const bool after_direct = loop_think_state_after(direct_prompt.data(), (int64_t) direct_prompt.size(), TS, TE, false);
    CHECK(!after_direct);
    const int32_t answer_toks[3] = {500, 501, 502};
    float ans_om[3] = {-1, -1, -1};
    CHECK(!loop_cd_fill_omega(answer_toks, 3, W, true, TS, TE, after_direct, ans_om));
    for (float v : ans_om) CHECK(v == 0.0f);

    // Unconditional legacy mode (cd_thinking=false): every token receives W.
    std::vector<float> uncond(seq.size(), -1.0f);
    CHECK(loop_cd_fill_omega(seq.data(), (int64_t) seq.size(), W, false, TS, TE, false, uncond.data()) == false);
    for (float v : uncond) CHECK(v == W);

    // Invalid think IDs (equal or negative) safely fall back to unconditional / no-op transition.
    std::vector<float> bad(seq.size(), -1.0f);
    CHECK(loop_cd_fill_omega(seq.data(), (int64_t) seq.size(), W, true, TS, TS, false, bad.data()) == false);
    for (float v : bad) CHECK(v == W);
    CHECK(loop_think_state_after(seq.data(), (int64_t) seq.size(), -1, TE, false) == false);
}

void test_loop_cache_keys() {
    using namespace maya::qwen::kernels;
    constexpr int32_t TS = 248068;
    constexpr int32_t TE = 248069;

    // Unloaded adapter always produces key 0.
    CHECK(loop_cache_key_for(false, 1, 0.0f, false, TS, TE) == 0);
    CHECK(loop_cache_key_for(false, 2, 1.0f, true, TS, TE) == 0);

    // Loaded adapter with T=1 bypass always produces key 1, invariant to LoopCD knobs.
    CHECK(loop_cache_key_for(true, 1, 0.0f, false, TS, TE) == 1);
    CHECK(loop_cache_key_for(true, 1, 1.5f, true, TS, TE) == 1);
    CHECK(loop_cache_key_for(true, 1, 0.5f, false, 10, 11) == 1);

    // Loaded adapter with T >= 2 produces keys >= 2, distinguishing passes, omega, thinking gating, and think IDs.
    const uint64_t k_t2_0_off = loop_cache_key_for(true, 2, 0.0f, false, TS, TE);
    const uint64_t k_t2_0_on = loop_cache_key_for(true, 2, 0.0f, true, TS, TE);
    const uint64_t k_t2_neg0 = loop_cache_key_for(true, 2, -0.0f, false, TS, TE);
    const uint64_t k_t2_cd_off = loop_cache_key_for(true, 2, 0.5f, false, TS, TE);
    const uint64_t k_t2_cd_on = loop_cache_key_for(true, 2, 0.5f, true, TS, TE);
    const uint64_t k_t2_cd_other_ids = loop_cache_key_for(true, 2, 0.5f, true, 100, 101);
    const uint64_t k_t2_cd1_on = loop_cache_key_for(true, 2, 1.0f, true, TS, TE);
    const uint64_t k_t3_0 = loop_cache_key_for(true, 3, 0.0f, false, TS, TE);

    CHECK(k_t2_0_off >= 2);
    CHECK(k_t2_0_off == k_t2_0_on);   // omega == 0 makes cd_thinking a no-op
    CHECK(k_t2_0_off == k_t2_neg0);   // -0.0f == +0.0f
    CHECK(k_t2_0_off != k_t2_cd_off);
    CHECK(k_t2_cd_off != k_t2_cd_on);
    CHECK(k_t2_cd_on != k_t2_cd_other_ids);
    CHECK(k_t2_cd_on != k_t2_cd1_on);
    CHECK(k_t2_0_off != k_t3_0);
}

void test_cache_and_spill_isolation() {
    using namespace maya::qwen::core;
    using namespace maya::qwen::kernels;

    const uint64_t k1 = loop_cache_key_for(true, 1, 0.0f, false, 248068, 248069);
    const uint64_t k2 = loop_cache_key_for(true, 2, 0.5f, true, 248068, 248069);
    CHECK(k1 == 1);
    CHECK(k2 >= 2);

    const std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80};
    std::vector<int32_t> extended = prompt;
    extended.push_back(90);
    const std::vector<int64_t> extended64(extended.begin(), extended.end());

    // 1. ConversationCache RAM tier isolation.
    ConversationCache cache(4 * 1024 * 1024, 4);
    CHECK(cache.put(make_saved(prompt, k1)));
    CHECK(cache.put(make_saved(prompt, k2)));
    CHECK(cache.size() == 2);

    const auto m1 = cache.best(extended64, {}, true, k1);
    const auto m2 = cache.best(extended64, {}, true, k2);
    const auto m0 = cache.best(extended64, {}, true, 0);
    CHECK(m1.tokens == (int64_t) prompt.size());
    CHECK(m2.tokens == (int64_t) prompt.size());
    CHECK(m1.serial != m2.serial);
    CHECK(m0.tokens == 0);

    // Dropping superseded entries for k1 must NOT drop k2.
    CHECK(cache.drop_superseded(extended, {}, {}, true, nullptr, k1) == 1);
    CHECK(cache.size() == 1);
    CHECK(cache.best(extended64, {}, true, k1).tokens == 0);
    CHECK(cache.best(extended64, {}, true, k2).tokens == (int64_t) prompt.size());

    // Retained KV reuse must NOT cross loop_key boundaries.
    auto make_kvs = [&]() {
        std::vector<ConversationKv> kvs(1);
        kvs[0].cells = (int64_t) prompt.size();
        kvs[0].k.resize(32, 0xaa);
        kvs[0].v.resize(32, 0xbb);
        return kvs;
    };
    cache.retain(make_kvs(), (int64_t) prompt.size(), {}, prompt, k1);
    CHECK(cache.has_reuse_for(prompt, k1));
    CHECK(!cache.has_reuse_for(prompt, k2));
    CHECK(cache.take_reuse_for(prompt, k2).kv.empty());
    cache.retain(make_kvs(), (int64_t) prompt.size(), {}, prompt, k1);
    CHECK(!cache.take_reuse_for(prompt, k1).kv.empty());

    // 2. Session file round-trip (legacy loop_key=0 vs LOOPKEY1 tail for loop_key!=0).
    const std::filesystem::path tmp_root =
        std::filesystem::temp_directory_path() / ("strata_loop_adapter_test_" + std::to_string((long long) std::rand()));
    std::error_code ec;
    std::filesystem::remove_all(tmp_root, ec);
    std::filesystem::create_directories(tmp_root, ec);

    SessionFileIdentity id;
    id.model = 0x1111222233334444ull;
    id.config = 0x5555666677778888ull;
    SessionReadLimits lim;
    lim.max_file_bytes = 64ull << 20;

    for (uint64_t lk : {uint64_t(0), k1, k2}) {
        const std::filesystem::path p = tmp_root / ("sess_" + std::to_string(lk) + ".strata");
        SavedConversation out = make_saved(prompt, lk);
        std::string err;
        size_t nbytes = 0;
        CHECK(session_file_write(p.string(), out, id, nbytes, err));
        SavedConversation in;
        size_t rbytes = 0;
        CHECK(session_file_read(p.string(), id, in, rbytes, err, lim));
        CHECK(in.loop_key == lk);
        CHECK(in.live.ids == prompt);
    }

    // 3. ConversationSpill SSD tier isolation + persistence reopen.
    const std::filesystem::path spill_dir = tmp_root / "spill";
    std::string serr;
    {
        ConversationSpill spill;
        CHECK(spill.open(spill_dir, 16ull << 20, serr, nullptr, &id));
        CHECK(spill.put(make_saved(prompt, k1), id, serr));
        CHECK(spill.put(make_saved(prompt, k2), id, serr));
        CHECK(spill.size() == 2);

        const auto b1 = spill.best(extended64, {}, true, k1);
        const auto b2 = spill.best(extended64, {}, true, k2);
        const auto b0 = spill.best(extended64, {}, true, 0);
        CHECK(b1.tokens == (int64_t) prompt.size());
        CHECK(b2.tokens == (int64_t) prompt.size());
        CHECK(b1.serial != b2.serial);
        CHECK(b0.tokens == 0);
        spill.close();
    }
    {
        // Reopen persistent spill directory and confirm loop_key metadata survived SPM2 reload.
        ConversationSpill spill;
        size_t adopted = 0;
        CHECK(spill.open(spill_dir, 16ull << 20, serr, nullptr, &id, &adopted));
        CHECK(adopted == 2);
        CHECK(spill.best(extended64, {}, true, k1).tokens == (int64_t) prompt.size());
        CHECK(spill.best(extended64, {}, true, k2).tokens == (int64_t) prompt.size());
        CHECK(spill.best(extended64, {}, true, 0).tokens == 0);
        // Supersede k1 only; k2 must remain on SSD.
        CHECK(spill.drop_superseded(extended, {}, true, k1).size() == 1);
        CHECK(spill.best(extended64, {}, true, k1).tokens == 0);
        CHECK(spill.best(extended64, {}, true, k2).tokens == (int64_t) prompt.size());
        spill.close();
    }

    std::filesystem::remove_all(tmp_root, ec);
}

}  // namespace

int main() {
    test_think_mask_semantics();
    test_loop_cache_keys();
    test_cache_and_spill_isolation();
    std::printf("loop_adapter_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
