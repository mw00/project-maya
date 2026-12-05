// CPU-only unit test calling the shared production verify-window emission/commit helper
// (include/maya/core/glm_verify_commit.hpp) used by both Glm5Model::decode_dflash and Glm5Model::decode_spec_pipe.
#include "maya/core/glm_verify_commit.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

struct TestState {
    uint64_t sp_counter = 100;
    int64_t produced = 5;
    int last_tok = -1;
    int32_t force_tok = -1;
    std::vector<int32_t> follow;
    size_t follow_at = 0;
    size_t follow_differ = 0;
    std::vector<int32_t> emitted;

    // Matches Glm5Model::forced() in include/maya/core/glm_model.hpp.
    int32_t forced(int32_t sampled) {
        int32_t t = force_tok >= 0 ? force_tok : sampled;
        force_tok = -1;
        if (follow_at < follow.size()) {
            const int32_t f = follow[follow_at++];
            follow_differ += f != t ? 1u : 0u;
            t = f;
        }
        return t;
    }

    template <class EmitCb>
    maya::core::VerifyWindowCommit run(int acc, const std::vector<int32_t>& out, int64_t max_new, EmitCb&& cb) {
        return maya::core::commit_verify_window_tokens(
            acc, out.data(), max_new, sp_counter, produced, last_tok, force_tok,
            [this](int32_t s) { return forced(s); },
            [&](int32_t tok) {
                emitted.push_back(tok);
                return cb(tok, force_tok);
            });
    }
};

}  // namespace

int main() {
    const std::vector<int32_t> out = {10, 20, 30, 40, 50};

    // 1. Normal full acceptance (acc=3, no stop, no force): commits 1+3=4 rows, emits bonus y2=out[3]=40.
    {
        TestState st;
        st.follow = {10, 20, 31, 40, 50};
        const auto r = st.run(3, out, 100, [](int32_t, int32_t&) { return true; });
        check(r.more && r.keep == 4 && r.y2 == 40, "normal full acceptance commit/y2");
        check(st.sp_counter == 103 && st.produced == 8 && st.last_tok == 31, "normal full acceptance counters/last_tok");
        check(st.force_tok == -1 && st.follow_at == 4 && st.follow_differ == 1, "normal full acceptance follow state");
        check(st.emitted == (std::vector<int32_t>{10, 20, 31}), "normal full acceptance emitted tokens");
    }

    // 2. EOS / PAUSE / STOP at every mid-window offset k=0..2: commits ONLY 1+k rows (pos == full - 1),
    //    never commits the terminating token, never calls forced() on unused y2, and never over-consumes follow_.
    for (int stop_k = 0; stop_k < 3; ++stop_k) {
        TestState st;
        st.follow = {10, 20, 30, 40, 50};
        int seen = 0;
        const auto r = st.run(3, out, 100, [&](int32_t, int32_t&) { return (++seen) <= stop_k; });
        check(!r.more, "mid-window stop sets more=false");
        check(r.keep == 1 + stop_k, "mid-window stop commits 1+k rows");
        check(r.y2 == -1, "mid-window stop skips unused y2");
        check(st.last_tok == out[(size_t) stop_k], "mid-window stop updates last_tok");
        check(st.sp_counter == 100u + (uint64_t) (stop_k + 1), "mid-window stop advances sp.counter exactly k+1 times");
        check(st.produced == 5 + (int64_t) (stop_k + 1), "mid-window stop advances produced exactly k+1 times");
        check(st.follow_at == (size_t) (stop_k + 1), "mid-window stop does not over-consume follow");
        check(st.force_tok == -1, "mid-window stop leaves force_tok cleared");
    }

    // 3. max_new reached mid-window at k=1 (produced starts at 5, max_new=7): commits 1+1=2 rows (pos == full - 1).
    {
        TestState st;
        st.follow = {10, 20, 30, 40};
        const auto r = st.run(3, out, 7, [](int32_t, int32_t&) { return true; });
        check(!r.more && r.keep == 2 && r.y2 == -1, "max_new mid-window commit/y2");
        check(st.sp_counter == 102 && st.produced == 7 && st.last_tok == 20, "max_new mid-window counters/last_tok");
        check(st.follow_at == 2, "max_new mid-window does not over-consume follow");
    }

    // 4. Forced token (think_budget) mid-window at k=1 with more==true: commits 1+(1+1)=3 rows, y2==forced(999).
    {
        TestState st;
        const auto r = st.run(3, out, 100, [](int32_t tok, int32_t& ft) {
            if (tok == 20) ft = 999;
            return true;
        });
        check(r.more && r.keep == 3 && r.y2 == 999, "forced token mid-window commit/y2");
        check(st.sp_counter == 102 && st.produced == 7 && st.last_tok == 20, "forced token mid-window counters/last_tok");
        check(st.force_tok == -1, "forced token mid-window consumes force_tok for y2");
        check(st.emitted == (std::vector<int32_t>{10, 20}), "forced token mid-window emitted tokens");
    }

    // 5. Forced token colliding with max_new on the same token (k=1, produced 5 -> max_new=7):
    //    stops cleanly without extra commit and without consuming force_tok on unused y2.
    {
        TestState st;
        st.follow = {10, 20, 30, 40};
        const auto r = st.run(3, out, 7, [](int32_t tok, int32_t& ft) {
            if (tok == 20) ft = 999;
            return true;
        });
        check(!r.more && r.keep == 2 && r.y2 == -1, "forced token colliding with max_new commit/y2");
        check(st.sp_counter == 102 && st.produced == 7 && st.last_tok == 20, "forced collision counters/last_tok");
        check(st.force_tok == 999 && st.follow_at == 2, "forced collision skips unused y2 forced() call");
    }

    // 6. Zero accepted drafts (acc=0): emits nothing, commits 1 anchor row, returns y2=forced(out[0]).
    {
        TestState st;
        st.last_tok = 777;
        st.follow = {15, 25};
        const auto r = st.run(0, out, 100, [](int32_t, int32_t&) { return true; });
        check(r.more && r.keep == 1 && r.y2 == 15, "acc=0 commit/y2");
        check(st.sp_counter == 100 && st.produced == 5 && st.last_tok == 777, "acc=0 leaves counters/last_tok intact");
        check(st.follow_at == 1 && st.follow_differ == 1 && st.emitted.empty(), "acc=0 consumes single follow for y2");
    }

    std::printf("glm_verify_commit_test: all 6 cases passed\n");
    return 0;
}
