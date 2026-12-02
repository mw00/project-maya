// CPU-only unit test for speculative verify-window commit count & forced() invariants
// (matching decode_dflash in src/core/glm_dflash.cu and decode_spec_pipe in src/core/glm_mtp.cu).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

struct CommitResult {
    int keep = 0;
    int32_t y2 = -1;
    int32_t last_tok = -1;
    bool more = true;
    int64_t produced = 0;
    size_t follow_consumed = 0;
    std::vector<int32_t> emitted;
};

// Mirrors the post-fix acceptance/emission commit loop in decode_dflash and decode_spec_pipe.
CommitResult run_verify_commit(int acc, const std::vector<int32_t>& out, int64_t max_new,
                               const std::function<bool(int32_t, int32_t& force_tok)>& emit_cb,
                               const std::vector<int32_t>& follow = {}) {
    CommitResult r;
    int32_t force_tok = -1;
    size_t follow_at = 0;
    auto forced = [&](int32_t sampled) -> int32_t {
        int32_t t = force_tok >= 0 ? force_tok : sampled;
        force_tok = -1;
        if (follow_at < follow.size()) t = follow[follow_at++];
        return t;
    };

    bool more = true;
    int kept = 0;
    for (; kept < acc; ++kept) {
        ++r.produced;
        const int32_t tok_k = forced(out[(size_t) kept]);
        r.last_tok = tok_k;
        r.emitted.push_back(tok_k);
        more = emit_cb(tok_k, force_tok) && r.produced < max_new;
        if (!more) break;
        if (force_tok >= 0) {
            ++kept;
            break;
        }
    }
    r.keep = 1 + kept;
    r.y2 = more ? forced(out[(size_t) r.keep - 1]) : -1;
    r.more = more;
    r.follow_consumed = follow_at;
    return r;
}

}  // namespace

int main() {
    const std::vector<int32_t> out = {10, 20, 30, 40, 50};

    // 1. Normal full acceptance (acc=3, no stop, no force): commits 1+3=4 rows, emits bonus y2=out[3]=40.
    {
        auto r = run_verify_commit(3, out, 100, [](int32_t, int32_t&) { return true; });
        check(r.more && r.keep == 4 && r.y2 == 40 && r.produced == 3 && r.emitted.size() == 3, "normal full acceptance");
    }

    // 2. EOS / PAUSE / STOP at every mid-window offset k=0..2: commits ONLY 1+k rows (pos == full - 1),
    //    never commits the terminating token, never calls forced() on unused y2!
    for (int stop_k = 0; stop_k < 3; ++stop_k) {
        int seen = 0;
        const std::vector<int32_t> follow = {10, 20, 30, 40, 50};
        auto r = run_verify_commit(3, out, 100, [&](int32_t, int32_t&) { return (++seen) <= stop_k; }, follow);
        // full_emitted_in_round = 1 (anchor y) + (stop_k + 1) = stop_k + 2; pos_delta = keep = stop_k + 1 == full - 1
        check(!r.more, "mid-window stop sets more=false");
        check(r.keep == 1 + stop_k, "mid-window stop commits 1+k rows");
        check(r.y2 == -1, "mid-window stop skips unused y2");
        check(r.last_tok == out[(size_t) stop_k], "mid-window stop updates last_tok");
        check(r.follow_consumed == (size_t) (stop_k + 1), "mid-window stop does not over-consume follow");
    }

    // 3. max_new reached mid-window at k=1 (max_new=2): commits 1+1=2 rows (pos == full - 1).
    {
        auto r = run_verify_commit(3, out, 2, [](int32_t, int32_t&) { return true; });
        check(!r.more && r.keep == 2 && r.y2 == -1 && r.produced == 2 && r.last_tok == 20, "max_new mid-window");
    }

    // 4. Forced token (think_budget) mid-window at k=1 with more==true: commits 1+(1+1)=3 rows, y2==forced(999).
    {
        auto r = run_verify_commit(3, out, 100, [](int32_t tok, int32_t& ft) {
            if (tok == 20) ft = 999;
            return true;
        });
        check(r.more && r.keep == 3 && r.y2 == 999 && r.produced == 2 && r.last_tok == 20, "forced token mid-window");
    }

    // 5. Forced token colliding with max_new on the same token (k=1, max_new=2): stops cleanly without extra commit.
    {
        auto r = run_verify_commit(3, out, 2, [](int32_t tok, int32_t& ft) {
            if (tok == 20) ft = 999;
            return true;
        });
        check(!r.more && r.keep == 2 && r.y2 == -1 && r.produced == 2 && r.last_tok == 20, "forced token colliding with max_new");
    }

    std::printf("glm_verify_commit_test: all 5 cases passed\n");
    return 0;
}
