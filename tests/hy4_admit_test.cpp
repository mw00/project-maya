// CPU-only test for B3b's admit arbiter primitives (src/hy4/hy4_model.hpp).
//
//   g++ -std=c++20 -I src tests/hy4_admit_test.cpp -o /tmp/hy4_admit_test && /tmp/hy4_admit_test
//
// These are the rules the runtime helper in hy4_main.cpp uses to rank its candidates:
// live session -> store disk catalog -> hy4_snap point.  The SQLite `parent` column is
// a disk ledger (evict / GC / touch) and is deliberately NOT an input to pick_catalog.
#include "../src/hy4/hy4_model.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace hy4;
using namespace hy4::admit;

static std::vector<int32_t> seq(std::initializer_list<int32_t> x) { return std::vector<int32_t>(x); }

int main() {
    // --- prefix_with_pics: strict prefix, picture clamp ---------------------------
    {
        const auto ids = seq({1, 2, 3, 4, 5});
        const auto cand = seq({1, 2, 3, 4});
        // strict: a shorter candidate that is a full prefix is reused; last token re-read.
        assert(prefix_with_pics(ids.data(), ids.size(), cand.data(), cand.size(), {}, {}) == 4);
        // equal lengths are NOT a prefix: ceiling is n_ids - 1.
        assert(prefix_with_pics(cand.data(), cand.size(), cand.data(), cand.size(), {}, {}) == 3);
        // a longer candidate still caps at n_ids - 1.
        assert(prefix_with_pics(cand.data(), cand.size(), ids.data(), ids.size(), {}, {}) == 3);
        // divergence at token 2.
        const auto other = seq({1, 2, 9, 4});
        assert(prefix_with_pics(ids.data(), ids.size(), other.data(), other.size(), {}, {}) == 2);
    }
    {
        const auto ids = seq({1, 2, 3, 4, 5});
        const auto cand = seq({1, 2, 3, 4});
        const std::vector<PicRef> both{{2, 0xAA}};
        const std::vector<PicRef> want_only{{2, 0xAA}, {3, 0xBB}};
        const std::vector<PicRef> have_only{{3, 0xCC}};
        // a picture on only one side past the shared point clamps back to its start.
        assert(prefix_with_pics(ids.data(), ids.size(), cand.data(), cand.size(), want_only, {}) == 2);
        assert(prefix_with_pics(ids.data(), ids.size(), cand.data(), cand.size(), {}, have_only) == 3);
        // same (start, hash) on both sides: no clamp.
        assert(prefix_with_pics(ids.data(), ids.size(), cand.data(), cand.size(), both, both) == 4);
        // same start but a different hash: clamp.
        const std::vector<PicRef> diff_hash{{2, 0xDD}};
        assert(prefix_with_pics(ids.data(), ids.size(), cand.data(), cand.size(), both, diff_hash) == 2);
    }

    // --- pick_catalog: longest, strict, picture-clamped, ring_holds --------------
    {
        const auto ids = seq({1, 2, 3, 4, 5, 6, 7, 8});
        const std::vector<PicRef> want{{2, 0xAA}};
        std::vector<CatalogCandidate> c;
        c.push_back({"short", seq({1, 2, 3}), {}});                     // 3-token prefix
        c.push_back({"long", seq({1, 2, 3, 4, 5}), {{2, 0xAA}}});      // 5-token prefix, same pic
        c.push_back({"equal", ids, {}});                               // equal length: not a prefix
        c.push_back({"diverged", seq({1, 2, 3, 9, 5}), {}});           // partial: not the ckpt's end
        c.push_back({"pic-mismatch", seq({1, 2, 3, 4, 5}), {{2, 0xFF}}}); // clamped to 2 < 5
        const auto pick = pick_catalog(ids.data(), ids.size(), want, c);
        assert(pick.index == 1 && pick.len == 5);
    }
    {
        // ties keep the first candidate (deterministic); nothing consults a parent.
        const auto ids = seq({1, 2, 3, 4});
        std::vector<CatalogCandidate> c;
        c.push_back({"first", seq({1, 2, 3}), {}});
        c.push_back({"second", seq({1, 2, 3}), {}});
        const auto pick = pick_catalog(ids.data(), ids.size(), {}, c);
        assert(pick.index == 0 && pick.len == 3);
        // an empty catalog and a single-token prompt yield no hit.
        assert(pick_catalog(ids.data(), ids.size(), {}, {}).index == -1);
        const auto one = seq({1});
        assert(pick_catalog(one.data(), one.size(), {}, c).index == -1);
    }

    // --- ranked candidates: a failed restore can fall through ------------------
    {
        const auto ids = seq({1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
        std::vector<CatalogCandidate> c;
        c.push_back({"short", seq({1, 2, 3}), {}});
        c.push_back({"mid", seq({1, 2, 3, 4, 5}), {}});
        c.push_back({"bad", seq({1, 2, 3, 4, 5, 6, 7}), {{6, 0xFF}}}); // clamped, inadmissible
        c.push_back({"long", seq({1, 2, 3, 4, 5, 6, 7, 8}), {}});
        const auto ranked = pick_catalog_ranked(ids.data(), ids.size(), {{9, 0xAA}}, c);
        assert(ranked.size() == 3);
        assert(c[ranked[0]].rid == "long" && c[ranked[1]].rid == "mid" &&
               c[ranked[2]].rid == "short");
        const auto pick = pick_catalog(ids.data(), ids.size(), {{9, 0xAA}}, c);
        assert(pick.index == (int) ranked[0] && pick.len == 8);
        // Ties are stable so a deterministic retry order remains reproducible.
        std::vector<CatalogCandidate> tie;
        tie.push_back({"first", seq({1, 2, 3}), {}});
        tie.push_back({"second", seq({1, 2, 3}), {}});
        const auto r2 = pick_catalog_ranked(seq({1, 2, 3, 4}).data(), 4, {}, tie);
        assert(r2.size() == 2 && tie[r2[0]].rid == "first" && tie[r2[1]].rid == "second");
    }


    std::printf("hy4_admit_test: PASS\n");
    return 0;
}
