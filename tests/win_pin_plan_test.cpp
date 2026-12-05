// Windows with an NVIDIA card: the pinning held under the process's budget with a margin, and the steps down after a
// refused pin (include/maya/core/win_pin_plan.hpp; no GPU).  The budget and the refusing allocation are pretended here
// with the figures the reporters' logs gave (#1366: GLM's automatic RAM tier on an RTX 3090 under Windows 10; #1378:
// maya-ik2's experts outside the VRAM tier), and a card that takes no allocation after a refusal is pretended too.
#include "maya/core/win_pin_plan.hpp"
#include "../src/core/glm_memory.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {

using namespace maya::core::winpin;
constexpr int64_t MiB = int64_t{1} << 20, GiB = int64_t{1} << 30;
int64_t gib(double g) { return (int64_t) (g * (double) GiB); }

// A pretended pinning budget: refuses a pin that takes what is held past `edge`, and after the first refusal, where
// `dies`, refuses everything (the card of #1366 and #1378).  Counts the pins tried.
struct FakePin {
    int64_t edge, held = 0;
    bool dies = false, dead = false;
    int tried = 0, refusals = 0;
    bool pin(int64_t bytes) {
        ++tried;
        if (dead || held + bytes > edge) {
            ++refusals;
            if (dies) dead = true;
            return false;
        }
        held += bytes;
        return true;
    }
    void unpin(int64_t bytes) { held -= bytes; }
    bool alive() const { return !dead; }
};

// GLM's automatic RAM tier as glm_fast_path.cu sizes it on Windows with an NVIDIA card: one class of `stride`-byte
// slots, `planned` of them, `keep` pinned above it for a moment (the room probe), under winpin::cap of the budget
// left; then pinned with pin_step_down against the pretended budget.  Returns the step's end, the slots in `n_out`.
PinStep glm_tier(uint64_t budget, uint64_t usage, int64_t planned, int64_t stride, FakePin& fp, int64_t& n_out) {
    const int64_t keep = maya::core::glmfast::pin_cap_room(false, 0, -1);   // (512 MB on NVIDIA)
    const int64_t cap_b = (int64_t) cap(budget, usage);
    int64_t n = planned;
    if (n * stride + keep > cap_b) {
        const int64_t pin_left = std::min<int64_t>(planned * stride + keep, cap_b);
        n = std::max<int64_t>(16, std::min(n, maya::core::glmfast::pin_cap_share(pin_left, keep, planned * stride, planned)));
    }
    const PinStep st = pin_step_down(n, 16, stride,
        [&](int64_t m) {
            if (!fp.pin(m * stride)) return false;
            if (!fp.pin(keep)) {
                fp.unpin(m * stride);
                return false;
            }
            fp.unpin(keep);
            return true;
        },
        [&]() { return fp.alive(); });
    n_out = st.end == PinEnd::Pinned ? st.n : 0;
    return st;
}

}  // namespace

int main() {
    // 1. the margin: max(1.5 GiB, 3% of the budget left), whole 256 MiB; the cap under it
    CHECK(margin(0) == (uint64_t) (1536 * MiB) && margin((uint64_t) gib(10)) == (uint64_t) (1536 * MiB));
    CHECK(margin((uint64_t) gib(50)) == (uint64_t) (1536 * MiB));                 // (3% = 1.5 GiB)
    CHECK(margin((uint64_t) gib(75.5)) == (uint64_t) (2560 * MiB));               // (3% = 2.27 GiB, up to 2.5)
    CHECK(margin((uint64_t) gib(200)) == (uint64_t) (6144 * MiB));
    CHECK(cap_left(0) == 0 && cap_left((uint64_t) gib(1.5)) == 0 && cap_left((uint64_t) gib(1.6)) == 0);
    CHECK(cap_left((uint64_t) gib(1.75)) == (uint64_t) (256 * MiB));
    CHECK(cap(10, 20) == 0 && cap(0, 0) == 0);                                    // (usage past the budget: nothing)
    for (int64_t left = 0; left < gib(300); left += 97 * MiB + 13) {              // (never past left less 1.5 GiB)
        const uint64_t c = cap_left((uint64_t) left);
        CHECK(c % (uint64_t) (256 * MiB) == 0 && (int64_t) c + 1536 * MiB <= std::max<int64_t>(left, 1536 * MiB));
        CHECK((int64_t) c <= left - left / 100 * 3 || c == 0);
    }
    CHECK(experts_cap((uint64_t) gib(62), (uint64_t) GiB) == (uint64_t) gib(59));
    CHECK(experts_cap((uint64_t) gib(2), (uint64_t) GiB) == 0);

    // 2. the reporters' budgets, each against where its pin was refused (the edge): the plan stays under it
    {   // #1366, RTX 3090, Windows 10: budget 62.07 GB, 20.39 in use (41.68 left).  The automatic tier (41.00 and the
        // 512 MB room above it, sized to 41.50 probed) did not allocate; set by hand, the same 41.00 + 0.50 did in
        // another start - the point of refusal moves by some hundred MB.  The edge is put at 41.25 here: under what the
        // old sizing asked, over what the hand-set one held at its tier's pin
        const uint64_t b = (uint64_t) gib(62.07), u = (uint64_t) gib(20.39);
        const int64_t stride = 8661 * 1000;   // (GLM-5.3-Flash Maya-M: 5083 slots in 41.00 GB)
        FakePin fp{gib(41.25)};
        fp.dies = true;
        int64_t n = 0;
        const PinStep st = glm_tier(b, u, 13248, stride, fp, n);
        CHECK(st.end == PinEnd::Pinned && st.refused < 0 && fp.refusals == 0 && st.tries == 1);
        CHECK(n * stride + 512 * MiB <= (int64_t) cap(b, u) && n * stride >= gib(39));   // (39.5 GB: 1.5 GB of margin)
        // v1.1.89's sizing (the budget left, no margin) asked for the whole of it: refused, and the card then dead
        FakePin old{gib(41.25)};
        old.dies = true;
        const int64_t left = (int64_t) (b - u);
        const int64_t n_old = maya::core::glmfast::pin_cap_share(left / (256 * MiB) * (256 * MiB), 512 * MiB,
                                                                  13248 * stride, 13248);
        CHECK(!(old.pin(n_old * stride) && old.pin(512 * MiB)) && !old.alive());
    }
    {   // #1378, maya-ik2 on the same PC (v1.1.90): refused at 61.9 of 62.0 GiB left; on an RTX PRO 5000 at 74.9 of
        // 75.5 GiB left - the experts' share and IK2_PIN_ROOM_MB (1024) pinned after them stay under each edge
        const double cases[][2] = {{62.0, 61.9}, {75.5, 74.9}, {41.68, 41.25}};
        for (const auto& cs : cases) {
            const double left = cs[0], edge = cs[1];
            const int64_t ex = (int64_t) experts_cap((uint64_t) gib(left), (uint64_t) GiB);
            CHECK(ex > 0 && ex + GiB <= gib(edge) - 512 * MiB);   // (half a GiB under the edge at least)
            FakePin fp{gib(edge)};
            fp.dies = true;
            int64_t pinned = 0;   // (the experts pinned a run of 256 MiB at a time up to their share, then the room)
            while (pinned + 256 * MiB <= ex && fp.pin(256 * MiB)) pinned += 256 * MiB;
            CHECK(fp.alive() && fp.pin(GiB) && fp.refusals == 0 && pinned + 256 * MiB > ex);
        }
        // an RTX 3050 under Windows 11 (the #1366 measurement): budget 46.97 GB, 0.07 in use, refused past 46.75
        CHECK((int64_t) cap((uint64_t) gib(46.97), (uint64_t) gib(0.07)) <= gib(46.75) - GiB);
    }

    // 3. steps down after a refusal, the card alive: the largest size the rule reaches under the edge
    {
        const int64_t stride = 8 * MiB;
        FakePin fp{gib(30)};
        std::vector<int64_t> asked;
        const PinStep st = pin_step_down(gib(40) / stride, 16, stride,
            [&](int64_t m) { asked.push_back(m); return fp.pin(m * stride); }, [&]() { return fp.alive(); });
        CHECK(st.end == PinEnd::Pinned && st.refused == gib(40) / stride && st.n * stride <= gib(30));
        CHECK(st.n * stride > gib(30) * 7 / 8 - stride);             // (no more lost than a 1/8 step)
        for (size_t i = 1; i < asked.size(); ++i) {
            CHECK(asked[i] < asked[i - 1]);
            CHECK((asked[i - 1] - asked[i]) * stride >= 512 * MiB);    // (at least 512 MiB a step)
            if (i <= 4) CHECK(asked[i - 1] - asked[i] <= std::max<int64_t>(asked[i - 1] / 32, 512 * MiB / stride));
        }
        CHECK(st.tries == (int) asked.size() && fp.refusals == st.tries - 1);
    }
    {   // a refusal 0.3 GiB under the tier: one step of 1/32 (1.25 GiB at 40 GiB) is enough
        const int64_t stride = 8 * MiB;
        FakePin fp{gib(39.7)};
        const PinStep st = pin_step_down(gib(40) / stride, 16, stride,
            [&](int64_t m) { return fp.pin(m * stride); }, [&]() { return fp.alive(); });
        CHECK(st.end == PinEnd::Pinned && st.tries == 2 && st.n == gib(40) / stride - gib(40) / stride / 32);
    }

    // 4. the card dead after a refusal: no smaller size is tried, the end says so; the setting named under it
    {
        const int64_t stride = 8 * MiB;
        FakePin fp{gib(30)};
        fp.dies = true;
        int calls = 0;
        const PinStep st = pin_step_down(gib(40) / stride, 16, stride,
            [&](int64_t m) { ++calls; return fp.pin(m * stride); }, [&]() { return fp.alive(); });
        CHECK(st.end == PinEnd::Dead && calls == 1 && st.tries == 1 && st.n == gib(40) / stride);
        CHECK(suggest_gb((double) (st.n * stride) / (double) GiB) == 38);
        CHECK(suggest_gb(2.5) == 1 && suggest_gb(0) == 1);
    }

    // 5. every pin refused, the card alive: down to the floor, tried once, never under it
    {
        const int64_t stride = 8 * MiB;
        std::vector<int64_t> asked;
        const PinStep st = pin_step_down(5000, 16, stride, [&](int64_t m) { asked.push_back(m); return false; },
                                         [&]() { return true; });
        CHECK(st.end == PinEnd::Floor && !asked.empty() && asked.back() == 16 && st.refused == 5000);
        int floors = 0;
        for (int64_t m : asked) {
            CHECK(m >= 16);
            floors += m == 16;
        }
        CHECK(floors == 1 && asked.size() < 60);
        // a tier asked at the floor or under it: tried once / not at all
        int calls = 0;
        CHECK(pin_step_down(16, 16, stride, [&](int64_t) { ++calls; return false; }, [] { return true; }).end == PinEnd::Floor && calls == 1);
        CHECK(pin_step_down(0, 0, stride, [&](int64_t) { ++calls; return false; }, [] { return true; }).end == PinEnd::Floor && calls == 1);
    }
    // the step itself: 1/32 for four tries, then 1/8, at least 512 MiB of slots; to the floor, then under it
    CHECK(step_less(3200, 16, 8 * MiB, 0) == 3200 - 100 && step_less(3200, 16, 8 * MiB, 4) == 2800);
    CHECK(step_less(1000, 16, 8 * MiB, 0) == 1000 - 64);            // (512 MiB of 8 MiB slots)
    CHECK(step_less(40, 16, 8 * MiB, 0) == 16 && step_less(16, 16, 8 * MiB, 0) < 16);
    CHECK(step_less(10, 1, 1 << 30, 0) == 9);                        // (slots of 1 GiB: at least one a step)

    // 6. maya-ik2's let-go after the pinning: held to the budget with no refusal nothing; any refusal the room
    CHECK(room_to_free(true, false, (uint64_t) GiB) == 0 && room_to_free(true, true, (uint64_t) GiB) == (uint64_t) GiB);
    CHECK(room_to_free(false, false, (uint64_t) GiB) == (uint64_t) GiB && room_to_free(false, true, 5) == 5);

    std::puts("Windows pinning margin and step-down checks passed (CPU only)");
    return 0;
}
