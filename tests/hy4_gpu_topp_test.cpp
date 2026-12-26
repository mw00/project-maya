#include "../src/hy4/hy4_gpu_topp.hpp"
#include <cstdio>
#include <limits>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); return 1; } } while (0)
struct Engine {
    int slots = 1, calls = 0;
    int n_seq() const { return slots; }
    int vocab() const { return 3; }
    bool gpu_topp() const { return true; }
    bool forward_topp(int, int64_t, float, float, hy4::ToppList&, float* row, std::string& error) {
        ++calls;
        if (!row) error = "device error";
        return row != nullptr;
    }
};
struct State {
    mm3::sample::Req r;
    std::mt19937_64 rng{7};
    std::vector<int> state{5};
    int tok = 2;
    bool spec = false;
    struct { bool on = false; } lk;
};
int main() {
    using namespace hy4;
    Engine m;
    State s;
    std::string err = "unchanged";
    s.r.temperature = 1;
    s.r.top_p = .75f;
    auto ref = s.rng;
    // A null row catches accidental scans. Include a single active request on a multi-slot model.
    for (int slots : {2, 1}) for (int k : {64, 0}) {
        m.slots = slots;
        s.r.top_k = k;
        CHECK(try_topp(topp_enabled("0"), m, s, nullptr, err) == ToppStep::skip);
        if (slots > 1 || k) CHECK(try_topp(true, m, s, nullptr, err) == ToppStep::skip);
    }
    CHECK(!m.calls && s.rng == ref && err == "unchanged" && s.tok == 2 && s.state == std::vector<int>{5});
    CHECK(topp_enabled("1") && !topp_enabled("1x") && !topp_enabled(nullptr));
    CHECK(try_topp(true, m, s, nullptr, err) == ToppStep::failed && err == "device error");
    for (float x : {NAN, INFINITY, -INFINITY}) {
        float bad[] = {x, -INFINITY, -INFINITY};
        CHECK(try_topp(true, m, s, bad, err) == ToppStep::failed && err == "invalid nucleus logits");
    }
    CHECK(s.rng == ref && s.tok == 2 && s.state.size() == 1);
    float row[] = {1, 1, -INFINITY};
    ToppList c = {{1, 1}, {0, 1}};
    ToppCut cut{};
    CHECK(topp_propose(c, 1, 3, cut) && c.front().first == 0);
    CHECK(!topp_certify(c, 1, .5f, 2, 2) && !topp_certify(c, 1, .75f, 2, 3));
    CHECK(topp_certify(c, 1, .75f, 2, 2) && try_topp(true, m, s, row, err) == ToppStep::sampled);
    CHECK(s.tok == mm3::sample::draw(mm3::sample::dist_c(c, {}, {}, s.r, {}), ref) && s.rng == ref);
    c.clear();
    CHECK(!topp_fallback(c, row, 3, std::numeric_limits<float>::denorm_min()));
    for (int i = 512; i >= 0; --i) c.emplace_back(i, 1);
    CHECK(topp_propose(c, 1, 513, cut) && cut.id == 63 && !topp_certify(c, 1, .95f, 513, 64));
}
