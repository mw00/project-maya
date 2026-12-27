#include "../src/ds4/ds4_fused_peer_post_policy.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #expr); \
    std::exit(1); \
} } while (0)

using namespace maya::ds4::fused_peer_post;

static bool parse(const char* prefixed, const char* alias) {
    return enabled([&](const char* name) {
        if (std::strcmp(name, "MAYA_DS4_FUSED_PEER_POST") == 0) return prefixed;
        CHECK(std::strcmp(name, "DS4_FUSED_PEER_POST") == 0);
        return alias;
    });
}

int main() {
    CHECK(!parse(nullptr, nullptr));
    CHECK(!parse(nullptr, "0"));
    CHECK(parse(nullptr, "1"));
    CHECK(parse("1", nullptr));
    CHECK(parse("1", "0"));
    CHECK(!parse("0", "1"));
    CHECK(!parse("", "1"));
    CHECK(!parse("2", nullptr));
    CHECK(!parse(nullptr, "1x"));
    CHECK(!parse("-1", "1"));

    constexpr int rows = 16, max_dim = 8192;
    float part = 0;
    int flag = 0;  // an all-GPU answer is valid, too
    const Window ok{true, true, 2, 6, 5120, 4, true, true, true, false, false, false, &part, &flag};
    const auto can_fuse = [](const Window& w) { return eligible<float*>(w, rows, max_dim); };
    CHECK(can_fuse(ok));
    CHECK(!eligible<std::uint16_t*>(ok, rows, max_dim));
    CHECK(!eligible<int*>(ok, rows, max_dim));
    for (int nm = 0; nm <= 4; ++nm) {
        for (int t = -1; t <= rows + 1; ++t) {
            Window w = ok;
            w.nm = nm;
            w.T = t;
            CHECK(can_fuse(w) == (nm == 2 && t >= 1 && t <= rows));
        }
    }
    Window w = ok;
    w.T = 33;
    CHECK(!eligible<float*>(w, 64, max_dim));  // one bit per row
    w = ok;
    w.dim = 0;
    CHECK(!can_fuse(w));
    w.dim = 5119;
    CHECK(!can_fuse(w));
    w.dim = max_dim + 4;
    CHECK(!can_fuse(w));
    w.dim = max_dim;
    for (int hc = 0; hc <= 9; ++hc) {
        w.hc = hc;
        CHECK(can_fuse(w) == (hc >= 1 && hc <= 8));
    }
    w = ok;
    w.cpu_part = nullptr;
    CHECK(!can_fuse(w));
    w = ok;
    w.cpu_flags = nullptr;
    CHECK(!can_fuse(w));
    constexpr bool Window::* gates[] = {
        &Window::opt_in, &Window::peer_ar_ok, &Window::late, &Window::ar_post, &Window::late_post,
        &Window::hc_side, &Window::ablate_active, &Window::prefetch,
    };
    for (unsigned mask = 0; mask < 256; ++mask) {
        w = ok;
        for (unsigned i = 0; i < 8; ++i)
            if (mask & (1u << i)) w.*gates[i] = !(w.*gates[i]);
        CHECK(can_fuse(w) == (mask == 0));
    }
    std::puts("ds4_fused_peer_post_policy_test: PASS");
}
