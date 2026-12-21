// tests/hy4_chats_max_test.cpp - how many requests at once (hy4_chats_max.hpp): the most there may be, as many as the VRAM holds
// and the line that says so; each place's Engram rows its own (hy4_eg_sets.hpp); no test's fault in a normal start
#include <cstdio>
#include <cstring>
#include <vector>

#include "hy4_eg_sets.hpp"

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

using namespace hy4;

// a plan over plain VRAM: n - 1 further caches of `per` bytes in `room`
static ChatsFit fit_in(int asked, long long room, long long per, int& asks) {
    return chats_fit(asked, [&](int n) {
        ++asks;
        const bool ok = (n - 1) * per <= room;
        return ChatsPlan{ok, true, ok ? "" : "no room for " + std::to_string(n)};
    });
}

static int cap() {
    CHECK(kChatsMax == 8);
    for (int n = 1; n <= 8; ++n) CHECK(chats_refused(n).empty());
    for (int n : {0, -1, 9, 100}) {
        const std::string why = chats_refused(n);
        CHECK(why.find(std::to_string(n) + " chats") == 0 && why.find("1 to 8") != std::string::npos);
    }
    return 0;
}

static int fit() {
    int asks = 0;
    ChatsFit f = fit_in(8, 700, 100, asks);          // all of them, at the first try
    CHECK(f.n == 8 && f.why.empty() && asks == 1 && chats_fit_note(8, f).empty());
    f = fit_in(8, 250, 100, asks);                   // three of eight: the reason is the eight's
    CHECK(f.n == 3 && f.why == "no room for 8");
    const std::string three = chats_fit_note(8, f);
    CHECK(three.find("NOTE --parallel 8 falls back to 3 on this PC's GPUs: 3 requests are answered at once") == 0 && three.find("no room for 8") != std::string::npos);
    f = fit_in(8, 99, 100, asks);                    // one of eight
    CHECK(f.n == 1 && chats_fit_note(8, f).find("NOTE --parallel 8 falls back to 1 on this PC's GPUs: one request is answered at a time - no room for 8") == 0);
    asks = 0;
    f = fit_in(1, 0, 100, asks);                     // one asked for: nothing to ask, nothing to say
    CHECK(f.n == 1 && asks == 0 && chats_fit_note(1, f).empty());
    asks = 0;                                        // a layout none runs on: asked once, not seven times
    f = chats_fit(8, [&](int) { ++asks; return ChatsPlan{false, false, "one GPU"}; });
    CHECK(f.n == 1 && asks == 1 && f.why == "one GPU");
    CHECK(chats_fit_note(8, f).find('\n') == std::string::npos);
    return 0;
}

// every set filled in turn: what the others hold stays, two places apart too (they shared a set when there were two)
static int sets() {
    constexpr int kModules = 3, kCap = 16, kCols = 4, kDim = 5;
    std::vector<std::vector<uint8_t>> rows((size_t) kEgSets, std::vector<uint8_t>(kModules * kCap * kCols * kDim));
    std::vector<std::vector<float>> scale((size_t) kEgSets, std::vector<float>(kModules * kCap * kCols));
    EgSet s[kEgSets];
    for (int i = 0; i < kEgSets; ++i) s[i] = EgSet{rows[(size_t) i].data(), nullptr, scale[(size_t) i].data(), kCap};
    for (int c = 0; c < kChatsMax; ++c) {
        CHECK(eg_set_of(c) > kEgPipe && eg_set_of(c) < kEgSets);
        for (int d = 0; d < c; ++d) CHECK(eg_set_of(c) != eg_set_of(d));
        for (int e = 0; e < kModules; ++e)
            for (int t = 0; t < kCap; ++t) {
                std::memset(s[eg_set_of(c)].row(e, t, kCols, kDim), 1 + c, kCols * kDim);
                for (int k = 0; k < kCols; ++k) s[eg_set_of(c)].scales(e, t, kCols)[k] = (float) (1 + c);
            }
    }
    for (int c = 0; c < kChatsMax; ++c) {
        for (uint8_t v : rows[(size_t) eg_set_of(c)]) CHECK(v == 1 + c);
        for (float v : scale[(size_t) eg_set_of(c)]) CHECK(v == (float) (1 + c));
    }
    for (int i : {0, kEgPipe})
        for (uint8_t v : rows[(size_t) i]) CHECK(v == 0);
    for (int i = 0; i < kRowSlots; ++i) {            // (Rows' slots: no chat's set, not the engine's, not each other's)
        CHECK(eg_set_of_rows(i) > kEgPipe && eg_set_of_rows(i) < kEgSets);
        for (int c = 0; c < kChatsMax; ++c) CHECK(eg_set_of_rows(i) != eg_set_of(c));
        for (int k = 0; k < i; ++k) CHECK(eg_set_of_rows(i) != eg_set_of_rows(k));
        for (uint8_t v : rows[(size_t) eg_set_of_rows(i)]) CHECK(v == 0);
    }
    // (a module's rows lie behind all of the one before, token by token)
    CHECK(s[0].row(1, 0, kCols, kDim) - s[0].row(0, 0, kCols, kDim) == kCap * kCols * kDim);
    CHECK(s[0].row(2, 3, kCols, kDim) - s[0].row(2, 2, kCols, kDim) == kCols * kDim);
    return 0;
}

// a start without --chats-test and --chats-fault passes over what the environment asks of them, every fault there is
static int faults() {
    for (int n = 1; n <= 14; ++n) {
        const std::string v = std::to_string(n);
        CHECK(chats_test_env(false, v.c_str()) == 0 && chats_test_env(true, v.c_str()) == n);
        CHECK(chats_fault_line(n).find("HY4_CHATS_BREAK=" + v + " ") != std::string::npos);
    }
    for (int n = 0; n <= 14; ++n)
        CHECK(chats_fault_never(n, false) == (n == 13 || n == 14) && chats_fault_never(n, true) == (n == 2 || n == 5 || n == 6 || n == 11));
    CHECK(rows_asked(nullptr) && rows_asked("") && rows_asked("1") && !rows_asked("0"));
    CHECK(chats_test_env(true, nullptr) == 0 && chats_test_env(true, "") == 0 && chats_test_env(true, "0") == 0);
    CHECK(chats_fault_line(0).find("TEST START") == 0 && chats_fault_line(0).find("none is set") != std::string::npos);
    return 0;
}

int main() {
    if (cap() || fit() || sets() || faults()) return 1;
    std::puts("hy4_chats_max_test: ok");
    return 0;
}
