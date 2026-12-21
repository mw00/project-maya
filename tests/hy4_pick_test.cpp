// tests/hy4_pick_test.cpp - which free conversation a request takes under --parallel (hy4_pick.hpp): by hand, the choices of two
// recorded runs again, and random ones beside a slow reference and beside MiniMax's rule
#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "../src/mm3/mm3_slots.hpp"
#include "hy4_pick.hpp"

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

using hy4::ChatView;
using hy4::pick_chat;
using Views = std::vector<ChatView>;

// ---- the rule, read from its sentence and not from the code: most reuse first, then an empty conversation, then the least
// recently used.  A chat that fits only into the first conversation (`large`) is given up last.
static bool moved(const ChatView& x) { return x.back > x.from; }   // (its tokens come out of a kept chat: all that is here goes)
static size_t lost(const ChatView& x) { return moved(x) ? x.size : x.size - x.from; }
static size_t held(const ChatView& x) { return std::max(x.from, x.back); }
static bool given_up(const ChatView& x) { return x.large && lost(x) > (moved(x) ? 0 : x.from); }
static size_t reuse(const ChatView& x) {   // (a start of under 512 tokens, a system prompt, is none: only a chat that goes on)
    const bool goes_on = !moved(x) && lost(x) == 0;
    return goes_on || held(x) >= 512 ? held(x) : 0;
}
static int n_by[8];   // how often each step decided
static int slow(const Views& v) {
    std::vector<int> left;
    for (int c = 0; c < (int) v.size(); ++c)
        if (v[(size_t) c].free) left.push_back(c);
    if (left.empty()) return -1;
    // a step keeps those that have the property, unless none has it
    auto keep = [&](int step, auto has) {
        std::vector<int> some;
        for (int c : left)
            if (has(v[(size_t) c])) some.push_back(c);
        if (some.empty() || some.size() == left.size()) return;
        left = some;
        ++n_by[step];
    };
    keep(0, [](const ChatView& x) { return !given_up(x); });
    size_t most = 0;
    for (int c : left) most = std::max(most, reuse(v[(size_t) c]));
    keep(1, [&](const ChatView& x) { return reuse(x) == most; });
    if (most > 0) keep(2, [](const ChatView& x) { return !moved(x); });   // (there already: nothing to move)
    keep(3, [](const ChatView& x) { return lost(x) == 0; });              // (empty, or continued whole)
    unsigned long long oldest = ~0ull;
    for (int c : left) oldest = std::min(oldest, v[(size_t) c].used);
    keep(4, [&](const ChatView& x) { return x.used == oldest; });
    if (left.size() > 1) ++n_by[5];   // (the first)
    const int c = left[0];
    if (v[(size_t) c].whole) return c;
    for (int o = 0; o < (int) v.size(); ++o) {   // the answer would be cut there: one with the room, nothing lost, not much more read
        const ChatView& x = v[(size_t) o];
        if (!x.free || !x.whole || !(x.kept || x.size == 0) || held(x) + 8192 < held(v[(size_t) c])) continue;
        ++n_by[6];
        return o;
    }
    return c;
}

// ---- two recorded runs: 64 requests, 32 chats of two turns, 8 and 4 conversations.  {request, the first turn's request or 0, its
// tokens, the conversation it got}, and at its end {-request, 0, the tokens then in the conversation, the conversation}
struct Ev { int rid, first, tokens, conv; };
static const std::vector<Ev> kRun8 = {
    {1, 0, 37, 0}, {2, 0, 78, 1}, {3, 0, 38, 2}, {4, 0, 301, 3}, {-1, 0, 44, 0}, {5, 0, 38, 4}, {6, 0, 3001, 5}, {-3, 0, 40, 2},
    {7, 0, 34, 6}, {-5, 0, 39, 4}, {8, 0, 69, 7}, {9, 1, 66, 0}, {10, 3, 62, 2}, {11, 5, 60, 4}, {-7, 0, 39, 6}, {12, 7, 60, 6},
    {-10, 0, 64, 2}, {-11, 0, 61, 4}, {-12, 0, 66, 6}, {-9, 0, 76, 0}, {-4, 0, 600, 3}, {13, 4, 641, 3}, {-2, 0, 377, 1}, {14, 2, 418, 1},
    {-13, 0, 740, 3}, {-6, 0, 3300, 5}, {15, 6, 3341, 5}, {-8, 0, 368, 7}, {16, 8, 409, 7}, {-14, 0, 517, 1}, {-15, 0, 3440, 5}, {-16, 0, 508, 7},
    {17, 0, 37, 4}, {18, 0, 7902, 2}, {-17, 0, 41, 4}, {19, 0, 36, 4}, {20, 0, 87, 6}, {21, 0, 41, 0}, {22, 0, 1501, 7}, {23, 0, 32, 1},
    {24, 0, 63, 3}, {25, 17, 61, 5}, {-21, 0, 62, 0}, {26, 21, 82, 0}, {-25, 0, 65, 5}, {-26, 0, 104, 0}, {-23, 0, 51, 1}, {27, 23, 67, 1},
    {-19, 0, 73, 4}, {28, 19, 96, 4}, {-27, 0, 87, 1}, {-28, 0, 131, 4}, {-22, 0, 1800, 7}, {29, 22, 1841, 7}, {-29, 0, 1940, 7}, {-18, 0, 8201, 2},
    {30, 18, 8242, 2}, {-24, 0, 362, 3}, {31, 24, 403, 3}, {-30, 0, 8341, 2}, {-31, 0, 502, 3}, {-20, 0, 386, 6}, {32, 20, 427, 6}, {-32, 0, 526, 6},
    {33, 0, 36, 5}, {34, 0, 71, 1}, {35, 0, 36, 0}, {36, 0, 2601, 4}, {37, 0, 43, 3}, {38, 0, 78, 6}, {-35, 0, 42, 0}, {39, 0, 41, 0},
    {-33, 0, 50, 5}, {40, 0, 701, 5}, {41, 35, 60, 7}, {-37, 0, 49, 3}, {42, 33, 68, 3}, {43, 37, 71, 2}, {-41, 0, 66, 7}, {-43, 0, 82, 2},
    {-42, 0, 89, 3}, {-39, 0, 68, 0}, {44, 39, 86, 0}, {-44, 0, 113, 0}, {-40, 0, 1000, 5}, {45, 40, 1041, 5}, {-36, 0, 2900, 4}, {46, 36, 2941, 4},
    {-45, 0, 1140, 5}, {-38, 0, 377, 6}, {47, 38, 418, 6}, {-46, 0, 3040, 4}, {-34, 0, 370, 1}, {48, 34, 411, 1}, {-48, 0, 510, 1}, {-47, 0, 517, 6},
    {49, 0, 45, 7}, {50, 0, 5001, 2}, {-49, 0, 55, 7}, {51, 0, 36, 7}, {52, 0, 64, 3}, {53, 0, 38, 0}, {54, 0, 9001, 1}, {-53, 0, 49, 0},
    {55, 0, 35, 0}, {56, 0, 64, 6}, {57, 49, 75, 5}, {58, 53, 67, 4}, {-57, 0, 85, 5}, {-58, 0, 78, 4}, {-51, 0, 80, 7}, {59, 51, 100, 7},
    {-55, 0, 73, 0}, {60, 55, 94, 0}, {-60, 0, 115, 0}, {-59, 0, 136, 7}, {-54, 0, 9300, 1}, {61, 54, 9341, 1}, {-50, 0, 5300, 2}, {62, 50, 5341, 2},
    {-61, 0, 9440, 1}, {-62, 0, 5440, 2}, {-52, 0, 363, 3}, {63, 52, 404, 3}, {-56, 0, 363, 6}, {64, 56, 404, 6}, {-63, 0, 503, 3}, {-64, 0, 503, 6},
};
static const std::vector<Ev> kRun4 = {
    {1, 0, 37, 0}, {2, 0, 78, 1}, {3, 0, 38, 2}, {4, 0, 301, 3}, {-1, 0, 44, 0}, {5, 1, 66, 0}, {-3, 0, 40, 2}, {6, 3, 62, 2},
    {-6, 0, 64, 2}, {-5, 0, 76, 0}, {-4, 0, 600, 3}, {7, 4, 641, 3}, {-7, 0, 740, 3}, {-2, 0, 377, 1}, {8, 2, 418, 1}, {-8, 0, 517, 1},
    {9, 0, 38, 2}, {10, 0, 3001, 0}, {-9, 0, 39, 2}, {11, 0, 34, 2}, {12, 0, 69, 1}, {13, 9, 60, 3}, {-11, 0, 39, 2}, {14, 11, 60, 2},
    {-13, 0, 61, 3}, {-14, 0, 66, 2}, {-10, 0, 3300, 0}, {15, 10, 3341, 0}, {-15, 0, 3440, 0}, {-12, 0, 368, 1}, {16, 12, 409, 1}, {-16, 0, 508, 1},
    {17, 0, 37, 3}, {18, 0, 7902, 2}, {-17, 0, 41, 3}, {19, 0, 36, 3}, {20, 0, 87, 1}, {21, 17, 61, 0}, {-21, 0, 65, 0}, {-19, 0, 73, 3},
    {22, 19, 96, 3}, {-22, 0, 129, 3}, {-18, 0, 8201, 2}, {23, 18, 8242, 2}, {-23, 0, 8341, 2}, {-20, 0, 386, 1}, {24, 20, 427, 1}, {-24, 0, 526, 1},
    {25, 0, 41, 0}, {26, 0, 1501, 3}, {27, 0, 32, 1}, {28, 0, 63, 2}, {-25, 0, 62, 0}, {29, 25, 82, 0}, {-29, 0, 104, 0}, {-27, 0, 50, 1},
    {30, 27, 66, 1}, {-30, 0, 84, 1}, {-26, 0, 1800, 3}, {31, 26, 1841, 3}, {-31, 0, 1940, 3}, {-28, 0, 362, 2}, {32, 28, 403, 2}, {-32, 0, 502, 2},
    {33, 0, 36, 1}, {34, 0, 71, 0}, {35, 0, 36, 2}, {36, 0, 2601, 3}, {-35, 0, 42, 2}, {37, 35, 60, 2}, {-33, 0, 50, 1}, {38, 33, 68, 1},
    {-37, 0, 66, 2}, {-38, 0, 89, 1}, {-36, 0, 2900, 3}, {39, 36, 2941, 3}, {-39, 0, 3040, 3}, {-34, 0, 370, 0}, {40, 34, 411, 0}, {-40, 0, 510, 0},
    {41, 0, 43, 2}, {42, 0, 78, 1}, {43, 0, 41, 0}, {44, 0, 701, 3}, {-41, 0, 49, 2}, {45, 41, 71, 2}, {-45, 0, 82, 2}, {-43, 0, 68, 0},
    {46, 43, 86, 0}, {-46, 0, 102, 0}, {-44, 0, 1000, 3}, {47, 44, 1041, 3}, {-47, 0, 1140, 3}, {-42, 0, 377, 1}, {48, 42, 418, 1}, {-48, 0, 517, 1},
    {49, 0, 45, 2}, {50, 0, 5001, 0}, {-49, 0, 55, 2}, {51, 0, 36, 2}, {52, 0, 64, 1}, {53, 49, 75, 3}, {-53, 0, 85, 3}, {-51, 0, 86, 2},
    {54, 51, 106, 2}, {-54, 0, 150, 2}, {-50, 0, 5300, 0}, {55, 50, 5341, 0}, {-55, 0, 5440, 0}, {-52, 0, 363, 1}, {56, 52, 404, 1}, {-56, 0, 503, 1},
    {57, 0, 38, 3}, {58, 0, 9001, 2}, {-57, 0, 49, 3}, {59, 0, 35, 3}, {60, 0, 64, 1}, {61, 57, 67, 0}, {-61, 0, 78, 0}, {-59, 0, 73, 3},
    {62, 59, 94, 3}, {-62, 0, 115, 3}, {-58, 0, 9300, 2}, {63, 58, 9341, 2}, {-63, 0, 9440, 2}, {-60, 0, 363, 1}, {64, 60, 404, 1}, {-64, 0, 503, 1},
};
// the choice that run was recorded with, by the tokens read again: an answer that had just ended was the cheapest to drop
static int by_length(const Views& v, size_t n) {
    int best = -1;
    size_t least = 0;
    for (int c = 0; c < (int) v.size(); ++c) {
        const ChatView& x = v[(size_t) c];
        if (!x.free) continue;
        const size_t cost = 2 * (n - x.from) + x.size - x.from;
        if (best < 0 || cost < least || (cost == least && x.used < v[(size_t) best].used)) best = c, least = cost;
    }
    return best;
}
struct Replayed { int takes = 0, same = 0, lost = 0; };
// start: so many tokens more before every chat, the same in all (0 as recorded: those texts differ from the first token on)
template <class Rule> static Replayed replay(const std::vector<Ev>& run, size_t places, Rule rule, size_t start) {
    struct Place { int chat = 0; size_t size = 0; unsigned long long used = 0; bool busy = false; };
    std::vector<Place> p(places);
    std::vector<int> at(65, -1);
    unsigned long long clock = 0;
    Replayed r;
    for (const Ev& e : run) {
        if (e.rid < 0) {
            Place& x = p[(size_t) at[(size_t) -e.rid]];
            x.busy = false, x.size = start + (size_t) e.tokens, x.used = ++clock;
            continue;
        }
        const int chat = e.first ? e.first : e.rid;
        Views v(p.size());
        for (size_t c = 0; c < p.size(); ++c) {
            if (p[c].busy) continue;
            v[c].free = true, v[c].size = p[c].size, v[c].used = p[c].used;
            const bool far = p[c].size > start + (c ? 2048 : 16384);   // (further back than its rings: none of it)
            v[c].from = p[c].chat == chat ? p[c].size : p[c].size && !far ? start : 0;
        }
        const int c = rule(v, start + (size_t) e.tokens);
        if (c < 0 || !v[(size_t) c].free) return {};
        ++r.takes, r.same += c == e.conv, r.lost += e.first && p[(size_t) c].chat != chat;
        p[(size_t) c].chat = chat, p[(size_t) c].busy = true, at[(size_t) e.rid] = c;
    }
    return r;
}

static std::string show(const Views& v) {
    std::string s;
    for (const ChatView& x : v)
        s += " {" + std::to_string(x.free) + ", " + std::to_string(x.from) + ", " + std::to_string(x.size) + ", " + std::to_string(x.used) + ", " +
             std::to_string(x.kept) + ", " + std::to_string(x.back) + ", " + std::to_string(x.whole) + ", " + std::to_string(x.large) + "}";
    return s;
}
static bool as_slow(const Views& v) {
    const int a = pick_chat(v), b = slow(v);
    if (a != b) std::fprintf(stderr, "pick_chat %d, the rule %d:%s\n", a, b, show(v).c_str());
    return a == b;
}

int main() {
    // {free, from, size, used, kept, back, whole, large}
    // ---- every chat fits into every conversation
    CHECK(pick_chat({{true, 0, 0, 0}, {true, 0, 0, 0}}) == 0);                       // (both empty: the first, it has the whole context)
    CHECK(pick_chat({{true, 0, 0, 4}, {true, 0, 0, 2}, {true, 0, 0, 3}}) == 1);      // (empty ones: the least recently used)
    CHECK(pick_chat({{true, 0, 50, 3}, {true, 0, 0, 8}, {true, 0, 0, 7}}) == 2);
    CHECK(pick_chat({{true, 17, 3000, 1}, {true, 17, 55, 9}}) == 0);                 // (a chat that has just ended stays, however short)
    CHECK(pick_chat({{true, 17, 55, 1}, {true, 17, 3000, 9}}) == 0);
    CHECK(pick_chat({{true, 17, 3000, 1}, {true, 0, 0, 5}}) == 1);                   // (an empty one before any)
    CHECK(pick_chat({{true, 3000, 3000, 9}, {true, 17, 3000, 1}, {true, 0, 0, 0}}) == 0);    // (its next turn)
    CHECK(pick_chat({{true, 9000, 30000, 5}, {true, 0, 0, 0}}) == 0);                // (a long system prompt counts)
    CHECK(pick_chat({{true, 511, 30000, 5}, {true, 0, 0, 0}}) == 1);                 // (... a short one does not)
    CHECK(pick_chat({{true, 512, 30000, 5}, {true, 0, 0, 0}}) == 0);
    CHECK(pick_chat({{true, 186, 230, 5}, {true, 0, 0, 0}}) == 1);                   // (... however little goes)
    CHECK(pick_chat({{true, 17, 45, 5}, {true, 0, 0, 0}}) == 1);
    CHECK(pick_chat({{true, 511, 512, 5}, {true, 0, 0, 0}}) == 1);
    CHECK(pick_chat({{true, 512, 513, 5}, {true, 0, 0, 0}}) == 0);
    CHECK(pick_chat({{true, 41, 41, 5}, {true, 0, 0, 0}}) == 0);                     // (a short chat that goes on counts)
    CHECK(pick_chat({{true, 3000, 9000, 1}, {true, 3000, 3000, 7}}) == 1);           // (the same reuse: the one that loses nothing)
    CHECK(pick_chat({{false, 0, 0, 0}, {true, 17, 3000, 5}}) == 1);
    CHECK(pick_chat({{false, 0, 0, 0}, {false, 0, 0, 0}}) == -1);
    CHECK(pick_chat({}) == -1);
    // ---- a large chat in the first conversation
    CHECK(pick_chat({{true, 17, 100000, 1, false, 0, true, true}, {true, 17, 3000, 8}, {true, 17, 40, 7}}) == 2);    // (short questions beside it)
    CHECK(pick_chat({{true, 17, 100000, 1, false, 0, true, true}, {false}, {false}}) == 0);                          // (every other one is busy, or too small)
    CHECK(pick_chat({{true, 100000, 100000, 1, false, 0, true, true}, {true, 0, 0, 0}}) == 0);                       // (its next turn)
    CHECK(pick_chat({{true, 60000, 100000, 1, false, 0, true, true}, {true, 0, 0, 0}}) == 0);                        // (a question edited in its second half)
    CHECK(pick_chat({{true, 50000, 100000, 1, false, 0, true, true}, {true, 0, 0, 0}}) == 0);
    CHECK(pick_chat({{true, 49999, 100000, 1, false, 0, true, true}, {true, 0, 0, 0}}) == 1);                        // (... in its first)
    CHECK(pick_chat({{true, 10000, 100000, 1, false, 0, true, true}, {true, 17, 3000, 9}}) == 1);                    // (a helper with its system prompt)
    CHECK(pick_chat({{true, 10000, 100000, 1, false, 0, true, true}, {true, 10000, 12000, 9}}) == 1);
    // ---- kept conversations: what one brings back counts as reuse
    CHECK(pick_chat({{true, 17, 60000, 9, true, 30000}, {true, 0, 0, 1, true, 30000}}) == 1);                        // (into the empty one)
    CHECK(pick_chat({{true, 17, 60000, 1, true, 30000}, {true, 17, 3000, 9, true, 30000}}) == 0);                    // (the older one)
    CHECK(pick_chat({{true, 17, 3000, 1, true, 17}, {true, 17, 60000, 9, true, 30000}}) == 1);
    CHECK(pick_chat({{true, 30000, 30000, 9, true, 0}, {true, 0, 0, 1, true, 30000}}) == 0);                         // (it is there: not moved)
    CHECK(pick_chat({{true, 29000, 30000, 9, true, 0}, {true, 0, 0, 1, true, 29000}}) == 0);
    CHECK(pick_chat({{true, 0, 30000, 1, true, 17}, {true, 17, 30000, 9, true, 17}}) == 0);                          // (the template in a kept one: none)
    CHECK(pick_chat({{true, 400, 1100, 9, true, 410}, {true, 0, 0, 1, true, 0}}) == 1);                              // (all 1,100 would go for 410)
    CHECK(pick_chat({{true, 600, 3000, 1, true, 30000}, {true, 0, 3000, 9, true, 30000}}) == 0);                     // (as much comes into either: the age)
    CHECK(pick_chat({{true, 4096, 9000, 1, true, 30000}, {true, 30000, 30000, 9, true, 0}}) == 1);
    CHECK(pick_chat({{true, 20000, 30000, 9, true, 30000}, {true, 0, 60000, 1, true, 0}}) == 0);                     // (the kept one where it fits)
    CHECK(pick_chat({{true, 17, 100000, 1, true, 30000, true, true}, {true, 17, 3000, 9, true, 30000}}) == 1);       // (a large one last here too)
    CHECK(pick_chat({{true, 17, 100000, 1, true, 120000, true, true}, {true, 17, 3000, 9, true, 120000}}) == 1);      // (... whatever comes in its place)
    // ---- the answer would be cut short in the later ones
    CHECK(pick_chat({{true, 17, 100000, 9, true, 0, true, true}, {true, 0, 0, 0, true, 0, false}}) == 0);            // (kept: set aside)
    CHECK(pick_chat({{true, 17, 100000, 9, false, 0, true, true}, {true, 0, 0, 0, false, 0, false}}) == 1);          // (not kept: it stays)
    CHECK(pick_chat({{false}, {true, 0, 0, 0, true, 0, false}}) == 1);                                               // (busy: not waited for)
    CHECK(pick_chat({{true, 0, 0, 9}, {true, 5000, 5000, 1, false, 0, false}}) == 0);                                // (empty)
    CHECK(pick_chat({{true, 0, 0, 9}, {true, 40000, 40000, 1, false, 0, false}}) == 1);                              // (its chat is there)
    CHECK(pick_chat({{true, 17, 60000, 9, true, 40000}, {true, 40000, 40000, 1, true, 0, false}}) == 0);             // (... and comes along)

    // ---- the recorded runs: the old choice gives every place of them and the chats that lost theirs, the new one loses none
    const auto now = [](const Views& v, size_t) { return pick_chat(v); };
    const auto rule = [](const Views& v, size_t) { return slow(v); };
    struct { const std::vector<Ev>& run; size_t places; int lost; } runs[] = {{kRun8, 8, 6}, {kRun4, 4, 4}};
    for (const auto& r : runs) {
        const Replayed was = replay(r.run, r.places, by_length, 0);
        std::printf("recorded with %zu at once: by length %d of %d as recorded, %d chats lost their place\n", r.places, was.same, was.takes, was.lost);
        CHECK(was.takes == 64 && was.same == 64 && was.lost == r.lost);
        for (size_t start : {0, 4, 17, 30, 45, 63, 64, 186, 511, 600, 3000}) {   // (... and as if all chats shared a start: 17 tokens the template, then system prompts)
            const Replayed a = replay(r.run, r.places, now, start), b = replay(r.run, r.places, rule, start);
            std::printf("   a shared start of %zu tokens: %d lost, by length %d\n", start, a.lost, replay(r.run, r.places, by_length, start).lost);
            CHECK(a.takes == 64 && a.lost == b.lost && (start >= 512 || a.lost == 0));
        }
    }

    // ---- random views, few values so that they are often equal
    std::mt19937 rng(20261218);
    const auto of = [&](std::initializer_list<size_t> l) { return l.begin()[rng() % l.size()]; };
    std::fill(std::begin(n_by), std::end(n_by), 0);
    int as_mm3 = 0;
    for (int k = 0; k < 300000; ++k) {
        const bool plain = k % 3 == 0, slots = !plain && rng() % 2;   // (plain: as mm3 sees them)
        Views v(1 + rng() % 8);
        std::vector<mm3::SlotView> s;
        for (size_t c = 0; c < v.size(); ++c) {
            ChatView& x = v[c];
            x.free = rng() % 4 > 0;
            x.size = of({0, 17, 40, 300, 511, 512, 3000, 60000, c || plain ? 50000u : 100000u});
            x.from = std::min(x.size, of({0, 17, 100, 511, 512, 3000, 30000, 50000, x.size, x.size / 2, x.size / 3}));
            x.used = x.size ? rng() % 5 : 0;
            x.large = x.size > 65536;
            x.kept = slots;
            x.back = slots ? of({0, 0, 17, 511, 512, 600, 3000, x.from, 30000, 120000}) : 0;
            x.whole = plain || c == 0 || rng() % 4 > 0;
            s.push_back({!x.free, x.from, x.size, x.used});
        }
        CHECK(as_slow(v));
        if (plain && std::none_of(v.begin(), v.end(), [](const ChatView& x) { return x.from < 512 && x.from < x.size && 3 * x.from >= x.size; })) {   // (mm3 counts those)
            CHECK(pick_chat(v) == mm3::pick_slot(s));
            ++as_mm3;
        }
    }
    CHECK(as_mm3 > 10000);
    for (int i = 0; i < 7; ++i) CHECK(n_by[i] > 1000);   // (every step decided, many times)

    // ---- random orders: chats come, go on, are edited, and end, the first conversation larger than the others
    int given = 0, kept_large = 0;
    for (int k = 0; k < 400; ++k) {
        struct Place { int chat = -1; size_t size = 0; unsigned long long used = 0; bool busy = false; };
        std::vector<Place> p(2 + rng() % 7);
        const size_t start = of({0, 17, 186, 700, 10000});
        std::vector<size_t> len(12, 0);   // (a chat's tokens so far)
        unsigned long long clock = 0;
        for (int step = 0; step < 300; ++step) {
            const size_t b = rng() % p.size();
            if (p[b].busy && rng() % 2) {
                p[b].busy = false, p[b].used = ++clock;
                continue;
            }
            const int chat = (int) (rng() % len.size());
            if (std::any_of(p.begin(), p.end(), [&](const Place& x) { return x.busy && x.chat == chat; })) continue;
            size_t& n = len[(size_t) chat];
            const size_t cut = n && rng() % 4 == 0 ? n * (rng() % 100) / 100 : n;   // (edited there)
            const size_t want = std::max(cut, start) + of({20, 200, 3000, 40000});
            if (want > 250000) { n = 0; continue; }
            Views v(p.size());
            for (size_t c = 0; c < p.size(); ++c) {
                if (p[c].busy || (c && want + 8192 > 65536)) continue;   // (the later ones hold 64K, with room for an answer)
                v[c].free = true, v[c].size = p[c].size, v[c].used = p[c].used, v[c].large = !c && p[c].size + 8192 > 65536;
                v[c].from = std::min(p[c].size, p[c].chat == chat ? std::max(cut, start) : start);
            }
            CHECK(as_slow(v));
            const int c = pick_chat(v);
            if (c < 0) continue;
            const ChatView& x = v[(size_t) c];
            if (x.large && x.size - x.from > x.from) {   // (only where nothing else was free)
                ++given;
                CHECK(std::count_if(v.begin(), v.end(), [](const ChatView& y) { return y.free; }) == 1);
            } else if (v[0].large && c) ++kept_large;
            p[(size_t) c].chat = chat, p[(size_t) c].busy = true, n = p[(size_t) c].size = want;
        }
    }
    CHECK(given > 100 && kept_large > 1000);
    std::puts("hy4_pick_test: ok");
}
