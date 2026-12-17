// tests/hy4_chats_max_test.cpp - no more chats at once than there are sets of Engram rows (hy4_chats_max.hpp)
#include <cstdio>

#include "hy4_chats_max.hpp"

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using namespace hy4;
    for (int n = 1; n <= 8; ++n) {
        const std::string why = chats_refused(n);
        bool shared = false;   // (two of n chats with one set)
        for (int a = 0; a < n; ++a)
            for (int b = a + 1; b < n; ++b) shared |= chat_set(a) == chat_set(b);
        CHECK(why.empty() == !shared);
        CHECK(why.empty() || why.find(std::to_string(n) + " chats") == 0);
        for (int a = 0; a < n; ++a) CHECK(chat_set(a) == 0 || chat_set(a) == 1);   // (HY4_PP has the two)
    }
    CHECK(!chats_refused(3).empty());
    std::puts("hy4_chats_max_test: ok");
    return 0;
}
