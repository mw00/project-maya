// tests/hy4_chats_max_test.cpp - no more chats at once than there are sets of Engram rows, and no test's fault in a normal start (hy4_chats_max.hpp)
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
    // a start without --chats-test and --chats-fault passes over what the environment asks of them, every fault there is
    for (int n = 1; n <= 11; ++n) {
        const std::string v = std::to_string(n);
        CHECK(chats_test_env(false, v.c_str()) == 0 && chats_test_env(true, v.c_str()) == n);
        CHECK(chats_fault_line(n).find("HY4_CHATS_BREAK=" + v + " ") != std::string::npos);
    }
    CHECK(chats_test_env(true, nullptr) == 0 && chats_test_env(true, "") == 0 && chats_test_env(true, "0") == 0);
    CHECK(chats_fault_line(0).find("TEST START") == 0 && chats_fault_line(0).find("none is set") != std::string::npos);
    std::puts("hy4_chats_max_test: ok");
    return 0;
}
