// tests/ds4_wait_test.cpp - maya-ds4's bounded host-wait rule (src/ds4/ds4_wait.hpp, #1027): MAYA_DS4_WAIT_S's
// value (120 s by default, 0 = wait as before, invalid -> 120) and the deadline the event/stream polls expire at.
// No GPU, no model.
#include "../src/ds4/ds4_wait.hpp"

#include <cstdio>

namespace d = maya::ds4;

static int fails = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);   \
            ++fails;                                                   \
        }                                                              \
    } while (0)

int main() {
    CHECK(d::wait_timeout_s(nullptr) == 120);
    CHECK(d::wait_timeout_s("") == 120);
    CHECK(d::wait_timeout_s("0") == 0);
    CHECK(d::wait_timeout_s("60") == 60);
    CHECK(d::wait_timeout_s("120") == 120);
    CHECK(d::wait_timeout_s("-1") == 120);
    CHECK(d::wait_timeout_s("60s") == 120);
    CHECK(d::wait_timeout_s("1.5") == 120);
    CHECK(d::wait_timeout_s("fast") == 120);
    // the expiry is at the deadline, not before; 0 (and negative, though normalized to 120) never expires
    CHECK(!d::wait_expired(0.0, 120));
    CHECK(!d::wait_expired(119999.9, 120));
    CHECK(d::wait_expired(120000.0, 120));
    CHECK(!d::wait_expired(59999.5, 60));
    CHECK(d::wait_expired(60000.0, 60));
    CHECK(!d::wait_expired(1e12, 0));
    CHECK(!d::wait_expired(1e12, -1));
    if (fails) return 1;
    std::printf("ds4_wait_test: OK\n");
    return 0;
}
