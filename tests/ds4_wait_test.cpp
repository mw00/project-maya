// tests/ds4_wait_test.cpp - maya-ds4's bounded host-wait rule (src/ds4/ds4_wait.hpp, #1027): MAYA_DS4_WAIT_S's
// value (opt-in: unset, empty or 0 = wait as before; a positive number of seconds = the bound; invalid -> off) and
// the deadline and poll back-off the event/stream polls use.  No GPU, no model.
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
    // (opt-in: unset, empty, 0 and anything invalid mean the old blocking waits)
    CHECK(d::wait_timeout_s(nullptr) == 0);
    CHECK(d::wait_timeout_s("") == 0);
    CHECK(d::wait_timeout_s("0") == 0);
    CHECK(d::wait_timeout_s("60") == 60);
    CHECK(d::wait_timeout_s("120") == 120);
    CHECK(d::wait_timeout_s("-1") == 0);
    CHECK(d::wait_timeout_s("60s") == 0);
    CHECK(d::wait_timeout_s("1.5") == 0);
    CHECK(d::wait_timeout_s("fast") == 0);
    // the expiry is at the deadline, not before; 0 (and negative, though normalized to 0) never expires
    CHECK(!d::wait_expired(0.0, 120));
    CHECK(!d::wait_expired(119999.9, 120));
    CHECK(d::wait_expired(120000.0, 120));
    CHECK(!d::wait_expired(59999.5, 60));
    CHECK(d::wait_expired(60000.0, 60));
    CHECK(!d::wait_expired(1e12, 0));
    CHECK(!d::wait_expired(1e12, -1));
    // the back-off: yields first, then a 50 us sleep on Linux that doubles up to 1 ms (no sleep on Windows)
    CHECK(d::wait_spin_iters() == 8);
    CHECK(d::wait_sleep_min_us() == 50);
    CHECK(d::wait_sleep_max_us() == 1000);
    CHECK(d::wait_sleep_next_us(50) == 100);
    CHECK(d::wait_sleep_next_us(100) == 200);
    CHECK(d::wait_sleep_next_us(200) == 400);
    CHECK(d::wait_sleep_next_us(400) == 800);
    CHECK(d::wait_sleep_next_us(800) == 1000);
    CHECK(d::wait_sleep_next_us(1000) == 1000);
#ifdef _WIN32
    CHECK(!d::wait_allow_sleep());
#else
    CHECK(d::wait_allow_sleep());
#endif
    // the poll loop: a result at once returns without a yield or sleep; the first 8 passes yield, then Linux sleeps
    // (yield-only when sleeping is off, as on Windows)
    {
        int q = 0, y = 0, s = 0;
        const int st = d::poll_event_wait([&]() -> int { return ++q >= 4 ? 7 : -1; }, -1,
                                          [&] { ++y; }, [&] { ++s; }, true, 8);
        CHECK(st == 7);
        CHECK(q == 4);
        CHECK(y == 3);
        CHECK(s == 0);
    }
    {
        int q = 0, y = 0, s = 0;
        const int st = d::poll_event_wait([&]() -> int { return ++q >= 12 ? 7 : -1; }, -1,
                                          [&] { ++y; }, [&] { ++s; }, true, 8);
        CHECK(st == 7);
        CHECK(q == 12);
        CHECK(y == 8);
        CHECK(s == 3);
    }
    {
        int q = 0, y = 0, s = 0;
        const int st = d::poll_event_wait([&]() -> int { return ++q >= 12 ? 7 : -1; }, -1,
                                          [&] { ++y; }, [&] { ++s; }, false, 8);
        CHECK(st == 7);
        CHECK(q == 12);
        CHECK(y == 11);
        CHECK(s == 0);
    }
    {
        int q = 0, y = 0, s = 0;
        const int st = d::poll_event_wait([&]() -> int { ++q; return 3; }, -1,
                                          [&] { ++y; }, [&] { ++s; }, true, 8);
        CHECK(st == 3);
        CHECK(q == 1);
        CHECK(y == 0);
        CHECK(s == 0);
    }
    if (fails) return 1;
    std::printf("ds4_wait_test: OK\n");
    return 0;
}
