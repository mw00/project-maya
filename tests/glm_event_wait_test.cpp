// tests/glm_event_wait_test.cpp - host-only unit tests for GLM event polling policy (#1696).
#include "maya/core/glm_event_wait.hpp"

#include <cstdio>
#include <string>

using maya::core::glm_event_wait_allow_sleep;
using maya::core::glm_event_wait_sleep_us;
using maya::core::glm_event_wait_spin_iters;
using maya::core::poll_event_wait;

namespace {

enum class FakeStatus {
    kSuccess = 0,
    kNotReady = 1,
    kError = 2,
};

int fails = 0;

void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", name);
        ++fails;
    }
}

}   // namespace

int main() {
    // 1. Platform policy constants
#ifdef _WIN32
    check(glm_event_wait_allow_sleep() == false, "Windows disables coarse sleep backoff");
#else
    check(glm_event_wait_allow_sleep() == true, "POSIX keeps 50 us sleep backoff");
#endif
    check(glm_event_wait_spin_iters() == 8, "spin threshold is 8");
    check(glm_event_wait_sleep_us() == 50, "POSIX backoff sleep is 50 us");

    // 2. Immediate success: returns at once with 0 yields and 0 sleeps
    {
        int queries = 0, yields = 0, sleeps = 0;
        const FakeStatus st = poll_event_wait(
            [&] {
                ++queries;
                return FakeStatus::kSuccess;
            },
            FakeStatus::kNotReady,
            [&] { ++yields; },
            [&] { ++sleeps; },
            /*allow_sleep=*/true,
            /*spin_iters=*/8);
        check(st == FakeStatus::kSuccess, "immediate success returns kSuccess");
        check(queries == 1, "immediate success queries once");
        check(yields == 0, "immediate success does not yield");
        check(sleeps == 0, "immediate success does not sleep");
    }

    // 3. Immediate error: returns at once with 0 yields and 0 sleeps
    {
        int queries = 0, yields = 0, sleeps = 0;
        const FakeStatus st = poll_event_wait(
            [&] {
                ++queries;
                return FakeStatus::kError;
            },
            FakeStatus::kNotReady,
            [&] { ++yields; },
            [&] { ++sleeps; },
            /*allow_sleep=*/true,
            /*spin_iters=*/8);
        check(st == FakeStatus::kError, "immediate error returns kError");
        check(queries == 1, "immediate error queries once");
        check(yields == 0, "immediate error does not yield");
        check(sleeps == 0, "immediate error does not sleep");
    }

    // 4. Ready within spin window (3 not-ready, then success): 3 yields, 0 sleeps
    {
        int queries = 0, yields = 0, sleeps = 0;
        const FakeStatus st = poll_event_wait(
            [&] { return (queries++ < 3) ? FakeStatus::kNotReady : FakeStatus::kSuccess; },
            FakeStatus::kNotReady,
            [&] { ++yields; },
            [&] { ++sleeps; },
            /*allow_sleep=*/true,
            /*spin_iters=*/8);
        check(st == FakeStatus::kSuccess, "short wait returns kSuccess");
        check(queries == 4, "short wait queries 4 times");
        check(yields == 3, "short wait yields 3 times");
        check(sleeps == 0, "short wait never sleeps");
    }

    // 5. Ready right at spin boundary (8 not-ready, then success): 8 yields, 0 sleeps (no extra sleep on success)
    {
        int queries = 0, yields = 0, sleeps = 0;
        const FakeStatus st = poll_event_wait(
            [&] { return (queries++ < 8) ? FakeStatus::kNotReady : FakeStatus::kSuccess; },
            FakeStatus::kNotReady,
            [&] { ++yields; },
            [&] { ++sleeps; },
            /*allow_sleep=*/true,
            /*spin_iters=*/8);
        check(st == FakeStatus::kSuccess, "boundary wait returns kSuccess");
        check(queries == 9, "boundary wait queries 9 times");
        check(yields == 8, "boundary wait yields 8 times");
        check(sleeps == 0, "boundary wait does not sleep after success");
    }

    // 6. POSIX sleep backoff (10 not-ready, then success): 8 yields, then 2 sleeps, NO 3rd sleep after success
    {
        int queries = 0;
        std::string trace;
        const FakeStatus st = poll_event_wait(
            [&] { return (queries++ < 10) ? FakeStatus::kNotReady : FakeStatus::kSuccess; },
            FakeStatus::kNotReady,
            [&] { trace.push_back('Y'); },
            [&] { trace.push_back('S'); },
            /*allow_sleep=*/true,
            /*spin_iters=*/8);
        check(st == FakeStatus::kSuccess, "POSIX backoff returns kSuccess");
        check(queries == 11, "POSIX backoff queries 11 times");
        check(trace == "YYYYYYYYSS", "POSIX backoff yields 8 times then sleeps 2 times and stops on success");
    }

    // 7. Error after sleep backoff: returns error immediately without trailing sleep
    {
        int queries = 0;
        std::string trace;
        const FakeStatus st = poll_event_wait(
            [&] { return (queries++ < 10) ? FakeStatus::kNotReady : FakeStatus::kError; },
            FakeStatus::kNotReady,
            [&] { trace.push_back('Y'); },
            [&] { trace.push_back('S'); },
            /*allow_sleep=*/true,
            /*spin_iters=*/8);
        check(st == FakeStatus::kError, "error after backoff returns kError");
        check(queries == 11, "error after backoff queries 11 times");
        check(trace == "YYYYYYYYSS", "error after backoff does not sleep after error");
    }

    // 8. Windows policy (allow_sleep=false): never sleeps even past spin_iters
    {
        int queries = 0, yields = 0, sleeps = 0;
        const FakeStatus st = poll_event_wait(
            [&] { return (queries++ < 20) ? FakeStatus::kNotReady : FakeStatus::kSuccess; },
            FakeStatus::kNotReady,
            [&] { ++yields; },
            [&] { ++sleeps; },
            /*allow_sleep=*/false,
            /*spin_iters=*/8);
        check(st == FakeStatus::kSuccess, "Windows policy returns kSuccess");
        check(queries == 21, "Windows policy queries 21 times");
        check(yields == 20, "Windows policy yields 20 times");
        check(sleeps == 0, "Windows policy never sleeps");
    }

    // 9. Default 2-argument overload smoke test
    {
        int queries = 0;
        const FakeStatus st = poll_event_wait(
            [&] { return (queries++ < 2) ? FakeStatus::kNotReady : FakeStatus::kSuccess; },
            FakeStatus::kNotReady);
        check(st == FakeStatus::kSuccess, "2-arg overload returns kSuccess");
        check(queries == 3, "2-arg overload queries 3 times");
    }

    if (fails != 0) {
        std::fprintf(stderr, "glm_event_wait_test: %d failure(s)\n", fails);
        return 1;
    }
    std::printf("glm_event_wait_test: PASS\n");
    return 0;
}
