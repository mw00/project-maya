// tests/ds4_engram_pin_test.cpp - exercise the RAM pin pipeline without a model, GPU or locked memory.
#include "../src/ds4/ds4_engram_pin.hpp"

#include <cstdio>
#include <cstdlib>
#include <new>

using maya::ds4::EngramPinPlan;
using maya::ds4::EngramPinWindow;
using maya::ds4::parse_engram_pin_threads;

#define CHECK(expr)                                                       \
    do {                                                                  \
        if (!(expr)) {                                                    \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr);  \
            std::abort();                                                 \
        }                                                                 \
    } while (0)

static constexpr uint64_t chunk = 256ull << 20;

static void check_plan() {
    CHECK(parse_engram_pin_threads(nullptr) == 1);
    for (const char* s : {"", "0", "1", "-4", "+2", " 2", "3 ", "2.5", "4x", "AUTO", "99999999999999x"})
        CHECK(parse_engram_pin_threads(s) == 1);
    CHECK(parse_engram_pin_threads("002") == 2);
    CHECK(parse_engram_pin_threads("17") == 17);
    CHECK(parse_engram_pin_threads("32") == 32);
    CHECK(parse_engram_pin_threads("33") == 32);
    CHECK(parse_engram_pin_threads("999999999999999999999999") == 32);
    CHECK(parse_engram_pin_threads("auto") == (int) std::clamp(std::thread::hardware_concurrency(), 1u, 8u));

    CHECK(EngramPinPlan(0, 0, -1).threads == 1);
    CHECK(EngramPinPlan(0, 1, 99).threads == 32);
    CHECK(EngramPinPlan(0, 55000000000ull, 2).chunks == 205);
    CHECK(EngramPinPlan(0, 55ull << 30, 32).chunks == 220);
    CHECK(EngramPinPlan(0, UINT64_MAX, 4).chunks == UINT64_MAX / chunk + 1);
    const uint64_t lengths[] = {0, 1, chunk - 1, chunk, chunk + 1, 2 * chunk, 55000000000ull};
    for (uint64_t len : lengths) {
        for (int n = 2; n <= 32; ++n) {
            const EngramPinPlan plan(4093, len, n);
            CHECK(plan.chunks == (len + chunk - 1) / chunk);
            CHECK(plan.window == std::min<uint64_t>(plan.chunks, std::min(8, n * 2)));
            CHECK(plan.window * chunk <= (2ull << 30));
            CHECK(plan.read_size && chunk % plan.read_size == 0);
            uint64_t pos = 0;
            for (uint64_t i = 0; i < plan.chunks; ++i) {
                CHECK(pos == i * chunk);
                CHECK(plan.size_at(pos) == std::min(chunk, len - pos));
                pos += plan.size_at(pos);
            }
            CHECK(pos == len && plan.size_at(pos) == 0);
        }
    }
}

static void stress(uint64_t length, int threads) {
    const EngramPinPlan plan((7ull << 30) + 123, length, threads);
    const auto caller = std::this_thread::get_id();
    std::atomic<uint64_t> locked{0};
    std::vector<std::atomic<int>> visits((size_t) ((length + plan.read_size - 1) / plan.read_size));
    auto read = [&](uint64_t off, size_t size, const std::atomic<bool>& abort) {
        CHECK(!abort && std::this_thread::get_id() != caller);
        const uint64_t pos = off - plan.begin, cursor = locked.load();
        CHECK(pos >= cursor && pos + size <= cursor + plan.window * chunk);
        CHECK(pos < length && pos % plan.read_size == 0);
        CHECK(size == std::min<uint64_t>(plan.read_size, length - pos));
        // Hold the head until another worker has filled the rest of the first window out of order.
        if (!pos && plan.window > 1) {
            const size_t last = (size_t) ((plan.window - 1) * chunk / plan.read_size);
            while (!visits[last] && !abort) std::this_thread::yield();
        }
        if ((pos / plan.read_size) % 5 == 0) std::this_thread::yield();
        CHECK(++visits[(size_t) (pos / plan.read_size)] == 1);
        return true;
    };
    auto pin = [&](uint64_t pos, size_t size) {
        CHECK(std::this_thread::get_id() == caller);
        CHECK(pos == locked && size == std::min(chunk, length - pos));
        for (uint64_t p = pos; p < pos + size; p += plan.read_size)
            CHECK(visits[(size_t) (p / plan.read_size)] == 1);
        locked += size;
        return true;
    };
    CHECK(EngramPinWindow::run(plan, read, pin, [] { CHECK(false); }));
    CHECK(locked == length);
    for (const auto& v : visits) CHECK(v == 1);
}

enum class Failure { Read, Pin, Allocation };

static void check_abort(Failure failure) {
    const EngramPinPlan plan(4096, 40 * chunk, 4);
    constexpr uint64_t fail_at = 11 * chunk;  // after wrapping the ring
    std::atomic<uint64_t> locked{0};
    std::atomic<bool> waiting{false}, stopped{false};
    int rollbacks = 0;
    auto read = [&](uint64_t off, size_t, const std::atomic<bool>& abort) {
        const uint64_t pos = off - plan.begin;
        if (pos == fail_at + chunk) {
            waiting = true;
            while (!abort) std::this_thread::yield();
            stopped = true;
            return false;
        }
        if (failure != Failure::Pin && pos == fail_at) {
            while (locked < fail_at || !waiting) std::this_thread::yield();
            if (failure == Failure::Allocation) throw std::bad_alloc();
            return false;
        }
        return true;
    };
    auto pin = [&](uint64_t pos, size_t size) {
        CHECK(pos == locked && pos <= fail_at);
        if (pos == fail_at) {
            CHECK(failure == Failure::Pin);
            while (!waiting) std::this_thread::yield();
            return false;
        }
        locked += size;
        return true;
    };
    auto rollback = [&] {
        CHECK(stopped && locked == fail_at);
        locked = 0;
        ++rollbacks;
    };
    CHECK(!EngramPinWindow::run(plan, read, pin, rollback));
    CHECK(rollbacks == 1 && locked == 0);
}

int main() {
    check_plan();
    stress(1, 2);
    stress(chunk, 4);
    stress(2 * chunk + 1, 32);
    for (int n : {2, 3, 4, 8, 9, 16, 17, 32}) stress(55000000000ull, n);
    stress(4096 * chunk + 123, 7);
    check_abort(Failure::Read);
    check_abort(Failure::Pin);
    check_abort(Failure::Allocation);
    std::puts("ds4_engram_pin_test: PASS");
}
