// src/hy4/hy4_free_wait.hpp: a load behind a drafting trial waits for the trial's VRAM (no GPU: a made-up driver)
#include "../src/hy4/hy4_free_wait.hpp"

static int failed = 0;
#define CHECK(c) \
    do { \
        if (!(c)) { \
            ++failed; \
            std::printf("FAIL line %d: %s\n", __LINE__, #c); \
        } \
    } while (0)

int main() {
    const double GB = 1e9;
    double now = 0.0, back = 0.0;   // (the clock, when the driver gives the memory back)
    int reads = 0;
    auto read = [&](double& b) {
        ++reads;
        b = now + 1e-9 >= back ? 24 * GB : 3 * GB;
        return true;
    };
    auto pause = [&](double s) { now += s; };
    auto run = [&](double want, double at, double& left, double& b) {
        now = 0.0, back = at, reads = 0;
        return hy4::wait_free(want, left, b, read, pause);
    };
    double left = hy4::kFreeWaitS, b = 0;
    CHECK(run(0.0, 5.0, left, b) && reads == 1 && b == 3 * GB && left == hy4::kFreeWaitS);        // (no trial before it)
    CHECK(run(24 * GB, 0.0, left, b) && reads == 1 && b == 24 * GB && left == hy4::kFreeWaitS);   // (back already)
    CHECK(run(24 * GB + 1e8, 0.0, left, b) && reads == 1);                                        // (a little less)
    CHECK(run(24 * GB, 2.0, left, b) && b == 24 * GB && now > 1.9 && now < 2.2 && left < 8.2);
    CHECK(run(24 * GB, 1e9, left, b) && b == 3 * GB && now < 8.3 && left <= 0.0);   // (never: what was left of the wait)
    CHECK(run(24 * GB, 1e9, left, b) && reads == 1);                               // (the next GPU does not wait again)
    left = hy4::kFreeWaitS;
    CHECK(!hy4::wait_free(GB, left, b, [](double&) { return false; }, pause));
    const std::vector<double> v = {25123456789.0, 0.0, 24000000000.0};
    CHECK(hy4::free_text(v) == "25123456789,0,24000000000" && hy4::free_parse(hy4::free_text(v).c_str()) == v);
    CHECK(hy4::free_parse("").empty() && hy4::free_parse(nullptr).empty() && hy4::free_parse("x,1").empty());
    CHECK(hy4::free_parse("5\n") == std::vector<double>{5.0});
    std::printf("hy4_free_wait_test: %s\n", failed ? "FAIL" : "ok");
    return failed != 0;
}
