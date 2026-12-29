// tests/hy4_route_guard_test.cpp - unit checks for #1328 persistent route-file safeguards.
#include "hy4/hy4_route_guard.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::cerr << "FAIL (" << __LINE__ << "): " << (msg) << "\n";                  \
            ++g_fail;                                                                      \
        }                                                                                  \
    } while (0)

int main() {
    using namespace hy4;

    // 1. Tiny partial prompt chunks must not poison full-chunk prompt-route calibration.
    CHECK(!prompt_route_chunk_eligible(17, 4096), "17-token chunk must be rejected");
    CHECK(!prompt_route_chunk_eligible(64, 4096), "64-token chunk must be rejected");
    CHECK(!prompt_route_chunk_eligible(255, 4096), "255-token chunk must be rejected");
    CHECK(prompt_route_chunk_eligible(256, 4096), "256-token chunk must be accepted");
    CHECK(prompt_route_chunk_eligible(2048, 4096), "2048-token chunk must be accepted");
    CHECK(prompt_route_chunk_eligible(128, 128), "full small configured chunk must be accepted");
    CHECK(prompt_route_chunk_eligible(255, 255), "TP+CPU-lane Rc=kTpStream-1 (255) chunk must be accepted");
    CHECK(!prompt_route_chunk_eligible(254, 255), "TP+CPU-lane partial 254-token chunk must be rejected");
    CHECK(!prompt_route_chunk_eligible(64, 255), "TP+CPU-lane tiny 64-token chunk must be rejected");
    CHECK(!prompt_route_chunk_eligible(0, 4096), "zero chunk must be rejected");

    // 2. Extreme long-context (e.g. 512K) or KV-streaming runs must not persist to shared route files.
    CHECK(route_persist_ctx_safe(16384, false), "16K normal context safe to persist");
    CHECK(route_persist_ctx_safe(65536, false), "64K normal context safe to persist");
    CHECK(!route_persist_ctx_safe(131072, false), "128K stress context must not persist");
    CHECK(!route_persist_ctx_safe(524288, false), "512K stress context must not persist");
    CHECK(!route_persist_ctx_safe(16384, true), "active KV streaming must not persist");

    // 3. Prompt-route sanity bounds (rejects NaN, Inf, zero, negative, swap thrashing, H2D mismatch).
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    CHECK(prompt_route_rates_sane(18.5, {65.0}, {41}, {20.0}, 16.0), "valid normal rates accepted");
    CHECK(prompt_route_rates_sane(18.5, {0.0, 65.0}, {0, 41}, {0.0, 20.0}, 16.0), "inactive GPU 0 allowed");
    CHECK(!prompt_route_rates_sane(qnan, {65.0}, {41}, {20.0}, 16.0), "NaN lane_us rejected");
    CHECK(!prompt_route_rates_sane(inf, {65.0}, {41}, {20.0}, 16.0), "Inf lane_us rejected");
    CHECK(!prompt_route_rates_sane(18.5, {qnan}, {41}, {20.0}, 16.0), "NaN str_us rejected");
    CHECK(!prompt_route_rates_sane(18.5, {0.0}, {41}, {20.0}, 16.0), "zero active str_us rejected");
    CHECK(!prompt_route_rates_sane(18.5, {-5.0}, {41}, {20.0}, 16.0), "negative str_us rejected");
    // Swap/disk thrashing: lane_us = 400 us vs warm probe 16 us (> 8x)
    CHECK(!prompt_route_rates_sane(400.0, {65.0}, {41}, {20.0}, 16.0), "disk-thrashed lane_us rejected");
    // Slow/contended PCIe: str_us = 900 us/MB when H2D = 20 GB/s (ideal 50 us/MB -> > 10x)
    CHECK(!prompt_route_rates_sane(18.5, {900.0}, {41}, {20.0}, 16.0), "contended str_us rejected");
    // Impossibly fast str_us (cached/broken timer): 5 us/MB when ideal is 50 us/MB (< 0.25x)
    CHECK(!prompt_route_rates_sane(18.5, {5.0}, {41}, {20.0}, 16.0), "impossibly fast str_us rejected");

    // 4. CPU-lane Q4x memo sanity bounds.
    CHECK(q4x_memo_sane(12.4, 18.2, 16.0), "normal q4x memo accepted");
    CHECK(!q4x_memo_sane(qnan, 18.2, 16.0), "NaN q4x us_with rejected");
    CHECK(!q4x_memo_sane(12.4, 0.0, 16.0), "zero q4x us_without rejected");
    CHECK(!q4x_memo_sane(300.0, 400.0, 16.0), "disk-thrashed q4x rejected");

    // 5. GPU-fetch memo sanity bounds (partial RAM-budget 512K start must not poison full-layer key).
    CHECK(fetch_memo_sane(41, 41, 42.0, 31.5, 34.0), "full-layer fetch memo accepted");
    CHECK(!fetch_memo_sane(12, 41, 42.0, 80.0, 55.0), "partial-layer fetch memo rejected");
    CHECK(!fetch_memo_sane(41, 41, qnan, 31.5, 34.0), "NaN fetch ms_lane rejected");
    CHECK(!fetch_memo_sane(41, 41, 0.0, 31.5, 34.0), "zero fetch ms_lane rejected");

    // 6. Atomic replace preserves content cleanly without losing dst.
    const std::string dst = "hy4_route_guard_test_tmp.txt";
    const std::string tmp = route_temp_path(dst);
    CHECK(tmp.find(dst + ".tmp.") == 0, "temp path is PID-scoped");
    {
        std::ofstream o(dst, std::ios::trunc);
        o << "old\n";
    }
    {
        std::ofstream o(tmp, std::ios::trunc);
        o << "new\n";
    }
    CHECK(atomic_replace_file(tmp, dst), "atomic_replace_file succeeded");
    {
        std::ifstream f(dst);
        std::string got;
        std::getline(f, got);
        CHECK(got == "new", "atomic_replace_file replaced content");
    }
    std::remove(dst.c_str());

    if (g_fail == 0) {
        std::cout << "hy4_route_guard_test: ALL PASS\n";
        return 0;
    }
    std::cerr << "hy4_route_guard_test: " << g_fail << " FAILED\n";
    return 1;
}
