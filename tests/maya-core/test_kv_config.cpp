// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#include "q4_kv_config.h"

#include <cstdio>
#include <set>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using namespace q4;
    kv_options args;
    kv_config c;
    CHECK(args.resolve(16, c).empty());
    CHECK(c.k == kv_format::f16 && c.v == c.k && c.tail == 0);
    for (const char * name : {"f16", "f32", "q8", "q4_0"}) {
        CHECK(args.set("--kv", name).empty() && args.resolve(256, c).empty());
        CHECK(kv_name(c.k) == name && c.k == c.v && c.tail == 0);
    }
    CHECK(args.set("--kv", "fp16").empty() && args.resolve(256, c).empty() && c.k == kv_format::f16);
    CHECK(args.set("--kv-tail", "128").empty() && !args.resolve(256, c).empty());
    CHECK(args.set("--kv", "k8v4").empty() && args.resolve(256, c).empty());
    CHECK(c.k == kv_format::q8 && c.v == kv_format::q4_0 && c.tail_start(128) == 1);
    CHECK(args.set("--k", "int8").empty() && args.set("--kv", "f16").empty() && args.set("--v", "q4_0").empty());
    CHECK(args.resolve(256, c).empty() && c.k == kv_format::q8 && c.v == kv_format::q4_0);
    kv_options aliases;
    CHECK(aliases.set("--k", "int8").empty() && aliases.set("--v", "q4").empty());
    CHECK(aliases.resolve(256, c).empty() && c.k == kv_format::q8 && c.v == kv_format::q4_0 && c.tail == 0);
    CHECK(aliases.set("--k", "q4").empty() && aliases.set("--v", "int8").empty());
    CHECK(!aliases.resolve(256, c).empty());
    CHECK(args.set("--k", "kvarn6").empty() && !args.resolve(256, c).empty());
    CHECK(args.set("--v", "kvarn4").empty() && args.resolve(256, c).empty());
    CHECK(c.tail_start(0) == 0 && c.tail_start(255) == 0 && c.tail_start(256) == 128);
    CHECK(args.set("--kv-tail-tokens", "0").empty() && args.resolve(256, c).empty());
    CHECK(c.tail_start(127) == 0 && c.tail_start(128) == 128 && c.tail_start(255) == 128);
    for (const char * bad : {"", "-128", "1", "127", "128abc", "2147483648"}) {
        CHECK(!args.set("--kv-tail", bad).empty());
    }
    for (const char * bad : {"", "kvarn1", "kvarn9", "kvarn22", "garbage", "k8v4"}) {
        CHECK(!args.set("--v", bad).empty());
    }
    CHECK(args.set("--kv-tail", "256").empty() && !args.resolve(255, c).empty());
    args.fit_iters = 8;
    CHECK(args.resolve(256, c).empty() && c.fit_iters == 8);
    args.fit_iters = 9;
    CHECK(!args.resolve(256, c).empty());

    std::set<int> pairs;
    for_each_kvarn_pair([&](int k, int v) { pairs.insert(10 * k + v); });
#if defined(Q4_KVARN_ALL_PAIRS)
    CHECK(pairs.size() == 49);
#elif defined(Q4_KVARN_K_GE_V)
    CHECK(pairs.size() == 28);
#else
    CHECK(pairs == std::set<int>({22, 33, 44, 55, 66, 77, 88, 87, 86, 85, 76, 75, 65, 64, 54, 43, 32}));
#endif
    CHECK(!kvarn_pair(1, 1) && !kvarn_pair(9, 8));
    for (int k = 2; k <= 8; ++k) {
        for (int v = 2; v <= 8; ++v) {
            kv_options p;
            CHECK(p.set("--v", "kvarn" + std::to_string(v)).empty());
            CHECK(p.set("--kv", "kvarn" + std::to_string(k)).empty());
            const bool enabled = pairs.count(10 * k + v) != 0;
#if defined(Q4_KVARN_K_GE_V) && !defined(Q4_KVARN_ALL_PAIRS)
            CHECK(enabled == (k >= v));
#endif
            CHECK(p.resolve(512, c).empty() == enabled);
            if (enabled) {
                CHECK(kvarn_bits(c.k) == k && kvarn_bits(c.v) == v && c.tail == 128 && c.fit_iters == 16);
            }
        }
    }
    std::printf("KV configuration passed (%zu ordered KVarN pairs)\n", pairs.size());
    return 0;
}
