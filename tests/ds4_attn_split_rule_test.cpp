// tests/ds4_attn_split_rule_test.cpp - CPU-only tests for the split-KV sparse attention rules
// (src/ds4/ds4_attn_split_rule.hpp): the env switch (MAYA_DS4_ATTN_SPLIT over DS4_ATTN_SPLIT) and the
// few-queries eligibility gate (gen, heads / G, T, scratch, rows and chunks).
#include "../src/ds4/ds4_attn_split_rule.hpp"

#include <cstdio>

namespace {

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "ds4_attn_split_rule_test: FAIL: %s\n", msg);
        ++g_fail;
    }
}

}  // namespace

int main() {
    using namespace maya::ds4;
    // env: unset or "0" off; a non-zero whole number on; not a whole number off; MAYA_ wins over plain
    check(!attn_split_env_on(nullptr, nullptr), "unset env is off");
    check(!attn_split_env_on("0", nullptr), "MAYA value 0 is off");
    check(!attn_split_env_on(nullptr, "0"), "plain value 0 is off");
    check(attn_split_env_on("1", nullptr), "MAYA value 1 is on");
    check(attn_split_env_on("01", nullptr), "01 is a whole number, on");
    check(attn_split_env_on("2", nullptr), "any non-zero whole number is on");
    check(attn_split_env_on(nullptr, "1"), "plain DS4_ value 1 is on");
    check(!attn_split_env_on("0", "1"), "MAYA value 0 wins over plain 1");
    check(attn_split_env_on("1", "0"), "MAYA value 1 wins over plain 0");
    check(!attn_split_env_on("", "1"), "empty MAYA value counts as set: off");
    check(!attn_split_env_on("1x", nullptr), "not a whole number is off");
    check(!attn_split_env_on("abc", nullptr), "garbage is off");

    // eligibility (its model's constants: G 8/4, max_t 7, rows_a_chunk 32, max_rows 2048, nsplit_cap 20)
    const int R = 32, MAXR = 2048, CAP = 20, MT = 7;
    check(attn_split_eligible(true, true, 0, 64, 8, 1, MT, true, 640, MAXR, CAP, R), "decode T=1, 64 heads, 640 rows");
    check(attn_split_eligible(true, true, 0, 64, 8, 6, MT, true, 640, MAXR, CAP, R),
          "DSpark verify T=6 (1 seed + 5 drafts)");
    check(attn_split_eligible(true, true, 0, 64, 8, 7, MT, true, 640, MAXR, CAP, R), "T up to max_t");
    check(!attn_split_eligible(true, true, 0, 64, 8, 8, MT, true, 640, MAXR, CAP, R), "T over max_t refuses");
    check(!attn_split_eligible(true, true, 0, 64, 8, 0, MT, true, 640, MAXR, CAP, R), "T=0 refuses");
    check(attn_split_eligible(true, true, 0, 32, 8, 1, MT, true, 640, MAXR, CAP, R),
          "a tensor-parallel member (32 heads, G=8) fits");
    check(attn_split_eligible(true, true, 0, 64, 4, 1, MT, true, 640, MAXR, CAP, R), "G=4 group fits");
    check(!attn_split_eligible(true, true, 0, 62, 8, 1, MT, true, 640, MAXR, CAP, R), "heads not a multiple of G refuses");
    check(!attn_split_eligible(true, true, 0, 62, 4, 1, MT, true, 640, MAXR, CAP, R), "62 is not a multiple of 4 either");
    check(attn_split_eligible(true, true, 0, 4, 4, 1, MT, true, 640, MAXR, CAP, R), "four heads is a multiple of G");
    check(!attn_split_eligible(true, true, 0, 0, 8, 1, MT, true, 640, MAXR, CAP, R), "no heads refuses");
    check(!attn_split_eligible(true, true, 0, 64, 0, 1, MT, true, 640, MAXR, CAP, R), "G=0 refuses");
    check(!attn_split_eligible(true, true, 1, 64, 8, 1, MT, true, 640, MAXR, CAP, R), "a prompt chunk (gen 1) refuses");
    check(!attn_split_eligible(true, false, 0, 64, 8, 1, MT, true, 640, MAXR, CAP, R), "BF16 rows refuse");
    check(!attn_split_eligible(false, true, 0, 64, 8, 1, MT, true, 640, MAXR, CAP, R), "env off refuses");
    check(!attn_split_eligible(true, true, 0, 64, 8, 1, MT, false, 640, MAXR, CAP, R), "no part scratch refuses");
    check(!attn_split_eligible(true, true, 0, 64, 8, 1, MT, true, 0, MAXR, CAP, R), "no rows refuses");
    check(attn_split_eligible(true, true, 0, 64, 8, 1, MT, true, CAP * R, MAXR, CAP, R), "rows at the chunk cap fit");
    check(!attn_split_eligible(true, true, 0, 64, 8, 1, MT, true, CAP * R + 1, MAXR, CAP, R),
          "one row over the chunk cap refuses");
    check(attn_split_eligible(true, true, 0, 64, 8, 1, MT, true, MAXR, MAXR, MAXR / R, R), "rows at max_rows fit");
    check(!attn_split_eligible(true, true, 0, 64, 8, 1, MT, true, MAXR + 1, MAXR, MAXR / R, R),
          "rows over max_rows refuse");
    check(!attn_split_eligible(true, true, 0, 64, 8, 1, MT, true, 640, MAXR, CAP, 0), "rows_a_chunk 0 refuses");

    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_attn_split_rule_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds4_attn_split_rule_test: ok\n");
    return 0;
}
