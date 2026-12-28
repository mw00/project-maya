// tests/ds4_markov_q8_rule_test.cpp - CPU-only tests for the markov head Q8_0 rules (src/ds4/ds4_markov_q8_rule.hpp):
// the env switch (unset / "0" / "1" / anything else) and the default-on rule (drafter, rank, dtype, bytes).
#include "../src/ds4/ds4_markov_q8_rule.hpp"

#include <cstdio>

namespace {

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "ds4_markov_q8_rule_test: FAIL: %s\n", msg);
        ++g_fail;
    }
}

}  // namespace

int main() {
    using namespace maya::ds4;
    // env: unset 2; "1" 1; "0" 0; anything else -1 (the load fails, as before)
    check(markov_q8_env(nullptr) == 2, "unset -> default (2)");
    check(markov_q8_env("1") == 1, "1 -> requested on");
    check(markov_q8_env("0") == 0, "0 -> explicit off");
    check(markov_q8_env("") == -1, "empty -> bad");
    check(markov_q8_env("2") == -1, "2 -> bad");
    check(markov_q8_env("true") == -1, "true -> bad");
    check(markov_q8_env("1x") == -1, "1x -> bad");

    // default: drafter loaded, rank a multiple of 32, markov head F16/BF16 [vocab][rank] (2 bytes a value)
    check(markov_q8_default_on(3, 256, true, (uint64_t) 129280 * 256 * 2, 129280), "the 1214 pack's head: on");
    check(!markov_q8_default_on(0, 256, true, (uint64_t) 129280 * 256 * 2, 129280), "no drafter -> off");
    check(!markov_q8_default_on(3, 24, true, (uint64_t) 129280 * 24 * 2, 129280), "rank not whole 32-blocks -> off");
    check(!markov_q8_default_on(3, 0, true, 0, 129280), "rank 0 -> off");
    check(!markov_q8_default_on(3, 256, false, (uint64_t) 129280 * 256 * 2, 129280), "not F16/BF16 -> off");
    check(!markov_q8_default_on(3, 256, true, (uint64_t) 129280 * 256, 129280), "Q8_0-sized head (1 byte) -> off");
    check(!markov_q8_default_on(3, 256, true, 0, 129280), "no head tensor -> off");
    check(markov_q8_default_on(3, 32, true, (uint64_t) 129280 * 32 * 2, 129280), "rank 32 (one block) -> on");
    check(!markov_q8_default_on(3, 32, true, (uint64_t) 129280 * 32 * 2 + 1, 129280), "bytes not vocab*rank*2 -> off");
    check(markov_q8_default_on(1, 64, true, (uint64_t) 100 * 64 * 2, 100), "small vocab, one block -> on");

    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_markov_q8_rule_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds4_markov_q8_rule_test: ok\n");
    return 0;
}
