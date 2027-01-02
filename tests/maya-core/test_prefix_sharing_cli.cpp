// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#include "q4_prefix_sharing_policy.h"

#include <cstdio>

namespace {

int failures = 0;

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); \
        ++failures; \
    } \
} while (0)

void truth_table() {
    struct Case {
        const char *cli;
        const char *env;
        bool expected;
    };
    const Case cases[] = {
        {nullptr, nullptr, false}, {nullptr, "0", false}, {nullptr, "1", true},
        {"on",    nullptr, true},  {"on",    "0", true},  {"on",    "1", true},
        {"off",   nullptr, false}, {"off",   "0", false}, {"off",   "1", false},
    };
    for (const auto &c : cases) {
        maya::policy::PrefixSharingPolicy policy;
        if (c.cli) CHECK(policy.set_cli(c.cli));
        const bool actual = policy.resolve(c.env);
        if (actual != c.expected) {
            std::fprintf(stderr, "CLI=%s env=%s got=%d expected=%d\n",
                         c.cli ? c.cli : "omitted", c.env ? c.env : "unset", actual, c.expected);
        }
        CHECK(actual == c.expected);
    }
}

void spellings_and_repeats() {
    maya::policy::PrefixSharingPolicy policy;
    CHECK(policy.resolve(" YeS "));
    CHECK(!policy.resolve("unknown"));
    CHECK(!policy.set_cli("invalid"));
    CHECK(!policy.set_cli(""));
    CHECK(policy.resolve("1"));
    CHECK(policy.set_cli(nullptr));  // Bare flag.
    CHECK(policy.resolve("0"));
    CHECK(policy.set_cli("0"));
    CHECK(!policy.resolve("1"));
    CHECK(policy.set_cli("true"));
    CHECK(policy.resolve("0"));
    CHECK(policy.set_cli("false"));
    CHECK(!policy.resolve("1"));
    CHECK(policy.set_cli("1"));
    CHECK(policy.resolve("0"));
}

}  // namespace

int main() {
    truth_table();
    spellings_and_repeats();
    std::printf("prefix sharing: 9 combinations plus spellings and repeats, %d failures\n", failures);
    return failures ? 1 : 0;
}
