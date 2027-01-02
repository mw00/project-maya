// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md

#include "q4_modes.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

// Perturb only the losing logit on the chunked pass so both passes still pick 0, then 1.
struct parts_backend final : q4::backend {
    q4::backend_info bi;
    float prompt_delta = 0.0f;
    float decode_delta = 0.0f;
    bool  chunked      = false;

    parts_backend() {
        bi.n_vocab = 2;
        bi.n_ctx   = 4;
    }

    const q4::backend_info & info() const override { return bi; }
    q4::backend_memory memory() const override { return {}; }
    q4::backend_counters counters() const override { return {}; }
    int32_t seq_new() override { return 0; }
    void seq_free(int32_t) override {}
    void seq_clear(int32_t) override {}
    void seq_copy(int32_t, int32_t) override {}
    int64_t seq_len(int32_t) const override { return 0; }
    q4::restore_point rp_take(int32_t) override { return {}; }
    void rp_free(int32_t) override {}
    void seq_restore(int32_t, int32_t) override {}

    q4::append_result append(int32_t, const q4::seq_input & in, const q4::append_options & opt) override {
        if (in.n > 1) {
            chunked = opt.chunk < in.n;
            *opt.logits_out = {4.0f, chunked ? prompt_delta : 0.0f};
        } else {
            *opt.logits_out = {chunked ? decode_delta : 0.0f, 4.0f};
        }
        return {in.n, {}};
    }
};

}  // namespace

#define CHECK(expr)                                                              \
    do {                                                                         \
        if (!(expr)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

int main() {
    q4::parts_check_options opts;
    opts.ids       = {1, 0};
    opts.parts     = 1;
    opts.n_predict = 2;
    const std::vector<int32_t> expected = {0, 1};
    int failures = 0;

    parts_backend prompt_only;
    prompt_only.prompt_delta = 0.25f;
    const auto a = q4::run_parts_check(prompt_only, opts);
    CHECK(!a.same_row);
    CHECK(a.max_diff == 0.25);
    CHECK(a.same_tokens);
    CHECK(a.tokens == expected);

    parts_backend decode_only;
    decode_only.decode_delta = 0.25f;
    const auto b = q4::run_parts_check(decode_only, opts);
    CHECK(b.same_row);
    CHECK(b.max_diff == 0.0);
    CHECK(b.same_tokens);
    CHECK(b.tokens == expected);

    return failures == 0 ? 0 : 1;
}
