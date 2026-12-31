// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#include "q4_dev_pipeline.h"
#include "q4_fake_backend.h"

#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    for (int count = 1; count <= 4; ++count) {
        for (int devices = 2; devices <= 8; ++devices) {
            std::vector<int> residual(devices, -1), next(count);
            int read = 0;
            bool ok = true;
            q4_decode_pipeline(count, devices, [&](int s, int d) {
                ok &= next.at(s)++ == d;
                ok &= residual.at(d) == s - 1;
                if (d > 0) {
                    ok &= residual.at(d - 1) == s;
                }
                residual.at(d) = s;
            }, [&](int s) {
                ok &= residual.back() == s && read++ == s;
                // All upstream stages in this wave must launch before the blocking download.
                for (int d = 0; d < devices; ++d) {
                    ok &= residual.at(d) == std::min(count - 1, s + devices - 1 - d);
                }
            });
            CHECK(ok && read == count);
        }
    }

    q4test::fake_backend batched, serial;
    CHECK(!batched.grouped_verify());
    int32_t tokens[] = {4, 1, 2, 7};
    std::vector<q4::append_entry> entries(2);
    std::vector<float> expected[2], got[2];
    for (int i = 0; i < 2; ++i) {
        auto & e = entries[i];
        e.seq = batched.seq_new();
        e.in.tokens = tokens + i;
        e.in.n = i == 0 ? 1 : 3;
        e.opt.logits = i == 0 ? q4::logits_mode::last : q4::logits_mode::all;
        e.opt.logits_out = &expected[i];
        serial.append(serial.seq_new(), e.in, e.opt);
        e.opt.logits_out = &got[i];
    }
    entries[1].opt.verify_window = true;
    bool threw = false;
    try {
        batched.append_batch(entries);
    } catch (const q4::error &) {
        threw = true;
    }
    CHECK(threw && batched.computed == 0);
    entries[1].opt.verify_window = false;
    batched.append_batch(entries);
    CHECK(got[0] == expected[0] && got[1] == expected[1]);
    CHECK(got[0].size() == batched.info().n_vocab && got[1].size() == 3 * got[0].size());
    std::puts("decode pipeline: ok");
    return 0;
}
