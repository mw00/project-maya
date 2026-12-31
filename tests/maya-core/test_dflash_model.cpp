// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#include "q4_dflash_model.h"
#include <cstdio>

int main(int argc, char ** argv) try {
    using namespace q4;
    auto rejects = [](const gguf_tensor * t) {
        try {
            dflash_detail::checked(t, "fc.weight", {10240, 2048});
        } catch (const error &) {
            return true;
        }
        return false;
    };
    gguf_tensor t;
    t.n_dims = 2;
    t.ne[0] = 10240;
    t.ne[1] = 2048;
    t.type = T_Q4_K;
    if (rejects(&t) || !rejects(nullptr)) return 1;
    t.type = T_Q6_K;
    if (rejects(&t)) return 1;
    t.type = T_I32;
    if (!rejects(&t)) return 1;
    t.type = T_Q4_K;
    std::swap(t.ne[0], t.ne[1]);
    if (!rejects(&t)) return 1;
    std::swap(t.ne[0], t.ne[1]);
    t.n_dims = 3;
    if (!rejects(&t)) return 1;
    std::puts("DFlash2 tensor checks passed");
    // Optional argument: Gufo Qwen4 35B DFlash2 Q4_K_M draft GGUF.
    if (argc == 2) {
        dflash_model model(argv[1]);
        if (!model.fc->data || !model.selector_successor->data ||
            model.layers.back().down->name != "blk.4.ffn_down.weight") return 1;
        std::puts("DFlash2 draft GGUF loaded");
    }
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
