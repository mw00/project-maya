// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/blobs.md
#include "blobs/contract.h"
#include <cstdio>
#include <string>

namespace {
using namespace blob_test;

// Touch exactly the first padding byte of a non-word-sized allocation.
MAYA_BLOB_ENTRY(overrun, reverse_args) {
    if (!MAYA_LANE) MAYA_LOCAL(unsigned char)[args.count] ^= 1;
    MAYA_RETURN();
}

// This operation reads its bias from the first row in the batch. Its
// descriptor deliberately claims each row can be evaluated in isolation.
MAYA_BLOB_ENTRY(coupled_rows, reverse_args) {
    const maya_u32 lane = MAYA_LANE;
    const maya_u64 start = (maya_u64)MAYA_GROUP * args.count;
    if (lane < args.count) {
        const auto *x = MAYA_GLOBAL(const maya_u32, args.input);
        MAYA_GLOBAL(maya_u32, args.output)[start + lane] =
            x[start + args.count - 1 - lane] + args.bias + x[0];
    }
    MAYA_RETURN();
}

template<class Kernel>
words emulate(Kernel kernel, const words &input, uint32_t count, uint32_t width) {
    words out(input.size() + 2, pad);
    reverse_args args{uintptr_t(input.data()), uintptr_t(out.data() + 1), count, bias};
    maya::gpu::emulate(kernel, uint32_t(input.size() / count), width, args, count * 4);
    return unguard(out);
}
words emulate_reverse(const words &input, uint32_t count, uint32_t width) {
    return emulate(reverse_row, input, count, width);
}
} // namespace

int main() {
    using namespace blob_test;
    try {
        maya::gpu::emulate(overrun, 1, 16, reverse_args{0, 0, 7, 0}, 7);
        return 1;
    } catch (const std::runtime_error &e) {
        if (std::string(e.what()) != "blob local overflow") return 1;
    }
    auto false_claim = reverse;
    false_claim.name = "coupled_rows";
    false_claim.cpu = [](const words &input, uint32_t count) {
        auto output = reference(input, count);
        for (auto &v : output) v += input[0];
        return output;
    };
    auto coupled = [](const words &input, uint32_t count, uint32_t width) {
        return emulate(coupled_rows, input, count, width);
    };
    if (check(false_claim, coupled) != verdict::row) return 1;
    std::puts("RED G6 coupled_rows");
    check_claims(emulate_reverse);
    if (check(reverse, emulate_reverse) != verdict::pass) return 1;
    std::puts("PASS blob emulator, reference, repeatability, row and partition checks, false claim rejected");
    return 0;
}
