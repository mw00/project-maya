// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#include "q4_dflash_cpu.h"

#include <cstdio>

using namespace q4;
using namespace q4::dflash_detail;

int main() {
    rows x(M::block * M::width, 1.f), base(4 * M::width), delta(4 * M::block * groups);
    x[16] = 3.f;
    base[16] = 2.f;
    delta[groups * 5 + 1] = 4.f;
    delta[groups * 6 + 1] = -3.f;
    convolve(x, base.data(), delta, 0);
    if (x[16] != 6.f || x[M::width + 16] != 14.f || x[M::width + 15] != 0.f) return 1;
    base[3 * M::width + 16] = 2.f;
    convolve(x, base.data(), delta, 1);
    if (x[16] != 0.f || x[M::width + 16] != -30.f) return 2;

    float q[M::dim]{}, out[M::dim]{}, scales[M::dim];
    std::fill_n(scales, M::dim, 2.f);
    q[0] = 1.f;
    normalize(q, scales, M::dim);
    const float mag = 2.f / std::sqrt(1.f / M::dim + M::eps);
    rotate(q, 1);
    if (std::fabs(q[0] - mag * std::cos(1.f)) > 1e-5f ||
        std::fabs(q[M::dim / 2] - mag * std::sin(1.f)) > 1e-5f) return 3;

    history cache(M::window + M::block);
    cache[0].value[0] = fp32_to_bf16(2048.f);
    cache[M::window].value[M::dim] = fp32_to_bf16(4096.f);
    cache[M::window + 1].value[M::dim] = fp32_to_bf16(8192.f);
    attend(out, q, 7, M::window, 0, cache);
    if (out[0] != 0.f) return 4;
    attend(out, q, 8, M::window, 0, cache);
    if (out[0] != 2.f) return 5;
    cache[0].key[0] = fp32_to_bf16(128.f);
    attend(out, q, 0, int(cache.size()), 0, cache);
    if (std::fabs(out[0] - 2048.f) > 1e-4f) return 6;

    float a[M::rank]{}, b[M::rank]{}, c[M::rank]{};
    a[255] = 2.f;
    b[255] = -3.f;
    c[255] = 0.5f;
    if (score(2.f, a, b, c) != -1.f) return 7;
    std::puts("DFlash2 convolution, rotary, sliding GQA and selector checks passed");
    return 0;
}
