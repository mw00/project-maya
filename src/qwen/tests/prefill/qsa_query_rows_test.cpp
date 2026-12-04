// Exercise the split/gate kernels' launch span and offsets. Distinct signed tags identify both
// halves of every projected head without depending on float16 or sigmoid rounding.
#include "maya/qwen/prefill/qsa_query_rows.hpp"

#include <cstdio>
#include <vector>

using maya::qwen::prefill::QsaQueryRows;

template<class Rows>
bool check(int heads, int padding) {
    constexpr int tokens = 65, dim = 256;
    const int width = heads * dim, stride = width + padding;
    const int count = tokens * width;
    const int64_t ld16 = Rows::output_stride(padding ? stride : 0);
    if (Rows::elements(tokens) != count || ld16 != stride) {
        std::fprintf(stderr, "wrong launch span or stride (heads %d, padding %d)\n", heads, padding);
        return false;
    }

    std::vector<int> projected(2 * count);
    std::vector<int> want_gate(tokens * stride, 0), got_gate(tokens * stride, 0);
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < heads; ++h) {
            for (int d = 0; d < dim; ++d) {
                const int tag = t * width + h * dim + d + 1;
                const int head_start = t * (2 * width) + h * (2 * dim);
                projected[head_start + d] = tag;
                projected[head_start + dim + d] = -tag;
                want_gate[t * stride + h * dim + d] = -tag;
            }
        }
    }
    for (int64_t i = 0; i < Rows::elements(tokens); ++i) {
        const int64_t q = Rows::query_offset(i);
        if (projected.at(q) != i + 1) {
            std::fprintf(stderr, "wrong Q at lane %lld (heads %d)\n", (long long) i, heads);
            return false;
        }
        got_gate.at(Rows::output_offset(i, ld16)) = projected.at(q + Rows::head_dim);
    }
    if (got_gate != want_gate) {   // includes every padding slot
        std::fprintf(stderr, "wrong gate rows (heads %d, padding %d)\n", heads, padding);
        return false;
    }
    return true;
}

int main() {
    for (int pad : {0, 64}) {
        if (!check<QsaQueryRows<16, 256>>(16, pad) || !check<QsaQueryRows<24, 256>>(24, pad) ||
            !check<maya::qwen::prefill::CompiledQsaQueryRows>(maya::qwen::core::kCompiledGeometry.n_head, pad)) return 1;
    }
    return 0;
}
