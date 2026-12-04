#include "maya/prefill/gemm.hpp"
#include "maya/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template <typename T>
struct Buffer {
    T* data;
    explicit Buffer(const std::vector<T>& values) {
        check(cudaMalloc(&data, values.size() * sizeof(T)));
        check(cudaMemcpy(data, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }
    void read(std::vector<T>& values) {
        check(cudaMemcpy(values.data(), data, values.size() * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

bool combine(int width, int k) {
    constexpr int tokens = 2;
    std::vector<float> parts(tokens * k * width), weights(tokens * k), shared(tokens * width, 2.0f);
    std::vector<int> slots(tokens * k);
    for (int i = 0; i < tokens * k; ++i) {
        slots[i] = tokens * k - 1 - i;
        weights[i] = static_cast<float>(i + 1);
        for (int d = 0; d < width; ++d) parts[i * width + d] = static_cast<float>(i + d % 13);
    }
    std::vector<float> result(tokens * width + 1, -1.0f);
    Buffer<int> ids(slots);
    Buffer<float> w(weights), experts(parts), sh(shared), gate(std::vector<float>(tokens, 0.0f)), out(result);
    maya::prefill::moe_combine(experts.data, ids.data, w.data, sh.data, gate.data, out.data, tokens, width, k, nullptr);
    out.read(result);
    for (int i = 0; i < tokens * width; ++i) {
        float expected = 1.0f;
        for (int rank = 0; rank < k; ++rank) {
            const int j = (i / width) * k + rank;
            expected += weights[j] * parts[slots[j] * width + i % width];
        }
        if (result[i] != expected) return false;
    }
    return result.back() == -1.0f;
}

bool residual(int width) {
    constexpr int tokens = 3, streams = 4;
    const int elements = tokens * streams * width;
    std::vector<float> embeddings(tokens * width), norms(streams * width), result(elements + 1, -1);
    for (int i = 0; i < tokens * width; ++i) embeddings[i] = static_cast<float>(i % 31 - 15);
    for (int i = 0; i < streams * width; ++i) norms[i] = static_cast<float>(i % 11);
    Buffer<float> e(embeddings), norm(norms), bo(embeddings), fused(result), separate(result);
    Buffer<float> inj(std::vector<float>(tokens * streams, 0));
    std::vector<float> rs(tokens * streams);
    std::vector<uint16_t> bf(elements);
    Buffer<float> scales(rs), scales_ref(rs);
    Buffer<uint16_t> image(bf), image_ref(bf);
    for (auto dest : {fused.data, separate.data}) maya::prefill::gr_broadcast(e.data, dest, tokens, width, nullptr);
    maya::prefill::gr_write_norm_rs(fused.data, bo.data, inj.data, streams, norm.data, 1e-6f,
                                    scales.data, image.data, tokens, width, nullptr);
    maya::prefill::gr_write(separate.data, bo.data, inj.data, streams, tokens, width, nullptr);
    maya::prefill::gr_norm_rs(separate.data, norm.data, 1e-6f, scales_ref.data, image_ref.data, tokens, width, nullptr);
    fused.read(result);
    for (int i = 0; i < elements; ++i) {
        if (result[i] != 2 * embeddings[i / (streams * width) * width + i % width]) return false;
    }
    if (result.back() != -1) return false;
    std::vector<float> expected_rs(rs.size());
    std::vector<uint16_t> expected_bf(bf.size());
    scales.read(rs); scales_ref.read(expected_rs);
    image.read(bf); image_ref.read(expected_bf);
    return rs == expected_rs && bf == expected_bf;
}

bool recurrence(int value_heads) {
    constexpr int dim = 128, key_heads = 16, tokens = 2;
    const int value_width = value_heads * dim, channels = 2 * key_heads * dim + value_width;
    std::vector<float> h(tokens * channels, 0.0f), y(tokens * value_width, 0.0f), state(value_width * dim, 0.0f);
    for (int t = 0; t < tokens; ++t) {
        float* row = h.data() + t * channels;
        for (int head = 0; head < key_heads; ++head) {
            row[head * dim + head] = 1;
            row[(key_heads + head) * dim + head] = 1;
        }
        for (int j = 0; j < value_width; ++j) row[2 * key_heads * dim + j] = static_cast<float>(1 + t + j % 19);
    }
    Buffer<float> st(state), inputs(h), z(y), gate(std::vector<float>(tokens * value_heads, 0));
    Buffer<float> beta(std::vector<float>(tokens * value_heads, 1)), gamma(std::vector<float>(dim, 1)), out(y);
    Buffer<uint16_t> half(std::vector<uint16_t>(y.size(), 0));
    maya::prefill::gdn_recurrence(st.data, inputs.data, gate.data, beta.data, z.data, gamma.data, 1e-6f, out.data,
                                  half.data, tokens, key_heads, value_heads, nullptr);
    st.read(state);
    out.read(y);
    for (int head = 0; head < value_heads; ++head) {
        for (int t = 0; t < tokens; ++t) {
            const float* values = h.data() + (t + 1) * channels - value_width + head * dim;
            double squares = 0;
            for (int d = 0; d < dim; ++d) squares += values[d] * values[d];
            const double scale = 0.5 / std::sqrt(squares / dim + dim * 1e-6);
            for (int d = 0; d < dim; ++d) {
                const double error = std::abs(y[t * value_width + head * dim + d] - scale * values[d]);
                if (!(error <= 1e-5)) return false;
                if (t == tokens - 1 && state[(head % key_heads) * value_width + head * dim + d] != values[d])
                    return false;
            }
        }
    }
    return true;
}

bool attention_gate(int heads) {
    constexpr int tokens = 2, dim = 256;
    const int elements = tokens * heads * dim;
    std::vector<float> q_full(2 * elements), q(elements + 1, -1.0f);
    std::vector<uint16_t> gated(elements + 1, 0xffff);
    for (int i = 0; i < elements; ++i) {
        const int row = i / dim, offset = 2 * row * dim + i % dim;
        q_full[offset] = static_cast<float>(i + 1);
        q_full[offset + dim] = row % 2 ? 100.0f : 0.0f;
    }
    Buffer<float> projected(q_full), query(q), attn(std::vector<float>(elements, 2.0f));
    Buffer<uint16_t> output(gated);
    maya::prefill::split_q(projected.data, query.data, tokens * heads, dim, nullptr);
    maya::prefill::gate_attn(attn.data, projected.data, output.data, tokens * heads, dim, nullptr);
    query.read(q);
    output.read(gated);
    for (int i = 0; i < elements; ++i)
        if (q[i] != i + 1 || gated[i] != (i / dim % 2 ? 0x4000 : 0x3c00)) return false;
    return q.back() == -1.0f && gated.back() == 0xffff;
}

constexpr int projection_width = 16;
// At 1 + 1/256 the BF16 tie rounds down; the FP32 value just above it rounds up.
constexpr float above_bf16_tie = 1.0f + 1.0f / 256 + 1.0f / 8192;

bool bf16_prefill_projection(const Buffer<uint16_t>& input) {
    std::vector<uint16_t> copy_first(projection_width, 0);
    copy_first.front() = 0x3f80;
    Buffer<uint16_t> weight(copy_first);
    std::vector<float> result(1, 0);
    Buffer<float> out(result);
    maya::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(nullptr, 0, err)) throw std::runtime_error(err);
    gemm.bf16(input.data, weight.data, out.data, 1, 1, projection_width);
    out.read(result);
    return result[0] == 1.0f + 1.0f / 128;
}

bool gdn_output_bf16() {
    Buffer<float> normalized(std::vector<float>(projection_width, above_bf16_tie));
    Buffer<uint16_t> image(std::vector<uint16_t>(projection_width, 0xffff));
    maya::prefill::to_bf16(normalized.data, image.data, projection_width, nullptr);
    return bf16_prefill_projection(image);
}

bool attention_gate_bf16() {
    Buffer<float> projected(std::vector<float>(2 * projection_width, 0.0f));
    Buffer<float> attn(std::vector<float>(projection_width, 2 * above_bf16_tie));
    Buffer<uint16_t> output(std::vector<uint16_t>(projection_width, 0xffff));
    maya::prefill::gate_attn(attn.data, projected.data, output.data, 1, projection_width, nullptr, true);
    return bf16_prefill_projection(output);
}

bool shared_swiglu_bf16() {
    // exp(-128) is too small to affect the FP32 sigmoid.
    Buffer<float> gate(std::vector<float>(projection_width, 128.0f));
    Buffer<float> up(std::vector<float>(projection_width, above_bf16_tie / 128));
    Buffer<uint16_t> output(std::vector<uint16_t>(projection_width, 0xffff));
    maya::prefill::swiglu_pair(gate.data, up.data, output.data, 1, projection_width, nullptr, true);
    return bf16_prefill_projection(output);
}

bool routing(int experts, int k) {
    constexpr int tokens = 2;
    std::vector<float> logits(tokens * experts);
    for (int i = 0; i < experts; ++i) {
        logits[i] = static_cast<float>(i) / experts;
        logits[experts + i] = 0;
    }
    std::vector<int> ids(tokens * k + 16, -1);
    std::vector<float> weights(ids.size(), -1);
    Buffer<float> in(logits), w(weights);
    Buffer<int> out(ids);
    maya::prefill::route(in.data, out.data, w.data, tokens, experts, k, nullptr);
    out.read(ids);
    w.read(weights);
    for (int t = 0; t < tokens; ++t) {
        double sum = 0;
        for (int rank = 0; rank < k; ++rank)
            sum += std::exp(static_cast<double>(logits[t * experts + (t ? rank : experts - rank - 1)]));
        for (int rank = 0; rank < k; ++rank) {
            const int expert = t ? rank : experts - rank - 1;
            const double expected = std::exp(static_cast<double>(logits[t * experts + expert])) / sum;
            if (ids[t * k + rank] != expert || !(std::abs(weights[t * k + rank] - expected) <= 1e-6)) return false;
        }
    }
    return ids[tokens * k] == -1 && weights[tokens * k] == -1;
}

}  // namespace

int main() {
    for (auto [experts, k] : {std::pair{512, 10}, std::pair{256, 8}}) {
        if (!routing(experts, k)) {
            std::fprintf(stderr, "incorrect routing for %d experts, top %d\n", experts, k);
            return 1;
        }
    }
    for (auto [width, k] : {std::pair{2560, 10}, std::pair{2048, 8}}) {
        if (!combine(width, k)) {
            std::fprintf(stderr, "incorrect MoE combination at width %d, top %d\n", width, k);
            return 1;
        }
        if (!residual(width)) {
            std::fprintf(stderr, "incorrect residual write/normalization at width %d\n", width);
            return 1;
        }
    }
    for (int heads : {32, 48}) {
        if (!recurrence(heads)) {
            std::fprintf(stderr, "incorrect GDN recurrence with %d value heads\n", heads);
            return 1;
        }
    }
    for (int heads : {16, 24}) {
        if (!attention_gate(heads)) {
            std::fprintf(stderr, "incorrect QSA query split or attention gate with %d heads\n", heads);
            return 1;
        }
    }
    if (!gdn_output_bf16()) {
        std::fprintf(stderr, "GDN output projection did not consume BF16 rounded directly from FP32\n");
        return 1;
    }
    if (!attention_gate_bf16()) {
        std::fprintf(stderr, "QSA gate did not round its FP32 product directly to BF16\n");
        return 1;
    }
    if (!shared_swiglu_bf16()) {
        std::fprintf(stderr, "shared SwiGLU did not round its FP32 product directly to BF16\n");
        return 1;
    }
}
