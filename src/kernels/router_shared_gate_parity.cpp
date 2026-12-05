#include "../core/verify_router.hpp"
#include "maya/kernels/bf16_bits.hpp"
#include "maya/kernels/f16_bits.hpp"
#include "maya/kernels/native_mmvq.hpp"
#include "maya/kernels/shared_expert.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace maya::kernels;
using maya::core::WeightKind;
using maya::core::WeightRef;
using maya::core::detail::VerifyRouterPath;

constexpr int hidden = 2048, experts = 256, top_k = 8, max_tokens = 8, shared_tokens = 4;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "router_shared_gate_parity: %s\n", cudaGetErrorString(error));
        std::exit(1);
    }
}

template <typename T>
struct Buffer {
    T* data;
    size_t size;
    explicit Buffer(size_t count) : size(count) { check(cudaMalloc(&data, size * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { check(cudaFree(data)); }
    void upload(const std::vector<T>& values) {
        require(values.size() == size, "wrong fixture size");
        check(cudaMemcpy(data, values.data(), size * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        std::vector<T> values(size);
        check(cudaMemcpy(values.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost));
        return values;
    }
};

WeightRef bf16_weight(const uint16_t* data, int rows) {
    WeightRef ref;
    ref.data = data;
    ref.kind = WeightKind::Bf16InF32;
    ref.ne0 = hidden;
    ref.ne1 = rows;
    ref.elements = hidden * std::max(rows, 1);
    ref.bytes = ref.elements * sizeof(uint16_t);
    return ref;
}

void gate_metadata() {
    alignas(4) uint16_t storage[hidden]{};
    using maya::core::detail::checked_shared_gate_row;
    for (int rows : {0, 1})
        require(checked_shared_gate_row(bf16_weight(storage, rows), hidden) == storage, "valid BF16 vector rejected");

    auto reject = [](WeightRef gate) {
        try {
            checked_shared_gate_row(gate, hidden);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("invalid BF16 shared gate accepted");
    };
    auto gate = bf16_weight(storage, 0);
    gate.kind = WeightKind::F32;
    reject(gate);
    reject(bf16_weight(nullptr, 0));
    reject(bf16_weight(storage + 1, 0));
    reject(bf16_weight(storage, 2));
    gate = bf16_weight(storage, 0);
    --gate.ne0;
    reject(gate);
    gate = bf16_weight(storage, 0);
    ++gate.elements;
    reject(gate);
    gate = bf16_weight(storage, 0);
    --gate.bytes;
    reject(gate);
}

void identical(const std::vector<float>& expected, const std::vector<float>& actual, const char* what, int tokens) {
    if (expected.size() != actual.size() ||
        std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)) != 0)
        throw std::runtime_error(std::string(what) + " differs for " + std::to_string(tokens) + " rows");
}

std::vector<float> activations(int stride) {
    std::vector<float> x((max_tokens + 2) * stride, -77.0f);
    for (int t = 0; t < max_tokens; ++t)
        for (int i = 0; i < hidden; ++i)
            x[(t + 1) * stride + i] = ((i * 19 + t * 71) % 277 - 120) / 273.0f;
    return x;
}

std::vector<float> shared_projection_activations() {
    const auto host_x = activations(hidden);
    const auto first = host_x.begin() + hidden;
    std::vector<float> active(first, first + shared_tokens * hidden);
    require(std::all_of(active.begin(), active.end(), [](float v) { return std::abs(v) < 1.0f; }),
            "shared projection activations include a guard row");
    return active;
}

template <typename Project>
void replay_projection(cudaStream_t stream, size_t launches, Project project) {
    cudaGraph_t graph;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    project();
    check(cudaStreamEndCapture(stream, &graph));
    size_t nodes = 0;
    check(cudaGraphGetNodes(graph, nullptr, &nodes));
    require(nodes == launches, "unexpected number of projection launches in the verify graph");
    cudaGraphExec_t executable;
    check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
}

void strided_projection(const uint16_t* router, const uint16_t* gate, cudaStream_t stream) {
    constexpr int ldx = hidden + 6, ldy = experts + 5, ldg = 3;
    Buffer<float> x((max_tokens + 2) * ldx), y((max_tokens + 2) * ldy), g((max_tokens + 2) * ldg);
    x.upload(activations(ldx));
    for (int n = 2; n <= max_tokens; ++n) {
        const auto reset = [&] {
            check(cudaMemsetAsync(y.data, 0xff, y.size * sizeof(float), stream));
            check(cudaMemsetAsync(g.data, 0xff, g.size * sizeof(float), stream));
        };
        reset();
        replay_projection(stream, 2, [&] {
            bf16_gemv_fp32_mmvf_multi(x.data + ldx, ldx, router, y.data + ldy, ldy, hidden, experts, n, stream);
            bf16_gemv_fp32_mmvf_multi(x.data + ldx, ldx, gate, g.data + ldg, ldg, hidden, 1, n, stream);
        });
        const auto logits = y.read(), raw = g.read();
        for (int t = 1; t <= n; ++t)
            require(std::isfinite(raw[t * ldg]) && std::isfinite(logits[t * ldy]), "unwritten reference projection");
        reset();
        replay_projection(stream, 1, [&] {
            bf16_router_256_shared_gate(x.data + ldx, ldx, router, y.data + ldy, ldy,
                                        gate, g.data + ldg, ldg, hidden, n, stream);
        });
        // Compare the entire buffers, including padding, inactive rows and both ends of the window.
        identical(logits, y.read(), "strided router logits", n);
        identical(raw, g.read(), "strided raw gate", n);
    }
}

void shared_output(const WeightRef& router, const WeightRef& gate, cudaStream_t stream, bool default_off) {
    using maya::core::detail::try_batch_verify_router;
    constexpr int ff = 32, q8_0 = 8, rows = max_tokens + 2;
    Buffer<float> x(rows * hidden), logits(rows * experts), weights(rows * top_k), g(rows), out(rows * hidden);
    Buffer<int> ids(rows * top_k);
    Buffer<float> gate_proj(rows * ff), up_proj(rows * ff);
    Buffer<uint8_t> xq(native_q8_1_bytes(hidden, max_tokens)), projection(native_mmvq_weight_bytes(q8_0, hidden, ff));
    x.upload(activations(hidden));
    // Both projection shapes have hidden * ff elements. Each Q8_0 block has scale 1/128 and all codes +1.
    std::vector<uint8_t> blocks(projection.size, 1);
    const uint16_t scale = f16_from_f32(1.0f / 128);
    for (size_t block = 0; block < blocks.size(); block += 34) std::memcpy(&blocks[block], &scale, sizeof(scale));
    projection.upload(blocks);
    NativeSharedWeights native{q8_0, q8_0, q8_0, projection.data, projection.data, projection.data, xq.data};
    const auto* gate_row = static_cast<const uint16_t*>(gate.data);
    for (int n = 2; n <= max_tokens; ++n) {
        auto route = [&](const WeightRef* candidate, float* raw) {
            check(cudaMemsetAsync(logits.data, 0xff, logits.size * sizeof(float), stream));
            check(cudaMemsetAsync(ids.data, 0xff, ids.size * sizeof(int), stream));
            check(cudaMemsetAsync(weights.data, 0xff, weights.size * sizeof(float), stream));
            return try_batch_verify_router(&router, x.data + hidden, logits.data + experts, ids.data + top_k,
                                           weights.data + top_k, hidden, experts, top_k, n, true, stream, candidate, raw);
        };
        auto consume = [&](const uint16_t* source, bool ready) {
            check(cudaMemsetAsync(out.data, 0xff, out.size * sizeof(float), stream));
            shared_expert_multi(n, x.data + hidden, nullptr, native, source, gate_proj.data + ff, up_proj.data + ff,
                                g.data + 1, out.data + hidden, hidden, ff, stream, ready);
            check(cudaStreamSynchronize(stream));
        };
        shared_expert_set_native_bf16(false);
        require(route(&gate, g.data + 1) == VerifyRouterPath::Batch, "non-native gate co-launched");
        shared_expert_set_native_bf16(true);
        require(route(nullptr, g.data + 1) == VerifyRouterPath::Batch, "absent optional gate co-launched");
        require(route(&gate, nullptr) == VerifyRouterPath::Batch, "absent optional output co-launched");
        check(cudaMemsetAsync(g.data, 0xff, g.size * sizeof(float), stream));
        consume(gate_row, false);
        const auto expected = out.read(), sigmoid = g.read();
        const auto expected_logits = logits.read(), expected_weights = weights.read();
        const auto expected_ids = ids.read();
        for (int t = 1; t <= n; ++t) {
            require(sigmoid[t] > 0.0f && sigmoid[t] < 1.0f, "saturated reference gate");
            require(std::isfinite(expected[t * hidden]) && expected[t * hidden] != 0.0f, "degenerate shared output");
        }
        check(cudaMemsetAsync(g.data, 0xff, g.size * sizeof(float), stream));
        if (default_off) {
            check(cudaStreamSynchronize(stream));
            const auto guard = g.read();
            require(route(&gate, g.data + 1) == VerifyRouterPath::Batch, "default router co-launched the shared gate");
            check(cudaStreamSynchronize(stream));
            identical(guard, g.read(), "default router gate scratch", n);
            consume(gate_row, false);
        } else {
            require(route(&gate, g.data + 1) == VerifyRouterPath::BatchWithSharedGate,
                    "native gate not co-launched (requires MAYA_QWEN4_ROUTER_SHARED_GATE=1 and MAYA_DEC_BATCH=1)");
            // No gate weight is supplied to the consumer: a redundant GEMV must not silently pass this test.
            consume(nullptr, true);
        }
        identical(expected_logits, logits.read(), "verify logits", n);
        require(expected_ids == ids.read(), "verify expert IDs differ");
        identical(expected_weights, weights.read(), "verify expert weights", n);
        identical(sigmoid, g.read(), "sigmoid", n);
        identical(expected, out.read(), "scaled shared output", n);
    }
    shared_expert_set_native_bf16(false);
}

void shared_projection_formats(const uint16_t* gate_inp, cudaStream_t stream, bool mixed) {
    constexpr int tokens = shared_tokens, ff = 32, q8_0 = 8;
    Buffer<float> x(tokens * hidden), scalar(tokens * hidden), batch(tokens * hidden);
    Buffer<float> gate(tokens * ff), up(tokens * ff), raw_gate(tokens);
    Buffer<uint8_t> xq(native_q8_1_bytes(hidden, tokens)), blocks(native_mmvq_weight_bytes(q8_0, hidden, ff));
    Buffer<uint16_t> bf16(hidden * ff);
    Buffer<float> scratch(shared_expert_scratch_bytes(ff) / sizeof(float));
    x.upload(shared_projection_activations());
    bf16.upload(std::vector<uint16_t>(bf16.size, bf16_from_f32(1.0f / 128)));
    if (mixed) {
        std::vector<uint8_t> packed(blocks.size, 1);
        const uint16_t scale = f16_from_f32(1.0f / 64);
        for (size_t block = 0; block < packed.size(); block += 34) std::memcpy(&packed[block], &scale, sizeof(scale));
        blocks.upload(packed);
    }

    NativeSharedWeights weights;
    weights.gate_bf16 = weights.up_bf16 = weights.down_bf16 = bf16.data;
    if (mixed) {
        weights.gate_data = blocks.data;
        weights.gate_type = q8_0;
        weights.q8_1 = xq.data;
    }
    NativeSharedWeights scalar_weights = weights;
    if (mixed) scalar_weights.gate_bf16 = nullptr;
    shared_expert_set_native_bf16(true);
    const SForm none{};
    for (int t = 0; t < tokens; ++t) {
        shared_expert(nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr,
                      none, nullptr, nullptr, nullptr, gate_inp, scratch.data, scalar.data + t * hidden,
                      hidden, ff, 32, stream, x.data + t * hidden, &scalar_weights);
    }
    bf16_gemv_fp32_mmvf_multi(x.data, hidden, gate_inp, raw_gate.data, 1, hidden, 1, tokens, stream);
    shared_expert_multi(tokens, x.data, nullptr, weights, nullptr, gate.data, up.data, raw_gate.data,
                        batch.data, hidden, ff, stream, true);
    check(cudaStreamSynchronize(stream));
    const auto expected = scalar.read();
    require(std::isfinite(expected.front()) && expected.front() != 0.0f, "degenerate spec-4 shared fixture");
    identical(expected, batch.read(), mixed ? "mixed shared expert" : "BF16 shared expert", tokens);
    shared_expert_set_native_bf16(false);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        gate_metadata();
        if (argc == 2 && std::strcmp(argv[1], "--weights-only") == 0) {
            shared_projection_activations();
            std::puts("BF16 shared gate metadata OK");
            return 0;
        }
        const bool default_off = argc == 2 && std::strcmp(argv[1], "--default-off") == 0;
        require(argc == 1 || default_off, "usage: router_shared_gate_parity [--weights-only|--default-off]");
        if (default_off)
            require(std::getenv("MAYA_QWEN4_ROUTER_SHARED_GATE") == nullptr, "--default-off requires the opt-in to be unset");
        std::vector<uint16_t> matrix(experts * hidden), gate(hidden);
        for (int i = 0; i < experts * hidden; ++i)
            matrix[i] = bf16_from_f32(((i * 37 + i / hidden * 17) % 211 - 105) / 4096.0f);
        for (int i = 0; i < hidden; ++i)
            gate[i] = bf16_from_f32(((i * 7) % 113 - 56) / 1024.0f);
        Buffer<uint16_t> d_router(matrix.size()), d_gate(gate.size());
        d_router.upload(matrix);
        d_gate.upload(gate);
        cudaStream_t stream;
        check(cudaStreamCreate(&stream));
        if (!default_off) strided_projection(d_router.data, d_gate.data, stream);
        shared_output(bf16_weight(d_router.data, experts), bf16_weight(d_gate.data, 0), stream, default_off);
        if (!default_off) {
            shared_projection_formats(d_gate.data, stream, false);
            shared_projection_formats(d_gate.data, stream, true);
        }
        check(cudaStreamDestroy(stream));
        std::puts(default_off ? "Qwen4 default router, 2..8 rows: gate scratch untouched, separate gate bit-identical"
                              : "Qwen4 router + shared gate, 2..8 rows: bit-identical");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
