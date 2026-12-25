#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <span>

#if !defined(MAYA_USE_HIP) && !defined(MAYA_GPU_PORTABLE) && CUDART_VERSION >= 13000
namespace ik2::decode_burst {

inline constexpr int kMaxSteps = 16;
inline constexpr int kMaxStops = 32;

struct Step {
    int token_pos[2];
    int active;
};

struct Input {
    Step first;
    int limit;
    int stop_count;
    int stops[kMaxStops];
};

struct Result {
    int count;
    int tokens[kMaxSteps];
};

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw status;
}

struct Graph {
    cudaGraph_t graph = nullptr;

    Graph() { check(cudaGraphCreate(&graph, 0)); }
    ~Graph() { cudaGraphDestroy(graph); }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
};

static __global__ void begin(const Input* input, Step* feedback, Result* result) {
    *feedback = input->first;
    result->count = 0;
}

static __global__ void set_gate(const Step* step, cudaGraphConditionalHandle gate) {
    cudaGraphSetConditional(gate, step->active);
}

static __global__ void record(const Input* input, const int* argmax, const int* position, Step* feedback, Result* result) {
    const int token = *argmax;
    const int count = result->count + 1;
    result->tokens[count - 1] = token;
    result->count = count;
    bool active = count < input->limit;
    for (int i = 0; i < input->stop_count; ++i) active &= token != input->stops[i];
    *feedback = {{token, *position + 1}, active};
}

struct Transfer {
    const void* source;
    void* destination;
    size_t bytes;
};

struct Burst {
    Step* step = nullptr;
    Input* host_input = nullptr;
    Result* host_result = nullptr;
    Step* feedback_host = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool unavailable = false;

    void clear() {
        if (exec) check(cudaGraphExecDestroy(exec));
        exec = nullptr;
    }

    void allocate() {
        RestoreDevice restore;
        check(cudaSetDevice(0));
        if (!host_input) {
            check(cudaHostAlloc(&host_input, sizeof(Input), cudaHostAllocPortable));
            check(cudaHostAlloc(&host_result, sizeof(Result), cudaHostAllocPortable));
            check(cudaHostAlloc(&feedback_host, sizeof(Step), cudaHostAllocPortable));
            *host_input = {};
            check(cudaMalloc(&step, sizeof(Step)));
        }
        check(cudaSetDevice(1));
        if (!device_input) {
            check(cudaMalloc(&device_input, sizeof(Input)));
            check(cudaMalloc(&device_result, sizeof(Result)));
            check(cudaMalloc(&feedback, sizeof(Step)));
        }
    }

    // The outer graph contains both devices. Each conditional directly captures its own device's kernels.
    template <class RunFirst, class RunLast>
    void build(int steps, cudaStream_t first_stream, cudaStream_t last_stream, RunFirst run_first, RunLast run_last,
               void* activation_host, std::span<const Transfer> activations, const int* argmax, const int* pos) {
        RestoreDevice restore;
        check(cudaSetDevice(0));
        Graph g;
        cudaGraphNode_t tail = nullptr;
        auto copy = [&](void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
            cudaGraphNode_t node;
            check(cudaGraphAddMemcpyNode1D(&node, g.graph, tail ? &tail : nullptr, tail ? 1 : 0, dst, src, bytes, kind));
            tail = node;
        };
        auto gated = [&](const Step* on, cudaStream_t stream, auto run_stage) {
            cudaGraphConditionalHandle gate;
            check(cudaGraphConditionalHandleCreate(&gate, g.graph));
            void* args[] = {&on, &gate};
            tail = add_kernel(g.graph, tail, (void*) set_gate, args);
            cudaGraphNodeParams cond{};
            cond.type = cudaGraphNodeTypeConditional;
            cond.conditional.handle = gate;
            cond.conditional.type = cudaGraphCondTypeIf;
            cond.conditional.size = 1;
            cudaGraphNode_t node;
            check(cudaGraphAddNode(&node, g.graph, &tail, nullptr, 1, &cond));
            tail = node;
            check(cudaStreamBeginCaptureToGraph(stream, cond.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                                cudaStreamCaptureModeThreadLocal));
            run_stage();
            cudaGraph_t captured = nullptr;
            check(cudaStreamEndCapture(stream, &captured));
        };

        check(cudaSetDevice(1));
        copy(device_input, host_input, sizeof(Input), cudaMemcpyHostToDevice);
        void* initial[] = {&device_input, &feedback, &device_result};
        tail = add_kernel(g.graph, tail, (void*) begin, initial);
        check(cudaSetDevice(0));
        copy(step, &host_input->first, sizeof(Step), cudaMemcpyHostToDevice);

        for (int i = 0; i < steps; ++i) {
            gated(step, first_stream, run_first);
            auto* wire = static_cast<uint8_t*>(activation_host);
            for (const auto& transfer : activations) {
                copy(wire, transfer.source, transfer.bytes, cudaMemcpyDeviceToHost);
                wire += transfer.bytes;
            }
            check(cudaSetDevice(1));
            wire = static_cast<uint8_t*>(activation_host);
            for (const auto& transfer : activations) {
                copy(transfer.destination, wire, transfer.bytes, cudaMemcpyHostToDevice);
                wire += transfer.bytes;
            }
            gated(feedback, last_stream, [&] {
                run_last();
                record<<<1, 1, 0, last_stream>>>(device_input, argmax, pos, feedback, device_result);
            });
            if (i + 1 < steps) {
                copy(feedback_host, feedback, sizeof(Step), cudaMemcpyDeviceToHost);
                check(cudaSetDevice(0));
                copy(step, feedback_host, sizeof(Step), cudaMemcpyHostToDevice);
            }
        }
        copy(host_result, device_result, sizeof(Result), cudaMemcpyDeviceToHost);
        check(cudaSetDevice(0));
        check(cudaGraphInstantiate(&exec, g.graph, 0));
    }

  private:
    struct RestoreDevice {
        int device = 0;
        RestoreDevice() { check(cudaGetDevice(&device)); }
        ~RestoreDevice() { (void) cudaSetDevice(device); }
    };

    static cudaGraphNode_t add_kernel(cudaGraph_t graph, cudaGraphNode_t after, void* func, void** args) {
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeKernel;
        params.kernel.func = func;
        params.kernel.gridDim = params.kernel.blockDim = dim3(1);
        params.kernel.kernelParams = args;
        cudaGraphNode_t node;
        check(cudaGraphAddNode(&node, graph, &after, nullptr, 1, &params));
        return node;
    }

    Input* device_input = nullptr;
    Result* device_result = nullptr;
    Step* feedback = nullptr;
};

}  // namespace ik2::decode_burst
#endif
