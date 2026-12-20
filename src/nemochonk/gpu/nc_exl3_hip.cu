// Project Maya - native packed EXL3 products for the NemoChonk reference scheduler.
#if defined(MAYA_USE_HIP)
#include "nc_exl3.h"
#include "nc_gguf.h"
#include "maya/kernels/exl3.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <unordered_map>
#include <vector>

namespace nc {
namespace {
namespace x3 = maya::kernels::exl3;

void check(cudaError_t status, const char * op) {
    if (status != cudaSuccess) { throw error(std::string("EXL3 HIP: ") + op + ": " + cudaGetErrorString(status)); }
}

struct device_buffer {
    uint8_t * data = nullptr;
    size_t size = 0;
    device_buffer() = default;
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
    ~device_buffer() { if (data) { (void) cudaFree(data); } }
    void resize(size_t n) {
        if (n <= size) { return; }
        if (data) {
            check(cudaFree(data), "free buffer");
            data = nullptr;
            size = 0;
        }
        check(cudaMalloc(&data, n), "allocate buffer");
        size = n;
    }
};

// A small pinned bounce ring. Waiting on the previous upload protects each
// staging slot; the compute stream waits only for the matrix it consumes.
class weight_uploads {
public:
    static constexpr size_t slot_bytes = 4u << 20;
    bool init() {
        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) { return unavailable(); }
        for (auto & slot : slots_) {
            if (cudaHostAlloc(&slot.data, slot_bytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&slot.reuse, cudaEventDisableTiming) != cudaSuccess) { return unavailable(); }
        }
        return true;
    }
    ~weight_uploads() { close(); }
    void copy(uint8_t * dst, const exl3_mat & src, size_t packed, size_t up, size_t down, bool reused, cudaStream_t compute,
              cudaEvent_t last_use = nullptr) {
        auto & slot = slots_[next_++ % slots_.size()];
        if (slot.used) { check(cudaEventSynchronize(slot.ready), "reuse pinned staging slot"); }
        std::memcpy(slot.data, src.trellis, packed);
        std::memcpy(slot.data + packed, src.suh, up);
        std::memcpy(slot.data + packed + up, src.svh, down);
        if (last_use) { check(cudaStreamWaitEvent(stream_, last_use, 0), "wait for staging bank"); }
        if (reused) {
            check(cudaEventRecord(slot.reuse, compute), "record completion of displaced matrix");
            check(cudaStreamWaitEvent(stream_, slot.reuse, 0), "wait before reusing device storage");
        }
        check(cudaMemcpyAsync(dst, slot.data, packed + up + down, cudaMemcpyHostToDevice, stream_),
              "stage packed matrix");
        check(cudaEventRecord(slot.ready, stream_), "record matrix upload");
        slot.used = true;
        check(cudaStreamWaitEvent(compute, slot.ready, 0), "wait for packed matrix");
    }
private:
    struct staging_slot {
        uint8_t * data = nullptr;
        cudaEvent_t ready = nullptr;
        cudaEvent_t reuse = nullptr;
        bool used = false;
    };
    bool unavailable() {
        close();
        (void) cudaGetLastError();
        return false;
    }
    void close() {
        if (stream_) { (void) cudaStreamSynchronize(stream_); }
        for (auto & slot : slots_) {
            if (slot.ready) { (void) cudaEventDestroy(slot.ready); }
            if (slot.reuse) { (void) cudaEventDestroy(slot.reuse); }
            if (slot.data) { (void) cudaFreeHost(slot.data); }
            slot = {};
        }
        if (stream_) { (void) cudaStreamDestroy(stream_); }
        stream_ = nullptr;
    }
    std::array<staging_slot, 4> slots_{};
    cudaStream_t stream_ = nullptr;
    size_t next_ = 0;
};

constexpr int block_size = 256;

__global__ void gather_expert_inputs(const float * latent, const int32_t * routes,
                                     float * x, int begin, int rows, int width, int topk) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * width) {
        const int t = routes[begin + i / width] / topk;
        x[i] = latent[t * width + i % width];
    }
}

__global__ void expert_relu2(float * h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float r = fmaxf(0.0f, 16.0f * tanhf(h[i] * 0.0625f));
        h[i] = r * r;
    }
}

__global__ void reduce_expert_outputs(const float * slots, const float * weights, const int32_t * order,
                                      float * result, int tokens, int width, int topk, const int32_t * routes) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tokens * width) {
        const int t = i / width, c = i % width;
        float value = 0;
        for (int j = 0; j < topk; ++j) {
            const int r = order[t * topk + j];
            value += weights[routes ? routes[r] : r] * slots[r * width + c];
        }
        result[i] = value;
    }
}

__global__ void scatter_projection(const float * src, float * dst, const int32_t * perm,
                                   int rows, int width, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * width) { dst[(i / width) * stride + perm[i % width]] = src[i]; }
}

struct tile_group {
    unsigned long long weights[x3::kMaxMvJobs];
    int32_t bounds[x3::kMaxMvJobs + 1];
};

__global__ void set_tile_group(tile_group group, unsigned long long * weights, int32_t * bounds, int count) {
    const int i = threadIdx.x;
    if (i < count) { weights[i] = group.weights[i]; }
    if (i <= count) { bounds[i] = group.bounds[i]; }
}

__global__ void set_tile_bounds(int32_t * bounds, int rows) {
    bounds[0] = 0;
    bounds[1] = rows;
}

bool enabled(const char * name) {
    const char * v = std::getenv(name);
    return v == nullptr || std::atoi(v) != 0;
}

// Packed projections and grouped experts shared by the reference and HIP schedulers.
class hip_exl3 final : public exl3_device {
    struct weight {
        const exl3_mat * key;
        device_buffer storage;
        device_buffer permutation;
        x3::Mat mat;
        explicit weight(const exl3_mat * k) : key(k) {}
    };
    using queue = std::list<weight>;

public:
    hip_exl3(int device, uint64_t reserve, uint64_t cache_cap) : device_(device), reserve_(reserve) {
        check(cudaSetDevice(device_), "select device");
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, device_), "query device");
        if (!x3::prepare(nullptr)) { throw error("EXL3 HIP: cannot allocate kernel scratch"); }
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), "query free VRAM");
        if (free <= reserve_) { throw error("EXL3 HIP: VRAM reserve exceeds free device memory"); }
        cap_ = std::min<uint64_t>(free - reserve_, cache_cap);
        grouped_ = enabled("MAYA_NC_EXL3_GROUPED");
        tiled_ = enabled("MAYA_NC_EXL3_TILED") && x3::prompt_wmma();
        async_ = enabled("MAYA_NC_EXL3_ASYNC") && uploads_.init();
        reuse_ = enabled("MAYA_NC_EXL3_REUSE");
        batch_wmma_ = enabled("MAYA_NC_EXL3_BATCH_WMMA");
        prefill_stage_ = enabled("MAYA_NC_EXL3_PREFILL_STAGE");
        description_ = std::string(properties.name) + ", native EXL3 projections with CPU attention and routing";
    }
    ~hip_exl3() override {
        (void) cudaSetDevice(device_);
        (void) cudaStreamSynchronize(stream_);
        for (auto & bank : prefill_banks_) {
            if (bank.done) { (void) cudaEventDestroy(bank.done); }
        }
        if (route_ready_) { (void) cudaEventDestroy(route_ready_); }
        if (route_ids_) { (void) cudaFreeHost(route_ids_); }
        const char * profile = std::getenv("MAYA_NC_EXL3_PROFILE");
        if (profile && std::atoi(profile) != 0) {
            for (int i = 0; i < 2; ++i) {
                if (lookups_[i] == 0) { continue; }
                std::fprintf(stderr, "EXL3 %s cache: %llu/%llu routed hits, %.2f GiB uploaded\n",
                             i == 0 ? "decode" : "prefill", (unsigned long long) hits_[i],
                             (unsigned long long) lookups_[i], (double) uploaded_[i] / (1ull << 30));
            }
        }
    }
    const std::string & description() const override { return description_; }
    uint64_t bytes() const override {
        return weight_bytes_ + dense_bytes_ + projected_.size + group_input_.size + group_ptrs_.size +
               prefill_banks_[0].storage.size + prefill_banks_[1].storage.size +
               input_.size + output_.size + tile_input_.size + tile_bounds_.size +
               latent_.size + metadata_.size + hidden_.size + expert_slots_.size;
    }

    void matmul(const exl3_mat & m, const int32_t * perm, const float * x, int64_t xs,
                int64_t T, float * y, int64_t ys) override {
        if (T <= 0) { return; }
        check(cudaSetDevice(device_), "select device");
        // The helper sizes its split-K scratch from matrix dimensions. Wide
        // output heads may need fewer rows per call than expert projections.
        const x3::Mat shape{m.trellis, m.suh, m.svh, m.k, m.n, m.k2, m.cb, m.ld};
        const int cols = x3::mv_cols(shape);
        if (cols <= 0) { throw error("EXL3 HIP: unsupported matrix shape"); }
        const bool tiled = tiled_ && T >= tile_min && m.n <= 32768;
        const int run = (int) std::min<int64_t>(tiled ? tile_rows : cols, T);
        const size_t x_bytes = (size_t) m.k * sizeof(float), y_bytes = (size_t) m.n * sizeof(float);
        grow(input_, x_bytes * (size_t) run);
        grow(output_, y_bytes * (size_t) run);
        if (tiled) { prepare_tiles(m.k); }
        const x3::Mat & mat = get(m);
        if (perm) { permuted_.resize((size_t) run * (size_t) m.n); }
        for (int64_t start = 0; start < T; start += run) {
            const int rows = (int) std::min<int64_t>(run, T - start);
            check(cudaMemcpy2DAsync(input_.data, x_bytes, x + start * xs, (size_t) xs * sizeof(float),
                                    x_bytes, rows, cudaMemcpyHostToDevice, nullptr), "copy activations");
            const auto * dx = reinterpret_cast<const float *>(input_.data);
            auto * dy = reinterpret_cast<float *>(output_.data);
            if (tiled && rows >= tile_min) { launch_tiled(mat, dx, dy, rows); }
            else { launch_mv_rows(mat, dx, dy, rows, cols); }
            float * dst = perm ? permuted_.data() : y + start * ys;
            check(cudaMemcpy2DAsync(dst, perm ? y_bytes : (size_t) ys * sizeof(float), output_.data,
                                    y_bytes, y_bytes, rows, cudaMemcpyDeviceToHost, nullptr), "copy results");
            check(cudaStreamSynchronize(stream_), "complete matrix product");
            if (perm) {
                for (int i = 0; i < rows; ++i) {
                    for (int j = 0; j < m.n; ++j) {
                        y[(start + i) * ys + perm[j]] = permuted_[(size_t) i * m.n + j];
                    }
                }
            }
        }
    }

    bool project(const exl3_projection * out, int count, const float * x, int64_t xs, int tokens) override {
        if (!grouped_ || tokens < 1 || tokens > 8 || count <= 0 || count > x3::kMaxMvJobs) { return false; }
        check(cudaSetDevice(device_), "select device");
        const int width = out[0].mat->k;
        size_t bytes = 0, floats = 0;
        std::array<size_t, x3::kMaxMvJobs> offset{};
        for (int j = 0; j < count; ++j) {
            const exl3_mat & m = *out[j].mat;
            const x3::Mat shape{m.trellis, m.suh, m.svh, m.k, m.n, m.k2, m.cb, m.ld};
            if (m.k != width || x3::mv_cols(shape) < tokens) { return false; }
            bytes += packed_bytes(m);
            offset[j] = floats;
            floats += (size_t) tokens * m.n;
        }
        if (bytes > cap_) { return false; }
        const size_t x_bytes = (size_t) width * sizeof(float);
        grow(input_, (size_t) tokens * x_bytes);
        grow(output_, floats * sizeof(float));
        permuted_.resize(floats);
        std::array<const exl3_mat *, x3::kMaxMvJobs> keep{};
        std::array<x3::MvJob, x3::kMaxMvJobs> jobs{};
        const auto * dx = reinterpret_cast<const float *>(input_.data);
        auto * dy = reinterpret_cast<float *>(output_.data);
        for (int j = 0; j < count; ++j) {
            const x3::Mat & m = get(*out[j].mat, keep.data(), j);
            keep[j] = out[j].mat;
            jobs[j] = make_job(m, dx, dy + offset[j], tokens);
        }
        check(cudaMemcpy2DAsync(input_.data, x_bytes, x, (size_t) xs * sizeof(float),
                                x_bytes, tokens, cudaMemcpyHostToDevice, nullptr), "copy shared projection input");
        launch_mv(jobs.data(), count);
        check(cudaMemcpyAsync(permuted_.data(), output_.data, floats * sizeof(float), cudaMemcpyDeviceToHost, nullptr),
              "copy grouped projections");
        check(cudaStreamSynchronize(stream_), "complete grouped projections");
        for (int j = 0; j < count; ++j) {
            const int n = out[j].mat->n;
            for (int t = 0; t < tokens; ++t) {
                float * dst = out[j].output + t * out[j].stride;
                const float * src = permuted_.data() + offset[j] + (size_t) t * n;
                if (out[j].perm) {
                    for (int c = 0; c < n; ++c) { dst[out[j].perm[c]] = src[c]; }
                } else {
                    std::memcpy(dst, src, (size_t) n * sizeof(float));
                }
            }
        }
        return true;
    }

    void warm_matrix(const exl3_mat & m, const int32_t * perm) override {
        (void) dense(m, perm);
    }

    void read_routes_device(const int32_t * ids, int count, void * stream) override {
        select_stream(stream);
        if (!route_ready_) { check(cudaEventCreateWithFlags(&route_ready_, cudaEventDisableTiming), "create route event"); }
        if (route_capacity_ < count) {
            check(cudaStreamSynchronize(stream_), "resize route readback");
            if (route_ids_) {
                check(cudaFreeHost(route_ids_), "free route readback");
                route_ids_ = nullptr;
                route_capacity_ = 0;
            }
            check(cudaHostAlloc(&route_ids_, (size_t) count * sizeof(int32_t), cudaHostAllocDefault), "allocate route readback");
            route_capacity_ = count;
        }
        check(cudaMemcpyAsync(route_ids_, ids, (size_t) count * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, stream_), "read expert IDs");
        check(cudaEventRecord(route_ready_, stream_), "record expert readback");
    }

    bool project_device(const exl3_projection * out, int count, const float * x, int xs,
                        int tokens, void * stream) override {
        if (count < 2 || count > x3::kMaxMvJobs || tokens < 1 || tokens > 8) { return false; }
        select_stream(stream);
        size_t perm_floats = 0;
        for (int j = 0; j < count; ++j) {
            const exl3_mat & m = *out[j].mat;
            const x3::Mat shape{m.trellis, m.suh, m.svh, m.k, m.n, m.k2, m.cb, m.ld};
            if (x3::mv_cols(shape) < tokens) { return false; }
            if (out[j].perm) { perm_floats += (size_t) tokens * m.n; }
        }
        if (perm_floats) { grow(projected_, perm_floats * sizeof(float)); }
        auto * tmp = reinterpret_cast<float *>(projected_.data);
        std::array<const weight *, x3::kMaxMvJobs> mats{};
        std::array<x3::MvJob, x3::kMaxMvJobs> jobs{};
        size_t pos = 0;
        for (int j = 0; j < count; ++j) {
            mats[j] = &dense(*out[j].mat, out[j].perm);
            const auto & m = mats[j]->mat;
            float * dst = out[j].perm ? tmp + pos : out[j].output;
            jobs[j] = make_job(m, x, dst, tokens);
            jobs[j].xf_cs = xs;
            jobs[j].y_cs = out[j].perm ? m.n : out[j].stride;
            if (out[j].perm) { pos += (size_t) tokens * m.n; }
        }
        launch_mv(jobs.data(), count);
        for (int j = 0; j < count; ++j) {
            if (!out[j].perm) { continue; }
            const int n = mats[j]->mat.n;
            scatter_projection<<<grid(tokens * n), block_size, 0, stream_>>>(
                jobs[j].y, out[j].output, reinterpret_cast<const int32_t *>(mats[j]->permutation.data),
                tokens, n, (int) out[j].stride);
            check(cudaGetLastError(), "permute grouped projection");
        }
        return true;
    }

    void matmul_device(const exl3_mat & m, const int32_t * perm, const float * x, int xs,
                       int tokens, float * y, int ys, void * stream) override {
        select_stream(stream);
        const auto & item = dense(m, perm);
        const x3::Mat & mat = item.mat;
        const int cols = x3::mv_cols(mat);
        if (cols <= 0) { throw error("EXL3 HIP: unsupported matrix shape"); }
        const bool tiled = tiled_ && tokens >= tile_min && m.n <= 32768;
        const int run = std::min(tokens, tiled ? tile_rows : cols);
        if (tiled) { prepare_tiles(m.k); }
        if (perm) { grow(projected_, (size_t) run * m.n * sizeof(float)); }
        for (int t = 0; t < tokens; ) {
            const bool use_tiles = tiled && tokens - t >= tile_min;
            const int rows = std::min(tokens - t, use_tiles ? tile_rows : cols);
            const float * in = x + (size_t) t * xs;
            float * dst = y + (size_t) t * ys;
            float * out = perm ? reinterpret_cast<float *>(projected_.data) : dst;
            const int os = perm ? m.n : ys;
            if (use_tiles) {
                launch_tiled(mat, in, out, rows, xs, os);
            } else {
                auto job = make_job(mat, in, out, rows);
                job.xf_cs = xs;
                job.y_cs = os;
                launch_mv(&job, 1);
            }
            if (perm) {
                const auto * order = reinterpret_cast<const int32_t *>(item.permutation.data);
                scatter_projection<<<grid(rows * m.n), block_size, 0, stream_>>>(out, dst, order, rows, m.n, ys);
                check(cudaGetLastError(), "permute projection");
            }
            t += rows;
        }
    }

    void routed_device(const exl3_mat * up, const exl3_mat * down, int experts, const float * latent,
                       int tokens, int topk, const float * weights, float * result, void * stream) override {
        select_stream(stream);
        check(cudaEventSynchronize(route_ready_), "read expert routes");
        launch_routed(up, down, experts, latent, tokens, topk, route_ids_, weights, result, true);
    }

    bool routed(const exl3_mat * up, const exl3_mat * down, int experts, const float * latent,
                int tokens, int topk, const int32_t * ids, const float * weights, float * result) override {
        if (!grouped_ || tokens <= 0 || topk <= 0 || cap_ < (64u << 20)) { return false; }
        check(cudaSetDevice(device_), "select device");
        launch_routed(up, down, experts, latent, tokens, topk, ids, weights, result, false);
        return true;
    }

private:
    void launch_routed(const exl3_mat * up, const exl3_mat * down, int experts, const float * latent,
                       int tokens, int topk, const int32_t * ids, const float * weights, float * result,
                       bool device_io) {
        const int width = up[0].k, ff = up[0].n, pairs = tokens * topk;
        // Dispatch resident experts first so their compute can run while cold
        // weights are staged. Reduce in ascending expert ID for both orders.
        counts_.assign(experts, 0);
        for (int i = 0; i < pairs; ++i) {
            if (ids[i] < 0 || ids[i] >= experts) { throw error("EXL3 HIP: invalid expert route"); }
            ++counts_[ids[i]];
        }
        expert_order_.clear();
        const int phase = tokens == 1 ? 0 : 1;
        lookups_[phase] += pairs;
        if (device_io) {
            for (int e = 0; e < experts; ++e) {
                if (counts_[e] && index_.count(&up[e]) && index_.count(&down[e])) {
                    expert_order_.push_back(e);
                    hits_[phase] += counts_[e];
                }
            }
        }
        const int n_resident = (int) expert_order_.size();
        for (int e = 0; e < experts; ++e) {
            if (counts_[e] && (!device_io || !index_.count(&up[e]) || !index_.count(&down[e]))) {
                expert_order_.push_back(e);
            }
        }
        offsets_.assign(experts, 0);
        int start = 0;
        for (int e : expert_order_) {
            offsets_[e] = start;
            start += counts_[e];
        }
        cursors_ = offsets_;
        routes_.resize(pairs);
        route_weights_.resize(pairs);
        sum_order_.resize(pairs);
        token_counts_.assign(tokens, 0);
        for (int i = 0; i < pairs; ++i) {
            const int j = cursors_[ids[i]]++;
            routes_[j] = i;
            if (!device_io) { route_weights_[j] = weights[i]; }
        }
        for (int e = 0; e < experts; ++e) {
            for (int j = offsets_[e]; j < offsets_[e] + counts_[e]; ++j) {
                const int t = routes_[j] / topk;
                sum_order_[t * topk + token_counts_[t]++] = j;
            }
        }
        constexpr int max_batch = x3::kMaxMvJobs * tile_rows;
        const size_t route_bytes = (size_t) pairs * sizeof(int32_t);
        const size_t weight_bytes = (size_t) pairs * sizeof(float);
        const size_t latent_bytes = (size_t) tokens * width * sizeof(float);
        grow(metadata_, 2 * route_bytes + (device_io ? 0 : weight_bytes));
        if (!device_io) { grow(latent_, latent_bytes); }
        grow(input_, (size_t) max_batch * width * sizeof(float));
        grow(hidden_, (size_t) max_batch * ff * sizeof(float));
        grow(expert_slots_, (size_t) pairs * width * sizeof(float));
        if (!device_io) { grow(output_, latent_bytes); }
        const int min_tile_rows = device_io && batch_wmma_ ? 16 : tile_min;
        if (tiled_ && tokens >= min_tile_rows) {
            prepare_tiles(std::max(width, ff));
            if (device_io && batch_wmma_) {
                grow(group_input_, (size_t) max_batch * std::max(width, ff) * sizeof(uint16_t));
                grow(group_ptrs_, sizeof(tile_group));
            }
        }
        auto * d_routes = reinterpret_cast<int32_t *>(metadata_.data);
        auto * d_order = reinterpret_cast<int32_t *>(metadata_.data + route_bytes);
        auto * d_weights = reinterpret_cast<float *>(metadata_.data + 2 * route_bytes);
        const float * d_latent = device_io ? latent : reinterpret_cast<float *>(latent_.data);
        auto * d_input = reinterpret_cast<float *>(input_.data);
        auto * d_hidden = reinterpret_cast<float *>(hidden_.data);
        auto * d_slots = reinterpret_cast<float *>(expert_slots_.data);
        float * d_result = device_io ? result : reinterpret_cast<float *>(output_.data);
        auto copy = [&](void * dst, const void * src, size_t n) {
            check(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, stream_), "copy grouped expert data");
        };
        copy(d_routes, routes_.data(), route_bytes);
        copy(d_order, sum_order_.data(), route_bytes);
        if (!device_io) {
            copy(d_weights, route_weights_.data(), weight_bytes);
            copy(latent_.data, latent, latent_bytes);
        }

        const bool stage = device_io && async_ && prefill_stage_ && tokens >= tile_rows && cap_ >= (64u << 20);
        size_t bank_bytes = 0;
        if (stage) {
            for (int e : expert_order_) {
                if (counts_[e] <= tile_rows) {
                    bank_bytes = std::max(bank_bytes, (size_t) x3::kMaxMvJobs *
                                                        (packed_bytes(up[e]) + packed_bytes(down[e])));
                }
            }
        }
        std::array<const exl3_mat *, 2 * x3::kMaxMvJobs> keep{};
        std::array<x3::MvJob, x3::kMaxMvJobs> ups{}, downs{};
        size_t ordinal = 0;
        int pos = 0;
        while (pos < pairs) {
            const int begin = pos;
            int jobs = 0, locked = 0;
            uint64_t planned_bytes = 0;
            prefill_bank * bank = nullptr;
            size_t stage_offset = 0;
            std::array<x3::Mat, 2 * x3::kMaxMvJobs> staged{};
            while (jobs < x3::kMaxMvJobs && pos < pairs) {
                int e = expert_order_[ordinal];
                if (pos == offsets_[e] + counts_[e]) {
                    ++ordinal;
                    if (jobs && ordinal == (size_t) n_resident) { break; }
                    e = expert_order_[ordinal];
                }
                const uint64_t bytes = packed_bytes(up[e]) + packed_bytes(down[e]);
                // Stop before pinning another batch member if the cache cannot hold it.
                if (jobs && planned_bytes + bytes > cap_) { break; }
                planned_bytes += bytes;
                const bool cold_up = !index_.count(&up[e]);
                const bool cold_down = !index_.count(&down[e]);
                const bool transient = bank_bytes && counts_[e] <= tile_rows && (cold_up || cold_down) &&
                                       packed_bytes(up[e]) <= weight_uploads::slot_bytes &&
                                       packed_bytes(down[e]) <= weight_uploads::slot_bytes;
                if (transient && !bank) {
                    bank = &prefill_banks_[prefill_next_++ % prefill_banks_.size()];
                    grow(bank->storage, bank_bytes);
                    if (!bank->done) {
                        check(cudaEventCreateWithFlags(&bank->done, cudaEventDisableTiming), "create prefill staging event");
                    }
                }
                auto load = [&](const exl3_mat & m, bool miss, int j) -> const x3::Mat & {
                    if (miss) { uploaded_[phase] += packed_bytes(m); }
                    if (miss && transient) {
                        staged[j] = stage_matrix(m, *bank, stage_offset);
                        return staged[j];
                    }
                    const x3::Mat & loaded = get(m, keep.data(), locked);
                    keep[locked++] = &m;
                    return loaded;
                };
                const x3::Mat & u = load(up[e], cold_up, 2 * jobs);
                const x3::Mat & d = load(down[e], cold_down, 2 * jobs + 1);
                const int cols = std::min(x3::mv_cols(u), x3::mv_cols(d));
                if (cols <= 0) { throw error("EXL3 HIP: unsupported routed matrix shape"); }
                const int available = offsets_[e] + counts_[e] - pos;
                const int rows = std::min(available, tiled_ && available >= min_tile_rows ? tile_rows : cols);
                const int local = pos - begin;
                ups[jobs] = make_job(u, d_input + (size_t) local * width, d_hidden + (size_t) local * ff, rows);
                downs[jobs] = make_job(d, d_hidden + (size_t) local * ff, d_slots + (size_t) pos * width, rows);
                ++jobs;
                pos += rows;
            }
            const int rows = pos - begin;
            gather_expert_inputs<<<grid(rows * width), block_size, 0, stream_>>>(d_latent, d_routes, d_input, begin, rows, width, topk);
            check(cudaGetLastError(), "gather routed activations");
            launch_group(ups.data(), jobs, min_tile_rows, device_io && batch_wmma_);
            expert_relu2<<<grid(rows * ff), block_size, 0, stream_>>>(d_hidden, rows * ff);
            check(cudaGetLastError(), "apply expert activation");
            launch_group(downs.data(), jobs, min_tile_rows, device_io && batch_wmma_);
            if (bank) {
                check(cudaEventRecord(bank->done, stream_), "record prefill staging completion");
                bank->used = true;
            }
        }
        reduce_expert_outputs<<<grid(tokens * width), block_size, 0, stream_>>>(
            d_slots, device_io ? weights : d_weights, d_order, d_result, tokens, width, topk,
            device_io ? d_routes : nullptr);
        check(cudaGetLastError(), "reduce routed outputs");
        if (!device_io) {
            check(cudaMemcpyAsync(result, d_result, latent_bytes, cudaMemcpyDeviceToHost, stream_), "copy routed result");
            check(cudaStreamSynchronize(stream_), "complete grouped experts");
        }
    }

    void select_stream(void * stream) {
        check(cudaSetDevice(device_), "select device");
        const auto st = reinterpret_cast<cudaStream_t>(stream);
        if (stream_ != st) {
            check(cudaStreamSynchronize(stream_), "switch EXL3 compute stream");
            stream_ = st;
        }
    }

    const weight & dense(const exl3_mat & src, const int32_t * perm) {
        auto i = dense_.find(&src);
        if (i != dense_.end()) { return *i->second; }
        auto item = std::make_unique<weight>(&src);
        const size_t packed = x3::trellis_bytes_k2(src.k, src.n, src.k2);
        const size_t up = (size_t) src.k * sizeof(uint16_t), down = (size_t) src.n * sizeof(uint16_t);
        const size_t bytes = packed + up + down;
        const size_t perm_bytes = perm ? (size_t) src.n * sizeof(int32_t) : 0;
        room(bytes + perm_bytes);
        item->storage.resize(bytes);
        auto * base = item->storage.data;
        check(cudaMemcpy(base, src.trellis, packed, cudaMemcpyHostToDevice), "upload dense trellis");
        check(cudaMemcpy(base + packed, src.suh, up, cudaMemcpyHostToDevice), "upload dense input scales");
        check(cudaMemcpy(base + packed + up, src.svh, down, cudaMemcpyHostToDevice), "upload dense output scales");
        if (perm) {
            item->permutation.resize(perm_bytes);
            check(cudaMemcpy(item->permutation.data, perm, perm_bytes, cudaMemcpyHostToDevice), "upload permutation");
        }
        item->mat = {reinterpret_cast<const uint32_t *>(base), reinterpret_cast<const uint16_t *>(base + packed),
                     reinterpret_cast<const uint16_t *>(base + packed + up), src.k, src.n, src.k2, src.cb, src.ld};
        dense_bytes_ += bytes + perm_bytes;
        return *dense_.emplace(&src, std::move(item)).first->second;
    }

    cudaStream_t stream_ = nullptr;
    uint64_t dense_bytes_ = 0;
    std::unordered_map<const exl3_mat *, std::unique_ptr<weight>> dense_;
    device_buffer projected_, group_input_, group_ptrs_;
    struct prefill_bank {
        device_buffer storage;
        cudaEvent_t done = nullptr;
        bool used = false;
    };
    bool batch_wmma_ = false, prefill_stage_ = false;
    std::array<prefill_bank, 2> prefill_banks_{};
    size_t prefill_next_ = 0;
    int32_t * route_ids_ = nullptr;
    int route_capacity_ = 0;
    cudaEvent_t route_ready_ = nullptr;
    uint64_t hits_[2] = {}, lookups_[2] = {}, uploaded_[2] = {};
    std::vector<int> counts_, expert_order_;

    static constexpr int tile_min = 24, tile_rows = 64;
    static int grid(int n) { return (n + block_size - 1) / block_size; }
    static size_t packed_bytes(const exl3_mat & m) {
        return x3::trellis_bytes_k2(m.k, m.n, m.k2) + (size_t) (m.k + m.n) * sizeof(uint16_t);
    }
    x3::Mat stage_matrix(const exl3_mat & m, prefill_bank & bank, size_t & offset) {
        const size_t packed = x3::trellis_bytes_k2(m.k, m.n, m.k2);
        const size_t up = (size_t) m.k * sizeof(uint16_t), down = (size_t) m.n * sizeof(uint16_t);
        uint8_t * base = bank.storage.data + offset;
        offset += packed + up + down;
        uploads_.copy(base, m, packed, up, down, false, stream_, bank.used ? bank.done : nullptr);
        return {reinterpret_cast<const uint32_t *>(base), reinterpret_cast<const uint16_t *>(base + packed),
                reinterpret_cast<const uint16_t *>(base + packed + up), m.k, m.n, m.k2, m.cb, m.ld};
    }
    static x3::MvJob make_job(const x3::Mat & m, const float * x, float * y, int rows) {
        x3::MvJob job;
        job.m = &m;
        job.xf = x;
        job.y = y;
        job.ncol = rows;
        job.xf_cs = (size_t) m.k;
        job.y_cs = (size_t) m.n;
        return job;
    }
    void launch_mv(const x3::MvJob * jobs, int count) {
        const int prior = x3::launch_errors();
        if (!x3::mv(jobs, count, stream_) || x3::launch_errors() != prior) {
            (void) cudaStreamSynchronize(stream_);
            throw error("EXL3 HIP: matrix product launch failed");
        }
    }
    void launch_mv_rows(const x3::Mat & m, const float * x, float * y, int rows, int cols) {
        for (int i = 0; i < rows; i += cols) {
            const x3::MvJob job = make_job(m, x + (size_t) i * m.k, y + (size_t) i * m.n,
                                           std::min(cols, rows - i));
            launch_mv(&job, 1);
        }
    }
    void prepare_tiles(int width) {
        grow(tile_input_, (size_t) tile_rows * width * sizeof(uint16_t));
        grow(tile_bounds_, 2 * sizeof(int32_t));
    }
    void launch_tiled(const x3::Mat & m, const float * x, float * y, int rows, int xs = 0, int ys = 0) {
        x3::SetArgs a;
        a.wbase = reinterpret_cast<const uint8_t *>(m.trellis);
        a.lay.suh[2] = reinterpret_cast<const uint8_t *>(m.suh) - a.wbase;
        a.lay.svh[2] = reinterpret_cast<const uint8_t *>(m.svh) - a.wbase;
        a.lay.k2[2] = m.k2;
        a.lay.cb = m.cb;
        a.n_exp = 1;
        auto * bounds = reinterpret_cast<int32_t *>(tile_bounds_.data);
        a.bounds = bounds;
        a.max_rows = rows;
        a.n_embd = m.n;
        a.n_ff = m.k;
        auto * half = reinterpret_cast<uint16_t *>(tile_input_.data);
        const int prior = x3::launch_errors();
        set_tile_bounds<<<1, 1, 0, stream_>>>(bounds, rows);
        check(cudaGetLastError(), "set tiled row range");
        x3::rows_f16(x, xs ? xs : m.k, nullptr, rows, m.k, half, stream_);
        x3::set_down(a, half, m.k, y, ys ? ys : m.n, stream_);
        if (x3::launch_errors() != prior) { throw error("EXL3 HIP: tiled product launch failed"); }
    }
    static bool tile_compatible(const x3::Mat & a, const x3::Mat & b) {
        return a.k == b.k && a.n == b.n && a.cb == b.cb && a.k2 == b.k2 &&
               a.ld == b.ld && a.ld == a.n / 16;
    }

    bool launch_tile_group(const x3::MvJob * jobs, int count) {
        const auto & m = *jobs[0].m;
        x3::ExpertLayout layout;
        layout.cb = m.cb;
        for (int & k2 : layout.k2) { k2 = m.k2; }
        layout.suh[2] = reinterpret_cast<const uint8_t *>(m.suh) - reinterpret_cast<const uint8_t *>(m.trellis);
        layout.svh[2] = reinterpret_cast<const uint8_t *>(m.svh) - reinterpret_cast<const uint8_t *>(m.trellis);
        if (!x3::mixed_supported(layout)) { return false; }
        tile_group group{};
        int max_rows = 0;
        for (int j = 0; j < count; ++j) {
            group.weights[j] = reinterpret_cast<unsigned long long>(jobs[j].m->trellis);
            group.bounds[j + 1] = group.bounds[j] + jobs[j].ncol;
            max_rows = std::max(max_rows, jobs[j].ncol);
        }
        auto * ptrs = reinterpret_cast<unsigned long long *>(group_ptrs_.data);
        auto * bounds = reinterpret_cast<int32_t *>(ptrs + x3::kMaxMvJobs);
        auto * half = reinterpret_cast<uint16_t *>(group_input_.data);
        set_tile_group<<<1, 32, 0, stream_>>>(group, ptrs, bounds, count);
        check(cudaGetLastError(), "set grouped WMMA bounds");
        x3::SetArgs a;
        a.mix.n = 1;
        a.mix.hi[0] = UINT64_MAX;
        a.mix.lay[0] = layout;
        a.eptr = ptrs;
        a.n_exp = count;
        a.bounds = bounds;
        a.max_rows = max_rows;
        a.n_embd = m.n;
        a.n_ff = m.k;
        const int prior = x3::launch_errors();
        x3::rows_f16(jobs[0].xf, m.k, nullptr, group.bounds[count], m.k, half, stream_);
        x3::set_down(a, half, m.k, jobs[0].y, m.n, stream_);
        if (x3::launch_errors() != prior) { throw error("EXL3 HIP: grouped WMMA product launch failed"); }
        return true;
    }

    void launch_group(const x3::MvJob * jobs, int count, int min_rows, bool batch_tiles) {
        std::array<x3::MvJob, x3::kMaxMvJobs> small{};
        int n = 0;
        for (int j = 0; j < count; ) {
            if (!tiled_ || jobs[j].ncol < min_rows) {
                small[n++] = jobs[j++];
                continue;
            }
            const auto & m = *jobs[j].m;
            int end = j + 1;
            if (batch_tiles) {
                while (end < count && jobs[end].ncol >= min_rows && tile_compatible(m, *jobs[end].m)) { ++end; }
            }
            if (end > j + 1 && launch_tile_group(jobs + j, end - j)) {
                j = end;
                continue;
            }
            launch_tiled(m, jobs[j].xf, jobs[j].y, jobs[j].ncol);
            ++j;
        }
        if (n) { launch_mv(small.data(), n); }
    }

    bool evict(const exl3_mat * const * keep = nullptr, int count = 0,
               device_buffer * replacement = nullptr, size_t n = 0) {
        for (auto it = weights_.rbegin(); it != weights_.rend(); ++it) {
            bool pinned = false;
            for (int i = 0; i < count; ++i) { pinned |= it->key == keep[i]; }
            if (pinned) { continue; }
            weight_bytes_ -= it->storage.size;
            if (replacement && !replacement->data && it->storage.size == n) {
                // The old work stays ordered on the compute stream. The next
                // upload fences against it before overwriting the allocation.
                std::swap(replacement->data, it->storage.data);
                std::swap(replacement->size, it->storage.size);
            } else {
                check(cudaStreamSynchronize(stream_), "complete work before cache eviction");
            }
            index_.erase(it->key);
            weights_.erase(std::prev(it.base()));
            return true;
        }
        return false;
    }
    void room(size_t n, const exl3_mat * const * keep = nullptr, int count = 0) {
        size_t free = 0, total = 0;
        for (;;) {
            check(cudaMemGetInfo(&free, &total), "query free VRAM");
            if (free > reserve_ && n <= free - reserve_) { return; }
            if (!evict(keep, count)) { throw error("EXL3 HIP: insufficient VRAM for the active matrices and activations"); }
        }
    }
    void grow(device_buffer & dst, size_t n) {
        if (n <= dst.size) { return; }
        room(n);
        dst.resize(n);
    }
    const x3::Mat & get(const exl3_mat & src, const exl3_mat * const * keep = nullptr, int count = 0) {
        const auto i = index_.find(&src);
        if (i != index_.end()) {
            weights_.splice(weights_.begin(), weights_, i->second);
            return i->second->mat;
        }
        const size_t packed = x3::trellis_bytes_k2(src.k, src.n, src.k2);
        const size_t up = (size_t) src.k * sizeof(uint16_t), down = (size_t) src.n * sizeof(uint16_t);
        const size_t n = packed + up + down;
        // A cap below one matrix permits streaming that matrix by itself.
        device_buffer replacement;
        while (weight_bytes_ + n > cap_ && evict(keep, count, reuse_ ? &replacement : nullptr, n)) {}
        const bool reused = replacement.data != nullptr;
        if (!reused) { room(n, keep, count); }
        auto item = weights_.emplace(weights_.begin(), &src);
        try {
            if (reused) {
                std::swap(item->storage.data, replacement.data);
                std::swap(item->storage.size, replacement.size);
            } else {
                item->storage.resize(n);
            }
            uint8_t * base = item->storage.data;
            if (async_ && n <= weight_uploads::slot_bytes) {
                uploads_.copy(base, src, packed, up, down, reused, stream_);
            } else {
                if (reused) { check(cudaStreamSynchronize(stream_), "complete work before reusing device storage"); }
                check(cudaMemcpy(base, src.trellis, packed, cudaMemcpyHostToDevice), "upload packed trellis");
                check(cudaMemcpy(base + packed, src.suh, up, cudaMemcpyHostToDevice), "upload input scales");
                check(cudaMemcpy(base + packed + up, src.svh, down, cudaMemcpyHostToDevice), "upload output scales");
            }
            item->mat = {reinterpret_cast<const uint32_t *>(base), reinterpret_cast<const uint16_t *>(base + packed),
                         reinterpret_cast<const uint16_t *>(base + packed + up), src.k, src.n, src.k2, src.cb, src.ld};
            index_.emplace(&src, item);
            weight_bytes_ += n;
        } catch (...) {
            weights_.erase(item);
            throw;
        }
        return item->mat;
    }

    int device_;
    uint64_t reserve_, cap_ = 0, weight_bytes_ = 0;
    std::string description_;
    queue weights_;
    std::unordered_map<const exl3_mat *, queue::iterator> index_;
    bool grouped_ = true, tiled_ = false, async_ = false, reuse_ = true;
    weight_uploads uploads_;
    device_buffer input_, output_, latent_, metadata_, hidden_, expert_slots_, tile_input_, tile_bounds_;
    std::vector<int32_t> offsets_, cursors_, routes_, sum_order_, token_counts_;
    std::vector<float> route_weights_;
    std::vector<float> permuted_;
};
}  // namespace

std::shared_ptr<exl3_device> make_exl3_hip_device(int device, uint64_t reserve, uint64_t cache_cap) {
    return std::make_shared<hip_exl3>(device, reserve, cache_cap);
}
}  // namespace nc
#endif
