// Project Maya - native packed EXL3 products for the NemoChonk reference scheduler.
#if defined(MAYA_USE_HIP)
#include "nc_exl3.h"
#include "nc_gguf.h"
#include "maya/kernels/exl3.hpp"

#include <algorithm>
#include <array>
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
    void copy(uint8_t * dst, const exl3_mat & src, size_t packed, size_t up, size_t down, bool reused) {
        auto & slot = slots_[next_++ % slots_.size()];
        if (slot.used) { check(cudaEventSynchronize(slot.ready), "reuse pinned staging slot"); }
        std::memcpy(slot.data, src.trellis, packed);
        std::memcpy(slot.data + packed, src.suh, up);
        std::memcpy(slot.data + packed + up, src.svh, down);
        if (reused) {
            check(cudaEventRecord(slot.reuse, nullptr), "record completion of displaced matrix");
            check(cudaStreamWaitEvent(stream_, slot.reuse, 0), "wait before reusing device storage");
        }
        check(cudaMemcpyAsync(dst, slot.data, packed + up + down, cudaMemcpyHostToDevice, stream_),
              "stage packed matrix");
        check(cudaEventRecord(slot.ready, stream_), "record matrix upload");
        slot.used = true;
        check(cudaStreamWaitEvent(nullptr, slot.ready, 0), "wait for packed matrix");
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
                                      float * result, int tokens, int width, int topk) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tokens * width) {
        const int t = i / width, c = i % width;
        float value = 0;
        for (int j = 0; j < topk; ++j) {
            const int r = order[t * topk + j];
            value += weights[r] * slots[r * width + c];
        }
        result[i] = value;
    }
}

__global__ void set_tile_bounds(int32_t * bounds, int rows) {
    bounds[0] = 0;
    bounds[1] = rows;
}

bool enabled(const char * name) {
    const char * v = std::getenv(name);
    return v == nullptr || std::atoi(v) != 0;
}

// The reference scheduler groups tokens by expert. The device sees only those
// matrices and activated rows. The packed host mappings remain the source of truth.
class hip_exl3 final : public exl3_device {
    struct weight {
        const exl3_mat * key;
        device_buffer storage;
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
        description_ = std::string(properties.name) + ", native EXL3 projections with CPU attention and routing";
    }
    ~hip_exl3() override {
        (void) cudaSetDevice(device_);
        (void) cudaStreamSynchronize(nullptr);
    }
    const std::string & description() const override { return description_; }
    uint64_t bytes() const override {
        return weight_bytes_ + input_.size + output_.size + tile_input_.size + tile_bounds_.size +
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
            check(cudaStreamSynchronize(nullptr), "complete matrix product");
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
        check(cudaStreamSynchronize(nullptr), "complete grouped projections");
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

    bool routed(const exl3_mat * up, const exl3_mat * down, int experts, const float * latent,
                int tokens, int topk, const int32_t * ids, const float * weights, float * result) override {
        if (!grouped_ || tokens <= 0 || topk <= 0 || cap_ < (64u << 20)) { return false; }
        const int width = up[0].k, ff = up[0].n, pairs = tokens * topk;
        check(cudaSetDevice(device_), "select device");
        // Group the routes once. Each token's final sum uses ascending expert ID,
        // the same order as the reference expert loop, without atomics.
        offsets_.assign(experts + 1, 0);
        for (int i = 0; i < pairs; ++i) { ++offsets_[ids[i] + 1]; }
        for (int i = 0; i < experts; ++i) { offsets_[i + 1] += offsets_[i]; }
        cursors_ = offsets_;
        routes_.resize(pairs);
        route_weights_.resize(pairs);
        sum_order_.resize(pairs);
        token_counts_.assign(tokens, 0);
        for (int i = 0; i < pairs; ++i) {
            const int j = cursors_[ids[i]]++;
            routes_[j] = i;
            route_weights_[j] = weights[i];
        }
        for (int j = 0; j < pairs; ++j) {
            const int t = routes_[j] / topk;
            sum_order_[t * topk + token_counts_[t]++] = j;
        }
        constexpr int max_batch = x3::kMaxMvJobs * tile_rows;
        const size_t route_bytes = (size_t) pairs * sizeof(int32_t);
        const size_t weight_bytes = (size_t) pairs * sizeof(float);
        const size_t latent_bytes = (size_t) tokens * width * sizeof(float);
        grow(metadata_, 2 * route_bytes + weight_bytes);
        grow(latent_, latent_bytes);
        grow(input_, (size_t) max_batch * width * sizeof(float));
        grow(hidden_, (size_t) max_batch * ff * sizeof(float));
        grow(expert_slots_, (size_t) pairs * width * sizeof(float));
        grow(output_, latent_bytes);
        if (tiled_ && tokens >= tile_min) { prepare_tiles(std::max(width, ff)); }
        auto * d_routes = reinterpret_cast<int32_t *>(metadata_.data);
        auto * d_order = reinterpret_cast<int32_t *>(metadata_.data + route_bytes);
        auto * d_weights = reinterpret_cast<float *>(metadata_.data + 2 * route_bytes);
        auto * d_latent = reinterpret_cast<float *>(latent_.data);
        auto * d_input = reinterpret_cast<float *>(input_.data);
        auto * d_hidden = reinterpret_cast<float *>(hidden_.data);
        auto * d_slots = reinterpret_cast<float *>(expert_slots_.data);
        auto * d_result = reinterpret_cast<float *>(output_.data);
        auto copy = [&](void * dst, const void * src, size_t n) {
            check(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, nullptr), "copy grouped expert data");
        };
        copy(d_routes, routes_.data(), route_bytes);
        copy(d_order, sum_order_.data(), route_bytes);
        copy(d_weights, route_weights_.data(), weight_bytes);
        copy(d_latent, latent, latent_bytes);

        std::array<const exl3_mat *, 2 * x3::kMaxMvJobs> keep{};
        std::array<x3::MvJob, x3::kMaxMvJobs> ups{}, downs{};
        int e = 0, pos = 0;
        while (pos < pairs) {
            const int begin = pos;
            int jobs = 0, locked = 0;
            uint64_t planned_bytes = 0;
            while (jobs < x3::kMaxMvJobs && pos < pairs) {
                while (pos == offsets_[e + 1]) { ++e; }
                const uint64_t bytes = packed_bytes(up[e]) + packed_bytes(down[e]);
                // Stop before pinning another batch member if the cache cannot hold it.
                if (jobs && planned_bytes + bytes > cap_) { break; }
                planned_bytes += bytes;
                const x3::Mat & u = get(up[e], keep.data(), locked);
                keep[locked++] = &up[e];
                const x3::Mat & d = get(down[e], keep.data(), locked);
                keep[locked++] = &down[e];
                const int cols = std::min(x3::mv_cols(u), x3::mv_cols(d));
                if (cols <= 0) { throw error("EXL3 HIP: unsupported routed matrix shape"); }
                const int available = offsets_[e + 1] - pos;
                const int rows = std::min(available, tiled_ && available >= tile_min ? tile_rows : cols);
                const int local = pos - begin;
                ups[jobs] = make_job(u, d_input + (size_t) local * width, d_hidden + (size_t) local * ff, rows);
                downs[jobs] = make_job(d, d_hidden + (size_t) local * ff, d_slots + (size_t) pos * width, rows);
                ++jobs;
                pos += rows;
            }
            const int rows = pos - begin;
            gather_expert_inputs<<<grid(rows * width), block_size>>>(d_latent, d_routes, d_input, begin, rows, width, topk);
            check(cudaGetLastError(), "gather routed activations");
            launch_group(ups.data(), jobs);
            expert_relu2<<<grid(rows * ff), block_size>>>(d_hidden, rows * ff);
            check(cudaGetLastError(), "apply expert activation");
            launch_group(downs.data(), jobs);
        }
        reduce_expert_outputs<<<grid(tokens * width), block_size>>>(d_slots, d_weights, d_order, d_result, tokens, width, topk);
        check(cudaGetLastError(), "reduce routed outputs");
        check(cudaMemcpyAsync(result, d_result, latent_bytes, cudaMemcpyDeviceToHost, nullptr), "copy routed result");
        check(cudaStreamSynchronize(nullptr), "complete grouped experts");
        return true;
    }

private:
    static constexpr int tile_min = 24, tile_rows = 64;
    static int grid(int n) { return (n + block_size - 1) / block_size; }
    static size_t packed_bytes(const exl3_mat & m) {
        return x3::trellis_bytes_k2(m.k, m.n, m.k2) + (size_t) (m.k + m.n) * sizeof(uint16_t);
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
    static void launch_mv(const x3::MvJob * jobs, int count) {
        const int prior = x3::launch_errors();
        if (!x3::mv(jobs, count, nullptr) || x3::launch_errors() != prior) {
            (void) cudaStreamSynchronize(nullptr);
            throw error("EXL3 HIP: matrix product launch failed");
        }
    }
    static void launch_mv_rows(const x3::Mat & m, const float * x, float * y, int rows, int cols) {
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
    void launch_tiled(const x3::Mat & m, const float * x, float * y, int rows) {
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
        set_tile_bounds<<<1, 1>>>(bounds, rows);
        check(cudaGetLastError(), "set tiled row range");
        x3::rows_f16(x, m.k, nullptr, rows, m.k, half, nullptr);
        x3::set_down(a, half, m.k, y, m.n, nullptr);
        if (x3::launch_errors() != prior) { throw error("EXL3 HIP: tiled product launch failed"); }
    }
    void launch_group(const x3::MvJob * jobs, int count) {
        std::array<x3::MvJob, x3::kMaxMvJobs> small{};
        int n = 0;
        for (int j = 0; j < count; ++j) {
            if (tiled_ && jobs[j].ncol >= tile_min) {
                launch_tiled(*jobs[j].m, jobs[j].xf, jobs[j].y, jobs[j].ncol);
            } else {
                small[n++] = jobs[j];
            }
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
                check(cudaStreamSynchronize(nullptr), "complete work before cache eviction");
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
                uploads_.copy(base, src, packed, up, down, reused);
            } else {
                if (reused) { check(cudaStreamSynchronize(nullptr), "complete work before reusing device storage"); }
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
