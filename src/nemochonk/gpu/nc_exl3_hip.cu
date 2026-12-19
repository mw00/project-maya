// Project Maya - native packed EXL3 products for the NemoChonk reference scheduler.
#if defined(MAYA_USE_HIP)
#include "nc_exl3.h"
#include "nc_gguf.h"
#include "maya/kernels/exl3.hpp"

#include <algorithm>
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
        description_ = std::string(properties.name) + ", native EXL3 projections with CPU attention and routing";
    }
    ~hip_exl3() override { (void) cudaSetDevice(device_); }
    const std::string & description() const override { return description_; }
    uint64_t bytes() const override { return weight_bytes_ + input_.size + output_.size; }

    void matmul(const exl3_mat & m, const int32_t * perm, const float * x, int64_t xs,
                int64_t T, float * y, int64_t ys) override {
        if (T <= 0) { return; }
        check(cudaSetDevice(device_), "select device");
        // The helper sizes its split-K scratch from matrix dimensions. Wide
        // output heads may need fewer rows per call than expert projections.
        const x3::Mat shape{m.trellis, m.suh, m.svh, m.k, m.n, m.k2, m.cb, m.ld};
        const int cols = x3::mv_cols(shape);
        if (cols <= 0) { throw error("EXL3 HIP: unsupported matrix shape"); }
        const int run = (int) std::min<int64_t>(cols, T);
        const size_t x_bytes = (size_t) m.k * sizeof(float), y_bytes = (size_t) m.n * sizeof(float);
        grow(input_, x_bytes * (size_t) run);
        grow(output_, y_bytes * (size_t) run);
        const x3::Mat & mat = get(m);
        if (perm) { permuted_.resize((size_t) run * (size_t) m.n); }
        for (int64_t start = 0; start < T; start += run) {
            const int rows = (int) std::min<int64_t>(run, T - start);
            check(cudaMemcpy2DAsync(input_.data, x_bytes, x + start * xs, (size_t) xs * sizeof(float),
                                    x_bytes, rows, cudaMemcpyHostToDevice, nullptr), "copy activations");
            x3::MvJob job;
            job.m = &mat;
            job.xf = reinterpret_cast<const float *>(input_.data);
            job.y = reinterpret_cast<float *>(output_.data);
            job.ncol = rows;
            job.xf_cs = (size_t) m.k;
            job.y_cs = (size_t) m.n;
            const int prior_errors = x3::launch_errors();
            if (!x3::mv(&job, 1, nullptr) || x3::launch_errors() != prior_errors) {
                (void) cudaStreamSynchronize(nullptr);
                throw error("EXL3 HIP: matrix product launch failed");
            }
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

private:
    void evict() {
        weight_bytes_ -= weights_.back().storage.size;
        index_.erase(weights_.back().key);
        weights_.pop_back();
    }
    void room(size_t n) {
        size_t free = 0, total = 0;
        for (;;) {
            check(cudaMemGetInfo(&free, &total), "query free VRAM");
            if (free > reserve_ && n <= free - reserve_) { return; }
            if (weights_.empty()) { throw error("EXL3 HIP: insufficient VRAM for one matrix and its activations"); }
            evict();
        }
    }
    void grow(device_buffer & dst, size_t n) {
        if (n <= dst.size) { return; }
        room(n);
        dst.resize(n);
    }
    const x3::Mat & get(const exl3_mat & src) {
        const auto i = index_.find(&src);
        if (i != index_.end()) {
            weights_.splice(weights_.begin(), weights_, i->second);
            return i->second->mat;
        }
        const size_t packed = x3::trellis_bytes_k2(src.k, src.n, src.k2);
        const size_t up = (size_t) src.k * sizeof(uint16_t), down = (size_t) src.n * sizeof(uint16_t);
        const size_t n = packed + up + down;
        // A cap below one matrix permits streaming that matrix by itself.
        while (!weights_.empty() && weight_bytes_ + n > cap_) { evict(); }
        room(n);
        auto item = weights_.emplace(weights_.begin(), &src);
        try {
            item->storage.resize(n);
            uint8_t * base = item->storage.data;
            check(cudaMemcpy(base, src.trellis, packed, cudaMemcpyHostToDevice), "upload packed trellis");
            check(cudaMemcpy(base + packed, src.suh, up, cudaMemcpyHostToDevice), "upload input scales");
            check(cudaMemcpy(base + packed + up, src.svh, down, cudaMemcpyHostToDevice), "upload output scales");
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
    device_buffer input_, output_;
    std::vector<float> permuted_;
};
}  // namespace

std::shared_ptr<exl3_device> make_exl3_hip_device(int device, uint64_t reserve, uint64_t cache_cap) {
    return std::make_shared<hip_exl3>(device, reserve, cache_cap);
}
}  // namespace nc
#endif
