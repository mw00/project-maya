// Project Maya - native packed EXL3 products for the NemoChonk reference scheduler.
#if defined(MAYA_USE_HIP)
#include "nc_exl3.h"
#include "nc_gguf.h"
#include "maya/kernels/exl3.hpp"
#include "maya/kernels/cpu/exl3_cpu.hpp"
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace nc {
namespace {
namespace x3 = maya::kernels::exl3;
namespace x3cpu = maya::kernels::cpu;

void check(cudaError_t status, const char * op) {
    if (status != cudaSuccess) { throw error(std::string("EXL3 HIP: ") + op + ": " + cudaGetErrorString(status)); }
}

struct device_buffer {
    uint8_t * data = nullptr;
    size_t size = 0;
    std::shared_ptr<device_buffer> slab;
    device_buffer() = default;
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
    ~device_buffer() { if (data && !slab) { (void) cudaFree(data); } }
    void swap(device_buffer & other) {
        std::swap(data, other.data);
        std::swap(size, other.size);
        slab.swap(other.slab);
    }
    void resize(size_t n) {
        if (n <= size) { return; }
        if (data) {
            if (slab) { slab.reset(); }
            else { check(cudaFree(data), "free buffer"); }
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
    void copy_wave(uint8_t * destination, const uint8_t * source, size_t bytes, cudaStream_t compute,
                   cudaEvent_t last_use, cudaEvent_t uploaded, cudaEvent_t copy_start) {
        submit_wave(compute, last_use, uploaded, copy_start, [&](cudaStream_t stream) {
            check(cudaMemcpyAsync(destination, source, bytes, cudaMemcpyHostToDevice, stream), "upload expert wave");
        });
    }

    template<class Work>
    void submit_wave(cudaStream_t compute, cudaEvent_t last_use, cudaEvent_t uploaded,
                     cudaEvent_t copy_start, const Work & work) {
        if (last_use) { check(cudaStreamWaitEvent(stream_, last_use, 0), "wait for staging bank"); }
        if (copy_start) { check(cudaEventRecord(copy_start, stream_), "time expert wave"); }
        work(stream_);
        check(cudaEventRecord(uploaded, stream_), "record expert wave upload");
        check(cudaStreamWaitEvent(compute, uploaded, 0), "wait for expert wave");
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

constexpr int bulk_experts = 48;
constexpr int bulk_rows = 1536;

template<int MaxExperts>
struct tile_group {
    unsigned long long weights[MaxExperts];
    int32_t bounds[MaxExperts + 1];
};

template<int MaxExperts>
__global__ void set_tile_group(tile_group<MaxExperts> group, unsigned long long * weights, int32_t * bounds, int count) {
    const int i = threadIdx.x;
    if (i < count) { weights[i] = group.weights[i]; }
    if (i <= count) { bounds[i] = group.bounds[i]; }
}


__global__ void expert_relu2_half(const float * hidden, uint16_t * half, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float h = fmaxf(0.0f, 16.0f * tanhf(hidden[i] * 0.0625f));
        reinterpret_cast<__half *>(half)[i] = __float2half_rn(h * h);
    }
}

__global__ void set_tile_bounds(int32_t * bounds, int rows) {
    bounds[0] = 0;
    bounds[1] = rows;
}

constexpr int cpu_prefill_max_rows = 32;

struct mapped_wave_item {
    const uint8_t * source[3];
    uint32_t offset[4];
    uint32_t destination;
};

struct mapped_wave {
    mapped_wave_item items[48];
};

// Safetensors can place the packed stream at any byte offset. Use aligned
// word reads inside the stream and handle the two edges without reading
// outside the tensor.
__device__ __forceinline__ uint4 load_mapped_chunk(const uint8_t * source, uint32_t offset, uint32_t bytes) {
    const uint8_t * ptr = source + offset;
    const unsigned alignment = (uintptr_t) ptr & 15u;
    if (!alignment) { return *reinterpret_cast<const uint4 *>(ptr); }
    const unsigned byte_shift = alignment & 3u;
    const auto * words = reinterpret_cast<const uint32_t *>(ptr - byte_shift);
    if (!byte_shift) { return make_uint4(words[0], words[1], words[2], words[3]); }
    if (offset >= byte_shift && bytes - offset >= 20u - byte_shift) {
        const unsigned shift = byte_shift * 8;
        const unsigned reverse = 32 - shift;
        return make_uint4((words[0] >> shift) | (words[1] << reverse),
                          (words[1] >> shift) | (words[2] << reverse),
                          (words[2] >> shift) | (words[3] << reverse),
                          (words[3] >> shift) | (words[4] << reverse));
    }
    uint4 value;
    __builtin_memcpy(&value, ptr, sizeof(value));
    return value;
}

__global__ void copy_mapped_wave(mapped_wave wave, uint8_t * dst) {
    const auto & item = wave.items[blockIdx.y];
    auto * output = reinterpret_cast<uint4 *>(dst + item.destination);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < item.offset[3] / 16; i += gridDim.x * blockDim.x) {
        const uint32_t offset = i * 16;
        const int part = offset < item.offset[1] ? 0 : (offset < item.offset[2] ? 1 : 2);
        output[i] = load_mapped_chunk(item.source[part], offset - item.offset[part],
                                      item.offset[part + 1] - item.offset[part]);
    }
}

struct mapped_expert {
    x3::Relu2Pick weights;
    bool cold;
};

// A decode slot holds one expert's up and down matrices, each packed as
// trellis | suh | svh like the packed cache. The key is the host address of
// the layer's up-projection expert array, so the host can place experts in
// slots (profiled warmup) and find them again for prefill.
struct mapped_cache_entry {
    uint64_t layer;
    int32_t expert;
    uint32_t touched;
};

constexpr int mapped_cache_ways = 4;

__host__ __device__ inline int mapped_cache_first(uint64_t layer, int expert, int capacity) {
    uint64_t hash = (layer >> 4) ^ ((uint64_t) (expert + 1) * 0x9e3779b97f4a7c15ull);
    hash ^= hash >> 29;
    return (int) (hash % (uint64_t) (capacity / mapped_cache_ways)) * mapped_cache_ways;
}

struct mapped_miss {
    uint8_t * destination;
    int32_t expert;
};

struct mapped_miss_batch {
    int count;
    mapped_miss items[x3::kMaxRelu2Experts];
};

struct mapped_layout {
    uint32_t offset[7];
    bool operator==(const mapped_layout & other) const {
        return std::equal(std::begin(offset), std::end(offset), std::begin(other.offset));
    }
};

__global__ void select_mapped_experts(const mapped_expert * table, uint64_t layer_key, const int32_t * ids, int count,
                                     x3::Relu2Pick * picks, mapped_miss_batch * misses, uint8_t * staging,
                                     mapped_layout layout, mapped_cache_entry * cache, int capacity,
                                     uint8_t * cache_data, uint32_t * cache_clock, unsigned long long * stats) {
    int order[x3::kMaxRelu2Experts];
    for (int i = 0; i < count; ++i) {
        int j = i;
        for (; j > 0 && ids[order[j - 1]] > ids[i]; --j) { order[j] = order[j - 1]; }
        order[j] = i;
    }
    int cold = 0;
    const uint32_t now = capacity > 0 ? ++*cache_clock : 0;
    int selected_slots[x3::kMaxRelu2Experts];
    for (int i = 0; i < count; ++i) {
        const int slot = order[i], e = ids[slot];
        const auto & entry = table[e];
        auto pick = entry.weights;
        pick.slot = slot;
        selected_slots[i] = -1;
        if (entry.cold) {
            uint8_t * base = staging + (size_t) i * layout.offset[6];
            bool hit = false;
            if (capacity > 0) {
                constexpr int ways = mapped_cache_ways;
                const int first = mapped_cache_first(layer_key, e, capacity);
                int chosen = -1;
                uint32_t oldest = 0;
                for (int j = first; j < first + ways; ++j) {
                    bool in_use = false;
                    for (int prev = 0; prev < i; ++prev) { in_use |= selected_slots[prev] == j; }
                    if (in_use) { continue; }
                    const auto & saved = cache[j];
                    if (saved.layer == layer_key && saved.expert == e) {
                        hit = true;
                        chosen = j;
                        break;
                    }
                    const uint32_t age = saved.layer ? now - saved.touched : UINT32_MAX;
                    if (chosen < 0 || age > oldest) {
                        chosen = j;
                        oldest = age;
                    }
                }
                if (chosen >= 0) {
                    selected_slots[i] = chosen;
                    base = cache_data + (size_t) chosen * layout.offset[6];
                    cache[chosen] = {layer_key, e, now};
                }
            }
            if (!hit) {
                misses->items[cold++] = {base, e};
            }
            pick.up.trellis = reinterpret_cast<const uint32_t *>(base);
            pick.up.suh = reinterpret_cast<const uint16_t *>(base + layout.offset[1]);
            pick.up.svh = reinterpret_cast<const uint16_t *>(base + layout.offset[2]);
            pick.down.trellis = reinterpret_cast<const uint32_t *>(base + layout.offset[3]);
            pick.down.suh = reinterpret_cast<const uint16_t *>(base + layout.offset[4]);
            pick.down.svh = reinterpret_cast<const uint16_t *>(base + layout.offset[5]);
        }
        picks[i] = pick;
    }
    misses->count = cold;
    if (stats) {
        stats[0] += count - cold;
        stats[1] += count;
        stats[2] += (unsigned long long) cold * layout.offset[6];
    }
}

__global__ void stage_mapped_experts(const mapped_expert * table, const mapped_miss_batch * misses,
                                     mapped_layout layout) {
    for (int j = 0; j < misses->count; ++j) {
        const auto & miss = misses->items[j];
        const int e = miss.expert;
        const auto & entry = table[e].weights;
        const uint8_t * parts[] = {
            reinterpret_cast<const uint8_t *>(entry.up.trellis),
            reinterpret_cast<const uint8_t *>(entry.up.suh),
            reinterpret_cast<const uint8_t *>(entry.up.svh),
            reinterpret_cast<const uint8_t *>(entry.down.trellis),
            reinterpret_cast<const uint8_t *>(entry.down.suh),
            reinterpret_cast<const uint8_t *>(entry.down.svh),
        };
        auto * dst = reinterpret_cast<uint4 *>(miss.destination);
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < layout.offset[6] / 16; i += gridDim.x * blockDim.x) {
            const uint32_t offset = i * 16;
            int part = 0;
            while (offset >= layout.offset[part + 1]) { ++part; }
            dst[i] = load_mapped_chunk(parts[part], offset - layout.offset[part],
                                       layout.offset[part + 1] - layout.offset[part]);
        }
    }
}

struct cpu_product_scratch {
    std::vector<float> rotated;
    std::vector<float> gemm;
    std::array<float, cpu_prefill_max_rows> sums{};
};

void cpu_product(const exl3_mat & m, const float * x, int rows, float * result, cpu_product_scratch & scratch) {
    x3cpu::Exl3Part part{};
    part.trellis = m.trellis;
    part.suh = m.suh;
    part.svh = m.svh;
    part.k = m.k;
    part.n = m.n;
    part.k2 = m.k2;
    scratch.rotated.resize((size_t) rows * m.k);
    std::array<const float *, cpu_prefill_max_rows> inputs{};
    std::array<float *, cpu_prefill_max_rows> partials{};
    for (int r = 0; r < rows; ++r) {
        float * dst = scratch.rotated.data() + (size_t) r * m.k;
        scratch.sums[r] = x3cpu::exl3_cpu_prepare(part, x + (size_t) r * m.k, dst);
        inputs[r] = dst;
        partials[r] = result + (size_t) r * m.n;
    }
    if (rows <= x3cpu::kExl3CpuMaxN) {
        x3cpu::exl3_cpu_rows_acc_n(part, inputs.data(), rows, 0, m.k / 16, partials.data());
    } else {
        scratch.gemm.resize(x3cpu::exl3_cpu_gemm_scratch() + 16);
        auto * tmp = reinterpret_cast<float *>(((uintptr_t) scratch.gemm.data() + 63) & ~uintptr_t(63));
        std::array<float *, cpu_prefill_max_rows> bands{};
        for (int col = 0; col < m.n; col += 512) {
            for (int r = 0; r < rows; ++r) { bands[r] = partials[r] + col; }
            x3cpu::exl3_cpu_band_gemm(part, inputs.data(), rows, col, std::min(4, (m.n - col) / 128), bands.data(), tmp);
        }
    }
    for (int r = 0; r < rows; ++r) {
        for (int col = 0; col < m.n; col += 128) {
            float * band = partials[r] + col;
            x3cpu::exl3_cpu_band_out(part, band, scratch.sums[r], col, band);
        }
    }
}

void cpu_single_batch(const exl3_mat * const * matrices, const float * const * x, float * const * result,
                      int jobs, thread_pool & pool, bool relu2) {
    constexpr int max_jobs = 8;
    const int width = matrices[0]->k;
    const int bands = matrices[0]->n / 128;
    std::array<x3cpu::Exl3Part, max_jobs> parts{};
    std::array<float, max_jobs> sums{};
    thread_local std::vector<float> rotated;
    rotated.resize((size_t) jobs * width);
    for (int j = 0; j < jobs; ++j) {
        const auto & m = *matrices[j];
        auto & part = parts[j];
        part.trellis = m.trellis;
        part.suh = m.suh;
        part.svh = m.svh;
        part.k = m.k;
        part.n = m.n;
        part.k2 = m.k2;
        sums[j] = x3cpu::exl3_cpu_prepare(part, x[j], rotated.data() + (size_t) j * width);
    }
    const float * prepared = rotated.data();
    pool.parallel_for((int64_t) jobs * bands, [&](int64_t first, int64_t end) {
        for (int64_t id = first; id < end; ++id) {
            const int j = (int) (id / bands), col = (int) (id % bands) * 128;
            const auto & part = parts[j];
            std::array<float, 128> acc;
            x3cpu::exl3_cpu_band_acc(part, prepared + (size_t) j * width, col, 0, width / 16, acc.data());
            auto * out = result[j] + col;
            x3cpu::exl3_cpu_band_out(part, acc.data(), sums[j], col, out);
            if (relu2) {
                for (int i = 0; i < 128; ++i) {
                    const float act = out[i] > 0.0f ? 16.0f * std::tanh(out[i] * 0.0625f) : 0.0f;
                    out[i] = act * act;
                }
            }
        }
    }, 0);
}

class cpu_submission {
public:
    ~cpu_submission() {
        // Keep work's captured buffers alive if GPU submission throws.
        if (worker_) { try { wait(); } catch (...) {} }
    }

    template<class F>
    void start(thread_pool & worker, F work) {
        task_ = [work = std::move(work)](int64_t, int64_t) { work(); };
        worker.start(1, task_);
        worker_ = &worker;
    }

    bool active() const { return worker_ != nullptr; }

    void wait() {
        auto * worker = std::exchange(worker_, nullptr);
        worker->wait();
    }

private:
    thread_pool * worker_ = nullptr;
    std::function<void(int64_t, int64_t)> task_;
};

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
        bool profiled = false;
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
        if (const char * rows = std::getenv("MAYA_NC_EXL3_DENSE_TILE_ROWS")) {
            dense_tile_rows_ = std::clamp(std::atoi(rows), tile_rows, 512);
        }
        async_ = enabled("MAYA_NC_EXL3_ASYNC") && uploads_.init();
        reuse_ = enabled("MAYA_NC_EXL3_REUSE");
        batch_wmma_ = enabled("MAYA_NC_EXL3_BATCH_WMMA");
        const char * mapped_decode = std::getenv("MAYA_NC_EXL3_MAPPED_DECODE");
        const char * mapped_prefill = std::getenv("MAYA_NC_EXL3_MAPPED_PREFILL");
        const char * profile_output = std::getenv("MAYA_NC_EXPERT_PROFILE_OUT");
        mapped_decode_ = mapped_decode && std::atoi(mapped_decode) != 0 && (!profile_output || !*profile_output);
        mapped_prefill_ = mapped_prefill && std::atoi(mapped_prefill) != 0;
        const char * homogeneous = std::getenv("MAYA_NC_EXL3_HOMOGENEOUS_WMMA");
        homogeneous_wmma_ = homogeneous && std::atoi(homogeneous) != 0;
        const char * sort_rows = std::getenv("MAYA_NC_EXL3_SORT_WMMA_ROWS");
        sort_wmma_rows_ = sort_rows && std::atoi(sort_rows) != 0;
        const char * shared_slots = std::getenv("MAYA_NC_EXL3_SHARED_SLOTS");
        shared_slots_ = !shared_slots || std::atoi(shared_slots) != 0;
        const char * bulk = std::getenv("MAYA_NC_EXL3_BULK_WMMA");
        bulk_wmma_ = bulk && std::atoi(bulk) != 0;
        if (const char * rows = std::getenv("MAYA_NC_EXL3_BULK_MIN_ROWS")) {
            bulk_min_rows_ = std::clamp(std::atoi(rows), 1, tile_rows);
        }
        if (const char * rows = std::getenv("MAYA_NC_EXL3_BULK_MAX_ROWS")) {
            bulk_max_rows_ = std::clamp(std::atoi(rows), tile_rows, bulk_rows);
        }
        if (const char * slots = std::getenv("MAYA_NC_EXL3_MAPPED_CACHE_SLOTS")) {
            direct_cache_slots_ = std::clamp(std::atoi(slots), 0, 1024) / 4 * 4;
        }
        const char * cold_bulk = std::getenv("MAYA_NC_EXL3_COLD_BULK");
        cold_bulk_ = cold_bulk && std::atoi(cold_bulk) != 0;
        const char * fast = std::getenv("MAYA_NC_EXL3_FAST_DECODE");
        fast_decode_ = fast && std::atoi(fast) != 0;
        wave_upload_ = enabled("MAYA_NC_EXL3_WAVE_UPLOAD");
        const char * cpu_prefill = std::getenv("MAYA_NC_EXL3_CPU_PREFILL");
        cpu_prefill_ = cpu_prefill && std::atoi(cpu_prefill) != 0 && x3cpu::exl3_cpu_vector();
        const char * cpu_decode = std::getenv("MAYA_NC_EXL3_CPU_DECODE");
        cpu_decode_ = cpu_decode && std::atoi(cpu_decode) != 0 && x3cpu::exl3_cpu_vector();
        if (const char * limit = std::getenv("MAYA_NC_EXL3_CPU_DECODE_LIMIT")) {
            cpu_decode_limit_ = std::clamp(std::atoi(limit), 1, 8);
        }
        if (const char * uses = std::getenv("MAYA_NC_EXL3_CPU_DECODE_USES")) {
            cpu_decode_uses_ = std::clamp(std::atoi(uses), 1, 8);
        }
        if (const char * rows = std::getenv("MAYA_NC_EXL3_CPU_PREFILL_ROWS")) {
            cpu_prefill_rows_ = std::clamp(std::atoi(rows), 1, cpu_prefill_max_rows);
        }
        const char * profile = std::getenv("MAYA_NC_EXL3_PROFILE");
        profile_ = profile && std::atoi(profile) != 0;
        prefill_stage_ = enabled("MAYA_NC_EXL3_PREFILL_STAGE");
        description_ = std::string(properties.name) + ", native EXL3 projections with CPU attention and routing";
    }
    ~hip_exl3() override {
        (void) cudaSetDevice(device_);
        (void) cudaStreamSynchronize(stream_);

        for (auto & bank : prefill_banks_) {
            if (bank.done) { (void) cudaEventDestroy(bank.done); }
            if (bank.uploaded) {
                (void) cudaEventSynchronize(bank.uploaded);
                account_wave(bank);
                (void) cudaEventDestroy(bank.uploaded);
            }
            if (bank.copy_start) { (void) cudaEventDestroy(bank.copy_start); }
            if (bank.host) { (void) cudaFreeHost(bank.host); }

        }
        if (cpu_transfer_) {
            (void) cudaStreamSynchronize(cpu_transfer_);
            (void) cudaStreamDestroy(cpu_transfer_);
        }
        for (const auto & m : mapped_regions_) { (void) cudaHostUnregister(m.host); }
        if (profile_ && direct_stats_.data) {
            unsigned long long stats[3] = {};
            if (cudaMemcpy(stats, direct_stats_.data, sizeof(stats), cudaMemcpyDeviceToHost) == cudaSuccess) {
                std::fprintf(stderr, "EXL3 mapped decode: %llu/%llu resident routes, %.2f GiB staged\n",
                             stats[0], stats[1], (double) stats[2] / (1ull << 30));
            }
        }
        if (cpu_input_) { (void) cudaFreeHost(cpu_input_); }
        if (cpu_output_) { (void) cudaFreeHost(cpu_output_); }
        if (route_ready_) { (void) cudaEventDestroy(route_ready_); }
        if (route_ids_) { (void) cudaFreeHost(route_ids_); }
        if (profile_) {
            for (int i = 0; i < 2; ++i) {
                if (lookups_[i] == 0) { continue; }
                std::fprintf(stderr, "EXL3 %s cache: %llu/%llu routed hits, %.2f GiB uploaded\n",
                             i == 0 ? "decode" : "prefill", (unsigned long long) hits_[i],
                             (unsigned long long) lookups_[i], (double) uploaded_[i] / (1ull << 30));
            }
            if (wave_count_) {
                std::fprintf(stderr, "EXL3 waves: %llu uploads, %.1f ms host packing, %.1f ms H2D transfer\n",
                             (unsigned long long) wave_count_, pack_ms_, dma_ms_);
            }
            if (direct_cache_slots_) {
                std::fprintf(stderr, "EXL3 shared slots: %zu warmed from the profile, %llu prefill routes served\n",
                             slots_warmed_, (unsigned long long) slot_hits_);
            }
            if (cpu_rows_) {
                std::fprintf(stderr, "EXL3 CPU prefill: %llu routes, %.1f ms finish waits\n",
                             (unsigned long long) cpu_rows_, cpu_wait_ms_);
            }
            if (cpu_decode_rows_) {
                std::fprintf(stderr, "EXL3 CPU decode: %llu cold routes, %.1f ms finish waits\n",
                             (unsigned long long) cpu_decode_rows_, cpu_decode_wait_ms_);
            }
            if (lookups_[0]) {
                std::fprintf(stderr, "EXL3 decode host: %.1f ms route waits, %.1f ms expert submissions\n",
                             route_wait_ms_, decode_submit_ms_);
            }
        }
    }
    const std::string & description() const override { return description_; }
    uint64_t bytes() const override {
        return weight_bytes_ + dense_bytes_ + projected_.size + decode_projected_.size + group_input_.size + group_ptrs_.size + bulk_ptrs_.size +
               prefill_banks_[0].storage.size + prefill_banks_[1].storage.size +
               input_.size + output_.size + tile_input_.size + tile_bounds_.size +
               latent_.size + metadata_.size + hidden_.size + expert_slots_.size +
               direct_picks_.size + direct_misses_.size + direct_stage_.size + direct_stats_.size +
               direct_cache_.size + direct_cache_keys_.size + direct_cache_clock_.size;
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

    bool enable_mapped_routes(const std::vector<exl3_mapped_region> & regions) override {
        if (regions.empty()) { return false; }
        mapped_regions_.reserve(regions.size());
        for (const auto & region : regions) {
            auto status = cudaHostRegister(region.data, region.bytes, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
            if (status != cudaSuccess) {
                (void) cudaGetLastError();
                status = cudaHostRegister(region.data, region.bytes, cudaHostRegisterMapped);
            }
            void * gpu = nullptr;
            if (status == cudaSuccess) {
                status = cudaHostGetDevicePointer(&gpu, region.data, 0);
                if (status != cudaSuccess) { (void) cudaHostUnregister(region.data); }
            }
            if (status != cudaSuccess) {
                for (const auto & m : mapped_regions_) { (void) cudaHostUnregister(m.host); }
                mapped_regions_.clear();
                (void) cudaGetLastError();
                return false;
            }
            mapped_regions_.push_back({region.data, static_cast<const uint8_t *>(gpu), region.bytes});
        }
        return true;
    }

    bool mapped_routes_enabled() const override { return mapped_decode_ && !mapped_regions_.empty(); }

    bool mapped_routes_ready(size_t layers) const override {
        // An MTP layer adds one more mapped layer than the trunk counts.
        if (!layers || direct_layers_.size() < layers) { return false; }
        for (const auto & layer : direct_layers_) {
            if (!layer.second || layer.second->generation != weight_generation_) { return false; }
        }
        return true;
    }


    bool routed_from_device_ids(const exl3_mat * up, const exl3_mat * down, int experts,
                                const float * latent, int tokens, int topk, const int32_t * ids,
                                const float * weights, float * result, void * stream) override {
        if (!mapped_routes_enabled() || tokens < 1 || tokens > 8 || topk < 1 || topk > x3::kMaxRelu2Experts || experts <= 0 ||
            !bulk_compatible(up[0]) || !bulk_compatible(down[0]) || up[0].cb != down[0].cb ||
            up[0].k != down[0].n || up[0].n != down[0].k) { return false; }
        if (!mapped_slot_shape(up[0], down[0])) { return false; }
        const size_t pair = packed_bytes(up[0]) + packed_bytes(down[0]);
        select_stream(stream);
        const mapped_layout layout = mapped_slot_layout(up[0], down[0]);
        grow(direct_picks_, (size_t) topk * sizeof(x3::Relu2Pick));
        grow(direct_misses_, sizeof(mapped_miss_batch));
        grow(direct_stage_, pair * (size_t) topk);
        prepare_mapped_cache(pair);
        // Decode moves experts between slots without the host seeing it.
        slot_keys_stale_ = true;
        if (profile_ && !direct_stats_.data) {
            grow(direct_stats_, 3 * sizeof(unsigned long long));
            check(cudaMemsetAsync(direct_stats_.data, 0, direct_stats_.size, stream_), "initialize mapped decode statistics");
        }
        auto & layer = direct_layers_[up];
        if (!layer) { layer = std::make_unique<direct_layer>(); }
        grow(layer->table, (size_t) experts * sizeof(mapped_expert));
        if (layer->generation != weight_generation_) {
            std::vector<mapped_expert> table(experts);
            for (int e = 0; e < experts; ++e) {
                if (!tile_compatible(up[e], up[0]) || !tile_compatible(down[e], down[0])) { return false; }
                auto & entry = table[e];
                const auto resident_up = index_.find(&up[e]);
                const auto resident_down = index_.find(&down[e]);
                entry.cold = resident_up == index_.end() || resident_down == index_.end();
                if (entry.cold) {
                    if (!mapped_matrix(up[e], entry.weights.up) || !mapped_matrix(down[e], entry.weights.down)) { return false; }
                } else {
                    entry.weights.up = resident_up->second->mat;
                    entry.weights.down = resident_down->second->mat;
                }
            }
            check(cudaMemcpy(layer->table.data, table.data(), layer->table.size, cudaMemcpyHostToDevice),
                  "upload mapped expert table");
            layer->generation = weight_generation_;
        }
        auto * table = reinterpret_cast<const mapped_expert *>(layer->table.data);
        auto * picks = reinterpret_cast<x3::Relu2Pick *>(direct_picks_.data);
        auto * misses = reinterpret_cast<mapped_miss_batch *>(direct_misses_.data);
        auto * stats = reinterpret_cast<unsigned long long *>(direct_stats_.data);
        auto * cache = reinterpret_cast<mapped_cache_entry *>(direct_cache_keys_.data);
        // A verify window runs its rows one after another on the stream: a row's misses land in the decode
        // slots, so the rows after it that route to the same expert find it there and stage nothing.
        const int width = up[0].k;
        for (int t = 0; t < tokens; ++t) {
            const int32_t * row_ids = ids + (size_t) t * topk;
            select_mapped_experts<<<1, 1, 0, stream_>>>(table, (uint64_t) (uintptr_t) up, row_ids, topk, picks, misses,
                                                      direct_stage_.data, layout, cache, direct_cache_slots_,
                                                      direct_cache_.data,
                                                      reinterpret_cast<uint32_t *>(direct_cache_clock_.data), stats);
            stage_mapped_experts<<<96, 256, 0, stream_>>>(table, misses, layout);
            check(cudaGetLastError(), "stage mapped experts");
            const int prior = x3::launch_errors();
            if (!x3::relu2_moe_device(picks, topk, width, up[0].n, up[0].cb, latent + (size_t) t * width,
                                      weights + (size_t) t * topk, result + (size_t) t * width, stream_) ||
                x3::launch_errors() != prior) { throw error("EXL3 HIP: mapped expert launch failed"); }
        }
        return true;
    }

    size_t warm_experts(const std::vector<exl3_ranked_expert> & ranked) override {
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), "budget profiled expert residency");
        if (free <= reserve_) { return 0; }
        const char * fraction = std::getenv("MAYA_NC_EXL3_PROFILE_VRAM_PCT");
        const auto pct = (uint64_t) (fraction ? std::clamp(std::atoi(fraction), 0, 95) : 60);
        const uint64_t budget = std::min<uint64_t>(cap_, free - reserve_);
        const uint64_t limit = budget / 100 * pct;
        constexpr uint64_t placement_margin = 16u << 20;
        constexpr uint64_t slab_bytes = 64u << 20;
        size_t loaded = 0;
        while (loaded < ranked.size() && weight_bytes_ < limit) {
            check(cudaMemGetInfo(&free, &total), "check expert warmup capacity");
            if (free <= reserve_ + placement_margin) { break; }
            const uint64_t space = std::min({(uint64_t) free - reserve_ - placement_margin,
                                              limit - weight_bytes_, slab_bytes});
            size_t end = loaded, bytes = 0;
            while (end < ranked.size()) {
                const size_t pair = packed_bytes(*ranked[end].up) + packed_bytes(*ranked[end].down);
                if (pair > space - bytes) { break; }
                bytes += pair;
                ++end;
            }
            if (end == loaded) { break; }
            auto slab = std::make_shared<device_buffer>();
            slab->resize(bytes);
            size_t offset = 0;
            for (; loaded < end; ++loaded) {
                for (const auto * src : {ranked[loaded].up, ranked[loaded].down}) {
                    device_buffer part;
                    part.slab = slab;
                    part.data = slab->data + offset;
                    part.size = packed_bytes(*src);
                    offset += part.size;
                    load_weight(*src, part, false, false);
                    index_.at(src)->profiled = true;
                }
            }
        }
        check(cudaStreamSynchronize(stream_), "finish warming profiled experts");
        protect_profiled_ = loaded != 0;
        return loaded + warm_mapped_slots(ranked, loaded);
    }

    // The decode slots are shared with prefill: profiled warmup fills them
    // with the experts ranked after the packed cache, and prefill serves the
    // experts it finds in them without uploading. Decode replaces them as
    // usual. MAYA_NC_EXL3_SHARED_SLOTS=0 leaves the slots to decode alone.
    size_t warm_mapped_slots(const std::vector<exl3_ranked_expert> & ranked, size_t first) {
        if (!shared_slots_ || !mapped_decode_ || !direct_cache_slots_ || first >= ranked.size()) { return 0; }
        const exl3_mat & up0 = ranked[first].layer_up[0];
        const exl3_mat & down0 = ranked[first].layer_down[0];
        if (!mapped_slot_shape(up0, down0)) { return 0; }
        const size_t pair = packed_bytes(up0) + packed_bytes(down0);
        const mapped_layout layout = mapped_slot_layout(up0, down0);
        prepare_mapped_cache(pair);
        std::vector<mapped_cache_entry> keys(direct_cache_slots_);
        uint8_t * stage = nullptr;
        check(cudaHostAlloc(reinterpret_cast<void **>(&stage), pair, cudaHostAllocDefault), "allocate slot warmup staging");
        size_t filled = 0;
        try {
            for (size_t i = first; i < ranked.size() && filled < (size_t) direct_cache_slots_; ++i) {
                const auto & r = ranked[i];
                const exl3_mat & up = *r.up, & down = *r.down;
                if (index_.count(&up) || index_.count(&down)) { continue; }
                if (packed_bytes(r.layer_up[0]) + packed_bytes(r.layer_down[0]) != pair ||
                    !(mapped_slot_layout(r.layer_up[0], r.layer_down[0]) == layout) ||
                    !tile_compatible(up, r.layer_up[0]) || !tile_compatible(down, r.layer_down[0])) { continue; }
                const uint64_t key = (uint64_t) (uintptr_t) r.layer_up;
                const int set = mapped_cache_first(key, r.expert, direct_cache_slots_);
                int slot = -1;
                for (int j = set; j < set + mapped_cache_ways; ++j) {
                    if (!keys[j].layer) {
                        slot = j;
                        break;
                    }
                }
                if (slot < 0) { continue; }
                const size_t up_packed = x3::trellis_bytes_k2(up.k, up.n, up.k2);
                const size_t down_packed = x3::trellis_bytes_k2(down.k, down.n, down.k2);
                std::memcpy(stage, up.trellis, up_packed);
                std::memcpy(stage + layout.offset[1], up.suh, (size_t) up.k * sizeof(uint16_t));
                std::memcpy(stage + layout.offset[2], up.svh, (size_t) up.n * sizeof(uint16_t));
                std::memcpy(stage + layout.offset[3], down.trellis, down_packed);
                std::memcpy(stage + layout.offset[4], down.suh, (size_t) down.k * sizeof(uint16_t));
                std::memcpy(stage + layout.offset[5], down.svh, (size_t) down.n * sizeof(uint16_t));
                check(cudaMemcpy(direct_cache_.data + (size_t) slot * pair, stage, pair, cudaMemcpyHostToDevice),
                      "warm decode slot");
                keys[slot] = {key, r.expert, 0};
                ++filled;
            }
        } catch (...) {
            (void) cudaFreeHost(stage);
            throw;
        }
        check(cudaFreeHost(stage), "free slot warmup staging");
        check(cudaMemcpy(direct_cache_keys_.data, keys.data(), keys.size() * sizeof(mapped_cache_entry),
                         cudaMemcpyHostToDevice), "upload warmed decode slot keys");
        slot_keys_ = std::move(keys);
        slot_keys_stale_ = false;
        slots_warmed_ = filled;
        return filled;
    }

    static bool mapped_slot_shape(const exl3_mat & up, const exl3_mat & down) {
        if (!bulk_compatible(up) || !bulk_compatible(down) || up.cb != down.cb || up.k != down.n || up.n != down.k) {
            return false;
        }
        const size_t pair = packed_bytes(up) + packed_bytes(down);
        return pair <= UINT32_MAX && (up.k | up.n) % 8 == 0 && pair % 16 == 0;
    }

    static mapped_layout mapped_slot_layout(const exl3_mat & up, const exl3_mat & down) {
        mapped_layout layout{};
        layout.offset[1] = (uint32_t) x3::trellis_bytes_k2(up.k, up.n, up.k2);
        layout.offset[2] = layout.offset[1] + up.k * sizeof(uint16_t);
        layout.offset[3] = layout.offset[2] + up.n * sizeof(uint16_t);
        layout.offset[4] = layout.offset[3] + (uint32_t) x3::trellis_bytes_k2(down.k, down.n, down.k2);
        layout.offset[5] = layout.offset[4] + down.k * sizeof(uint16_t);
        layout.offset[6] = layout.offset[5] + down.n * sizeof(uint16_t);
        return layout;
    }

    // Allocates the decode slots for this pair size; a new size empties them.
    void prepare_mapped_cache(size_t pair) {
        if (!direct_cache_slots_ || direct_cache_pair_ == pair) { return; }
        grow(direct_cache_, pair * (size_t) direct_cache_slots_);
        grow(direct_cache_keys_, (size_t) direct_cache_slots_ * sizeof(mapped_cache_entry));
        check(cudaMemsetAsync(direct_cache_keys_.data, 0, direct_cache_keys_.size, stream_),
              "initialize mapped decode cache");
        grow(direct_cache_clock_, sizeof(uint32_t));
        check(cudaMemsetAsync(direct_cache_clock_.data, 0, direct_cache_clock_.size, stream_),
              "initialize mapped decode cache clock");
        direct_cache_pair_ = pair;
        slot_keys_.assign(direct_cache_slots_, mapped_cache_entry{});
        slot_keys_stale_ = false;
    }

    // Prefill views of this layer's experts that sit in decode slots and not
    // in the packed cache. The host copy of the slot keys is refreshed at the
    // start of each forward pass, since decode (and its graph replays) moves
    // experts between slots on the device.
    void find_slot_views(const exl3_mat * up, const exl3_mat * down, int experts) {
        slot_views_.clear();
        if (!shared_slots_ || !direct_cache_pair_ || slot_keys_.empty()) { return; }
        if (packed_bytes(up[0]) + packed_bytes(down[0]) != direct_cache_pair_ || !mapped_slot_shape(up[0], down[0])) {
            return;
        }
        const uint64_t key = (uint64_t) (uintptr_t) up;
        if (!slot_pass_layers_.insert(key).second) {
            slot_pass_layers_.clear();
            slot_pass_layers_.insert(key);
            slot_keys_stale_ = true;
        }
        if (slot_keys_stale_) {
            check(cudaMemcpyAsync(slot_keys_.data(), direct_cache_keys_.data, slot_keys_.size() * sizeof(mapped_cache_entry),
                                  cudaMemcpyDeviceToHost, stream_), "read decode slot keys");
            check(cudaStreamSynchronize(stream_), "read decode slot keys");
            slot_keys_stale_ = false;
        }
        const mapped_layout layout = mapped_slot_layout(up[0], down[0]);
        for (int e = 0; e < experts; ++e) {
            if (!counts_[e] || (index_.count(&up[e]) && index_.count(&down[e]))) { continue; }
            if (!tile_compatible(up[e], up[0]) || !tile_compatible(down[e], down[0])) { continue; }
            const int set = mapped_cache_first(key, e, direct_cache_slots_);
            for (int j = set; j < set + mapped_cache_ways; ++j) {
                if (slot_keys_[j].layer != key || slot_keys_[j].expert != e) { continue; }
                const uint8_t * base = direct_cache_.data + (size_t) j * direct_cache_pair_;
                const auto view = [](const exl3_mat & m, const uint8_t * at, uint32_t suh, uint32_t svh) {
                    return x3::Mat{reinterpret_cast<const uint32_t *>(at), reinterpret_cast<const uint16_t *>(at + suh),
                                   reinterpret_cast<const uint16_t *>(at + svh), m.k, m.n, m.k2, m.cb, m.ld};
                };
                slot_views_[&up[e]] = view(up[e], base, layout.offset[1], layout.offset[2]);
                slot_views_[&down[e]] = view(down[e], base + layout.offset[3], layout.offset[4] - layout.offset[3],
                                             layout.offset[5] - layout.offset[3]);
                break;
            }
        }
    }

    bool resident(const exl3_mat & m) const { return index_.count(&m) || slot_views_.count(&m); }
    const x3::Mat * slot_view(const exl3_mat & m) const {
        const auto i = slot_views_.find(&m);
        return i == slot_views_.end() ? nullptr : &i->second;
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
        auto & projection = tokens == 1 ? decode_projected_ : projected_;
        if (perm_floats) { grow(projection, perm_floats * sizeof(float)); }
        auto * tmp = reinterpret_cast<float *>(projection.data);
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
        const int run = std::min(tokens, tiled ? dense_tile_rows_ : cols);
        if (tiled) { prepare_tiles(m.k, run); }
        auto & projection = tokens == 1 ? decode_projected_ : projected_;
        if (perm) { grow(projection, (size_t) run * m.n * sizeof(float)); }
        for (int t = 0; t < tokens; ) {
            const bool use_tiles = tiled && tokens - t >= tile_min;
            const int rows = std::min(tokens - t, use_tiles ? dense_tile_rows_ : cols);
            const float * in = x + (size_t) t * xs;
            float * dst = y + (size_t) t * ys;
            float * out = perm ? reinterpret_cast<float *>(projection.data) : dst;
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
                       int tokens, int topk, const float * weights, float * result, void * stream,
                       uint64_t * route_counts) override {
        select_stream(stream);
        const auto start = profile_ && tokens == 1 ? clock::now() : clock::time_point{};
        check(cudaEventSynchronize(route_ready_), "read expert routes");
        if (tokens == 1) { protect_profiled_ = false; }
        if (route_counts) {
            for (int i = 0; i < tokens * topk; ++i) {
                const int expert = route_ids_[i];
                if (expert >= 0 && expert < experts) { ++route_counts[expert]; }
            }
        }
        const auto dispatch = start != clock::time_point{} ? clock::now() : start;
        if (!(fast_decode_ && !cpu_decode_ && tokens == 1 && decode_routed(up, down, experts, latent, topk, route_ids_, weights, result))) {
            launch_routed(up, down, experts, latent, tokens, topk, route_ids_, weights, result, true);
        }
        if (start != clock::time_point{}) {
            route_wait_ms_ += elapsed_ms(start, dispatch);
            decode_submit_ms_ += elapsed_ms(dispatch, clock::now());
        }
    }

    bool routed(const exl3_mat * up, const exl3_mat * down, int experts, const float * latent,
                int tokens, int topk, const int32_t * ids, const float * weights, float * result) override {
        if (!grouped_ || tokens <= 0 || topk <= 0 || cap_ < (64u << 20)) { return false; }
        check(cudaSetDevice(device_), "select device");
        launch_routed(up, down, experts, latent, tokens, topk, ids, weights, result, false);
        return true;
    }

private:
    bool decode_routed(const exl3_mat * up, const exl3_mat * down, int experts, const float * latent,
                       int topk, const int32_t * ids, const float * weights, float * result) {
        if (topk < 1 || topk > x3::kMaxRelu2Experts) { return false; }
        std::array<int, x3::kMaxRelu2Experts> order{};
        size_t active_bytes = 0;
        const int cb = up[0].cb;
        const auto covered = [cb](const exl3_mat & m) {
            return m.cb == cb && (m.k2 == 2 || m.k2 == 4 || m.k2 == 6 || m.k2 == 8);
        };
        for (int i = 0; i < topk; ++i) {
            const int e = ids[i];
            if (e < 0 || e >= experts) { throw error("EXL3 HIP: invalid decode route"); }
            if (!covered(up[e]) || !covered(down[e])) { return false; }
            active_bytes += packed_bytes(up[e]) + packed_bytes(down[e]);
            order[i] = i;
        }
        if (active_bytes > cap_) { return false; }
        std::sort(order.begin(), order.begin() + topk, [&](int a, int b) { return ids[a] < ids[b]; });
        std::array<const exl3_mat *, 2 * x3::kMaxRelu2Experts> keep{};
        std::array<x3::Relu2Pick, x3::kMaxRelu2Experts> plan{};
        uint64_t hits = 0, uploaded = 0;
        int locked = 0;
        for (int i = 0; i < topk; ++i) {
            const int slot = order[i], e = ids[slot];
            if (index_.count(&up[e]) && index_.count(&down[e])) { ++hits; }
            if (!index_.count(&up[e])) { uploaded += packed_bytes(up[e]); }
            plan[i].up = get(up[e], keep.data(), locked, true);
            keep[locked++] = &up[e];
            if (!index_.count(&down[e])) { uploaded += packed_bytes(down[e]); }
            plan[i].down = get(down[e], keep.data(), locked, true);
            keep[locked++] = &down[e];
            plan[i].slot = slot;
        }
        const int prior = x3::launch_errors();
        if (!x3::relu2_moe(plan.data(), topk, latent, weights, result, stream_)) { return false; }
        if (x3::launch_errors() != prior) { throw error("EXL3 HIP: decode expert launch failed"); }
        lookups_[0] += topk;
        hits_[0] += hits;
        uploaded_[0] += uploaded;
        return true;
    }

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
        if (device_io && tokens > 1) { find_slot_views(up, down, experts); }
        else { slot_views_.clear(); }
        if (device_io) {
            for (int e = 0; e < experts; ++e) {
                if (counts_[e] && resident(up[e]) && resident(down[e])) {
                    expert_order_.push_back(e);
                    hits_[phase] += counts_[e];
                    if (slot_views_.count(&up[e])) { slot_hits_ += counts_[e]; }
                }
            }
        }
        const int n_resident = (int) expert_order_.size();
        const bool bulk = bulk_wmma_ && tiled_ && batch_wmma_ && device_io && tokens >= 128 &&
                          cap_ >= (256u << 20) && bulk_compatible(up[0]) && bulk_compatible(down[0]);
        const auto bulk_candidate = [&](int e) {
            return counts_[e] >= bulk_min_rows_ && counts_[e] <= bulk_max_rows_ &&
                   tile_compatible(up[0], up[e]) && tile_compatible(down[0], down[e]);
        };
        const auto row_order = [&](int a, int b) {
            return counts_[a] < counts_[b];
        };
        int n_bulk = 0;
        if (bulk && n_resident) {
            const auto until = std::stable_partition(expert_order_.begin(), expert_order_.end(), bulk_candidate);
            n_bulk = (int) (until - expert_order_.begin());
            if (sort_wmma_rows_) { std::stable_sort(expert_order_.begin(), until, row_order); }
        }
        const bool cpu_prefill = cpu_prefill_ && device_io && tokens >= 64;
        const bool cpu_decode = cpu_decode_ && device_io && tokens == 1;
        std::vector<int> cpu_experts;
        int cpu_rows = 0;
        for (int e = 0; e < experts; ++e) {
            if (!counts_[e]) { continue; }
            const bool resident_up = device_io && resident(up[e]);
            const bool resident_down = device_io && resident(down[e]);
            if (resident_up && resident_down) { continue; }
            const bool cpu_candidate = !resident_up && !resident_down &&
                                       counts_[e] <= cpu_prefill_rows_ &&
                                       cpu_product_supported(up[e]) && cpu_product_supported(down[e]);
            bool use_cpu = cpu_candidate && cpu_prefill && cpu_rows + counts_[e] <= pairs / 4;
            if (cpu_candidate && cpu_decode && cpu_rows + counts_[e] <= cpu_decode_limit_) {
                auto & uses = decode_seen_[&up[e]];
                if (uses < cpu_decode_uses_) {
                    ++uses;
                    use_cpu = true;
                }
            }
            if (use_cpu) {
                cpu_experts.push_back(e);
                cpu_rows += counts_[e];
            } else {
                expert_order_.push_back(e);
            }
        }
        int n_cold_bulk = 0;
        if (bulk && cold_bulk_ && async_ && prefill_stage_) {
            const auto first = expert_order_.begin() + n_resident;
            const auto until = std::stable_partition(first, expert_order_.end(), bulk_candidate);
            n_cold_bulk = (int) (until - first);
            if (sort_wmma_rows_) { std::stable_sort(first, until, row_order); }
        }
        expert_order_.insert(expert_order_.end(), cpu_experts.begin(), cpu_experts.end());
        const int gpu_pairs = pairs - cpu_rows;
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
        cpu_submission cpu_task;
        if (cpu_rows) {
            if (cpu_decode) { cpu_decode_rows_ += cpu_rows; }
            else { cpu_rows_ += cpu_rows; }
            prepare_cpu_prefill((size_t) tokens * width, (size_t) cpu_rows * width, latent);
            cpu_task.start(*cpu_coordinator_, [&, gpu_pairs] {
                check(cudaSetDevice(device_), "select CPU lane transfer device");
                check(cudaStreamSynchronize(cpu_transfer_), "read CPU expert activations");
                if (cpu_decode) {
                    constexpr int max_jobs = 8;
                    std::array<const exl3_mat *, max_jobs> up_mats{}, down_mats{};
                    std::array<const float *, max_jobs> inputs{}, hidden_inputs{};
                    std::array<float *, max_jobs> hidden_outputs{}, output{};
                    thread_local std::vector<float> hidden;
                    const int jobs = (int) cpu_experts.size();
                    hidden.resize((size_t) jobs * ff);
                    for (int i = 0; i < jobs; ++i) {
                        const int e = cpu_experts[i];
                        up_mats[i] = &up[e];
                        down_mats[i] = &down[e];
                        inputs[i] = cpu_input_;
                        hidden_inputs[i] = hidden_outputs[i] = hidden.data() + (size_t) i * ff;
                        output[i] = cpu_output_ + (size_t) (offsets_[e] - gpu_pairs) * width;
                    }
                    cpu_single_batch(up_mats.data(), inputs.data(), hidden_outputs.data(), jobs, *cpu_pool_, true);
                    cpu_single_batch(down_mats.data(), hidden_inputs.data(), output.data(), jobs, *cpu_pool_, false);
                    return;
                }
                cpu_pool_->parallel_for((int64_t) cpu_experts.size(), [&](int64_t first, int64_t end) {
                    thread_local cpu_product_scratch scratch;
                    thread_local std::vector<float> input, hidden;
                    for (int64_t j = first; j < end; ++j) {
                        const int e = cpu_experts[j], rows = counts_[e], base = offsets_[e];
                        input.resize((size_t) rows * width);
                        hidden.resize((size_t) rows * ff);
                        for (int r = 0; r < rows; ++r) {
                            const int token = routes_[base + r] / topk;
                            std::memcpy(input.data() + (size_t) r * width,
                                        cpu_input_ + (size_t) token * width, (size_t) width * sizeof(float));
                        }
                        cpu_product(up[e], input.data(), rows, hidden.data(), scratch);
                        for (float & h : hidden) {
                            const float act = h > 0.0f ? 16.0f * std::tanh(h * 0.0625f) : 0.0f;
                            h = act * act;
                        }
                        cpu_product(down[e], hidden.data(), rows,
                                    cpu_output_ + (size_t) (base - gpu_pairs) * width, scratch);
                    }
                }, 0);
            });
        }
        constexpr int max_batch = x3::kMaxMvJobs * tile_rows;
        const size_t route_bytes = (size_t) pairs * sizeof(int32_t);
        const size_t weight_bytes = (size_t) pairs * sizeof(float);
        const size_t latent_bytes = (size_t) tokens * width * sizeof(float);
        grow(metadata_, 2 * route_bytes + (device_io ? 0 : weight_bytes));
        if (!device_io) { grow(latent_, latent_bytes); }
        const int scratch_rows = n_bulk || n_cold_bulk ? bulk_rows : max_batch;
        grow(input_, (size_t) scratch_rows * width * sizeof(float));
        grow(hidden_, (size_t) scratch_rows * ff * sizeof(float));
        grow(expert_slots_, (size_t) pairs * width * sizeof(float));
        if (!device_io) { grow(output_, latent_bytes); }
        const int min_tile_rows = device_io && batch_wmma_ ? 16 : tile_min;
        if (tiled_ && tokens >= min_tile_rows) {
            prepare_tiles(std::max(width, ff));
            if (device_io && batch_wmma_) {
                grow(group_input_, (size_t) scratch_rows * std::max(width, ff) * sizeof(uint16_t));
                grow(group_ptrs_, sizeof(tile_group<x3::kMaxMvJobs>));
                if (n_bulk || n_cold_bulk) { grow(bulk_ptrs_, sizeof(tile_group<bulk_experts>)); }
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
        std::array<const exl3_mat *, 2 * x3::kMaxRelu2Experts> decode_keep{};
        int decode_locked = 0;
        if (device_io && tokens == 1 && expert_order_.size() <= x3::kMaxRelu2Experts) {
            uint64_t active = 0;
            for (const int e : expert_order_) {
                decode_keep[decode_locked++] = &up[e];
                decode_keep[decode_locked++] = &down[e];
                active += packed_bytes(up[e]) + packed_bytes(down[e]);
            }
            if (active > cap_) { decode_locked = 0; }
        }
        std::array<x3::MvJob, x3::kMaxMvJobs> ups{}, downs{};
        size_t ordinal = 0;
        int pos = 0;
        auto bulk_wave = [&](size_t limit, bool cold) {
            const int begin = pos;
            int jobs = 0, max_rows = 0;
            tile_group<bulk_experts> up_tiles{}, down_tiles{};
            std::array<const exl3_mat *, 2 * bulk_experts> locked{};
            x3::Mat up_shape{}, down_shape{};
            prefill_bank * bank = nullptr;
            size_t stage_offset = 0;
            bool wave_ready = false;
            std::array<wave_matrix, 2 * bulk_experts> wave{};
            int wave_count = 0;
            const int max_jobs = cold ? 24 : bulk_experts;
            if (cold) {
                bank = &prefill_banks_[prefill_next_++ % prefill_banks_.size()];
                const size_t count = std::min<size_t>(max_jobs, limit - ordinal);
                const size_t bytes = count * (packed_bytes(up[0]) + packed_bytes(down[0]));
                grow(bank->storage, bytes);
                if (!bank->done) {
                    check(cudaEventCreateWithFlags(&bank->done, cudaEventDisableTiming), "create bulk staging event");
                }
                wave_ready = wave_upload_ && prepare_wave(*bank, bytes);
            }
            auto load = [&](const exl3_mat & m, int keep) -> x3::Mat {
                if (bank) {
                    uploaded_[phase] += packed_bytes(m);
                    if (wave_ready) { wave[wave_count++] = {&m, stage_offset}; }
                    return stage_matrix(m, *bank, stage_offset, wave_ready);
                }
                if (const x3::Mat * view = slot_view(m)) { return *view; }
                if (!index_.count(&m)) { uploaded_[phase] += packed_bytes(m); }
                const x3::Mat loaded = get(m, locked.data(), keep);
                locked[keep] = &m;
                return loaded;
            };
            while (ordinal < limit && jobs < max_jobs) {
                const int e = expert_order_[ordinal];
                const int rows = counts_[e];
                if (pos - begin + rows > bulk_rows) { break; }
                up_shape = load(up[e], 2 * jobs);
                down_shape = load(down[e], 2 * jobs + 1);
                up_tiles.weights[jobs] = reinterpret_cast<unsigned long long>(up_shape.trellis);
                down_tiles.weights[jobs] = reinterpret_cast<unsigned long long>(down_shape.trellis);
                pos += rows;
                max_rows = std::max(max_rows, rows);
                ++jobs;
                up_tiles.bounds[jobs] = down_tiles.bounds[jobs] = pos - begin;
                ++ordinal;
            }
            if (wave_count) { upload_wave(*bank, wave.data(), wave_count, stage_offset); }
            const int rows = pos - begin;
            gather_expert_inputs<<<grid(rows * width), block_size, 0, stream_>>>(d_latent, d_routes, d_input, begin, rows, width, topk);
            check(cudaGetLastError(), "gather bulk routed activations");
            auto * half = reinterpret_cast<uint16_t *>(group_input_.data);
            x3::rows_f16(d_input, width, nullptr, rows, width, half, stream_);
            bulk_tile_product(up_tiles, up_shape, jobs, max_rows, half, d_hidden);
            expert_relu2_half<<<grid(rows * ff), block_size, 0, stream_>>>(d_hidden, half, rows * ff);
            check(cudaGetLastError(), "activate bulk routed rows");
            bulk_tile_product(down_tiles, down_shape, jobs, max_rows, half, d_slots + (size_t) begin * width);
            if (bank) {
                check(cudaEventRecord(bank->done, stream_), "record bulk staging completion");
                bank->used = true;
            }
        };
        while (ordinal < (size_t) n_bulk) { bulk_wave((size_t) n_bulk, false); }
        while (pos < gpu_pairs) {
            const int prior_expert = expert_order_[ordinal];
            if (pos == offsets_[prior_expert] + counts_[prior_expert]) { ++ordinal; }
            if (ordinal >= (size_t) n_resident && ordinal < (size_t) (n_resident + n_cold_bulk)) {
                bulk_wave((size_t) (n_resident + n_cold_bulk), true);
                continue;
            }
            const int begin = pos;
            int jobs = 0, locked = 0;
            uint64_t planned_bytes = 0;
            prefill_bank * bank = nullptr;
            size_t stage_offset = 0;
            std::array<x3::Mat, 2 * x3::kMaxMvJobs> staged{};
            std::array<wave_matrix, 2 * x3::kMaxMvJobs> wave{};
            int wave_count = 0;
            bool wave_ready = false;
            while (jobs < x3::kMaxMvJobs && pos < gpu_pairs) {
                int e = expert_order_[ordinal];
                if (pos == offsets_[e] + counts_[e]) {
                    ++ordinal;
                    if (jobs && ordinal == (size_t) n_resident) { break; }
                    e = expert_order_[ordinal];
                }
                // Slot-resident experts take no packed cache space.
                const uint64_t bytes = (slot_view(up[e]) ? 0 : packed_bytes(up[e])) +
                                       (slot_view(down[e]) ? 0 : packed_bytes(down[e]));
                // Stop before pinning another batch member if the cache cannot hold it.
                if (jobs && planned_bytes + bytes > cap_) { break; }
                planned_bytes += bytes;
                const bool cold_up = !resident(up[e]);
                const bool cold_down = !resident(down[e]);
                const bool transient = bank_bytes && counts_[e] <= tile_rows && (cold_up || cold_down) &&
                                       packed_bytes(up[e]) <= weight_uploads::slot_bytes &&
                                       packed_bytes(down[e]) <= weight_uploads::slot_bytes;
                if (transient && !bank) {
                    bank = &prefill_banks_[prefill_next_++ % prefill_banks_.size()];
                    grow(bank->storage, bank_bytes);
                    if (!bank->done) {
                        check(cudaEventCreateWithFlags(&bank->done, cudaEventDisableTiming), "create prefill staging event");
                    }
                    wave_ready = wave_upload_ && prepare_wave(*bank, bank_bytes);
                }
                auto load = [&](const exl3_mat & m, bool miss, int j) -> const x3::Mat & {
                    if (const x3::Mat * view = slot_view(m)) { return *view; }
                    if (miss) { uploaded_[phase] += packed_bytes(m); }
                    if (miss && transient) {
                        if (wave_ready) { wave[wave_count++] = {&m, stage_offset}; }
                        staged[j] = stage_matrix(m, *bank, stage_offset, wave_ready);
                        return staged[j];
                    }
                    if (decode_locked) {
                        // The route readback has fenced previous layers.
                        // Preserve all of this layer's operands across groups.
                        return get(m, decode_keep.data(), decode_locked, true);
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
            if (wave_count) { upload_wave(*bank, wave.data(), wave_count, stage_offset); }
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
        if (cpu_task.active()) {
            const auto start_wait = profile_ ? clock::now() : clock::time_point{};
            cpu_task.wait();
            if (profile_) {
                double & wait = cpu_decode ? cpu_decode_wait_ms_ : cpu_wait_ms_;
                wait += elapsed_ms(start_wait, clock::now());
            }
            copy(d_slots + (size_t) gpu_pairs * width, cpu_output_, (size_t) cpu_rows * width * sizeof(float));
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

    struct mapped_region {
        void * host;
        const uint8_t * device;
        size_t bytes;
    };
    struct direct_layer {
        device_buffer table;
        uint64_t generation = UINT64_MAX;
    };
    std::vector<mapped_region> mapped_regions_;
    bool mapped_decode_ = false, mapped_prefill_ = false;
    std::unordered_map<const exl3_mat *, std::unique_ptr<direct_layer>> direct_layers_;
    device_buffer direct_picks_, direct_misses_, direct_stage_, direct_stats_;
    device_buffer direct_cache_, direct_cache_keys_, direct_cache_clock_;
    int direct_cache_slots_ = 0;
    size_t direct_cache_pair_ = 0;
    uint64_t weight_generation_ = 0;

    const uint8_t * mapped_pointer(const void * src, size_t bytes) const {
        const uintptr_t address = (uintptr_t) src;
        for (const auto & m : mapped_regions_) {
            const uintptr_t start = (uintptr_t) m.host;
            if (address >= start && address - start < m.bytes && bytes <= m.bytes - (address - start)) {
                return m.device + (address - start);
            }
        }
        return nullptr;
    }

    bool mapped_matrix(const exl3_mat & m, x3::Mat & result) const {
        result = {reinterpret_cast<const uint32_t *>(mapped_pointer(m.trellis, x3::trellis_bytes_k2(m.k, m.n, m.k2))),
                  reinterpret_cast<const uint16_t *>(mapped_pointer(m.suh, (size_t) m.k * sizeof(uint16_t))),
                  reinterpret_cast<const uint16_t *>(mapped_pointer(m.svh, (size_t) m.n * sizeof(uint16_t))),
                  m.k, m.n, m.k2, m.cb, m.ld};
        return result.trellis && result.suh && result.svh;
    }

    cudaStream_t stream_ = nullptr;
    uint64_t dense_bytes_ = 0;
    std::unordered_map<const exl3_mat *, std::unique_ptr<weight>> dense_;
    // Decode graphs retain the projection pointer across subsequent prefills.
    device_buffer projected_, decode_projected_, group_input_, group_ptrs_, bulk_ptrs_;
    struct prefill_bank {
        device_buffer storage;
        uint8_t * host = nullptr;
        size_t host_bytes = 0;
        cudaEvent_t done = nullptr, uploaded = nullptr, copy_start = nullptr;
        bool used = false, wave_used = false, host_used = false;
    };
    struct wave_matrix {
        const exl3_mat * mat;
        size_t offset;
    };
    std::unique_ptr<thread_pool> pack_pool_;

    static bool cpu_product_supported(const exl3_mat & m) {
        return m.cb == 2 && m.k > 0 && m.n > 0 && m.k % 128 == 0 && m.n % 128 == 0 && m.ld == m.n / 16;
    }

    static void grow_pinned(float *& buffer, size_t & capacity, size_t n) {
        if (n <= capacity) { return; }
        if (buffer) {
            check(cudaFreeHost(buffer), "resize CPU prefill buffer");
            buffer = nullptr;
            capacity = 0;
        }
        check(cudaHostAlloc(&buffer, n * sizeof(float), cudaHostAllocDefault), "allocate CPU prefill buffer");
        capacity = n;
    }

    void prepare_cpu_prefill(size_t input, size_t output, const float * latent) {
        if (!cpu_pool_) { cpu_pool_ = std::make_unique<thread_pool>(std::min(8, physical_core_count())); }
        if (!cpu_coordinator_) {
            cpu_coordinator_ = std::make_unique<thread_pool>(1, std::vector<int>{}, 0, false);
        }
        if (!cpu_transfer_) {
            check(cudaStreamCreateWithFlags(&cpu_transfer_, cudaStreamNonBlocking), "create CPU prefill transfer stream");
        }
        grow_pinned(cpu_input_, cpu_input_capacity_, input);
        grow_pinned(cpu_output_, cpu_output_capacity_, output);
        check(cudaMemcpyAsync(cpu_input_, latent, input * sizeof(float), cudaMemcpyDeviceToHost, cpu_transfer_),
              "read CPU prefill inputs");
    }

    bool cpu_prefill_ = false, cpu_decode_ = false;
    int cpu_prefill_rows_ = x3cpu::kExl3CpuMaxN;
    cudaStream_t cpu_transfer_ = nullptr;
    float * cpu_input_ = nullptr, * cpu_output_ = nullptr;
    size_t cpu_input_capacity_ = 0, cpu_output_capacity_ = 0;
    std::unique_ptr<thread_pool> cpu_pool_, cpu_coordinator_;
    std::unordered_map<const exl3_mat *, uint8_t> decode_seen_;
    // Decode slots shared with prefill (see warm_mapped_slots).
    bool shared_slots_ = true, slot_keys_stale_ = false;
    std::vector<mapped_cache_entry> slot_keys_;
    std::unordered_map<const exl3_mat *, x3::Mat> slot_views_;
    std::unordered_set<uint64_t> slot_pass_layers_;
    size_t slots_warmed_ = 0;
    uint64_t slot_hits_ = 0;
    int cpu_decode_limit_ = 2, cpu_decode_uses_ = 1;
    uint64_t cpu_rows_ = 0, cpu_decode_rows_ = 0;
    double cpu_wait_ms_ = 0, cpu_decode_wait_ms_ = 0;

    using clock = std::chrono::steady_clock;
    static double elapsed_ms(clock::time_point start, clock::time_point end) {
        return std::chrono::duration<double, std::milli>(end - start).count();
    }
    bool profile_ = false, protect_profiled_ = false;
    double pack_ms_ = 0, dma_ms_ = 0, route_wait_ms_ = 0, decode_submit_ms_ = 0;
    uint64_t wave_count_ = 0;
    bool wave_upload_ = false;
    bool batch_wmma_ = false, prefill_stage_ = false, fast_decode_ = false, bulk_wmma_ = false, cold_bulk_ = false;
    std::array<prefill_bank, 2> prefill_banks_{};
    size_t prefill_next_ = 0;
    int32_t * route_ids_ = nullptr;
    int route_capacity_ = 0;
    cudaEvent_t route_ready_ = nullptr;
    uint64_t hits_[2] = {}, lookups_[2] = {}, uploaded_[2] = {};
    std::vector<int> counts_, expert_order_;


    static constexpr int tile_min = 24, tile_rows = 64;
    bool homogeneous_wmma_ = false, sort_wmma_rows_ = false;
    int bulk_min_rows_ = 16, bulk_max_rows_ = tile_rows;
    int dense_tile_rows_ = tile_rows;
    static int grid(int n) { return (n + block_size - 1) / block_size; }
    static size_t packed_bytes(const exl3_mat & m) {
        return x3::trellis_bytes_k2(m.k, m.n, m.k2) + (size_t) (m.k + m.n) * sizeof(uint16_t);
    }
    void account_wave(prefill_bank & bank) {
        float ms = 0;
        if (bank.wave_used && bank.copy_start && cudaEventElapsedTime(&ms, bank.copy_start, bank.uploaded) == cudaSuccess) {
            dma_ms_ += ms;
            ++wave_count_;
        }
        bank.wave_used = false;
    }

    bool prepare_wave(prefill_bank & bank, size_t bytes) {
        if (bank.wave_used) {
            if (bank.host_used || profile_) {
                check(cudaEventSynchronize(bank.uploaded), "reuse pinned expert wave");
                account_wave(bank);
            }
        }
        if (bytes <= bank.host_bytes) { return true; }
        if (bank.host) {
            check(cudaFreeHost(bank.host), "free pinned expert wave");
            bank.host = nullptr;
            bank.host_bytes = 0;
            bank.wave_used = false;
        }
        if (cudaHostAlloc(&bank.host, bytes, cudaHostAllocDefault) != cudaSuccess) {
            bank.host = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        bank.host_bytes = bytes;
        if (!bank.uploaded) {
            check(cudaEventCreateWithFlags(&bank.uploaded, profile_ ? 0 : cudaEventDisableTiming), "create expert wave event");
            if (profile_) { check(cudaEventCreateWithFlags(&bank.copy_start, 0), "create expert wave timer"); }
        }
        return true;
    }

    static void pack_matrix(uint8_t * dst, const exl3_mat & src) {
        const size_t packed = x3::trellis_bytes_k2(src.k, src.n, src.k2);
        const size_t up = (size_t) src.k * sizeof(uint16_t), down = (size_t) src.n * sizeof(uint16_t);
        std::memcpy(dst, src.trellis, packed);
        std::memcpy(dst + packed, src.suh, up);
        std::memcpy(dst + packed + up, src.svh, down);
    }

    bool upload_mapped_wave(prefill_bank & bank, const wave_matrix * wave, int count) {
        if (!mapped_prefill_ || mapped_regions_.empty() || count > 48) { return false; }
        mapped_wave args{};
        uint32_t blocks = 1;
        for (int i = 0; i < count; ++i) {
            const auto & matrix = *wave[i].mat;
            const size_t packed = x3::trellis_bytes_k2(matrix.k, matrix.n, matrix.k2);
            const size_t up = (size_t) matrix.k * sizeof(uint16_t), down = (size_t) matrix.n * sizeof(uint16_t);
            auto & arg = args.items[i];
            arg.source[0] = mapped_pointer(matrix.trellis, packed);
            arg.source[1] = mapped_pointer(matrix.suh, up);
            arg.source[2] = mapped_pointer(matrix.svh, down);
            if (!arg.source[0] || !arg.source[1] || !arg.source[2] || (packed | up | down | wave[i].offset) % 16) {
                return false;
            }
            arg.destination = (uint32_t) wave[i].offset;
            arg.offset[1] = (uint32_t) packed;
            arg.offset[2] = (uint32_t) (packed + up);
            arg.offset[3] = (uint32_t) (packed + up + down);
            blocks = std::max(blocks, std::min(96u, (arg.offset[3] + 4095) / 4096));
        }
        uploads_.submit_wave(stream_, bank.used ? bank.done : nullptr, bank.uploaded, bank.copy_start,
                             [&](cudaStream_t transfer) {
            copy_mapped_wave<<<dim3(blocks, count), block_size, 0, transfer>>>(args, bank.storage.data);
            check(cudaGetLastError(), "copy mapped expert wave");
        });
        bank.wave_used = true;
        bank.host_used = false;
        return true;
    }

    void upload_wave(prefill_bank & bank, const wave_matrix * wave, int count, size_t bytes) {
        if (upload_mapped_wave(bank, wave, count)) { return; }
        if (!pack_pool_) { pack_pool_ = std::make_unique<thread_pool>(std::min(4, physical_core_count())); }
        const auto start = profile_ ? clock::now() : clock::time_point{};
        pack_pool_->parallel_for(count, [&](int64_t first, int64_t end) {
            for (int64_t i = first; i < end; ++i) {
                pack_matrix(bank.host + wave[i].offset, *wave[i].mat);
            }
        });
        if (profile_) { pack_ms_ += elapsed_ms(start, clock::now()); }
        uploads_.copy_wave(bank.storage.data, bank.host, bytes, stream_,
                           bank.used ? bank.done : nullptr, bank.uploaded, bank.copy_start);
        bank.wave_used = true;
        bank.host_used = true;
    }

    x3::Mat stage_matrix(const exl3_mat & m, prefill_bank & bank, size_t & offset, bool delayed) {
        const size_t packed = x3::trellis_bytes_k2(m.k, m.n, m.k2);
        const size_t up = (size_t) m.k * sizeof(uint16_t), down = (size_t) m.n * sizeof(uint16_t);
        uint8_t * base = bank.storage.data + offset;
        offset += packed + up + down;
        if (!delayed) {
            uploads_.copy(base, m, packed, up, down, false, stream_, bank.used ? bank.done : nullptr);
        }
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
    void prepare_tiles(int width, int rows = tile_rows) {
        grow(tile_input_, (size_t) rows * width * sizeof(uint16_t));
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
    template<class Mat>
    static bool tile_compatible(const Mat & a, const Mat & b) {
        return a.k == b.k && a.n == b.n && a.cb == b.cb && a.k2 == b.k2 &&
               a.ld == b.ld && a.ld == a.n / 16;
    }

    static bool bulk_compatible(const exl3_mat & m) {
        return m.ld == m.n / 16 && m.cb >= 0 && m.cb <= 2 &&
               (m.k2 == 2 || m.k2 == 4 || m.k2 == 6 || m.k2 == 8);
    }

    void bulk_tile_product(const tile_group<bulk_experts> & group, const x3::Mat & m, int count,
                           int max_rows, const uint16_t * input, float * result) {
        auto * ptrs = reinterpret_cast<unsigned long long *>(bulk_ptrs_.data);
        auto * bounds = reinterpret_cast<int32_t *>(ptrs + bulk_experts);
        set_tile_group<<<1, 64, 0, stream_>>>(group, ptrs, bounds, count);
        check(cudaGetLastError(), "set bulk WMMA bounds");
        x3::SetArgs a;
        if (!homogeneous_wmma_) {
            a.mix.n = 1;
            a.mix.hi[0] = UINT64_MAX;
        }
        auto & layout = homogeneous_wmma_ ? a.lay : a.mix.lay[0];
        layout.cb = m.cb;
        for (int & k2 : layout.k2) { k2 = m.k2; }
        layout.suh[2] = reinterpret_cast<const uint8_t *>(m.suh) - reinterpret_cast<const uint8_t *>(m.trellis);
        layout.svh[2] = reinterpret_cast<const uint8_t *>(m.svh) - reinterpret_cast<const uint8_t *>(m.trellis);
        a.eptr = ptrs;
        a.n_exp = count;
        a.bounds = bounds;
        a.max_rows = max_rows;
        a.n_embd = m.n;
        a.n_ff = m.k;
        const int prior = x3::launch_errors();
        x3::set_down(a, input, m.k, result, m.n, stream_);
        if (x3::launch_errors() != prior) { throw error("EXL3 HIP: bulk WMMA product launch failed"); }
    }

    bool launch_tile_group(const x3::MvJob * jobs, int count) {
        const auto & m = *jobs[0].m;
        x3::ExpertLayout layout;
        layout.cb = m.cb;
        for (int & k2 : layout.k2) { k2 = m.k2; }
        layout.suh[2] = reinterpret_cast<const uint8_t *>(m.suh) - reinterpret_cast<const uint8_t *>(m.trellis);
        layout.svh[2] = reinterpret_cast<const uint8_t *>(m.svh) - reinterpret_cast<const uint8_t *>(m.trellis);
        if (!homogeneous_wmma_ && !x3::mixed_supported(layout)) { return false; }
        tile_group<x3::kMaxMvJobs> group{};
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
        if (homogeneous_wmma_) {
            a.lay = layout;
        } else {
            a.mix.n = 1;
            a.mix.hi[0] = UINT64_MAX;
            a.mix.lay[0] = layout;
        }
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
        for (int pass = 0; pass < (protect_profiled_ ? 2 : 1); ++pass) {
            for (auto it = weights_.rbegin(); it != weights_.rend(); ++it) {
                bool pinned = false;
                for (int i = 0; i < count; ++i) { pinned |= it->key == keep[i]; }
                if (pinned || (protect_profiled_ && it->profiled && pass == 0)) { continue; }
                weight_bytes_ -= it->storage.size;
                if (replacement && !replacement->data && it->storage.size == n) {
                    // The old work stays ordered on the compute stream. The next
                    // upload fences against it before overwriting the allocation.
                    replacement->swap(it->storage);
                } else {
                    check(cudaStreamSynchronize(stream_), "complete work before cache eviction");
                }
                index_.erase(it->key);
                ++weight_generation_;
                weights_.erase(std::prev(it.base()));
                return true;
            }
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
    const x3::Mat & get(const exl3_mat & src, const exl3_mat * const * keep = nullptr, int count = 0,
                        bool prior_uses_complete = false) {
        const auto i = index_.find(&src);
        if (i != index_.end()) {
            weights_.splice(weights_.begin(), weights_, i->second);
            return i->second->mat;
        }
        const size_t n = packed_bytes(src);
        // A cap below one matrix permits streaming that matrix by itself.
        device_buffer replacement;
        while (weight_bytes_ + n > cap_ && evict(keep, count, reuse_ ? &replacement : nullptr, n)) {}
        if (reuse_ && !replacement.data) {
            size_t free = 0, total = 0;
            check(cudaMemGetInfo(&free, &total), "check expert cache room");
            if (free <= reserve_ || n > free - reserve_) { (void) evict(keep, count, &replacement, n); }
        }
        const bool reused = replacement.data != nullptr;
        if (!reused) { room(n, keep, count); }
        return load_weight(src, replacement, reused, prior_uses_complete);
    }

    const x3::Mat & load_weight(const exl3_mat & src, device_buffer & storage, bool reused, bool prior_uses_complete) {
        const size_t packed = x3::trellis_bytes_k2(src.k, src.n, src.k2);
        const size_t up = (size_t) src.k * sizeof(uint16_t), down = (size_t) src.n * sizeof(uint16_t);
        const size_t n = packed + up + down;
        auto item = weights_.emplace(weights_.begin(), &src);
        try {
            item->storage.swap(storage);
            if (!item->storage.data) { item->storage.resize(n); }
            uint8_t * base = item->storage.data;
            if (async_ && n <= weight_uploads::slot_bytes) {
                uploads_.copy(base, src, packed, up, down, reused && !prior_uses_complete, stream_);
            } else {
                if (reused && !prior_uses_complete) {
                    check(cudaStreamSynchronize(stream_), "complete work before reusing device storage");
                }
                check(cudaMemcpy(base, src.trellis, packed, cudaMemcpyHostToDevice), "upload packed trellis");
                check(cudaMemcpy(base + packed, src.suh, up, cudaMemcpyHostToDevice), "upload input scales");
                check(cudaMemcpy(base + packed + up, src.svh, down, cudaMemcpyHostToDevice), "upload output scales");
            }
            item->mat = {reinterpret_cast<const uint32_t *>(base), reinterpret_cast<const uint16_t *>(base + packed),
                         reinterpret_cast<const uint16_t *>(base + packed + up), src.k, src.n, src.k2, src.cb, src.ld};
            index_.emplace(&src, item);
            ++weight_generation_;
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
