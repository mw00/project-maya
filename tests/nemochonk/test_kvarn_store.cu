// Project Maya - nemochonk
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Standalone CUDA test. Compile with --fmad=false, link q4_core and include src/qwen4moe.
#include "../../src/nemochonk/gpu/nc_kvarn_store.cuh"
#include "../qwen4moe/q4t_kvarn.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace q4::kvarn;
using namespace q4::kvarn::reference;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
#define GPU(x) do { auto status = (x); if (status != cudaSuccess) { \
    std::fprintf(stderr, "CUDA line %d: %s\n", __LINE__, cudaGetErrorString(status)); std::exit(1); } } while (0)

namespace {
constexpr int rows = 512, ring = 384;
double worst_delta = 0, worst_ratio = 0;
int comparisons = 0, failures = 0;

// Independent contiguous input distinguishes ring/slot errors from numerical
// differences between the Qwen4 device fit and its scalar reference.
__global__ Q4_LAUNCH_BOUNDS(seal_threads)
void direct(const uint16_t * input, uint8_t * output, int bits, int passes) {
    Q4_DYNAMIC_SMEM(unsigned char, scratch);
    seal(q4_item{}, scratch, input, width, output, bits, passes);
}

// Independently reconstruct the CUDA fit on the CPU. Row sums reduce four
// channels per lane then a binary tree. Columns reduce centered batches of
// eight rows. A near tie can change the chosen fit and thus entire bit planes.
struct Moments {
    float sum = 0, squares = 0;
    void add(float v) {
        sum += v;
        squares = std::fma(v, v, squares);
    }
    void merge(Moments b) {
        sum += b.sum;
        squares += b.squares;
    }
    float variance() const {
        return std::max(0.f, (squares - sum * sum / width) / width);
    }
};

void cpu_device_fit(matrix & x, int bits, int passes) {
    axis center, cols, rowscale, best, vc, vr;
    cols.fill(1.f);
    rowscale.fill(1.f);
    for (int i = 0; i < elements; i += width) hadamard(&x[i]);
    std::copy_n(x.begin(), width, center.begin());
    float lowest = 0;
    for (int n = 0; n <= passes; ++n) {
        axis inv, raw;
        for (int c = 0; c < width; ++c) inv[c] = 1.f / cols[c];
        for (int r = 0; r < width; ++r) {
            Moments lanes[32];
            for (int c = 0; c < width; ++c) lanes[c % 32].add(x[r*width+c] * inv[c]);
            for (int s = 1; s < 32; s *= 2) {
                for (int i = 0; i < 32; i += s*2) lanes[i].merge(lanes[i+s]);
            }
            raw[r] = lanes[0].variance();
            vr[r] = raw[r] / (rowscale[r] * rowscale[r]);
        }
        if (n) update(rowscale, vr);
        axis rowinv;
        for (int r = 0; r < width; ++r) {
            rowinv[r] = 1.f / rowscale[r];
            vr[r] = raw[r] * rowinv[r] * rowinv[r];
        }
        for (int c = 0; c < width; ++c) {
            Moments total;
            for (int start = 0; start < width; start += 8) {
                Moments batch;
                for (int r = start; r < start + 8; ++r) {
                    batch.add(x[r*width+c] * inv[c] * rowinv[r] - center[c] * inv[c]);
                }
                total.merge(batch);
            }
            center[c] += total.sum * (cols[c] / width);
            vc[c] = total.variance();
        }
        const float score = imbalance(vc) + imbalance(vr);
        if (!n || score <= lowest * (1.f + 8.f * 0x1p-23f)) best = cols;
        lowest = n ? std::min(lowest, score) : score;
        update(cols, vc);
    }
    auto half = [](float a) { return q4::fp16_to_fp32(q4::fp32_to_fp16(a)); };
    for (int c = 0; c < width; ++c) {
        for (int i = c; i < elements; i += width) best[c] = std::max(best[c], std::abs(x[i]) / 32768.f);
        best[c] = half(best[c]);
    }
    const int levels = (1 << bits) - 1;
    for (int i = 0; i < elements; i += width) {
        for (int c = 0; c < width; ++c) x[i+c] /= best[c];
        const auto range = std::minmax_element(&x[i], &x[i] + width);
        const float lo = *range.first, span = *range.second - lo;
        const float step = span > 0 ? std::max(span / levels, 0x1p-24f) : 0.f;
        for (int c = 0; c < width; ++c) {
            const int code = step > 0 ? std::clamp(int(std::round((x[i+c] - lo) / step)), 0, levels) : 0;
            x[i+c] = best[c] * (half(lo) + code * half(step));
        }
        hadamard(&x[i]);
    }
}

void compare(const float * src, const uint8_t * tile, int bits, int passes) {
    matrix x, ref, decoded;
    uint16_t * input;
    uint8_t * output;
    GPU(cudaMallocManaged(&input, elements * sizeof(uint16_t)));
    GPU(cudaMallocManaged(&output, tile_bytes(bits)));
    for (int i = 0; i < elements; ++i) {
        input[i] = q4::fp32_to_fp16(src[(i / width) * 256 + i % width]);
        x[i] = q4::fp16_to_fp32(input[i]);
    }
    direct<<<1, seal_threads, seal_lds_bytes>>>(input, output, bits, passes);
    GPU(cudaDeviceSynchronize());
    CHECK(!std::memcmp(tile, output, tile_bytes(bits)));
    GPU(cudaFree(output));
    GPU(cudaFree(input));
    std::vector<uint8_t> gold(tile_bytes(bits));
    CHECK(encode(x, bits, passes, gold.data(), gold.size()));
    CHECK(decode(gold.data(), gold.size(), bits, ref));
    CHECK(decode(tile, gold.size(), bits, decoded));
    matrix expected = x;
    cpu_device_fit(expected, bits, passes);
    double energy = 0, diff = 0, err = 0, baseline = 0;
    for (int i = 0; i < elements; ++i) {
        const double d = decoded[i] - expected[i], e = decoded[i] - x[i], f = ref[i] - x[i];
        diff += d*d;
        err += e*e;
        baseline += f*f;
        energy += double(x[i])*x[i];
    }
    if (!(diff <= 0.01 * baseline + 1.e-10 * energy && err <= 1.01 * baseline + 1.e-10 * energy)) {
        std::fprintf(stderr, "tile=%d bits=%d passes=%d delta=%g GPU=%g reference=%g\n",
                     comparisons, bits, passes, diff / energy, err / energy, baseline / energy);
        ++failures;
    }
    worst_delta = std::max(worst_delta, diff / energy);
    worst_ratio = std::max(worst_ratio, err / baseline);
    ++comparisons;
}

struct Side {
    float * src;
    uint16_t * tail;
    uint8_t * dst, * host, * mapped;
    static constexpr size_t capacity = 8 * tile_bytes(8);
    Side() {
        GPU(cudaMallocManaged(&src, rows * 256 * sizeof(float)));
        GPU(cudaMallocManaged(&tail, ring * 256 * sizeof(uint16_t)));
        GPU(cudaMallocManaged(&dst, capacity));
        GPU(cudaHostAlloc(&host, capacity, cudaHostAllocMapped));
        GPU(cudaHostGetDevicePointer(&mapped, host, 0));
    }
    ~Side() {
        GPU(cudaFree(src));
        GPU(cudaFree(tail));
        GPU(cudaFree(dst));
        GPU(cudaFreeHost(host));
    }
    void verify(int count, int bits, int passes, bool stream) {
        for (int i = (count-ring)*256; i < count*256; ++i) {
            CHECK(tail[i % (ring*256)] == q4::fp32_to_fp16(src[i]));
        }
        if (!bits) return;
        const int bytes = tile_bytes(bits);
        for (int i = 0; i < count / 128 * 2; ++i) {
            auto * tile = (stream ? host : dst) + i * bytes;
            if (stream && i >= count / 128 * 2 - 4) CHECK(!std::memcmp(tile, dst + (i%4)*bytes, bytes));
            compare(src + (i/2)*128*256 + (i%2)*128, tile, bits, passes);
        }
        for (size_t i = (stream ? 4 : 8)*bytes; i < capacity; ++i) CHECK(dst[i] == 0xa5);
    }
};
} // namespace

int main(int argc, char ** argv) {
    int count = 0;
    const auto probe = cudaGetDeviceCount(&count);
    if (probe == cudaErrorNoDevice || probe == cudaErrorInsufficientDriver || (probe == cudaSuccess && !count)) {
        std::fprintf(stderr, "GPU device unavailable\n");
        return 77;
    }
    GPU(probe);
    Side k, v;
    int64_t * pos;
    GPU(cudaMallocManaged(&pos, sizeof(*pos)));
    uint32_t seed = 42;
    for (Side * side : {&k, &v}) {
        for (int i = 0; i < rows*256; ++i) {
            seed = 1664525u * seed + 1013904223u;
            side->src[i] = ((seed >> 8) / 8388608.f - 1.f) * (1 + i % 7);
        }
    }
    for (int passes : {8, 16}) {
        for (int kb : {0, 2, 3, 4, 5, 6, 7, 8}) {
            if (argc == 3 && kb && kb != std::atoi(argv[1])) continue;
            const int vb = kb ? (argc == 3 ? std::atoi(argv[2]) : 10-kb) : 0;
            const bool stream = passes == 16;
            std::memset(k.dst, 0xa5, Side::capacity);
            std::memset(v.dst, 0xa5, Side::capacity);
            auto append = [&](int start, int n, bool indirect) {
                *pos = start;
                GPU(nc::kvarn::append(k.tail, v.tail, ring, k.src + start*256, v.src + start*256,
                    indirect ? 0 : start, indirect ? pos : nullptr, n, k.dst, v.dst, kb, vb, passes,
                    stream ? k.mapped : nullptr, stream ? v.mapped : nullptr, stream ? 256 : 0, nullptr));
                GPU(cudaDeviceSynchronize());
            };
            append(0, 127, true);
            CHECK(k.dst[0] == 0xa5 && v.dst[0] == 0xa5);
            append(127, 257, true);
            k.verify(384, kb, passes, stream);
            v.verify(384, vb, passes, stream);
            append(384, 128, false);
            for (int i = 504*256; i < rows*256; ++i) {
                k.src[i] *= -1;
                v.src[i] *= -1;
            }
            append(504, 7, false);
            append(511, 1, true);
            k.verify(rows, kb, passes, stream);
            v.verify(rows, vb, passes, stream);

            // Close a split group and wrap both the ring and resident slots.
            constexpr int split = 127, length = rows - split;
            GPU(cudaMemset(k.tail, 0, ring * 256 * sizeof(uint16_t)));
            GPU(cudaMemset(v.tail, 0, ring * 256 * sizeof(uint16_t)));
            GPU(cudaMemset(k.dst, 0xa5, Side::capacity));
            GPU(cudaMemset(v.dst, 0xa5, Side::capacity));
            std::memset(k.host, 0xa5, Side::capacity);
            std::memset(v.host, 0xa5, Side::capacity);
            append(0, split, true);
            *pos = split;
            const auto * keys = k.src + split*256;
            const auto * values = v.src + split*256;
            GPU(nc::kvarn::prepare(k.tail, v.tail, ring, keys, values, 0, pos, length,
                k.dst, v.dst, kb, vb, passes, stream ? k.mapped : nullptr, stream ? v.mapped : nullptr,
                stream ? 256 : 0, nullptr));
            GPU(cudaDeviceSynchronize());
            for (int i = 0; i < split*256; ++i) {
                CHECK(k.tail[i] == q4::fp32_to_fp16(k.src[i]));
                CHECK(v.tail[i] == q4::fp32_to_fp16(v.src[i]));
            }
            GPU(nc::kvarn::retain(k.tail, v.tail, ring, keys, values, 0, pos, length, nullptr));
            GPU(cudaDeviceSynchronize());
            k.verify(rows, kb, passes, stream);
            v.verify(rows, vb, passes, stream);
        }
    }
    GPU(cudaFree(pos));
    std::printf("device_matches=%d CPU_failures=%d max_delta_over_energy=%.9g max_gpu_over_reference_error=%.9g\n",
                comparisons, failures, worst_delta, worst_ratio);
    return failures || !comparisons ? 1 : 0;
}
