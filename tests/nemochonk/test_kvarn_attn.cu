// Project Maya - nemochonk
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Standalone CUDA test. Link q4_core and add src/qwen4moe to the include path.
#include "../../src/nemochonk/gpu/nc_kvarn_attn.cuh"
#include "../../src/nemochonk/gpu/nc_kvarn_store.cuh"
#include "../qwen4moe/q4t_kvarn.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define GPU(x) do { auto status = (x); if (status != cudaSuccess) { \
    std::fprintf(stderr, "CUDA line %d: %s\n", __LINE__, cudaGetErrorString(status)); std::exit(1); } } while (0)

namespace {
using namespace q4::kvarn;
constexpr int rows = 2305, resident = 512, dim = 256, topk = 2048, batch = 9, heads = 16;
constexpr float scale = 0.08125f;
constexpr double tolerance = 2.e-5;
double worst = 0;
int comparisons = 0;
std::mt19937 rng(9147);

template<class T> struct Device {
    T * ptr;
    explicit Device(size_t n) { GPU(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Device() { GPU(cudaFree(ptr)); }
    void put(const T * data, size_t n) { GPU(cudaMemcpy(ptr, data, n * sizeof(T), cudaMemcpyHostToDevice)); }
    void get(T * data, size_t n) { GPU(cudaMemcpy(data, ptr, n * sizeof(T), cudaMemcpyDeviceToHost)); }
};

void randomize(std::vector<float> & x) {
    for (auto & y : x) y = std::uniform_real_distribution<float>(-1.5f, 1.5f)(rng);
}

struct Side {
    Device<float> src{rows * dim};
    Device<uint16_t> ring{rows * dim};
    std::vector<float> raw, decoded;
    Device<uint8_t> full{rows * 272}, window{resident * 272};
    Side() : raw(rows * dim), decoded(rows * dim) {
        randomize(raw);
        src.put(raw.data(), raw.size());
        for (auto & y : raw) y = q4::fp16_to_fp32(q4::fp32_to_fp16(y));
    }

    void unpack(int bits) {
        const int group = bits ? 128 : 1, stride = bits ? 2 * tile_bytes(bits) : 272;
        const int groups = rows / group, slots = resident / group;
        std::vector<uint8_t> data(groups * stride);
        if (bits) {
            full.get(data.data(), data.size());
            reference::matrix matrix;
            for (int g = 0; g < groups; ++g) {
                for (int i = 0; i < 2; ++i) {
                    if (!reference::decode(data.data() + g * stride + i * stride / 2, stride / 2, bits, matrix))
                        std::exit(1);
                    for (int r = 0; r < 128; ++r)
                        std::copy_n(matrix.data() + r * 128, 128, decoded.data() + (g * 128 + r) * dim + i * 128);
                }
            }
        } else {
            // Synthetic Q8_0 blocks with exactly representable scales.
            for (int i = 0; i < rows * dim; ++i) {
                auto * b = data.data() + (i / 32) * 34;
                reference::put_half(b, 0.015625f);
                const int code = int(std::round(raw[i] * 64));
                b[2 + i % 32] = uint8_t(code);
                decoded[i] = code / 64.f;
            }
            full.put(data.data(), data.size());
        }
        std::vector<uint8_t> cache(slots * stride);
        for (int g = groups - slots; g < groups; ++g)
            std::copy_n(data.data() + g * stride, stride, cache.data() + g % slots * stride);
        window.put(cache.data(), cache.size());
    }
};

struct Fixture {
    Side k, v;
    Device<int64_t> position{1};
    Device<int32_t> selected{batch * topk};
    Device<float> q{batch * heads * dim}, output{batch * heads * dim};
    Device<float> part{batch * heads * 16 * dim}, ml{batch * heads * 16 * 2};
    std::vector<float> query, result;
    std::vector<int32_t> ids;
    Fixture() : query(batch * heads * dim), result(query.size()), ids(batch * topk) {
        randomize(query);
        q.put(query.data(), query.size());
        for (int t = 0; t < batch; ++t) {
            for (int j = 0; j < topk; ++j) ids[t * topk + j] = (j * 641 + 173 * t) % (rows - 1);
        }
        ids[0] = rows - 1;
        ids[1] = -1;
        ids[2] = rows;
        ids[topk] = rows - 1;
        selected.put(ids.data(), ids.size());
    }

    void check(int kb, int vb, int passes, int pt, int start, int count, int H, bool gather, bool stream) {
        const int t0 = 3;
        const int64_t pos0 = start - t0;
        position.put(&pos0, 1);
        GPU(nc::kvarn::attention(stream ? k.window.ptr : k.full.ptr, stream ? v.window.ptr : v.full.ptr,
            stream ? k.full.ptr : nullptr, stream ? v.full.ptr : nullptr, stream ? resident : 0,
            k.ring.ptr, v.ring.ptr, rows, kb, vb, pt, q.ptr, gather ? selected.ptr : nullptr, topk,
            output.ptr, part.ptr, ml.ptr, H, gather ? 0 : pos0, gather ? position.ptr : nullptr,
            rows - int(pos0), t0, count, scale, nullptr));
        output.get(result.data(), count * H * dim);
        if (H >= 8 && count >= 8) {
            // Replay the last query through the single-token dispatch.
            const int last = count - 1;
            GPU(nc::kvarn::attention(stream ? k.window.ptr : k.full.ptr, stream ? v.window.ptr : v.full.ptr,
                stream ? k.full.ptr : nullptr, stream ? v.full.ptr : nullptr, stream ? resident : 0,
                k.ring.ptr, v.ring.ptr, rows, kb, vb, pt, q.ptr + last * H * dim,
                gather ? selected.ptr + last * topk : nullptr, topk, output.ptr, part.ptr, ml.ptr, H,
                pos0, nullptr, rows - int(pos0), t0 + last, 1, scale, nullptr));
            std::vector<float> replay(H * dim);
            output.get(replay.data(), replay.size());
            if (std::memcmp(replay.data(), result.data() + last * H * dim, replay.size() * sizeof(float))) {
                std::fprintf(stderr, "Replay mismatch %d/%d fit=%d pt=%d pos=%d heads=%d gather=%d stream=%d\n",
                             kb, vb, passes, pt, start + last, H, gather, stream);
                std::exit(1);
            }
        }
        for (int t = 0; t < count; ++t) {
            const int pos = start + t;
            for (int h = 0; h < H; ++h) {
                double sum = 0, x[dim] = {};
                const int base = (t * H + h) * dim;
                for (int j = 0; j < (gather ? topk : pos + 1); ++j) {
                    const int row = gather ? ids[t * topk + j] : j;
                    if (row < 0 || row > pos) continue;
                    const bool tail = kb ? row >= pos / 128 * 128 - pt : pos - row < pt;
                    const float * key = (tail ? k.raw : k.decoded).data() + row * dim;
                    const float * value = (tail ? v.raw : v.decoded).data() + row * dim;
                    double dot = 0;
                    for (int c = 0; c < dim; ++c) dot += double(query[base + c]) * key[c];
                    const double weight = std::exp(dot * scale);
                    sum += weight;
                    for (int c = 0; c < dim; ++c) x[c] += weight * value[c];
                }
                for (int c = 0; c < dim; ++c) {
                    const double delta = std::abs(result[base+c] - x[c] / sum);
                    if (!(delta <= tolerance)) {
                        std::fprintf(stderr, "FAIL %d/%d fit=%d pt=%d pos=%d h=%d c=%d stream=%d got=%g ref=%g\n",
                                     kb, vb, passes, pt, pos, h, c, stream, result[base+c], x[c]/sum);
                        std::exit(1);
                    }
                    worst = std::max(worst, delta);
                    ++comparisons;
                }
            }
        }
    }

    // Compare early and late sub-batches of a multi-wrap append to a full
    // FP16 staging ring. Include rows of this append already past the PT.
    void compact(int kb, int vb, int pt) {
        constexpr int64_t first = 767;
        const int capacity = pt + (kb ? 256 : 128);
        Device<uint16_t> keys(capacity * dim), values(capacity * dim);
        position.put(&first, 1);
        GPU(nc::kvarn::retain(keys.ptr, values.ptr, capacity, k.src.ptr, v.src.ptr, 0, nullptr, first, nullptr));
        for (int offset : {0, rows - int(first) - batch}) {
            const bool gather = offset != 0;
            for (int H : {3, 8, 16}) {
                auto evaluate = [&](bool compact, float * dst) {
                    GPU(nc::kvarn::attention(k.window.ptr, v.window.ptr, k.full.ptr, v.full.ptr, resident,
                        compact ? keys.ptr : k.ring.ptr, compact ? values.ptr : v.ring.ptr,
                        compact ? capacity : rows, kb, vb, pt, q.ptr, gather ? selected.ptr : nullptr, topk,
                        output.ptr, part.ptr, ml.ptr, H, 0, position.ptr, rows - first, offset, batch, scale, nullptr,
                        compact ? k.src.ptr + first * dim : nullptr, compact ? v.src.ptr + first * dim : nullptr));
                    output.get(dst, batch * H * dim);
                };
                std::vector<float> staged(batch * H * dim);
                evaluate(false, staged.data());
                evaluate(true, result.data());
                if (std::memcmp(staged.data(), result.data(), staged.size() * sizeof(float))) {
                    std::fprintf(stderr, "Compact mismatch %d/%d pt=%d offset=%d heads=%d\n", kb, vb, pt, offset, H);
                    std::exit(1);
                }
            }
        }
    }

    int run(int kb, int vb, int passes) {
        GPU(nc::kvarn::append(k.ring.ptr, v.ring.ptr, rows, k.src.ptr, v.src.ptr, 0, nullptr, rows,
            k.full.ptr, v.full.ptr, kb, vb, passes, nullptr, nullptr, 0, nullptr));
        k.unpack(kb);
        v.unpack(vb);
        compact(kb, vb, 128);
        compact(kb, vb, 1024);
        int cases = 0;
        for (int pt : {0, 128, 512, 1024, 1792, 2048}) {
            check(kb, vb, passes, pt, 121, 9, 3, false, false);
            check(kb, vb, passes, pt, 2046, 2, 1, false, false);
            check(kb, vb, passes, pt, 2048, 1, 1, true, false);
            check(kb, vb, passes, pt, 2303, 2, 2, true, true);
            check(kb, vb, passes, pt, 2296, 9, 16, true, false);
            check(kb, vb, passes, pt, 2296, 9, 8, true, true);
            check(kb, vb, passes, pt, 121, 9, 16, false, false);
            check(kb, vb, passes, pt, 2041, 9, 8, false, true);
            ++cases;
        }
        return cases;
    }
};
}  // namespace

int main(int argc, char ** argv) {
    int count = 0;
    const auto probe = cudaGetDeviceCount(&count);
    if (probe == cudaErrorNoDevice || probe == cudaErrorInsufficientDriver || (probe == cudaSuccess && !count)) {
        std::fprintf(stderr, "GPU device unavailable\n");
        return 77;
    }
    GPU(probe);
    Fixture f;
    int cases = 0;
    for (int k = 2; k <= 8; ++k) {
        for (int v = 2; v <= 8; ++v) {
            if (argc == 3 && (k != std::atoi(argv[1]) || v != std::atoi(argv[2]))) continue;
            for (int passes : {8, 16}) cases += f.run(k, v, passes);
        }
    }
    if (cases != (argc == 3 ? 12 : 588)) return 1;
    const int controls = f.run(0, 0, 0);
    std::printf("PASS packed=%d Q8=%d comparisons=%d max_abs=%g tolerance=%g\n",
                cases, controls, comparisons, worst, tolerance);
}
