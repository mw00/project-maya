// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp; ggml/src/ggml-cuda/{set-rows.cu,norm.cu,rope.cu}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_math.hpp"
#include "maya/sycl_queue.hpp"
#include "maya/kernels/native_qsa_indexer.hpp"
#include "maya/kernels/mrope.hpp"
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace maya::kernels {
namespace {
std::atomic<bool> enabled{false};
constexpr int D = 128, R = 4, ROT = 64, THREADS = 256;
inline float warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        /*
        DPCT1108: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        x += dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), x,
            offset);
    return x;
}
__dpct_inline__ void
append(const float *__restrict__ raw, const int32_t *__restrict__ pos_dev,
       int pos_base, const float *__restrict__ gamma, float epsilon,
       float *__restrict__ tail, float *__restrict__ dead,
       float *__restrict__ pooled, int32_t *__restrict__ block_pos,
       int max_cells, float theta_scale, const int32_t *__restrict__ mtab) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int pos = *pos_dev, d = item_ct1.get_local_id(2);
    if (pos < 0 || pos >= max_cells) return;
    const int slot = pos % R;
    float incoming = 0.0f;
    if (d < D) {
        // SET_ROWS stores F16; GET_ROWS expands those exact values to F32.
        incoming = sycl::vec<sycl::half, 1>(
                       sycl::vec<float, 1>(raw[d])
                           .convert<sycl::half, sycl::rounding_mode::rte>()[0])
                       .convert<float, sycl::rounding_mode::automatic>()[0];
        if (slot < R - 1) tail[slot * D + d] = incoming;
    }
    if (pos != 0 && slot != R - 1) return;
    auto &values =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[D]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &partials =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    float mean = 0.0f;
    if (d < D) {
        // The spare's four gather indices all name cell zero. Completed blocks
        // use chronological slices; each graph ADD materializes an F32 sum.
        float sum = pos == 0 ? incoming : tail[d];
#pragma unroll
        for (int j = 1; j < R; ++j)
            sum = maya::gpuport::fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tail[j * D + d]);
        mean = maya::gpuport::fmaf_rn(0.25f, sum, 0.0f); // SCALE includes a zero bias.
    }
    float square_sum = 0.0f;
    if (d < D) square_sum += mean * mean;
    square_sum = warp_sum(square_sum);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = square_sum;
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
    square_sum = warp_sum(square_sum);
    const float scale = sycl::rsqrt(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (d >= D) return;
    const int b = pos / R;
    const int rope_pos = pos == 0 ? 0 : pos_base + R * b;
    float y = values[d];
    if (d < ROT) {
        const int pair = d % (ROT / 2);
        const float theta = (pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair)) *
                            dpct::pow(theta_scale, float(pair));
        const float c = sycl::cos((float)theta), s = sycl::sin((float)theta);
        const float a = values[pair], z = values[pair + ROT / 2];
        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
    }
    pooled[std::size_t(b) * D + d] = y;
    if (pos == 0) dead[d] = y;
    else pooled[std::size_t(b + 1) * D + d] = dead[d];
    if (d == 0 && pos != 0) *block_pos = rope_pos;
}
// ---- C-2: the batched append.  The pooled key of a completed block b (its last cell pos = 4b+3), computed with
// the single append's arithmetic: keys rounded through F16, summed tail[0]+tail[1]+tail[2]+incoming in that order,
// the RMS norm, gamma, the rotation at pos_base + 4b.  `k(j)` is the key of the block's cell j: a row of this batch
// (cell >= p0) or the tail the previous batch left (cell < p0).  Only the batch's last completed block writes the
// spare after it (every earlier one's is overwritten by the next block in order).
__dpct_inline__ float pooled_value(const float *values, int d, int rope_pos,
                                   float theta_scale, const int32_t *mtab,
                                   bool zero_pos) {
    float y = values[d];
    if (d < ROT) {
        const int pair = d % (ROT / 2);
        const float theta = (zero_pos ? 0 : mrope_pos(mtab, rope_pos, pair)) *
                            dpct::pow(theta_scale, float(pair));
        const float c = sycl::cos((float)theta), s = sycl::sin((float)theta);
        const float a = values[pair], z = values[pair + ROT / 2];
        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
    }
    return y;
}
__dpct_inline__ float norm_scale(float mean, float *partials, int d) {
    float square_sum = d < D ? mean * mean : 0.0f;
    square_sum = warp_sum(square_sum);
    const int lane = d % 32;
    if (lane == 0) partials[d / 32] = square_sum;
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    sycl::ext::oneapi::this_work_item::get_nd_item<3>().barrier();
    square_sum = lane < THREADS / 32 ? partials[lane] : 0.0f;
    square_sum = warp_sum(square_sum);
    return square_sum;
}
// cell 0 of a sequence: the spare (every gather index names cell 0), written to pooled[0] and dead
__dpct_inline__ void append_first(const float *__restrict__ raw,
                                  const float *__restrict__ gamma,
                                  float epsilon, float *__restrict__ dead,
                                  float *__restrict__ pooled, float theta_scale,
                                  const int32_t *__restrict__ mtab) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int d = item_ct1.get_local_id(2);
    auto &values =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[D]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &partials =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    float mean = 0.0f;
    if (d < D) {
        const float incoming =
            sycl::vec<sycl::half, 1>(
                sycl::vec<float, 1>(raw[d])
                    .convert<sycl::half, sycl::rounding_mode::rte>()[0])
                .convert<float, sycl::rounding_mode::automatic>()[0];
        float sum = incoming;
#pragma unroll
        for (int j = 1; j < R; ++j) sum = maya::gpuport::fadd_rn(sum, incoming);
        mean = maya::gpuport::fmaf_rn(0.25f, sum, 0.0f);
    }
    const float square_sum = norm_scale(mean, partials, d);
    const float scale = sycl::rsqrt(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    /*
    DPCT1113: Consider replacing
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) with
    sycl::nd_item::barrier() if function "append_first" is called in a
    multidimensional kernel.
    */
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (d >= D) return;
    const float y = pooled_value(values, d, 0, theta_scale, mtab, true);
    pooled[d] = y;
    dead[d] = y;
}
__dpct_inline__ void
append_blocks(const float *__restrict__ raw, int64_t n, int64_t p0,
              int pos_base, const float *__restrict__ gamma, float epsilon,
              const float *__restrict__ tail, const float *__restrict__ dead,
              float *__restrict__ pooled, int32_t *__restrict__ block_pos,
              int64_t first_block, int64_t last_block, float theta_scale,
              const int32_t *__restrict__ mtab) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t b = first_block + item_ct1.get_group(2);
    const int d = item_ct1.get_local_id(2);
    auto &values =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[D]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &partials =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    float mean = 0.0f;
    if (d < D) {
        auto key = [&](int j) -> float {
            const int64_t cell = b * R + j;
            return cell >= p0
                       ? sycl::vec<sycl::half, 1>(
                             sycl::vec<float, 1>(raw[(cell - p0) * D + d])
                                 .convert<sycl::half,
                                          sycl::rounding_mode::rte>()[0])
                             .convert<float,
                                      sycl::rounding_mode::automatic>()[0]
                       : tail[j * D + d];
        };
        float sum = key(0);
#pragma unroll
        for (int j = 1; j < R; ++j) sum = maya::gpuport::fadd_rn(sum, key(j));
        mean = maya::gpuport::fmaf_rn(0.25f, sum, 0.0f);
    }
    const float square_sum = norm_scale(mean, partials, d);
    const float scale = sycl::rsqrt(square_sum / D + epsilon);
    if (d < D) values[d] = scale * mean * gamma[d];
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (d >= D) return;
    const int rope_pos = pos_base + R * (int) b;
    pooled[std::size_t(b) * D + d] = pooled_value(values, d, rope_pos, theta_scale, mtab, false);
    if (b == last_block) {
        pooled[std::size_t(b + 1) * D + d] = dead[d];
        if (d == 0) *block_pos = rope_pos;
    }
}
// the tail after the batch: slot s holds the key of the batch's last cell with cell % 4 == s (s < 3), if any
__dpct_inline__ void append_tail(const float *__restrict__ raw, int64_t n,
                                 int64_t p0, float *__restrict__ tail) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int s = item_ct1.get_group(2), d = item_ct1.get_local_id(2);
    if (d >= D) return;
    const int64_t last = p0 + n - 1;
    int64_t cell = last - ((last % R) - s + R) % R;       // the last cell <= last with cell % 4 == s
    if (cell < p0) return;
    tail[s * D + d] =
        sycl::vec<sycl::half, 1>(
            sycl::vec<float, 1>(raw[(cell - p0) * D + d])
                .convert<sycl::half, sycl::rounding_mode::rte>()[0])
            .convert<float, sycl::rounding_mode::automatic>()[0];
}
struct Span { const void* p; std::size_t n; };
void validate(Span s) {
    const auto p = reinterpret_cast<std::uintptr_t>(s.p);
    if (!p || p % 4 || s.n > UINTPTR_MAX - p)
        throw std::invalid_argument("native QSA indexer requires aligned bounded spans");
}
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.p), y = reinterpret_cast<std::uintptr_t>(b.p);
    return x < y + b.n && y < x + a.n;
}
} // namespace

void native_qsa_indexer_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_qsa_indexer_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device, int32_t pos_base,
                               const float* gamma, float epsilon, const QsaIndexerBuffers& b,
                               const QsaShapes& s, int64_t max_cells, float freq_base, void* stream) {
    if (!stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        !std::isfinite(freq_base) || freq_base <= 1.0f)
        throw std::invalid_argument("native QSA indexer requires fixed geometry, aligned position base, positive capacity/epsilon, valid frequency and explicit stream");
    const Span spans[] = {{raw,D*4},{relative_pos_device,4},{gamma,D*4},{b.tail,(R-1)*D*4},
        {b.dead,D*4},{b.pooled,std::size_t(max_cells/R+1)*D*4},{b.block_pos,4}};
    for (const auto& span : spans) validate(span);
    for (int i = 0; i < 7; ++i) for (int j = i + 1; j < 7; ++j)
        if (overlaps(spans[i], spans[j])) throw std::invalid_argument("native QSA indexer buffers overlap");
    const float theta_scale = powf(freq_base, -2.0f / ROT);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->submit([&](sycl::handler &cgh) {
                auto mrope_table_ct11 = mrope_table();

                cgh.parallel_for<dpct_kernel_name<class append_189a75>>(
                    sycl::nd_range<3>(sycl::range(1, 1, THREADS),
                                      sycl::range(1, 1, THREADS)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            append(raw, relative_pos_device, pos_base, gamma,
                                   epsilon, b.tail, b.dead, b.pooled,
                                   b.block_pos, int(max_cells), theta_scale,
                                   mrope_table_ct11);
                        });
            });
    }
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const auto error = 0;
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
    /*
    DPCT1001: The statement could not be removed.
    */
    /*
    DPCT1000: Error handling if-stmt was detected but could not be
    rewritten.
    */
    if (error !=
        0) throw std::runtime_error("SYCL error (its message is on stderr above)");
}
void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     float freq_base, void* stream) {
    if (n <= 0) return;
    if (!stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT || p0 < 0 || p0 + n > max_cells ||
        max_cells > INT32_MAX || pos_base < 0 || pos_base % R || int64_t(pos_base) + max_cells > INT32_MAX ||
        !std::isfinite(epsilon) || epsilon <= 0.0f || !std::isfinite(freq_base) || freq_base <= 1.0f)
        throw std::invalid_argument("native QSA indexer (batch): bad geometry, positions or parameters");
    const float theta_scale = powf(freq_base, -2.0f / ROT);
    const dpct::queue_ptr st = maya::gpuport::q_of(stream);
    const int32_t* mtab = mrope_table();
    if (p0 == 0) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        st->parallel_for<dpct_kernel_name<class append_first_858eee>>(
            sycl::nd_range<3>(sycl::range(1, 1, THREADS),
                              sycl::range(1, 1, THREADS)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                append_first(raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                             mtab);
            });
    }
    // completed blocks: those whose last cell (4b+3) lies in [p0, p0 + n)
    const int64_t first = p0 <= R - 1 ? 0 : (p0 - (R - 1) + R - 1) / R;       // the smallest b with 4b+3 >= p0
    const int64_t hi = p0 + n - 1 >= R - 1 ? (p0 + n - 1 - (R - 1)) / R : -1;   // the largest b with 4b+3 <= p0+n-1
    if (hi >= first)
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        st->parallel_for<dpct_kernel_name<class append_blocks_bef57c>>(
            sycl::nd_range<3>(sycl::range(1, 1, (unsigned)(hi - first + 1)) *
                                  sycl::range(1, 1, THREADS),
                              sycl::range(1, 1, THREADS)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                append_blocks(raw, n, p0, pos_base, gamma, epsilon, b.tail,
                              b.dead, b.pooled, b.block_pos, first, hi,
                              theta_scale, mtab);
            });
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        st->parallel_for<dpct_kernel_name<class append_tail_b346e2>>(
            sycl::nd_range<3>(sycl::range(1, 1, R - 1) * sycl::range(1, 1, D),
                              sycl::range(1, 1, D)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                append_tail(raw, n, p0, b.tail);
            });
    }
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const auto error = 0;
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
    /*
    DPCT1001: The statement could not be removed.
    */
    /*
    DPCT1000: Error handling if-stmt was detected but could not be
    rewritten.
    */
    if (error !=
        0) throw std::runtime_error("SYCL error (its message is on stderr above)");
}
} // namespace maya::kernels
