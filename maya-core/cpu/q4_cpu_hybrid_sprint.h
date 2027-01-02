// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4_cpu_hybrid_sprint.h - Standalone CPU AVX2 / AVX-512 hybrid-lane speed kernels
// and GB/s ceiling microbenchmark for CpuRamExpertLane:
//   1. iq2v / iq1v fast vpmovqd-equivalent AVX2 / AVX-512 sign-bit packing & unpacking
//      (bit-identical to scalar reference, subnormal-safe, unaligned-tail-safe).
//   2. Prefetched multi-row (T = 1..8, tiled for T > 8) batched CPU expert GEMV/GEMM
//      kernels across FITQ, Q4_K, Q6_K, MXFP4, Q8_0, and IQ2/IQ1 (IQ2_XXS, IQ2_XS,
//      IQ2_S, IQ1_S, IQ1_M) using MSVC-safe prefetch_t2 and AVX-512 vpmovqd paths.
//   3. Host DRAM memcpy ceiling vs effective GB/s per quant format JSON benchmark runner.
#pragma once

#include "q4_cpu.h"
#include "q4_fitq.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#endif

namespace q4 {

class thread_pool;

namespace cpu {

// ISA selector for hybrid-sprint kernels (Auto picks the best runtime ISA from q4::cpu::features()).
enum class SprintIsa : uint8_t {
    Auto   = 0,
    Scalar = 1,
    Avx2   = 2,
    Avx512 = 3,
};

// Cross-platform MSVC-safe non-temporal / L2-L3 prefetch hint (T2 locality).
inline void prefetch_t2(const void * ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 1);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(reinterpret_cast<const char *>(ptr), _MM_HINT_T2);
#else
    (void) ptr;
#endif
}

// Resolves the actual ISA that will execute on this host for the requested level.
SprintIsa    resolve_sprint_isa(SprintIsa requested = SprintIsa::Auto) noexcept;
const char * sprint_isa_name(SprintIsa isa) noexcept;

// ===============================================================================================================
// 1. iq2v / iq1v fast vpmovqd-equivalent sign-bit packing & unpacking
//
// Bit-for-bit identical between scalar, AVX2, and AVX-512 for all IEEE-754 inputs
// (including subnormals such as 1e-40f, -0.0f, +0.0f), unaligned pointers, and arbitrary tails.

// iq2v: 1 sign bit per element in packed_signs[i >> 3] bit (i & 7).
//   - If mag_in != nullptr: dst[i] has its IEEE-754 sign bit XORed with (bit << 31).
//   - If mag_in == nullptr: dst[i] = bit ? -1.0f : +1.0f.
void iq2v_unpack_signs_scalar(const uint8_t * packed_signs, const float * mag_in, float * dst, size_t n);
void iq2v_unpack_signs_simd(const uint8_t * packed_signs, const float * mag_in, float * dst, size_t n,
                            SprintIsa isa = SprintIsa::Auto);

// iq2v sign packing: extracts the IEEE-754 sign bit of each src[i] (including -0.0f and negative subnormals)
// into packed_signs[0 .. (n + 7) / 8 - 1]; unused trailing bits in the last byte are zeroed.
void iq2v_pack_signs_scalar(const float * src, uint8_t * packed_signs, size_t n);
void iq2v_pack_signs_simd(const float * src, uint8_t * packed_signs, size_t n, SprintIsa isa = SprintIsa::Auto);

// iq2v int8 sign application: dst_i8[i] = bit ? -int8_t(mag_u8[i]) : int8_t(mag_u8[i]) (for mag_u8[i] <= 127).
void iq2v_unpack_signs_i8_scalar(const uint8_t * packed_signs, const uint8_t * mag_u8, int8_t * dst_i8, size_t n);
void iq2v_unpack_signs_i8_simd(const uint8_t * packed_signs, const uint8_t * mag_u8, int8_t * dst_i8, size_t n,
                               SprintIsa isa = SprintIsa::Auto);

// iq1v: 1 octet delta-sign bit per 8 elements (g = i >> 3; bit = (packed_octet_signs[g >> 3] >> (g & 7)) & 1).
//   - If src != nullptr: dst[i] has its IEEE-754 sign bit XORed with (bit << 31).
//   - If src == nullptr: dst[i] = bit ? -1.0f : +1.0f.
void iq1v_unpack_signs_scalar(const uint8_t * packed_octet_signs, const float * src, float * dst, size_t n);
void iq1v_unpack_signs_simd(const uint8_t * packed_octet_signs, const float * src, float * dst, size_t n,
                            SprintIsa isa = SprintIsa::Auto);

// iq1v octet sign packing: extracts the IEEE-754 sign bit of octet leader src[8 * g] into packed_octet_signs;
// unused trailing bits in the last byte are zeroed.
void iq1v_pack_signs_scalar(const float * src, uint8_t * packed_octet_signs, size_t n);
void iq1v_pack_signs_simd(const float * src, uint8_t * packed_octet_signs, size_t n,
                          SprintIsa isa = SprintIsa::Auto);

// iq1v int8 delta reconstruction: dst_i8[i] = 8 * ternary_grid[i] + (octet_bit ? -1 : +1),
// where ternary_grid[i] in {-1, 0, +1}.
void iq1v_unpack_delta_i8_scalar(const uint8_t * packed_octet_signs, const int8_t * ternary_grid, int8_t * dst_i8,
                                 size_t n);
void iq1v_unpack_delta_i8_simd(const uint8_t * packed_octet_signs, const int8_t * ternary_grid, int8_t * dst_i8,
                               size_t n, SprintIsa isa = SprintIsa::Auto);

// ===============================================================================================================
// 2. Prefetched multi-row (T = 1..8, tiled for T > 8) batched CPU expert GEMV/GEMM kernels
//
// Computes y[t * ys + r] = dot(row r of W, x[t * xs .. t * xs + n_in - 1]) for t in [0, T), r in [0, n_out).
// Weight rows are decoded once across up to 8 tokens simultaneously with prefetch_t2 lookahead.
// Scalar, AVX2, and AVX-512 paths are bit-for-bit identical and safe for subnormal floats, unaligned pointers,
// and odd output rows / strides.

void hybrid_gemm_q4_0(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                      float * y, int64_t ys, thread_pool * pool = nullptr, SprintIsa isa = SprintIsa::Auto);

void hybrid_gemm_q8_0(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                      float * y, int64_t ys, thread_pool * pool = nullptr, SprintIsa isa = SprintIsa::Auto);

void hybrid_gemm_mxfp4(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                       float * y, int64_t ys, thread_pool * pool = nullptr, SprintIsa isa = SprintIsa::Auto);

void hybrid_gemm_q4_k(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                      float * y, int64_t ys, thread_pool * pool = nullptr, SprintIsa isa = SprintIsa::Auto);

void hybrid_gemm_q6_k(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                      float * y, int64_t ys, thread_pool * pool = nullptr, SprintIsa isa = SprintIsa::Auto);

void hybrid_gemm_iq2_xxs(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                         float * y, int64_t ys, thread_pool * pool = nullptr, SprintIsa isa = SprintIsa::Auto,
                         bool fast_vec_acc = false);

void hybrid_gemm_iq2_xs(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                        float * y, int64_t ys, thread_pool * pool = nullptr, SprintIsa isa = SprintIsa::Auto);

void hybrid_gemm_iq2_s(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                       float * y, int64_t ys, thread_pool * pool = nullptr, SprintIsa isa = SprintIsa::Auto,
                       bool fast_vec_acc = false);

void hybrid_gemm_iq3_xxs(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                         float * y, int64_t ys, thread_pool * pool = nullptr, SprintIsa isa = SprintIsa::Auto,
                         bool fast_vec_acc = false);

void hybrid_gemm_iq3_s(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                       float * y, int64_t ys, thread_pool * pool = nullptr, SprintIsa isa = SprintIsa::Auto);

void hybrid_gemm_iq1_s(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                       float * y, int64_t ys, thread_pool * pool = nullptr, SprintIsa isa = SprintIsa::Auto);

void hybrid_gemm_iq1_m(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                       float * y, int64_t ys, thread_pool * pool = nullptr, SprintIsa isa = SprintIsa::Auto);

void hybrid_gemm_iq4_xs(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                        float * y, int64_t ys, thread_pool * pool = nullptr, SprintIsa isa = SprintIsa::Auto);

void hybrid_gemm_fitq(const fitq_matrix_desc & m, const float * x, int64_t xs, int64_t T, float * y, int64_t ys,
                      thread_pool * pool = nullptr, SprintIsa isa = SprintIsa::Auto);

// Unified dispatcher over wmat_view for Q4_0, Q8_0, MXFP4, Q4_K, Q6_K, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S,
// IQ1_S, IQ1_M, and FITQ (T_FITQ with w.fq != nullptr).
void hybrid_gemm(const wmat_view & w, const float * x, int64_t xs, int64_t T, float * y, int64_t ys,
                 thread_pool * pool = nullptr, SprintIsa isa = SprintIsa::Auto, bool fast_vec_acc = false);

// Pre-quantized int8 activation pack (quantize once, read by many row-slice GEMMs).
//
// hybrid_gemm() quantizes x on every call. A caller that splits one matrix (or several matrices with the
// same input) into many row slices can quantize x once with hybrid_pack_activations() and hand the same
// read-only pack to every slice through hybrid_gemm_prepacked(); the result is bit-identical to
// hybrid_gemm(w, x, ...) because activation quantization does not depend on the weight rows.
// A pack may be read concurrently by any number of threads once built.
struct HybridActPack {
    std::vector<int8_t>  q;                // [T, n] int8 activations
    std::vector<float>   d;                // [T, nb] per-block activation scales (exact 0.0f for all-zero blocks)
    std::vector<int16_t> s;                // [T, s_per] per-16 (256-element blocks) or per-block (32) int8 sums
    int64_t              nb    = 0;        // blocks per token
    int64_t              s_per = 0;        // sums per token
    int64_t              n     = 0;        // input width
    int64_t              T     = 0;        // tokens
    int32_t              block = 0;        // 32 or 256 (0 = empty)
    bool                 any_zero_block = false;  // at least one block quantized to an exact zero scale
};

// Activation block size the hybrid kernels use for a weight type: 32 (Q4_0, Q8_0, MXFP4), 256 (Q4_K, Q6_K,
// IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M), or 0 when the type has no shareable pack (FITQ rotates
// its input per matrix, other types are not handled by the hybrid kernels).
int hybrid_act_block_elems(uint32_t type) noexcept;

// Quantizes x[T, n_in] (row stride xs) into ap for `block` (32 or 256). Throws std::invalid_argument on a null
// pointer, a non-positive shape, a stride below n_in, an unsupported block, or n_in not a multiple of block.
void hybrid_pack_activations(int32_t block, const float * x, int64_t xs, int64_t T, int64_t n_in, HybridActPack & ap);

// y[t * ys + r] = dot(row r of w, activations of token t) using a pack built for w: ap.block must equal
// hybrid_act_block_elems(w.type) and ap.n must equal w.n_in. Bit-identical to hybrid_gemm(w, x, ...) for the x the
// pack was built from. Throws std::invalid_argument on a mismatched pack or an unsupported weight type.
void hybrid_gemm_prepacked(const wmat_view & w, const HybridActPack & ap, float * y, int64_t ys,
                           thread_pool * pool = nullptr, SprintIsa isa = SprintIsa::Auto, bool fast_vec_acc = false);

// ===============================================================================================================
// 3. CpuRamExpertLane GB/s ceiling microbenchmark & JSON emitter

struct HybridBenchConfig {
    int64_t   n_in            = 2048;   // input width K (must be positive multiple of 256)
    int64_t   n_out           = 2048;   // output rows N (must be positive multiple of 16)
    int64_t   batch_t         = 1;      // tokens per call (1..8+)
    int       n_threads       = 0;      // 0 = auto (matches CpuRamExpertLane thread budget)
    int       warmup_iters    = 2;
    int       bench_iters     = 6;
    size_t    min_weight_bytes = 64ull * 1024ull * 1024ull;  // cycle across expert slots to exceed L3
    size_t    memcpy_bytes    = 64ull * 1024ull * 1024ull;   // DRAM streaming copy buffer size (src -> dst)
    SprintIsa isa             = SprintIsa::Auto;
};

struct HybridFormatBenchResult {
    std::string format;                  // "Q4_K", "Q6_K", "MXFP4", "Q8_0", "FITQ"
    size_t      weight_bytes          = 0;
    double      elapsed_ms            = 0.0;
    double      effective_gbs         = 0.0;
    double      pct_of_memcpy_ceiling = 0.0;
    double      checksum              = 0.0;
};

struct HybridBenchReport {
    std::string                          isa;
    std::string                          cpu_lane;
    int                                  n_threads             = 1;
    int64_t                              n_in                  = 0;
    int64_t                              n_out                 = 0;
    int64_t                              batch_t               = 1;
    size_t                               memcpy_bytes          = 0;
    double                               dram_memcpy_gbs       = 0.0;  // 2 * bytes / s (STREAM copy traffic)
    double                               dram_copy_payload_gbs = 0.0;  // 1 * bytes / s (payload rate)
    std::vector<HybridFormatBenchResult> formats;
};

HybridBenchReport run_hybrid_lane_bench(const HybridBenchConfig & cfg = {});
std::string       format_hybrid_lane_bench_json(const HybridBenchReport & rep);
std::string       run_hybrid_lane_bench_json(const HybridBenchConfig & cfg = {});

}  // namespace cpu
}  // namespace q4
