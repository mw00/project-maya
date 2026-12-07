// Project Maya - qwen4moe
//
// The kernel interface of the CPU lane: what an ISA file (q4_cpu_avx2.cpp, q4_cpu_avx512.cpp) implements and how it
// registers it. The public API is q4_cpu.h; docs/qwen4moe/CPU_LANE.md has the design.
//
// This header is included by files compiled with ISA flags (-mavx2, -mavx512f, /arch:AVX512 ...). Such a file may be
// entered only after the dispatcher has checked the CPU, so everything in it must stay private to it:
//   - no standard-library containers, strings, streams or algorithms (their template instances are shared between
//     files, and the linker could keep the copy compiled with AVX-512 for code that runs on any CPU);
//   - every function static (or in an anonymous namespace), every inline helper `static inline`, no global object
//     with a constructor; the one external symbol is the file's register_* function;
//   - <immintrin.h>, <cstdint>, <cstddef>, <cstring>, this header and third_party/ggml/ggml-common.h (block layouts
//     and IQ tables; its tables are static) are all it needs.
// This header follows the same rules: constants, static inline functions and trivial aggregates only (no default member
// initializers, no member functions: a class's implicit constructor or inline member is one function for the whole
// program, and the copy compiled with -mavx512f could be the one the linker keeps). Value-initialise them: `act_row r{};`.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace q4 {
namespace cpu {

// ---------------------------------------------------------------------------------------------------------------
// Weight types: the ggml type ids of q4_gguf.h (T_*), repeated here so that the kernel files need no other header.
// q4_cpu.cpp checks every value against q4_gguf.h at compile time.

namespace wt {
constexpr uint32_t F32 = 0, F16 = 1, Q5_1 = 7, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ2_XXS = 16, IQ2_XS = 17,
                   IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29, BF16 = 30;
constexpr uint32_t COUNT = 44;  // table slots: every ggml type id (q4_gguf.h T_COUNT)
}  // namespace wt

// ---------------------------------------------------------------------------------------------------------------
// Activation formats: what a weight type's kernels multiply the weights with.

enum class act_format : uint8_t {
    none   = 0,  // the type has no lane kernel (the dispatcher runs the scalar path)
    f32    = 1,  // F32, F16, BF16: the FP32 activations themselves
    q8_32  = 2,  // Q8_0, Q5_1, IQ4_NL: blocks of 32 int8 values, an FP32 scale and the int16 sum of each block
    q8_256 = 3,  // K and IQ types: blocks of 256 int8 values, an FP32 scale per block, int16 sums of each 16 values
};
constexpr int k_act_formats = 4;

// Quantized activation blocks (q8_32 and q8_256), the same in every lane, byte for byte. For each block of B values
// (B = 32 or 256):
//   - a value that is not finite (NaN, +-Inf): d = NaN, every q = 0, the sums 0 (the dot products become NaN);
//   - amax = max |x|; amax below k_act_tiny (or 0): d = 0, every q = 0 (a block that small reads as zero);
//   - otherwise d = amax / 127 and q = x * (127 / amax) rounded to the nearest integer, ties to even (|q| <= 127),
//     both computed in FP32 exactly as written: d = amax / 127.0f; id = 127.0f / amax; q = rint(x * id);
//   - q8_32: s[b] = the sum of the 32 q of block b. q8_256: s[g] = the sum of the 16 q of group g (16 per block).
// The value a block stands for is d * q; the rounding error is at most d / 2 per value (and |x| < k_act_tiny for a
// block read as zero).
constexpr int64_t k_act_block_32  = 32;
constexpr int64_t k_act_block_256 = 256;
constexpr float   k_act_tiny      = 1e-30f;

// One activation row in its format, a view (act_rows in q4_cpu.h owns the memory). Rows of q8_* formats start at a
// 64-byte boundary; f32 rows are the caller's floats, at any alignment.
struct act_row {
    const float *   x;  // f32: the n values
    const int8_t *  q;  // q8_*: the n quantized values
    const float *   d;  // q8_*: the scale of each block (n / 32 or n / 256 of them)
    const int16_t * s;  // q8_32: n / 32 block sums; q8_256: n / 16 sums of 16 values
};

// ---------------------------------------------------------------------------------------------------------------
// Kernels
//
// THE ARITHMETIC every lane performs, so that all lanes give the same bits (tests/qwen4moe/test_cpu_lane.cpp):
//
// F32, F16, BF16 rows: the reference's FP32 dot product (k_reduce8 below) of the row's values (k_fp16, k_bf16) with
// the FP32 activations.
//
// Quantized rows: each value of a weight block is an integer w times an integer multiplier mul of its group, times the
// block's factor fd (minus fm * min for the types with mins):
//   type     w (int8)                                  mul (int)               fd             fm
//   Q8_0     q                                         1                       d              -
//   Q5_1     q (0..31)                                 1                       d              m      (added)
//   IQ4_NL   kvalues_iq4nl[nibble]                     1                       d              -
//   Q4_K     q (0..15)                                 6-bit sc, per 32        d              dmin   (subtracted)
//   Q5_K     q (0..31)                                 6-bit sc, per 32        d              dmin   (subtracted)
//   Q6_K     q - 32                                    scales[g] (int8), 16    d              -
//   IQ4_XS   kvalues_iq4nl[nibble]                     ls - 32, per 32         d              -
//   IQ3_XXS  grid byte * sign                          2 s + 1, per 32         d * 0.25f      -
//   IQ3_S    grid byte * sign                          2 s + 1, per 32         d              -
//   IQ2_XXS  grid byte * sign                          2 s + 1, per 32         d * 0.125f     -
//   IQ2_XS   grid byte * sign                          2 s + 1, per 16         d * 0.125f     -
//   IQ2_S    grid byte * sign                          2 s + 1, per 16         d * 0.125f     -
//   IQ1_S    8 * grid value + (delta < 0 ? -1 : 1)     2 s + 1, per 32         d * 0.125f     -
//   IQ1_M    8 * grid value + (delta < 0 ? -1 : 1)     2 s + 1, per 16         d * 0.125f     -
// (d, dmin, m: the block's FP16 fields through k_fp16; IQ1_M's d is the FP16 spread over its scale words; s: the
// type's 3- or 4-bit scale field. These are the decoders of q4_quant.cpp with the fractions folded into integers:
// (0.5 + s) / 2 = (2 s + 1) / 4, (0.5 + s) / 4 = (2 s + 1) / 8, grid +- 1/8 = (8 grid +- 1) / 8; the products by
// 0.25f and 0.125f are exact.) For block b of the row, with dx the scale of the activation block it meets, q the
// activation values and s the activation sums:
//   isum = sum over its values of mul * w * q                     (int32, exact: |isum| < 2^28)
//   r_b  = (fd * dx) * (float) isum                               (no mins)
//   r_b  = (fd * dx) * (float) isum + (fm * dx) * (float) s[b]    (Q5_1)
//   r_b  = (fd * dx) * (float) isum - (fm * dx) * (float) msum    (Q4_K, Q5_K; msum = sum_i min_i * (s[2i] + s[2i+1])
//                                                                  over the 8 sub-blocks i of 32 values, int32)
// and the row's result accumulates the blocks in 8 partial sums: acc[b % 8] = acc[b % 8] + r_b (from +0.0f), then
// k_reduce8(acc). Every FP32 operation as written: products and sums in that order, the int32 -> FP32 conversion
// rounding to nearest even, no fused multiply-add (the files are built with -ffp-contract=off; clang and MSVC also
// need the pragmas of q4_cpu.cpp), no reassociation. A 32-value block type therefore maps 8 blocks to the 8 lanes of
// one AVX register of partial sums.

// The dot product of one weight row (n values of the type, in the GGUF layout, any alignment) with one activation row
// in the type's format. n is a whole number of the type's blocks.
using vec_dot_fn = float (*)(const void * w, const act_row & a, int64_t n);

// A tile: y[t * ys + r] = the dot product of weight row r (at w + r * rb) with activation row a[t], for r < nr and
// t < nt. Each result must be bit-identical to the same lane's vec_dot of that row and activation: the same integer
// sums and the same FP32 operations in the same order, only interleaved across rows and tokens to read each weight
// block once per tile.
using gemm_fn = void (*)(const void * w, size_t rb, int64_t nr, const act_row * a, int64_t nt, int64_t n, float * y,
                         int64_t ys);

// An activation quantizer: n values (a whole number of blocks) into q (n int8), d (one per block) and s (q8_32: one per
// block; q8_256: one per 16 values). Must give exactly the bytes the generic quantizer gives (see act_format).
using quant_fn = void (*)(const float * x, int64_t n, int8_t * q, float * d, int16_t * s);

// One 16x16 unsigned-byte FITQ weight tile accumulated into acc[t * 16 + r] += sum_{i<16} q[r*16 + i] * x[t*xs + i].
using fitq_tile16_fn = void (*)(const uint8_t * q256, const float * x, int64_t xs, int64_t T, float * acc16);

// One 128-row slab (or 64-row half-slab when row_half is 0 or 1; -1 for both halves) of a repacked FITQ IMMA weight
// matrix [K/64][W/4][32 lanes][4 u32] multiplied by T quantized int8 rotated input rows xq[T][K], producing raw int32
// sums acc_out[t * 128 + r] (for the requested rows r).
// Caller guarantees |xq| <= 127 for codes 3/4 and |xq| <= 63 for codes -1, 0, 1, 2, 5, 6 (preventing int16 saturation).
using fitq_imma_slab_fn = void (*)(const uint32_t * slab, int code, int K, const int8_t * xq, int T, int32_t * acc_out,
                                   int row_half);

// Rotate + symmetric-int8 quantize one FITQ input row of length K (optional in_perm/in_signs, FWHT block rot_in).
using fitq_rot_quant_fn = void (*)(const float * src, const uint32_t * in_signs, const int32_t * in_perm, int64_t K,
                                   int64_t rot_in, float * tmp, int8_t * q127, int32_t * sum127, int8_t * q63,
                                   int32_t * sum63, float * amax_out);

// Fused SwiGLU(gate, up) + rotate + symmetric-int8 quantize for one FITQ MoE down-projection input row of length K.
using fitq_swiglu_rot_quant_fn = void (*)(const float * gate, const float * up, const uint32_t * in_signs,
                                          const int32_t * in_perm, int64_t K, int64_t rot_in, float * tmp,
                                          int8_t * q127, int32_t * sum127, int8_t * q63, int32_t * sum63,
                                          float * amax_out);

// Dequantize + output FWHT + output sign-flip for one 128-row FITQ IMMA slab across T_s slots.
using fitq_imma_finish_fn = void (*)(const int32_t * acc, const uint16_t * s_row, const uint32_t * out_signs,
                                     int64_t sr0, int64_t rot_out, float centre, float u_inv, int32_t T_s,
                                     const float * xamax, const int32_t * xsum, float * dst, int64_t dst_stride);

struct type_kernels {
    vec_dot_fn dot;
    gemm_fn    gemm;  // optional; without it the dispatcher calls dot for each (row, token)
};

// A lane's kernels. An ISA file sets the entries it implements; the dispatcher starts from the generic table and
// replaces a type's {dot, gemm} pair only when the ISA file set its dot (a gemm alone is ignored, so a type never
// mixes one lane's dot with another lane's gemm). quant[] entries replace the generic quantizers.
struct kernel_table {
    type_kernels             type[wt::COUNT];
    quant_fn                 quant[k_act_formats];
    fitq_tile16_fn           fitq_tile16;
    fitq_imma_slab_fn        fitq_imma_slab;
    fitq_rot_quant_fn        fitq_rot_quant;
    fitq_swiglu_rot_quant_fn fitq_swiglu_rot_quant;
    fitq_imma_finish_fn      fitq_imma_finish;
};

// ---------------------------------------------------------------------------------------------------------------
// CPU features (filled by the dispatcher from CPUID and XGETBV; all false off x86)

struct cpu_features {
    bool x86;
    // instruction sets the CPU reports (cleared when the OS does not save their registers)
    bool sse41, avx, avx2, fma, f16c, bmi2;
    bool avx512f, avx512bw, avx512vl, avx512dq;
    bool avx512vnni, avx512bf16, avxvnni;
    // register state the OS saves on a context switch (XCR0): without it the instructions fault
    bool os_avx;     // XMM and YMM state (bits 1, 2)
    bool os_avx512;  // opmask, ZMM_Hi256 and Hi16_ZMM state (bits 5, 6, 7)
};

// the lanes this CPU and OS can run
static inline bool runs_avx2(const cpu_features & f) {
    return f.x86 && f.os_avx && f.avx && f.avx2 && f.fma && f.f16c;
}
static inline bool runs_avx512(const cpu_features & f) {
    return runs_avx2(f) && f.os_avx512 && f.avx512f && f.avx512bw && f.avx512vl && f.avx512dq;
}

// ---------------------------------------------------------------------------------------------------------------
// Registration. Each ISA file defines its function (a stub when it implements nothing yet); the dispatcher calls it
// once, on a CPU that runs the lane, with an empty table `t`. It sets the entries it implements (a kernel that needs an
// extension beyond the lane's base set, such as AVX512-VNNI, only when `f` reports it) and writes the extensions its
// registered kernels use ("vnni", or "") into extras (at most extras_size bytes with the 0).

void register_avx2(kernel_table & t, const cpu_features & f, char * extras, size_t extras_size);
void register_avx512(kernel_table & t, const cpu_features & f, char * extras, size_t extras_size);

// ---------------------------------------------------------------------------------------------------------------
// Helpers for the kernel files (static inline: each file gets its own copy, compiled with its own flags)

// little-endian fields of a block, at any alignment
static inline uint16_t k_le16(const uint8_t * p) { return (uint16_t) (p[0] | (p[1] << 8)); }
static inline uint32_t k_le32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

// FP16 -> FP32, bit-identical to q4_quant's fp16_to_fp32 (a NaN keeps its payload and is made quiet), and to the
// F16C conversion (vcvtph2ps) for every input.
static inline float k_fp16(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t em   = h & 0x7FFFu;
    uint32_t       bits;
    if (em >= 0x7C00u) {
        const uint32_t m = em & 0x3FFu;
        bits             = sign | 0x7F800000u | (m << 13) | (m ? 0x00400000u : 0u);
    } else if (em < 0x0400u) {
        // zero or subnormal: m * 2^-24, exact
        const float v = (float) em * 5.9604644775390625e-8f;
        std::memcpy(&bits, &v, 4);
        bits |= sign;
    } else {
        bits = sign | ((em + (112u << 10)) << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// BF16 -> FP32 (exact)
static inline float k_bf16(uint16_t h) {
    const uint32_t bits = (uint32_t) h << 16;
    float          f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline float k_fp16_at(const uint8_t * p) { return k_fp16(k_le16(p)); }

// The reference's FP32 dot product (q4_ref.cpp dot(), also every lane's F32/F16/BF16 rule): eight partial sums, lane k
// takes the products k, k + 8, k + 16, ... (multiply, then add), reduced ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 +
// s7)), then the n % 8 tail products added in order. A SIMD kernel matches it by keeping one 8-float accumulator per
// (row, token) pair and never fusing the multiply and the add.
static inline float k_reduce8(const float * acc) {
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
}

}  // namespace cpu
}  // namespace q4
