// include/strata/hy4flash_gguf/cpu/own_rows.hpp - Strata's own CPU row kernels for the Hy4-Flash GGUF engine.
//
// Clean-room: written from the model's maths, FORMAT-SPEC.md (block layouts) and act_format.hpp (RULE E, the shared
// activation block).  No ggml / llama.cpp code, linked or derived.
//
// What a "row" is here: one weight row (K values, K/256 Q4_K or Q6_K superblocks, or K/32 Q8_0 blocks, read in place in
// their GGUF layout) times one RULE-D activation row (K/32 ActBlocks of 40 bytes, own/act_format.hpp).  The result is
// one float.  Integer sums are exact (int32) in every tier.  The float part is the same fixed sequence of IEEE-754
// binary32 operations in every tier, THE REDUCTION CONTRACT OF THE GPU DECODE KERNELS (own_decode.hpp, own/decode_mv.cu),
// so that a CPU row and a GPU row of the same expert are the same float, bit for bit (which experts run where depends on
// timing; before this contract the two arithmetics differed in the last bits and the model's logits moved with the split):
//   * 32 lane partials, each fed in increasing block order by fused multiply-adds (fmaf, one rounding each);
//   * the lane partials are added by the xor-butterfly 16, 8, 4, 2, 1 (lane i + lane i^s at each step).
// Lane and terms (da = the activation block's d, sa = its s, all float32; every other product is a plain float32 multiply):
//   Q8_0   lane = 2 (b mod 16) + part, part = which 16 of the block's 32 quants;
//          a = fma(float(isum_16), dw * da, a)
//   Q4_K   lane = 8 (sb mod 4) + 4 half + g, g = 64-value group of the superblock sb, half = which 16 of the group's 32 bytes; the lane owns
//          16 values of each of the group's sub-blocks 2g and 2g+1 (isum0, isum1 = exact dots of those 16 products); the half-0 lane
//          applies the minimum terms, the half-1 lane the same fmas with a zero minimum;
//          a = fma(isum0, (d sc_2g) da_2g, a);  a = fma(-(dmin m_2g), sa_2g, a);  a = fma(isum1, (d sc_2g+1) da_2g+1, a);  a = fma(-(dmin m_2g+1), sa_2g+1, a)
//   Q6_K   lane = 16 (sb mod 2) + 8 n + u, n = the 128-half, u = 0..7 owns values 4u..4u+3 of each of the four 32-runs p of that half;
//          per run p in order: a = fma(float(sc * isum_4), d * da, a), sc = the scale of the 16-run the lane's values lie in
// So a token's row is bit for bit the same alone, in a window of any width, in any job order, on any worker, in every
// tier (scalar, AVX2, AVX-512 VNNI) of the same build, and as the GPU decode kernels' row.
//
// The activation quantiser is RULE E exactly; the vector tiers equal the scalar one bit for bit.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::cpu::own_rows {

/// GGUF type ids of the weight formats the Hy4 experts use.
inline constexpr int kTypeQ8_0 = 8, kTypeQ4_K = 12, kTypeQ6_K = 14;
/// Tokens (activation rows) one kernel call shares a weight row between; more are handled in chunks of this many.
inline constexpr int kMaxTokens = 8;

bool type_supported(int type);
/// Values per block / bytes per block / bytes of a row of `k` values (0 for an unsupported type).
int block_elems(int type);
std::size_t block_bytes(int type);
std::size_t row_bytes(int type, std::int64_t k);

enum class Tier { Scalar = 0, Avx2 = 1, Vnni = 2 };

/// out[t][r] = (weight row r) . (activation row act[t]) for r in [r0, r1), t in [0, nt).  `w` is the first row of the
/// matrix, row r starts at w + r * row_bytes.  `k` is a multiple of 256 (Q4_K, Q6_K) or 32 (Q8_0).  `act[t]` points at
/// k/32 ActBlocks.  Any `nt` >= 1.
using DotRowsFn = void (*)(const std::uint8_t* w, std::size_t row_bytes, std::int64_t k, const void* const* act, int nt,
                           int r0, int r1, float* const* out);
/// Rule E: k floats (a multiple of 32) -> k/32 ActBlocks at `out`.
using QuantFn = void (*)(const float* x, std::int64_t k, void* out);

struct Kernels {
    Tier tier;
    const char* name;
    QuantFn quant;
    DotRowsFn q4k, q6k, q8_0;
    DotRowsFn for_type(int type) const { return type == kTypeQ4_K ? q4k : type == kTypeQ6_K ? q6k : q8_0; }
};

/// Whether this CPU (and OS) can run the tier and this build contains it.
bool available(Tier tier);
/// The exact tier; throws std::runtime_error when it is not available.
const Kernels& kernels(Tier tier);
/// The fastest available tier, or the one STRATA_HY4_FLASH_CPU_TIER names (scalar | avx2 | vnni) when it is available.
const Kernels& best();

/// binary16 -> binary32, exact (subnormals included).
float half_to_float(std::uint16_t h);

// Tier entry points (own_rows.cpp, own_rows_avx2.cpp, own_rows_vnni.cpp); tests may call them directly.
const Kernels& scalar_kernels();
#if defined(STRATA_OWN_ROWS_X86)   // set by cmake/hy4_flash_gguf.cmake for x86-64 builds
const Kernels& avx2_kernels();
const Kernels& vnni_kernels();
#endif

}  // namespace strata::hy4_flash::cpu::own_rows
