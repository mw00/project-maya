// The Intel build's products for the GLM engine's batched prompt path.  The engine multiplies a chunk's experts by
// quantized tile products where a build has them (include/maya/prefill/moe_mmq.hpp) and, for a matrix those do not
// cover, by its FP16 route: the expert's matrix dequantized to FP16 on the card, then one FP16 product over the rows
// the chunk routed to that expert (src/core/glm_prefill.cu, expert_f16).  An Intel build has no tile products, so
// every expert matrix takes the FP16 route: the product is the compat layer's cublasGemmEx - oneMKL's FP16 product
// where the build found oneMKL, Maya's own product kernels otherwise.  These are the entry points of moe_mmq.hpp
// that src/prefill/prefill.cpp's own "not built" set leaves out.  Compiled only by the Intel targets (CMakeLists.txt,
// MAYA_ENABLE_SYCL).  Since the 8-bit tile products (sycl_glm_prompt_q8.cpp) this FP16 route is taken by the matrices
// those do not cover, and by every matrix with MAYA_GLM_INTEL_MMQ=0.
//
// The dequantizer.  A chunk dequantizes nearly every expert of the model once (two matrices each, 50 MB of FP16
// together), so it has to write at the card's memory speed.  The engine's own kernel (iq_kernels.cu,
// dequant_flat_kernel) is shaped for a CUDA block: 32 threads a block of 256 values, a thread 8 values, each
// converted to FP16 and stored by itself - on an Arc card that is eight 16-bit stores a work item and a third of
// the memory speed.  The kernels below write the SAME bits another way:
//  - a work item = one group of 8 values = two 64-bit stores, neighbouring items writing neighbouring words (the
//    card's lanes are neighbouring items: their stores land side by side);
//  - the block's scale and the sub-block's bits read as 16-bit numbers (the blocks start at even addresses);
//  - no branch and no conversion a value: an IQ1_S sub-block has three values (its grid entries are 0, 1 or 2 above
//    the delta), an IQ2 group three magnitudes (8, 25, 43) and a sign - the three are converted once with the compat
//    layer's own float-to-FP16 rule (maya_sycl_f2h_bits) from the engine kernel's own float expressions, a value
//    is then picked by its bits.  dequant_tables_ok() checks those two facts about the grids before the first use.
// Types without a form here (and a blob at an odd address) go to the engine's kernel.  MAYA_SYCL_GLM_DEQUANT=0:
// the engine's kernel for every type (A/B and the bit comparison).  Q5_K has a form here because the engine's kernel
// has none (iq_supported() is the i-quant set): one of GLM Maya-L's down types, without which a Maya-L prompt runs a
// token at a time.  It runs whatever MAYA_SYCL_GLM_DEQUANT says.
//
// NOT here: an expert's FP16 form kept across the chunks of one prompt.  A chunk of ~300 tokens and more routes
// nearly every expert of the model exactly once, so an expert's next use is a whole chunk later - and the FP16
// forms of the experts between two uses are ~600 GB.  Nothing to keep within any memory bound.
#include "maya/prefill/moe_mmq.hpp"

#include "maya/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <cstdint>
#include <cstdlib>

namespace maya::prefill::mmq {

void pool_slab(int, void*, size_t) {}
bool glu_supported(int, int64_t) { return false; }
void Context::run_glu(const Product&, float, void*) {}
// (the 8-bit tile products and the rest of the set: src/platform/sycl_glm_prompt_q8.cpp)

namespace {

// three FP16 values to pick from by two bits: v0, v0 ^ v1, and the third's difference (see the two luts)
struct Pick3 {
    uint32_t h0, d1, d2;
};
// IQ1_S: the sub-block's values for grid entries 0, 1, 2 - the engine kernel's d * (q + delta)
inline Pick3 iq1s_pick3(float dh, uint32_t qh) {
    const float delta = qh & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA;
    const float d = dh * (2 * ((qh >> 12) & 7) + 1);
    const uint32_t h0 = maya_sycl_f2h_bits(d * (0 + delta)), h1 = maya_sycl_f2h_bits(d * (1 + delta)),
                   h2 = maya_sycl_f2h_bits(d * (2 + delta));
    return {h0, h0 ^ h1, h0 ^ h2};   // entry 1: bit 0, entry 2: bit 1
}
// two values (grid entries in bits 0-3 and 8-11 of n) as one word of two FP16
inline uint32_t iq1s_two(const Pick3& L, uint32_t n) {
    const uint32_t a = L.h0 ^ (L.d1 & (0u - (n & 1u))) ^ (L.d2 & (0u - ((n >> 1) & 1u)));
    const uint32_t b = L.h0 ^ (L.d1 & (0u - ((n >> 8) & 1u))) ^ (L.d2 & (0u - ((n >> 9) & 1u)));
    return a | (b << 16);
}
// IQ2: a group's magnitudes d * 8, d * 25, d * 43 (the engine kernel's d * grid * sign with sign 1)
inline Pick3 iq2_pick3(float d) {
    const uint32_t h0 = maya_sycl_f2h_bits(d * 8 * 1.f), h1 = maya_sycl_f2h_bits(d * 25 * 1.f),
                   h2 = maya_sycl_f2h_bits(d * 43 * 1.f);
    return {h0, h0 ^ h1, h1 ^ h2};   // 8: neither bit, 25: bit 0, 43: bits 0 and 1
}
// four values: 4 grid bytes, 4 sign bits (a set bit: the value times -1 = its sign bit turned)
inline uint64_t iq2_four(const Pick3& L, uint32_t g, uint32_t sg) {
    uint64_t o = 0;
    for (int j = 0; j < 4; ++j) {
        const uint32_t v = g >> (8 * j);
        const uint32_t h = L.h0 ^ (L.d1 & (0u - (v & 1u))) ^ (L.d2 & (0u - ((v >> 1) & 1u))) ^ (((sg >> j) & 1u) << 15);
        o |= (uint64_t) h << (16 * j);
    }
    return o;
}
inline float half_bits_float(uint16_t h) { return (float) __builtin_bit_cast(_Float16, h); }

// what the picks above rely on: every IQ1_S grid entry is 0, 1 or 2, every IQ2_XXS / IQ2_S grid byte 8, 25 or 43
bool dequant_tables_ok() {
    static const bool ok = [] {
        for (unsigned i = 0; i < 2048; ++i)
            for (int k = 0; k < 8; ++k)
                if (((iq1s_grid_gpu[i] >> (4 * k)) & 15u) > 2u) return false;
        for (unsigned i = 0; i < 256 + 1024; ++i) {
            const uint64_t g = i < 256 ? iq2xxs_grid[i] : iq2s_grid[i - 256];
            for (int k = 0; k < 8; ++k) {
                const unsigned v = (unsigned) (g >> (8 * k)) & 255u;
                if (v != 8 && v != 25 && v != 43) return false;
            }
        }
        const char* e = std::getenv("MAYA_SYCL_GLM_DEQUANT");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return ok;
}

// one launch over n / 8 groups, counted by MAYA_SYCL_PROF as the compat layer's launches are
template <class F>
void launch_groups(const char* name, void* stream, int64_t n, F f) {
    sycl::queue& q = maya::sycl_compat::queue_of((cudaStream_t) stream);
    maya::sycl_compat::Prof& P = maya::sycl_compat::prof();
    if (!P.mode) {
        q.parallel_for(sycl::range<1>((size_t) (n / 8)), f);
        return;
    }
    const double t0 = maya::sycl_compat::Prof::now();
    q.parallel_for(sycl::range<1>((size_t) (n / 8)), f);
    const double t1 = maya::sycl_compat::Prof::now();
    if (P.mode >= 2) q.wait();
    P.add(name, t1 - t0, maya::sycl_compat::Prof::now() - t1, (unsigned long long) n * 2);
}

// Q4_K and Q5_K: sub-block j's 6-bit scale and min out of the block's 12 bytes
inline void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// IQ1_S (50 bytes a block: scale, 32 grid bytes, 8 sub-block words)
void iq1_s_f16(const uint8_t* src, uint16_t* dst, int64_t n, void* stream) {
    launch_groups("glm_dequant_f16 iq1_s", stream, n, [=](sycl::id<1> i) {
        const size_t b = i[0] >> 5;
        const uint32_t w = (uint32_t) (i[0] & 31), ib = w >> 2, il = w & 3;
        const uint8_t* blk = src + b * sizeof(block_iq1_s);
        const uint16_t* b16 = (const uint16_t*) blk;
        const uint32_t qh = b16[17 + ib];
        const Pick3 L = iq1s_pick3(half_bits_float(b16[0]), qh);
        const uint32_t g = iq1s_grid_gpu[blk[2 + 4 * ib + il] | (((qh >> 3 * il) & 7) << 8)];
        uint64_t* y = (uint64_t*) dst + 2 * i[0];
        y[0] = (uint64_t) iq1s_two(L, g) | ((uint64_t) iq1s_two(L, g >> 16) << 32);
        y[1] = (uint64_t) iq1s_two(L, g >> 4) | ((uint64_t) iq1s_two(L, g >> 20) << 32);
    });
}
// IQ2_XXS (66 bytes: scale, 8 sub-blocks of 4 grid bytes + a word of 4 x 7 sign bits and the sub-block's scale)
void iq2_xxs_f16(const uint8_t* src, uint16_t* dst, int64_t n, void* stream) {
    launch_groups("glm_dequant_f16 iq2_xxs", stream, n, [=](sycl::id<1> i) {
        const size_t b = i[0] >> 5;
        const uint32_t w = (uint32_t) (i[0] & 31), ib = w >> 2, il = w & 3;
        const uint16_t* b16 = (const uint16_t*) (src + b * sizeof(block_iq2_xxs));
        const uint16_t* q2 = b16 + 1 + 4 * ib;
        const uint32_t aux32 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
        const uint64_t grid = iq2xxs_grid[(q2[il >> 1] >> (8 * (il & 1))) & 255u];
        const float d = half_bits_float(b16[0]) * (0.5f + (aux32 >> 28)) * 0.25f;
        const uint32_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
        const Pick3 L = iq2_pick3(d);
        uint64_t* y = (uint64_t*) dst + 2 * i[0];
        y[0] = iq2_four(L, (uint32_t) grid, signs);
        y[1] = iq2_four(L, (uint32_t) (grid >> 32), signs >> 4);
    });
}
// IQ2_S (82 bytes: scale, 32 grid bytes, 32 sign bytes, 8 bytes of high grid bits, 8 bytes of two scales)
void iq2_s_f16(const uint8_t* src, uint16_t* dst, int64_t n, void* stream) {
    launch_groups("glm_dequant_f16 iq2_s", stream, n, [=](sycl::id<1> i) {
        const size_t b = i[0] >> 5;
        const uint32_t w = (uint32_t) (i[0] & 31), ib = w >> 2, il = w & 3;
        const uint8_t* blk = src + b * sizeof(block_iq2_s);
        const uint64_t grid = iq2s_grid[blk[2 + 4 * ib + il] | (((uint32_t) blk[66 + ib] << (8 - 2 * il)) & 0x300)];
        const float dh = half_bits_float(*(const uint16_t*) blk);
        const float d = dh * (0.5f + ((blk[74 + ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
        const uint32_t signs = blk[34 + 4 * ib + il];
        const Pick3 L = iq2_pick3(d);
        uint64_t* y = (uint64_t*) dst + 2 * i[0];
        y[0] = iq2_four(L, (uint32_t) grid, signs);
        y[1] = iq2_four(L, (uint32_t) (grid >> 32), signs >> 4);
    });
}
// Q5_K (176 bytes a block: scale and min, 8 sub-blocks of a 6-bit scale and min, 32 bytes of the fifth bits, the
// nibbles - 32 bytes for each 64 values: the low nibbles of the first 32, the high nibbles of the next 32): the
// engine's own arithmetic (dequant_bf16.cu for the dense weights, the artifact's dequantize_q5_K) - (d * scale) * the
// value - dmin * min, rounded to FP16 once.  Bytes only: a block may stand at any address
void q5_k_f16(const uint8_t* src, uint16_t* dst, int64_t n, void* stream) {
    launch_groups("glm_dequant_f16 q5_k", stream, n, [=](sycl::id<1> i) {
        const size_t b = i[0] >> 5;
        const uint32_t w = (uint32_t) (i[0] & 31), sb = w >> 2, up = sb & 1;   // sb: the sub-block (32 values)
        const uint8_t* blk = src + b * sizeof(block_q5_K);
        int sc, mn;
        scale_min_k4((int) sb, blk + 4, sc, mn);
        const float d1 = half_bits_float((uint16_t) (blk[0] | (blk[1] << 8))) * (float) sc,
                    m1 = half_bits_float((uint16_t) (blk[2] | (blk[3] << 8))) * (float) mn;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48 + 32 * (sb >> 1);
        uint64_t lo = 0, hi = 0;   // the group's first four values, then its last four
        for (int t = 0; t < 8; ++t) {
            const int l = 8 * (w & 3) + t;
            const uint32_t nib = up ? (ql[l] >> 4) : (ql[l] & 0xF);
            const uint32_t v = nib + (((qh[l] >> sb) & 1u) << 4);
            const uint64_t h = maya_sycl_f2h_bits(d1 * (float) v - m1);
            if (t < 4) lo |= h << (16 * t);
            else hi |= h << (16 * (t - 4));
        }
        uint64_t* y = (uint64_t*) dst + 2 * i[0];
        y[0] = lo;
        y[1] = hi;
    });
}

}  // namespace

// the i-quants the engine's own dequantizer writes as FP16 (whole blocks of 256 values), and Q5_K (q5_k_f16)
bool to_f16_supported(int ggml_type) { return maya::kernels::iq_supported(ggml_type) || ggml_type == 13; }
bool to_f16(int ggml_type, const void* w, uint16_t* dst, int64_t n, void* stream) {
    if (!to_f16_supported(ggml_type) || n <= 0 || n % 256 != 0) return false;
    static_assert(sizeof(block_iq1_s) == 50 && sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_s) == 82 &&
                  sizeof(block_q5_K) == 176);
    if (ggml_type == 13) {
        q5_k_f16((const uint8_t*) w, dst, n, stream);
        return true;
    }
    if (((uintptr_t) w & 1) == 0 && ((uintptr_t) dst & 7) == 0 && dequant_tables_ok()) {
        switch (ggml_type) {
            case 19: iq1_s_f16((const uint8_t*) w, dst, n, stream); return true;
            case 16: iq2_xxs_f16((const uint8_t*) w, dst, n, stream); return true;
            case 22: iq2_s_f16((const uint8_t*) w, dst, n, stream); return true;
            default: break;
        }
    }
    maya::kernels::iq_dequant_f16(ggml_type, w, n, dst, stream);
    return true;
}

}  // namespace maya::prefill::mmq
