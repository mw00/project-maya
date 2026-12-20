#!/usr/bin/env python3
"""Builds src/nemochonk/gpu/nc_exl3_gpu.cu from the shared EXL3 kernels' decode core + NemoChonk's experts and its
dense matrices."""
import pathlib, sys
root = pathlib.Path(sys.argv[1])
src = (root / "src/kernels/cuda/exl3.cu").read_text().split("\n")
L = lambda a, b: src[a - 1:b]          # 1-based inclusive
assert src[65] == "namespace maya::kernels::exl3 {" and src[66] == "namespace {", src[65:67]
assert src[81].startswith("std::atomic<int> g_launch_errors"), src[81]
assert src[90] == "" and src[91].startswith("// ---------------------------------------------------------------- the codebooks")
assert src[895].startswith("// ---------------------------------------------------------------- mv"), src[895]
assert src[70].startswith("constexpr int kMaxKR") and src[443].startswith("struct XinHalf") and src[459] == "#endif"
# constants + Q81; the codebooks .. the epilogue - without the dense paths' kMaxKR and FP16-row input (XinHalf)
core = L(69, 70) + L(72, 81) + L(92, 443) + L(461, 895)
while core and core[-1] == "": core.pop()
# helpers that only the shared file's other kernels call on some targets: marked, so no build warns about them
import re
unused = ("bytesum_plus", "u2h", "fsh", "dot4_acc", "dot4_acc_exact")
n_marked = 0
for i, ln in enumerate(core):
    m = re.match(r"__device__ __forceinline__ [A-Za-z_0-9]+ (\w+)\(", ln)
    if m and m.group(1) in unused:
        core[i] = "[[maybe_unused]] " + ln
        n_marked += 1
assert n_marked == len(unused), n_marked

# nontemporal weight-tile loads (the DS4 engine's DS4_EXL3_NT, upstream PR #1428 - not in the shared file yet): the
# NT flag on load_tiles and block_gemv; drop this block once the shared file has it
def sub1(old, new, n=1):
    global core
    txt = "\n".join(core)
    assert txt.count(old) == n, (old, txt.count(old))
    core = txt.replace(old, new).split("\n")
sub1("template <int K2>\n__device__ __forceinline__ void load_tiles(",
     "// NT (MAYA_NC_EXL3_NT, AMD): the words as nontemporal loads - weights a decode step reads once; the same words, so\n"
     "// the same bits\ntemplate <int K2, bool NT = false>\n__device__ __forceinline__ void load_tiles(")
sub1("            w[s][r] = __ldg(tile0 + (size_t) s * sstride + ((W % 32 == 0 || i < W) ? i : W - 1));",
     "            const uint32_t* p = tile0 + (size_t) s * sstride + ((W % 32 == 0 || i < W) ? i : W - 1);\n"
     "            if constexpr (NT) w[s][r] = __builtin_nontemporal_load(p);\n"
     "            else w[s][r] = __ldg(p);")
sub1("template <int K2, int cb, class Input = Xin, int kTag = 0, int Tokens = kTok>\n__device__ void block_gemv(",
     "template <int K2, int cb, class Input = Xin, int kTag = 0, int Tokens = kTok, bool NT = false>\n__device__ void block_gemv(")
sub1("load_tiles<K2>(", "load_tiles<K2, NT>(", 2)

HEAD = r'''// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - nemochonk
//
// EXL3 routed experts on the device (the format: ../nc_exl3.h; the blobs: tools/nemochonk/pack_exl3.py).
//
// maya-nemochonk's own copy of the decode core of the shared EXL3 kernels (src/kernels/cuda/exl3.cu - as maya-mm3's
// and maya-ik2's copies of it, each with its model's expert): the codebooks, the input rotation, the block GEMV and
// the epilogue are that file's between the BEGIN / END marks below (its lines 69-895 without kMaxKR and the FP16-row
// input XinHalf, which only its dense and prompt paths use, and with [[maybe_unused]] on five helpers its other
// kernels call, and with its nontemporal
// tile loads, NT, which that file does not have yet; tools/nemochonk/gen_nc_exl3_gpu.py writes this file from it).  The codebooks and the trellis window arithmetic follow exllamav3 (MIT, turboderp - exllamav3_ext/quant/
// codebook.cuh, exl3_dq.cuh, hadamard_inner.cuh), and so does decoding a tile straight into tensor-core fragments.
//
// Around it, NemoChonk's routed expert - two matrices and a squared ReLU:
//   h   = clamped_relu2(up x)          up:   n_in = L (the latent), n_out = Fx
//   out = sum over the picks of w * (down h)   down: n_in = Fx, n_out = L
// An expert matrix is one blob (nc_exl3.h): the trellis as exllamav3 stores it, then svh, then suh.  Expert e's blob
// is table[e] when the layer has a pointer table (null: not on this device - the pick is skipped, as the engine's
// other expert kernels do) and W + e * stride otherwise, so VRAM, the helper's unified memory, pinned host memory and
// the SSD staging ring all run the same kernels.
//
//   * a token's picks (T below the grouping threshold): grid (n_out / 128, k, T), a block = 128 outputs of one pick;
//   * grouped (a verify window, a prompt batch): the engine's moe_group_kernel CSR - each distinct expert's weights are
//     read and decoded once for up to 8 of the tokens that picked it (the shared file's win_* kernels' scheme).
// Activations are F32 on both sides (the latent in, the up's output between): the engine's int8 / FP16 activation
// buffers of its MXFP4 and IQ kernels are not used.  The down kernels write the slot rows the engine's
// moe_down_reduce_kernel adds up.
//
// And its dense matrices (pack_exl3.py --dense exl3; MAYA_NC_DENSE_EXL3): a matrix is one blob as well.  A decode
// step's products (at most 8 rows) are block_gemv blocks again - several matrices of one input in a launch (a GDP
// mixer's projections), a matrix of few outputs with its inputs split over more blocks, the squared ReLU and a row
// permutation in the epilogue; a prompt batch decodes the matrix once into BF16 rows for the engine's GEMM kernels.
//
// Not built for Intel (SYCL): nc_exl3_gpu.h answers "not here" there.
#include "nc_exl3_gpu.h"

#if NC_HAS_EXL3_GPU

#include "nc_exl3.h"
#include "nc_gguf.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(MAYA_USE_HIP)
#include <mma.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
// sm_60 (Tesla P100) has no dp4a instruction: the codebook's byte sum through vmad, as nc_iq_gpu.cu's
[[maybe_unused]] __device__ __forceinline__ unsigned nc_exl3_dp4a_sm60(unsigned a, unsigned b, unsigned c) {
    unsigned r = c;
    asm("vmad.u32.u32.u32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b1, %2.b1, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b2, %2.b2, %0;\n\t"
        "vmad.u32.u32.u32 %0, %1.b3, %2.b3, %0;"
        : "+r"(r) : "r"(a), "r"(b));
    return r;
}
#define __dp4a(a, b, c) nc_exl3_dp4a_sm60((a), (b), (c))
#endif
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>

namespace nc {
namespace {

// ================================================================================================
// BEGIN src/kernels/cuda/exl3.cu (v1.2.31): constants, the codebooks, the rotation, the block GEMV, the epilogue
// ================================================================================================
'''

TAIL = r'''
// ================================================================================================
// END src/kernels/cuda/exl3.cu
// ================================================================================================

#define NC_EXL3_CK(call)                                                                               \
    do {                                                                                               \
        cudaError_t _e = (call);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            throw nc::error(std::string(#call " failed: ") + cudaGetErrorString(_e));                  \
        }                                                                                              \
    } while (0)

// ---------------------------------------------------------------- NemoChonk's routed experts
constexpr int kNcDenseJobs = 8;       // the dense matrices of one launch at most

struct KNc {
    const uint8_t* W;                 // expert e's blob: table ? table[e] (null: skipped) : W + e * stride
    const uint8_t* const* table;
    unsigned long long stride;
    const int32_t* ids;               // [T k]: the picks (the token kernels)
    const float* wts;                 // [T k]: the router weights (down)
    const float* x;                   // up: [T][n_in]; down: [pairs][n_in] (the up's output)
    float* y;                         // up: [pairs][n_out]; down: [pairs][n_out] slot rows
    size_t svh, suh;                  // byte offsets in a blob (the trellis is at 0)
    int k, n_in, n_out;
    const int32_t *uniq, *off, *pairs, *n_uniq;   // (grouped) moe_group_kernel's CSR
    float* part;                      // (split down) [pairs][ns][n_out]: the slices' partial slot rows
    int ns;                           // (split down) slices of a block's inputs
};

__device__ __forceinline__ const uint8_t* nc_blob(const KNc& a, int32_t eid) {
    const uint8_t* base = a.table != nullptr ? a.table[eid] : a.W + (unsigned long long) eid * a.stride;
    return base != nullptr ? blob_at((unsigned long long) (uintptr_t) base) : nullptr;
}

// the engine's clamped squared ReLU (nc_iq_gpu.cu's iq_clamped_relu2, the same expression)
__device__ __forceinline__ float nc_clamped_relu2(float v) {
    const float tv = 16.0f * tanhf(v / 16.0f);
    const float rv = fmaxf(tv, 0.0f);
    return rv * rv;
}

// one warp: dst[c] = clamped_relu2((H(red) * svh)[c]) for the block's 128 outputs (the shared file's block_out with
// the activation)
__device__ __forceinline__ void nc_block_out_relu2(const float* red, const uint16_t* svh, float* dst) {
    const int lane = threadIdx.x & 31;
    const int c0 = lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = red[c0 + i];
    had128(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[c0 + i] = nc_clamped_relu2(__fmul_rn(v[i], h2f(svh[c0 + i])));
}

// grid (n_out / 128, k, T): pick (t, slot)'s up rows for 128 h values, with the activation
template <int K2, int cb, bool NT = false>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) nc_up_kernel(const KNc a) {
    __shared__ __align__(16) BlockSmem<K2, 1> sm;
    const int g = blockIdx.x, slot = blockIdx.y, t = blockIdx.z;
    const size_t pair = (size_t) t * a.k + slot;
    const uint8_t* blob = nc_blob(a, a.ids[pair]);
    if (blob == nullptr) return;
    const int warp = threadIdx.x >> 5;
    Xin x;
    x.f = a.x + (size_t) t * a.n_in;
    EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, 1, NT>((const uint32_t*) blob, a.n_out / 16, g * 8, 0, a.n_in, x,
                                                         (const uint16_t*) (blob + a.suh), 1, sm);
    if (warp == 0)
        nc_block_out_relu2(sm.out, (const uint16_t*) (blob + a.svh) + g * kCols, a.y + pair * a.n_out + g * kCols);
}

// grid (n_out / 128, k, T): pick (t, slot)'s down rows for 128 outputs, times its router weight, into its slot row
template <int K2, int cb, bool NT = false>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) nc_down_kernel(const KNc a) {
    __shared__ __align__(16) BlockSmem<K2, 1> sm;
    const int g = blockIdx.x, slot = blockIdx.y, t = blockIdx.z;
    const size_t pair = (size_t) t * a.k + slot;
    const uint8_t* blob = nc_blob(a, a.ids[pair]);
    if (blob == nullptr) return;
    const int warp = threadIdx.x >> 5;
    Xin x;
    x.f = a.x + pair * a.n_in;
    EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, 1, NT>((const uint32_t*) blob, a.n_out / 16, g * 8, 0, a.n_in, x,
                                                         (const uint16_t*) (blob + a.suh), 1, sm);
    if (warp == 0)
        epilogue(sm.out, (const uint16_t*) (blob + a.svh) + g * kCols, a.wts[pair], nullptr,
                 a.y + pair * a.n_out + g * kCols);
}

// grid (n_out / 128, experts at most): distinct expert blockIdx.y's up rows for 128 h values of each of its pairs, Tok
// pairs a pass - the weights read and decoded once a pass
template <int K2, int cb, int Tok, bool NT = false>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) nc_up_grp_kernel(const KNc a) {
    __shared__ __align__(16) BlockSmem<K2, Tok> sm;
    const int g = blockIdx.x, u = blockIdx.y;
    if (u >= *a.n_uniq) return;
    const uint8_t* blob = nc_blob(a, a.uniq[u]);
    if (blob == nullptr) return;
    const int warp = threadIdx.x >> 5;
    const int m0 = a.off[u], m1 = a.off[u + 1];
    for (int mm = m0; mm < m1; mm += Tok) {
        const int nc = (m1 - mm) < Tok ? (m1 - mm) : Tok;
        Xin x;
        int pr = 0;
        if (warp < nc) {
            pr = a.pairs[mm + warp];
            x.f = a.x + (size_t) (pr / a.k) * a.n_in;
        }
        EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, Tok, NT>((const uint32_t*) blob, a.n_out / 16, g * 8, 0, a.n_in, x,
                                                               (const uint16_t*) (blob + a.suh), nc, sm);
        if (warp < nc)
            nc_block_out_relu2(sm.out + warp * kCols, (const uint16_t*) (blob + a.svh) + g * kCols,
                               a.y + (size_t) pr * a.n_out + g * kCols);
        __syncthreads();
    }
}

// grid (n_out / 128, experts at most): distinct expert blockIdx.y's down rows for 128 outputs of each of its pairs
template <int K2, int cb, int Tok, bool NT = false>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) nc_down_grp_kernel(const KNc a) {
    __shared__ __align__(16) BlockSmem<K2, Tok> sm;
    const int g = blockIdx.x, u = blockIdx.y;
    if (u >= *a.n_uniq) return;
    const uint8_t* blob = nc_blob(a, a.uniq[u]);
    if (blob == nullptr) return;
    const int warp = threadIdx.x >> 5;
    const int m0 = a.off[u], m1 = a.off[u + 1];
    for (int mm = m0; mm < m1; mm += Tok) {
        const int nc = (m1 - mm) < Tok ? (m1 - mm) : Tok;
        Xin x;
        int pr = 0;
        if (warp < nc) {
            pr = a.pairs[mm + warp];
            x.f = a.x + (size_t) pr * a.n_in;
        }
        EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, Tok, NT>((const uint32_t*) blob, a.n_out / 16, g * 8, 0, a.n_in, x,
                                                               (const uint16_t*) (blob + a.suh), nc, sm);
        if (warp < nc)
            epilogue(sm.out + warp * kCols, (const uint16_t*) (blob + a.svh) + g * kCols, a.wts[pr], nullptr,
                     a.y + (size_t) pr * a.n_out + g * kCols);
        __syncthreads();
    }
}

// ---------------------------------------------------------------- a prompt batch's experts on the matrix cores
// gfx11 (RX 7900, Radeon 8060S): the grouped kernels with NR (16 or 32) pairs a pass instead of 8 - an expert's weights
// read and decoded once for all of them - and the products as v_wmma_f32_16x16x16_f16 (the shared file's block_gemm_w,
// its gfx11 branch: a warp's decoded tile through LDS into A's layout, lane m and m + 16 output m's 16 inputs; each 16
// activations of the slice a B; D's element i output 2 i + lane / 16 of the tile for activation lane % 16).  The same
// FP16 operands and F32 sums as block_gemv, grouped differently: the low bits differ from the 8-a-pass kernels', so
// only prompt batches take it, and only on request (MAYA_NC_EXL3_WMMA).
// (the host launches them on a gfx11 device only - nc_exl3_wmma(); the device code of another GPU of the build, and the
// host's own pass over this file, get an empty block: __GFX11__ is the device compile's macro)
#if defined(MAYA_USE_HIP)
#define NC_EXL3_WMMA 1
#if defined(__GFX11__)
typedef _Float16 nc_h16 __attribute__((ext_vector_type(16)));
typedef float nc_f8 __attribute__((ext_vector_type(8)));
typedef uint32_t nc_u8 __attribute__((ext_vector_type(8)));
#endif
constexpr int kNcXS = kCols + 8;   // an activation's pitch in xb (halves)
constexpr int kNcWtP = 12;         // a decoded output row's pitch in wt (words: two 16-byte loads, distinct banks)
template <int K2, int NR>
struct NcWmmaSmem {
    union {                        // (out is written once every warp has read xb's last chunk)
        float out[NR * kCols];
        __half xb[2 * NR * kNcXS];
    };
    uint32_t wt[kWarps * 16 * kNcWtP];
    uint32_t stage[kWarps * 4 * K2];
};

// block_gemv for nc <= NR activations (warp w loads activations w, w + 8, ..: in[j] the one at w + 8 j) -
// sm.out[n * kCols + o].  Ends with a __syncthreads (out complete)
template <int K2, int cb, int NR>
__device__ void nc_block_wmma(const uint32_t* __restrict__ tr, int ld, int tc0, int k0, int k1, const Xin (&in)[NR / 8],
                              const uint16_t* __restrict__ suh, int nc, NcWmmaSmem<K2, NR>& sm) {
#if !defined(__GFX11__)
    (void) tr; (void) ld; (void) tc0; (void) k0; (void) k1; (void) in; (void) suh; (void) nc; (void) sm;
#else
    constexpr int W = Words<K2>::W, R = Words<K2>::R, NJ = NR / 8, NB = NR / 16;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, m = lane & 15;
    const size_t sstride = (size_t) ld * W;
    const uint32_t* tile = tr + ((size_t) (k0 / 16) * ld + tc0 + warp) * W;
    uint32_t* st = sm.stage + warp * W;
    uint32_t* wt = sm.wt + warp * 16 * kNcWtP;
    const int nq = (k1 - k0) / kCols;
    uint32_t wc[8][R], wn[8][R];
    float xv[NJ][4], xs[NJ][4];
    load_tiles<K2>(tile, sstride, lane, wc);
#pragma unroll
    for (int j = 0; j < NJ; ++j)
        if (warp + 8 * j < nc) chunk_load(in[j], suh, k0, lane, xv[j], xs[j]);
    nc_f8 c[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) c[b] = nc_f8{};
    for (int q = 0; q < nq; ++q) {
        __half* xq = sm.xb + (q & 1) * (NR * kNcXS);
#pragma unroll
        for (int j = 0; j < NJ; ++j)
            if (warp + 8 * j < nc) chunk_store(xv[j], xs[j], lane, xq + (warp + 8 * j) * kNcXS);
        __syncthreads();
        if (q + 1 < nq) {
            load_tiles<K2>(tile + (size_t) (q + 1) * 8 * sstride, sstride, lane, wn);
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                if (warp + 8 * j < nc) chunk_load(in[j], suh, k0 + (q + 1) * kCols, lane, xv[j], xs[j]);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            uint32_t f[4];
            slice_frags<K2, cb>(wc[s], st, lane, f);
            // f: outputs g (f[0], f[1]) and g + 8 (f[2], f[3]), inputs 2t, 2t + 1 (f[0], f[2]) / 2t + 8, 2t + 9
            wt[g * kNcWtP + t] = f[0];
            wt[g * kNcWtP + 4 + t] = f[1];
            wt[(g + 8) * kNcWtP + t] = f[2];
            wt[(g + 8) * kNcWtP + 4 + t] = f[3];
            __syncwarp();
            const uint4* wr = reinterpret_cast<const uint4*>(wt + m * kNcWtP);
            const uint4 w0 = wr[0], w1 = wr[1];
            const nc_u8 aw = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            __syncwarp();   // (wt: the next slice's)
            const nc_h16 a = __builtin_bit_cast(nc_h16, aw);
#pragma unroll
            for (int b = 0; b < NB; ++b) {   // (activations past nc: whatever xb holds - their outputs are not written)
                const uint4* xr = reinterpret_cast<const uint4*>(xq + (b * 16 + m) * kNcXS + s * 16);
                const uint4 x0 = xr[0], x1 = xr[1];
                const nc_u8 bw = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                c[b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, __builtin_bit_cast(nc_h16, bw), c[b]);
            }
        }
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int r = 0; r < R; ++r) wc[s][r] = wn[s][r];
    }
    __syncthreads();   // (out over xb: every warp past its last chunk)
#pragma unroll
    for (int b = 0; b < NB; ++b)
        if (b * 16 + m < nc)
#pragma unroll
            for (int i = 0; i < 8; ++i) sm.out[(b * 16 + m) * kCols + warp * 16 + 2 * i + (lane >> 4)] = c[b][i];
    __syncthreads();
#endif
}

// grid (n_out / 128, experts at most): nc_up_grp_kernel, NR pairs a pass
template <int K2, int cb, int NR>
__global__ void __launch_bounds__(kThreads) nc_up_grp_wmma_kernel(const KNc a) {
    __shared__ __align__(32) NcWmmaSmem<K2, NR> sm;
    const int g = blockIdx.x, u = blockIdx.y;
    if (u >= *a.n_uniq) return;
    const uint8_t* blob = nc_blob(a, a.uniq[u]);
    if (blob == nullptr) return;
    const int warp = threadIdx.x >> 5;
    const int m0 = a.off[u], m1 = a.off[u + 1];
    for (int mm = m0; mm < m1; mm += NR) {
        const int nc = (m1 - mm) < NR ? (m1 - mm) : NR;
        Xin x[NR / 8];
        int pr[NR / 8];
#pragma unroll
        for (int j = 0; j < NR / 8; ++j) {
            pr[j] = 0;
            if (warp + 8 * j < nc) {
                pr[j] = a.pairs[mm + warp + 8 * j];
                x[j].f = a.x + (size_t) (pr[j] / a.k) * a.n_in;
            }
        }
        nc_block_wmma<K2, cb, NR>((const uint32_t*) blob, a.n_out / 16, g * 8, 0, a.n_in, x,
                                  (const uint16_t*) (blob + a.suh), nc, sm);
#pragma unroll
        for (int j = 0; j < NR / 8; ++j)
            if (warp + 8 * j < nc)
                nc_block_out_relu2(sm.out + (warp + 8 * j) * kCols, (const uint16_t*) (blob + a.svh) + g * kCols,
                                   a.y + (size_t) pr[j] * a.n_out + g * kCols);
        __syncthreads();
    }
}

// grid (n_out / 128, experts at most): nc_down_grp_kernel, NR pairs a pass
template <int K2, int cb, int NR>
__global__ void __launch_bounds__(kThreads) nc_down_grp_wmma_kernel(const KNc a) {
    __shared__ __align__(32) NcWmmaSmem<K2, NR> sm;
    const int g = blockIdx.x, u = blockIdx.y;
    if (u >= *a.n_uniq) return;
    const uint8_t* blob = nc_blob(a, a.uniq[u]);
    if (blob == nullptr) return;
    const int warp = threadIdx.x >> 5;
    const int m0 = a.off[u], m1 = a.off[u + 1];
    for (int mm = m0; mm < m1; mm += NR) {
        const int nc = (m1 - mm) < NR ? (m1 - mm) : NR;
        Xin x[NR / 8];
        int pr[NR / 8];
#pragma unroll
        for (int j = 0; j < NR / 8; ++j) {
            pr[j] = 0;
            if (warp + 8 * j < nc) {
                pr[j] = a.pairs[mm + warp + 8 * j];
                x[j].f = a.x + (size_t) pr[j] * a.n_in;
            }
        }
        nc_block_wmma<K2, cb, NR>((const uint32_t*) blob, a.n_out / 16, g * 8, 0, a.n_in, x,
                                  (const uint16_t*) (blob + a.suh), nc, sm);
#pragma unroll
        for (int j = 0; j < NR / 8; ++j)
            if (warp + 8 * j < nc)
                epilogue(sm.out + (warp + 8 * j) * kCols, (const uint16_t*) (blob + a.svh) + g * kCols, a.wts[pr[j]],
                         nullptr, a.y + (size_t) pr[j] * a.n_out + g * kCols);
        __syncthreads();
    }
}
#endif

// ---------------------------------------------------------------- the down matrix of a few rows, split
// A pick's down matrix is n_out / 128 blocks, each streaming all of its n_in inputs: a round of a few rows launches
// too few blocks to fill a card (NemoChonk Flash: 1536 outputs = 12 blocks a pick, 7168 inputs each).  Split: a
// block's inputs in ns slices, one block a slice, each with the epilogue (it is linear) into a partial slot row;
// nc_fold_kernel then adds a pair's ns partial rows in a fixed order.

// grid (n_out / 128 * ns, k, T)
template <int K2, int cb, bool NT = false>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) nc_down_split_kernel(const KNc a) {
    __shared__ __align__(16) BlockSmem<K2, 1> sm;
    const int g = blockIdx.x / a.ns, sp = blockIdx.x % a.ns, slot = blockIdx.y, t = blockIdx.z;
    const size_t pair = (size_t) t * a.k + slot;
    const uint8_t* blob = nc_blob(a, a.ids[pair]);
    if (blob == nullptr) return;
    const int warp = threadIdx.x >> 5;
    const int nq = a.n_in / kCols;
    const int k0 = (int) ((long long) sp * nq / a.ns) * kCols, k1 = (int) ((long long) (sp + 1) * nq / a.ns) * kCols;
    Xin x;
    x.f = a.x + pair * a.n_in;
    EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, 1, NT>((const uint32_t*) blob, a.n_out / 16, g * 8, k0, k1, x,
                                                         (const uint16_t*) (blob + a.suh), 1, sm);
    if (warp == 0)
        epilogue(sm.out, (const uint16_t*) (blob + a.svh) + g * kCols, a.wts[pair], nullptr,
                 a.part + (pair * a.ns + sp) * a.n_out + g * kCols);
}

// grid (n_out / 128 * ns, experts at most)
template <int K2, int cb, int Tok, bool NT = false>
__global__ void EXL3_BOUNDS(kMinBlocksX<K2>) nc_down_grp_split_kernel(const KNc a) {
    __shared__ __align__(16) BlockSmem<K2, Tok> sm;
    const int g = blockIdx.x / a.ns, sp = blockIdx.x % a.ns, u = blockIdx.y;
    if (u >= *a.n_uniq) return;
    const uint8_t* blob = nc_blob(a, a.uniq[u]);
    if (blob == nullptr) return;
    const int warp = threadIdx.x >> 5;
    const int nq = a.n_in / kCols;
    const int k0 = (int) ((long long) sp * nq / a.ns) * kCols, k1 = (int) ((long long) (sp + 1) * nq / a.ns) * kCols;
    const int m0 = a.off[u], m1 = a.off[u + 1];
    for (int mm = m0; mm < m1; mm += Tok) {
        const int nc = (m1 - mm) < Tok ? (m1 - mm) : Tok;
        Xin x;
        int pr = 0;
        if (warp < nc) {
            pr = a.pairs[mm + warp];
            x.f = a.x + (size_t) pr * a.n_in;
        }
        EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, Tok, NT>((const uint32_t*) blob, a.n_out / 16, g * 8, k0, k1, x,
                                                               (const uint16_t*) (blob + a.suh), nc, sm);
        if (warp < nc)
            epilogue(sm.out + warp * kCols, (const uint16_t*) (blob + a.svh) + g * kCols, a.wts[pr], nullptr,
                     a.part + ((size_t) pr * a.ns + sp) * a.n_out + g * kCols);
        __syncthreads();
    }
}

// grid (ceil(n_out / 256), pairs): a present pair's slot row = its ns partial rows, added in order
__global__ void nc_fold_kernel(const KNc a) {
    const size_t pair = blockIdx.y;
    if (nc_blob(a, a.ids[pair]) == nullptr) return;
    const int c = (int) (blockIdx.x * 256u + threadIdx.x);
    if (c >= a.n_out) return;
    const float* p = a.part + pair * a.ns * a.n_out + c;
    float v = p[0];
    for (int s = 1; s < a.ns; ++s) v = __fadd_rn(v, p[(size_t) s * a.n_out]);
    a.y[pair * a.n_out + c] = v;
}

// ---------------------------------------------------------------- the dense matrices
// A launch: up to kNcDenseJobs matrices, each its own input rows, output rows and blob, T <= kTok rows of each at once
// (block_gemv's activations).  A job's blocks are its n_out / 128 output blocks times ns slices of its inputs: ns = 1
// ends in the epilogue; ns > 1 (a matrix of few outputs - NemoChonk Flash's latent down is 12 blocks of 5632 inputs,
// a sparse mixer's attn_k 2) writes the block's sums to part and nc_dense_reduce_kernel adds a block's ns slices in
// order and runs the epilogue (the shared file's mv_reduce_kernel scheme).
struct KDj {
    const uint8_t* blob;              // the trellis at 0
    const float* x;                   // [T][x_stride]
    float* y;                         // [T][y_stride]
    float* part;                      // (ns > 1) [T][ns][n_out]: the slices' sums
    const int32_t* perm;              // [n_out]: the blob's output o is row perm[o] (null: o)
    size_t svh, suh;                  // byte offsets in the blob
    int n_in, n_out, ns, relu2;
    int x_stride, y_stride;
};
struct KDense {
    KDj j[kNcDenseJobs];
    int blk_end[kNcDenseJobs];        // a job's last block + 1 (the reduce: its last output block + 1, split jobs only)
    int T;
};

// one warp: an activation's 128 outputs of a block - (H(red) * svh), through the squared ReLU when the matrix feeds
// one - to its row y: the columns c00 on, or the rows perm names
__device__ __forceinline__ void nc_dense_out(const float* red, const uint16_t* svh, bool relu2, const int32_t* perm,
                                             float* y, int c00) {
    const int lane = threadIdx.x & 31;
    const int c0 = lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = red[c0 + i];
    had128(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float o = __fmul_rn(v[i], h2f(svh[c0 + i]));
        if (relu2) o = nc_clamped_relu2(o);
        if (perm != nullptr) y[perm[c0 + i]] = o;
        else y[c00 + c0 + i] = o;
    }
}

// grid (the jobs' blocks): job j's (output block, input slice) for the launch's T rows
template <int K2, int cb, int Tok, bool NT = false>
__global__ void EXL3_BOUNDS(kMinBlocksMv<K2>) nc_dense_mv_kernel(const KDense b) {
    __shared__ __align__(16) BlockSmem<K2, Tok> sm;
    int ji = 0;
    while ((int) blockIdx.x >= b.blk_end[ji]) ++ji;
    const KDj& J = b.j[ji];
    const int local = (int) blockIdx.x - (ji > 0 ? b.blk_end[ji - 1] : 0);
    const int g = local / J.ns, sp = local % J.ns;
    const int nq = J.n_in / kCols;
    const int k0 = (int) ((long long) sp * nq / J.ns) * kCols, k1 = (int) ((long long) (sp + 1) * nq / J.ns) * kCols;
    const int warp = threadIdx.x >> 5;
    const int nc = b.T;
    const uint8_t* blob = blob_at((unsigned long long) (uintptr_t) J.blob);
    Xin x;
    if (warp < nc) x.f = J.x + (size_t) warp * J.x_stride;
    EXL3_DECODE_INLINE block_gemv<K2, cb, Xin, 0, Tok, NT>((const uint32_t*) blob, J.n_out / 16, g * 8, k0, k1, x,
                                                           (const uint16_t*) (blob + J.suh), nc, sm);
    if (J.ns == 1) {
        if (warp < nc)
            nc_dense_out(sm.out + warp * kCols, (const uint16_t*) (blob + J.svh) + g * kCols, J.relu2 != 0,
                         J.perm != nullptr ? J.perm + g * kCols : nullptr, J.y + (size_t) warp * J.y_stride, g * kCols);
        return;
    }
    const int half = threadIdx.x >> 7, col = threadIdx.x & 127;
    for (int c = half; c < nc; c += 2)
        J.part[((size_t) c * J.ns + sp) * J.n_out + g * kCols + col] = sm.out[c * kCols + col];
}

// grid (the split jobs' output blocks, T), 128 threads: a block's ns slices added in order, then the epilogue
__global__ void __launch_bounds__(kCols) nc_dense_reduce_kernel(const KDense b) {
    __shared__ float out[kCols];
    int ji = 0;
    while ((int) blockIdx.x >= b.blk_end[ji]) ++ji;
    const KDj& J = b.j[ji];
    const int g = (int) blockIdx.x - (ji > 0 ? b.blk_end[ji - 1] : 0);
    const int c = (int) blockIdx.y;
    const float* p = J.part + (size_t) c * J.ns * J.n_out + g * kCols + threadIdx.x;
    float s = p[0];
    for (int i = 1; i < J.ns; ++i) s = __fadd_rn(s, p[(size_t) i * J.n_out]);
    out[threadIdx.x] = s;
    __syncthreads();
    const uint8_t* blob = blob_at((unsigned long long) (uintptr_t) J.blob);
    if (threadIdx.x < 32)
        nc_dense_out(out, (const uint16_t*) (blob + J.svh) + g * kCols, J.relu2 != 0,
                     J.perm != nullptr ? J.perm + g * kCols : nullptr, J.y + (size_t) c * J.y_stride, g * kCols);
}

// grid (output blocks, n_in / 128): the 128 x 128 block of the weight itself, W = diag(svh) H Wi^T H diag(suh), as
// BF16 rows of n_in - dst[row][i], row = perm ? perm[o] : o - 128 ob0 (the shared file's recon_rows_kernel, with the
// permutation, and from output block ob0 on: a matrix larger than the scratch is decoded in strips of its outputs)
template <int K2, int cb>
__global__ void __launch_bounds__(kThreads) nc_dense_rows_kernel(const uint8_t* blob0, size_t svh_off, size_t suh_off,
                                                                 int n_in, int n_out, const int32_t* perm,
                                                                 uint16_t* dst, int ob0) {
    constexpr int W = 4 * K2;
    constexpr int P = kCols + 2;   // padded row (halves)
    __shared__ __half tile[kCols * P];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nb = ob0 + (int) blockIdx.x, kb = blockIdx.y;
    const uint8_t* blob = blob_at((unsigned long long) (uintptr_t) blob0);
    const uint32_t* tr = (const uint32_t*) blob;
    const uint16_t* svh = (const uint16_t*) (blob + svh_off);
    const uint16_t* suh = (const uint16_t*) (blob + suh_off);
    const int ld = n_out / 16;
    // decode: warp w takes the block's 16-input slice w (8 tiles): tile[input][output]
    {
        const uint32_t* src = tr + ((size_t) (kb * 8 + warp) * ld + nb * 8) * W;
        for (int t = 0; t < 8; ++t) {
            uint32_t f[4];
            frag8<K2, cb>(src + t * W, lane, f);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half2 h2 = u2h(f[i]);
                const int r = warp * 16 + (lane & 3) * 2 + 8 * (i & 1);
                const int c = t * 16 + (lane >> 2) + 8 * (i >> 1);
                tile[r * P + c] = __low2half(h2);
                tile[(r + 1) * P + c] = __high2half(h2);
            }
        }
    }
    __syncthreads();
    // H along the outputs (each row of 128 is one block)
    for (int r = warp; r < kCols; r += kWarps) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __half2float(tile[r * P + lane * 4 + i]);
        had128(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) tile[r * P + lane * 4 + i] = __float2half_rn(v[i]);
    }
    __syncthreads();
    // H along the inputs, the scales, the row
    float su[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) su[i] = h2f(suh[kb * kCols + lane * 4 + i]);
    for (int c = warp; c < kCols; c += kWarps) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __half2float(tile[(lane * 4 + i) * P + c]);
        had128(v, lane);
        const int o = nb * kCols + c;
        const float sv = h2f(svh[o]);
        uint16_t* d = dst + (size_t) (perm != nullptr ? perm[o] : o - ob0 * kCols) * n_in + kb * kCols + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = __float_as_uint(v[i] * sv * su[i]);
            d[i] = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);   // BF16, round to nearest even
        }
    }
}

// ---------------------------------------------------------------- dispatch (the shared file's, mul1 only)
// F<K2, 2>::run for K 1..8 (K2 = 2 K) and the half-integer K 1.5 / 2.5 / 3.5 (K2 3, 5, 7); false: nothing launched
template <template <int, int> class F, typename... A>
bool dispatch(int K2, A&&... args) {
#define NC_EXL3_CASE(KK)                                                 \
    case KK:                                                             \
        F<KK, 2>::run(std::forward<A>(args)...);                         \
        return true;
    switch (K2) {
        NC_EXL3_CASE(2) NC_EXL3_CASE(4) NC_EXL3_CASE(6) NC_EXL3_CASE(8) NC_EXL3_CASE(10) NC_EXL3_CASE(12)
        NC_EXL3_CASE(14) NC_EXL3_CASE(16) NC_EXL3_CASE(3) NC_EXL3_CASE(5) NC_EXL3_CASE(7)
        default: return false;
    }
#undef NC_EXL3_CASE
}

// the dense matrices' K: 4 .. 8 bits (K2 8 .. 16, even)
template <template <int, int> class F, typename... A>
bool dispatch_dense(int K2, A&&... args) {
#define NC_EXL3_CASE(KK)                                                 \
    case KK:                                                             \
        F<KK, 2>::run(std::forward<A>(args)...);                         \
        return true;
    switch (K2) {
        NC_EXL3_CASE(8) NC_EXL3_CASE(10) NC_EXL3_CASE(12) NC_EXL3_CASE(14) NC_EXL3_CASE(16)
        default: return false;
    }
#undef NC_EXL3_CASE
}

#if defined(MAYA_USE_HIP)
// MAYA_NC_EXL3_NT<dev>, else MAYA_NC_EXL3_NT (opt-in, AMD; the DS4 engine's DS4_EXL3_NT): the current device's expert
// kernels read their weight tiles as nontemporal loads.  Only where a block reads its tiles once: the token kernels,
// and a grouped batch whose groups fit one pass (T <= kTok).  Off by default
// (name: MAYA_NC_DENSE_EXL3_NT is the same switch for the dense matrices' decode kernels, apart)
static bool nc_exl3_nt_env(const char* name, int* known) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (known[dev] == 0) {
        const char* v = std::getenv((name + std::to_string(dev)).c_str());
        if (v == nullptr) v = std::getenv(name);
        known[dev] = 1 + ((v != nullptr && std::atoi(v) != 0) ? 1 : 0);
    }
    return known[dev] == 2;
}
static bool nc_exl3_nt() {
    thread_local int known[64] = {};   // the flag + 1 once read
    return nc_exl3_nt_env("MAYA_NC_EXL3_NT", known);
}
static bool nc_dense_nt() {
    thread_local int known[64] = {};
    return nc_exl3_nt_env("MAYA_NC_DENSE_EXL3_NT", known);
}
#else
static bool nc_exl3_nt() { return false; }
static bool nc_dense_nt() { return false; }
#endif

// MAYA_NC_EXL3_WMMA<dev>, else MAYA_NC_EXL3_WMMA (opt-in, gfx11): 16 or 32 - the pairs a pass of the current device's
// grouped expert kernels in a prompt batch (more than kTok rows), on the matrix cores.  0 / unset: 8 a pass, as before
static int nc_exl3_wmma() {
#if defined(NC_EXL3_WMMA)
    thread_local int known[64] = {};   // the rows + 1 once read
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    if (known[dev] == 0) {
        const char* v = std::getenv(("MAYA_NC_EXL3_WMMA" + std::to_string(dev)).c_str());
        if (v == nullptr) v = std::getenv("MAYA_NC_EXL3_WMMA");
        const int n = v != nullptr ? std::atoi(v) : 0;
        cudaDeviceProp p{};
        const bool gfx11 = n >= 16 && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                           std::strncmp(p.gcnArchName, "gfx11", 5) == 0;
        known[dev] = 1 + (!gfx11 ? 0 : n >= 32 ? 32 : 16);
    }
    return known[dev] - 1;
#else
    return 0;
#endif
}

template <int K2, int cb> struct RunUp {
    static void run(const KNc& a, int T, cudaStream_t s) {
        const dim3 grid((unsigned) (a.n_out / kCols), (unsigned) a.k, (unsigned) T);
        if (nc_exl3_nt()) nc_up_kernel<K2, cb, true><<<grid, kThreads, 0, s>>>(a);
        else nc_up_kernel<K2, cb><<<grid, kThreads, 0, s>>>(a);
    }
};
template <int K2, int cb> struct RunDown {
    static void run(const KNc& a, int T, cudaStream_t s) {
        const dim3 grid((unsigned) (a.n_out / kCols), (unsigned) a.k, (unsigned) T);
        if (nc_exl3_nt()) nc_down_kernel<K2, cb, true><<<grid, kThreads, 0, s>>>(a);
        else nc_down_kernel<K2, cb><<<grid, kThreads, 0, s>>>(a);
    }
};
// a batch's groups hold at most its T pairs: blocks sized for 2 or 4 activations when T is that small (the shared
// file's win_tok)
template <int K2, int cb> struct RunUpGrp {
    static void run(const KNc& a, int T, int max_u, cudaStream_t s) {
        const dim3 grid((unsigned) (a.n_out / kCols), (unsigned) max_u);
#if defined(NC_EXL3_WMMA)
        if (T > kTok) {
            const int nr = nc_exl3_wmma();
            if (nr == 32) { nc_up_grp_wmma_kernel<K2, cb, 32><<<grid, kThreads, 0, s>>>(a); return; }
            if (nr == 16) { nc_up_grp_wmma_kernel<K2, cb, 16><<<grid, kThreads, 0, s>>>(a); return; }
        }
#endif
        if (T <= kTok && nc_exl3_nt()) {
            if (T <= 2) nc_up_grp_kernel<K2, cb, 2, true><<<grid, kThreads, 0, s>>>(a);
            else if (T <= 4) nc_up_grp_kernel<K2, cb, 4, true><<<grid, kThreads, 0, s>>>(a);
            else nc_up_grp_kernel<K2, cb, kTok, true><<<grid, kThreads, 0, s>>>(a);
            return;
        }
        if (T <= 2) nc_up_grp_kernel<K2, cb, 2><<<grid, kThreads, 0, s>>>(a);
        else if (T <= 4) nc_up_grp_kernel<K2, cb, 4><<<grid, kThreads, 0, s>>>(a);
        else nc_up_grp_kernel<K2, cb, kTok><<<grid, kThreads, 0, s>>>(a);
    }
};
template <int K2, int cb> struct RunDownGrp {
    static void run(const KNc& a, int T, int max_u, cudaStream_t s) {
        const dim3 grid((unsigned) (a.n_out / kCols), (unsigned) max_u);
#if defined(NC_EXL3_WMMA)
        if (T > kTok) {
            const int nr = nc_exl3_wmma();
            if (nr == 32) { nc_down_grp_wmma_kernel<K2, cb, 32><<<grid, kThreads, 0, s>>>(a); return; }
            if (nr == 16) { nc_down_grp_wmma_kernel<K2, cb, 16><<<grid, kThreads, 0, s>>>(a); return; }
        }
#endif
        if (T <= kTok && nc_exl3_nt()) {
            if (T <= 2) nc_down_grp_kernel<K2, cb, 2, true><<<grid, kThreads, 0, s>>>(a);
            else if (T <= 4) nc_down_grp_kernel<K2, cb, 4, true><<<grid, kThreads, 0, s>>>(a);
            else nc_down_grp_kernel<K2, cb, kTok, true><<<grid, kThreads, 0, s>>>(a);
            return;
        }
        if (T <= 2) nc_down_grp_kernel<K2, cb, 2><<<grid, kThreads, 0, s>>>(a);
        else if (T <= 4) nc_down_grp_kernel<K2, cb, 4><<<grid, kThreads, 0, s>>>(a);
        else nc_down_grp_kernel<K2, cb, kTok><<<grid, kThreads, 0, s>>>(a);
    }
};

template <int K2, int cb> struct RunDownSplit {
    static void run(const KNc& a, int T, cudaStream_t s) {
        const dim3 grid((unsigned) (a.n_out / kCols * a.ns), (unsigned) a.k, (unsigned) T);
        if (nc_exl3_nt()) nc_down_split_kernel<K2, cb, true><<<grid, kThreads, 0, s>>>(a);
        else nc_down_split_kernel<K2, cb><<<grid, kThreads, 0, s>>>(a);
    }
};
template <int K2, int cb> struct RunDownGrpSplit {
    static void run(const KNc& a, int T, int max_u, cudaStream_t s) {
        const dim3 grid((unsigned) (a.n_out / kCols * a.ns), (unsigned) max_u);
        if (T <= kTok && nc_exl3_nt()) {
            if (T <= 2) nc_down_grp_split_kernel<K2, cb, 2, true><<<grid, kThreads, 0, s>>>(a);
            else if (T <= 4) nc_down_grp_split_kernel<K2, cb, 4, true><<<grid, kThreads, 0, s>>>(a);
            else nc_down_grp_split_kernel<K2, cb, kTok, true><<<grid, kThreads, 0, s>>>(a);
            return;
        }
        if (T <= 2) nc_down_grp_split_kernel<K2, cb, 2><<<grid, kThreads, 0, s>>>(a);
        else if (T <= 4) nc_down_grp_split_kernel<K2, cb, 4><<<grid, kThreads, 0, s>>>(a);
        else nc_down_grp_split_kernel<K2, cb, kTok><<<grid, kThreads, 0, s>>>(a);
    }
};

// (blocks sized for the launch's rows, as the grouped expert kernels')
template <int K2, int cb> struct RunDenseMv {
    static void run(const KDense& b, int blocks, cudaStream_t s) {
        const dim3 grid((unsigned) blocks);
        if (nc_dense_nt()) {
            if (b.T <= 1) nc_dense_mv_kernel<K2, cb, 1, true><<<grid, kThreads, 0, s>>>(b);
            else if (b.T <= 2) nc_dense_mv_kernel<K2, cb, 2, true><<<grid, kThreads, 0, s>>>(b);
            else if (b.T <= 4) nc_dense_mv_kernel<K2, cb, 4, true><<<grid, kThreads, 0, s>>>(b);
            else nc_dense_mv_kernel<K2, cb, kTok, true><<<grid, kThreads, 0, s>>>(b);
            return;
        }
        if (b.T <= 1) nc_dense_mv_kernel<K2, cb, 1><<<grid, kThreads, 0, s>>>(b);
        else if (b.T <= 2) nc_dense_mv_kernel<K2, cb, 2><<<grid, kThreads, 0, s>>>(b);
        else if (b.T <= 4) nc_dense_mv_kernel<K2, cb, 4><<<grid, kThreads, 0, s>>>(b);
        else nc_dense_mv_kernel<K2, cb, kTok><<<grid, kThreads, 0, s>>>(b);
    }
};
template <int K2, int cb> struct RunDenseRows {
    static void run(const uint8_t* blob, size_t svh, size_t suh, int n_in, int n_out, const int32_t* perm,
                    uint16_t* dst, int ob0, int n_ob, cudaStream_t s) {
        const dim3 grid((unsigned) n_ob, (unsigned) (n_in / kCols));
        nc_dense_rows_kernel<K2, cb><<<grid, kThreads, 0, s>>>(blob, svh, suh, n_in, n_out, perm, dst, ob0);
    }
};

KNc knc(uint32_t type, const uint8_t* W, const uint8_t* const* table, uint64_t stride, int n_in, int n_out, int k) {
    if (!exl3_gpu_expert_supported(type, n_in, n_out)) {
        throw nc::error("nc_exl3_gpu: routed expert not covered (" + std::string(type_name(type)) + ", " +
                        std::to_string(n_in) + " -> " + std::to_string(n_out) + ")");
    }
    KNc a{};
    a.W = W;
    a.table = table;
    a.stride = stride;
    a.svh = (size_t) nc_exl3_svh_off(type, n_in, n_out);
    a.suh = (size_t) nc_exl3_suh_off(type, n_in, n_out);
    a.k = k;
    a.n_in = n_in;
    a.n_out = n_out;
    return a;
}

}  // namespace

bool exl3_gpu_expert_supported(uint32_t type, int64_t n_in, int64_t n_out) {
    if (!nc_exl3_is(type) || !nc_exl3_dims_ok(type, n_in, n_out)) { return false; }
    const int k2 = nc_exl3_k2(type);
    // (the trellis words are read as uint32: a blob is 4-byte aligned - its stride a multiple of 4)
    return k2 >= 2 && k2 <= 16 && (k2 % 2 == 0 || k2 == 3 || k2 == 5 || k2 == 7) && n_in <= kMaxMoeK &&
           n_out <= kMaxMoeK && (nc_exl3_row_bytes(type, n_in) * (uint64_t) n_out) % 4u == 0u;
}

void exl3_gpu_launch_moe_up(uint32_t type, const uint8_t* W, const uint8_t* const* table, uint64_t expert_stride,
                            int n_in, int n_out, const int32_t* ids, int k, int T, const float* x, float* y,
                            void* stream) {
    if (T <= 0 || k <= 0) { return; }
    KNc a = knc(type, W, table, expert_stride, n_in, n_out, k);
    a.ids = ids;
    a.x = x;
    a.y = y;
    dispatch<RunUp>(nc_exl3_k2(type), a, T, reinterpret_cast<cudaStream_t>(stream));
    NC_EXL3_CK(cudaGetLastError());
}

void exl3_gpu_launch_moe_down(uint32_t type, const uint8_t* W, const uint8_t* const* table, uint64_t expert_stride,
                              int n_in, int n_out, const int32_t* ids, const float* wts, int k, int T,
                              const float* x, float* slot_out, void* stream) {
    if (T <= 0 || k <= 0) { return; }
    KNc a = knc(type, W, table, expert_stride, n_in, n_out, k);
    a.ids = ids;
    a.wts = wts;
    a.x = x;
    a.y = slot_out;
    dispatch<RunDown>(nc_exl3_k2(type), a, T, reinterpret_cast<cudaStream_t>(stream));
    NC_EXL3_CK(cudaGetLastError());
}

void exl3_gpu_launch_moe_up_grouped(uint32_t type, const uint8_t* W, const uint8_t* const* table,
                                    uint64_t expert_stride, int n_in, int n_out, int k, int T, int max_u,
                                    const int32_t* uniq_eids, const int32_t* exp_off, const int32_t* sorted_pairs,
                                    const int32_t* d_n_uniq, const float* x, float* y, void* stream) {
    if (T <= 0 || k <= 0 || max_u <= 0) { return; }
    KNc a = knc(type, W, table, expert_stride, n_in, n_out, k);
    a.uniq = uniq_eids;
    a.off = exp_off;
    a.pairs = sorted_pairs;
    a.n_uniq = d_n_uniq;
    a.x = x;
    a.y = y;
    dispatch<RunUpGrp>(nc_exl3_k2(type), a, T, max_u, reinterpret_cast<cudaStream_t>(stream));
    NC_EXL3_CK(cudaGetLastError());
}

void exl3_gpu_launch_moe_down_grouped(uint32_t type, const uint8_t* W, const uint8_t* const* table,
                                      uint64_t expert_stride, int n_in, int n_out, int k, int T, int max_u,
                                      const int32_t* uniq_eids, const int32_t* exp_off, const int32_t* sorted_pairs,
                                      const int32_t* d_n_uniq, const float* wts, const float* x, float* slot_out,
                                      void* stream) {
    if (T <= 0 || k <= 0 || max_u <= 0) { return; }
    KNc a = knc(type, W, table, expert_stride, n_in, n_out, k);
    a.uniq = uniq_eids;
    a.off = exp_off;
    a.pairs = sorted_pairs;
    a.n_uniq = d_n_uniq;
    a.wts = wts;
    a.x = x;
    a.y = slot_out;
    dispatch<RunDownGrp>(nc_exl3_k2(type), a, T, max_u, reinterpret_cast<cudaStream_t>(stream));
    NC_EXL3_CK(cudaGetLastError());
}

int exl3_gpu_down_split(int n_in, int n_out, int k, int T, int want, size_t part_floats) {
    if (want < 2 || T <= 0 || k <= 0) { return 0; }
    const int ns = std::min(want, n_in / kCols);
    if (ns < 2 || (size_t) ns * (size_t) T * (size_t) k * (size_t) n_out > part_floats) { return 0; }
    return ns;
}

static void nc_fold(const KNc& a, int T, cudaStream_t s) {
    const dim3 grid((unsigned) ((a.n_out + 255) / 256), (unsigned) (T * a.k));
    nc_fold_kernel<<<grid, 256, 0, s>>>(a);
}

void exl3_gpu_launch_moe_down_split(uint32_t type, const uint8_t* W, const uint8_t* const* table,
                                    uint64_t expert_stride, int n_in, int n_out, const int32_t* ids, const float* wts,
                                    int k, int T, const float* x, float* slot_out, float* part, int ns, void* stream) {
    if (T <= 0 || k <= 0) { return; }
    KNc a = knc(type, W, table, expert_stride, n_in, n_out, k);
    a.ids = ids;
    a.wts = wts;
    a.x = x;
    a.y = slot_out;
    a.part = part;
    a.ns = ns;
    dispatch<RunDownSplit>(nc_exl3_k2(type), a, T, reinterpret_cast<cudaStream_t>(stream));
    nc_fold(a, T, reinterpret_cast<cudaStream_t>(stream));
    NC_EXL3_CK(cudaGetLastError());
}

void exl3_gpu_launch_moe_down_grouped_split(uint32_t type, const uint8_t* W, const uint8_t* const* table,
                                            uint64_t expert_stride, int n_in, int n_out, int k, int T, int max_u,
                                            const int32_t* uniq_eids, const int32_t* exp_off,
                                            const int32_t* sorted_pairs, const int32_t* d_n_uniq, const int32_t* ids,
                                            const float* wts, const float* x, float* slot_out, float* part, int ns,
                                            void* stream) {
    if (T <= 0 || k <= 0 || max_u <= 0) { return; }
    KNc a = knc(type, W, table, expert_stride, n_in, n_out, k);
    a.uniq = uniq_eids;
    a.off = exp_off;
    a.pairs = sorted_pairs;
    a.n_uniq = d_n_uniq;
    a.ids = ids;
    a.wts = wts;
    a.x = x;
    a.y = slot_out;
    a.part = part;
    a.ns = ns;
    dispatch<RunDownGrpSplit>(nc_exl3_k2(type), a, T, max_u, reinterpret_cast<cudaStream_t>(stream));
    nc_fold(a, T, reinterpret_cast<cudaStream_t>(stream));
    NC_EXL3_CK(cudaGetLastError());
}

bool exl3_gpu_dense_supported(uint32_t type, int64_t n_in, int64_t n_out) {
    if (!nc_exl3_is(type) || !nc_exl3_dims_ok(type, n_in, n_out)) { return false; }
    const int k2 = nc_exl3_k2(type);
    // (ints in the kernels: the widths, and a matrix's tiles a row; the trellis words are read as uint32)
    return k2 >= 8 && k2 <= 16 && k2 % 2 == 0 && n_in <= (1 << 24) && n_out <= (1 << 24) &&
           (nc_exl3_row_bytes(type, n_in) * (uint64_t) n_out) % 4u == 0u;
}

int exl3_gpu_dense_max_jobs() { return kNcDenseJobs; }

void exl3_gpu_launch_dense(const exl3_dense_job* jobs, int n_jobs, int T, int want_blocks, float* part,
                           size_t part_floats, void* stream) {
    if (n_jobs <= 0 || T <= 0) { return; }
    if (T > kTok) { throw nc::error("nc_exl3_gpu: a dense launch takes at most 8 rows"); }
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    bool   done[64] = {};
    size_t part_used = 0;
    if (n_jobs > 64) { throw nc::error("nc_exl3_gpu: too many dense jobs"); }
    for (int first = 0; first < n_jobs; ++first) {
        if (done[first]) { continue; }
        // a launch: the jobs of this one's K, kNcDenseJobs at most
        const int k2 = nc_exl3_k2(jobs[first].type);
        KDense b{}, r{};
        b.T = r.T = T;
        int n = 0, blocks = 0, rblocks = 0;
        for (int i = first; i < n_jobs && n < kNcDenseJobs; ++i) {
            const exl3_dense_job& q = jobs[i];
            if (done[i] || nc_exl3_k2(q.type) != k2) { continue; }
            if (!exl3_gpu_dense_supported(q.type, q.n_in, q.n_out)) {
                throw nc::error("nc_exl3_gpu: dense matrix not covered (" + std::string(type_name(q.type)) + ", " +
                                std::to_string(q.n_in) + " -> " + std::to_string(q.n_out) + ")");
            }
            done[i] = true;
            KDj& J = b.j[n];
            J.blob = q.blob;
            J.x = q.x;
            J.y = q.y;
            J.perm = q.row_perm;
            J.svh = (size_t) nc_exl3_svh_off(q.type, q.n_in, q.n_out);
            J.suh = (size_t) nc_exl3_suh_off(q.type, q.n_in, q.n_out);
            J.n_in = q.n_in;
            J.n_out = q.n_out;
            J.relu2 = q.relu2 ? 1 : 0;
            J.x_stride = q.x_stride;
            J.y_stride = q.y_stride;
            // the split: enough slices of the inputs for want_blocks blocks, as far as the scratch goes
            const int ob = q.n_out / kCols;
            int       ns = 1;
            if (want_blocks > ob && part != nullptr) {
                ns = std::min(q.n_in / kCols, (want_blocks + ob - 1) / ob);
                const size_t row = (size_t) T * (size_t) q.n_out;
                const size_t fit = (part_floats - part_used) / row;
                if ((size_t) ns > fit) { ns = (int) fit; }
                if (ns < 2) { ns = 1; }
            }
            J.ns = ns;
            if (ns > 1) {
                J.part = part + part_used;
                part_used += (size_t) T * (size_t) ns * (size_t) q.n_out;
                rblocks += ob;
            }
            blocks += ob * ns;
            b.blk_end[n] = blocks;
            r.j[n] = J;
            r.blk_end[n] = rblocks;
            ++n;
        }
        for (int i = n; i < kNcDenseJobs; ++i) {   // (no block is past the last job: the kernels' search ends there)
            b.blk_end[i] = blocks;
            r.blk_end[i] = rblocks;
        }
        if (!dispatch_dense<RunDenseMv>(k2, b, blocks, s)) {
            throw nc::error("nc_exl3_gpu: dense K not covered");
        }
        if (rblocks > 0) {
            const dim3 grid((unsigned) rblocks, (unsigned) T);
            nc_dense_reduce_kernel<<<grid, kCols, 0, s>>>(r);
        }
    }
    NC_EXL3_CK(cudaGetLastError());
}

void exl3_gpu_launch_dense_rows(uint32_t type, const uint8_t* blob, int n_in, int n_out, const int32_t* row_perm,
                                uint16_t* dst_bf16, void* stream, int ob0, int n_ob) {
    if (n_ob < 0) { n_ob = n_out / kCols - ob0; }
    if (n_ob == 0) { return; }
    // (a strip of a permuted matrix is not a run of rows)
    if (!exl3_gpu_dense_supported(type, n_in, n_out) || ob0 < 0 || n_ob < 0 || ob0 + n_ob > n_out / kCols ||
        (row_perm != nullptr && n_ob != n_out / kCols) ||
        !dispatch_dense<RunDenseRows>(nc_exl3_k2(type), blob, (size_t) nc_exl3_svh_off(type, n_in, n_out),
                                      (size_t) nc_exl3_suh_off(type, n_in, n_out), n_in, n_out, row_perm, dst_bf16,
                                      ob0, n_ob, reinterpret_cast<cudaStream_t>(stream))) {
        throw nc::error("nc_exl3_gpu: dense matrix not covered (" + std::string(type_name(type)) + ", " +
                        std::to_string(n_in) + " -> " + std::to_string(n_out) + ")");
    }
    NC_EXL3_CK(cudaGetLastError());
}

}  // namespace nc

#endif  // NC_HAS_EXL3_GPU
'''
out = HEAD + "\n".join(core) + "\n" + TAIL
(root / "src/nemochonk/gpu/nc_exl3_gpu.cu").write_text(out)
print("lines", out.count("\n"), "core", len(core))
