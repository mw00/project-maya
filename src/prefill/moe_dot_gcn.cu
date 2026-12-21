// src/prefill/moe_dot_gcn.cu - HIP-only, gfx906 (the MI50 helpers): a prompt's expert products through the card's own
// v_dot4_i32_i8.  The experts of a product go into a launch a token tile (8 to 64 tokens), their table in the kernel's
// parameters: a block of four wavefronts takes tiles (an expert, 64 to 512 of its weight rows) from a list the host
// orders by tile.  A round covers 32 or 64 weights: the quantized activations, read a round ahead, are copied into shared
// memory and the weights are decoded once for the block (IQ2_S, IQ3_XXS and IQ3_S: their grid codebooks and sign planes
// into signed int8), their fields read a round ahead too; a lane holds two of its rows' decoded weights in registers
// against each token of its set.  The activations stay MMQ's q8_1 (its quantizer and its layout), so the product drops
// into the helper's prompt call beside MMQ's (MAYA_GLM_PF_DOT).
#if defined(__HIPCC__)
#include "maya/prefill/moe_dot_gcn.hpp"

#include "common.cuh"

#include "ggml.h"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace maya::prefill::gcn {
namespace {

constexpr int T_IQ2_S = GGML_TYPE_IQ2_S, T_IQ3_XXS = GGML_TYPE_IQ3_XXS, T_IQ3_S = GGML_TYPE_IQ3_S;
static_assert(sizeof(block_iq2_s) == 82 && sizeof(block_iq3_xxs) == 98 && sizeof(block_iq3_s) == 110,
              "the block layouts this file decodes");

__host__ __device__ constexpr int block_bytes(int t) { return t == T_IQ2_S ? 82 : t == T_IQ3_XXS ? 98 : 110; }

// A tile holds 8 times `B` tokens (the least padding of an expert's rows); the lanes of a wavefront split 64 ways: B
// token sets of 64 / B lanes, a lane holding its rows against the 8 tokens of its set.  RL is 4 where a block's decoded
// rows fit the shared memory of two blocks a compute unit (32 KB); IQ2_S's 8 KB codebook leaves room for fewer.
__host__ __device__ constexpr int rl_of(int t, int b) { return b >= 4 ? 4 : b == 2 ? (t == T_IQ2_S ? 2 : 4) : (t == T_IQ2_S ? 1 : 2); }

// A tile's shape and its shared memory, in 32-bit words: the codebook; the activations (8 words and 4 of padding a
// token and 32 weights, 16-byte reads); their scales; the decoded weights (8 and 4); their scales (two: an IQ2_S block
// has one for each 16 weights).
template <int T, int B>
struct Geom {
    static constexpr int RL = rl_of(T, B), A = 64 / B, TW = 8 * B, RW = A * RL, BR = 4 * RW, P = B >= 8 ? 2 : 1;
    static constexpr int NR = P * BR / 256;  // the rows a thread decodes a round
    static constexpr int GridW = T == T_IQ2_S ? 2048 : T == T_IQ3_S ? 512 : 256;
    static constexpr int oSx = GridW, oSdx = oSx + TW * P * 12, oSw = oSdx + TW * P, oSdw = oSw + P * BR * 12,
                         LdsW = oSdw + P * BR * 2;
};
static_assert(Geom<T_IQ2_S, 8>::LdsW <= 8192 && Geom<T_IQ2_S, 4>::LdsW <= 8192 && Geom<T_IQ2_S, 2>::LdsW <= 8192 &&
              Geom<T_IQ2_S, 1>::LdsW <= 8192 && Geom<T_IQ3_XXS, 8>::LdsW <= 8192 && Geom<T_IQ3_XXS, 4>::LdsW <= 8192 &&
              Geom<T_IQ3_XXS, 2>::LdsW <= 8192 && Geom<T_IQ3_XXS, 1>::LdsW <= 8192 && Geom<T_IQ3_S, 8>::LdsW <= 8192 &&
              Geom<T_IQ3_S, 4>::LdsW <= 8192 && Geom<T_IQ3_S, 2>::LdsW <= 8192 && Geom<T_IQ3_S, 1>::LdsW <= 8192,
              "two of a launch's blocks fit a compute unit's shared memory");

// Weight rows of a tile by the log2 of its token count / 8; the class (that log2) of an expert's rows.
__host__ __device__ constexpr int tile_rows(int t, int c) { return 4 * (64 >> c) * rl_of(t, 1 << c); }
__host__ __device__ constexpr int class_of(int rows) { return rows <= 8 ? 0 : rows <= 16 ? 1 : rows <= 32 ? 2 : 3; }

// One expert of a launch and where its tiles start; the launch's table, which travels in the kernel's parameters.
struct Piece {
    uint64_t w;     // the expert's weights
    int32_t lo, hi; // the activation rows it takes
    int32_t tofs;   // where its tiles start in the launch's list
};
constexpr int kMaxPieces = 128;
struct Table {
    Piece p[kMaxPieces];
    int32_t n;
};
static_assert(sizeof(Table) <= 4096, "the card takes 4 KB of kernel parameters");

__device__ __forceinline__ int dot4(int acc, uint32_t a, uint32_t b) {
    asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
    return acc;
}

// A chain's first four products: the constant zero as the old value is a full-rate form and saves the move a zeroed
// register would cost.
__device__ __forceinline__ int dot0(uint32_t a, uint32_t b) {
    int s;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(s) : "v"(a), "v"(b));
    return s;
}

// A row's two int sums against a token's scale, added into the accumulator: one statement, so it stays with its token.
__device__ __forceinline__ void tail2(float& o, int s, int s1, float dx, float dw0, float dw1) {
    float fs, fs1;
    asm volatile("v_cvt_f32_i32 %0, %3\n\tv_cvt_f32_i32 %1, %4\n\tv_mul_f32 %0, %0, %5\n\tv_mul_f32 %1, %1, %5\n\tv_fmac_f32 %2, %0, %6\n\tv_fmac_f32 %2, %1, %7"
                 : "=&v"(fs), "=&v"(fs1), "+v"(o) : "v"(s), "v"(s1), "v"(dx), "v"(dw0), "v"(dw1));
}

__device__ __forceinline__ void tail1(float& o, int s1, float dx, float dw0) {
    float fs;
    asm volatile("v_cvt_f32_i32 %0, %2\n\tv_mul_f32 %0, %0, %3\n\tv_fmac_f32 %1, %0, %4" : "=&v"(fs), "+v"(o) : "v"(s1), "v"(dx), "v"(dw0));
}

// Eight signs (a bit each) applied to eight codes: a set bit's byte is negated, two's complement.
__device__ __forceinline__ void signed8(uint32_t s, uint32_t& lo, uint32_t& hi) {
    const uint32_t u0 = ((s & 15u) * 0x00204081u) & 0x01010101u, u1 = ((s >> 4) * 0x00204081u) & 0x01010101u;  // 1 in a set bit's byte
    const unsigned long long u = (unsigned long long) u0 | (unsigned long long) u1 << 32;
    const unsigned long long n = (u << 8) - u;  // 255 in a set bit's byte
    lo = (lo ^ (uint32_t) n) + u0;
    hi = (hi ^ (uint32_t) (n >> 32)) + u1;
}

// A 32-bit field of a weight block, whose blocks are 2-byte aligned at best (82, 98 and 110 bytes apart).
__device__ __forceinline__ uint32_t load32(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

// What a row's 256-weight block holds for 32 of its weights (the ib32-th 32): read a round ahead of its decoding.
template <int T>
struct Fields;
template <>
struct Fields<T_IQ2_S> {
    unsigned short d;  // the block's scale
    uint32_t iq, sg;   // the 8-bit index and the sign byte of each of the 8 weights an eighth shares
    uint8_t qh, sc;    // the index's tenth and ninth bit, the scales of the two 16
};
template <>
struct Fields<T_IQ3_XXS> {
    unsigned short d;
    uint32_t aux, q0, q1;  // the signs and the scale of the 32, the two bytes an eighth's 4 weights share
};
template <>
struct Fields<T_IQ3_S> {
    unsigned short d;
    uint32_t sg, q0, q1;  // the sign byte of each eighth, the two bytes an eighth's 4 weights share
    uint8_t qh, sc;       // the ninth bit of each eighth's index, the scales of two 32s
};

template <int T>
__device__ __forceinline__ Fields<T> fetch32(const uint8_t* w, int ib32) {
    Fields<T> f{};
    f.d = *(const unsigned short*) w;
    if constexpr (T == T_IQ2_S) {
        f.iq = load32(w + 2 + 4 * ib32);
        f.sg = load32(w + 34 + 4 * ib32);
        f.qh = w[66 + ib32];
        f.sc = w[74 + ib32];
    } else if constexpr (T == T_IQ3_XXS) {
        f.aux = load32(w + 66 + 4 * ib32);
        f.q0 = load32(w + 2 + 8 * ib32);
        f.q1 = load32(w + 6 + 8 * ib32);
    } else {
        f.qh = w[66 + ib32];
        f.sg = load32(w + 74 + 4 * ib32);
        f.sc = w[106 + (ib32 >> 1)];
        f.q0 = load32(w + 2 + 8 * ib32);
        f.q1 = load32(w + 6 + 8 * ib32);
    }
    return f;
}

// The fields of 32 weights decoded: each weight a code of its grid with its sign applied (the l-th eighth in lo[l],
// hi[l]), and `dw`, the scale of the first 16 of the 32 and of the last 16 (`half`: which 32 of its 64 these are).
template <int T>
__device__ __forceinline__ void apply32(const Fields<T>& f, int half, const uint32_t* grid, uint32_t (&lo)[4], uint32_t (&hi)[4],
                                        float (&dw)[2]) {
    const float d = __half2float(*(const __half*) &f.d);
    if constexpr (T == T_IQ2_S) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 g = *(const uint2*) (grid + 2 * (((f.iq >> (8 * l)) & 255u) | ((f.qh << (8 - 2 * l)) & 0x300u)));
            lo[l] = g.x;
            hi[l] = g.y;
            signed8((f.sg >> (8 * l)) & 255u, lo[l], hi[l]);
        }
        dw[0] = d * (0.5f + (float) (f.sc & 15)) * 0.25f;
        dw[1] = d * (0.5f + (float) (f.sc >> 4)) * 0.25f;
    } else if constexpr (T == T_IQ3_XXS) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q = (l >> 1 ? f.q1 : f.q0) >> (16 * (l & 1));
            uint32_t s = (f.aux >> (7 * l)) & 127u;
            s |= (__builtin_popcount(s) & 1u) << 7;  // the eighth sign is the parity of the seven
            lo[l] = grid[q & 255u];
            hi[l] = grid[(q >> 8) & 255u];
            signed8(s, lo[l], hi[l]);
        }
        dw[0] = dw[1] = d * (0.5f + (float) (f.aux >> 28)) * 0.5f;
    } else {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q = (l >> 1 ? f.q1 : f.q0) >> (16 * (l & 1));
            lo[l] = grid[(q & 255u) | ((f.qh << (8 - 2 * l)) & 0x100u)];
            hi[l] = grid[((q >> 8) & 255u) | ((f.qh << (7 - 2 * l)) & 0x100u)];
            signed8((f.sg >> (8 * l)) & 255u, lo[l], hi[l]);
        }
        dw[0] = dw[1] = d * (1.0f + 2.0f * (float) ((f.sc >> (4 * half)) & 15));
    }
}

// One tile: the rt-th weight-row tile of an expert against its tt-th token tile, `tlo` its first activation row.
template <int T, int B>
__attribute__((device)) inline __attribute__((always_inline)) void tile_work(const Piece& pc, int rt, int tt, const uint8_t* xq,
                                          int nrows, int w_rows, int K, float* dst, int ld, uint32_t* sm) {
    using G = Geom<T, B>;
    constexpr int RL = G::RL, RB = RL == 1 ? 1 : 2, A = G::A, TW = G::TW, RW = G::RW, BR = G::BR, P = G::P, NR = G::NR;
    constexpr int oSx = G::oSx, oSdx = G::oSdx, oSw = G::oSw, oSdw = G::oSdw;
    const uint32_t* grid = sm;
    const int th = (int) threadIdx.x, lane = th & 63, wave = th >> 6;
    const int oct = lane / A, rqi = lane % A;
    const int tlo = pc.lo + tt * TW;
    const int nt = pc.hi - tlo < TW ? pc.hi - tlo : TW;
    const int nj = (nt - oct + B - 1) / B;  // the lane's tokens (oct + B*j) that lie in the tile
    const int row0 = wave * RW + rqi;
    constexpr int bsz = block_bytes(T);
    const uint8_t* W = (const uint8_t*) (uintptr_t) pc.w + (size_t) (rt * BR) * (K >> 8) * bsz;
    const uint8_t* roww[NR];  // the weight rows the thread decodes a round
    bool live[NR];            // whether each lies in the expert's matrix
    Fields<T> f[NR];          // their fields for the round to come
#pragma unroll
    for (int i = 0; i < NR; ++i) {
        const int rr = i * 256 + th;
        live[i] = rt * BR + rr % BR < w_rows;
        roww[i] = W + (size_t) (rr % BR) * (K >> 8) * bsz;
        if (live[i]) f[i] = fetch32<T>(roww[i], (rr / BR) & 7);
    }
    const int xt = th / (2 * P), xp = th % (2 * P);  // the thread's piece of the activations: token xt's 16 weights xp
    const uint8_t* xblk = xq + ((size_t) tlo + xt) * 144;
    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
    float dxv = 0.f;
    const auto stage = [&](int k0) {  // a round's piece into registers: the 256 threads cover the 256 a round has at most
        if (th < TW * 2 * P && xt < nt) {
            const uint8_t* blk = xblk + (size_t) (k0 >> 7) * nrows * 144;
            xv = *(const uint4*) (blk + 16 + (k0 & 127) + 32 * (xp >> 1) + 16 * (xp & 1));
            dxv = *(const float*) (blk + ((k0 & 127) >> 3) + 4 * (xp >> 1));
        }
    };
    stage(0);
    float out[8][RL] = {};
    for (int k0 = 0; k0 < K; k0 += 32 * P) {
        if (th < TW * 2 * P) {  // the round's activations, read a round ago
            uint32_t* xs = sm + oSx + (xt * P + (xp >> 1)) * 12 + 4 * (xp & 1);
            *(uint2*) xs = make_uint2(xv.x, xv.y);
            *(uint2*) (xs + 2) = make_uint2(xv.z, xv.w);
            if ((xp & 1) == 0) ((float*) (sm + oSdx))[xt * P + (xp >> 1)] = dxv;
        }
#pragma unroll
        for (int i = 0; i < NR; ++i) {  // the round's weights, from the fields read a round ago
            uint32_t lo[4] = {}, hi[4] = {};
            float dw[2] = {0.f, 0.f};
            const int rr = i * 256 + th;
            if (live[i]) apply32<T>(f[i], ((k0 >> 5) + rr / BR) & 1, grid, lo, hi, dw);
            uint32_t* sw = sm + oSw + rr * 12;
            *(uint4*) sw = make_uint4(lo[0], hi[0], lo[1], hi[1]);
            *(uint4*) (sw + 4) = make_uint4(lo[2], hi[2], lo[3], hi[3]);
            ((float*) (sm + oSdw))[rr * 2] = dw[0];
            ((float*) (sm + oSdw))[rr * 2 + 1] = dw[1];
        }
        __syncthreads();
        if (k0 + 32 * P < K) {  // the next round's activations and fields, read now that this round's are used: under the compute
            stage(k0 + 32 * P);
#pragma unroll
            for (int i = 0; i < NR; ++i)
                if (live[i])
                    f[i] = fetch32<T>(roww[i] + (size_t) ((k0 + 32 * P) >> 8) * bsz, (((k0 + 32 * P) >> 5) + (i * 256 + th) / BR) & 7);
        }
        const uint32_t* wrow = sm + oSw + row0 * 12;
        const float* sdw = (const float*) (sm + oSdw) + row0 * 2;
        const uint32_t* xrow = sm + oSx + oct * P * 12;
        const float* sdx = (const float*) (sm + oSdx) + oct * P;
#pragma unroll
        for (int p = 0; p < P; ++p) {
#pragma unroll
            for (int m0 = 0; m0 < RL; m0 += RB) {
                uint4 wa[RB], wb[RB];  // two rows' 32 decoded weights (the first 16, the last 16), read once against the tokens
                float dw[RB][2] = {};
#pragma unroll
                for (int m = 0; m < RB; ++m) {
                    const uint32_t* wp = wrow + (p * BR + A * (m0 + m)) * 12;
                    wa[m] = *(const uint4*) wp;
                    wb[m] = *(const uint4*) (wp + 4);
                    dw[m][0] = sdw[(p * BR + A * (m0 + m)) * 2];
                    if constexpr (T == T_IQ2_S) dw[m][1] = sdw[(p * BR + A * (m0 + m)) * 2 + 1];
                }
                uint4 a = *(const uint4*) (xrow + p * 12), b = *(const uint4*) (xrow + p * 12 + 4);  // a token's 32 quantized activations, read a token ahead
                float dx = sdx[p];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j >= nj) break;
                    uint4 a2 = a, b2 = b;
                    float dx2 = dx;
                    if (j + 1 < 8) {
                        const uint32_t* xl = xrow + (B * (j + 1) * P + p) * 12;
                        a2 = *(const uint4*) xl, b2 = *(const uint4*) (xl + 4);
                        dx2 = sdx[B * (j + 1) * P + p];
                    }
                    asm volatile("" ::: "memory");
#pragma unroll
                    for (int m = 0; m < RB; ++m) {
                        int s = dot0(wa[m].x, a.x);
                        s = dot4(s, wa[m].y, a.y);
                        s = dot4(s, wa[m].z, a.z);
                        s = dot4(s, wa[m].w, a.w);
                        int s1 = T == T_IQ2_S ? dot0(wb[m].x, b.x) : dot4(s, wb[m].x, b.x);  // IQ2_S: a scale for each 16 weights
                        s1 = dot4(s1, wb[m].y, b.y);
                        s1 = dot4(s1, wb[m].z, b.z);
                        s1 = dot4(s1, wb[m].w, b.w);
                        if constexpr (T == T_IQ2_S) tail2(out[j][m0 + m], s, s1, dx, dw[m][0], dw[m][1]);
                        else tail1(out[j][m0 + m], s1, dx, dw[m][0]);
                    }
                    a = a2, b = b2, dx = dx2;
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j >= nj) break;
        float* drow = dst + (size_t) (tlo + oct + B * j) * ld + rt * BR + row0;
#pragma unroll
        for (int m = 0; m < RL; ++m)
            if (rt * BR + row0 + A * m < w_rows) drow[A * m] = out[j][m];
    }
}

// The tiles [t0, t1) of one class of token tile, a block taking them round-robin.
template <int T, int B>
__attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 256), amdgpu_waves_per_eu(2)))
dot_kernel(Table tab, int t0, int t1, const uint8_t* xq, int nrows, int w_rows, int K, float* dst, int ld) {
    extern __attribute__((shared)) __attribute__((aligned(16))) uint32_t sm[];
    constexpr int G = Geom<T, B>::GridW, TR = tile_rows(T, B == 1 ? 0 : B == 2 ? 1 : B == 4 ? 2 : 3);
    const uint32_t* g = T == T_IQ2_S ? (const uint32_t*) iq2s_grid
                        : T == T_IQ3_S ? (const uint32_t*) iq3s_grid
                                       : (const uint32_t*) iq3xxs_grid;
    for (int i = 4 * (int) threadIdx.x; i < G; i += 1024) *(uint4*) (sm + i) = *(const uint4*) (g + i);
    __syncthreads();
    for (int t = t0 + blockIdx.x; t < t1; t += gridDim.x) {
        int a = 0, b = tab.n;
        while (b - a > 1) {
            const int m = (a + b) >> 1;
            if (tab.p[m].tofs <= t) a = m;
            else b = m;
        }
        const Piece pc = tab.p[a];
        const int q = t - pc.tofs, nr = (w_rows + TR - 1) / TR;
        tile_work<T, B>(pc, q % nr, q / nr, xq, nrows, w_rows, K, dst, ld, sm);
    }
}

struct Device {
    bool ready = false, ok = false;
    int sms = 0;
};

bool probe(Device& d, int dev) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    if (std::strncmp(prop.gcnArchName, "gfx906", 6) != 0) return false;
    if (hipDeviceGetAttribute(&d.sms, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return d.sms > 0;
}

Device& device() {
    static Device devices[32];
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 32) {
        (void) hipGetLastError();
        static Device none;
        return none;
    }
    Device& d = devices[dev];
    if (!d.ready) {
        d.ready = true;
        d.ok = probe(d, dev);
    }
    return d;
}

template <int T, int B>
bool launch(const Table& tab, int t0, int t1, const void* xq, int64_t rows, int64_t w_rows, int64_t w_cols, float* dst, int64_t ld_dst,
            hipStream_t s) {
    if (t1 <= t0) return true;
    const unsigned grid = (unsigned) std::min<int>(t1 - t0, 2 * device().sms);
    const size_t shared = 4 * (size_t) Geom<T, B>::LdsW;
    dot_kernel<T, B><<<grid, 256, shared, s>>>(tab, t0, t1, (const uint8_t*) xq, (int) rows, (int) w_rows, (int) w_cols, dst,
                                            (int) ld_dst);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        std::fprintf(stderr, "prefill dot (gcn): the product's launch: %s\n", hipGetErrorString(e));
        return false;
    }
    return true;
}

template <int T>
bool launch(int c, const Table& tab, int t0, int t1, const void* xq, int64_t rows, int64_t w_rows, int64_t w_cols, float* dst, int64_t ld_dst,
            hipStream_t s) {
    return c == 0 ? launch<T, 1>(tab, t0, t1, xq, rows, w_rows, w_cols, dst, ld_dst, s)
         : c == 1 ? launch<T, 2>(tab, t0, t1, xq, rows, w_rows, w_cols, dst, ld_dst, s)
         : c == 2 ? launch<T, 4>(tab, t0, t1, xq, rows, w_rows, w_cols, dst, ld_dst, s)
                  : launch<T, 8>(tab, t0, t1, xq, rows, w_rows, w_cols, dst, ld_dst, s);
}

}  // namespace

bool available() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_PF_DOT");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on && device().ok;
}

bool supported(int t) { return (t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S) && available(); }

bool product(int t, const Expert* experts, int n, const void* xq, int64_t rows, int64_t w_rows, int64_t w_cols,
             float* dst, int64_t ld_dst, void* stream) {
    if (n <= 0 || !supported(t) || w_cols <= 0 || w_cols % 256 != 0 || w_cols > (1 << 24) || w_rows <= 0 || w_rows > (1 << 26) ||
        rows <= 0 || rows > 0x7fffffffLL)
        return false;
    std::vector<int> order[4];
    for (int i = 0; i < n; ++i) {
        const int64_t r = (int64_t) experts[i].hi - experts[i].lo;
        if (r > 0) order[class_of((int) std::min<int64_t>(r, 64))].push_back(i);
    }
    const hipStream_t s = (hipStream_t) stream;
    int at[4] = {};
    for (bool more = true; more;) {
        Table tab{};
        int tlo[4] = {}, ntiles = 0;
        for (int c = 0; c < 4 && tab.n < kMaxPieces; ++c) {
            tlo[c] = ntiles;
            for (; at[c] < (int) order[c].size() && tab.n < kMaxPieces; ++at[c]) {
                const Expert& e = experts[order[c][at[c]]];
                const int64_t r = (int64_t) e.hi - e.lo;
                tab.p[tab.n++] = {(uint64_t) (uintptr_t) e.w, e.lo, e.hi, ntiles};
                ntiles += (int) ((r + (8 << c) - 1) / (8 << c)) * (int) ((w_rows + tile_rows(t, c) - 1) / tile_rows(t, c));
            }
        }
        more = tab.n == kMaxPieces;
        if (tab.n == 0) break;
        for (int c = 0; c < 4; ++c) {
            const int thi = c == 3 ? ntiles : tlo[c + 1];
            const bool ok = t == T_IQ2_S ? launch<T_IQ2_S>(c, tab, tlo[c], thi, xq, rows, w_rows, w_cols, dst, ld_dst, s)
                            : t == T_IQ3_XXS ? launch<T_IQ3_XXS>(c, tab, tlo[c], thi, xq, rows, w_rows, w_cols, dst, ld_dst, s)
                                             : launch<T_IQ3_S>(c, tab, tlo[c], thi, xq, rows, w_rows, w_cols, dst, ld_dst, s);
            if (!ok) return false;
        }
    }
    return true;
}

}  // namespace maya::prefill::gcn
#endif
