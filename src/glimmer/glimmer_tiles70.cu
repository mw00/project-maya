// engine/src/glimmer/glimmer_tiles70.cu - low-bit weight kernels for Volta (sm_70), see glimmer_tiles70.hpp
#include "glimmer_tiles70.hpp"

#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <mma.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strata::glimmer::tiles70 {
namespace {

// Fragments hold W / 64, as in glimmer_v70.cu: the multipliers stay finite in f16.
constexpr float kDown = kDequantScale;

// hdr: header lines; pl: payload lines per 128 elements; table: 32-bit words of the lookup table in shared memory;
// mult: (largest) factor between d * integer scale and the f16 multiplier, for the range check.
template <Kind K> struct Fmt;
template <> struct Fmt<kIQ3S>   { static constexpr int hdr = 1, pl = 3, table = 512;  static constexpr float c = 1.0f; };
template <> struct Fmt<kIQ3XXS> { static constexpr int hdr = 1, pl = 3, table = 256;  static constexpr float c = 0.25f; };
template <> struct Fmt<kIQ2S>   { static constexpr int hdr = 2, pl = 2, table = 2048; static constexpr float c = 0.125f; };
template <> struct Fmt<kIQ2XS>  { static constexpr int hdr = 1, pl = 2, table = 1024; static constexpr float c = 0.125f; };
template <> struct Fmt<kIQ2XXS> { static constexpr int hdr = 1, pl = 2, table = 512;  static constexpr float c = 0.125f; };
template <> struct Fmt<kQ3K>    { static constexpr int hdr = 1, pl = 3, table = 0;    static constexpr float c = 1.0f; };
template <> struct Fmt<kQ2K>    { static constexpr int hdr = 2, pl = 2, table = 0;    static constexpr float c = 1.0f; };
template <> struct Fmt<kIQ4XS>  { static constexpr int hdr = 1, pl = 4, table = 256;  static constexpr float c = 1.0f; };
template <> struct Fmt<kIQ1>    { static constexpr int hdr = 1, pl = 4, table = 256;  static constexpr float c = 0.125f; };
template <> struct Fmt<kQ8>     { static constexpr int hdr = 1, pl = 8, table = 0;    static constexpr float c = 1.0f; };

template <Kind K> constexpr int lines() { return Fmt<K>::hdr + 2 * Fmt<K>::pl; }

template <class F> auto with_kind(Kind k, F&& f) {
    switch (k) {
        case kIQ3S:   return f(std::integral_constant<Kind, kIQ3S>{});
        case kIQ3XXS: return f(std::integral_constant<Kind, kIQ3XXS>{});
        case kIQ2S:   return f(std::integral_constant<Kind, kIQ2S>{});
        case kIQ2XS:  return f(std::integral_constant<Kind, kIQ2XS>{});
        case kIQ2XXS: return f(std::integral_constant<Kind, kIQ2XXS>{});
        case kQ3K:    return f(std::integral_constant<Kind, kQ3K>{});
        case kQ2K:    return f(std::integral_constant<Kind, kQ2K>{});
        case kIQ4XS:  return f(std::integral_constant<Kind, kIQ4XS>{});
        case kIQ1:    return f(std::integral_constant<Kind, kIQ1>{});
        case kQ8:     return f(std::integral_constant<Kind, kQ8>{});
        default:      throw std::invalid_argument("glimmer tiles70: no such format");
    }
}

struct Segs {
    const uint8_t* w[4];
    float* y[4];
    int n[4];
};

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("glimmer tiles70 ") + what + ": " + cudaGetErrorString(e));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#define GLIMMER_TILES70_DEVICE 1
#endif

struct Head { uint32_t a[4], b[4]; };

__device__ __forceinline__ float f16_lo(uint32_t v) {
    half2 h;
    *reinterpret_cast<uint32_t*>(&h) = v;
    return __low2float(h);
}
__device__ __forceinline__ half2 as_half2(uint32_t v) { return *reinterpret_cast<half2*>(&v); }
__device__ __forceinline__ half2 splat(float v) { return __float2half2_rn(v); }
__device__ __forceinline__ uint32_t rot_to(uint32_t v, int from, int to) { return to >= from ? v << (to - from) : v >> (from - to); }

template <Kind K> __device__ __forceinline__ Head load_head(const uint8_t* p) {
    Head h{};
    *reinterpret_cast<int4*>(h.a) = *reinterpret_cast<const int4*>(p);
    if (Fmt<K>::hdr == 2) *reinterpret_cast<int4*>(h.b) = *reinterpret_cast<const int4*>(p + 256);
    return h;
}
template <Kind K> __device__ __forceinline__ void load_payload(const uint8_t* p, int half, uint32_t (&q)[4 * Fmt<K>::pl]) {
#pragma unroll
    for (int i = 0; i < Fmt<K>::pl; ++i)
        *reinterpret_cast<int4*>(&q[4 * i]) = *reinterpret_cast<const int4*>(p + (Fmt<K>::hdr + half * Fmt<K>::pl + i) * 256);
}

// Elements 128 half + 16 g .. + 15 of a row, times kDown, as eight pairs: pair t holds elements 4 (t / 2) + t % 2 and that + 2
// (the order of v70::to_f16_perm). half and g are constants after unrolling.
template <Kind K>
__device__ __forceinline__ void decode16(const Head& h, const uint32_t (&q)[4 * Fmt<K>::pl], int half, int g,
                                         const uint32_t* tab, half2* out) {
    const int u = 8 * half + g;                       // the group of 16 in the superblock
    if constexpr (K == kIQ3S || K == kIQ3XXS || K == kIQ2S || K == kIQ2XS || K == kIQ2XXS) {
        constexpr bool k3 = K == kIQ3S || K == kIQ3XXS;
        const int s = k3 ? int(h.a[1] >> (4 * (u >> 1))) & 15 : int(h.a[1 + half] >> (4 * g)) & 15;
        const half2 sc = splat(f16_lo(h.a[0]) * float(2 * s + 1) * (Fmt<K>::c * 1048576.0f * kDown));   // values: n << 4
        const uint32_t sg = q[(k3 ? 8 : 4) + (g >> 1)] << (8 * (g & 1));
        uint32_t v[4];
        if constexpr (k3) {
            const uint32_t w = q[g], hi = h.a[2 + half] >> (4 * g);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t ix = (w >> (8 * i)) & 255u;
                if (K == kIQ3S) ix |= ((hi >> i) & 1u) << 8;
                v[i] = tab[ix];
            }
        } else {
            const uint32_t w = q[g >> 1] >> (16 * (g & 1));
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint32_t ix = (w >> (8 * i)) & 255u;
                if (K == kIQ2S) ix |= ((h.b[half] >> (4 * g + 2 * i)) & 3u) << 8;
                if (K == kIQ2XS) ix |= ((h.a[3] >> (2 * u + i)) & 1u) << 8;
                const uint2 e = reinterpret_cast<const uint2*>(tab)[ix];
                v[2 * i] = e.x;
                v[2 * i + 1] = e.y;
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t a = ((v[i] << 4) & 0x03F003F0u) | ((sg << (2 * i)) & 0x80008000u);
            const uint32_t b = ((v[i] >> 4) & 0x03F003F0u) | ((sg << (2 * i + 1)) & 0x80008000u);
            out[2 * i] = __hmul2(as_half2(a), sc);
            out[2 * i + 1] = __hmul2(as_half2(b), sc);
        }
    } else if constexpr (K == kQ3K) {
        const int s = int(u < 15 ? h.a[1 + u / 5] >> (6 * (u % 5)) : h.a[0] >> 16) & 63;
        const float d = f16_lo(h.a[0]) * float(s - 32);
        const half2 sc = splat(d * (131072.0f * kDown)), mn = splat(d * (-4.0f * kDown));                 // values: n << 7
        const uint32_t w = q[g], hi = q[8 + (g >> 1)] >> (8 * (g & 1));
#pragma unroll
        for (int t = 0; t < 8; ++t)
            out[t] = __hfma2(as_half2((rot_to(w, 2 * t, 7) & 0x01800180u) | (rot_to(hi, t, 9) & 0x02000200u)), sc, mn);
    } else if constexpr (K == kQ2K) {
        const uint32_t s = h.b[u >> 2] >> (8 * (u & 3));
        const half2 sc = splat(f16_lo(h.a[0]) * float(s & 15u) * (65536.0f * kDown));                     // values: n << 8
        const half2 mn = splat(-f16_lo(h.a[1]) * float((s >> 4) & 15u) * kDown);
#pragma unroll
        for (int t = 0; t < 8; ++t) out[t] = __hfma2(as_half2(rot_to(q[g], 2 * t, 8) & 0x03000300u), sc, mn);
    } else if constexpr (K == kIQ4XS || K == kIQ1) {
        const int s = K == kIQ4XS ? int(int8_t(h.a[1 + half] >> (8 * (g >> 1)))) : 2 * (int(h.a[1 + half] >> (4 * g)) & 15) + 1;
        const half2 sc = splat(f16_lo(h.a[0]) * float(s) * (Fmt<K>::c * 1024.0f * kDown));                // table: value / 1024
#pragma unroll
        for (int t = 0; t < 8; ++t) out[t] = __hmul2(as_half2(tab[(q[2 * g + (t >> 2)] >> (8 * (t & 3))) & 255u]), sc);
    } else {
        const float d = f16_lo(h.a[u >> 2] >> (16 * ((u >> 1) & 1)));
        const half2 sc = splat(d * (4194304.0f * kDown)), mn = splat(d * (-128.0f * kDown));              // values: (n + 128) << 2
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t v = q[4 * g + i];
            out[2 * i] = __hfma2(as_half2((v << 2) & 0x03FC03FCu), sc, mn);
            out[2 * i + 1] = __hfma2(as_half2((v >> 6) & 0x03FC03FCu), sc, mn);
        }
    }
}

// Constant indices only: a runtime index into the parameter arrays would copy them to local memory.
__device__ __forceinline__ bool find_seg(const Segs& sg, int nseg, int& tile, const uint8_t*& w, float*& y, int& n) {
    w = nullptr; y = nullptr; n = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (w == nullptr && i < nseg) {
            const int nt = sg.n[i] / 16;
            if (tile < nt) { w = sg.w[i]; y = sg.y[i]; n = sg.n[i]; }
            else tile -= nt;
        }
    }
    return w != nullptr;
}

template <int N> __device__ __forceinline__ void stage_table(uint32_t* s, const uint32_t* __restrict__ g) {
    for (int i = int(threadIdx.x); i < N / 4; i += int(blockDim.x))
        reinterpret_cast<int4*>(s)[i] = reinterpret_cast<const int4*>(g)[i];
}

// ---- 1..16 columns on the fp16 tensor cores; a Volta matrix_a fragment gives each lane 16 consecutive k of one row.
// kWarps warps (tiles) of a block share the staged activations and the lookup table.
template <Kind K, int kWarps>
__global__ void __launch_bounds__(kWarps * 32) k_block(Segs sg, int nseg, int tiles, const __half* __restrict__ x, int n_in,
                                               int ncols, int splits, const uint32_t* __restrict__ table) {
#ifdef GLIMMER_TILES70_DEVICE
    using namespace nvcuda;
    using FragA = wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>;
    using FragB = wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major>;
    constexpr int kLd = 256 + 8, kSb = lines<K>() * 256;
    __shared__ __align__(16) half s_x[16][kLd];
    __shared__ __align__(16) float s_c[kWarps][256];
    __shared__ __align__(16) uint32_t s_t[Fmt<K>::table + 4];
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int r = ((lane >> 4) & 1) * 4 + ((lane >> 2) & 1) * 8 + (lane & 3);
    stage_table<Fmt<K>::table>(s_t, table);
    int tile = int(blockIdx.x) * kWarps + warp;
    const uint8_t* w; float* y; int n_out;
    const bool ok = tile < tiles && find_seg(sg, nseg, tile, w, y, n_out);
    const int nsb = n_in / 256, per = (nsb + splits - 1) / splits;
    const int sb0 = int(blockIdx.y) * per, sb1 = min(nsb, sb0 + per);
    const uint8_t* tw = ok ? w + size_t(tile) * nsb * kSb + r * 16 : nullptr;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.0f);
    Head hd{}, hn{};
    uint32_t q[4 * Fmt<K>::pl] = {}, qn[4 * Fmt<K>::pl] = {};
    if (ok && sb0 < sb1) { hn = load_head<K>(tw + size_t(sb0) * kSb); load_payload<K>(tw + size_t(sb0) * kSb, 0, qn); }
    for (int sb = sb0; sb < sb1; ++sb) {
        __syncthreads();
        for (int i = tid; i < 512; i += kWarps * 32) {
            const int col = i >> 5, k8 = (i & 31) * 8;
            *reinterpret_cast<int4*>(&s_x[col][k8]) = (col < ncols)
                ? *reinterpret_cast<const int4*>(x + size_t(col) * n_in + sb * 256 + k8) : make_int4(0, 0, 0, 0);
        }
        __syncthreads();
        if (!ok) continue;
        const uint8_t* p = tw + size_t(sb) * kSb;
        hd = hn;
        if (sb + 1 < sb1) hn = load_head<K>(p + kSb);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int i = 0; i < 4 * Fmt<K>::pl; ++i) q[i] = qn[i];
            if (half == 0) load_payload<K>(p, 1, qn);          // in flight while this half is multiplied
            else if (sb + 1 < sb1) load_payload<K>(p + kSb, 0, qn);
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                FragA fa;
                FragB fb;
                decode16<K>(hd, q, half, g, s_t, reinterpret_cast<half2*>(&fa.x[0]));
                wmma::load_matrix_sync(fb, &s_x[0][128 * half + 16 * g], kLd);
                wmma::mma_sync(c, fa, fb, c);
            }
        }
    }
    if (!ok) return;
    wmma::store_matrix_sync(s_c[warp], c, 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) {
        const int rr = i & 15, col = i >> 4;
        if (col < ncols) {
            float* d = y + size_t(col) * n_out + tile * 16 + rr;
            const float v = s_c[warp][rr * 16 + col] * (1.0f / kDown);
            if (splits > 1) atomicAdd(d, v);
            else *d = v;
        }
    }
#endif
}

// A block takes one tile of 16 rows x 256 elements, a thread 16 consecutive elements of a row.
template <Kind K>
__global__ void __launch_bounds__(256) k_dequant(const uint8_t* __restrict__ w, __half* __restrict__ dst, int n_in,
                                                 const uint32_t* __restrict__ table) {
    __shared__ __align__(16) uint32_t s_t[Fmt<K>::table + 4];
    if (Fmt<K>::table > 0) { stage_table<Fmt<K>::table>(s_t, table); __syncthreads(); }
    const int u = threadIdx.x & 15, r = threadIdx.x >> 4, nsb = n_in / 256;
    const int tile = int(blockIdx.x) / nsb, sb = int(blockIdx.x) % nsb;
    const uint8_t* p = w + size_t(blockIdx.x) * (lines<K>() * 256) + r * 16;
    const Head h = load_head<K>(p);
    uint32_t q[4 * Fmt<K>::pl];
    load_payload<K>(p, u >> 3, q);
    half2 o[8] = {};
#pragma unroll
    for (int half = 0; half < 2; ++half)
#pragma unroll
        for (int g = 0; g < 8; ++g)
            if (u == 8 * half + g) decode16<K>(h, q, half, g, s_t, o);
    int4 out[2];
    half2* e = reinterpret_cast<half2*>(out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t a = *reinterpret_cast<const uint32_t*>(&o[2 * i]), b = *reinterpret_cast<const uint32_t*>(&o[2 * i + 1]);
        e[2 * i] = as_half2((a & 0xFFFFu) | (b << 16));
        e[2 * i + 1] = as_half2((a >> 16) | (b & 0xFFFF0000u));
    }
    int4* y = reinterpret_cast<int4*>(dst + (size_t(tile) * 16 + r) * n_in + sb * 256 + 16 * u);
    y[0] = out[0];
    y[1] = out[1];
}

// ---- Lookup tables: the ggml grids (bytes), and for the 4-bit codes the pair of f16 values of a byte.
const int8_t kIq1Values[6] = {-9, -7, -1, 1, 7, 9};   // 8 * grid +- 1

const uint32_t* table_for(Kind k) {
    static std::mutex mu;
    static uint32_t* tab[16][16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(mu);
    uint32_t*& t = tab[dev & 15][int(k)];
    const int words = with_kind(k, [](auto K) { return Fmt<decltype(K)::value>::table; });
    if (t != nullptr || words == 0) return t;
    std::vector<uint32_t> h(static_cast<size_t>(words));
    if (k == kIQ3S) std::memcpy(h.data(), iq3s_grid, h.size() * 4);
    else if (k == kIQ3XXS) std::memcpy(h.data(), iq3xxs_grid, h.size() * 4);
    else if (k == kIQ2S) std::memcpy(h.data(), iq2s_grid, h.size() * 4);
    else if (k == kIQ2XS) std::memcpy(h.data(), iq2xs_grid, h.size() * 4);
    else if (k == kIQ2XXS) std::memcpy(h.data(), iq2xxs_grid, h.size() * 4);
    else {
        for (int i = 0; i < 256; ++i) {
            auto val = [&](int c) { return k == kIQ4XS ? float(kvalues_iq4nl[c]) : c < 6 ? float(kIq1Values[c]) : 0.0f; };
            const __half2 p = __floats2half2_rn(val(i & 15) / 1024.0f, val(i >> 4) / 1024.0f);
            std::memcpy(&h[static_cast<size_t>(i)], &p, 4);
        }
    }
    if (cudaMalloc(&t, h.size() * 4) != cudaSuccess || cudaMemcpy(t, h.data(), h.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error("glimmer tiles70: no memory for a lookup table");
    return t;
}

// ---- Host-side packing: one row's superblock (GGUF block) to its 16-byte pieces ln[line].
inline int pair_of(int e) { return 2 * ((e & 15) >> 2) + (e & 1); }   // the pair t of element e in its group
inline int high_of(int e) { return (e >> 1) & 1; }                    // and its half of the pair

inline void put_signs(uint32_t* w, const uint8_t* s, int base) {      // s: 16 sign bytes of 128 elements; w: 4 words
    for (int e = 0; e < 128; ++e)
        if (s[(base + e) >> 3] >> (e & 7) & 1) w[e >> 5] |= 1u << (15 - (8 * ((e >> 4) & 1) + pair_of(e)) + 16 * high_of(e));
}

bool pack_sb(Kind k, int type, const uint8_t* s, uint32_t (*ln)[4]) {
    float top = 0.0f;                                                 // largest f16 multiplier
    auto f16 = [](const void* p) { __half h; std::memcpy(&h, p, 2); return std::fabs(__half2float(h)); };
    auto u16 = [](const void* p) { uint16_t v; std::memcpy(&v, p, 2); return uint32_t(v); };
    switch (k) {
        case kIQ3S: {
            const auto* b = reinterpret_cast<const block_iq3_s*>(s);
            ln[0][0] = u16(&b->d);
            std::memcpy(&ln[0][1], b->scales, 4);
            std::memcpy(&ln[0][2], b->qh, 8);
            for (int h = 0; h < 2; ++h) { std::memcpy(ln[1 + 3 * h], b->qs + 32 * h, 32); put_signs(ln[3 + 3 * h], b->signs, 128 * h); }
            top = f16(&b->d) * 31.0f * 16384.0f;
            break;
        }
        case kIQ3XXS: {
            const auto* b = reinterpret_cast<const block_iq3_xxs*>(s);
            ln[0][0] = u16(&b->d);
            uint8_t sg[32];
            for (int i = 0; i < 8; ++i) {
                uint32_t a;
                std::memcpy(&a, b->qs + 64 + 4 * i, 4);
                ln[0][1] |= (a >> 28) << (4 * i);
                for (int l = 0; l < 4; ++l) sg[4 * i + l] = ksigns_iq2xs[(a >> (7 * l)) & 127];
            }
            for (int h = 0; h < 2; ++h) { std::memcpy(ln[1 + 3 * h], b->qs + 32 * h, 32); put_signs(ln[3 + 3 * h], sg, 128 * h); }
            top = f16(&b->d) * 31.0f * 4096.0f;
            break;
        }
        case kIQ2S: {
            const auto* b = reinterpret_cast<const block_iq2_s*>(s);
            ln[0][0] = u16(&b->d);
            std::memcpy(&ln[0][1], b->scales, 8);
            std::memcpy(&ln[1][0], b->qh, 8);
            for (int h = 0; h < 2; ++h) { std::memcpy(ln[2 + 2 * h], b->qs + 16 * h, 16); put_signs(ln[3 + 2 * h], b->qs + 32, 128 * h); }
            top = f16(&b->d) * 31.0f * 2048.0f;
            break;
        }
        case kIQ2XS: case kIQ2XXS: {
            uint8_t ix[32], sg[32];
            const void* d;
            if (k == kIQ2XS) {
                const auto* b = reinterpret_cast<const block_iq2_xs*>(s);
                d = &b->d;
                std::memcpy(&ln[0][1], b->scales, 8);
                for (int i = 0; i < 32; ++i) {
                    ix[i] = uint8_t(b->qs[i]);
                    ln[0][3] |= uint32_t((b->qs[i] >> 8) & 1) << i;
                    sg[i] = ksigns_iq2xs[b->qs[i] >> 9];
                }
            } else {
                const auto* b = reinterpret_cast<const block_iq2_xxs*>(s);
                d = &b->d;
                for (int i = 0; i < 8; ++i) {
                    uint32_t a[2];
                    std::memcpy(a, reinterpret_cast<const uint8_t*>(b->qs) + 8 * i, 8);
                    ln[0][1 + i / 4] |= ((a[1] >> 28) * 17u) << (8 * (i & 3));
                    std::memcpy(ix + 4 * i, a, 4);
                    for (int l = 0; l < 4; ++l) sg[4 * i + l] = ksigns_iq2xs[(a[1] >> (7 * l)) & 127];
                }
            }
            ln[0][0] = u16(d);
            for (int h = 0; h < 2; ++h) { std::memcpy(ln[1 + 2 * h], ix + 16 * h, 16); put_signs(ln[2 + 2 * h], sg, 128 * h); }
            top = f16(d) * 31.0f * 2048.0f;
            break;
        }
        case kQ3K: {
            const auto* b = reinterpret_cast<const block_q3_K*>(s);
            ln[0][0] = u16(&b->d);
            for (int u = 0; u < 16; ++u) {
                const uint32_t lo = u < 8 ? b->scales[u] & 15 : b->scales[u - 8] >> 4;
                const uint32_t sc = lo | ((b->scales[8 + (u & 3)] >> (2 * (u >> 2))) & 3u) << 4;
                if (u < 15) ln[0][1 + u / 5] |= sc << (6 * (u % 5));
                else ln[0][0] |= sc << 16;
            }
            for (int e = 0; e < 256; ++e) {
                const int h = e >> 7, j = (e & 127) >> 5, l = e & 31, g = (e & 127) >> 4, t = pair_of(e), hi = 16 * high_of(e);
                ln[1 + 3 * h + (g >> 2)][g & 3] |= uint32_t((b->qs[32 * h + l] >> (2 * j)) & 3) << (2 * t + hi);
                ln[3 + 3 * h][g >> 1] |= uint32_t((b->hmask[l] >> (4 * h + j)) & 1) << (8 * (g & 1) + t + hi);
            }
            top = f16(&b->d) * 32.0f * 2048.0f;
            break;
        }
        case kQ2K: {
            const auto* b = reinterpret_cast<const block_q2_K*>(s);
            ln[0][0] = u16(&b->d);
            ln[0][1] = u16(&b->dmin);
            std::memcpy(ln[1], b->scales, 16);
            for (int e = 0; e < 256; ++e) {
                const int h = e >> 7, j = (e & 127) >> 5, l = e & 31, g = (e & 127) >> 4;
                ln[2 + 2 * h + (g >> 2)][g & 3] |= uint32_t((b->qs[32 * h + l] >> (2 * j)) & 3) << (2 * pair_of(e) + 16 * high_of(e));
            }
            top = std::max(f16(&b->d) * 15.0f * 1024.0f, f16(&b->dmin) * 15.0f * kDown);
            break;
        }
        case kIQ4XS: case kIQ1: {
            uint8_t code[256];
            if (k == kIQ4XS) {
                const auto* b = reinterpret_cast<const block_iq4_xs*>(s);
                ln[0][0] = u16(&b->d);
                for (int i = 0; i < 8; ++i) {
                    const int ls = ((b->scales_l[i / 2] >> (4 * (i % 2))) & 15) | (((b->scales_h >> (2 * i)) & 3) << 4);
                    ln[0][1 + i / 4] |= uint32_t(uint8_t(int8_t(ls - 32))) << (8 * (i & 3));
                    for (int j = 0; j < 16; ++j) { code[32 * i + j] = b->qs[16 * i + j] & 15; code[32 * i + 16 + j] = b->qs[16 * i + j] >> 4; }
                }
                top = f16(&b->d) * 32.0f * 16.0f;
            } else {
                auto fill = [&](int at, const uint64_t& grid, bool neg) {
                    const auto* gr = reinterpret_cast<const int8_t*>(&grid);
                    for (int j = 0; j < 8; ++j) code[at + j] = uint8_t(gr[j] < 0 ? (neg ? 0 : 1) : gr[j] == 0 ? (neg ? 2 : 3) : (neg ? 4 : 5));
                };
                __half d;
                if (type == 19) {
                    const auto* b = reinterpret_cast<const block_iq1_s*>(s);
                    std::memcpy(&d, &b->d, 2);
                    for (int i = 0; i < 8; ++i) {
                        ln[0][1 + i / 4] |= (((b->qh[i] >> 12) & 7u) * 17u) << (8 * (i & 3));
                        for (int l = 0; l < 4; ++l)
                            fill(32 * i + 8 * l, iq1s_grid[b->qs[4 * i + l] | (((b->qh[i] >> (3 * l)) & 7) << 8)], (b->qh[i] & 0x8000) != 0);
                    }
                } else {
                    const auto* b = reinterpret_cast<const block_iq1_m*>(s);
                    uint16_t sc[4];
                    std::memcpy(sc, b->scales, 8);
                    const uint16_t du = uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
                    std::memcpy(&d, &du, 2);
                    for (int u = 0; u < 16; ++u) {
                        ln[0][1 + u / 8] |= uint32_t((sc[u / 4] >> (3 * (u & 3))) & 7) << (4 * (u & 7));
                        const uint8_t qh = b->qh[u];
                        fill(16 * u, iq1s_grid[b->qs[2 * u] | ((qh & 7) << 8)], (qh & 0x08) != 0);
                        fill(16 * u + 8, iq1s_grid[b->qs[2 * u + 1] | (((qh >> 4) & 7) << 8)], (qh & 0x80) != 0);
                    }
                }
                ln[0][0] = u16(&d);
                top = f16(&d) * 15.0f * 2.0f;
            }
            for (int e = 0; e < 256; ++e) {
                const int h = e >> 7, g = (e & 127) >> 4, t = pair_of(e);
                ln[1 + 4 * h + (g >> 1)][2 * (g & 1) + (t >> 2)] |= uint32_t(code[e]) << (8 * (t & 3) + 4 * high_of(e));
            }
            break;
        }
        case kQ8: {
            int8_t v[256];
            for (int i = 0; i < 8; ++i) {
                uint32_t d;
                if (type == 8) {
                    const auto* b = reinterpret_cast<const block_q8_0*>(s) + i;
                    d = u16(&b->d);
                    std::memcpy(v + 32 * i, b->qs, 32);
                } else {
                    const auto* b = reinterpret_cast<const block_q2_0*>(s) + i / 2;
                    d = u16(&b->d);
                    for (int j = 0; j < 32; ++j) {
                        const int e = 32 * (i & 1) + j;
                        v[32 * i + j] = int8_t(((b->qs[e / 4] >> (2 * (e % 4))) & 3) - 1);
                    }
                }
                ln[0][i / 2] |= d << (16 * (i & 1));
                top = std::max(top, f16(&d) * 65536.0f);
            }
            for (int h = 0; h < 2; ++h) std::memcpy(ln[1 + 8 * h], v + 128 * h, 128);
            for (int l = 1; l < 17; ++l) for (int j = 0; j < 4; ++j) ln[l][j] ^= 0x80808080u;
            break;
        }
        default: return false;
    }
    return top < 65504.0f;
}

}  // namespace

Kind kind_of(int dev, int ggml_type, int n_in, int n_out) {
    static const bool on = [] { const char* v = std::getenv("GLIMMER_TILES70"); return v == nullptr || v[0] != '0'; }();
    if (!on || n_in % 256 != 0 || n_out % 16 != 0) return kNone;
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (major != 7 || minor != 0) return kNone;
    switch (ggml_type) {
        case 8: case 42: return kQ8;
        case 10: return kQ2K;
        case 11: return kQ3K;
        case 16: return kIQ2XXS;
        case 17: return kIQ2XS;
        case 18: return kIQ3XXS;
        case 19: case 29: return kIQ1;
        case 21: return kIQ3S;
        case 22: return kIQ2S;
        case 23: return kIQ4XS;
        default: return kNone;
    }
}

size_t packed_bytes(Kind k, int n_in, int n_out) {
    const int ln = with_kind(k, [](auto K) { return lines<decltype(K)::value>(); });
    return static_cast<size_t>(n_in / 256) * static_cast<size_t>(n_out) * 16 * static_cast<size_t>(ln);
}

bool pack(Kind k, int ggml_type, const uint8_t* src, uint8_t* dst, int n_in, int n_out) {
    const size_t nsb = static_cast<size_t>(n_in) / 256, blk = strata::quant::row_bytes(ggml_type, 256);
    const int ln = with_kind(k, [](auto K) { return lines<decltype(K)::value>(); }), tiles = n_out / 16;
    std::atomic<bool> ok{true};
    std::atomic<int> next{0};
    auto work = [&] {
        for (int t0; (t0 = next.fetch_add(4)) < tiles && ok.load(std::memory_order_relaxed);)
            for (int t = t0; t < std::min(tiles, t0 + 4); ++t)
                for (int r = 0; r < 16; ++r)
                    for (size_t sb = 0; sb < nsb; ++sb) {
                        uint32_t l[17][4] = {};
                        if (!pack_sb(k, ggml_type, src + ((static_cast<size_t>(t) * 16 + r) * nsb + sb) * blk, l)) { ok = false; return; }
                        uint8_t* p = dst + (static_cast<size_t>(t) * nsb + sb) * ln * 256 + r * 16;
                        for (int i = 0; i < ln; ++i) std::memcpy(p + i * 256, l[i], 16);
                    }
    };
    const int nt = static_cast<int>(std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
    std::vector<std::thread> th;
    for (int i = 1; i < nt; ++i) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
    return ok;
}

void block(Kind k, int nseg, const void* const* w, float* const* y, const int* n_out, const __half* x, int n_in, int T,
           cudaStream_t s) {
    if (nseg < 1 || nseg > 4 || T < 1 || T > 16) throw std::invalid_argument("glimmer tiles70: 1..4 matrices, 1..16 columns");
    static const int target = [] { const char* v = std::getenv("GLIMMER_V70_BLOCKS"); return v ? std::atoi(v) : 160; }();
    Segs sg{};
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        sg.w[i] = static_cast<const uint8_t*>(w[i]);
        sg.y[i] = y[i];
        sg.n[i] = n_out[i];
        tiles += n_out[i] / 16;
    }
    static const int warps = [] { const char* v = std::getenv("GLIMMER_TILES70_WARPS"); return v && std::atoi(v) == 4 ? 4 : v && std::atoi(v) == 16 ? 16 : 8; }();
    const int blocks = (tiles + warps - 1) / warps, nsb = n_in / 256;
    int splits = std::max(1, std::min(nsb / 2, (target + blocks / 2) / blocks));
    const int per = (nsb + splits - 1) / splits;
    splits = (nsb + per - 1) / per;
    if (splits > 1) for (int i = 0; i < nseg; ++i) cudaMemsetAsync(y[i], 0, sizeof(float) * size_t(T) * n_out[i], s);
    const uint32_t* tab = table_for(k);
    with_kind(k, [&](auto K) {
        const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(splits));
        if (warps == 4) k_block<decltype(K)::value, 4><<<grid, 128, 0, s>>>(sg, nseg, tiles, x, n_in, T, splits, tab);
        else if (warps == 8) k_block<decltype(K)::value, 8><<<grid, 256, 0, s>>>(sg, nseg, tiles, x, n_in, T, splits, tab);
        else k_block<decltype(K)::value, 16><<<grid, 512, 0, s>>>(sg, nseg, tiles, x, n_in, T, splits, tab);
        return 0;
    });
    check("block GEMM");
}

void dequant_f16(Kind k, const void* w, __half* dst, int n_in, int n_out, cudaStream_t s) {
    const uint32_t* tab = table_for(k);
    with_kind(k, [&](auto K) {
        k_dequant<decltype(K)::value><<<unsigned(size_t(n_out / 16) * (n_in / 256)), 256, 0, s>>>(static_cast<const uint8_t*>(w), dst, n_in, tab);
        return 0;
    });
    check("dequant");
}

}  // namespace strata::glimmer::tiles70
