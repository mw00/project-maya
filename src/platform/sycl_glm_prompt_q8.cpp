// The Intel build's 8-bit tile products for the GLM engine's batched prompt path: the route the NVIDIA and AMD builds
// take with llama.cpp's MMQ (include/maya/prefill/moe_mmq.hpp).  The expert weights stay quantized (IQ1_S, IQ2_XXS,
// IQ2_S: the types of the Maya-XS packs), the activations are rounded to 8 bits in blocks of 32 values with the
// block's own step (the q8_1 rule: step = largest magnitude / 127), and every block of 32 is multiplied as whole
// numbers on the card's matrix engines (XMX: 8 rows x 16 columns x 32 values a step, sums in int32), each block's sum
// then scaled by the two steps and added in float - the sums MMQ forms, block by block in the same order:
//   IQ1_S:   y += sumi * (d_w * d_x) + (d_w * delta) * s_x      (the weight's step and its delta kept as FP16, the
//            activation's step and the sum of its block's values as FP16: MMQ's DS4 layout)
//   IQ2_XXS: y += (d_w * d_x) * sumi                            (the activation's step as float: MMQ's D4 layout)
//   IQ2_S:   y += d_x * (d_lo * sumi_lo + d_hi * sumi_hi)       (two weight steps a block of 32, one a half)
// Where the old route wrote each routed expert as FP16 (50 MB) and read it back for oneMKL's FP16 product, this reads
// the ~5 MB quantized expert once per tile of rows.  The activations' buffers are MMQ's own layout
// (block_q8_1_mmq: 128 values a block, the column blocks of all rows one after the other), so the engine's offsets
// (q8_block_bytes) hold as they are.
//
// MAYA_GLM_INTEL_MMQ=1 asks for this route.  Off by default: on the Arc B580 it reads a 2K prompt ~5% faster than the
// FP16 route but an 8K one ~40% slower - every block of 32 has its int32 sums scaled outside the matrix engine, which
// costs more than the FP16 route's one dequantization an expert once a chunk holds many rows.  It is used only where
// the card reports int8 matrix steps of this shape (the device's matrix combinations); any other card keeps FP16.
// The whole stub set of src/prefill/prefill.cpp is replaced by this file on Intel (tools/intel_src_pass.py:
// LINE_PATCH), so every entry point of moe_mmq.hpp that file had is here.  Compiled only by the Intel targets
// (CMakeLists.txt, MAYA_ENABLE_SYCL).
#include "maya/prefill/moe_mmq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <sycl/ext/oneapi/matrix/matrix.hpp>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace maya::prefill::mmq {

namespace {

namespace sc = maya::sycl_compat;
namespace jm = sycl::ext::oneapi::experimental::matrix;

constexpr int kIq1s = 19, kIq2xxs = 16, kIq2s = 22;
constexpr size_t kBlock = 144;   // block_q8_1_mmq: 16 bytes of steps (4 x half2 or 4 x float) + 128 values
constexpr int MT = 32;           // rows (tokens) a work-group: 4 tiles of 8
constexpr int NT = 64;           // weight rows (output columns) a work-group: 4 sub-groups of 16
constexpr int WGS = 64;          // work-items: 4 sub-groups (64 rows in 8 sub-groups measured 2-15x slower)
constexpr int SG = 16;

std::atomic<int> g_refused{0};
void refuse(const char* what) {
    if (g_refused.fetch_add(1, std::memory_order_relaxed) < 8)
        std::fprintf(stderr, "prefill mmq (Intel): %s\n", what);
}

bool ds4(int type) { return type == kIq1s; }   // (MMQ's mmq_get_q8_1_ds_layout for the three types)
size_t type_block(int type) {
    switch (type) {
        case kIq1s: return sizeof(block_iq1_s);
        case kIq2xxs: return sizeof(block_iq2_xxs);
        case kIq2s: return sizeof(block_iq2_s);
        default: return 0;
    }
}

// the card has int8 x int8 -> int32 matrix steps of 8 x 16 x 32 for a sub-group of 16
bool device_ok(sycl::queue& q) {
    static const bool ok = [&q] {
        try {
            const sycl::device d = q.get_device();
            if (!d.has(sycl::aspect::ext_intel_matrix)) return false;
            const auto subs = d.get_info<sycl::info::device::sub_group_sizes>();
            bool sg16 = false;
            for (size_t s : subs) sg16 = sg16 || s == SG;
            if (!sg16) return false;
            namespace ex = sycl::ext::oneapi::experimental;
            for (const auto& c : d.get_info<ex::info::device::matrix_combinations>()) {
                if (c.atype != jm::matrix_type::sint8 || c.btype != jm::matrix_type::sint8 ||
                    c.ctype != jm::matrix_type::sint32 || c.dtype != jm::matrix_type::sint32)
                    continue;
                const bool m8 = c.msize == 8 || (c.msize == 0 && c.max_msize >= 8);
                const bool n16 = c.nsize == 16 || (c.nsize == 0 && c.max_nsize >= 16);
                const bool k32 = c.ksize == 32 || (c.ksize == 0 && c.max_ksize >= 32);
                if (m8 && n16 && k32) return true;
            }
        } catch (const std::exception&) {
        }
        return false;
    }();
    return ok;
}

bool route_on() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_INTEL_MMQ");
        if (v == nullptr || std::atoi(v) == 0) return false;   // (off unless asked: see the file's head)
        const bool ok = device_ok(sc::queue_of(nullptr));
        std::fprintf(stderr, "glm prefill: Intel 8-bit tile products %s\n",
                     ok ? "on (MAYA_GLM_INTEL_MMQ=1; experts IQ1_S / IQ2_XXS / IQ2_S, other types the FP16 route)"
                        : "asked, but not on this card (no int8 matrix steps of 8 x 16 x 32): the FP16 route");
        return ok;
    }();
    return on;
}

inline float h2f(uint16_t h) { return (float) sycl::bit_cast<sycl::half>(h); }
inline float round_half(float v) { return (float) (sycl::half) v; }
inline uint16_t rd16(const uint8_t* p) { return (uint16_t) (p[0] | (p[1] << 8)); }
// four signed bytes: the grid's magnitudes, a set sign bit turning the byte's sign
inline uint32_t signed4(uint32_t mags, uint32_t signs) {
    uint32_t o = 0;
    for (int j = 0; j < 4; ++j) {
        const uint32_t m = (mags >> (8 * j)) & 255u;
        o |= (((signs >> j) & 1u) ? ((0u - m) & 255u) : m) << (8 * j);
    }
    return o;
}

// one block of 32 weights (row n, sub-block kb of a 256-value block at blk) as 8 words of 4 signed bytes, and its
// steps: sw[0] (IQ2_S: the first half's, sw[1] the second's), sdl (IQ1_S: the step times the delta)
template <int TYPE>
inline void weight_block(const uint8_t* blk, int kb, uint32_t w[8], float sw[2], float& sdl) {
    if constexpr (TYPE == kIq1s) {
        const uint32_t qh = rd16(blk + 34 + 2 * kb);
        for (int l = 0; l < 4; ++l) {
            const uint32_t grid = iq1s_grid_gpu[blk[2 + 4 * kb + l] | (((qh >> (3 * l)) & 7u) << 8)];
            w[2 * l + 0] = grid & 0x0F0F0F0Fu;
            w[2 * l + 1] = (grid >> 4) & 0x0F0F0F0Fu;
        }
        const float d1q = h2f(rd16(blk)) * (float) (((qh >> 11) & 0x0E) + 1);
        const float delta = -1.0f + IQ1S_DELTA - (float) (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
        sw[0] = round_half(d1q);
        sw[1] = 0.0f;
        sdl = round_half(d1q * delta);
    } else if constexpr (TYPE == kIq2xxs) {
        const uint8_t* q = blk + 2 + 8 * kb;
        const uint32_t aux32 = (uint32_t) rd16(q + 4) | ((uint32_t) rd16(q + 6) << 16);
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = iq2xxs_grid[q[l]];
            const uint32_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            w[2 * l + 0] = signed4((uint32_t) grid, signs);
            w[2 * l + 1] = signed4((uint32_t) (grid >> 32), signs >> 4);
        }
        const int ls = (int) (aux32 >> 27) | 1;
        sw[0] = h2f(rd16(blk)) * (float) ls / 8;
        sw[1] = 0.0f;
        sdl = 0.0f;
    } else {
        const uint32_t qh = blk[66 + kb];
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = iq2s_grid[blk[2 + 4 * kb + l] | ((qh << (8 - 2 * l)) & 0x300u)];
            const uint32_t signs = blk[34 + 4 * kb + l];
            w[2 * l + 0] = signed4((uint32_t) grid, signs);
            w[2 * l + 1] = signed4((uint32_t) (grid >> 32), signs >> 4);
        }
        const int ls = blk[74 + kb];
        const float d = h2f(rd16(blk));
        sw[0] = ((float) (ls & 0x0F) * d + d / 2) / 4;
        sw[1] = ((float) (ls >> 4) * d + d / 2) / 4;
        sdl = 0.0f;
    }
}

template <int TYPE>
void run_type(const Product& p, sycl::queue& q) {
    // IQ2_S: two tiles a block of 32 (a half's words, the other half zero), each with its own step
    constexpr int VT = TYPE == kIq2s ? 16 : 8;
    const int row_tiles = (int) ((p.max_rows + MT - 1) / MT), col_tiles = (int) (p.w_rows / NT);
    const int n_sb = (int) (p.w_cols / 256);
    const size_t row_bytes = (size_t) n_sb * type_block(TYPE);
    const uint8_t* W0 = (const uint8_t*) p.w;
    const uint8_t* X0 = (const uint8_t*) p.xq;
    const int32_t* bounds = p.bounds;
    const int32_t* ids = p.ids;
    float* dst = p.dst;
    const size_t eb = p.expert_bytes, ld = (size_t) p.ld_dst, total = (size_t) p.total_rows;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> Wq(sycl::range<1>((size_t) VT * 8 * NT), h);   // packed B: [vt][g][n] words
        sycl::local_accessor<float, 1> Wsc(sycl::range<1>((size_t) VT * NT), h);
        sycl::local_accessor<float, 1> Wdl(sycl::range<1>((size_t) 8 * NT), h);
        sycl::local_accessor<uint32_t, 1> Xq(sycl::range<1>((size_t) 8 * MT * 8), h);        // A: [kb][r][32 bytes]
        sycl::local_accessor<float, 1> Xd(sycl::range<1>((size_t) 8 * MT), h);
        sycl::local_accessor<float, 1> Xs(sycl::range<1>((size_t) 8 * MT), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) p.n * row_tiles, (size_t) col_tiles * WGS), sycl::range<2>(1, WGS)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
                const int e = (int) it.get_group(0) / row_tiles, rt = (int) it.get_group(0) % row_tiles;
                const int r_begin = bounds[e] + rt * MT, r_end = bounds[e + 1];
                if (r_begin >= r_end) return;   // (the whole work-group: no barrier reached)
                const int nrows = sycl::min(MT, r_end - r_begin);
                const int n0 = (int) it.get_group(1) * NT, lid = (int) it.get_local_id(1);
                sycl::sub_group sg = it.get_sub_group();
                const int s = (int) sg.get_group_linear_id(), rb = 0;
                const uint8_t* We = W0 + (size_t) e * eb;
                uint32_t* wq32 = Wq.get_multi_ptr<sycl::access::decorated::no>().get();
                uint32_t* xq32 = Xq.get_multi_ptr<sycl::access::decorated::no>().get();
                const auto wq8 = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                          sycl::access::decorated::no>((int8_t*) wq32);
                const auto xq8 = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                          sycl::access::decorated::no>((int8_t*) xq32);
                const int mt = sycl::clamp((nrows - rb + 7) / 8, 0, 4);   // this sub-group's row tiles
                float acc[4][8], part[4][8];
                for (int m = 0; m < 4; ++m)
                    for (int i = 0; i < 8; ++i) acc[m][i] = part[m][i] = 0.0f;
                int er[8], ec[8];   // the work-item's elements of a tile: row, column
                for (int i = 0; i < 8; ++i) er[i] = ec[i] = -1;
                jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, 8, 16> Z, D;
                jm::joint_matrix_fill(sg, Z, 0);
                {
                    int k = 0;
                    sycl::ext::intel::experimental::matrix::joint_matrix_apply(sg, Z, [&](int32_t&, size_t r, size_t c) {
                        if (k < 8) er[k] = (int) r, ec[k] = (int) c;
                        ++k;
                    });
                }
                for (int sb = 0; sb < n_sb; ++sb) {
                    it.barrier(sycl::access::fence_space::local_space);
                    // the weights: 64 rows x 8 blocks of 32, a work-item 8 of them (neighbours share a 256-block)
                    for (int t = lid; t < NT * 8; t += WGS) {
                        const int n = t >> 3, kb = t & 7;
                        const uint8_t* blk = We + (size_t) (n0 + n) * row_bytes + (size_t) sb * type_block(TYPE);
                        uint32_t w[8];
                        float sw[2], sdl;
                        weight_block<TYPE>(blk, kb, w, sw, sdl);
                        if constexpr (TYPE == kIq2s) {
                            for (int g = 0; g < 8; ++g) {
                                wq32[((2 * kb + 0) * 8 + g) * NT + n] = g < 4 ? w[g] : 0u;
                                wq32[((2 * kb + 1) * 8 + g) * NT + n] = g < 4 ? 0u : w[g];
                            }
                            Wsc[(2 * kb + 0) * NT + n] = sw[0];
                            Wsc[(2 * kb + 1) * NT + n] = sw[1];
                        } else {
                            for (int g = 0; g < 8; ++g) wq32[(kb * 8 + g) * NT + n] = w[g];
                            Wsc[kb * NT + n] = sw[0];
                            Wdl[kb * NT + n] = sdl;
                        }
                    }
                    // the activations: 32 rows x the two blocks of 128 of this 256-block
                    {
                        const int r = lid >> 1, hb = lid & 1;
                        const size_t kblock = (size_t) (2 * sb + hb);
                        if (r < nrows) {
                            const uint8_t* b = X0 + (kblock * total + (size_t) (r_begin + r)) * kBlock;
                            for (int sub = 0; sub < 4; ++sub) {
                                const uint32_t* src = (const uint32_t*) (b + 16 + 32 * sub);
                                uint32_t* d32 = xq32 + ((4 * hb + sub) * MT + r) * 8;
                                for (int j = 0; j < 8; ++j) d32[j] = src[j];
                                if (TYPE == kIq1s) {
                                    Xd[(4 * hb + sub) * MT + r] = h2f(rd16(b + 4 * sub));
                                    Xs[(4 * hb + sub) * MT + r] = h2f(rd16(b + 4 * sub + 2));
                                } else {
                                    Xd[(4 * hb + sub) * MT + r] = ((const float*) b)[sub];
                                }
                            }
                        } else {
                            for (int sub = 0; sub < 4; ++sub) {
                                uint32_t* d32 = xq32 + ((4 * hb + sub) * MT + r) * 8;
                                for (int j = 0; j < 8; ++j) d32[j] = 0u;
                                Xd[(4 * hb + sub) * MT + r] = 0.0f;
                                Xs[(4 * hb + sub) * MT + r] = 0.0f;
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int vt = 0; vt < VT; ++vt) {
                        const int kb = TYPE == kIq2s ? vt >> 1 : vt;
                        jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, 32, 16, jm::layout::ext_intel_packed> B;
                        jm::joint_matrix_load(sg, B, wq8 + (size_t) vt * 8 * NT * 4 + (size_t) s * 16 * 4, (size_t) NT * 4);
                        // the work-item's columns' steps, once a tile of 32 (the 4 row tiles below reuse them)
                        float wsc[8], wdl[8];
                        for (int k = 0; k < 8; ++k) {
                            wsc[k] = Wsc[vt * NT + s * 16 + ec[k]];
                            wdl[k] = TYPE == kIq1s ? Wdl[kb * NT + s * 16 + ec[k]] : 0.0f;
                        }
                        for (int m = 0; m < 4; ++m) {
                            if (m >= mt) break;   // (the same for the whole sub-group)
                            jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, 8, 32, jm::layout::row_major> A;
                            jm::joint_matrix_load(sg, A, xq8 + (size_t) (kb * MT + rb + m * 8) * 32, 32);
                            jm::joint_matrix_mad(sg, D, A, B, Z);
                            float xd[8], xs[8];
                            for (int k = 0; k < 8; ++k) {
                                xd[k] = Xd[kb * MT + rb + m * 8 + er[k]];
                                xs[k] = TYPE == kIq1s ? Xs[kb * MT + rb + m * 8 + er[k]] : 0.0f;
                            }
                            int k = 0;
                            jm::joint_matrix_apply(sg, D, [&](int32_t& v) {
                                if (k < 8) {
                                    const float sumi = (float) v;
                                    if constexpr (TYPE == kIq1s) {
                                        acc[m][k] += sumi * (wsc[k] * xd[k]) + wdl[k] * xs[k];
                                    } else if constexpr (TYPE == kIq2xxs) {
                                        acc[m][k] += wsc[k] * xd[k] * sumi;
                                    } else {
                                        if ((vt & 1) == 0) part[m][k] = wsc[k] * sumi;
                                        else acc[m][k] += xd[k] * (part[m][k] + wsc[k] * sumi);
                                    }
                                }
                                ++k;
                            });
                        }
                    }
                }
                for (int m = 0; m < 4; ++m) {
                    if (m >= mt) break;
                    for (int k = 0; k < 8; ++k) {
                        const int row = rb + m * 8 + er[k];
                        if (er[k] < 0 || row >= nrows) continue;
                        const int R = r_begin + row;
                        dst[(size_t) ids[R] * ld + (size_t) (n0 + s * 16 + ec[k])] = acc[m][k];
                    }
                }
            });
    });
}

}  // namespace

bool built() { return true; }
bool supported(int ggml_type) {
    return (ggml_type == kIq1s || ggml_type == kIq2xxs || ggml_type == kIq2s) && route_on();
}
size_t matrix_bytes(int ggml_type, int64_t rows, int64_t cols) {
    return cols % 256 != 0 ? 0 : (size_t) rows * (size_t) (cols / 256) * type_block(ggml_type);
}
size_t q8_bytes(int64_t rows, int64_t cols) { return (size_t) rows * (size_t) ((cols + 511) / 512 * 4) * kBlock; }
size_t q8_block_bytes() { return kBlock; }
int launch_errors() { return g_refused.load(std::memory_order_relaxed); }

// the activations rounded to 8 bits, MMQ's rule and layout: a work-item a block of 32 values of a row - its largest
// magnitude, the step 1 / (127 / amax), the values rounded half away from zero; DS4 types keep the block's sum (added
// in the order MMQ's shuffles add it) beside the step as FP16.  (No clamp of an infinite FP16 here: GLM-5.3-Flash's
// path has none on any backend; glm-dsa's B14.1 clamp is a separate call, off in the Intel copy.)
void quantize(const float* x, const int32_t* ids, void* xq, int ggml_type, int64_t cols, int64_t ld, int64_t rows,
              void* stream) {
    if (rows <= 0 || cols <= 0) return;
    sycl::queue& q = sc::queue_of((cudaStream_t) stream);
    sc::Prof& P = sc::prof();
    const double t0 = P.mode ? sc::Prof::now() : 0.0;
    const int64_t nb = (cols + 511) / 512 * 16;   // blocks of 32 a row, padded to 512 values
    const bool with_sum = ds4(ggml_type);
    uint8_t* y = (uint8_t*) xq;
    sycl::event ev = q.parallel_for(sycl::range<2>((size_t) rows, (size_t) nb), [=](sycl::id<2> i) {
        const int64_t r = (int64_t) i[0], j = (int64_t) i[1];
        const float* xr = x + (ids != nullptr ? (int64_t) ids[r] : r) * ld + 32 * j;
        float v[32];
        float amax = 0.0f;
        for (int t = 0; t < 32; ++t) {
            v[t] = 32 * j + t < cols ? xr[t] : 0.0f;
            amax = sycl::fmax(amax, sycl::fabs(v[t]));
        }
        uint8_t* b = y + ((size_t) (j / 4) * (size_t) rows + (size_t) r) * kBlock;
        const int sub = (int) (j % 4);
        const float d_inv = 127.0f / amax;
        uint32_t* q32 = (uint32_t*) (b + 16 + 32 * sub);
        for (int w = 0; w < 8; ++w) {
            uint32_t o = 0;
            for (int t = 0; t < 4; ++t) {
                const float f = v[4 * w + t] * d_inv;
                const int qv = amax == 0.0f ? 0 : (int) sycl::round(f);
                o |= ((uint32_t) qv & 255u) << (8 * t);
            }
            q32[w] = o;
        }
        const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;
        if (with_sum) {
            float s4[8];
            for (int t = 0; t < 8; ++t) s4[t] = v[4 * t] + v[4 * t + 1] + v[4 * t + 2] + v[4 * t + 3];
            for (int off = 4; off > 0; off >>= 1)
                for (int t = 0; t < 8; ++t)
                    if ((t & off) == 0) {
                        const float a = s4[t], c = s4[t | off];
                        s4[t] = a + c, s4[t | off] = c + a;
                    }
            const sycl::half hd = (sycl::half) d, hs = (sycl::half) s4[0];
            uint16_t* h16 = (uint16_t*) b;
            h16[2 * sub] = sycl::bit_cast<uint16_t>(hd);
            h16[2 * sub + 1] = sycl::bit_cast<uint16_t>(hs);
        } else {
            ((float*) b)[sub] = d;
        }
    });
    if (P.mode) {
        const double t1 = sc::Prof::now();
        if (P.mode >= 2) ev.wait();
        P.add("glm_mmq_q8 quantize (Intel)", t1 - t0, sc::Prof::now() - t1, (unsigned long long) rows * cols * 4);
    }
}

Context::Context() {}
Context::~Context() {}
void Context::run(const Product& p, void* stream) {
    if (p.n <= 0 || p.max_rows <= 0 || p.total_rows <= 0) return;
    if (!supported(p.type) || p.w_rows % NT != 0 || p.w_cols % 256 != 0 ||
        p.expert_bytes < matrix_bytes(p.type, p.w_rows, p.w_cols)) {
        refuse("a product this build's 8-bit tiles do not take (type, shape or stride)");
        return;
    }
    sycl::queue& q = sc::queue_of((cudaStream_t) stream);
    sc::Prof& P = sc::prof();
    const double t0 = P.mode ? sc::Prof::now() : 0.0;
    try {
        switch (p.type) {
            case kIq1s: run_type<kIq1s>(p, q); break;
            case kIq2xxs: run_type<kIq2xxs>(p, q); break;
            default: run_type<kIq2s>(p, q); break;
        }
    } catch (const std::exception& ex) {
        refuse(ex.what());
        return;
    }
    if (P.mode) {
        const double t1 = sc::Prof::now();
        if (P.mode >= 2) q.wait();
        P.add(p.type == kIq1s ? "glm_mmq_q8 iq1_s (Intel)" : p.type == kIq2xxs ? "glm_mmq_q8 iq2_xxs (Intel)"
                                                                               : "glm_mmq_q8 iq2_s (Intel)",
              t1 - t0, sc::Prof::now() - t1);
    }
}

// (the rest of prefill.cpp's set: what the GLM engine does not use on Intel stays a no-op, as it was)
void gather_native(const void*, const void*, size_t, const void*, size_t, void*, void*, void*) {}
void gather_strata_q2(const uint8_t*, void*, void*, void*) {}
void swiglu(const float*, float*, int64_t, int64_t, bool, void*) {}
// the identity row map the products write through (dst row = ids[row])
void iota(int32_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    sc::queue_of((cudaStream_t) stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        dst[i[0]] = (int32_t) i[0];
    });
}
// every tile of these products is whole: an expert's rows get the same bits in any launch
bool set_whole_tiles(bool) { return false; }
bool whole_tiles() { return true; }

}  // namespace maya::prefill::mmq
