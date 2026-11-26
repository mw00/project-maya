// src/kernels/cuda/iq_kernels.cu - see include/maya/kernels/iq_kernels.hpp.
//
// The dot products (vec_dot_*_q8_1), the dequantizers and the q8_1 quantizer are transcribed from llama.cpp
// (ggml/src/ggml-cuda/vecdotq.cuh, dequantize.cuh, quantize.cu at the commit in third_party/ggml/VERSION.txt;
// MIT license, third_party/ggml/LICENSE).  The block structs and codebook grids come from its ggml-common.h,
// included unchanged.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"
#include "maya/kernels/iq_kernels.hpp"

#include "maya/kernels/dp4a.hpp" // sm_60: __dp4a -> the vmad fallback

#define GGML_COMMON_DECL_SYCL
#define GGML_COMMON_IMPL_SYCL
#include "ggml-common.h"

#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace maya::kernels {
namespace {

void check(const char* what) {
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    const dpct::err0 e = 0;
    /*
    DPCT1009: SYCL reports errors using exceptions and does not use error
    codes. Please replace the "get_error_string_dummy(...)" with a real
    error-handling function.
    */
}

// ---------------------------------------------------------------- llama.cpp helpers (vecdotq.cuh)
__dpct_inline__ int get_int_b2(const void *x, const int &i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
__dpct_inline__ int get_int_b4(const void *x, const int &i32) {
    return ((const int *)x)[i32];
}
__dpct_inline__ uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t p = sycl::popcount(v) & 1;
    const uint32_t s = v ^ p << 7;
    return s * 0x01010101;
}
__dpct_inline__ sycl::int2 get_int_from_table_16(const int &q4,
                                                 const int8_t *table) {
    const uint32_t* table32 = (const uint32_t*) table;
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low =
            dpct::byte_level_permute(table32[0], table32[1], q4 >> shift);
        const uint32_t high =
            dpct::byte_level_permute(table32[2], table32[3], q4 >> shift);
        tmp[i] = dpct::byte_level_permute(low, high,
                                          low_high_selection_indices >> shift);
    }
    return sycl::int2(dpct::byte_level_permute(tmp[0], tmp[1], 0x6420),
                      dpct::byte_level_permute(tmp[0], tmp[1], 0x7531));
}
#define ggml_cuda_dp4a(a, b, c) dpct::dp4a((a), (b), (c))

// ---------------------------------------------------------------- the dot products (vecdotq.cuh)
__dpct_inline__ float vec_dot_q2_0_q8_1(const void *__restrict__ vbq,
                                        const block_q8_1 *__restrict__ bq8_1,
                                        const int &kbx, const int &iqs) {
    const block_q2_0* bq2_0 = (const block_q2_0*) vbq + kbx;
    const float d2 = bq2_0->d;
    const int16_t* qs = (const int16_t*) bq2_0->qs + iqs * 4;
    const block_q8_1* bq8_1_chunk = bq8_1 + iqs;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
        const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
        const int qe = dpct::byte_level_permute(0x020100FF, 0x020100FF, q >> 0);
        const int qo = dpct::byte_level_permute(0x020100FF, 0x020100FF, q >> 2);
        const int qx = dpct::byte_level_permute(qe, qo, 0x5140);
        const int qy = dpct::byte_level_permute(qe, qo, 0x7362);
        sumi = ggml_cuda_dp4a(u, qx, sumi);
        sumi = ggml_cuda_dp4a(v, qy, sumi);
    }
    const float d8 = bq8_1_chunk->ds[0];
    return d2 * d8 * sumi;
}

__dpct_inline__ float vec_dot_iq2_xxs_q8_1(const void *__restrict__ vbq,
                                           const block_q8_1 *__restrict__ bq8_1,
                                           const int &kbx, const int &iqs) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const sycl::uint2 grid_pos =
            ((const sycl::uint2 *)iq2xxs_grid)[aux8[k0 / 2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x08040201, 0, std::not_equal_to<>());
        const int grid0 = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.x() ^ signs0, signs0, std::minus<>());
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x80402010, 0, std::not_equal_to<>());
        const int grid1 = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.y() ^ signs1, signs1, std::minus<>());
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = sycl::vec<sycl::half, 1>(bq2->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0] *
                    bq8_1[iqs / 2].ds[0];
    return d * sumi;
}

__dpct_inline__ float vec_dot_iq2_xs_q8_1(const void *__restrict__ vbq,
                                          const block_q8_1 *__restrict__ bq8_1,
                                          const int &kbx, const int &iqs) {
    const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
    const sycl::int2 q2_packed =
        sycl::int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t* q2 = (const uint16_t*) &q2_packed;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const sycl::uint2 grid_pos =
            ((const sycl::uint2 *)iq2xs_grid)[q2[l0 / 2] & 0x1FF];
        const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
        const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x08040201, 0, std::not_equal_to<>());
        const int grid_l = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.x() ^ signs0, signs0, std::minus<>());
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x80402010, 0, std::not_equal_to<>());
        const int grid_h = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.y() ^ signs1, signs1, std::minus<>());
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = sycl::vec<sycl::half, 1>(bq2->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0] *
                    bq8_1[iqs / 2].ds[0];
    return d * sumi;
}

__dpct_inline__ float vec_dot_iq2_s_q8_1(const void *__restrict__ vbq,
                                         const block_q8_1 *__restrict__ bq8_1,
                                         const int &kbx, const int &iqs) {
    const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int* grid_pos = (const int*) (iq2s_grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));
        const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
            ((signs_packed_8[l0 / 2] & 0x03) << 7) |
                ((signs_packed_8[l0 / 2] & 0x0C) << 21),
            0x00000000, std::not_equal_to<>());
        const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
            ((signs_packed_8[l0 / 2] & 0x30) << 3) |
                ((signs_packed_8[l0 / 2] & 0xC0) << 17),
            0x00000000, std::not_equal_to<>());
        const int grid_l = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos[0] ^ signs0, signs0, std::minus<>());
        const int grid_h = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos[1] ^ signs1, signs1, std::minus<>());
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = sycl::vec<sycl::half, 1>(bq2->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0] *
                    bq8_1[iqs / 2].ds[0];
    return d * sumi;
}

__dpct_inline__ float vec_dot_iq3_xxs_q8_1(const void *__restrict__ vbq,
                                           const block_q8_1 *__restrict__ bq8_1,
                                           const int &kbx, const int &iqs) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
    const sycl::int2 q3_packed =
        sycl::int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const sycl::int2 grid_pos =
            sycl::int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x08040201, 0, std::not_equal_to<>());
        const int grid_l = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.x() ^ signs0, signs0, std::minus<>());
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
            signs & 0x80402010, 0, std::not_equal_to<>());
        const int grid_h = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.y() ^ signs1, signs1, std::minus<>());
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = sycl::vec<sycl::half, 1>(bq3->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0] *
                    bq8_1[iqs / 2].ds[0];
    return d * sumi;
}

__dpct_inline__ float vec_dot_iq3_s_q8_1(const void *__restrict__ vbq,
                                         const block_q8_1 *__restrict__ bq8_1,
                                         const int &kbx, const int &iqs) {
    const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
    const sycl::int2 qs_packed =
        sycl::int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const sycl::int2 grid_pos =
            sycl::int2(iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                       iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        const int signs0 = dpct::vectorized_binary<sycl::uchar4>(
            ((signs_packed_8[l0 / 2] & 0x03) << 7) |
                ((signs_packed_8[l0 / 2] & 0x0C) << 21),
            0x00000000, std::not_equal_to<>());
        const int signs1 = dpct::vectorized_binary<sycl::uchar4>(
            ((signs_packed_8[l0 / 2] & 0x30) << 3) |
                ((signs_packed_8[l0 / 2] & 0xC0) << 17),
            0x00000000, std::not_equal_to<>());
        const int grid_l = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.x() ^ signs0, signs0, std::minus<>());
        const int grid_h = dpct::vectorized_binary<sycl::uchar4>(
            grid_pos.y() ^ signs1, signs1, std::minus<>());
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    const float d = sycl::vec<sycl::half, 1>(bq3->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0] *
                    bq8_1[iqs / 2].ds[0];
    return d * sumi;
}

__dpct_inline__ float vec_dot_iq1_m_q8_1(const void *__restrict__ vbq,
                                         const block_q8_1 *__restrict__ bq8_1,
                                         const int &kbx, const int &iqs) {
    const block_iq1_m* bq1 = (const block_iq1_m*) vbq + kbx;
    const int qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    int sumi[2] = {0, 0};
    float sumf[2] = {0.0f, 0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const int grid = iq1s_grid_gpu[qs[l0 / 2] | ((qhl & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi[l0 / 4] = ggml_cuda_dp4a(grid0, u0, sumi[l0 / 4]);
        sumi[l0 / 4] = ggml_cuda_dp4a(grid1, u1, sumi[l0 / 4]);
        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        int sumy = 0;
        sumy = ggml_cuda_dp4a(u0, 0x01010101, sumy);
        sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
        sumf[l0 / 4] += delta * sumy;
    }
    const uint16_t* sc = (const uint16_t*) bq1->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = sycl::vec<sycl::half, 1>(scale.f16)
                        .convert<float, sycl::rounding_mode::automatic>()[0] *
                    bq8_1[iqs].ds[0];
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

// IQ1_S: one call covers one 32-elem q8_1 chunk (iqs 0..7 within a 256 block); the delta term rides
// the q8_1 block's fp16 sum (ds.y) exactly as vecdotq.cuh does it.
__dpct_inline__ float vec_dot_iq1_s_q8_1(const void *__restrict__ vbq,
                                         const block_q8_1 *__restrict__ bq8_1,
                                         const int &kbx, const int &iqs) {
    const block_iq1_s* bq1 = (const block_iq1_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq1->qh[iqs];
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = iq1s_grid_gpu[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }
    const float d1q = sycl::vec<sycl::half, 1>(bq1->d)
                          .convert<float, sycl::rounding_mode::automatic>()[0] *
                      (((qh >> 11) & 0x0E) + 1);
    const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    const sycl::float2 ds =
        (bq8_1[iqs].ds)
            .template convert<float, sycl::rounding_mode::automatic>();
    return d1q * (ds.x() * sumi + ds.y() * delta);
}

__dpct_inline__ float vec_dot_iq4_nl_q8_1(const void *__restrict__ vbq,
                                          const block_q8_1 *__restrict__ bq8_1,
                                          const int &kbx, const int &iqs) {
    const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
    const int* q8 = (const int*) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int aux_q4 = get_int_b2(bq4->qs, iqs + l);
        const sycl::int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        sumi = ggml_cuda_dp4a(v.x(), q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y(), q8[l + 4], sumi);
    }
    const float d = sycl::vec<sycl::half, 1>(bq4->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0] *
                    bq8_1->ds[0];
    return d * sumi;
}

// Q5_0 (vecdotq.cuh's vec_dot_q5_0_q8_1 + _impl<VDR 2>, unchanged): unsloth's Qwen3.8 UD-IQ2_XS keeps one layer's
// routed down experts (blk.4) in this format.  One call covers half a 32-value block (iqs 0 or 2).
__dpct_inline__ float vec_dot_q5_0_q8_1(const void *__restrict__ vbq,
                                        const block_q8_1 *__restrict__ bq8_1,
                                        const int &kbx, const int &iqs) {
    const block_q5_0* bq5_0 = (const block_q5_0*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = get_int_b2(bq5_0->qs, iqs + i);
        const int vh = get_int_b2(bq5_0->qh, 0) >> (4 * (iqs + i));
        const int u0 = get_int_b4(bq8_1->qs, iqs + i);
        const int u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_0);
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi0, u0, sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = ggml_cuda_dp4a(vi1, u1, sumi);
    }
    const float d5 = sycl::vec<sycl::half, 1>(bq5_0->d)
                         .convert<float, sycl::rounding_mode::automatic>()[0];
    const sycl::float2 ds8f =
        (bq8_1->ds).template convert<float, sycl::rounding_mode::automatic>();
    return d5 * (sumi * ds8f.x() - (16 * 2 / QI5_0) * ds8f.y());
}

// IQ4_XS: 256 values as 8 sub-blocks of 32 (6-bit scale each); one call covers one sub-block (iqs = 4 * sub-block),
// and `bq8_1` is the super-block's first q8_1 block, so the call's activation is bq8_1[iqs / 4].  Strata's Qwen IQ3_S
// file keeps one layer's routed gate/up experts in this format.
__dpct_inline__ float vec_dot_iq4_xs_q8_1(const void *__restrict__ vbq,
                                          const block_q8_1 *__restrict__ bq8_1,
                                          const int &kbx, const int &iqs) {
    const block_iq4_xs* bq4 = (const block_iq4_xs*) vbq + kbx;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
        const sycl::int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
        sumi = ggml_cuda_dp4a(v.x(), u0, sumi);
        sumi = ggml_cuda_dp4a(v.y(), u1, sumi);
    }
    const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = sycl::vec<sycl::half, 1>(bq4->d)
                        .convert<float, sycl::rounding_mode::automatic>()[0] *
                    bq8_1[iqs / 4].ds[0];
    return d * sumi;
}

// Q5_K: 256 values, 8 sub-blocks of 32 with 6-bit scales and mins; one call covers 2 x 4 values of two sub-blocks
// (VDR 2).  CYBER-FROST-3.8's routed gate/up experts are Q5_K.  vecdotq.cuh's vec_dot_q5_K_q8_1 and its _impl_vmmq at
// the pinned commit (the branch-free scale unpacking).
/*
DPCT1110: The total declared local variable size in device function
vec_dot_q5_K_q8_1 exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ float vec_dot_q5_K_q8_1(const void *__restrict__ vbq,
                                        const block_q8_1 *__restrict__ bq8_1,
                                        const int &kbx, const int &iqs) {
    const block_q5_K* bq5_K = (const block_q5_K*) vbq + kbx;
    int vl[2], vh[2], u[2 * QR5_K];
    float d8[QR5_K];
    const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
    const int* ql = (const int*) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = (const int*) (bq5_K->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
    const uint16_t* scales = (const uint16_t*) bq5_K->scales;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = bq8i->ds[0];
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = ggml_cuda_dp4a(v0i, u[2 * i + 0], ggml_cuda_dp4a(v1i, u[2 * i + 1], 0));
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2 * i + 0], ggml_cuda_dp4a(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const sycl::float2 dm5f =
        (bq5_K->dm).template convert<float, sycl::rounding_mode::automatic>();
    return dm5f.x() * sumf_d - dm5f.y() * sumf_m;
}

// ---------------------------------------------------------------- the formats
// qk = values per block, ipb = dot calls per block (qi / vdr), step = the iqs stride between calls.
template<int TY> struct Fmt;
template<> struct Fmt<16> { static constexpr int qk = 256, ipb = 8, step = 2;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xxs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<17> { static constexpr int qk = 256, ipb = 8, step = 2;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_xs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<18> { static constexpr int qk = 256, ipb = 8, step = 2;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_xxs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<20> { static constexpr int qk = 32, ipb = 2, step = 2;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_nl_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<6> { static constexpr int qk = 32, ipb = 2, step = 2;    // Q5_0: QI5_0 4 / VDR 2
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_0_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<21> { static constexpr int qk = 256, ipb = 8, step = 2;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq3_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<23> { static constexpr int qk = 256, ipb = 8, step = 4;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq4_xs_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<22> { static constexpr int qk = 256, ipb = 8, step = 2;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq2_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<29> { static constexpr int qk = 256, ipb = 8, step = 1;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_m_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<19> { static constexpr int qk = 256, ipb = 8, step = 1;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_iq1_s_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<13> { static constexpr int qk = 256, ipb = 16, step = 2;   // QI5_K 32 / VDR 2
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_K_q8_1(v, y, kbx, iqs); } };
template<> struct Fmt<42> { static constexpr int qk = 64, ipb = 2, step = 1;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q2_0_q8_1(v, y, kbx, iqs); } };
#include "iq_kquant.dp.hpp" // glm-dsa B3.5: Fmt<10> .. Fmt<14>, the K-quants (Q2_K .. Q6_K) for native_expert_grouped

__dpct_inline__ float warp_sum(float v) {
#pragma unroll
    /*
    DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    for (int o = 16; o > 0; o >>= 1) v +=
        dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), v,
            o);
    return v;
}

// One row against one q8_1 activation, the whole warp: call k = (block, part) is lane-strided.
template <int TY>
__dpct_inline__ float row_dot(const uint8_t *row, const block_q8_1 *x, int nb,
                              int lane) {
    using F = Fmt<TY>;
    float s = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        /*
        DPCT1084: The function call "Fmt::dot" has multiple migration
        results in different template instantiations that could not be unified.
        You may need to adjust the code.
        */
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
    return warp_sum(s);
}

/// One row against NC q8_1 activations at once.
///
/// row_dot() is called once per activation column and re-reads and re-dequantises the SAME weight bytes
/// each time, so a k-column batch paid the weight traffic k times.  Here the block index is the OUTER loop:
/// one block is loaded and decoded once and applied to every column.  The per-lane accumulation order is
/// unchanged (same k, same stride, same warp_sum), so each column is bit-identical to the single-column
/// call - this is a scheduling change, not an arithmetic one (tests/iq_mmvq_parity_test.cu checks it over
/// every supported format and width).
template <int TY, int NC>
__dpct_inline__ void row_dot_multi(const uint8_t *row, const block_q8_1 *x,
                                   int xb, int nb, int lane, float *s) {
    using F = Fmt<TY>;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const block_q8_1* base = x + (size_t) kbx * (F::qk / 32);
#pragma unroll
        /*
        DPCT1084: The function call "Fmt::dot" has multiple migration
        results in different template instantiations that could not be unified.
        You may need to adjust the code.
        */
        for (int c = 0; c < NC; ++c) s[c] +=
            F::dot(row, base + (size_t)c * (size_t)xb, kbx, iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = warp_sum(s[c]);
}

template <int TY, int NC>
__dpct_inline__ void
mmvq_multi_kernel(const uint8_t *__restrict__ w, size_t row_bytes,
                  const block_q8_1 *__restrict__ x, float *__restrict__ y,
                  int n_in, int n_out, int ncols) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int row = item_ct1.get_group(2) * 4 + item_ct1.get_local_id(1);
    if (row >= n_out) return;
    const int lane = item_ct1.get_local_id(2);
    const int nb = n_in / Fmt<TY>::qk;
    const int xb = n_in / 32;
    const uint8_t* wr = w + (size_t) row * row_bytes;
    int c0 = 0;
    for (; c0 + NC <= ncols; c0 += NC) {
        float s[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) s[c] = 0.0f;
        row_dot_multi<TY, NC>(wr, x + (size_t)c0 * (size_t)xb, xb, nb, lane, s);
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; ++c) y[(size_t) (c0 + c) * (size_t) n_out + (size_t) row] = s[c];
        }
    }
    for (; c0 < ncols; ++c0) {                 // the tail: the single-column form
        const float s =
            row_dot<TY>(wr, x + (size_t)c0 * (size_t)xb, nb, lane);
        if (lane == 0) y[(size_t) c0 * (size_t) n_out + (size_t) row] = s;
    }
}

template <int TY>
__dpct_inline__ void
mmvq_kernel(const uint8_t *__restrict__ w, size_t row_bytes,
            const block_q8_1 *__restrict__ x, float *__restrict__ y, int n_in,
            int n_out, int ncols);

/// The widest column group a batch supports; a single column keeps the plain kernel.
template <int TY>
inline void launch_mmvq(const uint8_t *W, size_t rb, const block_q8_1 *X,
                        float *y, int n_in, int n_out, int ncols,
                        const dpct::dim3 &grid, const dpct::dim3 &block,
                        dpct::queue_ptr s) {
    if (ncols >= 8)
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
    {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class mmvq_multi_kernel_397045,
                                              dpct_kernel_scalar<TY>,
                                              dpct_kernel_scalar<8>>>(
                sycl::nd_range<3>(grid * block, block), exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mmvq_multi_kernel<TY, 8>(W, rb, X, y, n_in, n_out,
                                                 ncols);
                    });
        });
    } else if (ncols >= 4)
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
    {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class mmvq_multi_kernel_1b084a,
                                              dpct_kernel_scalar<TY>,
                                              dpct_kernel_scalar<4>>>(
                sycl::nd_range<3>(grid * block, block), exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mmvq_multi_kernel<TY, 4>(W, rb, X, y, n_in, n_out,
                                                 ncols);
                    });
        });
    } else if (ncols >= 2)
        /*
        DPCT1049: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
    {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class mmvq_multi_kernel_a602ba,
                                              dpct_kernel_scalar<TY>,
                                              dpct_kernel_scalar<2>>>(
                sycl::nd_range<3>(grid * block, block), exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mmvq_multi_kernel<TY, 2>(W, rb, X, y, n_in, n_out,
                                                 ncols);
                    });
        });
    } else
    /*
    DPCT1049: The work-group size passed to the SYCL kernel may exceed
    the limit. To get the device limit, query
    info::device::max_work_group_size. Adjust the work-group size if needed.
    */
    {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class mmvq_kernel_645875,
                                              dpct_kernel_scalar<TY>>>(
                sycl::nd_range<3>(grid * block, block), exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        mmvq_kernel<TY>(W, rb, X, y, n_in, n_out, ncols);
                    });
        });
    }
}

template <int TY>
__dpct_inline__ void
mmvq_kernel(const uint8_t *__restrict__ w, size_t row_bytes,
            const block_q8_1 *__restrict__ x, float *__restrict__ y, int n_in,
            int n_out, int ncols) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int row = item_ct1.get_group(2) * 4 + item_ct1.get_local_id(1);
    if (row >= n_out) return;
    const int lane = item_ct1.get_local_id(2);
    const int nb = n_in / Fmt<TY>::qk;
    const uint8_t* wr = w + (size_t) row * row_bytes;
    for (int c = 0; c < ncols; ++c) {
        const float s =
            row_dot<TY>(wr, x + (size_t)c * (n_in / 32), nb, lane);
        if (lane == 0) y[(size_t) c * n_out + row] = s;
    }
}

// ---------------------------------------------------------------- grouped native experts
constexpr int GU_ROWS = 8;     // rows per block (one warp each)

template <int TG>
__dpct_inline__ void native_gu_kernel(
    const unsigned long long *__restrict__ grp_ptr,
    const int32_t *__restrict__ grp_start, const int32_t *__restrict__ n_groups,
    const int32_t *__restrict__ ent_tok, const block_q8_1 *__restrict__ xq,
    NativeExpertLayout L, float *__restrict__ gate, float *__restrict__ up) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int g = item_ct1.get_group(1);
    if (g >= *n_groups) return;
    const int warp = item_ct1.get_local_id(2) >> 5,
              lane = item_ct1.get_local_id(2) & 31;
    const int row = item_ct1.get_group(2) * GU_ROWS + warp; // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const uint8_t* wr = blob + (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; ++e) {
        const float s = row_dot<TG>(wr, xq + (size_t)ent_tok[e] * xb, nb, lane);
        if (lane == 0) (is_up ? up : gate)[(size_t) e * L.n_ff + r] = s;
    }
}

// A mixed layer's half (gate: UP = false, up: UP = true) by its own type TG: the same rows, dot and stores as
// native_gu_kernel's for that half.  native_expert_grouped launches it twice where the gate and up types differ.
template <int TG, bool UP>
__dpct_inline__ void native_gu_half_kernel(
    const unsigned long long *__restrict__ grp_ptr,
    const int32_t *__restrict__ grp_start, const int32_t *__restrict__ n_groups,
    const int32_t *__restrict__ ent_tok, const block_q8_1 *__restrict__ xq,
    NativeExpertLayout L, float *__restrict__ dst) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int g = item_ct1.get_group(1);
    if (g >= *n_groups) return;
    const int warp = item_ct1.get_local_id(2) >> 5,
              lane = item_ct1.get_local_id(2) & 31;
    const int r = item_ct1.get_group(2) * GU_ROWS + warp; // 0 .. n_ff
    if (r >= L.n_ff) return;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const uint8_t* wr = UP ? blob + L.up_off + (size_t) r * L.u_row : blob + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; ++e) {
        const float s = row_dot<TG>(wr, xq + (size_t)ent_tok[e] * xb, nb, lane);
        if (lane == 0) dst[(size_t) e * L.n_ff + r] = s;
    }
}

template <bool UP>
bool launch_gu_half(int ty, dpct::dim3 grid, dpct::queue_ptr s,
                    const unsigned long long *grp_ptr, const int32_t *grp_start,
                    const int32_t *n_groups, const int32_t *ent_tok,
                    const block_q8_1 *X, const NativeExpertLayout &L,
                    float *dst) {
#define MAYA_GU_HALF(T)                                                        \
    case T: {                                                                  \
        auto exp_props = sycl::ext::oneapi::experimental::properties{          \
            sycl::ext::oneapi::experimental::use_root_sync};                   \
        s->submit([&](sycl::handler &cgh) {                                    \
            auto grp_ptr_ct0 = grp_ptr;                                        \
            auto grp_start_ct1 = grp_start;                                    \
            auto n_groups_ct2 = n_groups;                                      \
            auto ent_tok_ct3 = ent_tok;                                        \
            auto X_ct4 = X;                                                    \
            auto L_ct5 = L;                                                    \
            auto dst_ct6 = dst;                                                \
            cgh.parallel_for<dpct_kernel_name<                                 \
                class native_gu_half_kernel_2ee823, dpct_kernel_scalar<T>,     \
                dpct_kernel_scalar<UP>>>(                                      \
                sycl::nd_range<3>(grid * sycl::range(1, 1, 256),               \
                                  sycl::range(1, 1, 256)),                     \
                exp_props,                                                     \
                [=](sycl::nd_item<3> item_ct1)                                 \
                    [[sycl::reqd_sub_group_size(32)]] {                        \
                        native_gu_half_kernel<T, UP>(                          \
                            grp_ptr_ct0, grp_start_ct1, n_groups_ct2,          \
                            ent_tok_ct3, X_ct4, L_ct5, dst_ct6);                              \
                    });                                                        \
        });                                                                    \
        } return true;
    switch (ty) {
        MAYA_GU_HALF(10) MAYA_GU_HALF(11) MAYA_GU_HALF(12) MAYA_GU_HALF(13) MAYA_GU_HALF(14)
        MAYA_GU_HALF(16) MAYA_GU_HALF(17) MAYA_GU_HALF(18) MAYA_GU_HALF(19) MAYA_GU_HALF(20)
        MAYA_GU_HALF(21) MAYA_GU_HALF(22) MAYA_GU_HALF(23) MAYA_GU_HALF(29)
        default: return false;
    }
#undef MAYA_GU_HALF
}

__dpct_inline__ void swiglu_entries_kernel(const float *__restrict__ gate,
                                           const float *__restrict__ up,
                                           float *__restrict__ h, float limit,
                                           long long n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const long long i =
        (long long)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (i >= n) return;
    // limit = +inf is the plain unclamped path (qwen4exp, __expf); a finite limit is GLM's clamped
    // swiglu, which needs the precise expf - glm_ffn's parity tolerance is tighter than the
    // intrinsic's argument-scaled error at the |g| ~ 30 the model's gates reach
    if (limit == INFINITY) {
        const float g = gate[i];
        h[i] = (g / (1.0f + sycl::native::exp(-g))) * up[i];
        return;
    }
    const float g = sycl::fmin(gate[i], limit);
    const float u = sycl::fmin(sycl::fmax(up[i], -limit), limit);
    h[i] = (g / (1.0f + sycl::native::exp(-g))) * u;
}

template <int TD>
__dpct_inline__ void native_down_kernel(
    const unsigned long long *__restrict__ grp_ptr,
    const int32_t *__restrict__ grp_start, const int32_t *__restrict__ n_groups,
    const int32_t *__restrict__ ent_dst, const block_q8_1 *__restrict__ hq,
    NativeExpertLayout L, float *__restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int g = item_ct1.get_group(1);
    if (g >= *n_groups) return;
    const int warp = item_ct1.get_local_id(2) >> 5,
              lane = item_ct1.get_local_id(2) & 31;
    const int r = item_ct1.get_group(2) * 8 + warp;
    if (r >= L.n_embd) return;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const uint8_t* wr = blob + L.down_off + (size_t) r * L.d_row;
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; ++e) {
        const float s =
            row_dot<TD>(wr, hq + (size_t)e * hb, nb, lane);
        if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s;
    }
}

// ---------------------------------------------------------------- q8_1 (quantize.cu)
__dpct_inline__ void quantize_q8_1_kernel(const float *__restrict__ x,
                                          block_q8_1 *__restrict__ y,
                                          long long n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const long long i =
        (long long)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    if (i >= n) return;
    const float xi = x[i];
    float amax = sycl::fabs(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        /*
        DPCT1108: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        amax = sycl::fmax(
            amax,
            dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                amax, o));
        /*
        DPCT1108: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        sum += dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            sum, o);
    }
    const float d =
        sycl::fmin(amax / 127.0f, 65504.0f); // finite in FP16 (upstream #1448);
                                             // below that nothing changes
    const int8_t q =
        amax == 0.0f
            ? 0
            : sycl::fmax(-127.0f, sycl::fmin(127.0f, sycl::round(xi / d)));
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds =
        sycl::half2(d, sycl::fmax(-65504.0f, sycl::fmin(65504.0f, sum)));
}

// ---------------------------------------------------------------- dequant (dequantize.cuh)
template <typename dst_t> __dpct_inline__ dst_t cvt(float v);
template <> __dpct_inline__ float cvt<float>(float v) { return v; }
template <>
__dpct_inline__ sycl::half cvt<sycl::half>(float v) {
    return sycl::vec<float, 1>(v)
        .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
}

template <typename dst_t>
inline void dq_iq2_xxs(const void *vx, int64_t ibs, dst_t *yy, int tid) {
    const block_iq2_xxs* x = (const block_iq2_xxs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t* aux8 = (const uint8_t*) q2;
    const uint8_t* grid = (const uint8_t*) (iq2xxs_grid + aux8[il]);
    const uint32_t aux32 = q2[2] | (q2[3] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        y[j] = cvt<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template <typename dst_t>
inline void dq_iq2_xs(const void *vx, int64_t ibs, dst_t *yy, int tid) {
    const block_iq2_xs* x = (const block_iq2_xs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* q2 = x[ibs].qs + 4 * ib;
    const uint8_t* grid = (const uint8_t*) (iq2xs_grid + (q2[il] & 511));
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        y[j] = cvt<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template <typename dst_t>
inline void dq_iq2_s(const void *vx, int64_t ibs, dst_t *yy, int tid,
                     const uint64_t *codebook = iq2s_grid) {
    const block_iq2_s* x = (const block_iq2_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint64_t grid = codebook[x[ibs].qs[4 * ib + il] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 0x300)];
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = x[ibs].qs[QK_K / 8 + 4 * ib + il];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        y[j] = cvt<dst_t>(d * (uint8_t) (grid >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
}
template <typename dst_t>
inline void dq_iq3_xxs(const void *vx, int64_t ibs, dst_t *yy, int tid,
                       const uint32_t *codebook = iq3xxs_grid) {
    const block_iq3_xxs* x = (const block_iq3_xxs*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* q3 = x[ibs].qs + 8 * ib;
    const uint16_t* gas = (const uint16_t*) (x[ibs].qs + QK_K / 4) + 2 * ib;
    const uint32_t grid1 = codebook[q3[2 * il + 0]];
    const uint32_t grid2 = codebook[q3[2 * il + 1]];
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
        y[j + 4] = cvt<dst_t>(d * (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
    }
}
template <typename dst_t>
inline void dq_iq3_s(const void *vx, int64_t ibs, dst_t *yy, int tid,
                     const uint32_t *codebook = iq3s_grid) {
    const block_iq3_s* x = (const block_iq3_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint8_t* qs = x[ibs].qs + 8 * ib;
    const uint32_t grid1 = codebook[qs[2 * il + 0] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 256)];
    const uint32_t grid2 = codebook[qs[2 * il + 1] | ((x[ibs].qh[ib] << (7 - 2 * il)) & 256)];
    const float d = (float) x[ibs].d * (1 + 2 * ((x[ibs].scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
    const uint8_t signs = x[ibs].signs[4 * ib + il];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
        y[j + 4] = cvt<dst_t>(d * (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
    }
}
// One 128-value half of an IQ3_S superblock: `h` (0 or 1) selects the sub-blocks ib = 4*h .. 4*h + 3, whose
// values land at the chunk-local positions 0 .. 127 (a WK-128 chunk's own column space, not the superblock's
// 256).  `sub` in 0..15 picks the (il, ib&3) pair that dq_iq3_s reads from a lane's tid, so a warp's lanes
// 0..15 and 16..31 decode two rows at once and a lane still decodes the eight values per row that dq_iq3_s
// gives each of its 32.  d, qs, qh, scales and signs stay indexed by the superblock's sub-block ib, and the
// float d and the sign application are dq_iq3_s's own expressions.
template <typename dst_t>
inline void dq_iq3_s_half(const void *vx, int64_t ibs, int h, int sub,
                          dst_t *yy,
                          const uint32_t *codebook = iq3s_grid) {
    const block_iq3_s* x = (const block_iq3_s*) vx;
    const int il = sub >> 2, ib4 = sub & 3, ib = 4 * h + ib4;
    dst_t* y = yy + 32 * ib4 + 8 * il;
    const uint8_t* qs = x[ibs].qs + 8 * ib;
    const uint32_t grid1 = codebook[qs[2 * il + 0] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 256)];
    const uint32_t grid2 = codebook[qs[2 * il + 1] | ((x[ibs].qh[ib] << (7 - 2 * il)) & 256)];
    const float d = (float) x[ibs].d * (1 + 2 * ((x[ibs].scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
    const uint8_t signs = x[ibs].signs[4 * ib + il];
    if constexpr (std::is_same_v<dst_t, sycl::half>) {
        // the eight values are contiguous and eight-aligned: four aligned half2 stores, not eight
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const float l0 = d * (float) (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            const float l1 = d * (float) (uint8_t) (grid1 >> (8 * j + 8)) * (signs & kmask_iq2xs[j + 1] ? -1.f : 1.f);
            const float h0 = d * (float) (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            const float h1 = d * (float) (uint8_t) (grid2 >> (8 * j + 8)) * (signs & kmask_iq2xs[j + 5] ? -1.f : 1.f);
            *reinterpret_cast<sycl::half2 *>(y + j) =
                sycl::float2(l0, l1)
                    .convert<sycl::half, sycl::rounding_mode::rte>();
            *reinterpret_cast<sycl::half2 *>(y + j + 4) =
                sycl::float2(h0, h1)
                    .convert<sycl::half, sycl::rounding_mode::rte>();
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            y[j + 0] = cvt<dst_t>(d * (float) (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
            y[j + 4] = cvt<dst_t>(d * (float) (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
        }
    }
}
// The same 128-value half for IQ3_XXS: `h` and `sub` give the sub-block ib = 4*h + (sub & 3) and the value group
// il = sub >> 2 exactly as dq_iq3_s_half, and the codebook, the four-bit gas scale (aux32 bits 28..31) and the
// seven-bit sign group (bits 7*il .. 7*il + 6) are dq_iq3_xxs's own expressions.  Its grid1 holds y[0..3] and
// grid2 y[4..7], so the half path splits the same way dq_iq3_s_half's does.
template <typename dst_t>
inline void dq_iq3_xxs_half(const void *vx, int64_t ibs, int h, int sub,
                            dst_t *yy,
                            const uint32_t *codebook = iq3xxs_grid) {
    const block_iq3_xxs* x = (const block_iq3_xxs*) vx;
    const int il = sub >> 2, ib4 = sub & 3, ib = 4 * h + ib4;
    dst_t* y = yy + 32 * ib4 + 8 * il;
    const uint8_t* q3 = x[ibs].qs + 8 * ib;
    const uint16_t* gas = (const uint16_t*) (x[ibs].qs + QK_K / 4) + 2 * ib;
    const uint32_t grid1 = codebook[q3[2 * il + 0]];
    const uint32_t grid2 = codebook[q3[2 * il + 1]];
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
    if constexpr (std::is_same_v<dst_t, sycl::half>) {
        // the eight values are contiguous and eight-aligned: four aligned half2 stores, not eight
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const float l0 = d * (float) (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            const float l1 = d * (float) (uint8_t) (grid1 >> (8 * j + 8)) * (signs & kmask_iq2xs[j + 1] ? -1.f : 1.f);
            const float h0 = d * (float) (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            const float h1 = d * (float) (uint8_t) (grid2 >> (8 * j + 8)) * (signs & kmask_iq2xs[j + 5] ? -1.f : 1.f);
            *reinterpret_cast<sycl::half2 *>(y + j) =
                sycl::float2(l0, l1)
                    .convert<sycl::half, sycl::rounding_mode::rte>();
            *reinterpret_cast<sycl::half2 *>(y + j + 4) =
                sycl::float2(h0, h1)
                    .convert<sycl::half, sycl::rounding_mode::rte>();
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            y[j + 0] = cvt<dst_t>(d * (uint8_t) (grid1 >> (8 * j)) * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
            y[j + 4] = cvt<dst_t>(d * (uint8_t) (grid2 >> (8 * j)) * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
        }
    }
}
// And the same 128-value half for IQ2_S: `h`, `sub`, `il`, `ib4` and the output mapping are dq_iq3_s_half's, while
// the 1024-entry 64-bit grid, the nibble scale (bits 0..3 for il 0/1, 4..7 for il 2/3) and the sign byte at
// qs[QK_K/8 + 4*ib + il] are dq_iq2_s's own expressions.  Its eight values are one contiguous group, so the half
// path is four half2 stores with nothing split between two grids.
template <typename dst_t>
inline void dq_iq2_s_half(const void *vx, int64_t ibs, int h, int sub,
                          dst_t *yy,
                          const uint64_t *codebook = iq2s_grid) {
    const block_iq2_s* x = (const block_iq2_s*) vx;
    const int il = sub >> 2, ib4 = sub & 3, ib = 4 * h + ib4;
    dst_t* y = yy + 32 * ib4 + 8 * il;
    const uint64_t grid = codebook[x[ibs].qs[4 * ib + il] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 0x300)];
    const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = x[ibs].qs[QK_K / 8 + 4 * ib + il];
    if constexpr (std::is_same_v<dst_t, sycl::half>) {
        // the eight values are contiguous and eight-aligned: four aligned half2 stores, not eight
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const float l0 = d * (float) (uint8_t) (grid >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            const float l1 = d * (float) (uint8_t) (grid >> (8 * j + 8)) * (signs & kmask_iq2xs[j + 1] ? -1.f : 1.f);
            *reinterpret_cast<sycl::half2 *>(y + j) =
                sycl::float2(l0, l1)
                    .convert<sycl::half, sycl::rounding_mode::rte>();
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            y[j] = cvt<dst_t>(d * (uint8_t) (grid >> (8 * j)) * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
    }
}
template <typename dst_t>
inline void dq_iq1_s(const void *vx, int64_t ibs, dst_t *yy, int tid) {
    const block_iq1_s* x = (const block_iq1_s*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const float delta = x[ibs].qh[ib] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA;
    const float d = (float) x[ibs].d * (2 * ((x[ibs].qh[ib] >> 12) & 7) + 1);
    uint32_t grid32[2];
    const int8_t* q = (const int8_t*) grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[ib] >> 3 * il) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * (q[j] + delta));
}
template <typename dst_t>
inline void dq_iq1_m(const void *vx, int64_t ibs, dst_t *yy, int tid) {
    const block_iq1_m* x = (const block_iq1_m*) vx;
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 8 * il;
    const uint16_t* sc = (const uint16_t*) x[ibs].scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const int64_t ib16 = 2 * ib + il / 2;
    const float d = (float) scale.f16 * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
    const float delta = x[ibs].qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
    uint32_t grid32[2];
    const int8_t* q = (const int8_t*) grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = cvt<dst_t>(d * (q[j] + delta));
}
template <typename dst_t>
inline void dq_iq4_nl(const void *vx, int64_t ibs, dst_t *yy, int tid) {
    const block_iq4_nl* x = (const block_iq4_nl*) vx + ibs * (QK_K / QK4_NL);
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 4 * il;
    const uint8_t* q4 = x[ib].qs + 4 * il;
    const float d = (float) x[ib].d;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * kvalues_iq4nl[q4[j] & 0xf]);
        y[j + 16] = cvt<dst_t>(d * kvalues_iq4nl[q4[j] >> 4]);
    }
}
// Q3_K (the Q2_0 file's token_embd): llama.cpp's dequantize_block_q3_K, its 64 threads folded onto 32
template <typename dst_t>
inline void dq_q3_k(const void *vx, int64_t ibs, dst_t *yy, int tid) {
    const block_q3_K* x = (const block_q3_K*) vx + ibs;
    for (int tt = tid; tt < 64; tt += 32) {
        const int r = tt / 4, t2 = r / 2, is0 = r % 2;
        const int l0 = 16 * is0 + 4 * (tt % 4);
        const int n = t2 / 4, j = t2 - 4 * n;
        const uint8_t m = (uint8_t) (1 << (4 * n + j));
        const int is = 8 * n + 2 * j + is0;
        const int shift = 2 * j;
        const int8_t us = is < 4  ? (int8_t) ((x->scales[is - 0] & 0xF) | (((x->scales[is + 8] >> 0) & 3) << 4)) :
                          is < 8  ? (int8_t) ((x->scales[is - 0] & 0xF) | (((x->scales[is + 4] >> 2) & 3) << 4)) :
                          is < 12 ? (int8_t) ((x->scales[is - 8] >> 4) | (((x->scales[is + 0] >> 4) & 3) << 4)) :
                                    (int8_t) ((x->scales[is - 8] >> 4) | (((x->scales[is - 4] >> 6) & 3) << 4));
        const float dl = (float) x->d * (us - 32);
        dst_t* y = yy + 128 * n + 32 * j;
        const uint8_t* q = x->qs + 32 * n;
        const uint8_t* hm = x->hmask;
#pragma unroll
        for (int l = l0; l < l0 + 4; ++l) y[l] = cvt<dst_t>(
            dl * ((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4)));
    }
}
template <typename dst_t>
inline void dq_iq4_xs(const void *vx, int64_t ibs, dst_t *yy, int tid,
                      const int8_t *codebook = kvalues_iq4nl) {
    const block_iq4_xs* x = (const block_iq4_xs*) vx + ibs;
    const int il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 4 * il;
    const uint8_t* q4 = x->qs + 16 * ib + 4 * il;
    const float d = (float) x->d * ((((x->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x->scales_h >> 2 * ib) & 3) << 4)) - 32);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[j + 0] = cvt<dst_t>(d * codebook[q4[j] & 0xf]);
        y[j + 16] = cvt<dst_t>(d * codebook[q4[j] >> 4]);
    }
}
template <typename dst_t>
inline void dq_q2_0(const void *vx, int64_t ibs, dst_t *yy, int tid) {
    // one "superblock" = 256 values = 4 blocks of 64; thread tid writes 8 values
    const block_q2_0* x = (const block_q2_0*) vx + ibs * 4;
    const int b = tid / 8, part = tid % 8;          // block 0..3, 8 values each
    const float d = (float) x[b].d;
    for (int j = 0; j < 8; ++j) {
        const int i = part * 8 + j;
        const int code = (x[b].qs[i / 4] >> ((i % 4) * 2)) & 3;
        yy[b * 64 + i] = cvt<dst_t>(d * (float) (code - 1));
    }
}

// Q5_0 (llama.cpp's dequantize_q5_0): 8 blocks of 32 per "superblock" of 256, laid out like dq_iq4_nl
template <typename dst_t>
inline void dq_q5_0(const void *vx, int64_t ibs, dst_t *yy, int tid) {
    const block_q5_0* x = (const block_q5_0*) vx + ibs * (QK_K / QK5_0);
    const int64_t il = tid / 8, ib = tid % 8;
    dst_t* y = yy + 32 * ib + 4 * il;
    const uint8_t* qs = x[ib].qs + 4 * il;
    const uint32_t qh = (uint32_t) x[ib].qh[0] | ((uint32_t) x[ib].qh[1] << 8) | ((uint32_t) x[ib].qh[2] << 16) |
                        ((uint32_t) x[ib].qh[3] << 24);
    const float d = (float) x[ib].d;
    for (int j = 0; j < 4; ++j) {
        const int k = 4 * (int) il + j;
        const int x0 = (qs[j] & 0xf) | (((qh >> k) << 4) & 0x10);
        const int x1 = (qs[j] >> 4) | ((qh >> (k + 12)) & 0x10);
        y[j + 0] = cvt<dst_t>((x0 - 16) * d);
        y[j + 16] = cvt<dst_t>((x1 - 16) * d);
    }
}

template <typename dst_t>
__dpct_inline__ void
dq_dispatch(int ty, const void *vx, int64_t ibs, dst_t *y, int tid) {
    switch (ty) {
        case 6: dq_q5_0(vx, ibs, y, tid); break;
        case 16: dq_iq2_xxs(vx, ibs, y, tid);
            break;
        case 17: dq_iq2_xs(vx, ibs, y, tid);
            break;
        case 18: dq_iq3_xxs(vx, ibs, y, tid);
            break;
        case 20: dq_iq4_nl(vx, ibs, y, tid); break;
        case 21: dq_iq3_s(vx, ibs, y, tid); break;
        case 22: dq_iq2_s(vx, ibs, y, tid); break;
        case 29: dq_iq1_m(vx, ibs, y, tid); break;
        case 19: dq_iq1_s(vx, ibs, y, tid); break;
        case 23: dq_iq4_xs(vx, ibs, y, tid); break;
        case 11: dq_q3_k(vx, ibs, y, tid); break;
        case 42: dq_q2_0(vx, ibs, y, tid); break;
        default: break;
    }
}

// flat: superblock i -> y + 256 i
template <typename dst_t>
__dpct_inline__ void dequant_flat_kernel(
    int ty, const void *__restrict__ vx, dst_t *__restrict__ y) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = item_ct1.get_group(2);
    dq_dispatch<dst_t>(ty, vx, i, y + i * QK_K, item_ct1.get_local_id(2));
}
// gate/up: superblock i of a role matrix (n_embd/256 per row) -> interleaved row 2r + parity
__dpct_inline__ void dequant_gu_kernel(
    int ty, const void *__restrict__ gate, const void *__restrict__ up,
    int64_t per_row, sycl::half *__restrict__ y) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = item_ct1.get_group(2);
    const int parity = item_ct1.get_group(1);
    const int64_t r = i / per_row, c = i % per_row;
    dq_dispatch<sycl::half>(ty, parity ? up : gate, i,
                            y + ((2 * r + parity) * per_row + c) * QK_K,
                            item_ct1.get_local_id(2));
}

// dequant_gu_kernel for a mixed layer: the gate blocks by tg, the up blocks by tu (the same interleaved rows)
__dpct_inline__ void dequant_gu2_kernel(
    int tg, int tu, const void *__restrict__ gate, const void *__restrict__ up,
    int64_t per_row, sycl::half *__restrict__ y) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = item_ct1.get_group(2);
    const int parity = item_ct1.get_group(1);
    const int64_t r = i / per_row, c = i % per_row;
    dq_dispatch<sycl::half>(parity ? tu : tg, parity ? up : gate, i,
                            y + ((2 * r + parity) * per_row + c) * QK_K,
                            item_ct1.get_local_id(2));
}

bool is_iq(int t) { return t == 16 || t == 17 || t == 18 || t == 19 || t == 20 || t == 21 || t == 22 || t == 23 || t == 29 || t == 42 || t == 11; }

}  // namespace

bool iq_supported(int t) noexcept { return is_iq(t); }

size_t iq_row_bytes(int t, int64_t n) noexcept {
    switch (t) {
        case 2: return (size_t) (n / 32) * sizeof(block_q4_0);
        case 6: return (size_t) (n / 32) * sizeof(block_q5_0);
        case 8: return (size_t) (n / 32) * sizeof(block_q8_0);
        case 12: return (size_t) (n / 256) * sizeof(block_q4_K);
        case 13: return (size_t) (n / 256) * sizeof(block_q5_K);
        case 14: return (size_t) (n / 256) * sizeof(block_q6_K);
        case 16: return (size_t) (n / 256) * sizeof(block_iq2_xxs);
        case 17: return (size_t) (n / 256) * sizeof(block_iq2_xs);
        case 18: return (size_t) (n / 256) * sizeof(block_iq3_xxs);
        case 20: return (size_t) (n / 32) * sizeof(block_iq4_nl);
        case 21: return (size_t) (n / 256) * sizeof(block_iq3_s);
        case 22: return (size_t) (n / 256) * sizeof(block_iq2_s);
        case 29: return (size_t) (n / 256) * sizeof(block_iq1_m);
        case 19: return (size_t) (n / 256) * sizeof(block_iq1_s);
        case 23: return (size_t) (n / 256) * sizeof(block_iq4_xs);
        case 10: return (size_t) (n / 256) * sizeof(block_q2_K);   // glm-dsa B3.5: native_expert_layout's Q2_K rows
        case 11: return (size_t) (n / 256) * sizeof(block_q3_K);
        case 42: return (size_t) (n / 64) * sizeof(block_q2_0);
        default: return 0;
    }
}

void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    const long long n = (long long) n_rows * n_cols;
    if (n <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->parallel_for<dpct_kernel_name<class quantize_q8_1_kernel_ac82ba>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (unsigned)((n + 255) / 256)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        quantize_q8_1_kernel(x, (block_q8_1 *)y, n);
                    });
    }
    check("quantize_q8_1_rows");
}

void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const dpct::dim3 grid((unsigned)((n_out + 3) / 4)), block(32, 4);
    const size_t rb = iq_row_bytes(t, n_in);
    dpct::queue_ptr s = maya::gpuport::q_of(stream);
    const auto* W = (const uint8_t*) w;
    const auto* X = (const block_q8_1*) x_q8_1;
    switch (t) {
        case 16: launch_mmvq<16>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 17: launch_mmvq<17>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 18: launch_mmvq<18>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 20: launch_mmvq<20>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 21: launch_mmvq<21>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 22: launch_mmvq<22>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 23: launch_mmvq<23>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 29: launch_mmvq<29>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 19: launch_mmvq<19>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 42: launch_mmvq<42>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        case 13: launch_mmvq<13>(W, rb, X, y, n_in, n_out, ncols, grid, block, s); break;
        default: std::fprintf(stderr, "iq_mmvq: type %d is not supported\n", t); std::exit(1);
    }
    check("iq_mmvq");
}

void iq_dequant_f16(int t, const void* src, int64_t n, uint16_t* dst, void* stream) {
    // (+ Q5_0: a routed down matrix of unsloth's Qwen3.8 UD-IQ2_XS; iq_supported() stays the i-quant set)
    if (n % 256 != 0 || !(is_iq(t) || t == 6)) { std::fprintf(stderr, "iq_dequant_f16: bad arguments\n"); std::exit(1); }
    {
        
        
        
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            ((sycl::queue *)(maya::gpuport::q_of(stream)))->get_device(),
            {sycl::aspect::fp16});

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->submit([&](sycl::handler &cgh) {
                
                
                
                
                
                
                
                
                

                cgh.parallel_for<dpct_kernel_name<
                    class dequant_flat_kernel_fae96c, sycl::half>>(
                    sycl::nd_range<3>(sycl::range(1, 1, (unsigned)(n / 256)) *
                                          sycl::range(1, 1, 32),
                                      sycl::range(1, 1, 32)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        dequant_flat_kernel<sycl::half>(
                            t, src, (sycl::half *)dst);
                    });
            });
    }
    check("iq_dequant_f16");
}

namespace {
__dpct_inline__ void embed_rows_kernel(
    int ty, const uint8_t *__restrict__ table, size_t row_bytes,
    const int32_t *__restrict__ tokens, int64_t n_embd, float *__restrict__ y) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(1);
    const int64_t b = item_ct1.get_group(2);
    const uint8_t* row = table + (size_t) tokens[t] * row_bytes;
    dq_dispatch<float>(ty, row, b, y + (size_t)t * n_embd + b * QK_K,
                       item_ct1.get_local_id(2));
}
}  // namespace

void iq_embed_rows(int t, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok, int64_t n_embd,
                   float* out, void* stream) {
    if (n_tok <= 0) return;
    if (n_embd % 256 != 0 || !is_iq(t)) { std::fprintf(stderr, "iq_embed_rows: bad arguments\n"); std::exit(1); }
    {
        
        
        
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            ((sycl::queue *)(maya::gpuport::q_of(stream)))->get_device(),
            {sycl::aspect::fp16});

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->submit([&](sycl::handler &cgh) {
                
                
                
                
                
                
                
                
                

                cgh.parallel_for<
                    dpct_kernel_name<class embed_rows_kernel_8599b0>>(
                    sycl::nd_range<3>(sycl::range(1, (unsigned)n_tok,
                                                  (unsigned)(n_embd / 256)) *
                                          sycl::range(1, 1, 32),
                                      sycl::range(1, 1, 32)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        embed_rows_kernel(
                            t, (const uint8_t *)table, row_bytes, tokens,
                            n_embd, out);
                    });
            });
    }
    check("iq_embed_rows");
}

void iq_dequant_f32(int t, const void* src, int64_t n, float* dst, void* stream) {
    if (n % 256 != 0 || !is_iq(t)) { std::fprintf(stderr, "iq_dequant_f32: bad arguments\n"); std::exit(1); }
    {
        
        
        
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            ((sycl::queue *)(maya::gpuport::q_of(stream)))->get_device(),
            {sycl::aspect::fp16});

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->submit([&](sycl::handler &cgh) {
                
                
                
                
                
                
                
                
                

                cgh.parallel_for<
                    dpct_kernel_name<class dequant_flat_kernel_d870b4, float>>(
                    sycl::nd_range<3>(sycl::range(1, 1, (unsigned)(n / 256)) *
                                          sycl::range(1, 1, 32),
                                      sycl::range(1, 1, 32)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        dequant_flat_kernel<float>(
                            t, src, dst);
                    });
            });
    }
    check("iq_dequant_f32");
}

void iq_dequant_gu_f16(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst, void* stream) {
    const int64_t per_row = n_embd / 256;
    {
        
        
        
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            ((sycl::queue *)(maya::gpuport::q_of(stream)))->get_device(),
            {sycl::aspect::fp16});

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->submit([&](sycl::handler &cgh) {
                
                
                
                
                
                
                
                
                

                cgh.parallel_for<
                    dpct_kernel_name<class dequant_gu_kernel_7bfd6e>>(
                    sycl::nd_range<3>(
                        sycl::range(1, 2, (unsigned)(n_ff * per_row)) *
                            sycl::range(1, 1, 32),
                        sycl::range(1, 1, 32)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        dequant_gu_kernel(
                            t, gate, up, per_row, (sycl::half *)dst);
                    });
            });
    }
    check("iq_dequant_gu_f16");
}

NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L;
    L.gu_type = gu_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gu_row = iq_row_bytes(gu_type, n_embd);
    L.d_row = iq_row_bytes(d_type, n_ff);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row;
    L.u_type = gu_type;
    L.u_row = L.gu_row;
    return L;
}

NativeExpertLayout native_expert_layout(int gu_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L = native_expert_layout(gu_type, d_type, n_embd, n_ff);
    if (up_type == gu_type || up_type < 0) return L;
    L.u_type = up_type;
    L.u_row = iq_row_bytes(up_type, n_embd);
    L.down_off = L.up_off + (size_t) n_ff * L.u_row;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row;
    return L;
}

void iq_dequant_gu_f16_mixed(int gate_type, int up_type, const void* gate, const void* up, int64_t n_ff,
                             int64_t n_embd, uint16_t* dst, void* stream) {
    if (up_type == gate_type) {
        iq_dequant_gu_f16(gate_type, gate, up, n_ff, n_embd, dst, stream);
        return;
    }
    const int64_t per_row = n_embd / 256;
    {
        
        
        
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            ((sycl::queue *)(maya::gpuport::q_of(stream)))->get_device(),
            {sycl::aspect::fp16});

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->submit([&](sycl::handler &cgh) {
                
                
                
                
                
                
                
                
                

                cgh.parallel_for<
                    dpct_kernel_name<class dequant_gu2_kernel_867950>>(
                    sycl::nd_range<3>(
                        sycl::range(1, 2, (unsigned)(n_ff * per_row)) *
                            sycl::range(1, 1, 32),
                        sycl::range(1, 1, 32)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        dequant_gu2_kernel(
                            gate_type, up_type, gate, up, per_row,
                            (sycl::half *)dst);
                    });
            });
    }
    check("iq_dequant_gu_f16_mixed");
}

size_t native_expert_scratch_bytes(int64_t cap, int64_t n_ff) {
    const size_t f = (size_t) cap * (size_t) n_ff * sizeof(float);
    return 3 * ((f + 255) & ~(size_t) 255) + (((size_t) cap * (size_t) (n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255);
}

bool native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           float swiglu_limit) {
    // glm-dsa B3.5: a type with no kernel below (the two switches' cases) is refused before any launch and reported by
    // the caller; it stopped the process (std::exit) when the K-quants were missing
    const auto has_kernel = [](int t) { return (t >= 10 && t <= 14) || (t >= 16 && t <= 23) || t == 29 || t == 42; };
    if (!has_kernel(L.gu_type) || !(has_kernel(L.d_type) || L.d_type == 6)) {   // (down: Maya v1.1.55 Q5_0 too)
        std::fprintf(stderr, "native_expert_grouped: no kernel for gate/up type %d, down type %d\n", L.gu_type, L.d_type);
        return false;
    }
    if (cap_groups <= 0 || cap_entries <= 0) return true;
    dpct::queue_ptr s = maya::gpuport::q_of(stream);
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    float* h = (float*) ((uint8_t*) scratch + 2 * fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const auto* X = (const block_q8_1*) x_q8_1;
    const dpct::dim3 ggu((unsigned)((2 * L.n_ff + GU_ROWS - 1) / GU_ROWS),
                         (unsigned)cap_groups);
    if (L.u_type >= 0 && L.u_type != L.gu_type) {
        // a mixed layer: the gate rows by their type, the up rows by theirs (two launches, the same products)
        const dpct::dim3 gh((unsigned)((L.n_ff + GU_ROWS - 1) / GU_ROWS),
                            (unsigned)cap_groups);
        if (!has_kernel(L.u_type) || L.gu_type == 42 || L.u_type == 42 ||
            !launch_gu_half<false>(L.gu_type, gh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate) ||
            !launch_gu_half<true>(L.u_type, gh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, up)) {
            std::fprintf(stderr, "native_expert_grouped: no kernel for gate type %d with up type %d\n", L.gu_type,
                         L.u_type);
            return false;
        }
    } else switch (L.gu_type) {
        case 16: {
            

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->submit([&](sycl::handler &cgh) {
                

                cgh.parallel_for<dpct_kernel_name<class native_gu_kernel_46add8,
                                                  dpct_kernel_scalar<16>>>(
                    sycl::nd_range<3>(ggu * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<16>(grp_ptr, grp_start, n_groups,
                                                 ent_tok, X, L, gate, up);
                        });
            });
        } break;
        case 17: {
            

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->submit([&](sycl::handler &cgh) {
                

                cgh.parallel_for<dpct_kernel_name<class native_gu_kernel_fcb1b1,
                                                  dpct_kernel_scalar<17>>>(
                    sycl::nd_range<3>(ggu * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<17>(grp_ptr, grp_start, n_groups,
                                                 ent_tok, X, L, gate, up);
                        });
            });
        } break;
        case 18: {
            

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->submit([&](sycl::handler &cgh) {
                

                cgh.parallel_for<dpct_kernel_name<class native_gu_kernel_ff0ebb,
                                                  dpct_kernel_scalar<18>>>(
                    sycl::nd_range<3>(ggu * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<18>(grp_ptr, grp_start, n_groups,
                                                 ent_tok, X, L, gate, up);
                        });
            });
        } break;
        case 21: {
            

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->submit([&](sycl::handler &cgh) {
                

                cgh.parallel_for<dpct_kernel_name<class native_gu_kernel_2298ff,
                                                  dpct_kernel_scalar<21>>>(
                    sycl::nd_range<3>(ggu * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<21>(grp_ptr, grp_start, n_groups,
                                                 ent_tok, X, L, gate, up);
                        });
            });
        } break;
        case 22: {
            

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->submit([&](sycl::handler &cgh) {
                

                cgh.parallel_for<dpct_kernel_name<class native_gu_kernel_ca7bd7,
                                                  dpct_kernel_scalar<22>>>(
                    sycl::nd_range<3>(ggu * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<22>(grp_ptr, grp_start, n_groups,
                                                 ent_tok, X, L, gate, up);
                        });
            });
        } break;
        case 23: {
            

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->submit([&](sycl::handler &cgh) {
                

                cgh.parallel_for<dpct_kernel_name<class native_gu_kernel_63c201,
                                                  dpct_kernel_scalar<23>>>(
                    sycl::nd_range<3>(ggu * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<23>(grp_ptr, grp_start, n_groups,
                                                 ent_tok, X, L, gate, up);
                        });
            });
        } break;
        case 29: {
            

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->submit([&](sycl::handler &cgh) {
                

                cgh.parallel_for<dpct_kernel_name<class native_gu_kernel_6a8b64,
                                                  dpct_kernel_scalar<29>>>(
                    sycl::nd_range<3>(ggu * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<29>(grp_ptr, grp_start, n_groups,
                                                 ent_tok, X, L, gate, up);
                        });
            });
        } break;
        case 19: {
            

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->submit([&](sycl::handler &cgh) {
                

                cgh.parallel_for<dpct_kernel_name<class native_gu_kernel_d50a6a,
                                                  dpct_kernel_scalar<19>>>(
                    sycl::nd_range<3>(ggu * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<19>(grp_ptr, grp_start, n_groups,
                                                 ent_tok, X, L, gate, up);
                        });
            });
        } break;
        case 42: {
            

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->submit([&](sycl::handler &cgh) {
                

                cgh.parallel_for<dpct_kernel_name<class native_gu_kernel_f08bb7,
                                                  dpct_kernel_scalar<42>>>(
                    sycl::nd_range<3>(ggu * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<42>(grp_ptr, grp_start, n_groups,
                                                 ent_tok, X, L, gate, up);
                        });
            });
        } break;
        case 10: {
            

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->submit([&](sycl::handler &cgh) {
                

                cgh.parallel_for<dpct_kernel_name<class native_gu_kernel_b2ca7f,
                                                  dpct_kernel_scalar<10>>>(
                    sycl::nd_range<3>(ggu * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<10>(grp_ptr, grp_start, n_groups,
                                                 ent_tok, X, L, gate, up);
                        });
            });
        } break;
        case 11: {
            

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->submit([&](sycl::handler &cgh) {
                

                cgh.parallel_for<dpct_kernel_name<class native_gu_kernel_cb10ca,
                                                  dpct_kernel_scalar<11>>>(
                    sycl::nd_range<3>(ggu * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<11>(grp_ptr, grp_start, n_groups,
                                                 ent_tok, X, L, gate, up);
                        });
            });
        } break;
        case 12: {
            

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->submit([&](sycl::handler &cgh) {
                

                cgh.parallel_for<dpct_kernel_name<class native_gu_kernel_6e0394,
                                                  dpct_kernel_scalar<12>>>(
                    sycl::nd_range<3>(ggu * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<12>(grp_ptr, grp_start, n_groups,
                                                 ent_tok, X, L, gate, up);
                        });
            });
        } break;
        case 13: {
            

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->submit([&](sycl::handler &cgh) {
                

                cgh.parallel_for<dpct_kernel_name<class native_gu_kernel_1aeacf,
                                                  dpct_kernel_scalar<13>>>(
                    sycl::nd_range<3>(ggu * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<13>(grp_ptr, grp_start, n_groups,
                                                 ent_tok, X, L, gate, up);
                        });
            });
        } break;
        case 14: {
            

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->submit([&](sycl::handler &cgh) {
                

                cgh.parallel_for<dpct_kernel_name<class native_gu_kernel_30091d,
                                                  dpct_kernel_scalar<14>>>(
                    sycl::nd_range<3>(ggu * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<14>(grp_ptr, grp_start, n_groups,
                                                 ent_tok, X, L, gate, up);
                        });
            });
        } break;
        case 20: {
            

            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            s->submit([&](sycl::handler &cgh) {
                

                cgh.parallel_for<dpct_kernel_name<class native_gu_kernel_3f2a01,
                                                  dpct_kernel_scalar<20>>>(
                    sycl::nd_range<3>(ggu * sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            native_gu_kernel<20>(grp_ptr, grp_start, n_groups,
                                                 ent_tok, X, L, gate, up);
                        });
            });
        } break;
        default: std::fprintf(stderr, "native_expert_grouped: gate/up type %d\n", L.gu_type); return false;
    }
    check("native_expert_grouped/gu");
    const long long nh = (long long) cap_entries * L.n_ff;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class swiglu_entries_kernel_f94561>>(
            sycl::nd_range<3>(sycl::range(1, 1, (unsigned)((nh + 255) / 256)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                swiglu_entries_kernel(gate, up, h, swiglu_limit, nh);
            });
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->parallel_for<dpct_kernel_name<class quantize_q8_1_kernel_52fcb7>>(
            sycl::nd_range<3>(sycl::range(1, 1, (unsigned)((nh + 255) / 256)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                quantize_q8_1_kernel(h, hq, nh);
            });
    }
    const dpct::dim3 gd((unsigned)((L.n_embd + 7) / 8), (unsigned)cap_groups);
    switch (L.d_type) {
    case 6: {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class native_down_kernel_a663ac,
                                              dpct_kernel_scalar<6>>>(
                sycl::nd_range<3>(gd * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_down_kernel<6>(grp_ptr, grp_start, n_groups,
                                              ent_dst, hq, L, out);
                    });
        });
    } break;
    case 18: {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class native_down_kernel_8fb11c,
                                              dpct_kernel_scalar<18>>>(
                sycl::nd_range<3>(gd * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_down_kernel<18>(grp_ptr, grp_start, n_groups,
                                               ent_dst, hq, L, out);
                    });
        });
    } break;
    case 20: {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class native_down_kernel_58ab65,
                                              dpct_kernel_scalar<20>>>(
                sycl::nd_range<3>(gd * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_down_kernel<20>(grp_ptr, grp_start, n_groups,
                                               ent_dst, hq, L, out);
                    });
        });
    } break;
    case 23: {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class native_down_kernel_d62d1a,
                                              dpct_kernel_scalar<23>>>(
                sycl::nd_range<3>(gd * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_down_kernel<23>(grp_ptr, grp_start, n_groups,
                                               ent_dst, hq, L, out);
                    });
        });
    } break;
    case 42: {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class native_down_kernel_a58a01,
                                              dpct_kernel_scalar<42>>>(
                sycl::nd_range<3>(gd * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_down_kernel<42>(grp_ptr, grp_start, n_groups,
                                               ent_dst, hq, L, out);
                    });
        });
    } break;
    case 10: {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class native_down_kernel_9597f6,
                                              dpct_kernel_scalar<10>>>(
                sycl::nd_range<3>(gd * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_down_kernel<10>(grp_ptr, grp_start, n_groups,
                                               ent_dst, hq, L, out);
                    });
        });
    } break;
    case 11: {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class native_down_kernel_42c535,
                                              dpct_kernel_scalar<11>>>(
                sycl::nd_range<3>(gd * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_down_kernel<11>(grp_ptr, grp_start, n_groups,
                                               ent_dst, hq, L, out);
                    });
        });
    } break;
    case 12: {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class native_down_kernel_5ffff1,
                                              dpct_kernel_scalar<12>>>(
                sycl::nd_range<3>(gd * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_down_kernel<12>(grp_ptr, grp_start, n_groups,
                                               ent_dst, hq, L, out);
                    });
        });
    } break;
    case 13: {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class native_down_kernel_42039f,
                                              dpct_kernel_scalar<13>>>(
                sycl::nd_range<3>(gd * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_down_kernel<13>(grp_ptr, grp_start, n_groups,
                                               ent_dst, hq, L, out);
                    });
        });
    } break;
    case 14: {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class native_down_kernel_97bd5d,
                                              dpct_kernel_scalar<14>>>(
                sycl::nd_range<3>(gd * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_down_kernel<14>(grp_ptr, grp_start, n_groups,
                                               ent_dst, hq, L, out);
                    });
        });
    } break;
    case 16: {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class native_down_kernel_2f7afe,
                                              dpct_kernel_scalar<16>>>(
                sycl::nd_range<3>(gd * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_down_kernel<16>(grp_ptr, grp_start, n_groups,
                                               ent_dst, hq, L, out);
                    });
        });
    } break;
    case 17: {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class native_down_kernel_d04ec6,
                                              dpct_kernel_scalar<17>>>(
                sycl::nd_range<3>(gd * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_down_kernel<17>(grp_ptr, grp_start, n_groups,
                                               ent_dst, hq, L, out);
                    });
        });
    } break;
    case 19: {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class native_down_kernel_cf04f5,
                                              dpct_kernel_scalar<19>>>(
                sycl::nd_range<3>(gd * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_down_kernel<19>(grp_ptr, grp_start, n_groups,
                                               ent_dst, hq, L, out);
                    });
        });
    } break;
    case 21: {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class native_down_kernel_b45417,
                                              dpct_kernel_scalar<21>>>(
                sycl::nd_range<3>(gd * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_down_kernel<21>(grp_ptr, grp_start, n_groups,
                                               ent_dst, hq, L, out);
                    });
        });
    } break;
    case 22: {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class native_down_kernel_77bd0e,
                                              dpct_kernel_scalar<22>>>(
                sycl::nd_range<3>(gd * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_down_kernel<22>(grp_ptr, grp_start, n_groups,
                                               ent_dst, hq, L, out);
                    });
        });
    } break;
    case 29: {
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            

            cgh.parallel_for<dpct_kernel_name<class native_down_kernel_4d87be,
                                              dpct_kernel_scalar<29>>>(
                sycl::nd_range<3>(gd * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        native_down_kernel<29>(grp_ptr, grp_start, n_groups,
                                               ent_dst, hq, L, out);
                    });
        });
    } break;
        default: std::fprintf(stderr, "native_expert_grouped: down type %d\n", L.d_type); return false;
    }
    check("native_expert_grouped/down");
    return true;   // glm-dsa B3.5: launched
}
}  // namespace maya::kernels

// ---- Volta prompt experts (MAYA_PF_WMMA): a group's experts as one launch of FP16 tensor-core tiles, the weights
// dequantized into shared memory by dq_dispatch (the FP16 path's own formulas), the activations FP16, FP32 sums.
// Replaces MMQ's dp4a products on sm_70, and the FP16 path's dequantize-to-global + one cuBLAS call per expert.
#if !defined(__HIPCC__)
namespace maya::kernels {
namespace {
constexpr int WG_BM = 64, WG_BN = 128, WG_THREADS = 256, WG_XK = 128, WG_MT = 4;
// The static codebook a TY carries (the kernel's `codebook`), which counts toward the block's shared memory.
constexpr size_t wg_codebook_words(int ty) {
    return (size_t) (ty == 22 ? 1024 : ty == 21 ? 256 : ty == 18 ? 128 : 2);
}
constexpr size_t gemm_iq_f16_grouped_smem(int wk, int xk = WG_XK) {
    return (size_t) WG_BN * (wk + 8) * 2 + (size_t) WG_BM * (xk + 8) * 2;
}
// A block covers 128 weight rows of one expert and up to MT * WG_BM token rows.
// Each weight chunk is decoded once into shared memory; activations use a BM x XK tile.
// Eight warps use 32 x 32 m-tiles and FP32 accumulators for MT m-tiles.
// DEC selects the decoder: 0 dq_dispatch (WK 256) or, for TY 18/21/22 at WK 128, dq_iq3_xxs_half / dq_iq3_s_half /
// dq_iq2_s_half, 1 Q2_0 (64 values), 2 IQ4_NL (32 values).  Two tile shapes: the wide one (MT = WG_MT = 4, 256 token
// rows, one block per SM) and the small one (MT = 2, 128 token rows, 43 KiB of weight tile at XK 64 or 39 KiB at
// XK 32, plus the static codebook under 48 KiB, so two blocks fit one V100 SM).  The launcher picks the shape from
// the launch's largest expert; both are exact and differ only in how many token rows share one weight decode.
// Optional ids gather input rows.  With a weight table (wsrc 1 = gate/up, 2 = down) expert e's matrix is the
// table's device pointer; otherwise experts are contiguous with expert_bytes stride.
template <int WK, int DEC, int TY = 0, int XK = WG_XK, int MT = WG_MT>
/*
DPCT1110: The total declared local variable size in device function
gemm_iq_f16_grouped_kernel exceeds 128 bytes and may cause high register
pressure. Consult with your hardware vendor to find the total register size
available and adjust the code, or use smaller sub-group size to avoid high
register pressure.
*/
__dpct_inline__ void gemm_iq_f16_grouped_kernel(
    int ty, const uint8_t *__restrict__ W, size_t expert_bytes,
    size_t row_bytes, int K, const sycl::half *__restrict__ X, int ldx,
    const int32_t *__restrict__ bounds, const int32_t *__restrict__ ids,
    int ch_per_e, float *__restrict__ Y, int ldy, int wsrc,
    GroupedWeightTable tbl, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    static_assert(gemm_iq_f16_grouped_smem(WK, XK) >=
                  (size_t)WG_BM * (WG_BN + 4) * sizeof(float));
    static_assert(DEC != 2 || WK == 128, "IQ4_NL decodes one 128-value chunk per k0 step");
    static_assert(MT != 2 || (WK == 128 && (XK == 64 || (TY == 22 && XK == 32))),
                  "the two-m-tile tiles are the 128-value chunks; only IQ2_S's 8 KiB codebook needs XK 32");
    static_assert(MT != 2 || wg_codebook_words(TY) * sizeof(uint64_t) + gemm_iq_f16_grouped_smem(WK, XK) <= 48 * 1024,
                  "a small tile's static codebook and dynamic tiles must fit 48 KiB so two blocks fit one SM");
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 700

    constexpr int LDW = WK + 8, LDX = XK + 8;
    auto wg_smem = (unsigned char *)dpct_local;
    sycl::half *sw = reinterpret_cast<sycl::half *>(wg_smem); // [BN][LDW]
    sycl::half *sx = sw + WG_BN * LDW;                        // [BM][LDX]
    const int e = item_ct1.get_group(1) / ch_per_e,
              ch = item_ct1.get_group(1) % ch_per_e;
    const int c0 = bounds[e] + ch * MT * WG_BM, r1 = bounds[e + 1];
    if (c0 >= r1) return;
    const int crow = sycl::min(MT * WG_BM, r1 - c0);
    const int nmt = (crow + WG_BM - 1) / WG_BM;
    const int n0 = item_ct1.get_group(2) * WG_BN;
    const uint8_t* we = wsrc == 0 ? W + (size_t) e * expert_bytes
                                  : (const uint8_t*) (wsrc == 1 ? tbl.gu[e] : tbl.dn[e]);
    const int tid = item_ct1.get_local_id(2), warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;                     // rows wm*32, cols wn*32 of an m-tile
    auto &codebook = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        uint64_t[wg_codebook_words(TY)]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto* grid32 = reinterpret_cast<uint32_t*>(codebook);
    auto* grid8 = reinterpret_cast<int8_t*>(codebook);
    if constexpr (DEC == 0 && TY != 0) {
        if constexpr (TY == 22) {
#pragma unroll
            for (int i = tid; i < 1024; i += WG_THREADS)
                codebook[i] = iq2s_grid[i];
        } else if constexpr (TY == 21) {
#pragma unroll
            for (int i = tid; i < 512; i += WG_THREADS)
                grid32[i] = iq3s_grid[i];
        } else if constexpr (TY == 18) {
#pragma unroll
            for (int i = tid; i < 256; i += WG_THREADS)
                grid32[i] = iq3xxs_grid[i];
        } else if (tid < 16) grid8[tid] = kvalues_iq4nl[tid];
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    } else if constexpr (DEC == 2) {
        if (tid < 16) grid8[tid] = kvalues_iq4nl[tid];
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }
    /*
    DPCT1135: Please check if joint_matrix implementations support the
    combination of data type and matrix shape type in the target hardware.
    */
    dpct::experimental::matrix::joint_matrix<
        dpct::experimental::matrix::accumulator, 16, 16, 16, float>
        acc[MT][2][2];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b)
                sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    acc[t][a][b].get(), 0.0f);
    // the activation tiles in order (k0, m-tile, half): the next one's XQ uint4 per thread are loaded into registers
    // while the current one is multiplied (the first before the weights' dequantization)
    constexpr int XQ = WG_BM * (XK / 8) / WG_THREADS;
    const int nx = WK / XK, per_k = nmt * nx, total = (K / WK) * per_k;
    sycl::uint4 xr[XQ];
    auto load_x = [&](int it) {
        const int kb = it / per_k, rem = it % per_k, t = rem / nx, xh = rem % nx;
        const int rows = sycl::min(WG_BM, crow - t * WG_BM);
#pragma unroll
        for (int q = 0; q < XQ; ++q) {
            const int i = tid + q * WG_THREADS, r = i / (XK / 8), c = (i % (XK / 8)) * 8;
            const int row = c0 + t * WG_BM + r;                  // the output row; ids gathers its input row
            xr[q] = r < rows ? *reinterpret_cast<const sycl::uint4 *>(
                                   X + (size_t)(ids ? ids[row] : row) * ldx +
                                   kb * WK + xh * XK + c)
                             : sycl::uint4(0, 0, 0, 0);
        }
    };
    load_x(0);
    int it = 0;
    for (int k0 = 0; k0 < K; k0 += WK) {
        if constexpr (DEC == 0) {
            if constexpr (WK == 128 && (TY == 18 || TY == 21 || TY == 22)) {
                // The small tile: a WK-128 chunk is one 128-value half of an IQ3_XXS / IQ3_S / IQ2_S superblock,
                // its sub-blocks ib = 4*kh .. 4*kh + 3 landing at columns 0 .. 127, sixteen lanes to a row and two
                // rows per warp, so a lane decodes the same eight values per half as the 256-value decoders below
                // give it per superblock.  The wide tile keeps those decoders.
                const int kh = (k0 % 256) / 128, sub = lane & 15, rr = lane >> 4;
                for (int r = 2 * warp + rr; r < WG_BN; r += 2 * (WG_THREADS / 32)) {
                    const uint8_t* wr = we + (size_t) (n0 + r) * row_bytes;
                    auto* out = sw + r * LDW;
                    if constexpr (TY == 18)
                        dq_iq3_xxs_half(wr, k0 / 256, kh, sub, out, grid32);
                    else if constexpr (TY == 21)
                        dq_iq3_s_half(wr, k0 / 256, kh, sub, out, grid32);
                    else dq_iq2_s_half(wr, k0 / 256, kh, sub, out, codebook);
                }
            } else {
                for (int r = warp; r < WG_BN; r += WG_THREADS / 32) {
                    const auto* wr = we + (size_t) (n0 + r) * row_bytes;
                    auto* out = sw + r * LDW;
                    if constexpr (TY == 22)
                        dq_iq2_s(wr, k0 / 256, out, lane, codebook);
                    else if constexpr (TY == 21)
                        dq_iq3_s(wr, k0 / 256, out, lane, grid32);
                    else if constexpr (TY == 18)
                        dq_iq3_xxs(wr, k0 / 256, out, lane, grid32);
                    else if constexpr (TY == 23) dq_iq4_xs(
                        wr, k0 / 256, out, lane, grid8);
                    else dq_dispatch<sycl::half>(
                        ty, wr, k0 / 256, out, lane);
                }
            }
        } else if constexpr (DEC == 1) {
            const int r = tid >> 1, blk = tid & 1;               // one thread per (row, 64-value block)
            const block_q2_0* b = reinterpret_cast<const block_q2_0*>(we + (size_t) (n0 + r) * row_bytes) + k0 / 64 + blk;
            // Codes select {-d, signed zero, d, 2*d}. Pack two exact FP16 weights with
            // a byte permutation instead of repeated integer-to-float conversions.
            const uint32_t d = sycl::bit_cast<unsigned short, sycl::half>(b->d);
            const uint32_t z = sycl::bit_cast<unsigned short, sycl::half>(
                b->d *
                sycl::vec<float, 1>(0.0f)
                    .convert<sycl::half, sycl::rounding_mode::automatic>()[0]);
            const uint32_t twice =
                sycl::bit_cast<unsigned short, sycl::half>(b->d + b->d);
            const uint32_t table01 = (d ^ 0x8000u) | (z << 16);
            const uint32_t table23 = d | (twice << 16);
            sycl::uint4 q4;
            memcpy(&q4, b->qs, 16);
            const uint8_t* qb = reinterpret_cast<const uint8_t*>(&q4);
            sycl::half *o = sw + r * LDW + blk * 64;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const unsigned q = qb[c] >> (4 * pair);
                    const unsigned a = (q & 3u) << 1, b = ((q >> 2) & 3u) << 1;
                    const unsigned selector = 0x1010u | a | (a << 4) | (b << 8) | (b << 12);
                    *reinterpret_cast<uint32_t *>(o + 4 * c + 2 * pair) =
                        dpct::byte_level_permute(table01, table23, selector);
                }
            }
        } else {
            const int r = tid >> 1, h = tid & 1;                 // one thread per (row, 64-value half of the chunk)
            const block_iq4_nl* b = reinterpret_cast<const block_iq4_nl*>(we + (size_t) (n0 + r) * row_bytes) + k0 / 32 + 2 * h;
            sycl::half *o = sw + r * LDW + h * 64;
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const sycl::half2 d = sycl::half2(b[blk].d, b[blk].d);
                const uint8_t* qs = b[blk].qs;
#pragma unroll
                for (int j = 0; j < 16; j += 2) {
                    uint16_t q;
                    memcpy(&q, qs + j, sizeof(q));
                    const sycl::half2 lo =
                        sycl::float2((float)grid8[q & 0xf],
                                     (float)grid8[(q >> 8) & 0xf])
                            .convert<sycl::half, sycl::rounding_mode::rte>();
                    const sycl::half2 hi =
                        sycl::float2((float)grid8[(q >> 4) & 0xf],
                                     (float)grid8[q >> 12])
                            .convert<sycl::half, sycl::rounding_mode::rte>();
                    *reinterpret_cast<sycl::half2 *>(o + 32 * blk + j) = d * lo;
                    *reinterpret_cast<sycl::half2 *>(o + 32 * blk + 16 + j) =
                        d * hi;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t >= nmt) break;
#pragma unroll 1
            for (int xh = 0; xh < WK / XK; ++xh, ++it) {
                /*
                DPCT1118: SYCL group functions and algorithms must be
                encountered in converged control flow. You may need to adjust
                the code.
                */
                /*
                DPCT1065: Consider replacing sycl::nd_item::barrier() with
                sycl::nd_item::barrier(sycl::access::fence_space::local_space)
                for better performance if there is no access to global memory.
                */
                item_ct1.barrier(); // the previous X tile is consumed (and W is
                                    // written)
#pragma unroll
                for (int q = 0; q < XQ; ++q) {
                    const int i = tid + q * WG_THREADS, r = i / (XK / 8), c = (i % (XK / 8)) * 8;
                    *reinterpret_cast<sycl::uint4 *>(sx + r * LDX + c) = xr[q];
                }
                /*
                DPCT1118: SYCL group functions and algorithms must be
                encountered in converged control flow. You may need to adjust
                the code.
                */
                /*
                DPCT1065: Consider replacing sycl::nd_item::barrier() with
                sycl::nd_item::barrier(sycl::access::fence_space::local_space)
                for better performance if there is no access to global memory.
                */
                item_ct1.barrier();
                if (it + 1 < total) load_x(it + 1);
#pragma unroll
                for (int kk = 0; kk < XK; kk += 16) {
                    /*
                    DPCT1135: Please check if joint_matrix implementations
                    support the combination of data type and matrix shape type
                    in the target hardware.
                    */
                    dpct::experimental::matrix::joint_matrix<
                        dpct::experimental::matrix::a, 16, 16, 16, sycl::half,
                        dpct::experimental::matrix::row_major>
                        a[2];
                    /*
                    DPCT1135: Please check if joint_matrix implementations
                    support the combination of data type and matrix shape type
                    in the target hardware.
                    */
                    dpct::experimental::matrix::joint_matrix<
                        dpct::experimental::matrix::b, 16, 16, 16, sycl::half,
                        dpct::experimental::matrix::col_major>
                        b[2];
#pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        sycl::ext::oneapi::experimental::matrix::
                            joint_matrix_load(
                                sycl::ext::oneapi::this_work_item::
                                    get_sub_group(),
                                a[f].get(),
                                sycl::address_space_cast<
                                    sycl::access::address_space::generic_space,
                                    sycl::access::decorated::no,
                                    const sycl::half>(
                                    sx + (wm * 32 + f * 16) * LDX + kk),
                                LDX);
                        sycl::ext::oneapi::experimental::matrix::
                            joint_matrix_load(
                                sycl::ext::oneapi::this_work_item::
                                    get_sub_group(),
                                b[f].get(),
                                sycl::address_space_cast<
                                    sycl::access::address_space::generic_space,
                                    sycl::access::decorated::no,
                                    const sycl::half>(sw +
                                                      (wn * 32 + f * 16) * LDW +
                                                      xh * XK + kk),
                                LDW);
                    }
#pragma unroll
                    for (int fa = 0; fa < 2; ++fa)
#pragma unroll
                        for (int fb = 0; fb < 2;
                             ++fb) sycl::ext::oneapi::experimental::matrix::
                            joint_matrix_mad(sycl::ext::oneapi::this_work_item::
                                                 get_sub_group(),
                                             acc[t][fa][fb].get(), a[fa].get(),
                                             b[fb].get(), acc[t][fa][fb].get());
                }
            }
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier(); // W is consumed before the next chunk
    }
    float* so = reinterpret_cast<float*>(wg_smem);               // [BM][BN + 4] per m-tile
    constexpr int LDO = WG_BN + 4;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t >= nmt) break;
        const int rows = sycl::min(WG_BM, crow - t * WG_BM);
#pragma unroll
        for (int fa = 0; fa < 2; ++fa)
#pragma unroll
            for (int fb = 0; fb < 2; ++fb)
                sycl::ext::oneapi::experimental::matrix::joint_matrix_store(
                    sycl::ext::oneapi::this_work_item::get_sub_group(),
                    acc[t][fa][fb].get(),
                    sycl::address_space_cast<
                        sycl::access::address_space::generic_space,
                        sycl::access::decorated::no, float>(
                        so + (wm * 32 + fa * 16) * LDO + wn * 32 + fb * 16),
                    LDO,
                    sycl::ext::oneapi::experimental::matrix::layout::row_major);
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        for (int i = tid; i < rows * (WG_BN / 4); i += WG_THREADS) {
            const int r = i / (WG_BN / 4), c = (i % (WG_BN / 4)) * 4;
            *reinterpret_cast<sycl::float4 *>(
                Y + (size_t)(c0 + t * WG_BM + r) * ldy + n0 + c) =
                *reinterpret_cast<const sycl::float4 *>(so + r * LDO + c);
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }
#endif
}

// The FP16 tensor cores need sm_70+, and the dynamic-shared-memory attribute is per device (a two-GPU process must
// raise it on each card): cache, per device, which instantiations the attribute was accepted for.  A 128 x 264-half
// weight tile is 83 KiB, past the 64 KiB a Turing card allows and within Volta's / Ampere's opt-in limit.  The bits:
// 1 queried, 2 the WK-256 gate/up kernels, 4 the WK-128 Q2_0 kernel, 8 the wide WK-128 IQ4_NL kernel,
// 16 the small IQ3_S tile, 32 the small IQ4_NL tile, 64 the small IQ3_XXS tile, 128 the small IQ2_S tile.  Each
// tile shape has its own bit: a device that refuses one attribute must keep that shape on the MMQ path rather than
// launch a kernel whose tile was never attributed.
unsigned gemm_iq_f16_grouped_caps(int dev) try {
    static thread_local unsigned per_dev[64];   // per-thread: two prefill objects may first touch one device at once
    if (dev < 0 || dev >= 64) return 0;
    if (!(per_dev[dev] & 1u)) {
        unsigned caps = 1u;                      // queried
        int major = 0;
        if (DPCT_CHECK_ERROR(
                major = dpct::get_device(dev).get_major_version()) == 0 &&
            major >= 7) {
            /*
            DPCT1027: The call to cudaFuncSetAttribute was replaced with 0
            because SYCL currently does not support corresponding setting.
            */
            const bool gu = 0 == 0;
            /*
            DPCT1027: The call to cudaFuncSetAttribute was replaced with 0
            because SYCL currently does not support corresponding setting.
            */
            const bool g18 = 0 == 0;
            /*
            DPCT1027: The call to cudaFuncSetAttribute was replaced with 0
            because SYCL currently does not support corresponding setting.
            */
            const bool g21 = 0 == 0;
            /*
            DPCT1027: The call to cudaFuncSetAttribute was replaced with 0
            because SYCL currently does not support corresponding setting.
            */
            const bool g22 = 0 == 0;
            /*
            DPCT1027: The call to cudaFuncSetAttribute was replaced with 0
            because SYCL currently does not support corresponding setting.
            */
            const bool g23 = 0 == 0;
            /*
            DPCT1027: The call to cudaFuncSetAttribute was replaced with 0
            because SYCL currently does not support corresponding setting.
            */
            const bool d1 = 0 == 0;
            /*
            DPCT1027: The call to cudaFuncSetAttribute was replaced with 0
            because SYCL currently does not support corresponding setting.
            */
            const bool d2 = 0 == 0;
            /*
            DPCT1027: The call to cudaFuncSetAttribute was replaced with 0
            because SYCL currently does not support corresponding setting.
            */
            const bool d21 = 0 == 0;
            /*
            DPCT1027: The call to cudaFuncSetAttribute was replaced with 0
            because SYCL currently does not support corresponding setting.
            */
            const bool d2s = 0 == 0;
            /*
            DPCT1027: The call to cudaFuncSetAttribute was replaced with 0
            because SYCL currently does not support corresponding setting.
            */
            const bool d18 = 0 == 0;
            /*
            DPCT1027: The call to cudaFuncSetAttribute was replaced with 0
            because SYCL currently does not support corresponding setting.
            */
            const bool d22 = 0 == 0;
            /*
            DPCT1010: SYCL uses exceptions to report errors and does not
            use the error codes. The cudaGetLastError function call was replaced
            with 0. You need to rewrite this code.
            */
            if (!gu || !g18 || !g21 || !g22 || !g23 || !d1 || !d2 || !d21 ||
                !d2s || !d18 || !d22)(void) 0;
            caps |= ((gu && g18 && g21 && g22 && g23) ? 2u : 0u) | (d1 ? 4u : 0u) | (d2 ? 8u : 0u) |
                    (d21 ? 16u : 0u) | (d2s ? 32u : 0u) | (d18 ? 64u : 0u) | (d22 ? 128u : 0u);
        }
        per_dev[dev] = caps;
    }
    return per_dev[dev];
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
}  // namespace

bool gemm_iq_f16_grouped_supported(int dev) { return (gemm_iq_f16_grouped_caps(dev) & 2u) != 0; }

bool gemm_iq_f16_grouped(int ty, const void *W, size_t expert_bytes, int n_out,
                         int K, const void *X, int ldx, const int32_t *bounds,
                         int n_experts, int max_rows, float *Y, int ldy,
                         void *stream, const int32_t *ids,
                         const GroupedWeightTable *indirect, bool down) try {
    if (n_out <= 0 || K <= 0 || n_out % WG_BN != 0 || n_experts <= 0 || max_rows <= 0) return false;
    if (indirect != nullptr && n_experts > indirect->n) return false;   // the table must cover the whole launch
    if (ldx < K || ldx % 8 != 0 || ldy < n_out || ldy % 4 != 0) return false;   // uint4 loads / float4 stores
    int dev = 0;
    if (DPCT_CHECK_ERROR(dev = dpct::get_current_device_id()) != 0 || dev < 0 ||
        dev >= 64) return false;
    // The IQ gate/up formats and IQ4_NL use 128-row tiles for short groups and 256-row tiles for wide groups.
    // The weight chunk is 128 values for IQ4_NL and Q2_0, and 128 (short) or 256 (wide) for IQ3_XXS / IQ3_S / IQ2_S.
    const int dec = ty == 42 ? 1 : ty == 20 ? 2 : 0;
    // A gate/up superblock is 256 values, so its K must split into whole 256-value chunks; the Q2_0 and IQ4_NL
    // kernels work on 64- and 32-value blocks, so a 640-column down product splits into whole 128-value chunks.
    if (dec == 0 ? (K % 256 != 0 || !is_iq(ty)) : K % 128 != 0) return false;
    const unsigned caps = gemm_iq_f16_grouped_caps(dev);
    // The small tile decodes a weight chunk once per 128 token rows but hides the decode behind two blocks per
    // SM, which wins while the group's largest expert holds at most one chunk; past that the wide tile's half as
    // frequent weight decode pays for its single block.  Both tiles are exact: only the chunking differs.
    const bool small = max_rows <= 2 * WG_BM && (dec == 2 || (dec == 0 && (ty == 18 || ty == 21 || ty == 22)));
    const unsigned need = small ? (dec == 2 ? 32u : ty == 22 ? 128u : ty == 18 ? 64u : 16u)
                                : dec == 0 ? 2u : dec == 1 ? 4u : 8u;
    if (!(caps & need)) return false;
    const size_t row_bytes = iq_row_bytes(ty, K);
    const int mt = small || dec == 1 ? 2 : WG_MT;
    const int chunks = (max_rows + mt * WG_BM - 1) / (mt * WG_BM);
    const dpct::dim3 grid((unsigned)(n_out / WG_BN),
                          (unsigned)(n_experts * chunks));
    dpct::queue_ptr s = maya::gpuport::q_of(stream);
    const uint8_t* w = (const uint8_t*) W;
    const sycl::half *x = (const sycl::half *)X;
    const int wsrc = indirect == nullptr ? 0 : (down ? 2 : 1);
    const GroupedWeightTable tbl = indirect != nullptr ? *indirect : GroupedWeightTable{};
    if (dec == 0 && small && ty == 18)
    {
        
        
        
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            
            
            
            

            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(gemm_iq_f16_grouped_smem(128, 64)), cgh);

            cgh.parallel_for<
                dpct_kernel_name<class gemm_iq_f16_grouped_kernel_42e8a5,
                                 dpct_kernel_scalar<128>, dpct_kernel_scalar<0>,
                                 dpct_kernel_scalar<18>, dpct_kernel_scalar<64>,
                                 dpct_kernel_scalar<2>>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, WG_THREADS),
                                  sycl::range(1, 1, WG_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    gemm_iq_f16_grouped_kernel<128, 0, 18, 64, 2>(
                        ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids,
                        chunks, Y, ldy, wsrc, tbl,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else if (dec == 0 && small && ty == 21)
    {
        
        
        
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            
            
            
            

            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(gemm_iq_f16_grouped_smem(128, 64)), cgh);

            cgh.parallel_for<
                dpct_kernel_name<class gemm_iq_f16_grouped_kernel_c545a7,
                                 dpct_kernel_scalar<128>, dpct_kernel_scalar<0>,
                                 dpct_kernel_scalar<21>, dpct_kernel_scalar<64>,
                                 dpct_kernel_scalar<2>>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, WG_THREADS),
                                  sycl::range(1, 1, WG_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    gemm_iq_f16_grouped_kernel<128, 0, 21, 64, 2>(
                        ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids,
                        chunks, Y, ldy, wsrc, tbl,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else if (dec == 0 && small && ty == 22)
    {
        
        
        
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            
            
            
            

            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(gemm_iq_f16_grouped_smem(128, 32)), cgh);

            cgh.parallel_for<
                dpct_kernel_name<class gemm_iq_f16_grouped_kernel_e5144a,
                                 dpct_kernel_scalar<128>, dpct_kernel_scalar<0>,
                                 dpct_kernel_scalar<22>, dpct_kernel_scalar<32>,
                                 dpct_kernel_scalar<2>>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, WG_THREADS),
                                  sycl::range(1, 1, WG_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    gemm_iq_f16_grouped_kernel<128, 0, 22, 32, 2>(
                        ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids,
                        chunks, Y, ldy, wsrc, tbl,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else if (dec == 0 && ty == 18)
    {
        
        
        
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            
            
            
            

            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(gemm_iq_f16_grouped_smem(256)), cgh);

            /*
            DPCT1050: The template argument of the dpct_kernel_name could
            not be deduced. You need to update this code.
            */
            cgh.parallel_for<
                dpct_kernel_name<class gemm_iq_f16_grouped_kernel_809ea5,
                                 dpct_kernel_scalar<256>, dpct_kernel_scalar<0>,
                                 dpct_kernel_scalar<18>>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, WG_THREADS),
                                  sycl::range(1, 1, WG_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    gemm_iq_f16_grouped_kernel<256, 0, 18>(
                        ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids,
                        chunks, Y, ldy, wsrc, tbl,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else if (dec == 0 && ty == 21)
    {
        
        
        
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            
            
            
            

            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(gemm_iq_f16_grouped_smem(256)), cgh);

            /*
            DPCT1050: The template argument of the dpct_kernel_name could
            not be deduced. You need to update this code.
            */
            cgh.parallel_for<
                dpct_kernel_name<class gemm_iq_f16_grouped_kernel_e53fc3,
                                 dpct_kernel_scalar<256>, dpct_kernel_scalar<0>,
                                 dpct_kernel_scalar<21>>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, WG_THREADS),
                                  sycl::range(1, 1, WG_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    gemm_iq_f16_grouped_kernel<256, 0, 21>(
                        ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids,
                        chunks, Y, ldy, wsrc, tbl,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else if (dec == 0 && ty == 22)
    {
        
        
        
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            
            
            
            

            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(gemm_iq_f16_grouped_smem(256)), cgh);

            /*
            DPCT1050: The template argument of the dpct_kernel_name could
            not be deduced. You need to update this code.
            */
            cgh.parallel_for<
                dpct_kernel_name<class gemm_iq_f16_grouped_kernel_48f04a,
                                 dpct_kernel_scalar<256>, dpct_kernel_scalar<0>,
                                 dpct_kernel_scalar<22>>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, WG_THREADS),
                                  sycl::range(1, 1, WG_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    gemm_iq_f16_grouped_kernel<256, 0, 22>(
                        ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids,
                        chunks, Y, ldy, wsrc, tbl,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else if (dec == 0 && ty == 23)
    {
        
        
        
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            
            
            
            

            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(gemm_iq_f16_grouped_smem(256)), cgh);

            /*
            DPCT1050: The template argument of the dpct_kernel_name could
            not be deduced. You need to update this code.
            */
            cgh.parallel_for<
                dpct_kernel_name<class gemm_iq_f16_grouped_kernel_32324c,
                                 dpct_kernel_scalar<256>, dpct_kernel_scalar<0>,
                                 dpct_kernel_scalar<23>>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, WG_THREADS),
                                  sycl::range(1, 1, WG_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    gemm_iq_f16_grouped_kernel<256, 0, 23>(
                        ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids,
                        chunks, Y, ldy, wsrc, tbl,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else if (dec == 0)
    {
        
        
        
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            
            
            
            

            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(gemm_iq_f16_grouped_smem(256)), cgh);

            /*
            DPCT1050: The template argument of the dpct_kernel_name could
            not be deduced. You need to update this code.
            */
            cgh.parallel_for<
                dpct_kernel_name<class gemm_iq_f16_grouped_kernel_3b4c60,
                                 dpct_kernel_scalar<256>, dpct_kernel_scalar<0>>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, WG_THREADS),
                                  sycl::range(1, 1, WG_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    gemm_iq_f16_grouped_kernel<256, 0>(
                        ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids,
                        chunks, Y, ldy, wsrc, tbl,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else if (dec == 1)
    {
        
        
        
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            
            
            
            

            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(gemm_iq_f16_grouped_smem(128, 64)), cgh);

            cgh.parallel_for<
                dpct_kernel_name<class gemm_iq_f16_grouped_kernel_becdfb,
                                 dpct_kernel_scalar<128>, dpct_kernel_scalar<1>,
                                 dpct_kernel_scalar<0>, dpct_kernel_scalar<64>,
                                 dpct_kernel_scalar<2>>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, WG_THREADS),
                                  sycl::range(1, 1, WG_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    gemm_iq_f16_grouped_kernel<128, 1, 0, 64, 2>(
                        ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids,
                        chunks, Y, ldy, wsrc, tbl,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else if (small)
    {
        
        
        
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            
            
            
            

            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(gemm_iq_f16_grouped_smem(128, 64)), cgh);

            cgh.parallel_for<
                dpct_kernel_name<class gemm_iq_f16_grouped_kernel_226313,
                                 dpct_kernel_scalar<128>, dpct_kernel_scalar<2>,
                                 dpct_kernel_scalar<0>, dpct_kernel_scalar<64>,
                                 dpct_kernel_scalar<2>>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, WG_THREADS),
                                  sycl::range(1, 1, WG_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    gemm_iq_f16_grouped_kernel<128, 2, 0, 64, 2>(
                        ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids,
                        chunks, Y, ldy, wsrc, tbl,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else {
        
        
        
        
        
        
        
        
        

        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(s->get_device(), {sycl::aspect::fp16});

        s->submit([&](sycl::handler &cgh) {
            
            
            
            
            
            
            
            
            

            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range(gemm_iq_f16_grouped_smem(128)), cgh);

            /*
            DPCT1050: The template argument of the dpct_kernel_name could
            not be deduced. You need to update this code.
            */
            cgh.parallel_for<
                dpct_kernel_name<class gemm_iq_f16_grouped_kernel_7f25cb,
                                 dpct_kernel_scalar<128>, dpct_kernel_scalar<2>>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, WG_THREADS),
                                  sycl::range(1, 1, WG_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    gemm_iq_f16_grouped_kernel<128, 2>(
                        ty, w, expert_bytes, row_bytes, K, x, ldx, bounds, ids,
                        chunks, Y, ldy, wsrc, tbl,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    }
    /*
    DPCT1010: SYCL uses exceptions to report errors and does not use the
    error codes. The cudaGetLastError function call was replaced with 0. You
    need to rewrite this code.
    */
    return 0 == 0;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
}  // namespace maya::kernels
#else
namespace maya::kernels {
bool gemm_iq_f16_grouped(int, const void*, size_t, int, int, const void*, int, const int32_t*, int, int, float*, int, void*,
                         const int32_t*, const GroupedWeightTable*, bool) {
    return false;
}
bool gemm_iq_f16_grouped_supported(int) { return false; }
}  // namespace maya::kernels
#endif
