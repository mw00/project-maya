// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_exl3_fast.cu - CUDA / HIP / Q4_GPU_EMU launchers for clean-room EXL3
// arbitrary-bpw (1.5..8.0 bpw) dequant, GEMV, and GEMM kernels (H6).

#include "q4g_exl3_fast.h"
#include "q4k_exl3_fast.h"
#include "../cpu/q4_cpu_exl3.h"
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    include "q4g_ctx.h"
#endif

#include <chrono>
#include <stdexcept>
#include <vector>

namespace {

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_dequant_entry(const q4a_exl3_fast a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_fast_dequant<NT>(q4_item(), lds, a);
}

template <int NT, int MAX_T>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_gemv_plain_entry(const q4a_exl3_fast a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_fast_gemv_plain<NT, MAX_T>(q4_item(), lds, a);
}

template <int NT, int MAX_T>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_gemv_had_entry(const q4a_exl3_fast a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_fast_gemv_had<NT, MAX_T>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_trellis_had128_entry(const q4a_exl3_trellis a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_trellis_had128<NT>(q4_item(), lds, a);
}

template <int NT, int BT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_trellis_mm_entry(const q4a_exl3_trellis a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_trellis_mm<NT, BT>(q4_item(), lds, a);
}

template <int NT, int BT, bool W32, bool CB_MUL1>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_trellis_warp_entry(const q4a_exl3_trellis a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_trellis_gemv_warp<NT, BT, W32, CB_MUL1>(q4_item(), lds, a);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <int NT, bool W32, bool CB_MUL1>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_trellis_tc_entry(const q4a_exl3_trellis a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_trellis_mm_tc<NT, W32, CB_MUL1>(q4_item(), lds, a);
}

template <int NT, bool W32, bool CB_MUL1>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_trellis_tc16_entry(const q4a_exl3_trellis a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_trellis_mm_tc16<NT, W32, CB_MUL1>(q4_item(), lds, a);
}
#endif

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_moe_pf_pre_had128_entry(const q4a_exl3_moe_pf a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_moe_pf_pre_had128<NT>(q4_item(), lds, a);
}

template <int NT, bool W32, bool CB_MUL1, bool IS_DOWN>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_moe_pf_mm_tc16_entry(const q4a_exl3_moe_pf a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_moe_pf_mm_tc16<NT, W32, CB_MUL1, IS_DOWN>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_moe_pf_swiglu_pre_had128_entry(const q4a_exl3_moe_pf a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_moe_pf_swiglu_pre_had128<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_moe_pf_post_accum_entry(const q4a_exl3_moe_pf a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_moe_pf_post_accum<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_moe_pre_had128_entry(const q4a_exl3_moe_batch a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_moe_pre_had128<NT>(q4_item(), lds, a);
}

template <int NT, bool W32, bool CB_MUL1>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_moe_gu_mm_entry(const q4a_exl3_moe_batch a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_moe_gu_mm<NT, W32, CB_MUL1>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_moe_swiglu_pre_had128_entry(const q4a_exl3_moe_batch a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_moe_swiglu_pre_had128<NT>(q4_item(), lds, a);
}

template <int NT, bool W32, bool CB_MUL1>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_moe_dn_mm_entry(const q4a_exl3_moe_batch a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_moe_dn_mm<NT, W32, CB_MUL1>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_exl3_moe_post_accum_entry(const q4a_exl3_moe_batch a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_moe_post_accum<NT>(q4_item(), lds, a);
}

}  // namespace

namespace maya::exl3 {

void q4g_exl3_fast_check() {
    q4g_check_kernel(&q4g_exl3_dequant_entry<q4k_exl3f_nt>, q4k_exl3f_nt, "q4g_exl3_dequant<256>");
    q4g_check_kernel(&q4g_exl3_gemv_plain_entry<q4k_exl3f_nt, 1>, q4k_exl3f_nt, "q4g_exl3_gemv_plain<256,1>");
    q4g_check_kernel(&q4g_exl3_gemv_plain_entry<q4k_exl3f_nt, 4>, q4k_exl3f_nt, "q4g_exl3_gemv_plain<256,4>");
    q4g_check_kernel(&q4g_exl3_gemv_had_entry<q4k_exl3f_nt, 1>, q4k_exl3f_nt, "q4g_exl3_gemv_had<256,1>");
    q4g_check_kernel(&q4g_exl3_gemv_had_entry<q4k_exl3f_nt, 4>, q4k_exl3f_nt, "q4g_exl3_gemv_had<256,4>");
    q4g_check_kernel(&q4g_exl3_trellis_had128_entry<128>, 128, "q4g_exl3_trellis_had128<128>");
    q4g_check_kernel(&q4g_exl3_trellis_mm_entry<256, 1>, 256, "q4g_exl3_trellis_mm<256,1>");
    q4g_check_kernel(&q4g_exl3_trellis_mm_entry<256, 4>, 256, "q4g_exl3_trellis_mm<256,4>");
    q4g_check_kernel(&q4g_exl3_trellis_warp_entry<256, 1, true, true>, 256, "q4g_exl3_trellis_warp<256,1,W32,M1>");
    q4g_check_kernel(&q4g_exl3_trellis_warp_entry<256, 1, true, false>, 256, "q4g_exl3_trellis_warp<256,1,W32,G>");
    q4g_check_kernel(&q4g_exl3_trellis_warp_entry<256, 1, false, true>, 256, "q4g_exl3_trellis_warp<256,1,W64,M1>");
    q4g_check_kernel(&q4g_exl3_trellis_warp_entry<256, 1, false, false>, 256, "q4g_exl3_trellis_warp<256,1,W64,G>");
    q4g_check_kernel(&q4g_exl3_trellis_warp_entry<512, 1, true, true>, 512, "q4g_exl3_trellis_warp<512,1,W32,M1>");
    q4g_check_kernel(&q4g_exl3_trellis_warp_entry<512, 1, true, false>, 512, "q4g_exl3_trellis_warp<512,1,W32,G>");
    q4g_check_kernel(&q4g_exl3_trellis_warp_entry<512, 1, false, true>, 512, "q4g_exl3_trellis_warp<512,1,W64,M1>");
    q4g_check_kernel(&q4g_exl3_trellis_warp_entry<512, 1, false, false>, 512, "q4g_exl3_trellis_warp<512,1,W64,G>");
    q4g_check_kernel(&q4g_exl3_trellis_warp_entry<256, 4, true, true>, 256, "q4g_exl3_trellis_warp<256,4,W32,M1>");
    q4g_check_kernel(&q4g_exl3_trellis_warp_entry<256, 4, true, false>, 256, "q4g_exl3_trellis_warp<256,4,W32,G>");
    q4g_check_kernel(&q4g_exl3_trellis_warp_entry<256, 4, false, true>, 256, "q4g_exl3_trellis_warp<256,4,W64,M1>");
    q4g_check_kernel(&q4g_exl3_trellis_warp_entry<256, 4, false, false>, 256, "q4g_exl3_trellis_warp<256,4,W64,G>");
    q4g_check_kernel(&q4g_exl3_moe_pre_had128_entry<128>, 128, "q4g_exl3_moe_pre_had128<128>");
    q4g_check_kernel(&q4g_exl3_moe_gu_mm_entry<256, true, true>, 256, "q4g_exl3_moe_gu_mm<256,W32,M1>");
    q4g_check_kernel(&q4g_exl3_moe_gu_mm_entry<256, true, false>, 256, "q4g_exl3_moe_gu_mm<256,W32,G>");
    q4g_check_kernel(&q4g_exl3_moe_gu_mm_entry<256, false, true>, 256, "q4g_exl3_moe_gu_mm<256,W64,M1>");
    q4g_check_kernel(&q4g_exl3_moe_gu_mm_entry<256, false, false>, 256, "q4g_exl3_moe_gu_mm<256,W64,G>");
    q4g_check_kernel(&q4g_exl3_moe_gu_mm_entry<512, true, true>, 512, "q4g_exl3_moe_gu_mm<512,W32,M1>");
    q4g_check_kernel(&q4g_exl3_moe_gu_mm_entry<512, true, false>, 512, "q4g_exl3_moe_gu_mm<512,W32,G>");
    q4g_check_kernel(&q4g_exl3_moe_gu_mm_entry<512, false, true>, 512, "q4g_exl3_moe_gu_mm<512,W64,M1>");
    q4g_check_kernel(&q4g_exl3_moe_gu_mm_entry<512, false, false>, 512, "q4g_exl3_moe_gu_mm<512,W64,G>");
    q4g_check_kernel(&q4g_exl3_moe_swiglu_pre_had128_entry<128>, 128, "q4g_exl3_moe_swiglu_pre_had128<128>");
    q4g_check_kernel(&q4g_exl3_moe_dn_mm_entry<256, true, true>, 256, "q4g_exl3_moe_dn_mm<256,W32,M1>");
    q4g_check_kernel(&q4g_exl3_moe_dn_mm_entry<256, true, false>, 256, "q4g_exl3_moe_dn_mm<256,W32,G>");
    q4g_check_kernel(&q4g_exl3_moe_dn_mm_entry<256, false, true>, 256, "q4g_exl3_moe_dn_mm<256,W64,M1>");
    q4g_check_kernel(&q4g_exl3_moe_dn_mm_entry<256, false, false>, 256, "q4g_exl3_moe_dn_mm<256,W64,G>");
    q4g_check_kernel(&q4g_exl3_moe_post_accum_entry<128>, 128, "q4g_exl3_moe_post_accum<128>");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4g_exl3_trellis_tc_entry<256, true, true>, 256, "q4g_exl3_trellis_tc<256,W32,M1>");
    q4g_check_kernel(&q4g_exl3_trellis_tc_entry<256, true, false>, 256, "q4g_exl3_trellis_tc<256,W32,G>");
    q4g_check_kernel(&q4g_exl3_trellis_tc_entry<256, false, true>, 256, "q4g_exl3_trellis_tc<256,W64,M1>");
    q4g_check_kernel(&q4g_exl3_trellis_tc_entry<256, false, false>, 256, "q4g_exl3_trellis_tc<256,W64,G>");
    q4g_check_kernel(&q4g_exl3_trellis_tc16_entry<128, true, true>, 128, "q4g_exl3_trellis_tc16<128,W32,M1>");
    q4g_check_kernel(&q4g_exl3_trellis_tc16_entry<128, true, false>, 128, "q4g_exl3_trellis_tc16<128,W32,G>");
    q4g_check_kernel(&q4g_exl3_trellis_tc16_entry<128, false, true>, 128, "q4g_exl3_trellis_tc16<128,W64,M1>");
    q4g_check_kernel(&q4g_exl3_trellis_tc16_entry<128, false, false>, 128, "q4g_exl3_trellis_tc16<128,W64,G>");
#endif
    q4g_check_kernel(&q4g_exl3_moe_pf_pre_had128_entry<128>, 128, "q4g_exl3_moe_pf_pre_had128<128>");
    q4g_check_kernel(&q4g_exl3_moe_pf_mm_tc16_entry<128, true, true, false>, 128, "q4g_exl3_moe_pf_gu<128,W32,M1>");
    q4g_check_kernel(&q4g_exl3_moe_pf_mm_tc16_entry<128, true, false, false>, 128, "q4g_exl3_moe_pf_gu<128,W32,G>");
    q4g_check_kernel(&q4g_exl3_moe_pf_mm_tc16_entry<128, false, true, false>, 128, "q4g_exl3_moe_pf_gu<128,W64,M1>");
    q4g_check_kernel(&q4g_exl3_moe_pf_mm_tc16_entry<128, false, false, false>, 128, "q4g_exl3_moe_pf_gu<128,W64,G>");
    q4g_check_kernel(&q4g_exl3_moe_pf_swiglu_pre_had128_entry<128>, 128, "q4g_exl3_moe_pf_swiglu_pre_had128<128>");
    q4g_check_kernel(&q4g_exl3_moe_pf_mm_tc16_entry<128, true, true, true>, 128, "q4g_exl3_moe_pf_dn<128,W32,M1>");
    q4g_check_kernel(&q4g_exl3_moe_pf_mm_tc16_entry<128, true, false, true>, 128, "q4g_exl3_moe_pf_dn<128,W32,G>");
    q4g_check_kernel(&q4g_exl3_moe_pf_mm_tc16_entry<128, false, true, true>, 128, "q4g_exl3_moe_pf_dn<128,W64,M1>");
    q4g_check_kernel(&q4g_exl3_moe_pf_mm_tc16_entry<128, false, false, true>, 128, "q4g_exl3_moe_pf_dn<128,W64,G>");
    q4g_check_kernel(&q4g_exl3_moe_pf_post_accum_entry<128>, 128, "q4g_exl3_moe_pf_post_accum<128>");
}

void gpu_dequant(int device_id, void *stream, const uint8_t *d_w, float *d_out,
                 uint32_t n_out, uint32_t n_in, uint32_t bits_x2) {
    if (n_out == 0u || n_in == 0u) return;
    if ((n_in & 255u) != 0u || !valid_bits_x2(bits_x2)) {
        throw std::invalid_argument("exl3::gpu_dequant: invalid n_in or bits_x2");
    }
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_exl3_fast a{};
    a.w       = d_w;
    a.y       = d_out;
    a.n_out   = n_out;
    a.n_in    = n_in;
    a.bits_x2 = bits_x2;
    const uint32_t nt = n_in / 256u;
    void (*k)(const q4a_exl3_fast) = &q4g_exl3_dequant_entry<q4k_exl3f_nt>;
    Q4_LAUNCH(k, dim3((unsigned) nt, (unsigned) n_out, 1u), dim3((unsigned) q4k_exl3f_nt),
              q4a_exl3f_dequant_lds(), reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void gpu_gemm(int device_id, void *stream, const uint8_t *d_w, const float *d_x, float *d_y,
              uint32_t T, uint32_t n_out, uint32_t n_in, uint32_t bits_x2, bool has_hadamard) {
    if (T == 0u || n_out == 0u || n_in == 0u) return;
    if ((n_in & 255u) != 0u || !valid_bits_x2(bits_x2)) {
        throw std::invalid_argument("exl3::gpu_gemm: invalid n_in or bits_x2");
    }
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4g_stream_t s = reinterpret_cast<q4g_stream_t>(stream);

    // Single batched 2D launch across all T tokens (zero host loop overhead).
    q4a_exl3_fast a{};
    a.w       = d_w;
    a.x       = d_x;
    a.y       = d_y;
    a.T       = T;
    a.n_out   = n_out;
    a.n_in    = n_in;
    a.bits_x2 = bits_x2;

    if (!has_hadamard) {
        const unsigned gx = (unsigned) ((n_out + 15u) / 16u);
        if (T == 1u) {
            void (*k)(const q4a_exl3_fast) = &q4g_exl3_gemv_plain_entry<q4k_exl3f_nt, 1>;
            Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_exl3f_nt), 0, s, a);
        } else {
            const unsigned gy = (unsigned) ((T + 3u) / 4u);
            void (*k)(const q4a_exl3_fast) = &q4g_exl3_gemv_plain_entry<q4k_exl3f_nt, 4>;
            Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_exl3f_nt), 0, s, a);
        }
    } else {
        if (T == 1u) {
            void (*k)(const q4a_exl3_fast) = &q4g_exl3_gemv_had_entry<q4k_exl3f_nt, 1>;
            Q4_LAUNCH(k, dim3((unsigned) n_out, 1u, 1u), dim3((unsigned) q4k_exl3f_nt),
                      q4a_exl3f_had_gemm_lds(), s, a);
        } else {
            const unsigned gy = (unsigned) ((T + 3u) / 4u);
            void (*k)(const q4a_exl3_fast) = &q4g_exl3_gemv_had_entry<q4k_exl3f_nt, 4>;
            Q4_LAUNCH(k, dim3((unsigned) n_out, gy, 1u), dim3((unsigned) q4k_exl3f_nt),
                      q4a_exl3f_had_gemm_lds(), s, a);
        }
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void gpu_trellis_had128(int device_id, void *stream, const float *d_x, uint32_t ldx,
                        const uint16_t *d_scales, float *d_y, uint32_t ldy,
                        uint32_t T, uint32_t dim, uint32_t mode, float alpha) {
    if (T == 0u || dim == 0u) return;
    if ((dim & 127u) != 0u) {
        throw std::invalid_argument("exl3::gpu_trellis_had128: dim must be multiple of 128");
    }
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_exl3_trellis a{};
    a.scales = d_scales;
    a.x      = d_x;
    a.y      = d_y;
    a.T      = T;
    a.K      = dim;
    a.ldx    = ldx ? ldx : dim;
    a.ldy    = ldy ? ldy : dim;
    a.mode   = mode;
    a.alpha  = alpha;
    void (*k)(const q4a_exl3_trellis) = &q4g_exl3_trellis_had128_entry<128>;
    Q4_LAUNCH(k, dim3((unsigned) (dim / 128u), (unsigned) T, 1u), dim3(128u),
              q4a_exl3_trellis_had128_lds(), reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void gpu_trellis_mm(int device_id, void *stream, const uint8_t *d_trellis, const float *d_x_rot,
                    float *d_y_rot, uint32_t T, uint32_t K, uint32_t N, uint32_t k2, uint32_t codebook) {
    if (T == 0u || K == 0u || N == 0u) return;
    if ((K & 127u) != 0u || (N & 127u) != 0u || k2 < 2u || k2 > 16u) {
        throw std::invalid_argument("exl3::gpu_trellis_mm: invalid geometry or k2");
    }
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_exl3_trellis a{};
    a.trellis  = reinterpret_cast<const uint32_t *>(d_trellis);
    a.x        = d_x_rot;
    a.y        = d_y_rot;
    a.T        = T;
    a.K        = K;
    a.N        = N;
    a.k2       = k2;
    a.codebook = codebook;
    q4g_stream_t s = reinterpret_cast<q4g_stream_t>(stream);
    const uint32_t n_tiles = N / 16u;
    const uint32_t k_tiles = K / 16u;
    const bool     is_mul1 = (codebook == 2u);
    const bool     w32     = (k2 <= 8u);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (T >= 4u) {
        static q4g_cuda_cap_cache tc_cap;
        if (tc_cap.query(&q4g_exl3_trellis_tc_entry<256, true, true>, 70, 0u, q4g_peer_context_generation())) {
            const unsigned gx = (unsigned) ((n_tiles + 3u) / 4u);
            if (T >= 32u) {
                if (w32) {
                    const unsigned gy = (unsigned) ((T + 63u) / 64u);
                    if (gx * gy >= 8u) {
                        void (*k)(const q4a_exl3_trellis) = is_mul1 ? &q4g_exl3_trellis_tc_entry<256, true, true>
                                                                    : &q4g_exl3_trellis_tc_entry<256, true, false>;
                        Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3(256u), q4a_exl3_trellis_tc_lds(), s, a);
                        Q4G_CHECK(Q4G(GetLastError)());
                        return;
                    }
                } else {
                    const unsigned gy = (unsigned) ((T + 31u) / 32u);
                    if (gx * gy >= 8u) {
                        void (*k)(const q4a_exl3_trellis) = is_mul1 ? &q4g_exl3_trellis_tc_entry<256, false, true>
                                                                    : &q4g_exl3_trellis_tc_entry<256, false, false>;
                        Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3(256u), q4a_exl3_trellis_tc_lds(), s, a);
                        Q4G_CHECK(Q4G(GetLastError)());
                        return;
                    }
                }
            }
            const unsigned gy16 = (unsigned) ((T + 15u) / 16u);
            if (gx * gy16 >= 4u) {
                void (*k)(const q4a_exl3_trellis) =
                    w32 ? (is_mul1 ? &q4g_exl3_trellis_tc16_entry<128, true, true>
                                   : &q4g_exl3_trellis_tc16_entry<128, true, false>)
                        : (is_mul1 ? &q4g_exl3_trellis_tc16_entry<128, false, true>
                                   : &q4g_exl3_trellis_tc16_entry<128, false, false>);
                Q4_LAUNCH(k, dim3(gx, gy16, 1u), dim3(128u), q4a_exl3_trellis_tc16_lds(), s, a);
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
        }
    }
#endif
    if (T == 1u) {
        if (k_tiles >= 32u && n_tiles <= 96u) {
            const size_t lds = q4a_exl3_trellis_warp_lds<512, 1>();
            void (*k)(const q4a_exl3_trellis) =
                w32 ? (is_mul1 ? &q4g_exl3_trellis_warp_entry<512, 1, true, true>
                               : &q4g_exl3_trellis_warp_entry<512, 1, true, false>)
                    : (is_mul1 ? &q4g_exl3_trellis_warp_entry<512, 1, false, true>
                               : &q4g_exl3_trellis_warp_entry<512, 1, false, false>);
            Q4_LAUNCH(k, dim3((unsigned) n_tiles, 1u, 1u), dim3(512u), lds, s, a);
        } else {
            const size_t lds = q4a_exl3_trellis_warp_lds<256, 1>();
            void (*k)(const q4a_exl3_trellis) =
                w32 ? (is_mul1 ? &q4g_exl3_trellis_warp_entry<256, 1, true, true>
                               : &q4g_exl3_trellis_warp_entry<256, 1, true, false>)
                    : (is_mul1 ? &q4g_exl3_trellis_warp_entry<256, 1, false, true>
                               : &q4g_exl3_trellis_warp_entry<256, 1, false, false>);
            Q4_LAUNCH(k, dim3((unsigned) n_tiles, 1u, 1u), dim3(256u), lds, s, a);
        }
    } else {
        const unsigned gy = (unsigned) ((T + 3u) / 4u);
        const size_t lds  = q4a_exl3_trellis_warp_lds<256, 4>();
        void (*k)(const q4a_exl3_trellis) =
            w32 ? (is_mul1 ? &q4g_exl3_trellis_warp_entry<256, 4, true, true>
                           : &q4g_exl3_trellis_warp_entry<256, 4, true, false>)
                : (is_mul1 ? &q4g_exl3_trellis_warp_entry<256, 4, false, true>
                           : &q4g_exl3_trellis_warp_entry<256, 4, false, false>);
        Q4_LAUNCH(k, dim3((unsigned) n_tiles, gy, 1u), dim3(256u), lds, s, a);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void gpu_trellis_moe_grouped_prefill(int device_id, void *stream, const Exl3MoeGroupedPrefill &batch) {
    static_assert(sizeof(Exl3MoePrefillExpert) == sizeof(q4a_exl3_moe_pf_exp),
                  "Exl3MoePrefillExpert layout must match q4a_exl3_moe_pf_exp");
    if (batch.n_exp == 0u || batch.M_tot == 0u || batch.T == 0u || batch.n_m_tiles == 0u) return;
    if (batch.n_exp > 65535u || (batch.E & 127u) != 0u || (batch.FF & 127u) != 0u || batch.E == 0u || batch.FF == 0u ||
        !batch.d_x || !batch.d_xrot_gu || !batch.d_yrot_gu || !batch.d_xrot_dn || !batch.d_yrot_dn ||
        !batch.d_y_out || !batch.d_experts || !batch.d_tok_idx || !batch.d_tok_wt || !batch.d_row_exp ||
        !batch.d_tile_map || !batch.d_tok_off || !batch.d_tok_rows) {
        throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: invalid batch geometry or pointers");
    }
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4g_stream_t s = reinterpret_cast<q4g_stream_t>(stream);

    // Full pre-launch structural validation (P1-3): use caller's host mirrors when provided
    // (zero D2H stall on production path), otherwise copy the compact metadata arrays to host.
    std::vector<Exl3MoePrefillExpert> tmp_experts;
    std::vector<uint32_t>             tmp_tok_off;
    std::vector<uint32_t>             tmp_tile_map;
    std::vector<int32_t>              tmp_tok_idx;
    std::vector<int32_t>              tmp_row_exp;
    std::vector<uint32_t>             tmp_tok_rows;

    const Exl3MoePrefillExpert *v_experts  = batch.h_experts;
    const uint32_t             *v_tok_off  = batch.h_tok_off;
    const uint32_t             *v_tile_map = batch.h_tile_map;
    const int32_t              *v_tok_idx  = batch.h_tok_idx;
    const int32_t              *v_row_exp  = batch.h_row_exp;
    const uint32_t             *v_tok_rows = batch.h_tok_rows;

    const bool need_d2h = (!v_experts || !v_tok_off || !v_tile_map || !v_tok_idx || !v_row_exp || !v_tok_rows);
    if (need_d2h) {
        if (!v_experts) {
            tmp_experts.resize(batch.n_exp);
            Q4G_CHECK(Q4G(MemcpyAsync)(tmp_experts.data(), batch.d_experts,
                                       batch.n_exp * sizeof(Exl3MoePrefillExpert), Q4G(MemcpyDeviceToHost), s));
            v_experts = tmp_experts.data();
        }
        if (!v_tok_off) {
            tmp_tok_off.resize(static_cast<size_t>(batch.T) + 1u);
            Q4G_CHECK(Q4G(MemcpyAsync)(tmp_tok_off.data(), batch.d_tok_off,
                                       (static_cast<size_t>(batch.T) + 1u) * sizeof(uint32_t),
                                       Q4G(MemcpyDeviceToHost), s));
            v_tok_off = tmp_tok_off.data();
        }
        if (!v_tile_map) {
            tmp_tile_map.resize(batch.n_m_tiles);
            Q4G_CHECK(Q4G(MemcpyAsync)(tmp_tile_map.data(), batch.d_tile_map,
                                       batch.n_m_tiles * sizeof(uint32_t), Q4G(MemcpyDeviceToHost), s));
            v_tile_map = tmp_tile_map.data();
        }
        if (!v_tok_idx) {
            tmp_tok_idx.resize(batch.M_tot);
            Q4G_CHECK(Q4G(MemcpyAsync)(tmp_tok_idx.data(), batch.d_tok_idx,
                                       batch.M_tot * sizeof(int32_t), Q4G(MemcpyDeviceToHost), s));
            v_tok_idx = tmp_tok_idx.data();
        }
        if (!v_row_exp) {
            tmp_row_exp.resize(batch.M_tot);
            Q4G_CHECK(Q4G(MemcpyAsync)(tmp_row_exp.data(), batch.d_row_exp,
                                       batch.M_tot * sizeof(int32_t), Q4G(MemcpyDeviceToHost), s));
            v_row_exp = tmp_row_exp.data();
        }
        if (!v_tok_rows) {
            tmp_tok_rows.resize(batch.M_tot);
            Q4G_CHECK(Q4G(MemcpyAsync)(tmp_tok_rows.data(), batch.d_tok_rows,
                                       batch.M_tot * sizeof(uint32_t), Q4G(MemcpyDeviceToHost), s));
            v_tok_rows = tmp_tok_rows.data();
        }
        Q4G_CHECK(Q4G(StreamSynchronize)(s));
    }

    // 1. Validate CSR endpoints 0..M_tot and monotonicity.
    if (v_tok_off[0] != 0u || v_tok_off[batch.T] != batch.M_tot) {
        throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: tok_off endpoints must be 0..M_tot");
    }
    for (uint32_t t = 0u; t < batch.T; ++t) {
        if (v_tok_off[t] > v_tok_off[t + 1u] || v_tok_off[t + 1u] > batch.M_tot) {
            throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: non-monotone or out-of-range tok_off");
        }
    }

    // 2. Validate expert ranges, weights/width/codebook flags, disjoint complete row cover, and required tile count.
    const uint32_t max_k2_gu = batch.all_w32_gu ? 8u : 16u;
    const uint32_t max_k2_dn = batch.all_w32_dn ? 8u : 16u;
    std::vector<uint32_t> exp_tile_off(static_cast<size_t>(batch.n_exp) + 1u, 0u);
    std::vector<uint8_t>  row_covered(batch.M_tot, 0u);
    uint32_t total_exp_rows = 0u;
    for (uint32_t e = 0u; e < batch.n_exp; ++e) {
        const auto &ex = v_experts[e];
        if (!ex.w1_trellis || !ex.w3_trellis || !ex.w2_trellis) {
            throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: null expert trellis pointer");
        }
        if (ex.row_count == 0u || ex.row_begin > batch.M_tot || ex.row_count > batch.M_tot - ex.row_begin) {
            throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: expert row range out of bounds");
        }
        if (ex.k2_1 < 2u || ex.k2_1 > max_k2_gu || ex.k2_3 < 2u || ex.k2_3 > max_k2_gu ||
            ex.k2_2 < 2u || ex.k2_2 > max_k2_dn) {
            throw std::invalid_argument(
                "exl3::gpu_trellis_moe_grouped_prefill: expert k2 inconsistent with W32 width flag");
        }
        if ((batch.all_mul1_gu && (ex.cb_1 != 2u || ex.cb_3 != 2u)) ||
            (batch.all_mul1_dn && ex.cb_2 != 2u)) {
            throw std::invalid_argument(
                "exl3::gpu_trellis_moe_grouped_prefill: expert codebook inconsistent with MUL1 flag");
        }
        for (uint32_t r = 0u; r < ex.row_count; ++r) {
            const uint32_t m = ex.row_begin + r;
            if (row_covered[m] != 0u) {
                throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: overlapping expert row ranges");
            }
            row_covered[m] = 1u;
        }
        total_exp_rows += ex.row_count;
        const uint32_t nt_e = (ex.row_count + 15u) / 16u;
        exp_tile_off[e + 1u] = exp_tile_off[e] + nt_e;
    }
    const uint32_t expected_tiles = exp_tile_off[batch.n_exp];
    if (total_exp_rows != batch.M_tot) {
        throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: experts do not cover all M_tot rows");
    }
    if (batch.n_m_tiles != expected_tiles) {
        throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: n_m_tiles does not match required tile cover");
    }

    // 3. Validate complete one-to-one tile cover across all experts & local M-tiles (rejects duplicates/replacements).
    std::vector<uint8_t> tile_seen(expected_tiles, 0u);
    for (uint32_t mt = 0u; mt < batch.n_m_tiles; ++mt) {
        const uint32_t packed  = v_tile_map[mt];
        const uint32_t ei      = packed >> 16;
        const uint32_t local_t = packed & 0xffffu;
        if (ei >= batch.n_exp) {
            throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: tile_map expert index out of range");
        }
        const uint32_t nt_e = exp_tile_off[ei + 1u] - exp_tile_off[ei];
        if (local_t >= nt_e) {
            throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: tile_map local tile out of range");
        }
        const uint32_t flat_t = exp_tile_off[ei] + local_t;
        if (tile_seen[flat_t] != 0u) {
            throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: duplicate tile in tile_map");
        }
        tile_seen[flat_t] = 1u;
    }
    for (uint32_t ft = 0u; ft < expected_tiles; ++ft) {
        if (tile_seen[ft] == 0u) {
            throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: incomplete tile_map cover");
        }
    }

    // 4. Validate row_exp consistency and CSR token ownership (tok_idx[tok_rows[k]] == t) with 1-to-1 row cover.
    for (uint32_t m = 0u; m < batch.M_tot; ++m) {
        const int32_t ei = v_row_exp[m];
        if (ei < 0 || static_cast<uint32_t>(ei) >= batch.n_exp) {
            throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: row_exp out of range");
        }
        const auto &ex = v_experts[ei];
        if (m < ex.row_begin || m >= ex.row_begin + ex.row_count) {
            throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: row_exp inconsistent with expert range");
        }
    }
    std::vector<uint8_t> csr_row_seen(batch.M_tot, 0u);
    for (uint32_t t = 0u; t < batch.T; ++t) {
        for (uint32_t k = v_tok_off[t]; k < v_tok_off[t + 1u]; ++k) {
            const uint32_t m = v_tok_rows[k];
            if (m >= batch.M_tot) {
                throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: tok_rows entry out of range");
            }
            if (v_tok_idx[m] != static_cast<int32_t>(t)) {
                throw std::invalid_argument(
                    "exl3::gpu_trellis_moe_grouped_prefill: tok_idx[tok_rows[k]] token ownership mismatch");
            }
            if (csr_row_seen[m] != 0u) {
                throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: duplicate row in tok_rows");
            }
            csr_row_seen[m] = 1u;
        }
    }
    for (uint32_t m = 0u; m < batch.M_tot; ++m) {
        if (csr_row_seen[m] == 0u) {
            throw std::invalid_argument("exl3::gpu_trellis_moe_grouped_prefill: row missing from CSR tok_rows");
        }
    }

    q4a_exl3_moe_pf a{};
    a.x          = batch.d_x;
    a.xrot_gu    = batch.d_xrot_gu;
    a.yrot_gu    = batch.d_yrot_gu;
    a.xrot_dn    = batch.d_xrot_dn;
    a.yrot_dn    = batch.d_yrot_dn;
    a.y_out      = batch.d_y_out;
    a.experts    = reinterpret_cast<const q4a_exl3_moe_pf_exp *>(batch.d_experts);
    a.tok_idx    = batch.d_tok_idx;
    a.tok_wt     = batch.d_tok_wt;
    a.row_exp    = batch.d_row_exp;
    a.tile_map   = batch.d_tile_map;
    a.tok_off    = batch.d_tok_off;
    a.tok_rows   = batch.d_tok_rows;
    a.T          = batch.T;
    a.M_tot      = batch.M_tot;
    a.n_exp      = batch.n_exp;
    a.n_m_tiles  = batch.n_m_tiles;
    a.E          = batch.E;
    a.FF         = batch.FF;
    a.swiglu_lim = batch.swiglu_lim;
    a.add_to_out = batch.add_to_out ? 1u : 0u;
    a.flags      = (batch.all_w32_gu ? 1u : 0u) | (batch.all_w32_dn ? 2u : 0u) |
                   (batch.all_mul1_gu ? 4u : 0u) | (batch.all_mul1_dn ? 8u : 0u);

    const size_t had_lds  = q4a_exl3_trellis_had128_lds();
    const size_t tc16_lds = q4a_exl3_trellis_tc16_lds();
    const unsigned gx_gu  = (unsigned) (((batch.FF / 16u) + 3u) / 4u);
    const unsigned gx_dn  = (unsigned) (((batch.E / 16u) + 3u) / 4u);

    // 1. Fused gather + pre-Had128(w1_suh, w3_suh) across all M_tot rows.
    {
        void (*k)(const q4a_exl3_moe_pf) = &q4g_exl3_moe_pf_pre_had128_entry<128>;
        Q4_LAUNCH(k, dim3((unsigned) (batch.E / 128u), (unsigned) batch.M_tot, 2u), dim3(128u), had_lds, s, a);
    }
    // 2. Grouped 16x64 WMMA TC Gate+Up GEMM across all experts & M-tiles.
    {
        void (*k)(const q4a_exl3_moe_pf) =
            batch.all_w32_gu ? (batch.all_mul1_gu ? &q4g_exl3_moe_pf_mm_tc16_entry<128, true, true, false>
                                                  : &q4g_exl3_moe_pf_mm_tc16_entry<128, true, false, false>)
                             : (batch.all_mul1_gu ? &q4g_exl3_moe_pf_mm_tc16_entry<128, false, true, false>
                                                  : &q4g_exl3_moe_pf_mm_tc16_entry<128, false, false, false>);
        Q4_LAUNCH(k, dim3(gx_gu, (unsigned) batch.n_m_tiles, 2u), dim3(128u), tc16_lds, s, a);
    }
    // 3. Fused post-Had128(w1/w3) + SwiGLU-clamp + pre-Had128(w2_suh) across all M_tot rows.
    {
        void (*k)(const q4a_exl3_moe_pf) = &q4g_exl3_moe_pf_swiglu_pre_had128_entry<128>;
        Q4_LAUNCH(k, dim3((unsigned) (batch.FF / 128u), (unsigned) batch.M_tot, 1u), dim3(128u), had_lds, s, a);
    }
    // 4. Grouped 16x64 WMMA TC Down GEMM across all experts & M-tiles.
    {
        void (*k)(const q4a_exl3_moe_pf) =
            batch.all_w32_dn ? (batch.all_mul1_dn ? &q4g_exl3_moe_pf_mm_tc16_entry<128, true, true, true>
                                                  : &q4g_exl3_moe_pf_mm_tc16_entry<128, true, false, true>)
                             : (batch.all_mul1_dn ? &q4g_exl3_moe_pf_mm_tc16_entry<128, false, true, true>
                                                  : &q4g_exl3_moe_pf_mm_tc16_entry<128, false, false, true>);
        Q4_LAUNCH(k, dim3(gx_dn, (unsigned) batch.n_m_tiles, 1u), dim3(128u), tc16_lds, s, a);
    }
    // 5. Fused post-Had128(w2_svh) + deterministic CSR weighted accumulation into d_y_out[T, E].
    {
        void (*k)(const q4a_exl3_moe_pf) = &q4g_exl3_moe_pf_post_accum_entry<128>;
        Q4_LAUNCH(k, dim3((unsigned) (batch.E / 128u), (unsigned) batch.T, 1u), dim3(128u), had_lds, s, a);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void gpu_trellis_moe_t1(int device_id, void *stream, const Exl3MoeT1Batch &batch) {
    if (batch.grouped_prefill != nullptr) {
        gpu_trellis_moe_grouped_prefill(device_id, stream, *batch.grouped_prefill);
        return;
    }
    if (batch.n_exp == 0u) return;
    if (batch.n_exp > 8u || (batch.E & 127u) != 0u || (batch.FF & 127u) != 0u || batch.E == 0u || batch.FF == 0u) {
        throw std::invalid_argument("exl3::gpu_trellis_moe_t1: invalid batch geometry or n_exp");
    }
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4g_stream_t s = reinterpret_cast<q4g_stream_t>(stream);

    q4a_exl3_moe_batch a{};
    a.x          = batch.d_x;
    a.xrot_gu    = batch.d_xrot_gu;
    a.yrot_gu    = batch.d_yrot_gu;
    a.xrot_dn    = batch.d_xrot_dn;
    a.yrot_dn    = batch.d_yrot_dn;
    a.y_out      = batch.d_y_out;
    a.n_exp      = batch.n_exp;
    a.E          = batch.E;
    a.FF         = batch.FF;
    a.swiglu_lim = batch.swiglu_lim;
    a.add_to_out = batch.add_to_out ? 1u : 0u;

    bool all_w32_gu  = true;
    bool all_w32_dn  = true;
    bool all_mul1_gu = true;
    bool all_mul1_dn = true;
    for (uint32_t i = 0; i < batch.n_exp; ++i) {
        const auto &src = batch.slots[i];
        auto       &dst = a.slots[i];
        dst.w1_tr  = reinterpret_cast<const uint32_t *>(src.w1_trellis);
        dst.w1_suh = src.w1_suh;
        dst.w1_svh = src.w1_svh;
        dst.w3_tr  = reinterpret_cast<const uint32_t *>(src.w3_trellis);
        dst.w3_suh = src.w3_suh;
        dst.w3_svh = src.w3_svh;
        dst.w2_tr  = reinterpret_cast<const uint32_t *>(src.w2_trellis);
        dst.w2_suh = src.w2_suh;
        dst.w2_svh = src.w2_svh;
        dst.k2_1   = src.k2_1;
        dst.k2_3   = src.k2_3;
        dst.k2_2   = src.k2_2;
        dst.cb_1   = src.cb_1;
        dst.cb_3   = src.cb_3;
        dst.cb_2   = src.cb_2;
        dst.weight = src.weight;
        if (src.k2_1 > 8u || src.k2_3 > 8u) all_w32_gu = false;
        if (src.k2_2 > 8u) all_w32_dn = false;
        if (src.cb_1 != 2u || src.cb_3 != 2u) all_mul1_gu = false;
        if (src.cb_2 != 2u) all_mul1_dn = false;
    }

    const size_t had_lds  = q4a_exl3_trellis_had128_lds();
    const size_t warp_lds = q4a_exl3_trellis_warp_lds<256, 1>();

    // 1. Pre-Had128 for all 2*n_exp gate+up matrices in 1 launch.
    {
        void (*k)(const q4a_exl3_moe_batch) = &q4g_exl3_moe_pre_had128_entry<128>;
        Q4_LAUNCH(k, dim3((unsigned) (batch.E / 128u), (unsigned) (2u * batch.n_exp), 1u), dim3(128u),
                  had_lds, s, a);
    }
    // 2. Grouped Gate+Up GEMV across all 2*n_exp matrices in 1 launch (NT=512 when n_exp==1 & small N for 2x SM occupancy).
    if (batch.n_exp == 1u && (batch.FF / 16u) <= 96u && (batch.E / 16u) >= 32u) {
        const size_t warp512_lds = q4a_exl3_trellis_warp_lds<512, 1>();
        void (*k)(const q4a_exl3_moe_batch) =
            all_w32_gu ? (all_mul1_gu ? &q4g_exl3_moe_gu_mm_entry<512, true, true>
                                      : &q4g_exl3_moe_gu_mm_entry<512, true, false>)
                       : (all_mul1_gu ? &q4g_exl3_moe_gu_mm_entry<512, false, true>
                                      : &q4g_exl3_moe_gu_mm_entry<512, false, false>);
        Q4_LAUNCH(k, dim3((unsigned) (batch.FF / 16u), (unsigned) (2u * batch.n_exp), 1u), dim3(512u),
                  warp512_lds, s, a);
    } else {
        void (*k)(const q4a_exl3_moe_batch) =
            all_w32_gu ? (all_mul1_gu ? &q4g_exl3_moe_gu_mm_entry<256, true, true>
                                      : &q4g_exl3_moe_gu_mm_entry<256, true, false>)
                       : (all_mul1_gu ? &q4g_exl3_moe_gu_mm_entry<256, false, true>
                                      : &q4g_exl3_moe_gu_mm_entry<256, false, false>);
        Q4_LAUNCH(k, dim3((unsigned) (batch.FF / 16u), (unsigned) (2u * batch.n_exp), 1u), dim3(256u),
                  warp_lds, s, a);
    }
    // 3. LDS-Fused post-Had128(w1/w3) + SwiGLU-clamp + pre-Had128(w2) in 1 launch.
    {
        void (*k)(const q4a_exl3_moe_batch) = &q4g_exl3_moe_swiglu_pre_had128_entry<128>;
        Q4_LAUNCH(k, dim3((unsigned) (batch.FF / 128u), (unsigned) batch.n_exp, 1u), dim3(128u),
                  had_lds, s, a);
    }
    // 4. Grouped Down GEMV across all n_exp matrices in 1 launch.
    {
        void (*k)(const q4a_exl3_moe_batch) =
            all_w32_dn ? (all_mul1_dn ? &q4g_exl3_moe_dn_mm_entry<256, true, true>
                                      : &q4g_exl3_moe_dn_mm_entry<256, true, false>)
                       : (all_mul1_dn ? &q4g_exl3_moe_dn_mm_entry<256, false, true>
                                      : &q4g_exl3_moe_dn_mm_entry<256, false, false>);
        Q4_LAUNCH(k, dim3((unsigned) (batch.E / 16u), (unsigned) batch.n_exp, 1u), dim3(256u),
                  warp_lds, s, a);
    }
    // 5. Fused Post-Had128(w2) + svh + deterministic weighted accumulation into d_y_out in 1 launch.
    {
        void (*k)(const q4a_exl3_moe_batch) = &q4g_exl3_moe_post_accum_entry<128>;
        Q4_LAUNCH(k, dim3((unsigned) (batch.E / 128u), 1u, 1u), dim3(128u),
                  had_lds, s, a);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void *h6_dev_alloc(int device_id, size_t bytes) {
    void *p = nullptr;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Malloc)(&p, bytes ? bytes : 1u));
    return p;
}

void h6_dev_free(int device_id, void *ptr) {
    if (ptr == nullptr) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Free)(ptr));
}

void h6_h2d(int device_id, void *dst, const void *src, size_t bytes) {
    if (bytes == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Memcpy)(dst, src, bytes, Q4G(MemcpyHostToDevice)));
    Q4G_CHECK(Q4G(StreamSynchronize)(nullptr));
}

void h6_d2h(int device_id, void *dst, const void *src, size_t bytes) {
    if (bytes == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Memcpy)(dst, src, bytes, Q4G(MemcpyDeviceToHost)));
}

void h6_dev_sync(int device_id) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(DeviceSynchronize)());
}

double h6_measure_device_bw_gbs(int device_id, size_t bytes) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    void *a = h6_dev_alloc(device_id, bytes);
    void *b = h6_dev_alloc(device_id, bytes);
    Q4G_CHECK(Q4G(Memset)(a, 1, bytes));
    Q4G_CHECK(Q4G(Memset)(b, 0, bytes));
    for (int w = 0; w < 5; ++w) Q4G_CHECK(Q4G(Memcpy)(b, a, bytes, Q4G(MemcpyDeviceToDevice)));
    Q4G_CHECK(Q4G(DeviceSynchronize)());
    const int iters = 30;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) Q4G_CHECK(Q4G(Memcpy)(b, a, bytes, Q4G(MemcpyDeviceToDevice)));
    Q4G_CHECK(Q4G(DeviceSynchronize)());
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count() / iters;
    h6_dev_free(device_id, a);
    h6_dev_free(device_id, b);
    // D2D memcpy reads `bytes` and writes `bytes` => 2 * bytes moved across VRAM
    return (2.0 * (double) bytes) / (sec * 1e9);
}

}  // namespace maya::exl3
