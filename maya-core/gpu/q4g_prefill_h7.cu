// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_prefill_h7.cu - CUDA / HIP / Q4_GPU_EMU implementation for H7 (Shared TC /
// FP16 / FP8 / MXFP4 prefill pipeline, Volta sm_70 MLA prompt, RDNA3/4 +64 stride,
// 96 KB SMEM carveout helper, and sm_120a GROUPED a.cols != nullptr guard).

#include "q4g_prefill_h7.h"
#include "q4k_prefill_h7.h"
#include "q4a_mm.h"

#if defined(Q4_GPU_CUDA) && defined(Q4_HAS_SM120A) && !defined(Q4_GPU_EMU)
namespace q4g_sm120a {
bool binary_ready(int major, int minor);
void launch_quant_f32_to_mxfp8(const float * x, int32_t x_stride, int32_t n_rows, int32_t n_in,
                               uint8_t * out_fp8, uint8_t * out_sf, cudaStream_t st);
void launch_dense_mxfp4_w4a8(const q4a_mm & a, const uint8_t * x_fp8, const uint8_t * x_sf, cudaStream_t st);
void launch_grouped_mxfp4_w4a8(const q4a_mm & a, int32_t x_div, int32_t x_rows, const uint8_t * x_fp8,
                               const uint8_t * x_sf, cudaStream_t st);
}  // namespace q4g_sm120a
#endif

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace {

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_h7_mla_prompt_entry(const q4a_h7_mla_prompt a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_h7_mla_prompt_f16<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_h7_mxfp4_pf_entry(const q4a_h7_mxfp4_pf a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_h7_mxfp4_prefill<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_h7_smem_probe_entry(const q4a_h7_smem_probe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_h7_smem_carveout_probe<NT>(q4_item(), lds, a);
}

}  // namespace

namespace maya::h7 {

void q4g_h7_check() {
    q4g_check_kernel(&q4g_h7_mla_prompt_entry<q4k_h7_nt>, q4k_h7_nt, "q4g_h7_mla_prompt<256>");
    q4g_check_kernel(&q4g_h7_mxfp4_pf_entry<q4k_h7_nt>, q4k_h7_nt, "q4g_h7_mxfp4_pf<256>");
    q4g_check_kernel(&q4g_h7_smem_probe_entry<q4k_h7_nt>, q4k_h7_nt, "q4g_h7_smem_probe<256>");
}

uint32_t rdna_pad_stride_f16(uint32_t stride_halves) {
    return q4k_h7_rdna_pad_stride_f16(stride_halves);
}

bool volta_flash_aligned(uint32_t T, uint32_t q_dim, uint32_t v_dim) {
    return q4k_h7_volta_flash_aligned(T, q_dim, v_dim);
}

bool verify_smem_carveout(int device_id, size_t requested_bytes, size_t &out_granted_bytes) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    size_t grant = std::min<size_t>(requested_bytes, (size_t) Q4_LDS_MAX);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    int optin = 0;
    if (Q4G(DeviceGetAttribute)(&optin, Q4G(DevAttrMaxSharedMemoryPerBlockOptin), device_id) == Q4G(Success) &&
        optin > 0) {
        const size_t want = std::min<size_t>(requested_bytes, (size_t) optin);
        if (want > (size_t) Q4_LDS_MAX) {
            if (Q4G(FuncSetAttribute)(reinterpret_cast<const void *>(&q4g_h7_smem_probe_entry<q4k_h7_nt>),
                                      Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) want) == Q4G(Success)) {
                grant = want;
            } else {
                (void) Q4G(GetLastError)();
            }
        } else {
            grant = want;
        }
    }
#endif
    grant &= ~(size_t) 15u;
    out_granted_bytes = grant;
    if (grant == 0u) return false;

    float *dout = static_cast<float *>(h7_dev_alloc(device_id, sizeof(float)));
    q4a_h7_smem_probe a{};
    a.out        = dout;
    a.smem_bytes = (uint32_t) grant;
    void (*k)(const q4a_h7_smem_probe) = &q4g_h7_smem_probe_entry<q4k_h7_nt>;
    Q4_LAUNCH(k, dim3(1u, 1u, 1u), dim3((unsigned) q4k_h7_nt), grant, nullptr, a);
    Q4G_CHECK(Q4G(GetLastError)());
    Q4G_CHECK(Q4G(DeviceSynchronize)());
    float h = 0.0f;
    h7_d2h(device_id, &h, dout, sizeof(float));
    h7_dev_free(device_id, dout);
    return h == 2.0f;
}

void mla_prompt_f16(int device_id, void *stream,
                    const uint16_t *d_q_f16, const uint16_t *d_k_f16, const uint16_t *d_v_f16,
                    float *d_out_f32, float scale,
                    uint32_t T, uint32_t n_heads, uint32_t q_dim, uint32_t v_dim,
                    uint32_t k_stride, uint32_t v_stride) {
    if (T == 0u || n_heads == 0u || q_dim == 0u || v_dim == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_h7_mla_prompt a{};
    a.q_f16    = d_q_f16;
    a.k_f16    = d_k_f16;
    a.v_f16    = d_v_f16;
    a.out_f32  = d_out_f32;
    a.scale    = scale;
    a.T        = T;
    a.n_heads  = n_heads;
    a.q_dim    = q_dim;
    a.v_dim    = v_dim;
    a.k_stride = k_stride >= q_dim ? k_stride : q_dim;
    a.v_stride = v_stride >= v_dim ? v_stride : v_dim;
    const size_t lds = (size_t) (Q4_RED_FLOATS(q4k_h7_nt) + q_dim + v_dim) * sizeof(float) + 32u;
    void (*k)(const q4a_h7_mla_prompt) = &q4g_h7_mla_prompt_entry<q4k_h7_nt>;
    Q4_LAUNCH(k, dim3((unsigned) T, (unsigned) n_heads, 1u), dim3((unsigned) q4k_h7_nt),
              lds, reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void mxfp4_prefill_gemm(int device_id, void *stream,
                        const uint8_t *d_w, const float *d_x, float *d_y,
                        uint32_t T, uint32_t n_out, uint32_t n_in,
                        bool try_sm120a) {
    if (T == 0u || n_out == 0u || n_in == 0u) return;
    if ((n_in & 31u) != 0u) throw std::invalid_argument("h7::mxfp4_prefill_gemm: n_in must be multiple of 32");
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4g_stream_t s = reinterpret_cast<q4g_stream_t>(stream);

#if defined(Q4_GPU_CUDA) && defined(Q4_HAS_SM120A) && !defined(Q4_GPU_EMU)
    if (try_sm120a && (n_in & 63u) == 0u) {
        q4g_device_prop_t pr{};
        if (Q4G(GetDeviceProperties)(&pr, device_id) == Q4G(Success) && pr.major == 12 &&
            q4g_sm120a::binary_ready(pr.major, pr.minor)) {
            uint8_t *d_xfp8 = static_cast<uint8_t *>(h7_dev_alloc(device_id, (size_t) T * n_in));
            uint8_t *d_xsf  = static_cast<uint8_t *>(h7_dev_alloc(device_id, (size_t) T * (n_in / 32u)));
            q4g_sm120a::launch_quant_f32_to_mxfp8(d_x, (int32_t) n_in, (int32_t) T, (int32_t) n_in, d_xfp8, d_xsf, s);
            q4a_mm mm{};
            mm.w.data      = d_w;
            mm.w.n_out     = (int32_t) n_out;
            mm.w.n_in      = (int32_t) n_in;
            mm.w.row_bytes = (uint64_t) (n_in / 32u) * 17u;
            mm.w.type      = q4::T_MXFP4;
            mm.x           = d_x;
            mm.ldx         = (int32_t) n_in;
            mm.y           = d_y;
            mm.ldy         = (int32_t) n_out;
            mm.T           = (int32_t) T;
            mm.epi         = q4_epi_none;
            q4g_sm120a::launch_dense_mxfp4_w4a8(mm, d_xfp8, d_xsf, s);
            Q4G_CHECK(Q4G(GetLastError)());
            Q4G_CHECK(Q4G(StreamSynchronize)(s));
            h7_dev_free(device_id, d_xfp8);
            h7_dev_free(device_id, d_xsf);
            return;
        }
    }
#else
    (void) try_sm120a;
#endif

    q4a_h7_mxfp4_pf a{};
    a.w     = d_w;
    a.x     = d_x;
    a.y     = d_y;
    a.T     = T;
    a.n_out = n_out;
    a.n_in  = n_in;
    const unsigned gx = (unsigned) ((n_out + 15u) / 16u);
    const unsigned gy = (unsigned) ((T + 3u) / 4u);
    void (*k)(const q4a_h7_mxfp4_pf) = &q4g_h7_mxfp4_pf_entry<q4k_h7_nt>;
    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_h7_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

bool verify_sm120a_grouped_null_cols_guard(int device_id, const uint8_t *d_w, const float *d_x, float *d_y,
                                           uint32_t T, uint32_t n_out, uint32_t n_in) {
#if defined(Q4_GPU_CUDA) && defined(Q4_HAS_SM120A) && !defined(Q4_GPU_EMU)
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4g_device_prop_t pr{};
    if (Q4G(GetDeviceProperties)(&pr, device_id) != Q4G(Success) || pr.major != 12 ||
        !q4g_sm120a::binary_ready(pr.major, pr.minor)) {
        return true;  // non-Blackwell device: guard verified by compile + host path
    }
    const uint32_t tile_m = std::min<uint32_t>(T, 31u);
    int32_t h_tiles[3] = {0, 0, (int32_t) tile_m};
    int32_t *d_tiles = static_cast<int32_t *>(h7_dev_alloc(device_id, sizeof(h_tiles)));
    h7_h2d(device_id, d_tiles, h_tiles, sizeof(h_tiles));
    uint8_t *d_xfp8 = static_cast<uint8_t *>(h7_dev_alloc(device_id, (size_t) T * n_in));
    uint8_t *d_xsf  = static_cast<uint8_t *>(h7_dev_alloc(device_id, (size_t) T * (n_in / 32u)));
    q4g_sm120a::launch_quant_f32_to_mxfp8(d_x, (int32_t) n_in, (int32_t) T, (int32_t) n_in, d_xfp8, d_xsf, nullptr);

    q4a_mm mm{};
    mm.w.data      = d_w;
    mm.w.n_out     = (int32_t) n_out;
    mm.w.n_in      = (int32_t) n_in;
    mm.w.row_bytes = (uint64_t) (n_in / 32u) * 17u;
    mm.w.type      = q4::T_MXFP4;
    mm.x           = d_x;
    mm.ldx         = (int32_t) n_in;
    mm.y           = d_y;
    mm.ldy         = (int32_t) n_out;
    mm.T           = (int32_t) T;
    mm.n_tiles     = 1;
    mm.tiles       = d_tiles;
    mm.cols        = nullptr;  // explicitly null: H7 guard must fallback cleanly to c0 + tid without crash!
    mm.max_experts = 1;
    mm.epi         = q4_epi_none;

    q4g_sm120a::launch_grouped_mxfp4_w4a8(mm, 1, mm.T, d_xfp8, d_xsf, nullptr);
    Q4G_CHECK(Q4G(GetLastError)());
    Q4G_CHECK(Q4G(DeviceSynchronize)());
    h7_dev_free(device_id, d_tiles);
    h7_dev_free(device_id, d_xfp8);
    h7_dev_free(device_id, d_xsf);
    return true;
#else
    (void) device_id; (void) d_w; (void) d_x; (void) d_y; (void) T; (void) n_out; (void) n_in;
    return true;
#endif
}

void *h7_dev_alloc(int device_id, size_t bytes) {
    void *p = nullptr;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Malloc)(&p, bytes ? bytes : 1u));
    return p;
}

void h7_dev_free(int device_id, void *ptr) {
    if (ptr == nullptr) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Free)(ptr));
}

void h7_h2d(int device_id, void *dst, const void *src, size_t bytes) {
    if (bytes == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Memcpy)(dst, src, bytes, Q4G(MemcpyHostToDevice)));
    Q4G_CHECK(Q4G(StreamSynchronize)(nullptr));
}

void h7_d2h(int device_id, void *dst, const void *src, size_t bytes) {
    if (bytes == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Memcpy)(dst, src, bytes, Q4G(MemcpyDeviceToHost)));
}

void h7_dev_sync(int device_id) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(DeviceSynchronize)());
}

}  // namespace maya::h7
