// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_ik2_exl3.cu - CUDA / HIP / Q4_GPU_EMU launchers for clean-room Inkling 2 Mini
// EXL3 trellis (mcg / mul1), Hadamard sign rotation, SiTU activation, and weighted add.

#include "q4g_ik2_exl3.h"
#include "q4k_ik2_exl3.h"
#include "../cpu/q4_cpu_exl3.h"

#include <stdexcept>

namespace {

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_ik2_exl3_trellis_gemv_entry(const q4a_ik2_exl3 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_exl3_trellis_gemv<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_ik2_exl3_trellis_dequant_entry(const q4a_ik2_exl3 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_exl3_trellis_dequant<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_ik2_exl3_had16_entry(const q4a_ik2_exl3 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_exl3_had16_rot<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_ik2_exl3_had128_entry(const q4a_ik2_exl3 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_exl3_had128_rot<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_ik2_exl3_situ_entry(const q4a_ik2_exl3 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_exl3_situ_act<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_ik2_exl3_wadd_entry(const q4a_ik2_exl3 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_exl3_weighted_add<NT>(q4_item(), lds, a);
}

}  // namespace

namespace maya::exl3_ik2 {

void q4g_ik2_exl3_check() {
    q4g_check_kernel(&q4g_ik2_exl3_trellis_gemv_entry<q4k_ik2_exl3_nt>, q4k_ik2_exl3_nt,
                     "q4g_ik2_exl3_trellis_gemv<256>");
    q4g_check_kernel(&q4g_ik2_exl3_trellis_dequant_entry<q4k_ik2_exl3_nt>, q4k_ik2_exl3_nt,
                     "q4g_ik2_exl3_trellis_dequant<256>");
    q4g_check_kernel(&q4g_ik2_exl3_had16_entry<q4k_ik2_exl3_nt>, q4k_ik2_exl3_nt,
                     "q4g_ik2_exl3_had16<256>");
    q4g_check_kernel(&q4g_ik2_exl3_had128_entry<q4k_ik2_had128_nt>, q4k_ik2_had128_nt,
                     "q4g_ik2_exl3_had128<128>");
    q4g_check_kernel(&q4g_ik2_exl3_situ_entry<q4k_ik2_exl3_nt>, q4k_ik2_exl3_nt,
                     "q4g_ik2_exl3_situ<256>");
    q4g_check_kernel(&q4g_ik2_exl3_wadd_entry<q4k_ik2_exl3_nt>, q4k_ik2_exl3_nt,
                     "q4g_ik2_exl3_wadd<256>");
}

void gpu_trellis_gemm(int device_id, void *stream,
                      const uint8_t *d_trellis, const float *d_x, float *d_y,
                      uint32_t T, uint32_t n_out, uint32_t n_in,
                      uint32_t bits_x2, uint32_t codebook, float outer_scale) {
    if (T == 0u || n_out == 0u || n_in == 0u) return;
    if ((n_in & 15u) != 0u || (n_out & 15u) != 0u || !maya::exl3::valid_bits_x2(bits_x2)) {
        throw std::invalid_argument("exl3_ik2::gpu_trellis_gemm: invalid dimensions or bits_x2");
    }
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_ik2_exl3 a{};
    a.trellis  = d_trellis;
    a.x        = d_x;
    a.y        = d_y;
    a.T        = T;
    a.n_out    = n_out;
    a.n_in     = n_in;
    a.bits_x2  = bits_x2;
    a.codebook = codebook;
    a.scale    = outer_scale;
    const unsigned gx = (unsigned) ((n_out + 15u) / 16u);
    void (*k)(const q4a_ik2_exl3) = &q4g_ik2_exl3_trellis_gemv_entry<q4k_ik2_exl3_nt>;
    Q4_LAUNCH(k, dim3(gx, (unsigned) T, 1u), dim3((unsigned) q4k_ik2_exl3_nt), 0,
              reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void gpu_trellis_dequant(int device_id, void *stream,
                         const uint8_t *d_trellis, float *d_out,
                         uint32_t n_out, uint32_t n_in,
                         uint32_t bits_x2, uint32_t codebook, float outer_scale) {
    if (n_out == 0u || n_in == 0u) return;
    if ((n_in & 15u) != 0u || (n_out & 15u) != 0u || !maya::exl3::valid_bits_x2(bits_x2)) {
        throw std::invalid_argument("exl3_ik2::gpu_trellis_dequant: invalid dimensions or bits_x2");
    }
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_ik2_exl3 a{};
    a.trellis  = d_trellis;
    a.y        = d_out;
    a.n_out    = n_out;
    a.n_in     = n_in;
    a.bits_x2  = bits_x2;
    a.codebook = codebook;
    a.scale    = outer_scale;
    const uint32_t total_tile_rows = (n_out >> 4) * (n_in >> 4) * 16u;
    const unsigned gx = (unsigned) ((total_tile_rows + (uint32_t) q4k_ik2_exl3_nt - 1u) /
                                    (uint32_t) q4k_ik2_exl3_nt);
    void (*k)(const q4a_ik2_exl3) = &q4g_ik2_exl3_trellis_dequant_entry<q4k_ik2_exl3_nt>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_ik2_exl3_nt), 0,
              reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void gpu_had_rot(int device_id, void *stream,
                 const float *d_x, const float *d_sign, float *d_y,
                 uint32_t T, uint32_t dim, uint32_t had_dim, bool pre_sign, float scale) {
    if (T == 0u || dim == 0u) return;
    if (had_dim != 16u && had_dim != 128u) {
        throw std::invalid_argument("exl3_ik2::gpu_had_rot: had_dim must be 16 or 128");
    }
    if ((dim % had_dim) != 0u) {
        throw std::invalid_argument("exl3_ik2::gpu_had_rot: dim must be multiple of had_dim");
    }
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_ik2_exl3 a{};
    a.x        = d_x;
    a.sign_vec = d_sign;
    a.y        = d_y;
    a.T        = T;
    a.n_in     = dim;
    a.had_dim  = had_dim;
    a.pre_sign = pre_sign ? 1u : 0u;
    a.scale    = scale;
    if (had_dim == 16u) {
        const uint32_t total_chunks = T * (dim >> 4);
        const unsigned gx = (unsigned) ((total_chunks + 15u) / 16u);
        void (*k)(const q4a_ik2_exl3) = &q4g_ik2_exl3_had16_entry<q4k_ik2_exl3_nt>;
        Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_ik2_exl3_nt), 0,
                  reinterpret_cast<q4g_stream_t>(stream), a);
    } else {
        const unsigned gx = (unsigned) (T * (dim >> 7));
        void (*k)(const q4a_ik2_exl3) = &q4g_ik2_exl3_had128_entry<q4k_ik2_had128_nt>;
        Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_ik2_had128_nt),
                  q4a_ik2_exl3_had128_lds(), reinterpret_cast<q4g_stream_t>(stream), a);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void gpu_situ_act(int device_id, void *stream,
                  const float *d_gate, const float *d_up, float *d_out,
                  uint32_t T, uint32_t n_ff, float gate_cap, float up_cap) {
    if (T == 0u || n_ff == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_ik2_exl3 a{};
    a.x        = d_gate;
    a.x2       = d_up;
    a.y        = d_out;
    a.T        = T;
    a.n_in     = n_ff;
    a.gate_cap = gate_cap;
    a.up_cap   = up_cap;
    const uint32_t total = T * n_ff;
    const unsigned gx = (unsigned) ((total + (uint32_t) q4k_ik2_exl3_nt - 1u) /
                                    (uint32_t) q4k_ik2_exl3_nt);
    void (*k)(const q4a_ik2_exl3) = &q4g_ik2_exl3_situ_entry<q4k_ik2_exl3_nt>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_ik2_exl3_nt), 0,
              reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void gpu_weighted_add(int device_id, void *stream,
                      const float *d_x, float *d_y,
                      uint32_t T, uint32_t dim, float weight) {
    if (T == 0u || dim == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_ik2_exl3 a{};
    a.x     = d_x;
    a.y     = d_y;
    a.T     = T;
    a.n_in  = dim;
    a.scale = weight;
    const uint32_t total = T * dim;
    const unsigned gx = (unsigned) ((total + (uint32_t) q4k_ik2_exl3_nt - 1u) /
                                    (uint32_t) q4k_ik2_exl3_nt);
    void (*k)(const q4a_ik2_exl3) = &q4g_ik2_exl3_wadd_entry<q4k_ik2_exl3_nt>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_ik2_exl3_nt), 0,
              reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
}

}  // namespace maya::exl3_ik2
