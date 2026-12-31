// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_exl3_fast.h - Host API for clean-room EXL3 GPU kernels (1.5..8.0 bpw, H6).
// Header stays free of vendor runtime types.
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::exl3 {

void q4g_exl3_fast_check();

void gpu_dequant(int device_id, void *stream, const uint8_t *d_w, float *d_out,
                 uint32_t n_out, uint32_t n_in, uint32_t bits_x2);

// Executes EXL3 GEMV/GEMM for arbitrary T >= 1 (dispatches T=1, T<=4, or chunked T-blocks of 4).
// `has_hadamard`: false uses the 16-lane/row zero-LDS bandwidth-ceiling kernel; true uses 2D FWHT kernel.
void gpu_gemm(int device_id, void *stream, const uint8_t *d_w, const float *d_x, float *d_y,
              uint32_t T, uint32_t n_out, uint32_t n_in, uint32_t bits_x2, bool has_hadamard);

// Public EXL3 trellis safetensors kernels (H40d): Had128 pre/post scale + 16x16 trellis matmul.
void gpu_trellis_had128(int device_id, void *stream, const float *d_x, uint32_t ldx,
                        const uint16_t *d_scales, float *d_y, uint32_t ldy,
                        uint32_t T, uint32_t dim, uint32_t mode, float alpha = 1.0f);

void gpu_trellis_mm(int device_id, void *stream, const uint8_t *d_trellis, const float *d_x_rot,
                    float *d_y_rot, uint32_t T, uint32_t K, uint32_t N, uint32_t k2, uint32_t codebook);

// Fused grouped T=1 MoE EXL3 trellis batch (up to 8 experts in 5 kernel launches:
// pre-Had128 -> grouped gate+up GEMV -> LDS-fused post-Had128+SwiGLU+pre-Had128 -> grouped down GEMV -> post-Had128 accum).
struct Exl3MoeT1Slot {
    const uint8_t  *w1_trellis = nullptr;
    const uint16_t *w1_suh     = nullptr;
    const uint16_t *w1_svh     = nullptr;
    const uint8_t  *w3_trellis = nullptr;
    const uint16_t *w3_suh     = nullptr;
    const uint16_t *w3_svh     = nullptr;
    const uint8_t  *w2_trellis = nullptr;
    const uint16_t *w2_suh     = nullptr;
    const uint16_t *w2_svh     = nullptr;
    uint32_t        k2_1       = 7u;
    uint32_t        k2_3       = 7u;
    uint32_t        k2_2       = 7u;
    uint32_t        cb_1       = 2u;
    uint32_t        cb_3       = 2u;
    uint32_t        cb_2       = 2u;
    float           weight     = 1.0f;
};

struct Exl3MoePrefillExpert {
    const uint8_t  *w1_trellis = nullptr;
    const uint16_t *w1_suh     = nullptr;
    const uint16_t *w1_svh     = nullptr;
    const uint8_t  *w3_trellis = nullptr;
    const uint16_t *w3_suh     = nullptr;
    const uint16_t *w3_svh     = nullptr;
    const uint8_t  *w2_trellis = nullptr;
    const uint16_t *w2_suh     = nullptr;
    const uint16_t *w2_svh     = nullptr;
    uint32_t        k2_1       = 7u;
    uint32_t        k2_3       = 7u;
    uint32_t        k2_2       = 7u;
    uint32_t        cb_1       = 2u;
    uint32_t        cb_3       = 2u;
    uint32_t        cb_2       = 2u;
    uint32_t        row_begin  = 0u;
    uint32_t        row_count  = 0u;
};

struct Exl3MoeGroupedPrefill {
    const float                *d_x        = nullptr;  // [T, E]
    float                      *d_xrot_gu  = nullptr;  // [2 * M_tot, E]
    float                      *d_yrot_gu  = nullptr;  // [2 * M_tot, FF]
    float                      *d_xrot_dn  = nullptr;  // [M_tot, FF]
    float                      *d_yrot_dn  = nullptr;  // [M_tot, E]
    float                      *d_y_out    = nullptr;  // [T, E]
    const Exl3MoePrefillExpert *d_experts  = nullptr;  // [n_exp] device array
    const int32_t              *d_tok_idx  = nullptr;  // [M_tot]
    const float                *d_tok_wt   = nullptr;  // [M_tot]
    const int32_t              *d_row_exp  = nullptr;  // [M_tot]
    const uint32_t             *d_tile_map = nullptr;  // [n_m_tiles] (exp_idx << 16) | local_tile
    const uint32_t             *d_tok_off  = nullptr;  // [T + 1]
    const uint32_t             *d_tok_rows = nullptr;  // [M_tot]
    uint32_t                    T          = 0u;
    uint32_t                    M_tot      = 0u;
    uint32_t                    n_exp      = 0u;
    uint32_t                    n_m_tiles  = 0u;
    uint32_t                    E          = 0u;
    uint32_t                    FF         = 0u;
    float                       swiglu_lim = 0.0f;
    bool                        add_to_out = true;
    bool                        all_w32_gu  = true;
    bool                        all_w32_dn  = true;
    bool                        all_mul1_gu = true;
    bool                        all_mul1_dn = true;
    // Optional host mirrors for synchronous pre-launch validation without D2H stall.
    const Exl3MoePrefillExpert *h_experts   = nullptr;  // [n_exp] optional host array
    const uint32_t             *h_tok_off   = nullptr;  // [T + 1] optional host CSR offsets
    const uint32_t             *h_tile_map  = nullptr;  // [n_m_tiles] optional host tile map
    const int32_t              *h_tok_idx   = nullptr;  // [M_tot] optional host row->token map
    const int32_t              *h_row_exp   = nullptr;  // [M_tot] optional host row->expert map
    const uint32_t             *h_tok_rows  = nullptr;  // [M_tot] optional host CSR row ids
};

struct Exl3MoeT1Batch {
    const float  *d_x          = nullptr;  // [E]
    float        *d_xrot_gu    = nullptr;  // [2 * n_exp, E]
    float        *d_yrot_gu    = nullptr;  // [2 * n_exp, FF]
    float        *d_xrot_dn    = nullptr;  // [n_exp, FF]
    float        *d_yrot_dn    = nullptr;  // [n_exp, E]
    float        *d_y_out      = nullptr;  // [E]
    uint32_t      n_exp        = 0u;       // 1..8
    uint32_t      E            = 0u;
    uint32_t      FF           = 0u;
    float         swiglu_lim   = 0.0f;
    bool          add_to_out   = false;
    Exl3MoeT1Slot slots[8]{};
    const Exl3MoeGroupedPrefill *grouped_prefill = nullptr;
};

void gpu_trellis_moe_t1(int device_id, void *stream, const Exl3MoeT1Batch &batch);
void gpu_trellis_moe_grouped_prefill(int device_id, void *stream, const Exl3MoeGroupedPrefill &batch);

// Standalone device helpers for tests/benchmarks.
void *h6_dev_alloc(int device_id, size_t bytes);
void  h6_dev_free(int device_id, void *ptr);
void  h6_h2d(int device_id, void *dst, const void *src, size_t bytes);
void  h6_d2h(int device_id, void *dst, const void *src, size_t bytes);
void  h6_dev_sync(int device_id);
// Measures raw D2D streaming bandwidth (GB/s) on device_id for ceiling ratio reporting.
double h6_measure_device_bw_gbs(int device_id, size_t bytes);

}  // namespace maya::exl3
