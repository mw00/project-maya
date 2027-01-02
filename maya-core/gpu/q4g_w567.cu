// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4g_w567.cu - CUDA / HIP / emulation entry points and launchers for Wave 5, Wave 6 & Wave 7 GPU kernels
// (gpu/q4k_w567.h).

#include "q4k_w567.h"
#include "q4k_w8.h"
#include "q4k_glm53.h"
#include <atomic>
#include <cstdlib>
#include <mutex>
#include "q4k_ds4.h"
#include "q4k_engram_split.h"
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    include "q4g_ctx.h"
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
#include "q4g_rdna_h41i.h"
#endif
#include <string>

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_norm_rope_ext_entry(const maya_norm_rope_desc d) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_norm_rope_ext<NT>(q4_item(), lds, d);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_msa_ext_entry(const maya_msa_desc d) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_msa_ext<NT>(q4_item(), lds, d);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_msa_index_4head_entry(const q4a_msa_index_4head a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_msa_index_4head<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_kv_hadamard_fp4_pack_entry(const q4a_kv_hadamard_fp4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_kv_hadamard_fp4_pack<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_kv_hadamard_fp4_unpack_entry(const q4a_kv_hadamard_fp4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_kv_hadamard_fp4_unpack<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_exl3_decode_entry(const q4a_exl3_op a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_decode<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_exl3_gemv_entry(const q4a_exl3_op a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_gemv<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_mxfp8_decode_entry(const q4a_mxfp8_op a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_mxfp8_decode<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_mxfp8_gemv_entry(const q4a_mxfp8_op a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_mxfp8_gemv<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_mla_kv_quant_entry(const q4a_mla_kv_codec a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_mla_kv_quant<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_mla_kv_dequant_entry(const q4a_mla_kv_codec a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_mla_kv_dequant<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_mla_compressed_attn_entry(const q4a_mla_compressed_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_mla_compressed_attn<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dsa_indexer_entry(const q4a_dsa_indexer a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dsa_indexer<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_mxfp4_decode_entry(const q4a_mxfp4_op a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_mxfp4_decode<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_mxfp4_gemv_entry(const q4a_mxfp4_op a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_mxfp4_gemv<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_batch_verify_argmax_entry(const q4a_batch_verify a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_batch_verify_argmax<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_batch_verify_reduce_entry(const q4a_batch_verify a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_batch_verify_reduce<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_kv_only_tail_slice_entry(const q4a_kv_only_slice a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_kv_only_tail_slice<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dflash2_conv_entry(const q4a_dflash2_conv a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dflash2_conv<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dflash2_selector_proj_entry(const q4a_dflash2_selector a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dflash2_selector_proj<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dflash2_selector_score_entry(const q4a_dflash2_selector a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dflash2_selector_score<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dflash2_kv_store_entry(const q4a_dflash2_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dflash2_kv_store<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dflash2_attn_entry(const q4a_dflash2_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dflash2_attn<NT>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gguf_inplace_decode_entry(const q4a_gguf_inplace a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gguf_inplace_decode<NT, TYPE>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gguf_inplace_gemv_entry(const q4a_gguf_inplace a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gguf_inplace_gemv<NT, TYPE>(q4_item(), lds, a);
}

void q4g_norm_rope_ext(q4g_stream_t s, const maya_norm_rope_desc & d) {
    q4a_check_norm_rope_ext(d);
    const uint32_t streams = (d.hc_streams == 4u) ? 4u : 1u;
    const uint32_t total_r = d.rows * streams;
    const unsigned gx      = (unsigned) (total_r < 65535u ? total_r : 65535u);
    const size_t   lds     = q4a_norm_rope_lds(q4k_norm_rope_nt);
    auto * const   k       = &q4k_norm_rope_ext_entry<q4k_norm_rope_nt>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_norm_rope_nt), lds, s, d);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_msa_ext(q4g_stream_t s, const maya_msa_desc & d) {
    q4a_check_msa_ext(d);
    auto * const k   = &q4k_msa_ext_entry<q4k_msa_nt>;
    const size_t lds = q4a_msa_lds(q4k_msa_nt, d.head_dim, d.top_k);
    Q4_LAUNCH(k, dim3((unsigned) d.n_head, (unsigned) d.tokens, 1u), dim3((unsigned) q4k_msa_nt), lds, s, d);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_msa_index_4head(q4g_stream_t s, const q4a_msa_index_4head & a) {
    q4a_check_msa_index_4head(a);
    auto * const k   = &q4k_msa_index_4head_entry<q4k_msa_idx4_nt>;
    const size_t lds = q4a_msa_idx4_lds(q4k_msa_idx4_nt, a.indexer_dim, a.top_k);
    Q4_LAUNCH(k, dim3((unsigned) a.tokens, 1u, 1u), dim3((unsigned) q4k_msa_idx4_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_kv_hadamard_fp4_pack(q4g_stream_t s, const q4a_kv_hadamard_fp4 & a) {
    q4a_check_kv_hadamard_fp4(a, true);
    if (a.n_tokens == 0u) {
        return;
    }
    auto * const k   = &q4k_kv_hadamard_fp4_pack_entry<q4k_kv_had_nt>;
    const size_t lds = q4a_kv_had_lds(a.values);
    Q4_LAUNCH(k, dim3((unsigned) a.n_tokens, 2u, 1u), dim3((unsigned) q4k_kv_had_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_kv_hadamard_fp4_unpack(q4g_stream_t s, const q4a_kv_hadamard_fp4 & a) {
    q4a_check_kv_hadamard_fp4(a, false);
    if (a.n_tokens == 0u) {
        return;
    }
    auto * const k   = &q4k_kv_hadamard_fp4_unpack_entry<q4k_kv_had_nt>;
    const size_t lds = q4a_kv_had_lds(a.values);
    Q4_LAUNCH(k, dim3((unsigned) a.n_tokens, 2u, 1u), dim3((unsigned) q4k_kv_had_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_exl3_decode(q4g_stream_t s, const q4a_exl3_op & a) {
    q4a_check_exl3_op(a, false);
    auto * const   k    = &q4k_exl3_decode_entry<q4k_exl3_nt>;
    const unsigned nblk = (unsigned) (a.n_in >> 8);
    const unsigned gy   = (a.n_out > 65535u) ? 65535u : (unsigned) a.n_out;
    const size_t   lds  = q4a_exl3_lds(a.mode, false);
    Q4_LAUNCH(k, dim3(nblk, gy, 1u), dim3((unsigned) q4k_exl3_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_exl3_gemv(q4g_stream_t s, const q4a_exl3_op & a) {
    q4a_check_exl3_op(a, true);
    auto * const k   = &q4k_exl3_gemv_entry<q4k_exl3_nt>;
    const size_t lds = q4a_exl3_lds(a.mode, true);
    Q4_LAUNCH(k, dim3((unsigned) a.n_out, (unsigned) a.T, 1u), dim3((unsigned) q4k_exl3_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_mxfp8_decode(q4g_stream_t s, const q4a_mxfp8_op & a) {
    q4a_check_mxfp8_op(a, false);
    auto * const   k  = &q4k_mxfp8_decode_entry<q4k_mxfp8_nt>;
    const unsigned gx = (unsigned) ((a.n_in + (uint32_t) q4k_mxfp8_nt - 1u) / (uint32_t) q4k_mxfp8_nt);
    const unsigned gy = (a.n_out > 65535u) ? 65535u : (unsigned) a.n_out;
    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_mxfp8_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_mxfp8_gemv(q4g_stream_t s, const q4a_mxfp8_op & a) {
    q4a_check_mxfp8_op(a, true);
    auto * const      k       = &q4k_mxfp8_gemv_entry<q4k_mxfp8_nt>;
    constexpr uint32_t rows_bg = (uint32_t) (q4k_mxfp8_nt / 16);
    const unsigned    gx      = (unsigned) ((a.n_out + rows_bg - 1u) / rows_bg);
    Q4_LAUNCH(k, dim3(gx, (unsigned) a.T, 1u), dim3((unsigned) q4k_mxfp8_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_mla_kv_quant(q4g_stream_t s, const q4a_mla_kv_codec & a) {
    q4a_check_mla_kv_codec(a, true);
    if (a.n_tokens == 0u) {
        return;
    }
    const uint32_t nblk = (a.format == MAYA_KV_MLA_FP4) ? (a.rank >> 4) : (a.rank >> 5);
    const unsigned gx   = (unsigned) ((nblk + (uint32_t) q4k_mla_kv_nt - 1u) / (uint32_t) q4k_mla_kv_nt);
    auto * const   k    = &q4k_mla_kv_quant_entry<q4k_mla_kv_nt>;
    Q4_LAUNCH(k, dim3(gx > 0u ? gx : 1u, (unsigned) a.n_tokens, 1u), dim3((unsigned) q4k_mla_kv_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_mla_kv_dequant(q4g_stream_t s, const q4a_mla_kv_codec & a) {
    q4a_check_mla_kv_codec(a, false);
    if (a.n_tokens == 0u) {
        return;
    }
    const unsigned gx = (unsigned) ((a.rank + (uint32_t) q4k_mla_kv_nt - 1u) / (uint32_t) q4k_mla_kv_nt);
    auto * const   k  = &q4k_mla_kv_dequant_entry<q4k_mla_kv_nt>;
    Q4_LAUNCH(k, dim3(gx, (unsigned) a.n_tokens, 1u), dim3((unsigned) q4k_mla_kv_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_mla_compressed_attn(q4g_stream_t s, const q4a_mla_compressed_attn & a) {
    q4a_check_mla_compressed_attn(a);
    auto * const k   = &q4k_mla_compressed_attn_entry<q4k_mla_comp_nt>;
    const size_t lds = q4a_mla_comp_lds(q4k_mla_comp_nt, a);
    Q4_LAUNCH(k, dim3((unsigned) a.n_head, (unsigned) a.tokens, 1u), dim3((unsigned) q4k_mla_comp_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dsa_indexer(q4g_stream_t s, const q4a_dsa_indexer & a) {
    q4a_check_dsa_indexer(a);
    auto * const k   = &q4k_dsa_indexer_entry<q4k_dsa_nt>;
    const size_t lds = q4a_dsa_lds(q4k_dsa_nt, a.indexer_dim, a.top_k);
    Q4_LAUNCH(k, dim3((unsigned) a.tokens, 1u, 1u), dim3((unsigned) q4k_dsa_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_mxfp4_decode(q4g_stream_t s, const q4a_mxfp4_op & a) {
    q4a_check_mxfp4_op(a, false);
    if (a.n_rows == 0 || a.n_experts == 0) {
        return;
    }
    auto * const k = &q4k_mxfp4_decode_entry<q4k_mxfp4_nt>;
    Q4_LAUNCH(k, dim3((unsigned) a.n_rows, (unsigned) a.n_experts, 1u), dim3((unsigned) q4k_mxfp4_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_mxfp4_gemv(q4g_stream_t s, const q4a_mxfp4_op & a) {
    q4a_check_mxfp4_op(a, true);
    auto * const    k       = &q4k_mxfp4_gemv_entry<q4k_mxfp4_nt>;
    constexpr int   rows_bg = q4k_mxfp4_nt / 16;
    const unsigned  gx      = (unsigned) ((a.w.n_out + rows_bg - 1) / rows_bg);
    Q4_LAUNCH(k, dim3(gx, (unsigned) a.T, 1u), dim3((unsigned) q4k_mxfp4_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_batch_verify_score(q4g_stream_t s, const q4a_batch_verify & a) {
    q4a_check_batch_verify(a);
    auto * const k1   = &q4k_batch_verify_argmax_entry<q4k_bver_nt>;
    const size_t lds1 = q4a_bver_argmax_lds(q4k_bver_nt);
    Q4_LAUNCH(k1, dim3((unsigned) (a.max_drafts + 1u), (unsigned) a.n_seq, 1u), dim3((unsigned) q4k_bver_nt), lds1, s,
              a);
    Q4G_CHECK(Q4G(GetLastError)());

    auto * const k2 = &q4k_batch_verify_reduce_entry<64>;
    Q4_LAUNCH(k2, dim3((unsigned) a.n_seq, 1u, 1u), dim3(64u), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_kv_only_tail_slice(q4g_stream_t s, const q4a_kv_only_slice & a) {
    q4a_check_kv_only_slice(a);
    const bool     skip   = (a.skip_active != 0u && a.tokens > 1u);
    const unsigned gy     = skip ? 1u : (unsigned) a.tokens;
    const unsigned gx     = (unsigned) ((a.n_embd + (uint32_t) q4k_kv_slice_nt - 1u) / (uint32_t) q4k_kv_slice_nt);
    auto * const   k      = &q4k_kv_only_tail_slice_entry<q4k_kv_slice_nt>;
    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_kv_slice_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_layer_mix_step(q4g_stream_t s, const q4a_layer_mix_step & a) {
    if (a.has_hc_mix != 0u) {
        q4g_hc_stream_ext(s, a.hc_mix);
    }
    if (a.has_pre_norm != 0u) {
        q4g_norm_rope_ext(s, a.pre_norm);
    }
    switch (a.kind) {
        case q4_layer_mix_kda:
            q4g_kda_ext(s, a.kda);
            break;
        case q4_layer_mix_mla:
            q4g_mla_ext(s, a.mla);
            break;
        case q4_layer_mix_mla_compressed_dsa:
            if (a.has_dsa != 0u) {
                q4g_dsa_indexer(s, a.dsa);
            }
            q4g_mla_compressed_attn(s, a.mla_comp);
            break;
        default:
            throw q4::error("layer_mix_step: unknown layer_mix kind " + std::to_string(a.kind));
    }
    if (a.has_hc_combine != 0u) {
        q4g_hc_stream_ext(s, a.hc_combine);
    }
}

void q4g_dflash2_conv(q4g_stream_t s, const q4a_dflash2_conv & a) {
    q4a_check_dflash2_conv(a);
    const unsigned gx = (unsigned) ((a.width + (uint32_t) q4k_df2_conv_nt - 1u) / (uint32_t) q4k_df2_conv_nt);
    auto * const   k  = &q4k_dflash2_conv_entry<q4k_df2_conv_nt>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_df2_conv_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dflash2_selector(q4g_stream_t s, const q4a_dflash2_selector & a) {
    q4a_check_dflash2_selector(a);
    constexpr uint32_t rows_bg = (uint32_t) (q4k_df2_sel_nt / 16);
    const unsigned     gx1     = (unsigned) ((a.rank + rows_bg - 1u) / rows_bg);
    auto * const       k1      = &q4k_dflash2_selector_proj_entry<q4k_df2_sel_nt>;
    Q4_LAUNCH(k1, dim3(gx1, (unsigned) a.n_levels, 1u), dim3((unsigned) q4k_df2_sel_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());

    auto * const k2   = &q4k_dflash2_selector_score_entry<q4k_df2_sel_nt>;
    const size_t lds2 = q4a_df2_sel_score_lds(a.top_k);
    Q4_LAUNCH(k2, dim3((unsigned) a.n_levels, 1u, 1u), dim3((unsigned) q4k_df2_sel_nt), lds2, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dflash2_attn(q4g_stream_t s, const q4a_dflash2_attn & a) {
    q4a_check_dflash2_attn(a);
    const uint32_t stride = a.kv_heads * a.dim;
    const unsigned gx_kv  = (unsigned) ((stride + (uint32_t) q4k_df2_kv_nt - 1u) / (uint32_t) q4k_df2_kv_nt);
    auto * const   k_kv   = &q4k_dflash2_kv_store_entry<q4k_df2_kv_nt>;
    Q4_LAUNCH(k_kv, dim3(gx_kv, (unsigned) a.n_tokens, 1u), dim3((unsigned) q4k_df2_kv_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
    if (a.op == 1u || a.op == 2u) {
        auto * const   k_at = &q4k_dflash2_attn_entry<q4k_df2_attn_nt>;
        const bool     w32  = (a.dim == 128u && q4k_df2_attn_nt == 128);
        const unsigned gx   = w32 ? (unsigned) ((a.heads + 3u) / 4u) : (unsigned) a.heads;
        const size_t   lds  = w32 ? 0u : q4a_df2_attn_lds(q4k_df2_attn_nt, a.dim);
        Q4_LAUNCH(k_at, dim3(gx, (unsigned) a.n_tokens, 1u), dim3((unsigned) q4k_df2_attn_nt), lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

void q4g_gguf_inplace_decode(q4g_stream_t s, const q4a_gguf_inplace & a) {
    q4a_check_gguf_inplace(a, false);
    void (*k)(const q4a_gguf_inplace) = nullptr;
    switch (a.type) {
#define Q4W567_CASE_GGUF_DEC(T)                                               \
    case q4::T_##T:                                                           \
        k = &q4k_gguf_inplace_decode_entry<q4k_gguf_ip_nt, q4::T_##T>;        \
        break;
        Q4_WTYPES(Q4W567_CASE_GGUF_DEC)
#undef Q4W567_CASE_GGUF_DEC
        default:
            throw q4::error("gguf_inplace_decode: unsupported type " + std::to_string(a.type));
    }
    Q4_LAUNCH(k, dim3((unsigned) a.n_rows, 1u, 1u), dim3((unsigned) q4k_gguf_ip_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gguf_inplace_gemv(q4g_stream_t s, const q4a_gguf_inplace & a) {
    q4a_check_gguf_inplace(a, true);
    void (*k)(const q4a_gguf_inplace) = nullptr;
    switch (a.type) {
#define Q4W567_CASE_GGUF_GEMV(T)                                            \
    case q4::T_##T:                                                         \
        k = &q4k_gguf_inplace_gemv_entry<q4k_gguf_ip_nt, q4::T_##T>;        \
        break;
        Q4_WTYPES(Q4W567_CASE_GGUF_GEMV)
#undef Q4W567_CASE_GGUF_GEMV
        default:
            throw q4::error("gguf_inplace_gemv: unsupported type " + std::to_string(a.type));
    }
    constexpr uint32_t rows_bg = (uint32_t) (q4k_gguf_ip_nt / 16);
    const unsigned     gx      = (unsigned) ((a.n_rows + rows_bg - 1u) / rows_bg);
    Q4_LAUNCH(k, dim3(gx, (unsigned) a.T, 1u), dim3((unsigned) q4k_gguf_ip_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_w567_check() {
    q4g_check_kernel(&q4k_norm_rope_ext_entry<q4k_norm_rope_nt>, q4k_norm_rope_nt, "q4k_norm_rope_ext<256>");
    q4g_check_kernel(&q4k_msa_ext_entry<q4k_msa_nt>, q4k_msa_nt, "q4k_msa_ext<128>");
    q4g_check_kernel(&q4k_msa_index_4head_entry<q4k_msa_idx4_nt>, q4k_msa_idx4_nt, "q4k_msa_index_4head<128>");
    q4g_check_kernel(&q4k_kv_hadamard_fp4_pack_entry<q4k_kv_had_nt>, q4k_kv_had_nt, "q4k_kv_hadamard_fp4_pack<256>");
    q4g_check_kernel(&q4k_kv_hadamard_fp4_unpack_entry<q4k_kv_had_nt>, q4k_kv_had_nt,
                     "q4k_kv_hadamard_fp4_unpack<256>");
    q4g_check_kernel(&q4k_exl3_decode_entry<q4k_exl3_nt>, q4k_exl3_nt, "q4k_exl3_decode<256>");
    q4g_check_kernel(&q4k_exl3_gemv_entry<q4k_exl3_nt>, q4k_exl3_nt, "q4k_exl3_gemv<256>");
    q4g_check_kernel(&q4k_mxfp8_decode_entry<q4k_mxfp8_nt>, q4k_mxfp8_nt, "q4k_mxfp8_decode<256>");
    q4g_check_kernel(&q4k_mxfp8_gemv_entry<q4k_mxfp8_nt>, q4k_mxfp8_nt, "q4k_mxfp8_gemv<256>");
    q4g_check_kernel(&q4k_mla_kv_quant_entry<q4k_mla_kv_nt>, q4k_mla_kv_nt, "q4k_mla_kv_quant<256>");
    q4g_check_kernel(&q4k_mla_kv_dequant_entry<q4k_mla_kv_nt>, q4k_mla_kv_nt, "q4k_mla_kv_dequant<256>");
    q4g_check_kernel(&q4k_mla_compressed_attn_entry<q4k_mla_comp_nt>, q4k_mla_comp_nt, "q4k_mla_compressed_attn<256>");
    q4g_check_kernel(&q4k_dsa_indexer_entry<q4k_dsa_nt>, q4k_dsa_nt, "q4k_dsa_indexer<128>");
    q4g_check_kernel(&q4k_mxfp4_decode_entry<q4k_mxfp4_nt>, q4k_mxfp4_nt, "q4k_mxfp4_decode<256>");
    q4g_check_kernel(&q4k_mxfp4_gemv_entry<q4k_mxfp4_nt>, q4k_mxfp4_nt, "q4k_mxfp4_gemv<256>");
    q4g_check_kernel(&q4k_batch_verify_argmax_entry<q4k_bver_nt>, q4k_bver_nt, "q4k_batch_verify_argmax<256>");
    q4g_check_kernel(&q4k_batch_verify_reduce_entry<64>, 64, "q4k_batch_verify_reduce<64>");
    q4g_check_kernel(&q4k_kv_only_tail_slice_entry<q4k_kv_slice_nt>, q4k_kv_slice_nt, "q4k_kv_only_tail_slice<256>");
    q4g_check_kernel(&q4k_dflash2_conv_entry<q4k_df2_conv_nt>, q4k_df2_conv_nt, "q4k_dflash2_conv<256>");
    q4g_check_kernel(&q4k_dflash2_selector_proj_entry<q4k_df2_sel_nt>, q4k_df2_sel_nt,
                     "q4k_dflash2_selector_proj<256>");
    q4g_check_kernel(&q4k_dflash2_selector_score_entry<q4k_df2_sel_nt>, q4k_df2_sel_nt,
                     "q4k_dflash2_selector_score<256>");
    q4g_check_kernel(&q4k_dflash2_kv_store_entry<q4k_df2_kv_nt>, q4k_df2_kv_nt, "q4k_dflash2_kv_store<256>");
    q4g_check_kernel(&q4k_dflash2_attn_entry<q4k_df2_attn_nt>, q4k_df2_attn_nt, "q4k_dflash2_attn<128>");
#define Q4W567_CHK_GGUF(T)                                                                         \
    q4g_check_kernel(&q4k_gguf_inplace_decode_entry<q4k_gguf_ip_nt, q4::T_##T>, q4k_gguf_ip_nt,    \
                     "q4k_gguf_inplace_decode<256, " #T ">");                                      \
    q4g_check_kernel(&q4k_gguf_inplace_gemv_entry<q4k_gguf_ip_nt, q4::T_##T>, q4k_gguf_ip_nt,      \
                     "q4k_gguf_inplace_gemv<256, " #T ">");
    Q4_WTYPES(Q4W567_CHK_GGUF)
#undef Q4W567_CHK_GGUF
    q4g_w8_check();
    q4g_glm53_check();
    q4g_ds4_check();
}

// -----------------------------------------------------------------------------
// Wave W8 NemoChonk production GPU operators (q4k_w8.h)
// -----------------------------------------------------------------------------

template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_wide_init_entry(const q4a_nc a) {
    q4k_nc_wide_init_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_wide_read_entry(const q4a_nc a) {
    q4k_nc_wide_read_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_wide_write_entry(const q4a_nc a) {
    q4k_nc_wide_write_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_sq_relu_clamp_entry(const q4a_nc a) {
    q4k_nc_sq_relu_clamp_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_gdp_conv_silu_entry(const q4a_nc a) {
    q4k_nc_gdp_conv_silu_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_gdp_conv_silu_pf_entry(const q4a_nc a) {
    q4k_nc_gdp_conv_silu_pf_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_gdp_conv_ring_tail_entry(const q4a_nc a) {
    q4k_nc_gdp_conv_ring_tail_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 4) q4k_nc_gdp_step_pf64_entry(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_gdp_step_pf64_body<NT>(q4_item(), lds, a);
}
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
template <int NT>
__global__ void Q4_CUDA_LB(NT, 2)
    q4k_nc_gdp_wy_mat_entry(const q4a_nc a, float * wy_base, int32_t t_base, int32_t T_wave) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_gdp_wy_mat_body<NT>(q4_item(), lds, a, wy_base, t_base, T_wave);
}
template <int NT>
__global__ void Q4_CUDA_LB(NT, 2)
    q4k_nc_gdp_wy_state_entry(const q4a_nc a, const float * wy_base, int32_t t_base, int32_t T_wave) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_gdp_wy_state_body<NT>(q4_item(), lds, a, wy_base, t_base, T_wave);
}
#endif
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_l2_head_norm_entry(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_l2_head_norm_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_gdp_step_entry(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_gdp_step_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_rms_mul_silu_entry(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_rms_mul_silu_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_dsa_kv_append_entry(const q4a_nc a) {
    q4k_nc_dsa_kv_append_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_dsa_score_entry(const q4a_nc a) {
    q4k_nc_dsa_score_body<NT>(q4_item(), a);
}
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_dsa_score_fast_entry(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_dsa_score_fast_body<NT>(q4_item(), lds, a);
}
#endif
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_dsa_topk_entry(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_dsa_topk_body<NT>(q4_item(), lds, a);
}
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_dsa_topk_fast_entry(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_dsa_topk_fast_body<NT>(q4_item(), lds, a);
}
#endif
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_dsa_attn_entry(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_dsa_attn_body<NT>(q4_item(), lds, a);
}
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_dsa_attn_split_part_entry(const q4a_nc a) {
    q4k_nc_dsa_attn_split_part_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_dsa_attn_split_reduce_entry(const q4a_nc a) {
    q4k_nc_dsa_attn_split_reduce_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_dsa_attn_pf_entry(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_dsa_attn_pf_body<NT>(q4_item(), lds, a);
}
#endif
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_moe_route_entry(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_moe_route_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_moe_accum_add_entry(const q4a_nc a) {
    q4k_nc_moe_accum_add_body<NT>(q4_item(), a);
}
template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_nc_moe_w1_sqrelu_entry(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_moe_w1_sqrelu_body<NT, TYPE>(q4_item(), lds, a);
}
template <int NT, uint32_t TYPE> __global__ void Q4_CUDA_LB(NT, 4) q4k_nc_moe_w1_sqrelu_fast_entry(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_moe_w1_sqrelu_fast_body<NT, TYPE>(q4_item(), lds, a);
}
template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_nc_moe_w2_accum_entry(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_moe_w2_accum_body<NT, TYPE>(q4_item(), lds, a);
}
template <int NT, uint32_t TYPE> __global__ void Q4_CUDA_LB(NT, 2) q4k_nc_moe_w2_accum_fast_entry(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_moe_w2_accum_fast_body<NT, TYPE>(q4_item(), lds, a);
}
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_nc_quant_q8p1_rows_entry(const float * x_base, int32_t n_in, int32_t n_slots,
                                                                  float * q_buf, uint64_t q_row_f, bool need_sum) {
    q4k_nc_quant_q8p1_rows_body<NT>(q4_item(), x_base, n_in, n_slots, q_buf, q_row_f, need_sum);
}
template <int NT, uint32_t TYPE>
__global__ void Q4_CUDA_LB(NT, 2) q4k_nc_moe_w2_part_entry(const q4a_nc a, int32_t t0, int32_t tc, const float * q_buf,
                                                           uint64_t q_row_f, float * p_buf) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_moe_w2_part_body<NT, TYPE>(q4_item(), lds, a, t0, tc, q_buf, q_row_f, p_buf);
}
template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_nc_moe_w2_reduce_entry(const q4a_nc a, int32_t t0, int32_t tc,
                                                                const float * p_buf) {
    q4k_nc_moe_w2_reduce_body<NT>(q4_item(), a, t0, tc, p_buf);
}
#endif

void q4g_nc_ext(q4g_stream_t s, const q4a_nc & a, float * scratch, uint64_t scratch_floats) {
    auto ceil_u = [](size_t n, size_t d) -> unsigned { return (unsigned) ((n + d - 1u) / d); };
    switch (a.op) {
        case q4_nc_wide_init: {
            if (a.WR < 1 || a.WR > 8) throw q4::error("nc_ext: wide_init WR out of range 1..8");
            const size_t total = (size_t) a.T * (size_t) a.WR * (size_t) a.E;
            if (total == 0u) return;
            Q4_LAUNCH((&q4k_nc_wide_init_entry<q4k_nc_nt>), dim3(ceil_u(total, q4k_nc_nt)), dim3(q4k_nc_nt), 0, s, a);
            break;
        }
        case q4_nc_wide_read: {
            if (a.WR < 1 || a.WR > 8) throw q4::error("nc_ext: wide_read WR out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            Q4_LAUNCH((&q4k_nc_wide_read_entry<q4k_nc_nt>), dim3(ceil_u((size_t) a.E, q4k_nc_nt), (unsigned) a.T),
                      dim3(q4k_nc_nt), 0, s, a);
            break;
        }
        case q4_nc_wide_write: {
            if (a.WR < 1 || a.WR > 8) throw q4::error("nc_ext: wide_write WR out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            Q4_LAUNCH((&q4k_nc_wide_write_entry<q4k_nc_nt>), dim3(ceil_u((size_t) a.E, q4k_nc_nt), (unsigned) a.T),
                      dim3(q4k_nc_nt), 0, s, a);
            break;
        }
        case q4_nc_sq_relu_clamp: {
            const size_t total = (size_t) a.T * (size_t) a.E;
            if (total == 0u) return;
            Q4_LAUNCH((&q4k_nc_sq_relu_clamp_entry<q4k_nc_nt>), dim3(ceil_u(total, q4k_nc_nt)), dim3(q4k_nc_nt), 0, s, a);
            break;
        }
        case q4_nc_gdp_conv_silu_l2: {
            if (a.CK < 1 || a.CK > 8) throw q4::error("nc_ext: gdp_conv_silu CK out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            if (a.T > 16 && a.out != a.x) {
                Q4_LAUNCH((&q4k_nc_gdp_conv_silu_pf_entry<q4k_nc_nt>),
                          dim3(ceil_u((size_t) a.E, q4k_nc_nt), ceil_u((size_t) a.T, 32u)),
                          dim3(q4k_nc_nt), 0, s, a);
                if (a.CK > 1 && a.state != nullptr) {
                    Q4_LAUNCH((&q4k_nc_gdp_conv_ring_tail_entry<q4k_nc_nt>),
                              dim3(ceil_u((size_t) a.E, q4k_nc_nt)), dim3(q4k_nc_nt), 0, s, a);
                }
            } else if (a.T >= 16) {
                Q4_LAUNCH((&q4k_nc_gdp_conv_silu_entry<64>), dim3(ceil_u((size_t) a.E, 64u)), dim3(64u), 0, s, a);
            } else {
                Q4_LAUNCH((&q4k_nc_gdp_conv_silu_entry<q4k_nc_nt>), dim3(ceil_u((size_t) a.E, q4k_nc_nt)),
                          dim3(q4k_nc_nt), 0, s, a);
            }
            if (a.D > 0) {
                if ((a.E % a.D) != 0) throw q4::error("nc_ext: l2_head_norm E not divisible by D");
                const size_t lds = ((size_t) Q4_RED_FLOATS(q4k_nc_gdp_nt) * sizeof(float) + 15u) & ~(size_t) 15u;
                Q4_LAUNCH((&q4k_nc_l2_head_norm_entry<q4k_nc_gdp_nt>),
                          dim3((unsigned) (a.E / a.D), (unsigned) a.T), dim3(q4k_nc_gdp_nt), lds, s, a);
            }
            break;
        }
        case q4_nc_gdp_step: {
            if (a.T <= 0 || a.H <= 0) return;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (a.T >= 1) {
                const auto hints = maya::rdna_h41i::get_launch_hints(reinterpret_cast<const void *>(s));
                const bool allow_fast = (hints.stream == reinterpret_cast<const void *>(s))
                                            ? (hints.fast || hints.prompt_fast)
                                            : false;
                if (allow_fast && maya::rdna_h41i::try_nc_gdp_step_rdna(reinterpret_cast<void *>(s), a, true)) {
                    break;
                }
            }
#endif
            const bool fast_t1   = (a.T == 1 && a.D > 0 && a.D <= 256 && a.HH > 0 && a.HH <= 8);
            const bool fast_pref = (a.T > 1 && a.D == 128 && a.HH > 0 && a.HH <= 8 &&
                                    (((uintptr_t) a.state) & 15u) == 0u);
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
            if (fast_pref && a.T >= 8 && a.VD >= 16 && a.HH <= 4) {
#if defined(Q4_GPU_CUDA)
                const unsigned sv64 = (a.H <= 8) ? (unsigned) ((a.VD + 3) / 4)
                                                 : ((a.VD >= 64) ? 16u : (unsigned) ((a.VD + 3) / 4));
#else
                const unsigned sv64 = (a.VD >= 64) ? 16u : (unsigned) ((a.VD + 3) / 4);
#endif
                const size_t lds64  = (((size_t) 8u * (size_t) a.HH * 128u * sizeof(float) + 15u) & ~(size_t) 15u) +
                                      (((size_t) 8u * 128u * sizeof(float) + 15u) & ~(size_t) 15u) +
                                      (((size_t) 8u * sizeof(float) + 15u) & ~(size_t) 15u) +
                                      (((size_t) 8u * (size_t) a.HH * sizeof(float) + 15u) & ~(size_t) 15u);
                if (lds64 <= (size_t) Q4_LDS_MAX) {
                    Q4_LAUNCH((&q4k_nc_gdp_step_pf64_entry<64>), dim3((unsigned) a.H, sv64), dim3(64u), lds64, s, a);
                    break;
                }
            }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            const unsigned split_v = (fast_t1 && a.H <= 6 && a.VD >= 64)
                                         ? 16u
                                         : (((fast_t1 || fast_pref) && a.VD >= 64) ? 4u : 1u);
#else
            const unsigned split_v = ((fast_t1 || fast_pref) && a.VD >= 64) ? 4u : 1u;
#endif
            const size_t lds = fast_t1
                                   ? ((((size_t) a.HH * (size_t) a.D * sizeof(float) + 15u) & ~(size_t) 15u) +
                                      (((size_t) a.D * sizeof(float) + 15u) & ~(size_t) 15u))
                                   : (((size_t) a.D * sizeof(float) + 15u) & ~(size_t) 15u);
            Q4_LAUNCH((&q4k_nc_gdp_step_entry<q4k_nc_gdp_nt>), dim3((unsigned) a.H, split_v), dim3(q4k_nc_gdp_nt),
                      lds, s, a);
            break;
        }
        case q4_nc_rms_mul_silu: {
            if (a.T <= 0 || a.E <= 0) return;
            const int32_t G = (a.VD > 0) ? a.VD : a.E;
            if (G <= 0 || (a.E % G) != 0) throw q4::error("nc_ext: rms_mul_silu invalid group size");
            const int32_t n_groups = a.E / G;
            const size_t lds = ((size_t) Q4_RED_FLOATS(q4k_nc_gdp_nt) * sizeof(float) + 15u) & ~(size_t) 15u;
            Q4_LAUNCH((&q4k_nc_rms_mul_silu_entry<q4k_nc_gdp_nt>), dim3((unsigned) n_groups, (unsigned) a.T),
                      dim3(q4k_nc_gdp_nt), lds, s, a);
            break;
        }
        case q4_nc_dsa_kv_append: {
            const size_t kv_w   = (size_t) a.KVH * (size_t) a.D;
            const size_t kv_tot = (a.kv_fmt == 3) ? ((size_t) a.T * ((kv_w + 31u) >> 5)) : ((size_t) a.T * kv_w);
            const size_t id_tot = (a.state3 != nullptr && a.ID > 0)
                                      ? ((a.kv_fmt == 3) ? ((size_t) a.T * (((size_t) a.ID + 31u) >> 5))
                                                         : ((size_t) a.T * (size_t) a.ID))
                                      : 0u;
            const size_t total  = (kv_tot > id_tot) ? kv_tot : id_tot;
            if (total == 0u) return;
            Q4_LAUNCH((&q4k_nc_dsa_kv_append_entry<q4k_nc_nt>), dim3(ceil_u(total, q4k_nc_nt)), dim3(q4k_nc_nt), 0, s, a);
            break;
        }
        case q4_nc_dsa_score: {
            const int32_t max_kv = (a.d_pos != nullptr) ? a.kv_cap : (a.pos0 + a.T);
            if (a.T <= 0 || max_kv <= 0) return;
            if (a.ID <= 0 || a.IH <= 0) throw q4::error("nc_ext: dsa_score invalid ID/IH");
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.IH <= 64 && (a.ID & 3) == 0 && a.IH * a.ID <= 4096) {
                const size_t lds = (((size_t) a.IH * (size_t) a.ID * sizeof(float) + 15u) & ~(size_t) 15u) +
                                   (((size_t) a.IH * sizeof(float) + 15u) & ~(size_t) 15u);
                Q4_LAUNCH((&q4k_nc_dsa_score_fast_entry<q4k_nc_nt>),
                          dim3(ceil_u((size_t) max_kv, q4k_nc_nt), (unsigned) a.T), dim3(q4k_nc_nt), lds, s, a);
                break;
            }
#endif
            Q4_LAUNCH((&q4k_nc_dsa_score_entry<q4k_nc_nt>),
                      dim3(ceil_u((size_t) max_kv, q4k_nc_nt), (unsigned) a.T), dim3(q4k_nc_nt), 0, s, a);
            break;
        }
        case q4_nc_dsa_topk: {
            if (a.T <= 0) return;
            if (a.top_k <= 0) throw q4::error("nc_ext: dsa_topk top_k must be positive");
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.top_k <= 2048) {
                const size_t lds = (((size_t) 2048u * sizeof(uint32_t) + 15u) & ~(size_t) 15u) +
                                   (((size_t) 2048u * sizeof(int32_t) + 15u) & ~(size_t) 15u) +
                                   (((size_t) 16u * sizeof(uint32_t) + 15u) & ~(size_t) 15u) +
                                   (((size_t) 8u * sizeof(uint32_t) + 15u) & ~(size_t) 15u);
                Q4_LAUNCH((&q4k_nc_dsa_topk_fast_entry<q4k_nc_nt>), dim3((unsigned) a.T), dim3(q4k_nc_nt), lds, s, a);
                break;
            }
#endif
            const size_t lds = (((size_t) q4k_nc_nt * sizeof(float) + 15u) & ~(size_t) 15u) +
                               (((size_t) q4k_nc_nt * sizeof(int32_t) + 15u) & ~(size_t) 15u);
            Q4_LAUNCH((&q4k_nc_dsa_topk_entry<q4k_nc_nt>), dim3((unsigned) a.T), dim3(q4k_nc_nt), lds, s, a);
            break;
        }
        case q4_nc_dsa_attn: {
            if (a.T <= 0 || a.H <= 0) return;
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.mode >= 2 && a.mode <= 16 && a.scores != nullptr && (a.D == 128 || a.D == 256)) {
                Q4_LAUNCH((&q4k_nc_dsa_attn_split_part_entry<q4k_nc_gdp_nt>),
                          dim3((unsigned) a.H, (unsigned) a.mode, (unsigned) a.T),
                          dim3(q4k_nc_gdp_nt), 0, s, a);
                Q4_LAUNCH((&q4k_nc_dsa_attn_split_reduce_entry<q4k_nc_gdp_nt>),
                          dim3((unsigned) a.H, (unsigned) a.T),
                          dim3(q4k_nc_gdp_nt), 0, s, a);
                break;
            }
#endif
            const size_t lds = (((size_t) Q4_RED_FLOATS(q4k_nc_gdp_nt) * sizeof(float) + 15u) & ~(size_t) 15u) +
                               2u * (((size_t) a.D * sizeof(float) + 15u) & ~(size_t) 15u);
            Q4_LAUNCH((&q4k_nc_dsa_attn_entry<q4k_nc_gdp_nt>), dim3((unsigned) a.H, (unsigned) a.T),
                      dim3(q4k_nc_gdp_nt), lds, s, a);
            break;
        }
        case q4_nc_moe_route: {
            if (a.T <= 0 || a.n_expert <= 0) return;
            const int32_t K = (a.top_k < a.n_expert) ? a.top_k : a.n_expert;
            if (K <= 0 || K > 256) throw q4::error("nc_ext: moe_route top_k out of range 1..256");
            const size_t lds = 2u * (((size_t) q4k_nc_nt * sizeof(float) + 15u) & ~(size_t) 15u) +
                               (((size_t) q4k_nc_nt * sizeof(int32_t) + 15u) & ~(size_t) 15u) +
                               (((size_t) K * sizeof(int32_t) + 15u) & ~(size_t) 15u) +
                               (((size_t) K * sizeof(float) + 15u) & ~(size_t) 15u);
            Q4_LAUNCH((&q4k_nc_moe_route_entry<q4k_nc_nt>), dim3((unsigned) a.T), dim3(q4k_nc_nt), lds, s, a);
            break;
        }
        case q4_nc_moe_accum_add: {
            const size_t total = (size_t) a.T * (size_t) a.E;
            if (total == 0u) return;
            Q4_LAUNCH((&q4k_nc_moe_accum_add_entry<q4k_nc_nt>), dim3(ceil_u(total, q4k_nc_nt)), dim3(q4k_nc_nt), 0, s, a);
            break;
        }
        case q4_nc_moe_w1_sqrelu: {
            if (a.T <= 0 || a.top_k <= 0 || a.w_d.n_in <= 0 || a.w_d.n_out <= 0 || !a.x || !a.sel_idx || !a.out) {
                throw q4::error("nc_ext: moe_w1_sqrelu invalid args");
            }
            const bool can_fast_shape =
                (a.mode == 1) && (a.T >= 1 && a.T <= 8) && ((a.w_d.n_in & 31) == 0) && (a.w_d.n_in <= 2048) &&
                (a.w_d.row_bytes > 0u);
            if (can_fast_shape) {
                void (*kf)(const q4a_nc) = nullptr;
                bool need_s  = false;
                switch (a.w_d.type) {
                    case q4::T_MXFP4:
                        kf = &q4k_nc_moe_w1_sqrelu_fast_entry<q4k_nc_nt, q4::T_MXFP4>;
                        break;
#define Q4NC_W1F_CASE(T)                                                               \
    case q4::T_##T:                                                                    \
        kf     = &q4k_nc_moe_w1_sqrelu_fast_entry<q4k_nc_nt, q4::T_##T>;               \
        need_s = q4fq<q4::T_##T>::OFF;                                                 \
        break;
                    Q4_WFTYPES(Q4NC_W1F_CASE)
#undef Q4NC_W1F_CASE
                    default:
                        break;
                }
                if (kf != nullptr) {
                    const size_t nb   = (size_t) (a.w_d.n_in >> 5);
                    const size_t qlds = ((nb * 8u * sizeof(int) + 15u) & ~(size_t) 15u) +
                                        ((nb * sizeof(float) + 15u) & ~(size_t) 15u) +
                                        (need_s ? ((nb * sizeof(float) + 15u) & ~(size_t) 15u) : 0u);
                    Q4_LAUNCH(kf, dim3(ceil_u((size_t) a.w_d.n_out, 32u), (unsigned) a.top_k, (unsigned) a.T),
                              dim3(q4k_nc_nt), qlds, s, a);
                    break;
                }
            }
            void (*k)(const q4a_nc) = nullptr;
            switch (a.w_d.type) {
#define Q4NC_W1_CASE(T) case q4::T_##T: k = &q4k_nc_moe_w1_sqrelu_entry<q4k_nc_nt, q4::T_##T>; break;
                Q4_WTYPES(Q4NC_W1_CASE)
#undef Q4NC_W1_CASE
                default:
                    throw q4::error("nc_ext: moe_w1_sqrelu unsupported weight type " + std::to_string(a.w_d.type));
            }
            const size_t lds = (a.w_d.n_in <= 2048)
                                   ? (((size_t) a.w_d.n_in * sizeof(float) + 15u) & ~(size_t) 15u)
                                   : 0u;
            Q4_LAUNCH(k, dim3(ceil_u((size_t) a.w_d.n_out, 16u), (unsigned) a.top_k, (unsigned) a.T),
                      dim3(q4k_nc_nt), lds, s, a);
            break;
        }
        case q4_nc_moe_w2_accum: {
            if (a.T <= 0 || a.top_k <= 0 || a.w_d.n_in <= 0 || a.w_d.n_out <= 0 || !a.x || !a.sel_idx || !a.scores ||
                !a.out) {
                throw q4::error("nc_ext: moe_w2_accum invalid args");
            }
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
            if (scratch != nullptr && scratch_floats > 0u && a.mode == 1 && a.T >= 1 && a.T <= 8 && a.top_k >= 2 &&
                (a.w_d.n_in & 31) == 0 && a.w_d.n_in >= 512 && a.w_d.n_in <= 8192 && a.w_d.row_bytes > 0u) {
                void (*kp)(const q4a_nc, int32_t, int32_t, const float *, uint64_t, float *) = nullptr;
                bool need_s  = false;
                switch (a.w_d.type) {
                    case q4::T_MXFP4:
                        kp = &q4k_nc_moe_w2_part_entry<q4k_nc_nt, q4::T_MXFP4>;
                        break;
#define Q4NC_W2P_CASE(T)                                                               \
    case q4::T_##T:                                                                    \
        kp     = &q4k_nc_moe_w2_part_entry<q4k_nc_nt, q4::T_##T>;                      \
        need_s = q4fq<q4::T_##T>::OFF;                                                 \
        break;
                    Q4_WFTYPES(Q4NC_W2P_CASE)
#undef Q4NC_W2P_CASE
                    default:
                        break;
                }
                const uint64_t q_row_f = q4k_nc_w2_par_qrow_floats(a.w_d.n_in);
                const uint64_t per_tok = (uint64_t) a.top_k * (q_row_f + (uint64_t) a.w_d.n_out);
                if (kp != nullptr && per_tok > 0u && scratch_floats >= per_tok) {
                    const int32_t tc_max = (int32_t) std::min<uint64_t>((uint64_t) a.T, scratch_floats / per_tok);
                    for (int32_t t0 = 0; t0 < a.T; t0 += tc_max) {
                        const int32_t  tc      = (a.T - t0 < tc_max) ? (a.T - t0) : tc_max;
                        const int32_t  n_slots = tc * a.top_k;
                        float * const  q_buf   = scratch;
                        float * const  p_buf   = scratch + (uint64_t) n_slots * q_row_f;
                        const float *  x_base  = a.x + (size_t) t0 * (size_t) a.top_k * (size_t) a.w_d.n_in;
                        Q4_LAUNCH((&q4k_nc_quant_q8p1_rows_entry<q4k_nc_nt>), dim3((unsigned) n_slots),
                                  dim3(q4k_nc_nt), 0, s, x_base, a.w_d.n_in, n_slots, q_buf, q_row_f, need_s);
                        Q4_LAUNCH(kp, dim3(ceil_u((size_t) a.w_d.n_out, 8u), (unsigned) a.top_k, (unsigned) tc),
                                  dim3(q4k_nc_nt), 0, s, a, t0, tc, q_buf, q_row_f, p_buf);
                        Q4_LAUNCH((&q4k_nc_moe_w2_reduce_entry<q4k_nc_nt>),
                                  dim3(ceil_u((size_t) a.w_d.n_out, q4k_nc_nt), (unsigned) tc),
                                  dim3(q4k_nc_nt), 0, s, a, t0, tc, p_buf);
                    }
                    break;
                }
            }
#else
            (void) scratch;
            (void) scratch_floats;
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (maya::rdna_h41i::try_nc_moe_w2_rdna(reinterpret_cast<void *>(s), a)) {
                break;
            }
#endif
            const bool can_fast_shape =
                (a.mode == 1) && (a.T >= 1 && a.T <= 8) && ((a.w_d.n_in & 31) == 0) && (a.w_d.n_in <= 8192) &&
                (a.w_d.row_bytes > 0u) && ((a.w_d.type != q4::T_MXFP4) || (4u * a.w_d.row_bytes <= 16384u));
            if (can_fast_shape) {
                void (*kf)(const q4a_nc) = nullptr;
                bool need_s  = false;
                bool stage_w = false;
                switch (a.w_d.type) {
                    case q4::T_MXFP4:
                        kf      = &q4k_nc_moe_w2_accum_fast_entry<q4k_nc_nt, q4::T_MXFP4>;
                        stage_w = true;
                        break;
#define Q4NC_W2F_CASE(T)                                                               \
    case q4::T_##T:                                                                    \
        kf     = &q4k_nc_moe_w2_accum_fast_entry<q4k_nc_nt, q4::T_##T>;                \
        need_s = q4fq<q4::T_##T>::OFF;                                                 \
        break;
                    Q4_WFTYPES(Q4NC_W2F_CASE)
#undef Q4NC_W2F_CASE
                    default:
                        break;
                }
                if (kf != nullptr) {
                    const size_t nb   = (size_t) (a.w_d.n_in >> 5);
                    const size_t qlds = ((nb * 8u * sizeof(int) + 15u) & ~(size_t) 15u) +
                                        ((nb * sizeof(float) + 15u) & ~(size_t) 15u) +
                                        (need_s ? ((nb * sizeof(float) + 15u) & ~(size_t) 15u) : 0u);
                    const size_t rlds = (16u * sizeof(float) + 15u) & ~(size_t) 15u;
                    const size_t wlds = stage_w
                                            ? ((((size_t) 4u * (size_t) a.w_d.row_bytes + 31u) & ~(size_t) 15u) + 16u)
                                            : 0u;
                    if (qlds + rlds + wlds <= (size_t) Q4_LDS_MAX) {
                        const size_t rpc = (!stage_w && nb <= 48u) ? 8u : 4u;
                        Q4_LAUNCH(kf, dim3(ceil_u((size_t) a.w_d.n_out, rpc), (unsigned) a.T), dim3(q4k_nc_nt),
                                  qlds + rlds + wlds, s, a);
                        break;
                    }
                }
            }
            void (*k)(const q4a_nc) = nullptr;
            switch (a.w_d.type) {
#define Q4NC_W2_CASE(T) case q4::T_##T: k = &q4k_nc_moe_w2_accum_entry<q4k_nc_nt, q4::T_##T>; break;
                Q4_WTYPES(Q4NC_W2_CASE)
#undef Q4NC_W2_CASE
                default:
                    throw q4::error("nc_ext: moe_w2_accum unsupported weight type " + std::to_string(a.w_d.type));
            }
            const size_t lds = 16u * sizeof(float);
            Q4_LAUNCH(k, dim3(ceil_u((size_t) a.w_d.n_out, 4u), (unsigned) a.T), dim3(q4k_nc_nt), lds, s, a);
            break;
        }
        default:
            throw q4::error("nc_ext: unknown op " + std::to_string(a.op));
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
void q4g_nc_gdp_wy(q4g_stream_t s, const q4a_nc & a, float * wy_buf, uint64_t wy_floats) {
    if (a.T <= 0 || a.H <= 0) return;
    if (a.D != 128 || a.VD != 64 || a.HH != 3 || wy_buf == nullptr) {
        throw q4::error("q4g_nc_gdp_wy: requires D=128, VD=64, HH=3 and valid scratch");
    }
    const uint64_t blk_per_ch = (uint64_t) a.H * q4k_nc_gdp_wy_blk_floats;
    int32_t        wave_ch    = (blk_per_ch > 0u) ? (int32_t) (wy_floats / blk_per_ch) : 0;
    if (wave_ch > q4k_nc_gdp_wy_wave_ch) wave_ch = q4k_nc_gdp_wy_wave_ch;
    if (wave_ch < 1) {
        throw q4::error("q4g_nc_gdp_wy: scratch buffer too small for 1 chunk");
    }
    const int32_t  wave_t   = wave_ch * q4k_nc_gdp_wy_ct;
    const size_t   lds_mat  = q4k_nc_gdp_wy_mat_lds();
    const size_t   lds_st   = q4k_nc_gdp_wy_state_lds();
    const unsigned grid_v   = (unsigned) ((a.VD + 31) / 32);
    for (int32_t t_base = 0; t_base < a.T; t_base += wave_t) {
        const int32_t T_wave = (a.T - t_base < wave_t) ? (a.T - t_base) : wave_t;
        const int32_t nch    = (T_wave + q4k_nc_gdp_wy_ct - 1) / q4k_nc_gdp_wy_ct;
        Q4_LAUNCH((&q4k_nc_gdp_wy_mat_entry<256>), dim3((unsigned) nch, (unsigned) a.H), dim3(256u), lds_mat, s, a,
                  wy_buf, t_base, T_wave);
        Q4G_CHECK(Q4G(GetLastError)());
        Q4_LAUNCH((&q4k_nc_gdp_wy_state_entry<256>), dim3((unsigned) a.H, grid_v), dim3(256u), lds_st, s, a, wy_buf,
                  t_base, T_wave);
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

void q4g_nc_dsa_attn_pf(q4g_stream_t s, const q4a_nc & a) {
    if (a.T <= 0 || a.H <= 0 || a.KVH <= 0) return;
    if ((a.D != 128 && a.D != 256) || a.d_pos != nullptr) {
        q4g_nc_ext(s, a);
        return;
    }
    int32_t t_dense = a.T;
    if (a.sel_idx != nullptr && a.top_k > 0 && a.pos0 + a.T > a.top_k) {
        t_dense = a.top_k - a.pos0;
    }
    if (t_dense < 16) {
        q4g_nc_ext(s, a);
        return;
    }
    q4a_nc a_dense  = a;
    a_dense.T       = t_dense;
    a_dense.sel_idx = nullptr;
    const size_t   lds = q4k_nc_dsa_attn_pf_lds(a_dense.D);
    const unsigned gy  = (unsigned) ((t_dense + q4k_nc_dsa_pf_bq - 1) / q4k_nc_dsa_pf_bq);
    Q4_LAUNCH((&q4k_nc_dsa_attn_pf_entry<q4k_nc_dsa_pf_nt>), dim3((unsigned) a_dense.H, gy),
              dim3((unsigned) q4k_nc_dsa_pf_nt), lds, s, a_dense);
    Q4G_CHECK(Q4G(GetLastError)());
    if (t_dense < a.T) {
        q4a_nc a_sparse  = a;
        a_sparse.T       = a.T - t_dense;
        a_sparse.pos0    = a.pos0 + t_dense;
        a_sparse.x       = a.x + (size_t) t_dense * (size_t) a.H * (size_t) a.D;
        a_sparse.out     = a.out + (size_t) t_dense * (size_t) a.H * (size_t) a.D;
        a_sparse.sel_idx = a.sel_idx + (size_t) t_dense * (size_t) a.top_k;
        q4g_nc_ext(s, a_sparse);
    }
}
#endif

void q4g_w8_check() {
    q4g_check_kernel(&q4k_nc_wide_init_entry<q4k_nc_nt>, q4k_nc_nt, "q4k_nc_wide_init<256>");
    q4g_check_kernel(&q4k_nc_wide_read_entry<q4k_nc_nt>, q4k_nc_nt, "q4k_nc_wide_read<256>");
    q4g_check_kernel(&q4k_nc_wide_write_entry<q4k_nc_nt>, q4k_nc_nt, "q4k_nc_wide_write<256>");
    q4g_check_kernel(&q4k_nc_sq_relu_clamp_entry<q4k_nc_nt>, q4k_nc_nt, "q4k_nc_sq_relu_clamp<256>");
    q4g_check_kernel(&q4k_nc_gdp_conv_silu_entry<q4k_nc_nt>, q4k_nc_nt, "q4k_nc_gdp_conv_silu<256>");
    q4g_check_kernel(&q4k_nc_gdp_conv_silu_pf_entry<q4k_nc_nt>, q4k_nc_nt, "q4k_nc_gdp_conv_silu_pf<256>");
    q4g_check_kernel(&q4k_nc_gdp_conv_ring_tail_entry<q4k_nc_nt>, q4k_nc_nt, "q4k_nc_gdp_conv_ring_tail<256>");
    q4g_check_kernel(&q4k_nc_gdp_step_pf64_entry<64>, 64, "q4k_nc_gdp_step_pf64<64>");
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_nc_gdp_wy_mat_entry<256>, 256, "q4k_nc_gdp_wy_mat<256>");
    q4g_check_kernel(&q4k_nc_gdp_wy_state_entry<256>, 256, "q4k_nc_gdp_wy_state<256>");
#endif
    q4g_check_kernel(&q4k_nc_l2_head_norm_entry<q4k_nc_gdp_nt>, q4k_nc_gdp_nt, "q4k_nc_l2_head_norm<128>");
    q4g_check_kernel(&q4k_nc_gdp_step_entry<q4k_nc_gdp_nt>, q4k_nc_gdp_nt, "q4k_nc_gdp_step<128>");
    q4g_check_kernel(&q4k_nc_rms_mul_silu_entry<q4k_nc_gdp_nt>, q4k_nc_gdp_nt, "q4k_nc_rms_mul_silu<128>");
    q4g_check_kernel(&q4k_nc_dsa_kv_append_entry<q4k_nc_nt>, q4k_nc_nt, "q4k_nc_dsa_kv_append<256>");
    q4g_check_kernel(&q4k_nc_dsa_score_entry<q4k_nc_nt>, q4k_nc_nt, "q4k_nc_dsa_score<256>");
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_nc_dsa_score_fast_entry<q4k_nc_nt>, q4k_nc_nt, "q4k_nc_dsa_score_fast<256>");
#endif
    q4g_check_kernel(&q4k_nc_dsa_topk_entry<q4k_nc_nt>, q4k_nc_nt, "q4k_nc_dsa_topk<256>");
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_nc_dsa_topk_fast_entry<q4k_nc_nt>, q4k_nc_nt, "q4k_nc_dsa_topk_fast<256>");
#endif
    q4g_check_kernel(&q4k_nc_dsa_attn_entry<q4k_nc_gdp_nt>, q4k_nc_gdp_nt, "q4k_nc_dsa_attn<128>");
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_nc_dsa_attn_split_part_entry<q4k_nc_gdp_nt>, q4k_nc_gdp_nt, "q4k_nc_dsa_attn_split_part<128>");
    q4g_check_kernel(&q4k_nc_dsa_attn_split_reduce_entry<q4k_nc_gdp_nt>, q4k_nc_gdp_nt, "q4k_nc_dsa_attn_split_reduce<128>");
    q4g_check_kernel(&q4k_nc_dsa_attn_pf_entry<q4k_nc_dsa_pf_nt>, q4k_nc_dsa_pf_nt, "q4k_nc_dsa_attn_pf<256>");
#endif
    q4g_check_kernel(&q4k_nc_moe_route_entry<q4k_nc_nt>, q4k_nc_nt, "q4k_nc_moe_route<256>");
    q4g_check_kernel(&q4k_nc_moe_accum_add_entry<q4k_nc_nt>, q4k_nc_nt, "q4k_nc_moe_accum_add<256>");
}

// -----------------------------------------------------------------------------
// Wave W7 GLM-5.3-Flash production GPU operators (q4k_glm53.h)
// -----------------------------------------------------------------------------

template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_hc_init_entry(const q4a_glm53 a) {
    q4k_glm53_hc_init_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_hc_joint_rms_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_hc_joint_rms_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_hc_pre_mix_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_hc_pre_mix_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_hc_post_entry(const q4a_glm53 a) {
    q4k_glm53_hc_post_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_hc_post_joint_rms_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_hc_post_joint_rms_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_hc_mean_entry(const q4a_glm53 a) {
    q4k_glm53_hc_mean_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_rms_norm_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_rms_norm_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_layer_norm_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_layer_norm_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_kda_conv_silu_entry(const q4a_glm53 a) {
    q4k_glm53_kda_conv_silu_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_kda_conv3_l2_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_kda_conv3_l2_body<NT>(q4_item(), lds, a);
}
template <int NT, int BT = 16> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_kda_conv3_l2_pf_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_kda_conv3_l2_pf_body<NT, BT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_kda_conv3_ring_tail_entry(const q4a_glm53 a) {
    q4k_glm53_kda_conv3_ring_tail_body<NT>(q4_item(), a);
}

template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_kda_l2_heads_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_kda_l2_heads_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_kda_gate_entry(const q4a_glm53 a) {
    q4k_glm53_kda_gate_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_kda_recurrence_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_kda_recurrence_body<NT>(q4_item(), lds, a);
}
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT, int DK_T, int BV, int BC>
__global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_kda_recurrence_wy_chunk_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_kda_recurrence_wy_chunk_body<NT, DK_T, BV, BC>(q4_item(), lds, a);
}
#endif
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_kda_out_gate_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_kda_out_gate_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_dsa_cache_append_entry(const q4a_glm53 a) {
    q4k_glm53_dsa_cache_append_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_dsa_lat_quant_entry(const q4a_glm53 a) {
    q4k_glm53_dsa_lat_quant_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_dsa_ik_quant_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_dsa_ik_quant_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_dsa_pool_entry(const q4a_glm53 a) {
    q4k_glm53_dsa_pool_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_dsa_pool_i8_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_dsa_pool_i8_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_idx_dequant_entry(const q4a_glm53 a) {
    q4k_glm53_idx_dequant_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_dsa_score_entry(const q4a_glm53 a) {
    q4k_glm53_dsa_score_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_dsa_score_fast_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_dsa_score_fast_body<NT>(q4_item(), lds, a);
}
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT, 1) q4k_glm53_dsa_score_wmma_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_dsa_score_wmma_body<NT>(q4_item(), lds, a);
}
#endif
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_dsa_select_entry(const q4a_glm53 a) {
    q4k_glm53_dsa_select_body<NT>(q4_item(), a);
}
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_dsa_select_fast_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_dsa_select_fast_body<NT>(q4_item(), lds, a);
}
template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_glm53_dsa_select_mb_hist_entry(const q4a_glm53 a, int32_t t0, uint32_t * sc) {
    q4k_glm53_dsa_select_mb_hist_body<NT>(q4_item(), a, t0, sc);
}
template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_glm53_dsa_select_mb_thresh_entry(const q4a_glm53 a, int32_t t0, uint32_t * sc) {
    q4k_glm53_dsa_select_mb_thresh_body<NT>(q4_item(), a, t0, sc);
}
template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_glm53_dsa_select_mb_filter_entry(const q4a_glm53 a, int32_t t0, uint32_t * sc) {
    q4k_glm53_dsa_select_mb_filter_body<NT>(q4_item(), a, t0, sc);
}
template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_glm53_dsa_select_mb_finish_entry(const q4a_glm53 a, int32_t t0, uint32_t * sc) {
    q4k_glm53_dsa_select_mb_finish_body<NT>(q4_item(), a, t0, sc);
}
template <int NT>
__global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_mla_split_reduce_entry(const q4a_glm53 a, int32_t n_splits,
                                                                   const float * part_o, const float * part_m,
                                                                   const float * part_l) {
    q4k_glm53_mla_split_reduce_body<NT>(q4_item(), a, n_splits, part_o, part_m, part_l);
}

static constexpr size_t kQ4gGlm53ScratchBytes = 9u * 1024u * 1024u;

static void * q4g_glm53_scratch(q4g_stream_t s) {
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0 || dev >= 64) {
        (void) Q4G(GetLastError)();
        return nullptr;
    }
    static std::atomic<void *> fast[64];
    void *                     p = fast[dev].load(std::memory_order_acquire);
    if (p != nullptr) return p;
    Q4G(StreamCaptureStatus) st = Q4G(StreamCaptureStatusNone);
    if (Q4G(StreamIsCapturing)(s, &st) != Q4G(Success) || st != Q4G(StreamCaptureStatusNone)) {
        (void) Q4G(GetLastError)();
        return nullptr;
    }
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    p = fast[dev].load(std::memory_order_relaxed);
    if (p != nullptr) return p;
    if (Q4G(Malloc)(&p, kQ4gGlm53ScratchBytes) != Q4G(Success)) {
        (void) Q4G(GetLastError)();
        return nullptr;
    }
    fast[dev].store(p, std::memory_order_release);
    return p;
}

static int32_t q4g_glm53_choose_splits(const q4a_glm53 & a, void * scratch) {
    if (scratch == nullptr || a.T <= 0 || a.T >= 16 || a.H <= 0 || a.n_sel <= 64) return 1;
    const int32_t n_chunks = (a.n_sel + 31) >> 5;
    if (n_chunks < 4) return 1;
    const size_t per_split_bytes = (size_t) a.T * (size_t) a.H * 514u * sizeof(float);
    if (per_split_bytes == 0u || per_split_bytes + 256u > kQ4gGlm53ScratchBytes) return 1;
    const int32_t max_by_buf = (int32_t) ((kQ4gGlm53ScratchBytes - 256u) / per_split_bytes);
    int32_t       want       = (16 / a.T) * 4;
    if (want > 32) want = 32;
    if (want > (n_chunks >> 1)) want = (n_chunks >> 1);
    if (want > max_by_buf) want = max_by_buf;
    return (want >= 2) ? want : 1;
}
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <int NT, bool SPLIT>
__global__ void Q4_LAUNCH_BOUNDS(NT, 1) q4k_glm53_mla_attn_volta_tc_entry(const q4a_glm53 a, int32_t n_splits,
                                                                          float * part_o, float * part_m,
                                                                          float * part_l) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_mla_attn_volta_tc_body<NT, SPLIT>(q4_item(), lds, a, n_splits, part_o, part_m, part_l);
}

static bool q4g_glm53_mla_volta_tc_ready() {
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0) return false;
    static std::atomic<int> cache[64];
    if (dev < 64) {
        const int v = cache[dev].load(std::memory_order_acquire);
        if (v != 0) return v == 2;
    }
    const q4g_device_info di = q4g_query_device(dev);
    const bool ok =
        (di.caps.cc == 70 && di.caps.has_hmma884 &&
         q4g_cuda_kernel_capable_range_dev(dev, (const void *) &q4k_glm53_mla_attn_volta_tc_entry<q4k_glm53_nt, false>,
                                           70, 75, q4a_glm53_mla_volta_tc_lds()) &&
         q4g_cuda_kernel_capable_range_dev(dev, (const void *) &q4k_glm53_mla_attn_volta_tc_entry<q4k_glm53_nt, true>,
                                           70, 75, q4a_glm53_mla_volta_tc_lds()));
    if (dev < 64) cache[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

template <bool F16ACC, int KV_FMT, bool SPLIT>
__global__ void Q4_CUDA_LB(512, 1) q4k_glm53_mla_attn_m64_entry(const q4a_glm53 a, int32_t n_splits, float * part_o,
                                                                float * part_m, float * part_l) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_mla_attn_m64_body<F16ACC, KV_FMT, SPLIT>(q4_item(), lds, a, n_splits, part_o, part_m, part_l);
}

static bool q4g_glm53_mla_m64_ready() {
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0) return false;
    static std::atomic<int> cache[64];
    if (dev < 64) {
        const int v = cache[dev].load(std::memory_order_acquire);
        if (v != 0) return v == 2;
    }
    const q4g_device_info di  = q4g_query_device(dev);
    const size_t          lds = q4k_glm53_mla_m64_lds();
    bool                  ok  = (di.caps.cc >= 80);
    if (ok) {
        auto prep = [&](const void * fn) -> bool {
            if (!q4g_cuda_kernel_capable_range_dev(dev, fn, 80, 0, lds, 512)) return false;
            if (Q4G(FuncSetAttribute)(fn, Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) lds) != Q4G(Success)) {
                (void) Q4G(GetLastError)();
                return false;
            }
            return true;
        };
        ok = prep((const void *) &q4k_glm53_mla_attn_m64_entry<false, 0, false>) &&
             prep((const void *) &q4k_glm53_mla_attn_m64_entry<false, 1, false>) &&
             prep((const void *) &q4k_glm53_mla_attn_m64_entry<false, 3, false>) &&
             prep((const void *) &q4k_glm53_mla_attn_m64_entry<true, 0, false>) &&
             prep((const void *) &q4k_glm53_mla_attn_m64_entry<true, 1, false>) &&
             prep((const void *) &q4k_glm53_mla_attn_m64_entry<true, 3, false>) &&
             prep((const void *) &q4k_glm53_mla_attn_m64_entry<false, 0, true>) &&
             prep((const void *) &q4k_glm53_mla_attn_m64_entry<false, 1, true>) &&
             prep((const void *) &q4k_glm53_mla_attn_m64_entry<false, 3, true>) &&
             prep((const void *) &q4k_glm53_mla_attn_m64_entry<true, 0, true>) &&
             prep((const void *) &q4k_glm53_mla_attn_m64_entry<true, 1, true>) &&
             prep((const void *) &q4k_glm53_mla_attn_m64_entry<true, 3, true>);
    }
    if (dev < 64) cache[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

static bool q4g_glm53_mla_m64_enabled() {
    const char * v = std::getenv("MAYA_Q4_GPU_GLM53_MLA_MMA");
    return v == nullptr || std::atoi(v) != 0;
}

static bool q4g_glm53_mla_m64_f16_acc() {
    const char * v = std::getenv("MAYA_Q4_GPU_GLM53_MLA_F16_ACC");
    return v != nullptr && std::atoi(v) != 0;
}

template <int WK>
__global__ void Q4_LAUNCH_BOUNDS(WK * 32) q4k_glm53_head_mm_q4k_mma_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_head_mm_q4k_mma_body<WK>(q4_item(), lds, a);
}
#endif

template <int NT, bool SPLIT>
__global__ void Q4_LAUNCH_BOUNDS(NT, 1) q4k_glm53_mla_attn_tc_entry(const q4a_glm53 a, int32_t n_splits,
                                                                    float * part_o, float * part_m, float * part_l) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_mla_attn_tc_body<NT, SPLIT>(q4_item(), lds, a, n_splits, part_o, part_m, part_l);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_mla_attn_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_mla_attn_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_swiglu_clamp_entry(const q4a_glm53 a) {
    q4k_glm53_swiglu_clamp_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_moe_route_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_moe_route_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_moe_accum_add_entry(const q4a_glm53 a) {
    q4k_glm53_moe_accum_add_body<NT>(q4_item(), a);
}
template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_glm53_moe_gu_clamp_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_moe_gu_clamp_body<NT, TYPE>(q4_item(), lds, a);
}
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT, uint32_t TYPE, int MAX_NB = 256>
__global__ void Q4_CUDA_LB(NT, MAX_NB == 128 ? 4 : 2) q4k_glm53_moe_gu_clamp_fast_entry(const q4a_glm53 a) {
    q4k_glm53_moe_gu_clamp_fast_body<NT, TYPE, MAX_NB>(q4_item(), a);
}
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void __launch_bounds__(NT, 3) q4k_glm53_moe_gu_clamp_iq2xxs_entry(const q4a_glm53 a) {
#else
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_moe_gu_clamp_iq2xxs_entry(const q4a_glm53 a) {
#endif
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_moe_gu_clamp_iq2xxs_body<NT>(q4_item(), lds, a);
}
template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_glm53_moe_proj_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_moe_proj_body<NT, TYPE>(q4_item(), lds, a);
}
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT, uint32_t TYPE> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_moe_proj_fast_entry(const q4a_glm53 a) {
    q4k_glm53_moe_proj_fast_body<NT, TYPE>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_moe_proj_q8_lpr16_entry(const q4a_glm53 a) {
    q4k_glm53_moe_proj_q8_lpr16_body<NT>(q4_item(), a);
}
template <int NT, int R, bool HEAD_MM> __global__ void Q4_CUDA_LB(NT, 2) q4k_glm53_q40_lpr_entry(const q4a_glm53 a) {
    q4k_glm53_q40_lpr_body<NT, R, HEAD_MM>(q4_item(), a);
}
#endif
template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_glm53_head_mm_entry(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_head_mm_body<NT, TYPE>(q4_item(), lds, a);
}
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT, uint32_t TYPE> __global__ void Q4_CUDA_LB(NT, 4) q4k_glm53_head_mm_fast_entry(const q4a_glm53 a) {
    q4k_glm53_head_mm_fast_body<NT, TYPE>(q4_item(), a);
}
template <int NT, uint32_t TYPE, int BT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_glm53_head_mm_prefill_entry(const q4a_glm53 a) {
    q4k_glm53_head_mm_prefill_body<NT, TYPE, BT>(q4_item(), a);
}
#endif

bool q4g_glm53_supports_kv_q8() {
    return true;
}

void q4g_glm53_ext(q4g_stream_t s, const q4a_glm53 & a) {
    auto ceil_u  = [](size_t n, size_t d) -> unsigned { return (unsigned) ((n + d - 1u) / d); };
    auto align16 = [](size_t n) -> size_t { return (n + 15u) & ~(size_t) 15u; };
    switch (a.op) {
        case q4_glm53_hc_init: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("glm53_ext: hc_init HC out of range 1..8");
            const size_t total = (size_t) a.T * (size_t) a.HC * (size_t) a.E;
            if (total == 0u) return;
            Q4_LAUNCH((&q4k_glm53_hc_init_entry<q4k_glm53_nt>), dim3(ceil_u(total, q4k_glm53_nt)), dim3(q4k_glm53_nt),
                      0, s, a);
            break;
        }
        case q4_glm53_hc_joint_rms: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("glm53_ext: hc_joint_rms HC out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            const size_t lds = align16((size_t) Q4_RED_FLOATS(q4k_glm53_nt) * sizeof(float));
            Q4_LAUNCH((&q4k_glm53_hc_joint_rms_entry<q4k_glm53_nt>), dim3((unsigned) a.T), dim3(q4k_glm53_nt), lds, s,
                      a);
            break;
        }
        case q4_glm53_hc_pre_mix: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("glm53_ext: hc_pre_mix HC out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            const size_t lds = align16((size_t) a.HC * sizeof(float)) +
                               ((a.x3 != nullptr) ? align16((size_t) Q4_RED_FLOATS(q4k_glm53_nt) * sizeof(float)) : 0u);
            Q4_LAUNCH((&q4k_glm53_hc_pre_mix_entry<q4k_glm53_nt>), dim3((unsigned) a.T), dim3(q4k_glm53_nt), lds, s, a);
            break;
        }
        case q4_glm53_hc_post: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("glm53_ext: hc_post HC out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            if (a.out2 != nullptr) {
                const size_t lds = align16((size_t) Q4_RED_FLOATS(q4k_glm53_nt) * sizeof(float));
                Q4_LAUNCH((&q4k_glm53_hc_post_joint_rms_entry<q4k_glm53_nt>), dim3((unsigned) a.T), dim3(q4k_glm53_nt),
                          lds, s, a);
            } else {
                Q4_LAUNCH((&q4k_glm53_hc_post_entry<q4k_glm53_nt>), dim3(ceil_u((size_t) a.E, q4k_glm53_nt), (unsigned) a.T),
                          dim3(q4k_glm53_nt), 0, s, a);
            }
            break;
        }
        case q4_glm53_hc_mean: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("glm53_ext: hc_mean HC out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            Q4_LAUNCH((&q4k_glm53_hc_mean_entry<q4k_glm53_nt>), dim3(ceil_u((size_t) a.E, q4k_glm53_nt), (unsigned) a.T),
                      dim3(q4k_glm53_nt), 0, s, a);
            break;
        }
        case q4_glm53_rms_norm: {
            if (a.T <= 0 || a.E <= 0) return;
            const size_t lds = align16((size_t) Q4_RED_FLOATS(q4k_glm53_nt) * sizeof(float));
            Q4_LAUNCH((&q4k_glm53_rms_norm_entry<q4k_glm53_nt>), dim3((unsigned) a.T), dim3(q4k_glm53_nt), lds, s, a);
            break;
        }
        case q4_glm53_layer_norm: {
            if (a.T <= 0 || a.E <= 0) return;
            const size_t lds = align16((size_t) Q4_RED_FLOATS(q4k_glm53_nt) * sizeof(float));
            Q4_LAUNCH((&q4k_glm53_layer_norm_entry<q4k_glm53_nt>), dim3((unsigned) a.T), dim3(q4k_glm53_nt), lds, s, a);
            break;
        }
        case q4_glm53_kda_conv_silu: {
            if (a.CK < 1 || a.CK > 8) throw q4::error("glm53_ext: kda_conv_silu CK out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            Q4_LAUNCH((&q4k_glm53_kda_conv_silu_entry<q4k_glm53_nt>), dim3(ceil_u((size_t) a.E, q4k_glm53_nt)),
                      dim3(q4k_glm53_nt), 0, s, a);
            break;
        }
        case q4_glm53_kda_l2_heads: {
            if (a.T <= 0 || a.H <= 0 || a.DK <= 0) return;
            const size_t lds = align16((size_t) Q4_RED_FLOATS(q4k_glm53_head_nt) * sizeof(float));
            Q4_LAUNCH((&q4k_glm53_kda_l2_heads_entry<q4k_glm53_head_nt>), dim3((unsigned) a.H, (unsigned) a.T),
                      dim3(q4k_glm53_head_nt), lds, s, a);
            break;
        }
        case q4_glm53_kda_conv3_l2: {
            if (a.CK < 1 || a.CK > 8) throw q4::error("glm53_ext: kda_conv3_l2 CK out of range 1..8");
            if (a.T <= 0 || a.H <= 0 || a.DK <= 0 || a.DK > q4k_glm53_head_nt) return;
            const size_t lds = align16((size_t) Q4_RED_FLOATS(q4k_glm53_head_nt) * sizeof(float));
            const bool   pf_ok = (a.T > 16 && a.x != nullptr && a.x2 != nullptr && a.x4 != nullptr &&
                                  a.x != a.out && a.x2 != a.out2 && a.x4 != a.scores);
            if (pf_ok) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                Q4_LAUNCH((&q4k_glm53_kda_conv3_l2_pf_entry<q4k_glm53_head_nt, 1>),
                          dim3((unsigned) a.H, (unsigned) a.T), dim3(q4k_glm53_head_nt), lds, s, a);
#else
                Q4_LAUNCH((&q4k_glm53_kda_conv3_l2_pf_entry<q4k_glm53_head_nt, 16>),
                          dim3((unsigned) a.H, ceil_u((size_t) a.T, 16u)), dim3(q4k_glm53_head_nt), lds, s, a);
#endif
                if (a.CK > 1 && a.state != nullptr && a.state2 != nullptr && a.state3 != nullptr) {
                    const size_t di = (size_t) a.H * (size_t) a.DK;
                    Q4_LAUNCH((&q4k_glm53_kda_conv3_ring_tail_entry<q4k_glm53_nt>),
                              dim3(ceil_u(di, q4k_glm53_nt)), dim3(q4k_glm53_nt), 0, s, a);
                }
            } else {
                Q4_LAUNCH((&q4k_glm53_kda_conv3_l2_entry<q4k_glm53_head_nt>), dim3((unsigned) a.H),
                          dim3(q4k_glm53_head_nt), lds, s, a);
            }
            break;
        }
        case q4_glm53_kda_gate: {
            if (a.T <= 0 || a.H <= 0 || a.DK <= 0) return;
            const size_t total = (size_t) a.T * (size_t) a.H * (size_t) a.DK;
            Q4_LAUNCH((&q4k_glm53_kda_gate_entry<q4k_glm53_nt>), dim3(ceil_u(total, q4k_glm53_nt)), dim3(q4k_glm53_nt),
                      0, s, a);
            break;
        }
        case q4_glm53_kda_recurrence: {
            if (a.T <= 0 || a.H <= 0) return;
            if (a.DK <= 0 || a.DK > 1024) throw q4::error("glm53_ext: kda_recurrence DK out of range 1..1024");
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.DK == 128 || a.DK == 64) {
                constexpr int NT = q4k_glm53_kda_wy_nt;
                constexpr int BV = q4k_glm53_kda_wy_bv;
                constexpr int BC = q4k_glm53_kda_wy_bc;
                const unsigned split_v = (unsigned) (a.DK / BV);
                const size_t lds_tile  = align16((size_t) a.DK * (size_t) (BV + 1) * sizeof(float));
                const size_t lds_chunk = 3u * align16((size_t) BC * (size_t) a.DK * sizeof(float)) +
                                         align16((size_t) BC * (size_t) BV * sizeof(float)) +
                                         align16((size_t) BC * sizeof(float));
                const size_t lds = (lds_tile > lds_chunk) ? lds_tile : lds_chunk;
                auto * const kw  = (a.DK == 128)
                                       ? &q4k_glm53_kda_recurrence_wy_chunk_entry<NT, 128, BV, BC>
                                       : &q4k_glm53_kda_recurrence_wy_chunk_entry<NT, 64, BV, BC>;
                Q4_LAUNCH(kw, dim3((unsigned) a.H, split_v, 1u), dim3((unsigned) NT), lds, s, a);
                break;
            }
#endif
            const size_t lds = 3u * align16((size_t) a.DK * sizeof(float));
            Q4_LAUNCH((&q4k_glm53_kda_recurrence_entry<q4k_glm53_head_nt>), dim3((unsigned) a.H),
                      dim3(q4k_glm53_head_nt), lds, s, a);
            break;
        }
        case q4_glm53_kda_out_gate: {
            if (a.T <= 0 || a.H <= 0 || a.DK <= 0) return;
            const size_t lds = align16((size_t) Q4_RED_FLOATS(q4k_glm53_head_nt) * sizeof(float));
            Q4_LAUNCH((&q4k_glm53_kda_out_gate_entry<q4k_glm53_head_nt>), dim3((unsigned) a.H, (unsigned) a.T),
                      dim3(q4k_glm53_head_nt), lds, s, a);
            break;
        }
        case q4_glm53_dsa_cache_append: {
            const size_t lat_n = (a.KVR > 0) ? ((size_t) a.T * (size_t) a.KVR) : 0u;
            const size_t idx_n = (a.ID > 0) ? ((size_t) a.T * (size_t) a.ID) : 0u;
            const size_t total = (lat_n > idx_n) ? lat_n : idx_n;
            if (total == 0u) return;
            Q4_LAUNCH((&q4k_glm53_dsa_cache_append_entry<q4k_glm53_nt>), dim3(ceil_u(total, q4k_glm53_nt)),
                      dim3(q4k_glm53_nt), 0, s, a);
            if (a.kv_fmt == 3 && a.T > 0 && a.KVR > 0 && a.x != nullptr && a.state != nullptr) {
                Q4_LAUNCH((&q4k_glm53_dsa_lat_quant_entry<q4k_glm53_nt>), dim3((unsigned) a.T), dim3(q4k_glm53_nt), 0,
                          s, a);
            }
            if (a.idx_fmt == 1 && a.T > 0 && a.ID > 0 && a.x2 != nullptr && a.state2 != nullptr) {
                const size_t qlds = align16((size_t) Q4_RED_FLOATS(64) * sizeof(float));
                Q4_LAUNCH((&q4k_glm53_dsa_ik_quant_entry<64>), dim3((unsigned) a.T), dim3(64u), qlds, s, a);
            }
            break;
        }
        case q4_glm53_dsa_pool: {
            if (a.ID <= 0) return;
            if (a.KPOOL < 1 || a.KPOOL > 16) throw q4::error("glm53_ext: dsa_pool KPOOL out of range 1..16");
            if (a.idx_fmt == 1) {
                const size_t plds = align16((size_t) a.ID * sizeof(float)) +
                                    align16((size_t) Q4_RED_FLOATS(64) * sizeof(float));
                if (plds > (size_t) Q4_LDS_MAX) throw q4::error("glm53_ext: dsa_pool_i8 exceeds LDS limit");
                const unsigned max_dp =
                    (a.T > 1 && a.KPOOL > 0) ? (unsigned) ((a.T + a.KPOOL - 1) / a.KPOOL) : 1u;
                const unsigned n_blocks = (a.d_pos != nullptr) ? max_dp : (unsigned) a.n_pools;
                if (n_blocks == 0u) return;
                Q4_LAUNCH((&q4k_glm53_dsa_pool_i8_entry<64>), dim3(n_blocks), dim3(64u), plds, s, a);
                break;
            }
            if (a.d_pos != nullptr) {
                const unsigned max_dp =
                    (a.T > 1 && a.KPOOL > 0) ? (unsigned) ((a.T + a.KPOOL - 1) / a.KPOOL) : 1u;
                Q4_LAUNCH((&q4k_glm53_dsa_pool_entry<q4k_glm53_nt>),
                          dim3(ceil_u((size_t) a.ID, q4k_glm53_nt), max_dp),
                          dim3(q4k_glm53_nt), 0, s, a);
            } else {
                if (a.n_pools <= 0) return;
                const size_t total = (size_t) a.n_pools * (size_t) a.ID;
                Q4_LAUNCH((&q4k_glm53_dsa_pool_entry<q4k_glm53_nt>), dim3(ceil_u(total, q4k_glm53_nt)),
                          dim3(q4k_glm53_nt), 0, s, a);
            }
            break;
        }
        case q4_glm53_idx_dequant: {
            if (a.T <= 0 || a.ID <= 0 || !a.x || !a.out) return;
            const size_t total = (size_t) a.T * (size_t) a.ID;
            Q4_LAUNCH((&q4k_glm53_idx_dequant_entry<q4k_glm53_nt>), dim3(ceil_u(total, q4k_glm53_nt)),
                      dim3(q4k_glm53_nt), 0, s, a);
            break;
        }
        case q4_glm53_dsa_score: {
            if (a.T <= 0 || a.n_pools <= 0) return;
            if (a.IH <= 0 || a.ID <= 0) throw q4::error("glm53_ext: dsa_score invalid IH/ID");
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            {
                const int64_t n_kv_est = (int64_t) a.n_pools * (int64_t) (a.KPOOL > 0 ? a.KPOOL : 1);
                if (a.mode == 1 && a.IH == 32 && a.ID == 128 && (a.T > 1 || n_kv_est > 16384)) {
                    bool wmma_ok = false;
#if defined(Q4_GPU_HIP)
                    wmma_ok = maya::rdna_h41i::is_rdna_wmma_device();
#elif defined(Q4_GPU_CUDA)
                    static q4g_cuda_cap_cache glm53_idx_wmma_cap;
                    wmma_ok = glm53_idx_wmma_cap.query(&q4k_glm53_dsa_score_wmma_entry<256>, 70,
                                                       q4a_glm53_dsa_score_wmma_lds(), q4g_peer_context_generation());
#endif
                    if (wmma_ok) {
                        Q4_LAUNCH((&q4k_glm53_dsa_score_wmma_entry<256>),
                                  dim3(ceil_u((size_t) a.n_pools, 128u), ceil_u((size_t) a.T, 4u)), dim3(256u),
                                  q4a_glm53_dsa_score_wmma_lds(), s, a);
                        break;
                    }
                }
            }
#endif
            if (a.T >= 1 && a.T <= 8 && a.ID <= 256 && a.IH <= 64) {
                const size_t lds = align16((size_t) a.ID * sizeof(float)) + align16(64u * sizeof(float));
                Q4_LAUNCH((&q4k_glm53_dsa_score_fast_entry<64>), dim3((unsigned) a.n_pools, (unsigned) a.T), dim3(64u),
                          lds, s, a);
                break;
            }
            Q4_LAUNCH((&q4k_glm53_dsa_score_entry<q4k_glm53_nt>),
                      dim3(ceil_u((size_t) a.n_pools, q4k_glm53_nt), (unsigned) a.T), dim3(q4k_glm53_nt), 0, s, a);
            break;
        }
        case q4_glm53_dsa_select: {
            if (a.T <= 0) return;
            if (a.KPOOL <= 0 || a.n_sel <= 0) throw q4::error("glm53_ext: dsa_select invalid KPOOL/n_sel");
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.top_pools > 0 && a.top_pools <= 512) {
                const int64_t n_kv_est = (int64_t) a.n_pools * (int64_t) a.KPOOL;
                if (n_kv_est >= 32768 || a.n_pools >= 8192) {
                    void * const sc_raw = q4g_glm53_scratch(s);
                    if (sc_raw != nullptr) {
                        uint32_t * const sc      = static_cast<uint32_t *>(sc_raw);
                        const size_t     tok_b   = q4a_glm53_dsa_select_mb_tok_u32() * sizeof(uint32_t);
                        const int32_t    max_bat = (int32_t) (kQ4gGlm53ScratchBytes / tok_b);
                        for (int32_t t0 = 0; t0 < a.T; t0 += max_bat) {
                            const int32_t tc = ((a.T - t0) < max_bat) ? (a.T - t0) : max_bat;
                            Q4G_CHECK(Q4G(MemsetAsync)(sc, 0, (size_t) tc * tok_b, s));
                            Q4_LAUNCH((&q4k_glm53_dsa_select_mb_hist_entry<512>),
                                      dim3((unsigned) q4a_glm53_dsa_select_mb_blocks(), (unsigned) tc), dim3(512u), 0,
                                      s, a, t0, sc);
                            Q4_LAUNCH((&q4k_glm53_dsa_select_mb_thresh_entry<512>), dim3((unsigned) tc), dim3(512u), 0,
                                      s, a, t0, sc);
                            Q4_LAUNCH((&q4k_glm53_dsa_select_mb_filter_entry<512>),
                                      dim3((unsigned) q4a_glm53_dsa_select_mb_blocks(), (unsigned) tc), dim3(512u), 0,
                                      s, a, t0, sc);
                            Q4_LAUNCH((&q4k_glm53_dsa_select_mb_finish_entry<512>), dim3((unsigned) tc), dim3(512u), 0,
                                      s, a, t0, sc);
                        }
                        break;
                    }
                }
                Q4_LAUNCH((&q4k_glm53_dsa_select_fast_entry<q4k_glm53_nt>), dim3((unsigned) a.T), dim3(q4k_glm53_nt),
                          q4a_glm53_dsa_select_fast_lds(), s, a);
                break;
            }
#endif
            Q4_LAUNCH((&q4k_glm53_dsa_select_entry<q4k_glm53_nt>), dim3((unsigned) a.T), dim3(q4k_glm53_nt), 0, s, a);
            break;
        }
        case q4_glm53_mla_attn: {
            if (a.T <= 0 || a.H <= 0 || a.KVR <= 0) return;
            if (a.n_sel <= 0 || a.n_sel > 8192) throw q4::error("glm53_ext: mla_attn n_sel out of range 1..8192");
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (a.mode == 1 && a.T >= 1 && a.KVR == 512 && (a.kv_fmt == 0 || a.kv_fmt == 1 || a.kv_fmt == 3) &&
                maya::rdna_h41i::is_rdna_wmma_device()) {
                const unsigned gx     = (unsigned) ((a.H + 15) / 16);
                void * const   sc_raw = (a.T < 16 && a.n_sel > 64) ? q4g_glm53_scratch(s) : nullptr;
                const int32_t  nspl   = q4g_glm53_choose_splits(a, sc_raw);
                if (nspl >= 2) {
                    const size_t  slots  = (size_t) a.T * (size_t) a.H * (size_t) nspl;
                    float * const part_o = static_cast<float *>(sc_raw);
                    float * const part_m = part_o + slots * 512u;
                    float * const part_l = part_m + slots;
                    Q4_LAUNCH((&q4k_glm53_mla_attn_tc_entry<q4k_glm53_nt, true>),
                              dim3(gx, (unsigned) a.T, (unsigned) nspl), dim3(q4k_glm53_nt), q4a_glm53_mla_tc_lds(), s,
                              a, nspl, part_o, part_m, part_l);
                    Q4_LAUNCH((&q4k_glm53_mla_split_reduce_entry<256>), dim3((unsigned) a.H, (unsigned) a.T),
                              dim3(256u), 0, s, a, nspl, part_o, part_m, part_l);
                } else {
                    Q4_LAUNCH((&q4k_glm53_mla_attn_tc_entry<q4k_glm53_nt, false>), dim3(gx, (unsigned) a.T),
                              dim3(q4k_glm53_nt), q4a_glm53_mla_tc_lds(), s, a, 1, nullptr, nullptr, nullptr);
                }
                break;
            }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (a.mode == 1 && a.T >= 1 && a.KVR == 512 && (a.kv_fmt == 0 || a.kv_fmt == 1 || a.kv_fmt == 3) &&
                q4g_glm53_mla_m64_enabled() && q4g_glm53_mla_m64_ready()) {
                const bool     f16acc = q4g_glm53_mla_m64_f16_acc();
                const unsigned gy     = (unsigned) ((a.H + 63) / 64);
                void * const   sc_raw = (a.T < 16 && a.n_sel > 64) ? q4g_glm53_scratch(s) : nullptr;
                const int32_t  nspl   = q4g_glm53_choose_splits(a, sc_raw);
                auto launch_m64       = [&](auto * fn, unsigned gz, int32_t sp_n, float * po, float * pm, float * pl) {
                    Q4_LAUNCH(fn, dim3((unsigned) a.T, gy, gz), dim3(512u), q4k_glm53_mla_m64_lds(), s, a, sp_n, po, pm,
                              pl);
                };
                if (nspl >= 2) {
                    const size_t  slots  = (size_t) a.T * (size_t) a.H * (size_t) nspl;
                    float * const part_o = static_cast<float *>(sc_raw);
                    float * const part_m = part_o + slots * 512u;
                    float * const part_l = part_m + slots;
                    if (a.kv_fmt == 0) {
                        if (f16acc) launch_m64(&q4k_glm53_mla_attn_m64_entry<true, 0, true>, (unsigned) nspl, nspl, part_o, part_m, part_l);
                        else        launch_m64(&q4k_glm53_mla_attn_m64_entry<false, 0, true>, (unsigned) nspl, nspl, part_o, part_m, part_l);
                    } else if (a.kv_fmt == 1) {
                        if (f16acc) launch_m64(&q4k_glm53_mla_attn_m64_entry<true, 1, true>, (unsigned) nspl, nspl, part_o, part_m, part_l);
                        else        launch_m64(&q4k_glm53_mla_attn_m64_entry<false, 1, true>, (unsigned) nspl, nspl, part_o, part_m, part_l);
                    } else {
                        if (f16acc) launch_m64(&q4k_glm53_mla_attn_m64_entry<true, 3, true>, (unsigned) nspl, nspl, part_o, part_m, part_l);
                        else        launch_m64(&q4k_glm53_mla_attn_m64_entry<false, 3, true>, (unsigned) nspl, nspl, part_o, part_m, part_l);
                    }
                    Q4_LAUNCH((&q4k_glm53_mla_split_reduce_entry<256>), dim3((unsigned) a.H, (unsigned) a.T),
                              dim3(256u), 0, s, a, nspl, part_o, part_m, part_l);
                } else {
                    if (a.kv_fmt == 0) {
                        if (f16acc) launch_m64(&q4k_glm53_mla_attn_m64_entry<true, 0, false>, 1u, 1, nullptr, nullptr, nullptr);
                        else        launch_m64(&q4k_glm53_mla_attn_m64_entry<false, 0, false>, 1u, 1, nullptr, nullptr, nullptr);
                    } else if (a.kv_fmt == 1) {
                        if (f16acc) launch_m64(&q4k_glm53_mla_attn_m64_entry<true, 1, false>, 1u, 1, nullptr, nullptr, nullptr);
                        else        launch_m64(&q4k_glm53_mla_attn_m64_entry<false, 1, false>, 1u, 1, nullptr, nullptr, nullptr);
                    } else {
                        if (f16acc) launch_m64(&q4k_glm53_mla_attn_m64_entry<true, 3, false>, 1u, 1, nullptr, nullptr, nullptr);
                        else        launch_m64(&q4k_glm53_mla_attn_m64_entry<false, 3, false>, 1u, 1, nullptr, nullptr, nullptr);
                    }
                }
                break;
            }
            if (a.mode == 1 && a.T >= 1 && a.KVR == 512 && (a.kv_fmt == 0 || a.kv_fmt == 1 || a.kv_fmt == 3) &&
                q4g_glm53_mla_volta_tc_ready()) {
                const unsigned gx     = (unsigned) ((a.H + 31) / 32);
                void * const   sc_raw = (a.T < 16 && a.n_sel > 64) ? q4g_glm53_scratch(s) : nullptr;
                const int32_t  nspl   = q4g_glm53_choose_splits(a, sc_raw);
                if (nspl >= 2) {
                    const size_t  slots  = (size_t) a.T * (size_t) a.H * (size_t) nspl;
                    float * const part_o = static_cast<float *>(sc_raw);
                    float * const part_m = part_o + slots * 512u;
                    float * const part_l = part_m + slots;
                    Q4_LAUNCH((&q4k_glm53_mla_attn_volta_tc_entry<q4k_glm53_nt, true>),
                              dim3(gx, (unsigned) a.T, (unsigned) nspl), dim3(q4k_glm53_nt),
                              q4a_glm53_mla_volta_tc_lds(), s, a, nspl, part_o, part_m, part_l);
                    Q4_LAUNCH((&q4k_glm53_mla_split_reduce_entry<256>), dim3((unsigned) a.H, (unsigned) a.T),
                              dim3(256u), 0, s, a, nspl, part_o, part_m, part_l);
                } else {
                    Q4_LAUNCH((&q4k_glm53_mla_attn_volta_tc_entry<q4k_glm53_nt, false>), dim3(gx, (unsigned) a.T),
                              dim3(q4k_glm53_nt), q4a_glm53_mla_volta_tc_lds(), s, a, 1, nullptr, nullptr, nullptr);
                }
                break;
            }
#endif
            const size_t lds = (a.KVR == 512 && a.n_sel <= 2560)
                                   ? (align16((size_t) Q4_RED_FLOATS(q4k_glm53_head_nt) * sizeof(float)) +
                                      align16(512u * sizeof(float)) +
                                      align16((size_t) a.n_sel * sizeof(int32_t)) +
                                      align16((size_t) a.n_sel * sizeof(float)) +
                                      align16(4u * sizeof(int32_t)))
                                   : align16((size_t) a.n_sel * sizeof(float));
            Q4_LAUNCH((&q4k_glm53_mla_attn_entry<q4k_glm53_head_nt>), dim3((unsigned) a.H, (unsigned) a.T),
                      dim3(q4k_glm53_head_nt), lds, s, a);
            break;
        }
        case q4_glm53_swiglu_clamp: {
            const size_t total = (size_t) a.T * (size_t) a.E;
            if (total == 0u) return;
            Q4_LAUNCH((&q4k_glm53_swiglu_clamp_entry<q4k_glm53_nt>), dim3(ceil_u(total, q4k_glm53_nt)),
                      dim3(q4k_glm53_nt), 0, s, a);
            break;
        }
        case q4_glm53_moe_route: {
            if (a.T <= 0 || a.n_expert <= 0) return;
            const int32_t K = (a.top_k < a.n_expert) ? a.top_k : a.n_expert;
            if (K <= 0 || K > 256) throw q4::error("glm53_ext: moe_route top_k out of range 1..256");
            const size_t lds = 2u * align16((size_t) q4k_glm53_nt * sizeof(float)) +
                               align16((size_t) q4k_glm53_nt * sizeof(int32_t)) +
                               align16((size_t) K * sizeof(int32_t)) + align16((size_t) K * sizeof(float));
            Q4_LAUNCH((&q4k_glm53_moe_route_entry<q4k_glm53_nt>), dim3((unsigned) a.T), dim3(q4k_glm53_nt), lds, s, a);
            break;
        }
        case q4_glm53_moe_accum_add: {
            const size_t total = (size_t) a.T * (size_t) a.E;
            if (total == 0u) return;
            Q4_LAUNCH((&q4k_glm53_moe_accum_add_entry<q4k_glm53_nt>), dim3(ceil_u(total, q4k_glm53_nt)),
                      dim3(q4k_glm53_nt), 0, s, a);
            break;
        }
        case q4_glm53_moe_gu_clamp: {
            const bool fused = (a.w_u.data == nullptr && a.w_u.experts == nullptr);
            if (a.T <= 0 || a.top_k <= 0 || a.n_expert <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 ||
                (!fused && a.w_g.type != a.w_u.type) || (fused && (a.w_g.n_out & 1) != 0) ||
                !a.x || !a.sel_idx || !a.out) {
                throw q4::error("glm53_ext: moe_gu_clamp invalid args");
            }
            const int32_t n_in  = a.w_g.n_in;
            const int32_t n_out = fused ? (a.w_g.n_out >> 1) : a.w_g.n_out;
            // High-occupancy zero-weight-LDS 32-row/CTA IQ2_XXS fused gate+up+clamp path (bit-exact with baseline).
            if (a.mode == 1 && a.w_g.type == q4::T_IQ2_XXS && (n_in & 255) == 0 && n_in <= 8192 &&
                a.w_g.row_bytes > 0u && ((a.w_g.row_bytes & 1u) == 0u) &&
                (fused || ((a.w_u.row_bytes & 1u) == 0u))) {
                const size_t nb   = (size_t) (n_in >> 5);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                const size_t qlds = align16(nb * 8u * sizeof(int)) + align16(nb * sizeof(float));
#else
                const size_t qlds = align16(nb * 16u * sizeof(int)) + align16(nb * sizeof(float));
#endif
                Q4_LAUNCH((&q4k_glm53_moe_gu_clamp_iq2xxs_entry<q4k_glm53_nt>),
                          dim3(ceil_u((size_t) n_out, 32u), (unsigned) a.top_k, (unsigned) a.T), dim3(q4k_glm53_nt),
                          qlds, s, a);
                break;
            }
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.mode == 1 && (n_in & 31) == 0 && n_in <= 8192) {
                void (*kf)(const q4a_glm53) = nullptr;
                const bool k256             = ((n_in & 255) == 0);
                const bool nb128            = (n_in <= 4096);
#define Q4GLM_GU_FAST_PICK(T)                                                                               \
    (nb128 ? &q4k_glm53_moe_gu_clamp_fast_entry<q4k_glm53_nt, q4::T_##T, 128>                               \
           : &q4k_glm53_moe_gu_clamp_fast_entry<q4k_glm53_nt, q4::T_##T, 256>)
                switch (a.w_g.type) {
                    case q4::T_Q4_0:    kf = Q4GLM_GU_FAST_PICK(Q4_0); break;
                    case q4::T_Q4_K:    if (k256) kf = Q4GLM_GU_FAST_PICK(Q4_K); break;
                    case q4::T_Q6_K:    if (k256) kf = Q4GLM_GU_FAST_PICK(Q6_K); break;
                    case q4::T_Q8_0:    kf = Q4GLM_GU_FAST_PICK(Q8_0); break;
                    case q4::T_IQ1_S:   if (k256) kf = Q4GLM_GU_FAST_PICK(IQ1_S); break;
                    case q4::T_IQ2_XXS: if (k256) kf = Q4GLM_GU_FAST_PICK(IQ2_XXS); break;
                    case q4::T_IQ2_S:   if (k256) kf = Q4GLM_GU_FAST_PICK(IQ2_S); break;
                    case q4::T_IQ3_XXS: if (k256) kf = Q4GLM_GU_FAST_PICK(IQ3_XXS); break;
                    case q4::T_IQ3_S:   if (k256) kf = Q4GLM_GU_FAST_PICK(IQ3_S); break;
                    default: break;
                }
#undef Q4GLM_GU_FAST_PICK
                if (kf != nullptr) {
                    Q4_LAUNCH(kf, dim3(ceil_u((size_t) n_out, 32u), (unsigned) a.top_k, (unsigned) a.T),
                              dim3(q4k_glm53_nt), 0, s, a);
                    break;
                }
            }
#endif
            void (*k)(const q4a_glm53) = nullptr;
            bool use_q8p2 = false;
            switch (a.w_g.type) {
#define Q4GLM_GU_CASE(T)                                                                         \
    case q4::T_##T:                                                                              \
        k        = &q4k_glm53_moe_gu_clamp_entry<q4k_glm53_nt, q4::T_##T>;                       \
        use_q8p2 = (a.mode == 1) && q4fq<q4::T_##T>::ok && ((n_in & 31) == 0) && (n_in <= 8192); \
        break;
                Q4_WTYPES(Q4GLM_GU_CASE)
#undef Q4GLM_GU_CASE
                default:
                    throw q4::error("glm53_ext: moe_gu_clamp unsupported weight type " + std::to_string(a.w_g.type));
            }
            size_t lds = 0u;
            if (use_q8p2) {
                const size_t nb = (size_t) (n_in >> 5);
                lds             = align16(nb * 16u * sizeof(int)) + 2u * align16(nb * sizeof(float));
            } else if (n_in <= 8192) {
                lds = align16((size_t) n_in * sizeof(float));
            }
            Q4_LAUNCH(k, dim3(ceil_u((size_t) n_out, 16u), (unsigned) a.top_k, (unsigned) a.T), dim3(q4k_glm53_nt),
                      lds, s, a);
            break;
        }
        case q4_glm53_moe_proj: {
            if (a.T <= 0 || a.top_k <= 0 || a.n_expert <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 ||
                !a.x || !a.sel_idx || !a.out) {
                throw q4::error("glm53_ext: moe_proj invalid args");
            }
            const int32_t n_in = a.w_g.n_in;
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.mode == 1 && (n_in & 31) == 0 && n_in <= 8192) {
                const int32_t nb = n_in >> 5;
                if (a.w_g.type == q4::T_Q8_0 && (nb & 31) == 16) {
                    Q4_LAUNCH((&q4k_glm53_moe_proj_q8_lpr16_entry<q4k_glm53_nt>),
                              dim3(ceil_u((size_t) a.w_g.n_out, 16u), (unsigned) a.top_k, (unsigned) a.T),
                              dim3(q4k_glm53_nt), 0, s, a);
                    break;
                }
                if (a.w_g.type == q4::T_Q4_0 && nb <= 16) {
                    if (nb <= 4) {
                        Q4_LAUNCH((&q4k_glm53_q40_lpr_entry<q4k_glm53_nt, 8, false>),
                                  dim3(ceil_u((size_t) a.w_g.n_out, 64u), (unsigned) a.top_k, (unsigned) a.T),
                                  dim3(q4k_glm53_nt), 0, s, a);
                    } else if (nb <= 8) {
                        Q4_LAUNCH((&q4k_glm53_q40_lpr_entry<q4k_glm53_nt, 4, false>),
                                  dim3(ceil_u((size_t) a.w_g.n_out, 32u), (unsigned) a.top_k, (unsigned) a.T),
                                  dim3(q4k_glm53_nt), 0, s, a);
                    } else {
                        Q4_LAUNCH((&q4k_glm53_q40_lpr_entry<q4k_glm53_nt, 2, false>),
                                  dim3(ceil_u((size_t) a.w_g.n_out, 16u), (unsigned) a.top_k, (unsigned) a.T),
                                  dim3(q4k_glm53_nt), 0, s, a);
                    }
                    break;
                }
                void (*kf)(const q4a_glm53) = nullptr;
                const bool k256             = ((n_in & 255) == 0);
                switch (a.w_g.type) {
                    case q4::T_Q4_0:    kf = &q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_Q4_0>; break;
                    case q4::T_Q4_K:    if (k256) kf = &q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_Q4_K>; break;
                    case q4::T_Q6_K:    if (k256) kf = &q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_Q6_K>; break;
                    case q4::T_Q8_0:    kf = &q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_Q8_0>; break;
                    case q4::T_IQ1_S:   if (k256) kf = &q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_IQ1_S>; break;
                    case q4::T_IQ2_XXS: if (k256) kf = &q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_IQ2_XXS>; break;
                    case q4::T_IQ2_S:   if (k256) kf = &q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_IQ2_S>; break;
                    case q4::T_IQ3_XXS: if (k256) kf = &q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_IQ3_XXS>; break;
                    case q4::T_IQ3_S:   if (k256) kf = &q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_IQ3_S>; break;
                    default: break;
                }
                if (kf != nullptr) {
                    Q4_LAUNCH(kf, dim3(ceil_u((size_t) a.w_g.n_out, 32u), (unsigned) a.top_k, (unsigned) a.T),
                              dim3(q4k_glm53_nt), 0, s, a);
                    break;
                }
            }
#endif
            void (*k)(const q4a_glm53) = nullptr;
            switch (a.w_g.type) {
#define Q4GLM_PR_CASE(T) case q4::T_##T: k = &q4k_glm53_moe_proj_entry<q4k_glm53_nt, q4::T_##T>; break;
                Q4_WTYPES(Q4GLM_PR_CASE)
#undef Q4GLM_PR_CASE
                default:
                    throw q4::error("glm53_ext: moe_proj unsupported weight type " + std::to_string(a.w_g.type));
            }
            size_t lds = 0u;
            if (n_in <= 8192) {
                const size_t fp32_lds = align16((size_t) n_in * sizeof(float));
                const size_t nb       = (size_t) (n_in >> 5);
                const size_t q8p2_lds = align16(nb * 16u * sizeof(int)) + 2u * align16(nb * sizeof(float));
                lds                   = (fp32_lds > q8p2_lds) ? fp32_lds : q8p2_lds;
            }
            Q4_LAUNCH(k, dim3(ceil_u((size_t) a.w_g.n_out, 16u), (unsigned) a.top_k, (unsigned) a.T),
                      dim3(q4k_glm53_nt), lds, s, a);
            break;
        }
        case q4_glm53_head_mm: {
            if (a.T <= 0 || a.H <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 || a.ldx_h < a.w_g.n_in ||
                a.ldy_h < a.w_g.n_out || !a.w_g.data || !a.x || !a.out) {
                throw q4::error("glm53_ext: head_mm invalid args");
            }
            const int32_t n_in = a.w_g.n_in;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (a.mode == 1 && a.T >= 16) {
                const auto hints      = maya::rdna_h41i::get_launch_hints(reinterpret_cast<const void *>(s));
                const bool allow_wmma = (hints.stream == reinterpret_cast<const void *>(s))
                                            ? (hints.fast && hints.prompt_fast)
                                            : true;
                q4a_hy4 ha{};
                ha.T     = a.T;
                ha.H     = a.H;
                ha.mode  = a.mode;
                ha.ldx_h = a.ldx_h;
                ha.ldy_h = a.ldy_h;
                ha.x     = a.x;
                ha.out   = a.out;
                ha.w_g   = a.w_g;
                if (allow_wmma && maya::rdna_h41i::try_hy4_head_mm_wmma_rdna(reinterpret_cast<void *>(s), ha, true)) {
                    break;
                }
            }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (a.mode == 1 && a.w_g.type == q4::T_Q4_K && a.T >= 4 && a.T <= 8 && (n_in & 255) == 0 && n_in <= 4096) {
                const int    wk   = (n_in <= 1024) ? 4 : 8;
                const size_t mlds = q4a_glm53_head_mm_q4k_mma_lds(n_in, wk);
                static q4g_cuda_cap_cache glm53_q4k_mma_cap4, glm53_q4k_mma_cap8;
                if (wk == 4 && glm53_q4k_mma_cap4.query(&q4k_glm53_head_mm_q4k_mma_entry<4>, 80, mlds,
                                                        q4g_peer_context_generation())) {
                    Q4_LAUNCH((&q4k_glm53_head_mm_q4k_mma_entry<4>),
                              dim3(ceil_u((size_t) a.w_g.n_out, 16u), (unsigned) a.H), dim3(128u), mlds, s, a);
                    break;
                }
                if (wk == 8 && glm53_q4k_mma_cap8.query(&q4k_glm53_head_mm_q4k_mma_entry<8>, 80, mlds,
                                                        q4g_peer_context_generation())) {
                    Q4_LAUNCH((&q4k_glm53_head_mm_q4k_mma_entry<8>),
                              dim3(ceil_u((size_t) a.w_g.n_out, 16u), (unsigned) a.H), dim3(256u), mlds, s, a);
                    break;
                }
            }
#endif
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.mode == 1 && (n_in & 31) == 0 && n_in <= 2048) {
                if (a.w_g.type == q4::T_Q4_0 && a.T < 8 && n_in <= 512) {
                    const int32_t nb = n_in >> 5;
                    if (nb <= 4) {
                        Q4_LAUNCH((&q4k_glm53_q40_lpr_entry<q4k_glm53_nt, 8, true>),
                                  dim3(ceil_u((size_t) a.w_g.n_out, 64u), (unsigned) a.H, (unsigned) a.T),
                                  dim3(q4k_glm53_nt), 0, s, a);
                    } else if (nb <= 8) {
                        Q4_LAUNCH((&q4k_glm53_q40_lpr_entry<q4k_glm53_nt, 4, true>),
                                  dim3(ceil_u((size_t) a.w_g.n_out, 32u), (unsigned) a.H, (unsigned) a.T),
                                  dim3(q4k_glm53_nt), 0, s, a);
                    } else {
                        Q4_LAUNCH((&q4k_glm53_q40_lpr_entry<q4k_glm53_nt, 2, true>),
                                  dim3(ceil_u((size_t) a.w_g.n_out, 16u), (unsigned) a.H, (unsigned) a.T),
                                  dim3(q4k_glm53_nt), 0, s, a);
                    }
                    break;
                }
                if (a.T >= 8 && n_in <= 512) {
                    void (*kp)(const q4a_glm53) = nullptr;
                    switch (a.w_g.type) {
                        case q4::T_Q4_0: kp = &q4k_glm53_head_mm_prefill_entry<q4k_glm53_nt, q4::T_Q4_0, 8>; break;
                        case q4::T_Q4_K: kp = &q4k_glm53_head_mm_prefill_entry<q4k_glm53_nt, q4::T_Q4_K, 8>; break;
                        case q4::T_Q6_K: kp = &q4k_glm53_head_mm_prefill_entry<q4k_glm53_nt, q4::T_Q6_K, 8>; break;
                        case q4::T_Q8_0: kp = &q4k_glm53_head_mm_prefill_entry<q4k_glm53_nt, q4::T_Q8_0, 8>; break;
                        default: break;
                    }
                    if (kp != nullptr) {
                        Q4_LAUNCH(kp, dim3(ceil_u((size_t) a.w_g.n_out, 32u), (unsigned) a.H, (unsigned) ((a.T + 7) / 8)),
                                  dim3(q4k_glm53_nt), 0, s, a);
                        break;
                    }
                }
                void (*kf)(const q4a_glm53) = nullptr;
                switch (a.w_g.type) {
                    case q4::T_Q4_0: kf = &q4k_glm53_head_mm_fast_entry<q4k_glm53_nt, q4::T_Q4_0>; break;
                    case q4::T_Q4_K: kf = &q4k_glm53_head_mm_fast_entry<q4k_glm53_nt, q4::T_Q4_K>; break;
                    case q4::T_Q6_K: kf = &q4k_glm53_head_mm_fast_entry<q4k_glm53_nt, q4::T_Q6_K>; break;
                    case q4::T_Q8_0: kf = &q4k_glm53_head_mm_fast_entry<q4k_glm53_nt, q4::T_Q8_0>; break;
                    default: break;
                }
                if (kf != nullptr) {
                    Q4_LAUNCH(kf, dim3(ceil_u((size_t) a.w_g.n_out, 32u), (unsigned) a.H, (unsigned) a.T),
                              dim3(q4k_glm53_nt), 0, s, a);
                    break;
                }
            }
#endif
            void (*k)(const q4a_glm53) = nullptr;
            switch (a.w_g.type) {
#define Q4GLM_HM_CASE(T) case q4::T_##T: k = &q4k_glm53_head_mm_entry<q4k_glm53_nt, q4::T_##T>; break;
                Q4_WTYPES(Q4GLM_HM_CASE)
#undef Q4GLM_HM_CASE
                default:
                    throw q4::error("glm53_ext: head_mm unsupported weight type " + std::to_string(a.w_g.type));
            }
            size_t lds = 0u;
            if (n_in <= 8192) {
                const size_t fp32_lds = align16((size_t) n_in * sizeof(float));
                const size_t nb       = (size_t) (n_in >> 5);
                const size_t q8p2_lds = align16(nb * 16u * sizeof(int)) + 2u * align16(nb * sizeof(float));
                lds                   = (fp32_lds > q8p2_lds) ? fp32_lds : q8p2_lds;
            }
            Q4_LAUNCH(k, dim3(ceil_u((size_t) a.w_g.n_out, 16u), (unsigned) a.H, (unsigned) a.T), dim3(q4k_glm53_nt),
                      lds, s, a);
            break;
        }
        default:
            throw q4::error("glm53_ext: unknown op " + std::to_string(a.op));
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_glm53_check() {
    q4g_check_kernel(&q4k_glm53_hc_init_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_hc_init<256>");
    q4g_check_kernel(&q4k_glm53_hc_joint_rms_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_hc_joint_rms<256>");
    q4g_check_kernel(&q4k_glm53_hc_pre_mix_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_hc_pre_mix<256>");
    q4g_check_kernel(&q4k_glm53_hc_post_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_hc_post<256>");
    q4g_check_kernel(&q4k_glm53_hc_post_joint_rms_entry<q4k_glm53_nt>, q4k_glm53_nt,
                     "q4k_glm53_hc_post_joint_rms<256>");
    q4g_check_kernel(&q4k_glm53_hc_mean_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_hc_mean<256>");
    q4g_check_kernel(&q4k_glm53_rms_norm_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_rms_norm<256>");
    q4g_check_kernel(&q4k_glm53_layer_norm_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_layer_norm<256>");
    q4g_check_kernel(&q4k_glm53_kda_conv_silu_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_kda_conv_silu<256>");
    q4g_check_kernel(&q4k_glm53_kda_conv3_l2_entry<q4k_glm53_head_nt>, q4k_glm53_head_nt,
                     "q4k_glm53_kda_conv3_l2<128>");
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_glm53_kda_conv3_l2_pf_entry<q4k_glm53_head_nt, 1>, q4k_glm53_head_nt,
                     "q4k_glm53_kda_conv3_l2_pf<128,1>");
#else
    q4g_check_kernel(&q4k_glm53_kda_conv3_l2_pf_entry<q4k_glm53_head_nt, 16>, q4k_glm53_head_nt,
                     "q4k_glm53_kda_conv3_l2_pf<128,16>");
#endif
    q4g_check_kernel(&q4k_glm53_kda_conv3_ring_tail_entry<q4k_glm53_nt>, q4k_glm53_nt,
                     "q4k_glm53_kda_conv3_ring_tail<256>");
    q4g_check_kernel(&q4k_glm53_kda_l2_heads_entry<q4k_glm53_head_nt>, q4k_glm53_head_nt,
                     "q4k_glm53_kda_l2_heads<128>");
    q4g_check_kernel(&q4k_glm53_kda_gate_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_kda_gate<256>");
    q4g_check_kernel(&q4k_glm53_kda_recurrence_entry<q4k_glm53_head_nt>, q4k_glm53_head_nt,
                     "q4k_glm53_kda_recurrence<128>");
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_glm53_kda_recurrence_wy_chunk_entry<q4k_glm53_kda_wy_nt, 128, q4k_glm53_kda_wy_bv,
                                                              q4k_glm53_kda_wy_bc>,
                     q4k_glm53_kda_wy_nt, "q4k_glm53_kda_recurrence_wy_chunk<256,128,16,8>");
    q4g_check_kernel(&q4k_glm53_kda_recurrence_wy_chunk_entry<q4k_glm53_kda_wy_nt, 64, q4k_glm53_kda_wy_bv,
                                                              q4k_glm53_kda_wy_bc>,
                     q4k_glm53_kda_wy_nt, "q4k_glm53_kda_recurrence_wy_chunk<256,64,16,8>");
#endif
    q4g_check_kernel(&q4k_glm53_kda_out_gate_entry<q4k_glm53_head_nt>, q4k_glm53_head_nt,
                     "q4k_glm53_kda_out_gate<128>");
    q4g_check_kernel(&q4k_glm53_dsa_cache_append_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_dsa_cache_append<256>");
    q4g_check_kernel(&q4k_glm53_dsa_lat_quant_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_dsa_lat_quant<256>");
    q4g_check_kernel(&q4k_glm53_dsa_ik_quant_entry<64>, 64, "q4k_glm53_dsa_ik_quant<64>");
    q4g_check_kernel(&q4k_glm53_dsa_pool_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_dsa_pool<256>");
    q4g_check_kernel(&q4k_glm53_dsa_pool_i8_entry<64>, 64, "q4k_glm53_dsa_pool_i8<64>");
    q4g_check_kernel(&q4k_glm53_idx_dequant_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_idx_dequant<256>");
    q4g_check_kernel(&q4k_glm53_dsa_score_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_dsa_score<256>");
    q4g_check_kernel(&q4k_glm53_dsa_select_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_dsa_select<256>");
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_glm53_dsa_score_wmma_entry<256>, 256, "q4k_glm53_dsa_score_wmma<256>");
    q4g_check_kernel(&q4k_glm53_dsa_select_fast_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_dsa_select_fast<256>");
    q4g_check_kernel(&q4k_glm53_dsa_select_mb_hist_entry<512>, 512, "q4k_glm53_dsa_select_mb_hist<512>");
    q4g_check_kernel(&q4k_glm53_dsa_select_mb_thresh_entry<512>, 512, "q4k_glm53_dsa_select_mb_thresh<512>");
    q4g_check_kernel(&q4k_glm53_dsa_select_mb_filter_entry<512>, 512, "q4k_glm53_dsa_select_mb_filter<512>");
    q4g_check_kernel(&q4k_glm53_dsa_select_mb_finish_entry<512>, 512, "q4k_glm53_dsa_select_mb_finish<512>");
    q4g_check_kernel(&q4k_glm53_mla_split_reduce_entry<256>, 256, "q4k_glm53_mla_split_reduce<256>");
    q4g_check_kernel(&q4k_glm53_moe_proj_q8_lpr16_entry<q4k_glm53_nt>, q4k_glm53_nt,
                     "q4k_glm53_moe_proj_q8_lpr16<256>");
    q4g_check_kernel(&q4k_glm53_q40_lpr_entry<q4k_glm53_nt, 8, false>, q4k_glm53_nt, "q4k_glm53_q40_lpr<256,8,0>");
    q4g_check_kernel(&q4k_glm53_q40_lpr_entry<q4k_glm53_nt, 4, false>, q4k_glm53_nt, "q4k_glm53_q40_lpr<256,4,0>");
    q4g_check_kernel(&q4k_glm53_q40_lpr_entry<q4k_glm53_nt, 2, false>, q4k_glm53_nt, "q4k_glm53_q40_lpr<256,2,0>");
    q4g_check_kernel(&q4k_glm53_q40_lpr_entry<q4k_glm53_nt, 8, true>, q4k_glm53_nt, "q4k_glm53_q40_lpr<256,8,1>");
    q4g_check_kernel(&q4k_glm53_q40_lpr_entry<q4k_glm53_nt, 4, true>, q4k_glm53_nt, "q4k_glm53_q40_lpr<256,4,1>");
    q4g_check_kernel(&q4k_glm53_q40_lpr_entry<q4k_glm53_nt, 2, true>, q4k_glm53_nt, "q4k_glm53_q40_lpr<256,2,1>");
#define Q4GLM_CHK_GU_FAST(T)                                                                                \
    q4g_check_kernel(&q4k_glm53_moe_gu_clamp_fast_entry<q4k_glm53_nt, q4::T_##T, 128>, q4k_glm53_nt,        \
                     "q4k_glm53_moe_gu_clamp_fast<256," #T ",128>");                                        \
    q4g_check_kernel(&q4k_glm53_moe_gu_clamp_fast_entry<q4k_glm53_nt, q4::T_##T, 256>, q4k_glm53_nt,        \
                     "q4k_glm53_moe_gu_clamp_fast<256," #T ",256>");
    Q4GLM_CHK_GU_FAST(Q4_0)
    Q4GLM_CHK_GU_FAST(Q4_K)
    Q4GLM_CHK_GU_FAST(Q6_K)
    Q4GLM_CHK_GU_FAST(Q8_0)
    Q4GLM_CHK_GU_FAST(IQ1_S)
    Q4GLM_CHK_GU_FAST(IQ2_XXS)
    Q4GLM_CHK_GU_FAST(IQ2_S)
    Q4GLM_CHK_GU_FAST(IQ3_XXS)
    Q4GLM_CHK_GU_FAST(IQ3_S)
#undef Q4GLM_CHK_GU_FAST
    q4g_check_kernel(&q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_Q4_0>, q4k_glm53_nt,
                     "q4k_glm53_moe_proj_fast<256,Q4_0>");
    q4g_check_kernel(&q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_Q4_K>, q4k_glm53_nt,
                     "q4k_glm53_moe_proj_fast<256,Q4_K>");
    q4g_check_kernel(&q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_Q6_K>, q4k_glm53_nt,
                     "q4k_glm53_moe_proj_fast<256,Q6_K>");
    q4g_check_kernel(&q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_Q8_0>, q4k_glm53_nt,
                     "q4k_glm53_moe_proj_fast<256,Q8_0>");
    q4g_check_kernel(&q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_IQ1_S>, q4k_glm53_nt,
                     "q4k_glm53_moe_proj_fast<256,IQ1_S>");
    q4g_check_kernel(&q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_IQ2_XXS>, q4k_glm53_nt,
                     "q4k_glm53_moe_proj_fast<256,IQ2_XXS>");
    q4g_check_kernel(&q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_IQ2_S>, q4k_glm53_nt,
                     "q4k_glm53_moe_proj_fast<256,IQ2_S>");
    q4g_check_kernel(&q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_IQ3_XXS>, q4k_glm53_nt,
                     "q4k_glm53_moe_proj_fast<256,IQ3_XXS>");
    q4g_check_kernel(&q4k_glm53_moe_proj_fast_entry<q4k_glm53_nt, q4::T_IQ3_S>, q4k_glm53_nt,
                     "q4k_glm53_moe_proj_fast<256,IQ3_S>");
    q4g_check_kernel(&q4k_glm53_head_mm_fast_entry<q4k_glm53_nt, q4::T_Q4_0>, q4k_glm53_nt,
                     "q4k_glm53_head_mm_fast<256,Q4_0>");
    q4g_check_kernel(&q4k_glm53_head_mm_fast_entry<q4k_glm53_nt, q4::T_Q4_K>, q4k_glm53_nt,
                     "q4k_glm53_head_mm_fast<256,Q4_K>");
    q4g_check_kernel(&q4k_glm53_head_mm_fast_entry<q4k_glm53_nt, q4::T_Q6_K>, q4k_glm53_nt,
                     "q4k_glm53_head_mm_fast<256,Q6_K>");
    q4g_check_kernel(&q4k_glm53_head_mm_fast_entry<q4k_glm53_nt, q4::T_Q8_0>, q4k_glm53_nt,
                     "q4k_glm53_head_mm_fast<256,Q8_0>");
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_glm53_mla_attn_volta_tc_entry<q4k_glm53_nt, false>, q4k_glm53_nt,
                     "q4k_glm53_mla_attn_volta_tc<256,0>");
    q4g_check_kernel(&q4k_glm53_mla_attn_volta_tc_entry<q4k_glm53_nt, true>, q4k_glm53_nt,
                     "q4k_glm53_mla_attn_volta_tc<256,1>");
    q4g_check_kernel(&q4k_glm53_head_mm_q4k_mma_entry<4>, 128, "q4k_glm53_head_mm_q4k_mma<4>");
    q4g_check_kernel(&q4k_glm53_head_mm_q4k_mma_entry<8>, 256, "q4k_glm53_head_mm_q4k_mma<8>");
#endif
    q4g_check_kernel(&q4k_glm53_mla_attn_entry<q4k_glm53_head_nt>, q4k_glm53_head_nt, "q4k_glm53_mla_attn<128>");
    q4g_check_kernel(&q4k_glm53_swiglu_clamp_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_swiglu_clamp<256>");
    q4g_check_kernel(&q4k_glm53_moe_route_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_moe_route<256>");
    q4g_check_kernel(&q4k_glm53_moe_accum_add_entry<q4k_glm53_nt>, q4k_glm53_nt, "q4k_glm53_moe_accum_add<256>");
}

// ================================================================================================================
// Wave W6 DeepSeek-V4.1-Flash production GPU operators (q4k_ds4.h)
// ================================================================================================================

template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_hc_init_entry(const q4a_ds4 a) {
    q4k_ds4_hc_init_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_engram_gate_entry(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_engram_gate_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_engram_decode_entry(const q4a_ds4 a) {
    q4k_ds4_engram_decode_body<NT>(q4_item(), nullptr, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_gather_rows_entry(const q4a_ds4 a) {
    q4k_ds4_gather_rows_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_scatter_add_rows_entry(const q4a_ds4 a) {
    q4k_ds4_scatter_add_rows_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_hc_mix_split_entry(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_hc_mix_split_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_hc_pre_norm_entry(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_hc_pre_norm_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_hc_post_entry(const q4a_ds4 a) {
    q4k_ds4_hc_post_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_finish_vec_entry(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_finish_vec_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_win_ring_sync_entry(const q4a_ds4 a) {
    q4k_ds4_win_ring_sync_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_compress_entry(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_compress_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_index_score_entry(const q4a_ds4 a) {
    q4k_ds4_index_score_body<NT>(q4_item(), a);
}
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_index_score_fast_entry(const q4a_ds4 a) {
    q4k_ds4_index_score_fast_body<NT>(q4_item(), a);
}
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT, 1) q4k_ds4_index_score_mma_s8_entry(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_index_score_mma_s8_body<NT>(q4_item(), lds, a);
}
#endif
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_cand_blocks_entry(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_cand_blocks_body<NT>(q4_item(), lds, a);
}
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_cand_blocks_fast_entry(const q4a_ds4 a) {
    q4k_ds4_cand_blocks_fast_body<NT>(q4_item(), a);
}
#endif
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_index_topk_entry(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_index_topk_body<NT>(q4_item(), lds, a);
}
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_index_topk_fast_entry(const q4a_ds4 a) {
    q4k_ds4_index_topk_fast_body<NT>(q4_item(), a);
}
#endif
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_sparse_attn_entry(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_sparse_attn_body<NT>(q4_item(), lds, a);
}
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
#if defined(Q4_GPU_HIP)
template <int NT, int D_FIXED> __global__ void __launch_bounds__(NT, 2) q4k_ds4_sparse_attn_tc_entry(const q4a_ds4 a) {
#else
template <int NT, int D_FIXED> __global__ void Q4_LAUNCH_BOUNDS(NT, 1) q4k_ds4_sparse_attn_tc_entry(const q4a_ds4 a) {
#endif
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_sparse_attn_tc_body<NT, D_FIXED>(q4_item(), lds, a);
}
#if defined(Q4_GPU_HIP)
template <int NT, int D_FIXED>
__global__ void __launch_bounds__(NT, 1) q4k_ds4_sparse_attn_tc_g4_entry(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_sparse_attn_tc_g4_body<NT, D_FIXED>(q4_item(), lds, a);
}
#endif
#endif
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_moe_route_entry(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_moe_route_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_swiglu_clamp_entry(const q4a_ds4 a) {
    q4k_ds4_swiglu_clamp_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_accum_add_entry(const q4a_ds4 a) {
    q4k_ds4_accum_add_body<NT>(q4_item(), a);
}
template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ds4_moe_gu_clamp_entry(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_moe_gu_clamp_body<NT, TYPE>(q4_item(), lds, a);
}
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT, uint32_t TYPE, int MAX_NB = 256>
__global__ void Q4_CUDA_LB(NT, MAX_NB == 160 ? 3 : 2) q4k_ds4_moe_gu_clamp_fast_entry(const q4a_ds4 a) {
    q4k_ds4_moe_gu_clamp_fast_body<NT, TYPE, MAX_NB>(q4_item(), a);
}
#endif
template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ds4_moe_proj_entry(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_moe_proj_body<NT, TYPE>(q4_item(), lds, a);
}
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT, uint32_t TYPE> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_moe_proj_fast_entry(const q4a_ds4 a) {
    q4k_ds4_moe_proj_fast_body<NT, TYPE>(q4_item(), a);
}
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_moe_proj_q8_lpr16_entry(const q4a_ds4 a) {
    q4k_ds4_moe_proj_q8_lpr16_body<NT>(q4_item(), a);
}
template <int NT, int R> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_moe_proj_q40_lpr_entry(const q4a_ds4 a) {
    q4k_ds4_moe_proj_q40_lpr_body<NT, R>(q4_item(), a);
}
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
template <int WK> __global__ void Q4_LAUNCH_BOUNDS(WK * 32) q4k_ds4_moe_proj_q4k_mma_entry(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_moe_proj_q4k_mma_body<WK>(q4_item(), lds, a);
}
#endif
template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ds4_moe_down_entry(const q4a_ds4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ds4_moe_down_body<NT, TYPE>(q4_item(), lds, a);
}
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT, uint32_t TYPE> __global__ void Q4_CUDA_LB(NT, 2) q4k_ds4_moe_down_fast_entry(const q4a_ds4 a) {
    q4k_ds4_moe_down_fast_body<NT, TYPE>(q4_item(), a);
}
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ds4_quant_q8p1_rows_entry(const float * x_base, int32_t n_in, int32_t n_slots,
                                                                   float * q_buf, uint64_t q_row_f) {
    q4k_ds4_quant_q8p1_rows_body<NT>(q4_item(), x_base, n_in, n_slots, q_buf, q_row_f);
}
template <int NT, uint32_t TYPE>
__global__ void Q4_CUDA_LB(NT, 4) q4k_ds4_moe_down_part_entry(const q4a_ds4 a, int32_t t0, int32_t tc,
                                                              const float * q_buf, uint64_t q_row_f, float * p_buf) {
    q4k_ds4_moe_down_part_body<NT, TYPE>(q4_item(), a, t0, tc, q_buf, q_row_f, p_buf);
}
template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ds4_moe_down_reduce_entry(const q4a_ds4 a, int32_t t0, int32_t tc,
                                                                   const float * p_buf) {
    q4k_ds4_moe_down_reduce_body<NT>(q4_item(), a, t0, tc, p_buf);
}
#endif

namespace {
inline bool ds4_checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (a != 0ull && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

inline bool ds4_spans_overlap_or_wrap(const void * a, uint64_t a_bytes, const void * b, uint64_t b_bytes) noexcept {
    if (a == nullptr || b == nullptr || a_bytes == 0ull || b_bytes == 0ull) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    if (a_bytes > static_cast<uint64_t>(UINTPTR_MAX - a0) ||
        b_bytes > static_cast<uint64_t>(UINTPTR_MAX - b0)) {
        return true;
    }
    const uintptr_t a1 = a0 + static_cast<uintptr_t>(a_bytes);
    const uintptr_t b1 = b0 + static_cast<uintptr_t>(b_bytes);
    return (a0 < b1) && (b0 < a1);
}

std::atomic<uint64_t> g_ds4_disp_sparse_attn_tc{0u};
std::atomic<uint64_t> g_ds4_disp_sparse_attn_scalar{0u};
std::atomic<uint64_t> g_ds4_disp_ix_fast_dp4a{0u};
std::atomic<uint64_t> g_ds4_disp_ix_fast_f32{0u};
std::atomic<uint64_t> g_ds4_disp_ix_generic{0u};
std::atomic<uint64_t> g_ds4_disp_cand_radix{0u};
std::atomic<uint64_t> g_ds4_disp_cand_generic{0u};
}  // namespace

q4g_ds4_dispatch_counts q4g_ds4_get_dispatch_counts() {
    q4g_ds4_dispatch_counts out{};
    out.sparse_attn_tc        = g_ds4_disp_sparse_attn_tc.load(std::memory_order_relaxed);
    out.sparse_attn_scalar    = g_ds4_disp_sparse_attn_scalar.load(std::memory_order_relaxed);
    out.index_score_fast_dp4a = g_ds4_disp_ix_fast_dp4a.load(std::memory_order_relaxed);
    out.index_score_fast_f32  = g_ds4_disp_ix_fast_f32.load(std::memory_order_relaxed);
    out.index_score_generic   = g_ds4_disp_ix_generic.load(std::memory_order_relaxed);
    out.cand_blocks_radix     = g_ds4_disp_cand_radix.load(std::memory_order_relaxed);
    out.cand_blocks_generic   = g_ds4_disp_cand_generic.load(std::memory_order_relaxed);
    return out;
}

int32_t q4g_ds4_validate_moe_proj(const q4a_ds4 & a) {
    if (a.T <= 0 || a.top_k <= 0 || a.n_expert <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 ||
        !a.x || !a.out || (a.mode != 2 && !a.sel_in)) {
        throw q4::error("ds4_ext: moe_proj invalid args");
    }
    const uint64_t gx_ord = (static_cast<uint64_t>(a.w_g.n_out) + 15ull) / 16ull;
    if (gx_ord > 2147483647ull || a.top_k > 65535 || a.T > 65535) {
        throw q4::error("ds4_ext: moe_proj grid dimensions exceed device launch limits");
    }
    int32_t eff_E = a.E;
    if (a.mode == 2) {
        if (!a.w_g.data || a.n_expert < a.top_k || a.E < 0) {
            throw q4::error("ds4_ext: moe_proj mode 2 requires contiguous weights, n_expert >= top_k, and non-negative E");
        }
        uint64_t expect_e = 0ull;
        if (!ds4_checked_mul_u64(static_cast<uint64_t>(a.top_k), static_cast<uint64_t>(a.w_g.n_out), expect_e) ||
            expect_e > static_cast<uint64_t>(INT32_MAX) ||
            (a.E > 0 && static_cast<uint64_t>(a.E) != expect_e)) {
            throw q4::error("ds4_ext: moe_proj mode 2 E does not match top_k * n_out");
        }
        eff_E = static_cast<int32_t>(expect_e);
    } else if (!a.w_g.data && !a.w_g.experts) {
        throw q4::error("ds4_ext: moe_proj missing weight data/experts");
    }
    const auto * ti = q4::get_type_info(a.w_g.type);
    if (ti == nullptr || ti->block == 0 || (static_cast<uint32_t>(a.w_g.n_in) % ti->block) != 0u) {
        throw q4::error("ds4_ext: moe_proj weight type or n_in block packing invalid");
    }
    const uint64_t min_rb = q4::row_bytes(a.w_g.type, a.w_g.n_in);
    if (min_rb == 0ull || a.w_g.row_bytes < min_rb) {
        throw q4::error("ds4_ext: moe_proj weight row_bytes smaller than row extent");
    }
    uint64_t min_es = 0ull;
    if (!ds4_checked_mul_u64(static_cast<uint64_t>(a.w_g.n_out), a.w_g.row_bytes, min_es)) {
        throw q4::error("ds4_ext: moe_proj weight slice extent overflow");
    }
    uint64_t w_span_b = min_es;
    if (a.mode == 2 || a.w_g.experts == nullptr) {
        if ((a.n_expert > 1 || a.w_g.expert_stride != 0ull) && a.w_g.expert_stride < min_es) {
            throw q4::error("ds4_ext: moe_proj weight expert_stride smaller than slice extent");
        }
        if (a.n_expert > 1) {
            uint64_t tail = 0ull;
            if (!ds4_checked_mul_u64(static_cast<uint64_t>(a.n_expert - 1), a.w_g.expert_stride, tail) ||
                tail > UINT64_MAX - min_es) {
                throw q4::error("ds4_ext: moe_proj contiguous weight extent overflow");
            }
            w_span_b = tail + min_es;
        }
    }
    uint64_t t_tk = 0ull, x_rows = 0ull, x_el = 0ull, x_b = 0ull, out_el = 0ull, out_b = 0ull, sel_b = 0ull, tbl_b = 0ull;
    if (!ds4_checked_mul_u64(static_cast<uint64_t>(a.T), static_cast<uint64_t>(a.top_k), t_tk) ||
        !ds4_checked_mul_u64(t_tk, static_cast<uint64_t>(a.w_g.n_out), out_el) ||
        !ds4_checked_mul_u64(out_el, sizeof(float), out_b) ||
        !ds4_checked_mul_u64(t_tk, sizeof(int32_t), sel_b) ||
        !ds4_checked_mul_u64(static_cast<uint64_t>(a.n_expert), sizeof(const uint8_t *), tbl_b)) {
        throw q4::error("ds4_ext: moe_proj output extent overflow");
    }
    x_rows = (a.mode == 2) ? t_tk : static_cast<uint64_t>(a.T);
    if (!ds4_checked_mul_u64(x_rows, static_cast<uint64_t>(a.w_g.n_in), x_el) ||
        !ds4_checked_mul_u64(x_el, sizeof(float), x_b)) {
        throw q4::error("ds4_ext: moe_proj input extent overflow");
    }
    if (ds4_spans_overlap_or_wrap(a.out, out_b, a.x, x_b) ||
        (a.mode != 2 && ds4_spans_overlap_or_wrap(a.out, out_b, a.sel_in, sel_b)) ||
        ((a.mode == 2 || a.w_g.experts == nullptr) && ds4_spans_overlap_or_wrap(a.out, out_b, a.w_g.data, w_span_b)) ||
        (a.mode != 2 && a.w_g.experts != nullptr && ds4_spans_overlap_or_wrap(a.out, out_b, a.w_g.experts, tbl_b))) {
        throw q4::error("ds4_ext: moe_proj output aliases input or weight buffer");
    }
    return eff_E;
}

void q4g_ds4_ext(q4g_stream_t s, const q4a_ds4 & a, float * scratch, uint64_t scratch_floats) {
    auto ceil_u  = [](size_t n, size_t d) -> unsigned { return (unsigned) ((n + d - 1u) / d); };
    auto align16 = [](size_t n) -> size_t { return (n + 15u) & ~(size_t) 15u; };
    switch (a.op) {
        case q4_ds4_hc_init: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("ds4_ext: hc_init HC out of range 1..8");
            const size_t total = (size_t) a.T * (size_t) a.HC * (size_t) a.E;
            if (total == 0u) return;
            Q4_LAUNCH((&q4k_ds4_hc_init_entry<q4k_ds4_nt>), dim3(ceil_u(total, q4k_ds4_nt)), dim3(q4k_ds4_nt), 0, s, a);
            break;
        }
        case q4_ds4_engram_gate: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("ds4_ext: engram_gate HC out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            const size_t lds = q4a_ds4_red_lds(q4k_ds4_nt);
            Q4_LAUNCH((&q4k_ds4_engram_gate_entry<q4k_ds4_nt>), dim3((unsigned) a.HC, (unsigned) a.T),
                      dim3(q4k_ds4_nt), lds, s, a);
            break;
        }
        case q4_ds4_hc_mix_split: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("ds4_ext: hc_mix_split HC out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            const size_t lds = q4a_ds4_hc_mix_lds(q4k_ds4_nt);
            Q4_LAUNCH((&q4k_ds4_hc_mix_split_entry<q4k_ds4_nt>), dim3((unsigned) a.T), dim3(q4k_ds4_nt), lds, s, a);
            break;
        }
        case q4_ds4_hc_pre_norm: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("ds4_ext: hc_pre_norm HC out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            const size_t lds = q4a_ds4_red_lds(q4k_ds4_nt);
            Q4_LAUNCH((&q4k_ds4_hc_pre_norm_entry<q4k_ds4_nt>), dim3((unsigned) a.T), dim3(q4k_ds4_nt), lds, s, a);
            break;
        }
        case q4_ds4_hc_post: {
            if (a.HC < 1 || a.HC > 8) throw q4::error("ds4_ext: hc_post HC out of range 1..8");
            if (a.T <= 0 || a.E <= 0) return;
            Q4_LAUNCH((&q4k_ds4_hc_post_entry<q4k_ds4_nt>),
                      dim3(ceil_u((size_t) a.HC * (size_t) a.E, q4k_ds4_nt), (unsigned) a.T), dim3(q4k_ds4_nt), 0, s, a);
            break;
        }
        case q4_ds4_finish_vec: {
            if (a.n_vec <= 0 || a.D <= 0) return;
            if (a.rd < 0 || (a.rd & 1) != 0 || a.rd > a.D) throw q4::error("ds4_ext: finish_vec invalid rd");
            const size_t lds = q4a_ds4_finish_lds(q4k_ds4_nt, a.D);
            if (lds > (size_t) Q4_LDS_MAX) throw q4::error("ds4_ext: finish_vec exceeds LDS limit");
            Q4_LAUNCH((&q4k_ds4_finish_vec_entry<q4k_ds4_nt>), dim3((unsigned) a.n_vec), dim3(q4k_ds4_nt), lds, s, a);
            break;
        }
        case q4_ds4_win_ring_sync: {
            if (a.win <= 0 || a.D <= 0) return;
            const int32_t rows = (a.mode == 0) ? a.win : ((a.T < a.win) ? a.T : a.win);
            if (rows <= 0) return;
            const unsigned gy = (rows > 65535) ? 65535u : (unsigned) rows;
            Q4_LAUNCH((&q4k_ds4_win_ring_sync_entry<q4k_ds4_nt>),
                      dim3(ceil_u((size_t) a.D, q4k_ds4_nt), gy), dim3(q4k_ds4_nt), 0, s, a);
            break;
        }
        case q4_ds4_compress: {
            if (a.ratio < 1 || a.ratio > 8) throw q4::error("ds4_ext: compress ratio out of range 1..8");
            if (a.T <= 0 || a.D <= 0) return;
            const size_t lds = q4a_ds4_red_lds(q4k_ds4_nt);
            Q4_LAUNCH((&q4k_ds4_compress_entry<q4k_ds4_nt>), dim3(1u), dim3(q4k_ds4_nt), lds, s, a);
            break;
        }
        case q4_ds4_index_score: {
            if (a.T <= 0 || a.n_keys <= 0) return;
            if (a.IH <= 0 || a.ID <= 0 || a.ratio <= 0) throw q4::error("ds4_ext: index_score invalid geometry");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (a.kv_fmt == 3 && (a.mode & 2) != 0 && (a.mode & 1) == 0 && a.T >= 16 && a.IH == 32 && a.ID == 128) {
                static q4g_cuda_cap_cache ds4_idx_s8_cap;
                if (ds4_idx_s8_cap.query(&q4k_ds4_index_score_mma_s8_entry<256>, 80, q4a_ds4_index_score_mma_s8_lds(),
                                         q4g_peer_context_generation())) {
                    g_ds4_disp_ix_fast_dp4a.fetch_add(1u, std::memory_order_relaxed);
                    Q4_LAUNCH((&q4k_ds4_index_score_mma_s8_entry<256>),
                              dim3(ceil_u((size_t) a.n_keys, 128u), ceil_u((size_t) a.T, 4u)), dim3(256u),
                              q4a_ds4_index_score_mma_s8_lds(), s, a);
                    break;
                }
            }
#endif
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if ((a.kv_fmt == 0 || a.kv_fmt == 3) && a.IH <= 64 && (a.ID & 3) == 0 && a.IH * a.ID <= 4096) {
                if (a.kv_fmt == 3 && (a.mode == 2 || a.mode == 3)) {
                    g_ds4_disp_ix_fast_dp4a.fetch_add(1u, std::memory_order_relaxed);
                } else {
                    g_ds4_disp_ix_fast_f32.fetch_add(1u, std::memory_order_relaxed);
                }
                Q4_LAUNCH((&q4k_ds4_index_score_fast_entry<q4k_ds4_nt>),
                          dim3(ceil_u((size_t) a.n_keys, q4k_ds4_nt), (unsigned) a.T), dim3(q4k_ds4_nt), 0, s, a);
            } else
#endif
            {
                g_ds4_disp_ix_generic.fetch_add(1u, std::memory_order_relaxed);
                Q4_LAUNCH((&q4k_ds4_index_score_entry<q4k_ds4_nt>),
                          dim3(ceil_u((size_t) a.n_keys, q4k_ds4_nt), (unsigned) a.T), dim3(q4k_ds4_nt), 0, s, a);
            }
            break;
        }
        case q4_ds4_cand_blocks: {
            if (a.T <= 0 || a.cand_topk <= 0 || a.cand_blk <= 0) return;
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.cand_topk <= 2048) {
                g_ds4_disp_cand_radix.fetch_add(1u, std::memory_order_relaxed);
                Q4_LAUNCH((&q4k_ds4_cand_blocks_fast_entry<q4k_ds4_nt>), dim3((unsigned) a.T), dim3(q4k_ds4_nt), 0, s, a);
                break;
            }
#endif
            g_ds4_disp_cand_generic.fetch_add(1u, std::memory_order_relaxed);
            const size_t lds = q4a_ds4_topk_lds(q4k_ds4_nt);
            Q4_LAUNCH((&q4k_ds4_cand_blocks_entry<q4k_ds4_nt>), dim3((unsigned) a.T), dim3(q4k_ds4_nt), lds, s, a);
            break;
        }
        case q4_ds4_index_topk: {
            if (a.T <= 0 || a.top_k <= 0) return;
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.top_k <= 512) {
                Q4_LAUNCH((&q4k_ds4_index_topk_fast_entry<q4k_ds4_nt>), dim3((unsigned) a.T), dim3(q4k_ds4_nt), 0, s, a);
            } else
#endif
            {
                const size_t lds = q4a_ds4_topk_lds(q4k_ds4_nt);
                Q4_LAUNCH((&q4k_ds4_index_topk_entry<q4k_ds4_nt>), dim3((unsigned) a.T), dim3(q4k_ds4_nt), lds, s, a);
            }
            break;
        }
        case q4_ds4_sparse_attn: {
            if (a.T <= 0 || a.H <= 0 || a.D <= 0) return;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (a.mode == 1 && (a.T >= 4 || a.H >= 16) &&
                (a.D == 128 || a.D == 256 || a.D == 512 || a.D == 576) &&
                (a.kv_fmt == 0 || a.kv_fmt == 1 || a.kv_fmt == 3 || a.kv_fmt == 4)) {
                static q4g_cuda_cap_cache ds4_attn_tc_cap;
                if (ds4_attn_tc_cap.query(&q4k_ds4_sparse_attn_tc_entry<q4k_ds4_nt, 128>, 70, 0u,
                                          q4g_peer_context_generation())) {
                    g_ds4_disp_sparse_attn_tc.fetch_add(1u, std::memory_order_relaxed);
                    const unsigned gx = (unsigned) ((a.H + 15) / 16);
                    if (a.D == 128) {
                        Q4_LAUNCH((&q4k_ds4_sparse_attn_tc_entry<q4k_ds4_nt, 128>), dim3(gx, (unsigned) a.T),
                                  dim3(q4k_ds4_nt), q4a_ds4_attn_tc_lds<128>(), s, a);
                    } else if (a.D == 256) {
                        Q4_LAUNCH((&q4k_ds4_sparse_attn_tc_entry<q4k_ds4_nt, 256>), dim3(gx, (unsigned) a.T),
                                  dim3(q4k_ds4_nt), q4a_ds4_attn_tc_lds<256>(), s, a);
                    } else if (a.D == 512) {
                        Q4_LAUNCH((&q4k_ds4_sparse_attn_tc_entry<q4k_ds4_nt, 512>), dim3(gx, (unsigned) a.T),
                                  dim3(q4k_ds4_nt), q4a_ds4_attn_tc_lds<512>(), s, a);
                    } else {
                        Q4_LAUNCH((&q4k_ds4_sparse_attn_tc_entry<q4k_ds4_nt, 576>), dim3(gx, (unsigned) a.T),
                                  dim3(q4k_ds4_nt), q4a_ds4_attn_tc_lds<576>(), s, a);
                    }
                    break;
                }
            }
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (a.mode == 1 && (a.T >= 4 || a.H >= 16) &&
                (a.D == 128 || a.D == 256 || a.D == 512 || a.D == 576) &&
                (a.kv_fmt == 0 || a.kv_fmt == 1 || a.kv_fmt == 3 || a.kv_fmt == 4) &&
                maya::rdna_h41i::is_rdna_wmma_device()) {
                g_ds4_disp_sparse_attn_tc.fetch_add(1u, std::memory_order_relaxed);
                if (a.T >= 4 && a.H >= 64 && (a.H % 64) == 0) {
                    const unsigned gx4 = (unsigned) (a.H / 64);
                    if (a.D == 128) {
                        Q4_LAUNCH((&q4k_ds4_sparse_attn_tc_g4_entry<512, 128>), dim3(gx4, (unsigned) a.T),
                                  dim3(512u), q4a_ds4_attn_tc_g4_lds<128>(), s, a);
                    } else if (a.D == 256) {
                        Q4_LAUNCH((&q4k_ds4_sparse_attn_tc_g4_entry<512, 256>), dim3(gx4, (unsigned) a.T),
                                  dim3(512u), q4a_ds4_attn_tc_g4_lds<256>(), s, a);
                    } else if (a.D == 512) {
                        Q4_LAUNCH((&q4k_ds4_sparse_attn_tc_g4_entry<512, 512>), dim3(gx4, (unsigned) a.T),
                                  dim3(512u), q4a_ds4_attn_tc_g4_lds<512>(), s, a);
                    } else {
                        Q4_LAUNCH((&q4k_ds4_sparse_attn_tc_g4_entry<512, 576>), dim3(gx4, (unsigned) a.T),
                                  dim3(512u), q4a_ds4_attn_tc_g4_lds<576>(), s, a);
                    }
                    break;
                }
                const unsigned gx = (unsigned) ((a.H + 15) / 16);
                if (a.D == 128) {
                    Q4_LAUNCH((&q4k_ds4_sparse_attn_tc_entry<q4k_ds4_nt, 128>), dim3(gx, (unsigned) a.T),
                              dim3(q4k_ds4_nt), q4a_ds4_attn_tc_lds<128>(), s, a);
                } else if (a.D == 256) {
                    Q4_LAUNCH((&q4k_ds4_sparse_attn_tc_entry<q4k_ds4_nt, 256>), dim3(gx, (unsigned) a.T),
                              dim3(q4k_ds4_nt), q4a_ds4_attn_tc_lds<256>(), s, a);
                } else if (a.D == 512) {
                    Q4_LAUNCH((&q4k_ds4_sparse_attn_tc_entry<q4k_ds4_nt, 512>), dim3(gx, (unsigned) a.T),
                              dim3(q4k_ds4_nt), q4a_ds4_attn_tc_lds<512>(), s, a);
                } else {
                    Q4_LAUNCH((&q4k_ds4_sparse_attn_tc_entry<q4k_ds4_nt, 576>), dim3(gx, (unsigned) a.T),
                              dim3(q4k_ds4_nt), q4a_ds4_attn_tc_lds<576>(), s, a);
                }
                break;
            }
#endif
            g_ds4_disp_sparse_attn_scalar.fetch_add(1u, std::memory_order_relaxed);
            const size_t lds = q4a_ds4_attn_lds(q4k_ds4_nt, a.D);
            if (lds > (size_t) Q4_LDS_MAX) throw q4::error("ds4_ext: sparse_attn exceeds LDS limit");
            Q4_LAUNCH((&q4k_ds4_sparse_attn_entry<q4k_ds4_nt>), dim3((unsigned) a.H, (unsigned) a.T),
                      dim3(q4k_ds4_nt), lds, s, a);
            break;
        }
        case q4_ds4_moe_route: {
            if (a.T <= 0 || a.n_expert <= 0) return;
            if (a.top_k <= 0 || a.top_k > 64) throw q4::error("ds4_ext: moe_route top_k out of range 1..64");
            const size_t lds = q4a_ds4_route_lds(q4k_ds4_nt, a.n_expert);
            if (lds > (size_t) Q4_LDS_MAX) throw q4::error("ds4_ext: moe_route exceeds LDS limit");
            Q4_LAUNCH((&q4k_ds4_moe_route_entry<q4k_ds4_nt>), dim3((unsigned) a.T), dim3(q4k_ds4_nt), lds, s, a);
            break;
        }
        case q4_ds4_swiglu_clamp: {
            const size_t total = (size_t) a.T * (size_t) a.E;
            if (total == 0u) return;
            Q4_LAUNCH((&q4k_ds4_swiglu_clamp_entry<q4k_ds4_nt>), dim3(ceil_u(total, q4k_ds4_nt)), dim3(q4k_ds4_nt), 0, s, a);
            break;
        }
        case q4_ds4_accum_add: {
            if (a.T <= 0 || a.E <= 0) return;
            Q4_LAUNCH((&q4k_ds4_accum_add_entry<q4k_ds4_nt>),
                      dim3(ceil_u((size_t) a.E, q4k_ds4_nt), (unsigned) a.T), dim3(q4k_ds4_nt), 0, s, a);
            break;
        }
        case q4_ds4_moe_gu_clamp: {
            const bool fused = (a.w_u.data == nullptr && a.w_u.experts == nullptr);
            if (a.T <= 0 || a.top_k <= 0 || a.n_expert <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 ||
                (!fused && a.w_g.type != a.w_u.type) || (fused && (a.w_g.n_out & 1) != 0) ||
                !a.x || !a.sel_in || !a.out) {
                throw q4::error("ds4_ext: moe_gu_clamp invalid args");
            }
            const int32_t n_in  = a.w_g.n_in;
            const int32_t n_out = fused ? (a.w_g.n_out >> 1) : a.w_g.n_out;
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.mode == 1 && (n_in & 31) == 0 && n_in <= 8192) {
                void (*kf)(const q4a_ds4) = nullptr;
                const bool k256           = ((n_in & 255) == 0);
                const bool nb160          = (n_in <= 5120);
#define Q4DS4_GU_FAST_PICK(T)                                                                               \
    (nb160 ? &q4k_ds4_moe_gu_clamp_fast_entry<q4k_ds4_nt, q4::T_##T, 160>                                   \
           : &q4k_ds4_moe_gu_clamp_fast_entry<q4k_ds4_nt, q4::T_##T, 256>)
                switch (a.w_g.type) {
                    case q4::T_Q4_0:    kf = Q4DS4_GU_FAST_PICK(Q4_0); break;
                    case q4::T_Q4_K:    if (k256) kf = Q4DS4_GU_FAST_PICK(Q4_K); break;
                    case q4::T_Q6_K:    if (k256) kf = Q4DS4_GU_FAST_PICK(Q6_K); break;
                    case q4::T_Q8_0:    kf = Q4DS4_GU_FAST_PICK(Q8_0); break;
                    case q4::T_IQ1_S:   if (k256) kf = Q4DS4_GU_FAST_PICK(IQ1_S); break;
                    case q4::T_IQ2_XXS: if (k256) kf = Q4DS4_GU_FAST_PICK(IQ2_XXS); break;
                    case q4::T_IQ2_S:   if (k256) kf = Q4DS4_GU_FAST_PICK(IQ2_S); break;
                    case q4::T_IQ3_XXS: if (k256) kf = Q4DS4_GU_FAST_PICK(IQ3_XXS); break;
                    case q4::T_IQ3_S:   if (k256) kf = Q4DS4_GU_FAST_PICK(IQ3_S); break;
                    case q4::T_MXFP4:   kf = Q4DS4_GU_FAST_PICK(MXFP4); break;
                    case q4::T_Q3_K:    if (k256) kf = Q4DS4_GU_FAST_PICK(Q3_K); break;
                    case q4::T_IQ2_XS:  if (k256) kf = Q4DS4_GU_FAST_PICK(IQ2_XS); break;
                    default: break;
                }
#undef Q4DS4_GU_FAST_PICK
                if (kf != nullptr) {
                    Q4_LAUNCH(kf, dim3(ceil_u((size_t) n_out, 32u), (unsigned) a.top_k, (unsigned) a.T),
                              dim3(q4k_ds4_nt), 0, s, a);
                    break;
                }
            }
#endif
            void (*k)(const q4a_ds4) = nullptr;
            switch (a.w_g.type) {
#define Q4DS4_GU_CASE(T) case q4::T_##T: k = &q4k_ds4_moe_gu_clamp_entry<q4k_ds4_nt, q4::T_##T>; break;
                Q4_WTYPES(Q4DS4_GU_CASE)
#undef Q4DS4_GU_CASE
                default:
                    throw q4::error("ds4_ext: moe_gu_clamp unsupported weight type " + std::to_string(a.w_g.type));
            }
            size_t lds = 0u;
            if (n_in <= 8192) {
                const size_t fp32_lds = align16((size_t) n_in * sizeof(float));
                const size_t nb       = (size_t) (n_in >> 5);
                const size_t q8p2_lds = align16(nb * 16u * sizeof(int)) + 2u * align16(nb * sizeof(float));
                lds                   = (fp32_lds > q8p2_lds) ? fp32_lds : q8p2_lds;
            }
            Q4_LAUNCH(k, dim3(ceil_u((size_t) n_out, 16u), (unsigned) a.top_k, (unsigned) a.T), dim3(q4k_ds4_nt),
                      lds, s, a);
            break;
        }
        case q4_ds4_moe_proj: {
            q4a_ds4 an = a;
            an.E       = q4g_ds4_validate_moe_proj(a);
            const int32_t n_in = an.w_g.n_in;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if ((an.mode == 2 || (an.mode == 1 && an.n_expert == 1)) && an.w_g.type == q4::T_Q4_K &&
                an.T >= 4 && an.T <= 8 && (n_in & 255) == 0 && n_in <= 4096) {
                const int    wk   = (n_in <= 1024) ? 4 : 8;
                const size_t mlds = q4a_ds4_moe_proj_q4k_mma_lds(n_in, wk);
                static q4g_cuda_cap_cache ds4_q4k_mma_cap4, ds4_q4k_mma_cap8;
                if (wk == 4 && ds4_q4k_mma_cap4.query(&q4k_ds4_moe_proj_q4k_mma_entry<4>, 80, mlds,
                                                      q4g_peer_context_generation())) {
                    Q4_LAUNCH((&q4k_ds4_moe_proj_q4k_mma_entry<4>),
                              dim3(ceil_u((size_t) an.w_g.n_out, 16u), (unsigned) an.top_k), dim3(128u), mlds, s, an);
                    break;
                }
                if (wk == 8 && ds4_q4k_mma_cap8.query(&q4k_ds4_moe_proj_q4k_mma_entry<8>, 80, mlds,
                                                      q4g_peer_context_generation())) {
                    Q4_LAUNCH((&q4k_ds4_moe_proj_q4k_mma_entry<8>),
                              dim3(ceil_u((size_t) an.w_g.n_out, 16u), (unsigned) an.top_k), dim3(256u), mlds, s, an);
                    break;
                }
            }
#endif
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if ((an.mode == 1 || an.mode == 2) && (n_in & 31) == 0 && n_in <= 8192) {
                const int32_t nb = n_in >> 5;
                if (an.w_g.type == q4::T_Q8_0 && (nb & 31) == 16) {
                    Q4_LAUNCH((&q4k_ds4_moe_proj_q8_lpr16_entry<q4k_ds4_nt>),
                              dim3(ceil_u((size_t) an.w_g.n_out, 16u), (unsigned) an.top_k, (unsigned) an.T),
                              dim3(q4k_ds4_nt), 0, s, an);
                    break;
                }
                if (an.w_g.type == q4::T_Q4_0 && nb <= 16) {
                    if (nb <= 4) {
                        Q4_LAUNCH((&q4k_ds4_moe_proj_q40_lpr_entry<q4k_ds4_nt, 8>),
                                  dim3(ceil_u((size_t) an.w_g.n_out, 64u), (unsigned) an.top_k, (unsigned) an.T),
                                  dim3(q4k_ds4_nt), 0, s, an);
                    } else if (nb <= 8) {
                        Q4_LAUNCH((&q4k_ds4_moe_proj_q40_lpr_entry<q4k_ds4_nt, 4>),
                                  dim3(ceil_u((size_t) an.w_g.n_out, 32u), (unsigned) an.top_k, (unsigned) an.T),
                                  dim3(q4k_ds4_nt), 0, s, an);
                    } else {
                        Q4_LAUNCH((&q4k_ds4_moe_proj_q40_lpr_entry<q4k_ds4_nt, 2>),
                                  dim3(ceil_u((size_t) an.w_g.n_out, 16u), (unsigned) an.top_k, (unsigned) an.T),
                                  dim3(q4k_ds4_nt), 0, s, an);
                    }
                    break;
                }
                void (*kf)(const q4a_ds4) = nullptr;
                const bool k256           = ((n_in & 255) == 0);
                switch (an.w_g.type) {
                    case q4::T_Q4_0:    kf = &q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_Q4_0>; break;
                    case q4::T_Q4_K:    if (k256) kf = &q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_Q4_K>; break;
                    case q4::T_Q6_K:    if (k256) kf = &q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_Q6_K>; break;
                    case q4::T_Q8_0:    kf = &q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_Q8_0>; break;
                    case q4::T_IQ1_S:   if (k256) kf = &q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_IQ1_S>; break;
                    case q4::T_IQ2_XXS: if (k256) kf = &q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_IQ2_XXS>; break;
                    case q4::T_IQ2_S:   if (k256) kf = &q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_IQ2_S>; break;
                    case q4::T_IQ3_XXS: if (k256) kf = &q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_IQ3_XXS>; break;
                    case q4::T_IQ3_S:   if (k256) kf = &q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_IQ3_S>; break;
                    case q4::T_MXFP4:   kf = &q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_MXFP4>; break;
                    case q4::T_Q3_K:    if (k256) kf = &q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_Q3_K>; break;
                    case q4::T_IQ2_XS:  if (k256) kf = &q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_IQ2_XS>; break;
                    default: break;
                }
                if (kf != nullptr) {
                    Q4_LAUNCH(kf, dim3(ceil_u((size_t) an.w_g.n_out, 32u), (unsigned) an.top_k, (unsigned) an.T),
                              dim3(q4k_ds4_nt), 0, s, an);
                    break;
                }
            }
#endif
            void (*k)(const q4a_ds4) = nullptr;
            switch (an.w_g.type) {
#define Q4DS4_PR_CASE(T) case q4::T_##T: k = &q4k_ds4_moe_proj_entry<q4k_ds4_nt, q4::T_##T>; break;
                Q4_WTYPES(Q4DS4_PR_CASE)
#undef Q4DS4_PR_CASE
                default:
                    throw q4::error("ds4_ext: moe_proj unsupported weight type " + std::to_string(an.w_g.type));
            }
            size_t lds = 0u;
            if (n_in <= 8192) {
                const size_t fp32_lds = align16((size_t) n_in * sizeof(float));
                const size_t nb       = (size_t) (n_in >> 5);
                const size_t q8p2_lds = align16(nb * 16u * sizeof(int)) + 2u * align16(nb * sizeof(float));
                lds                   = (fp32_lds > q8p2_lds) ? fp32_lds : q8p2_lds;
            }
            Q4_LAUNCH(k, dim3(ceil_u((size_t) an.w_g.n_out, 16u), (unsigned) an.top_k, (unsigned) an.T),
                      dim3(q4k_ds4_nt), lds, s, an);
            break;
        }
        case q4_ds4_moe_down: {
            if (a.T <= 0 || a.top_k <= 0 || a.n_expert <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 ||
                !a.x || !a.sel_in || !a.scores || !a.out) {
                throw q4::error("ds4_ext: moe_down invalid args");
            }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (scratch != nullptr && scratch_floats > 0u && a.mode == 1 && a.T >= 1 && a.T <= 16 && a.top_k >= 2 &&
                (a.w_g.n_in & 31) == 0 && a.w_g.n_in <= 8192) {
                void (*kp)(const q4a_ds4, int32_t, int32_t, const float *, uint64_t, float *) = nullptr;
                const bool k256 = ((a.w_g.n_in & 255) == 0);
                switch (a.w_g.type) {
                    case q4::T_Q4_0:    kp = &q4k_ds4_moe_down_part_entry<q4k_ds4_nt, q4::T_Q4_0>; break;
                    case q4::T_Q4_K:    if (k256) kp = &q4k_ds4_moe_down_part_entry<q4k_ds4_nt, q4::T_Q4_K>; break;
                    case q4::T_Q6_K:    if (k256) kp = &q4k_ds4_moe_down_part_entry<q4k_ds4_nt, q4::T_Q6_K>; break;
                    case q4::T_Q8_0:    kp = &q4k_ds4_moe_down_part_entry<q4k_ds4_nt, q4::T_Q8_0>; break;
                    case q4::T_IQ1_S:   if (k256) kp = &q4k_ds4_moe_down_part_entry<q4k_ds4_nt, q4::T_IQ1_S>; break;
                    case q4::T_IQ2_XXS: if (k256) kp = &q4k_ds4_moe_down_part_entry<q4k_ds4_nt, q4::T_IQ2_XXS>; break;
                    case q4::T_IQ2_S:   if (k256) kp = &q4k_ds4_moe_down_part_entry<q4k_ds4_nt, q4::T_IQ2_S>; break;
                    case q4::T_IQ3_XXS: if (k256) kp = &q4k_ds4_moe_down_part_entry<q4k_ds4_nt, q4::T_IQ3_XXS>; break;
                    case q4::T_IQ3_S:   if (k256) kp = &q4k_ds4_moe_down_part_entry<q4k_ds4_nt, q4::T_IQ3_S>; break;
                    case q4::T_MXFP4:   kp = &q4k_ds4_moe_down_part_entry<q4k_ds4_nt, q4::T_MXFP4>; break;
                    case q4::T_Q3_K:    if (k256) kp = &q4k_ds4_moe_down_part_entry<q4k_ds4_nt, q4::T_Q3_K>; break;
                    case q4::T_IQ2_XS:  if (k256) kp = &q4k_ds4_moe_down_part_entry<q4k_ds4_nt, q4::T_IQ2_XS>; break;
                    default: break;
                }
                const uint64_t q_row_f = q4k_ds4_down_par_qrow_floats(a.w_g.n_in);
                const uint64_t per_tok = (uint64_t) a.top_k * (q_row_f + (uint64_t) a.w_g.n_out);
                if (kp != nullptr && per_tok > 0u && scratch_floats >= per_tok) {
                    const int32_t tc_max = (int32_t) std::min<uint64_t>((uint64_t) a.T, scratch_floats / per_tok);
                    for (int32_t t0 = 0; t0 < a.T; t0 += tc_max) {
                        const int32_t tc      = (a.T - t0 < tc_max) ? (a.T - t0) : tc_max;
                        const int32_t n_slots = tc * a.top_k;
                        float * const q_buf   = scratch;
                        float * const p_buf   = scratch + (uint64_t) n_slots * q_row_f;
                        const float * x_base  = a.x + (size_t) t0 * (size_t) a.top_k * (size_t) a.w_g.n_in;
                        Q4_LAUNCH((&q4k_ds4_quant_q8p1_rows_entry<q4k_ds4_nt>), dim3((unsigned) n_slots),
                                  dim3(q4k_ds4_nt), 0, s, x_base, a.w_g.n_in, n_slots, q_buf, q_row_f);
                        Q4_LAUNCH(kp, dim3(ceil_u((size_t) a.w_g.n_out, 16u), (unsigned) a.top_k, (unsigned) tc),
                                  dim3(q4k_ds4_nt), 0, s, a, t0, tc, q_buf, q_row_f, p_buf);
                        Q4_LAUNCH((&q4k_ds4_moe_down_reduce_entry<q4k_ds4_nt>),
                                  dim3(ceil_u((size_t) a.w_g.n_out, q4k_ds4_nt), (unsigned) tc),
                                  dim3(q4k_ds4_nt), 0, s, a, t0, tc, p_buf);
                    }
                    break;
                }
            }
#else
            (void) scratch;
            (void) scratch_floats;
#endif
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.mode == 1 && (a.w_g.n_in & 31) == 0 && a.w_g.n_in <= 8192) {
                void (*kf)(const q4a_ds4) = nullptr;
                const bool k256           = ((a.w_g.n_in & 255) == 0);
                switch (a.w_g.type) {
                    case q4::T_Q4_0:    kf = &q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_Q4_0>; break;
                    case q4::T_Q4_K:    if (k256) kf = &q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_Q4_K>; break;
                    case q4::T_Q6_K:    if (k256) kf = &q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_Q6_K>; break;
                    case q4::T_Q8_0:    kf = &q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_Q8_0>; break;
                    case q4::T_IQ1_S:   if (k256) kf = &q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_IQ1_S>; break;
                    case q4::T_IQ2_XXS: if (k256) kf = &q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_IQ2_XXS>; break;
                    case q4::T_IQ2_S:   if (k256) kf = &q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_IQ2_S>; break;
                    case q4::T_IQ3_XXS: if (k256) kf = &q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_IQ3_XXS>; break;
                    case q4::T_IQ3_S:   if (k256) kf = &q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_IQ3_S>; break;
                    case q4::T_MXFP4:   kf = &q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_MXFP4>; break;
                    case q4::T_Q3_K:    if (k256) kf = &q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_Q3_K>; break;
                    case q4::T_IQ2_XS:  if (k256) kf = &q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_IQ2_XS>; break;
                    default: break;
                }
                if (kf != nullptr) {
                    Q4_LAUNCH(kf, dim3(ceil_u((size_t) a.w_g.n_out, 32u), (unsigned) a.T, 1u),
                              dim3(q4k_ds4_nt), 0, s, a);
                    break;
                }
            }
#endif
            void (*k)(const q4a_ds4) = nullptr;
            switch (a.w_g.type) {
#define Q4DS4_DN_CASE(T) case q4::T_##T: k = &q4k_ds4_moe_down_entry<q4k_ds4_nt, q4::T_##T>; break;
                Q4_WTYPES(Q4DS4_DN_CASE)
#undef Q4DS4_DN_CASE
                default:
                    throw q4::error("ds4_ext: moe_down unsupported weight type " + std::to_string(a.w_g.type));
            }
            const size_t lds = (a.w_g.n_in <= 8192) ? align16((size_t) a.w_g.n_in * sizeof(float)) : 0u;
            Q4_LAUNCH(k, dim3(ceil_u((size_t) a.w_g.n_out, 16u), (unsigned) a.T, 1u), dim3(q4k_ds4_nt), lds, s, a);
            break;
        }
        case q4_ds4_engram_decode:
            if (a.T <= 0 || a.E <= 0 || !a.out) return;
            if (a.mode != 0 && !a.raw_u8) throw q4::error("ds4_ext: engram_decode missing raw_u8");
            q4_for_each_engram_chunk(a, [&](const q4a_ds4 & part) {
                Q4_LAUNCH((&q4k_ds4_engram_decode_entry<q4k_ds4_nt>),
                          dim3(ceil_u((size_t) part.E, q4k_ds4_nt), (unsigned) part.T), dim3(q4k_ds4_nt), 0, s, part);
            });
            break;
        case q4_ds4_gather_rows: {
            if (a.T <= 0 || a.E <= 0 || !a.x || !a.sel_in || !a.out) return;
            Q4_LAUNCH((&q4k_ds4_gather_rows_entry<q4k_ds4_nt>),
                      dim3(ceil_u((size_t) a.E, q4k_ds4_nt), (unsigned) a.T, 1u), dim3(q4k_ds4_nt), 0, s, a);
            break;
        }
        case q4_ds4_scatter_add_rows: {
            if (a.T <= 0 || a.E <= 0 || !a.x || !a.sel_in || !a.out) return;
            Q4_LAUNCH((&q4k_ds4_scatter_add_rows_entry<q4k_ds4_nt>),
                      dim3(ceil_u((size_t) a.E, q4k_ds4_nt), (unsigned) a.T, 1u), dim3(q4k_ds4_nt), 0, s, a);
            break;
        }
        default:
            throw q4::error("ds4_ext: unknown op " + std::to_string(a.op));
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_ds4_check() {
    q4g_check_kernel(&q4k_ds4_hc_init_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_hc_init<256>");
    q4g_check_kernel(&q4k_ds4_engram_gate_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_engram_gate<256>");
    q4g_check_kernel(&q4k_ds4_hc_mix_split_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_hc_mix_split<256>");
    q4g_check_kernel(&q4k_ds4_hc_pre_norm_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_hc_pre_norm<256>");
    q4g_check_kernel(&q4k_ds4_hc_post_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_hc_post<256>");
    q4g_check_kernel(&q4k_ds4_finish_vec_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_finish_vec<256>");
    q4g_check_kernel(&q4k_ds4_win_ring_sync_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_win_ring_sync<256>");
    q4g_check_kernel(&q4k_ds4_compress_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_compress<256>");
    q4g_check_kernel(&q4k_ds4_index_score_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_index_score<256>");
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_ds4_index_score_fast_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_index_score_fast<256>");
    q4g_check_kernel(&q4k_ds4_moe_proj_q8_lpr16_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_moe_proj_q8_lpr16<256>");
    q4g_check_kernel(&q4k_ds4_moe_proj_q40_lpr_entry<q4k_ds4_nt, 8>, q4k_ds4_nt, "q4k_ds4_moe_proj_q40_lpr<256,8>");
    q4g_check_kernel(&q4k_ds4_moe_proj_q40_lpr_entry<q4k_ds4_nt, 4>, q4k_ds4_nt, "q4k_ds4_moe_proj_q40_lpr<256,4>");
    q4g_check_kernel(&q4k_ds4_moe_proj_q40_lpr_entry<q4k_ds4_nt, 2>, q4k_ds4_nt, "q4k_ds4_moe_proj_q40_lpr<256,2>");
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_ds4_index_score_mma_s8_entry<256>, 256, "q4k_ds4_index_score_mma_s8<256>");
    q4g_check_kernel(&q4k_ds4_moe_proj_q4k_mma_entry<4>, 128, "q4k_ds4_moe_proj_q4k_mma<4>");
    q4g_check_kernel(&q4k_ds4_moe_proj_q4k_mma_entry<8>, 256, "q4k_ds4_moe_proj_q4k_mma<8>");
#endif
    q4g_check_kernel(&q4k_ds4_cand_blocks_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_cand_blocks<256>");
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_ds4_cand_blocks_fast_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_cand_blocks_fast<256>");
#endif
    q4g_check_kernel(&q4k_ds4_index_topk_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_index_topk<256>");
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_ds4_index_topk_fast_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_index_topk_fast<256>");
#define Q4DS4_CHK_GU_FAST(T)                                                                                \
    q4g_check_kernel(&q4k_ds4_moe_gu_clamp_fast_entry<q4k_ds4_nt, q4::T_##T, 160>, q4k_ds4_nt,              \
                     "q4k_ds4_moe_gu_clamp_fast<256," #T ",160>");                                          \
    q4g_check_kernel(&q4k_ds4_moe_gu_clamp_fast_entry<q4k_ds4_nt, q4::T_##T, 256>, q4k_ds4_nt,              \
                     "q4k_ds4_moe_gu_clamp_fast<256," #T ",256>");
    Q4DS4_CHK_GU_FAST(Q4_0)
    Q4DS4_CHK_GU_FAST(Q4_K)
    Q4DS4_CHK_GU_FAST(Q8_0)
    Q4DS4_CHK_GU_FAST(Q6_K)
    Q4DS4_CHK_GU_FAST(IQ1_S)
    Q4DS4_CHK_GU_FAST(IQ2_XXS)
    Q4DS4_CHK_GU_FAST(IQ2_S)
    Q4DS4_CHK_GU_FAST(IQ3_XXS)
    Q4DS4_CHK_GU_FAST(IQ3_S)
    Q4DS4_CHK_GU_FAST(MXFP4)
    Q4DS4_CHK_GU_FAST(Q3_K)
    Q4DS4_CHK_GU_FAST(IQ2_XS)
#undef Q4DS4_CHK_GU_FAST
    q4g_check_kernel(&q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_Q4_0>, q4k_ds4_nt,
                     "q4k_ds4_moe_proj_fast<256,Q4_0>");
    q4g_check_kernel(&q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_Q4_K>, q4k_ds4_nt,
                     "q4k_ds4_moe_proj_fast<256,Q4_K>");
    q4g_check_kernel(&q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_Q6_K>, q4k_ds4_nt,
                     "q4k_ds4_moe_proj_fast<256,Q6_K>");
    q4g_check_kernel(&q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_Q8_0>, q4k_ds4_nt,
                     "q4k_ds4_moe_proj_fast<256,Q8_0>");
    q4g_check_kernel(&q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_IQ1_S>, q4k_ds4_nt,
                     "q4k_ds4_moe_proj_fast<256,IQ1_S>");
    q4g_check_kernel(&q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_IQ2_XXS>, q4k_ds4_nt,
                     "q4k_ds4_moe_proj_fast<256,IQ2_XXS>");
    q4g_check_kernel(&q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_IQ2_S>, q4k_ds4_nt,
                     "q4k_ds4_moe_proj_fast<256,IQ2_S>");
    q4g_check_kernel(&q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_IQ3_XXS>, q4k_ds4_nt,
                     "q4k_ds4_moe_proj_fast<256,IQ3_XXS>");
    q4g_check_kernel(&q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_IQ3_S>, q4k_ds4_nt,
                     "q4k_ds4_moe_proj_fast<256,IQ3_S>");
    q4g_check_kernel(&q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_MXFP4>, q4k_ds4_nt,
                     "q4k_ds4_moe_proj_fast<256,MXFP4>");
    q4g_check_kernel(&q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_Q3_K>, q4k_ds4_nt,
                     "q4k_ds4_moe_proj_fast<256,Q3_K>");
    q4g_check_kernel(&q4k_ds4_moe_proj_fast_entry<q4k_ds4_nt, q4::T_IQ2_XS>, q4k_ds4_nt,
                     "q4k_ds4_moe_proj_fast<256,IQ2_XS>");
    q4g_check_kernel(&q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_Q4_0>, q4k_ds4_nt,
                     "q4k_ds4_moe_down_fast<256,Q4_0>");
    q4g_check_kernel(&q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_Q4_K>, q4k_ds4_nt,
                     "q4k_ds4_moe_down_fast<256,Q4_K>");
    q4g_check_kernel(&q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_Q6_K>, q4k_ds4_nt,
                     "q4k_ds4_moe_down_fast<256,Q6_K>");
    q4g_check_kernel(&q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_Q8_0>, q4k_ds4_nt,
                     "q4k_ds4_moe_down_fast<256,Q8_0>");
    q4g_check_kernel(&q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_IQ1_S>, q4k_ds4_nt,
                     "q4k_ds4_moe_down_fast<256,IQ1_S>");
    q4g_check_kernel(&q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_IQ2_XXS>, q4k_ds4_nt,
                     "q4k_ds4_moe_down_fast<256,IQ2_XXS>");
    q4g_check_kernel(&q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_IQ2_S>, q4k_ds4_nt,
                     "q4k_ds4_moe_down_fast<256,IQ2_S>");
    q4g_check_kernel(&q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_IQ3_XXS>, q4k_ds4_nt,
                     "q4k_ds4_moe_down_fast<256,IQ3_XXS>");
    q4g_check_kernel(&q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_IQ3_S>, q4k_ds4_nt,
                     "q4k_ds4_moe_down_fast<256,IQ3_S>");
    q4g_check_kernel(&q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_MXFP4>, q4k_ds4_nt,
                     "q4k_ds4_moe_down_fast<256,MXFP4>");
    q4g_check_kernel(&q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_Q3_K>, q4k_ds4_nt,
                     "q4k_ds4_moe_down_fast<256,Q3_K>");
    q4g_check_kernel(&q4k_ds4_moe_down_fast_entry<q4k_ds4_nt, q4::T_IQ2_XS>, q4k_ds4_nt,
                     "q4k_ds4_moe_down_fast<256,IQ2_XS>");
#endif
    q4g_check_kernel(&q4k_ds4_sparse_attn_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_sparse_attn<256>");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_ds4_sparse_attn_tc_entry<q4k_ds4_nt, 128>, q4k_ds4_nt, "q4k_ds4_sparse_attn_tc<256,128>");
    q4g_check_kernel(&q4k_ds4_sparse_attn_tc_entry<q4k_ds4_nt, 256>, q4k_ds4_nt, "q4k_ds4_sparse_attn_tc<256,256>");
    q4g_check_kernel(&q4k_ds4_sparse_attn_tc_entry<q4k_ds4_nt, 512>, q4k_ds4_nt, "q4k_ds4_sparse_attn_tc<256,512>");
    q4g_check_kernel(&q4k_ds4_sparse_attn_tc_entry<q4k_ds4_nt, 576>, q4k_ds4_nt, "q4k_ds4_sparse_attn_tc<256,576>");
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_ds4_sparse_attn_tc_g4_entry<512, 128>, 512, "q4k_ds4_sparse_attn_tc_g4<512,128>");
    q4g_check_kernel(&q4k_ds4_sparse_attn_tc_g4_entry<512, 256>, 512, "q4k_ds4_sparse_attn_tc_g4<512,256>");
    q4g_check_kernel(&q4k_ds4_sparse_attn_tc_g4_entry<512, 512>, 512, "q4k_ds4_sparse_attn_tc_g4<512,512>");
    q4g_check_kernel(&q4k_ds4_sparse_attn_tc_g4_entry<512, 576>, 512, "q4k_ds4_sparse_attn_tc_g4<512,576>");
#endif
    q4g_check_kernel(&q4k_ds4_moe_route_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_moe_route<256>");
    q4g_check_kernel(&q4k_ds4_swiglu_clamp_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_swiglu_clamp<256>");
    q4g_check_kernel(&q4k_ds4_accum_add_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_accum_add<256>");
    q4g_check_kernel(&q4k_ds4_engram_decode_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_engram_decode<256>");
    q4g_check_kernel(&q4k_ds4_gather_rows_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_gather_rows<256>");
    q4g_check_kernel(&q4k_ds4_scatter_add_rows_entry<q4k_ds4_nt>, q4k_ds4_nt, "q4k_ds4_scatter_add_rows<256>");
}
